"""Exercise the installed interpreter and real worker pipes at the JSONL boundary."""

import json
import os
from pathlib import Path
import select
import struct
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest


ROOT = Path(__file__).resolve().parents[1]
CLI = (sys.executable, "-B", "-m", "lisa")


@unittest.skipUnless(os.name == "posix", "the native GGML worker runs under Linux / WSL")
class CliTests(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.directory = Path(temporary.name)

    def cli(self, *args, success=True):
        result = subprocess.run([*CLI, *args], cwd=ROOT, capture_output=True, text=True, timeout=10)
        if success:
            self.assertEqual(result.returncode, 0, result.stderr)
            return json.loads(result.stdout)
        self.assertNotEqual(result.returncode, 0)
        self.assertNotIn("Traceback", result.stderr)
        return result.stderr

    def check_observation(self, message):
        self.assertEqual(set(message), {"type", "observation", "ready", "idle", "busy", "runs"})
        self.assertEqual(message["type"], "observation")
        for job in message["ready"]:
            self.assertEqual(set(job), {"activation", "run", "rule", "t", "op", "inputs", "shape"})
            for ref in job["inputs"]:
                self.assertEqual(set(ref), {"ref", "shape", "location"})
                self.assertIsInstance(ref["ref"], str)
                self.assertTrue(all(type(dim) is int for dim in ref["shape"]))
        for state in message["runs"].values():
            self.assertEqual(set(state), {"status", "frontier", "end"})

    def test_stdio_rejects_bad_decisions_then_finishes_one_token(self):
        trace = self.directory / "run.json"
        results = self.directory / "private-results.json"
        args = [*CLI, "run", "--length", "1", "--policy", "stdio", "--trace", trace, "--results", results]
        with subprocess.Popen(args, cwd=ROOT, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                              stderr=subprocess.PIPE, bufsize=0) as process:
            def receive():
                readable, _, _ = select.select([process.stdout], [], [], 5)
                self.assertTrue(readable, "timed out waiting for a JSONL message")
                line = process.stdout.readline()
                self.assertTrue(line, "unexpected EOF in the JSONL dialogue")
                return json.loads(line)

            def send(payload):
                process.stdin.write((payload + "\n").encode())
                process.stdin.flush()

            try:
                initial = receive()
                self.check_observation(initial)
                revision = initial["observation"]
                activation = initial["ready"][0]["activation"]
                worker = initial["idle"][0]
                valid = {"observation": revision, "activation": activation, "worker": worker}
                for bad in ["{", json.dumps({"activation": activation}),
                            json.dumps({**valid, "observation": True}),
                            json.dumps({**valid, "observation": revision - 1}),
                            json.dumps({**valid, "activation": "unknown"})]:
                    send(bad)
                    refusal = receive()
                    self.assertEqual(set(refusal), {"type", "reason"})
                    self.assertEqual(refusal["type"], "rejected")
                    self.assertTrue(refusal["reason"])
                    self.assertEqual(receive(), initial)

                observation = initial
                decisions = []
                while observation["type"] == "observation":
                    self.assertLess(len(decisions), 8)
                    self.check_observation(observation)
                    choice = {"observation": observation["observation"],
                              "activation": observation["ready"][0]["activation"],
                              "worker": observation["idle"][0]}
                    decisions.append(choice)
                    send(json.dumps(choice))
                    observation = receive()
                self.assertEqual(len(decisions), 8)
                self.assertEqual(set(observation), {"type", "policy", "tokens", "cross_worker_operands"})
                self.assertEqual(observation["type"], "done")
                self.assertEqual(observation["tokens"], {"demo": 1})
            finally:
                process.stdin.close()
                try:
                    process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()
            self.assertEqual(process.returncode, 0, process.stderr.read().decode())

        entries = json.loads(trace.read_text())["events"]
        dispatches = [event for event in entries if event["event"] == "dispatch"]
        self.assertEqual(dispatches, [{"event": "dispatch", **decision} for decision in decisions])
        report = self.cli("verify-demo", results, "--length", "1")
        self.assertEqual(report["verified_tokens"], 1)
        self.assertEqual(self.cli("replay", trace)["demo"]["status"], "done")

    def test_replay_rejects_incomplete_and_inconsistent_journals(self):
        path = self.directory / "run.json"
        self.cli("run", "--length", "1", "--trace", path)
        trace = json.loads(path.read_text())
        complete = trace["events"].pop()
        self.assertEqual(complete["event"], "complete")
        path.write_text(json.dumps(trace))
        self.assertIn("unfinished", self.cli("replay", path, success=False))
        trace["events"].append(complete)
        decision = next(e for e in trace["events"] if e["event"] == "dispatch")
        decision["observation"] -= 1
        path.write_text(json.dumps(trace))
        self.assertIn("stale observation", self.cli("replay", path, success=False))

    def test_missing_worker_has_a_terminal_failure_journal(self):
        trace = self.directory / "failed.json"
        results = self.directory / "results.json"
        self.cli("run", "--worker", self.directory / "missing", "--trace", trace,
                 "--results", results, success=False)
        last = json.loads(trace.read_text())["events"][-1]
        self.assertEqual((last["event"], last["worker"]), ("failure", "w0"))
        self.assertTrue(last["reason"])
        self.assertFalse(results.exists())

    def test_alias_only_stream_window_one_rounds_input_to_fp32(self):
        program = self.directory / "alias.lisa"
        program.write_text("input x: f32[1]\noutput y: f32[1]\non x(t,a) emit y(t,a)\n")
        fixture = self.directory / "input.json"
        tokens = [0.1, 1.00000006, -0.123456789]
        fixture.write_text(json.dumps({"parameters": {}, "runs": {"a": [[x] for x in tokens]}}))
        results = self.directory / "results.json"
        trace = self.directory / "trace.json"
        summary = self.cli("run", "--program", program, "--fixture", fixture, "--window", "1",
                           "--results", results, "--trace", trace)
        self.assertEqual(summary["tokens"], {"a": 3})
        rows = json.loads(results.read_text())["a"]["y"]
        self.assertEqual(rows, [[struct.unpack("<f", struct.pack("<f", x))[0]] for x in tokens])
        self.assertFalse(any(e["event"] == "dispatch" for e in json.loads(trace.read_text())["events"]))
        self.assertEqual(self.cli("replay", trace, "--program", program)["a"]["frontier"], 3)


if __name__ == "__main__":
    unittest.main()
