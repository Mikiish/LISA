import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[1]
PROGRAM = ROOT / "examples/block-four.lisa"
FIXTURE = ROOT / "examples/block-four-five.json"


@unittest.skipUnless(os.name == "posix", "requires Linux GGML workers")
class ResidentCommandTests(unittest.TestCase):
    def test_worker_start_failure_is_recorded(self):
        with tempfile.TemporaryDirectory() as directory:
            trace = Path(directory) / "trace.json"
            result = subprocess.run([sys.executable, "-B", "-m", "lisa", "resident", "--trace", trace,
                                     "--worker", Path(directory) / "missing"], cwd=ROOT, capture_output=True)
            self.assertNotEqual(result.returncode, 0)
            last = json.loads(trace.read_text())["events"][-1]
            self.assertEqual((last["event"], last["worker"]), ("failure", "w0"))

    def test_batch_verification_and_logical_replay(self):
        def cli(*args):
            result = subprocess.run([sys.executable, "-B", "-m", "lisa", *args],
                                    cwd=ROOT, capture_output=True, text=True, timeout=60)
            self.assertEqual(result.returncode, 0, result.stderr)
            return json.loads(result.stdout)

        with tempfile.TemporaryDirectory() as directory:
            results, trace = (Path(directory) / name for name in ("results.json", "trace.json"))
            summary = cli("resident", "--policy", "forced-remote", "--mirrored", "--four-streams",
                          "--results", results, "--trace", trace)
            self.assertEqual(summary["activations"], 900)
            self.assertEqual(summary["tokens"], {f"flow{i}": 5 for i in range(4)})
            self.assertGreaterEqual(summary["wire"]["worker_to_host"]["kv_bytes"], 4 * 36)
            for counts in summary["wire"].values():
                self.assertEqual(counts["total_bytes"],
                                 counts["header_bytes"] + counts["tensor_bytes"] + counts["kv_bytes"])
            report = cli("verify", results, "--program", PROGRAM, "--fixture", FIXTURE, "--four-streams")
            self.assertEqual(report["verified_tokens"], 20)
            runs = cli("replay", trace, "--program", PROGRAM)
            self.assertTrue(all(run["status"] == "done" for run in runs.values()))
