import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from lisa.priority import dispatch_for, priorities_for, priority_snapshot


ROOT = Path(__file__).resolve().parents[1]
PROGRAM = ROOT / "examples/block.lisa"
FIXTURE = ROOT / "examples/block-five.json"


class BlockControlTests(unittest.TestCase):
    def test_priority_uses_instance_even_on_wired_output(self):
        state = {"observation": 17, "idle": ["w1", "w0"], "busy": {},
                 "focus_instances":["renamed.left", "renamed.right"], "ready":[]}
        for i, name in enumerate(state["focus_instances"]):
            state["ready"].append({"instance":name, "activation":f"a{i}", "t":0,
                                   "rule":f"outer.y{i}", "inputs":[{"ref":"secret", "location":"w1", "shape":[4]}]})
        focus = "focus:renamed.right"
        self.assertIn(focus, priorities_for(state))
        self.assertEqual(dispatch_for(focus, state), {"activation":"a1","worker":"w1","observation":17})
        state["ready"] *= 100
        compact = priority_snapshot(state)
        self.assertEqual(compact["groups"]["renamed.right"], {"ready":100,"min_t":0,"min_bytes":{"w0":16,"w1":0}})
        self.assertNotIn("secret", json.dumps(compact))

    @unittest.skipUnless(os.name == "posix", "WSL / Linux CPU workers")
    def test_cli_inspection_verification_replay_and_wrong_inputs(self):
        def cli(*args, ok=True):
            proc = subprocess.run([sys.executable, "-B", "-m", "lisa", *args], cwd=ROOT,
                                  text=True, capture_output=True, timeout=15)
            self.assertEqual(proc.returncode == 0, ok, proc.stderr)
            return json.loads(proc.stdout) if ok else proc.stderr

        graph = cli("inspect", PROGRAM)
        self.assertEqual(sum(r["op"] != "identity" for r in graph["rules"]), 27)
        self.assertEqual(len(graph["states"]), 4)
        with tempfile.TemporaryDirectory() as d:
            results, trace = Path(d)/"outputs", Path(d)/"trace"
            for policy in ("oldest","locality"):
                done = cli("run", "--program", PROGRAM, "--fixture", FIXTURE, "--trace", trace,
                           "--results", results, "--policy", policy)
                restored = cli("replay", trace, "--program", PROGRAM, "--stats")
                self.assertEqual(done["traffic"], restored["traffic"])
                self.assertEqual(sum(done["traffic"]["placements"].values()), 135)
                report = cli("verify", results, "--program", PROGRAM, "--fixture", FIXTURE)
                self.assertEqual(report["verified_tokens"], 5)
                self.assertEqual(report["fixture_sha256"], done["fixture_sha256"])
            changed = Path(d)/"input.json"
            inputs = json.loads(FIXTURE.read_text())
            inputs["runs"]["demo"][0][0] += 1
            changed.write_text(json.dumps(inputs))
            self.assertIn("fingerprint", cli("verify", results, "--program", PROGRAM, "--fixture", changed, ok=False))
            program = Path(d)/"other.lisa"
            program.write_text(PROGRAM.read_text() + "\n# other source\n")
            self.assertIn("fingerprint", cli("verify", results, "--program", program, "--fixture", FIXTURE, ok=False))
            malformed = json.loads(results.read_text())
            malformed["outputs"]["demo"]["output"][0][0] = 10 ** 310
            results.write_text(json.dumps(malformed))
            diagnostic = cli("verify", results, "--program", PROGRAM, "--fixture", FIXTURE, ok=False)
            self.assertIn("invalid value at token 0", diagnostic)
            self.assertNotIn("Traceback", diagnostic)
