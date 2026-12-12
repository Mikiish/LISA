import contextlib
from io import StringIO
import json
import unittest
from unittest.mock import Mock

from examples.codex_pilot import drive
from lisa.priority import dispatch_for


def job(rule, t, *locations):
    return {"rule": rule, "t": t, "activation": f"demo:{t}:{rule}", "inputs": [
        {"location": location, "shape": [size]} for location, size in locations]}


def observation(revision, ready, idle=("w1", "w0")):
    return {"type": "observation", "observation": revision, "ready": ready, "idle": idle}


class PriorityTests(unittest.TestCase):
    def test_ranking_and_placement_consider_current_pairs(self):
        state = observation(2, [job("v", 0, ("w0", 8), ("w1", 1)), job("k", 1, ("w1", 3))])
        for priority, rule, worker in [("locality", "demo:1:k", "w1"),
                                       ("oldest", "demo:0:v", "w0"),
                                       ("keys", "demo:1:k", "w1"),
                                       ("values", "demo:0:v", "w0")]:
            with self.subTest(priority=priority):
                self.assertEqual(dispatch_for(priority, state), {
                    "observation": 2, "activation": rule, "worker": worker})

    def dialogue(self, states, consult, horizon):
        source = [json.dumps(event) for event in [*states, {"type": "done"}]]
        sink = StringIO()
        with contextlib.redirect_stderr(StringIO()):
            summary = drive(source, sink, consult, horizon)
        return summary, [json.loads(line) for line in sink.getvalue().splitlines()]

    def test_priority_spans_new_revisions_and_expires_after_acceptance(self):
        obs = [observation(t + 3, [job("k", t)], ("w1" if t % 2 else "w0",)) for t in range(5)]
        chooser = Mock(side_effect=lambda state, reason: {"priority":"keys", "observation":state["observation"]})
        summary, sends = self.dialogue(obs, chooser, 2)
        self.assertEqual(summary["model_calls"], 3)
        self.assertEqual([call.args[0]["observation"] for call in chooser.call_args_list], [3, 5, 7])
        self.assertEqual(sends, [dispatch_for("keys", state) for state in obs])

    def test_invalid_priorities_and_kernel_refusal_trigger_fresh_consultations(self):
        obs = observation(3, [job("k", 0)])
        chooser = Mock(side_effect=[{"priority": "keys", "observation": 2},
                                    {"priority": "xyz", "observation": 3},
                                    {"priority": "values", "observation": 3}])
        summary, sends = self.dialogue([obs], chooser, 4)
        self.assertEqual((summary["model_calls"], summary["rejections"], len(sends)), (3, 2, 1))
        chooser = Mock(return_value={"priority":"keys", "observation":3})
        summary, sends = self.dialogue([obs, {"type":"rejected", "reason":"stale"}, obs], chooser, 4)
        self.assertEqual((summary["model_calls"], summary["rejections"], len(sends)), (2, 1, 2))
        self.assertEqual(chooser.call_args.args[1], "stale")

    def test_single_or_empty(self):
        obs = observation(3, [job("k", 0)])
        action = dispatch_for("keys", obs)
        chooser = Mock(return_value=action)
        self.assertEqual(self.dialogue([obs], chooser, 1)[1], [action])
        self.assertEqual(self.dialogue([], chooser, 4)[0]["model_calls"], 0)
