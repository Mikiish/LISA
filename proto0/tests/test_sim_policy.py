import json
import math
import unittest

from lisa.priority import dispatch_for
from lisa.sim_policy import MODEL, make_policy


def observation(revision=1234567890123456789):
    return {
        "observation": revision,
        "idle": ["w1", "w0"],
        "busy": {},
        "focus_instances": ["block.attn.h0", "block.mlp"],
        "ready": [
            {"activation": "a", "rule": "norm", "t": 0, "inputs": [
                {"location": "w0", "shape": [8], "values": ["PRIVATE_TENSOR"]},
            ]},
            {"activation": "b", "rule": "gate", "t": 1, "instance": "block.mlp", "inputs": [
                {"location": "w0", "shape": [8]},
            ]},
        ],
    }


class Landscape:
    def __init__(self):
        self.delays = {("a", "w0"): 2, ("a", "w1"): 3,
                       ("b", "w0"): 4, ("b", "w1"): 1}
        self.info = {"regime": "good", "queue_wait_s": math.inf, "schedule": "FUTURE_LINK"}

    def estimate(self, job, worker):
        return self.delays[job["activation"], worker]

    def telemetry(self):
        return self.info


class SimPolicyTests(unittest.TestCase):
    def test_baselines_use_the_current_frontier(self):
        state = observation()
        landscape = Landscape()
        for horizon in (4, 16):
            locality = make_policy("locality", horizon)
            self.assertEqual(locality(state, landscape), (dispatch_for("locality", state), 0.0))
            self.assertEqual(locality.calls, [])

        earliest = make_policy("earliest")
        self.assertEqual(earliest(state, landscape),
                         ({"observation": state["observation"], "activation": "b", "worker": "w1"}, 0.0))
        landscape.delays = dict.fromkeys(landscape.delays, math.inf)
        self.assertEqual(earliest(state, landscape),
                         ({"observation": state["observation"], "activation": "a", "worker": "w0"}, 0.0))
        self.assertEqual(earliest.calls, [])

    def test_renewal_uses_metadata_only_and_charges_rejected_attempts(self):
        state = observation()
        landscape = Landscape()
        replies = iter([{"priority": "invalid"}, {"priority": "locality"},
                        {"priority": "focus:block.mlp"}])
        ticks = iter([0, 0.25, 1, 1.5, 2, 2.125])

        def ask(model, prompt, schema, *, context_usage):
            self.assertEqual(model, MODEL)
            self.assertEqual(schema["properties"]["priority"]["enum"],
                             ["locality", "earliest", "focus:block.mlp"])
            self.assertNotIn(str(state["observation"]), prompt)
            self.assertNotIn("PRIVATE_TENSOR", prompt)
            self.assertNotIn("FUTURE_LINK", prompt)
            self.assertIsNone(json.loads(prompt.splitlines()[1])["telemetry"]["queue_wait_s"])
            context_usage.append((100, 25))
            return next(replies)

        model = make_policy(MODEL, 4, ask=ask, clock=lambda: next(ticks))
        for index in range(4):
            decision, elapsed = model(state, landscape)
            self.assertEqual(decision, dispatch_for("locality", state))
            self.assertEqual(elapsed, 0.75 if index == 0 else 0)
            state["observation"] += 1
        self.assertEqual(len(model.calls), 2)

        decision, elapsed = model(state, landscape)
        self.assertEqual(elapsed, 0.125)
        self.assertEqual(decision,
                         {"observation": state["observation"], "activation": "b", "worker": "w1"})
        first, retry, renewal = model.calls
        self.assertEqual(first["response"], {"priority": "invalid"})
        self.assertIn("supported priority", first["rejection"])
        self.assertEqual(first["elapsed_s"], 0.25)
        self.assertEqual(retry["elapsed_s"], 0.5)
        self.assertEqual(retry["prompt_tokens"], 100)
        self.assertEqual(retry["response_tokens"], 25)
        self.assertEqual(renewal["previous_decision"], dispatch_for("locality", state))
        self.assertEqual(renewal["decision"], decision)
        self.assertTrue(renewal["changed_next_pair"])
        json.dumps(model.calls, allow_nan=False)

        landscape.delays["b", "w0"] = math.inf
        landscape.delays["b", "w1"] = math.inf
        state["idle"].reverse()
        self.assertEqual(model(state, landscape), (dispatch_for("locality", state), 0))
        self.assertEqual(renewal["snapshot"]["idle"], ["w1", "w0"])

    def test_transport_failure_reports_and_records_bounded_attempts(self):
        def ask(*args, **kwargs):
            raise RuntimeError("model unavailable")

        ticks = iter([0, 1, 0, 2, 0, 3])
        model = make_policy(MODEL, ask=ask, clock=lambda: next(ticks))
        with self.assertRaisesRegex(RuntimeError, "three attempts: model unavailable"):
            model(observation(), Landscape())
        self.assertEqual([call["elapsed_s"] for call in model.calls], [1, 2, 3])
        self.assertEqual([call["rejection"] for call in model.calls], ["model unavailable"] * 3)
        self.assertTrue(all(call["decision"] is None for call in model.calls))

    def test_invalid_factory_arguments_are_visible_at_the_entry_point(self):
        with self.assertRaisesRegex(ValueError, "unknown simulation policy"):
            make_policy("unknown")
        for horizon in (0, -1, True, 4.5):
            with self.subTest(horizon=horizon):
                with self.assertRaisesRegex(ValueError, "horizon"):
                    make_policy(MODEL, horizon)
