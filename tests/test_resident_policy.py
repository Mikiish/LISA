import json
import math
import unittest

from lisa.resident_policy import HORIZON, MODEL, make_policy


def _option(activation, worker, remote, finish, *, head=None, t=0):
    return {
        "activation": activation, "worker": worker, "remote_bytes": remote,
        "finish_s": finish, "head": head, "owner": "w0" if head else None, "t": t,
        "op": "scaled_dot" if head else "linear", "snapshot_bytes": remote if head else 0,
        "owner_release_s": 0.1 if head and remote else 0,
        "values": ["PRIVATE_TENSOR"],
    }


def _observation(revision):
    return {"observation": revision, "idle": ["w0", "w1"],
            "ready": [{"values": ["PRIVATE_TENSOR"]}]}


TELEMETRY = {"now_s": 0, "queue_wait_s": math.inf, "schedule": "FUTURE_LINK"}
HEAD = "block.attn.h0"


class ResidentPolicyTests(unittest.TestCase):
    def test_controls_choose_between_minimum_bytes_and_earliest_finish(self):
        state = _observation(1)
        options = [_option("a", "w1", 0, 3), _option("a", "w0", 0, 3),
                   _option("b", "w1", 32, 1, head=HEAD)]
        for name, pair in (("locality", ("a", "w0")), ("earliest", ("b", "w1"))):
            with self.subTest(name=name):
                policy = make_policy(name)
                self.assertEqual(policy.choose(state, [], TELEMETRY), (None, 0.0))
                self.assertEqual(policy.choose(state, options, TELEMETRY), (pair, 0.0))
                self.assertEqual(policy.accepted_dispatches, 0)
                with self.assertRaisesRegex(ValueError, "outstanding policy choice"):
                    policy.accept(_observation(2), pair)
                policy.accept(state, pair)
                with self.assertRaisesRegex(ValueError, "outstanding policy choice"):
                    policy.accept(state, pair)
                self.assertEqual(policy.accepted_dispatches, 1)
                self.assertEqual(policy.calls, [])

    def test_earliest_can_queue_across_a_cut(self):
        policy = make_policy("earliest")
        options = [_option("a", "w0", 32, math.inf), _option("b", "w1", 16, math.inf)]
        self.assertEqual(policy.choose(_observation(1), options, TELEMETRY), (("b", "w1"), 0))

    def test_h16_only_renews_on_accepted_dispatches_and_keeps_retry_cost(self):
        focus = "focus:" + HEAD
        replies = iter([{"priority": "focus:blocked"}, {"priority": focus}, {"priority": "locality"}])
        ticks = iter([1, 1.25, 2, 2.5, 3, 3.125])
        local = _option("a", "w0", 0, 2)
        head = _option("b", "w1", 32, 3, head=HEAD)
        blocked = _option("c", "w1", 64, math.inf, head="blocked")

        def ask(model, prompt, schema, *, context_usage):
            self.assertEqual(model, MODEL)
            self.assertEqual(schema["properties"]["priority"]["enum"],
                             ["locality", "earliest", "shared", focus])
            self.assertNotIn("PRIVATE_TENSOR", prompt)
            self.assertNotIn("FUTURE_LINK", prompt)
            self.assertNotIn("observation", prompt)
            snapshot = json.loads(prompt.splitlines()[1])
            self.assertIsNone(snapshot["telemetry"]["queue_wait_s"])
            self.assertEqual(snapshot["choices"][focus]["snapshot_B"], 32)
            context_usage.append((100, 25))
            return next(replies)

        policy = make_policy(MODEL, ask=ask, clock=ticks.__next__)
        for index in range(HORIZON):
            state = _observation(10 + 3 * index)
            self.assertEqual(policy.choose(state, [], TELEMETRY), (None, 0))
            options = [local, blocked] if index == 1 else [local, head, blocked]
            decision, elapsed = policy.choose(state, options, TELEMETRY)
            self.assertEqual(decision, ("a", "w0") if index == 1 else ("b", "w1"))
            self.assertEqual(elapsed, 0.75 if index == 0 else 0)
            self.assertEqual(policy.accepted_dispatches, index)
            policy.accept(state, decision)

        state = _observation(100)
        decision, elapsed = policy.choose(state, [local, head, blocked], TELEMETRY)
        self.assertEqual((decision, elapsed), (("a", "w0"), 0.125))
        policy.accept(state, decision)
        first, retry, renewal = policy.calls
        self.assertEqual([call["accepted_before"] for call in policy.calls], [0, 0, HORIZON])
        self.assertEqual([call["attempt"] for call in policy.calls], [1, 2, 1])
        self.assertIn("supported priority", first["rejection"])
        self.assertEqual(retry["decision"], ["b", "w1"])
        self.assertEqual(retry["prompt_tokens"], 100)
        self.assertEqual(retry["response_tokens"], 25)
        self.assertEqual(renewal["previous_decision"], ["b", "w1"])
        self.assertTrue(renewal["changed_next_pair"])
        self.assertEqual(policy.pilot_wall_s, 0.875)
        json.dumps(policy.calls, allow_nan=False)

    def test_all_failures_are_measured_without_accepting_a_dispatch(self):
        def ask(*args, **kwargs):
            raise RuntimeError("model unavailable")

        ticks = iter([0, 1, 0, 2, 0, 3])
        policy = make_policy(MODEL, ask=ask, clock=ticks.__next__)
        with self.assertRaisesRegex(RuntimeError, "three attempts: model unavailable"):
            policy.choose(_observation(1), [_option("a", "w0", 0, 1)], TELEMETRY)
        self.assertEqual(policy.accepted_dispatches, 0)
        self.assertEqual(policy.pilot_wall_s, 6)
        self.assertEqual([call["elapsed_s"] for call in policy.calls], [1, 2, 3])
        self.assertEqual([call["rejection"] for call in policy.calls], ["model unavailable"] * 3)

    def test_full_frontier_prompt_fits_real_transport_budget(self):
        def ask(model, prompt, schema, *, context_usage):
            self.assertLessEqual(len(prompt.encode()) + len(json.dumps(schema).encode()), 3000)
            self.assertEqual(len(schema["properties"]["priority"]["enum"]), 7)
            return {"priority": "earliest"}

        options = [_option(str(i), "w1", 192, 123.4583748732, head=f"block.attn.h{i}")
                   for i in range(4)]
        options.append(_option("shared", "w0", 0, 123.45837513))
        telemetry = {"now_s": 123.456789, "regime": "normal", "rate_Bps": 50_000_000,
                     "latency_s": 0.000123456, "speeds": {"w0": 1.0, "w1": 3.0},
                     "queue_work_B": 3456.789012345, "queue_wait_s": 0.000135421}
        policy = make_policy(MODEL, ask=ask)
        decision, _ = policy.choose(_observation(12345678), options, telemetry)
        self.assertEqual(decision, ("0", "w1"))

    def test_unknown_policy_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "unknown resident simulation policy"):
            make_policy("unknown")


if __name__ == "__main__":
    unittest.main()
