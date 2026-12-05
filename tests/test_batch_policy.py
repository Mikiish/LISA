import json
import math
import unittest

from lisa.sim_clock import Landscape, cost_key
from lisa.sim_policy import MODEL, make_policy


def job(activation, width, location="w0", *, run="stream-one", t=0):
    return {"activation": activation, "op": "linear", "shape": [width],
            "rule": "gate", "run": run, "t": t,
            "inputs": [{"location": location, "shape": [width]}]}


def landscape(scenario, *measurements):
    return Landscape(scenario, {cost_key(task): seconds for task, seconds in measurements})


class BatchPolicyTests(unittest.TestCase):
    def policy(self, *, early_link=True, responses=None):
        requests = []

        def ask(model, prompt, schema, *, context_usage):
            requests.append(prompt)
            context_usage.append((100, 25))
            return {"priority": "earliest"} if responses is None else next(responses)

        return make_policy(MODEL, ask=ask, clock=lambda: 0.0, early_link=early_link), requests

    def dispatch(self, policy, clock, revision, *ready, idle=("w0", "w1"), busy=None):
        observation = {"observation": revision, "ready": ready, "idle": idle,
                       "busy": {} if busy is None else busy}
        decision, elapsed = policy(observation, clock)
        self.assertEqual(elapsed, 0)
        self.assertEqual(decision["observation"], revision)
        return decision["activation"], decision["worker"]

    def test_worker_changes_on_cut_and_recovery_with_new_lease(self):
        gate = job("g", 8)
        clock = landscape("D", (gate, 1))
        policy, prompts = self.policy()

        self.assertEqual(self.dispatch(policy, clock, 1, gate), ("g", "w1"))
        clock.now = 9
        self.assertEqual(self.dispatch(policy, clock, 2, gate), ("g", "w0"))
        clock.now = 22
        self.assertEqual(self.dispatch(policy, clock, 3, gate), ("g", "w1"))
        for revision in range(4, 20):
            task = job(f"g-{revision}", 8, run=f"stream-{revision % 4}", t=revision)
            self.dispatch(policy, clock, revision, task)

        self.assertEqual([(call["observation"], call["renewal_reason"]) for call in policy.calls],
                         [(1, "initial"), (2, "link"), (3, "link"), (19, "horizon")])
        first, cut, recovery, horizon = policy.calls
        self.assertNotIn("link_certificate", first)
        self.assertNotIn("link_certificate", horizon)
        certificate = cut["link_certificate"]
        self.assertEqual(certificate, {
            "observation": 2, "lease_remaining": 15, "queue_work_B": 0.0,
            "previous_regime": "good", "previous_rate_Bps": 512,
            "current_regime": "down", "current_rate_Bps": 0.0,
            "previous_pair": {"activation": "g", "worker": "w1", "delay_s": 0.25 + 40 / 512},
            "current_pair": {"activation": "g", "worker": "w0", "delay_s": 1.0},
            "change": "worker",
        })
        self.assertEqual(recovery["link_certificate"]["previous_pair"], certificate["current_pair"])
        self.assertEqual(recovery["link_certificate"]["current_pair"], certificate["previous_pair"])
        self.assertEqual(recovery["link_certificate"]["lease_remaining"], 15)
        self.assertTrue(all("link_certificate" not in prompt for prompt in prompts))
        json.dumps(policy.calls, allow_nan=False)

    def test_inoperative_degradation_is_retested_on_a_later_frontier(self):
        remote = job("remote", 1)
        local = job("local", 4, "w1", run="stream-two")
        slower_remote = job("slower-remote", 4)
        clock = landscape("C", (remote, 1), (local, 7))
        policy, _ = self.policy()
        self.dispatch(policy, clock, 1, local, idle=("w1",))

        clock.now = 9 * clock.unit_s
        self.assertEqual(self.dispatch(policy, clock, 2, slower_remote, local, idle=("w1",)),
                         ("local", "w1"))
        self.assertEqual(len(policy.calls), 1)
        self.assertEqual(self.dispatch(policy, clock, 3, remote, local, idle=("w1",)), ("local", "w1"))

        certificate = policy.calls[-1]["link_certificate"]
        self.assertEqual(certificate["change"], "activation")
        self.assertEqual(certificate["lease_remaining"], 14)
        self.assertEqual(certificate["previous_pair"], {
            "activation": "remote", "worker": "w1", "delay_s": 1 + 12 / 128,
        })
        self.assertEqual(certificate["current_pair"], {
            "activation": "local", "worker": "w1", "delay_s": 7,
        })
        # Without the rate-dependent latency, the remote job would still win.
        self.assertEqual(clock.estimate(remote, "w1"), 13)

    def test_certificate_uses_current_backlog_for_both_capacities(self):
        remote = job("remote", 8)
        local = job("local", 4, "w1")
        queued = job("queued", 8, "w1")
        clock = landscape("D", (remote, 1), (local, 3))
        policy, _ = self.policy()
        self.dispatch(policy, clock, 1, remote, local, idle=("w1",))
        clock.now = 9 * clock.unit_s - 4 / 256
        clock.schedule(queued, "w0")
        clock.now = 9 * clock.unit_s
        self.dispatch(policy, clock, 2, remote, local, idle=("w1",), busy={"w0": "queued"})

        certificate = policy.calls[-1]["link_certificate"]
        self.assertEqual(certificate["queue_work_B"], 36)
        self.assertEqual(certificate["previous_pair"]["delay_s"], 0.25 + (36 + 40) / 256)
        self.assertEqual(certificate["current_pair"]["delay_s"], 0.75)
        self.assertEqual(policy.calls[0]["snapshot"]["telemetry"]["queue_work_B"], 0)

    def test_new_jobs_workers_and_recovered_link_need_no_extra_call(self):
        old = job("old", 4, "host")
        new = job("new", 1, "host", run="stream-two")
        clock = landscape("D", (old, 4), (new, 1))
        policy, _ = self.policy()
        self.assertEqual(self.dispatch(policy, clock, 1, old), ("old", "w1"))
        clock.now = 9 * clock.unit_s
        self.assertEqual(self.dispatch(policy, clock, 2, new, idle=("w0",)), ("new", "w0"))
        clock.now = 22 * clock.unit_s
        self.assertEqual(self.dispatch(policy, clock, 3, new), ("new", "w1"))
        self.assertEqual([call["renewal_reason"] for call in policy.calls], ["initial"])

    def test_no_inversion_if_link_leaves_no_finite_pair(self):
        remote = job("remote", 8)
        clock = landscape("D", (remote, 1))
        policy, _ = self.policy()
        self.dispatch(policy, clock, 1, remote, idle=("w1",))
        clock.now = 9
        # The existing work-conserving fallback can still dispatch during a cut.
        self.assertEqual(self.dispatch(policy, clock, 2, remote, idle=("w1",)), ("remote", "w1"))
        self.assertEqual(len(policy.calls), 1)

    def test_expiration_precedes_link_inversion(self):
        gate = job("g", 8)
        clock = landscape("D", (gate, 1))
        policy, _ = self.policy()
        for revision in range(1, 17):
            self.dispatch(policy, clock, revision, gate)

        clock.now = 9
        self.assertEqual(self.dispatch(policy, clock, 17, gate), ("g", "w0"))
        self.dispatch(policy, clock, 18, gate)
        self.assertEqual([(call["observation"], call["renewal_reason"]) for call in policy.calls],
                         [(1, "initial"), (17, "horizon")])
        self.assertNotIn("link_certificate", policy.calls[-1])

    def test_stable_link_preserves_fixed_policy_calls_and_prompts(self):
        first = job("first", 8)
        clock = landscape("B", (first, 1))
        fixed, fixed_prompts = self.policy(early_link=False)
        adaptive, adaptive_prompts = self.policy()
        for revision in range(1, 34):
            task = job(f"g-{revision}", 8, run=f"stream-{revision % 3}", t=revision)
            self.assertEqual(self.dispatch(fixed, clock, revision, task),
                             self.dispatch(adaptive, clock, revision, task))
        self.assertEqual([call["observation"] for call in fixed.calls], [1, 17, 33])
        self.assertEqual(adaptive_prompts, fixed_prompts)
        self.assertEqual([call["renewal_reason"] for call in adaptive.calls],
                         ["initial", "horizon", "horizon"])
        self.assertEqual([{key: value for key, value in call.items() if key != "renewal_reason"}
                          for call in adaptive.calls], fixed.calls)

    def test_rejected_link_attempt_keeps_trigger_and_single_renewal(self):
        gate = job("g", 8)
        clock = landscape("D", (gate, 1))
        policy, _ = self.policy(responses=iter([{"priority": "earliest"}, {},
                                                {"priority": "earliest"}]))
        self.dispatch(policy, clock, 1, gate)
        clock.now = 9
        self.dispatch(policy, clock, 2, gate)
        self.dispatch(policy, clock, 3, gate)

        _, rejected, accepted = policy.calls
        self.assertEqual((rejected["attempt"], accepted["attempt"]), (1, 2))
        self.assertEqual(rejected["renewal_reason"], "link")
        self.assertEqual(accepted["renewal_reason"], "link")
        self.assertEqual(rejected["link_certificate"], accepted["link_certificate"])
        self.assertIsNotNone(rejected["rejection"])
        self.assertIsNone(accepted["rejection"])

    def test_early_option_is_limited_to_h16(self):
        for name, horizon, option in ((MODEL, 16, 1), (MODEL, 4, True), ("earliest", 16, True)):
            with self.subTest(name=name, horizon=horizon, option=option):
                with self.assertRaisesRegex(ValueError, "early_link"):
                    make_policy(name, horizon, early_link=option)


class RepeatedOutageTests(unittest.TestCase):
    def setUp(self):
        self.transfer = job("g", 8000)
        self.costs = {cost_key(self.transfer): 1.0}

    def test_fifo_resumes_service_between_outages_and_drains(self):
        clock = Landscape("D", self.costs, variant=2)
        clock.now = 13 - 4 / 512
        timing = clock.schedule(self.transfer, "w1")
        delivery = 108 + 6404 / 512
        self.assertEqual(timing["finish"], delivery + 0.25)
        expected = [(13, 28, 32004), (53, 68, 19204), (93, 108, 6404)]
        for start, stop, backlog in expected:
            for time in (start, stop - 1):
                clock.now = time
                telemetry = clock.telemetry()
                self.assertEqual((telemetry["regime"], telemetry["rate_Bps"]), ("down", 0))
                self.assertEqual(telemetry["queue_work_B"], backlog)
                self.assertIsNone(telemetry["queue_wait_s"])
            clock.now = stop
            telemetry = clock.telemetry()
            self.assertEqual((telemetry["regime"], telemetry["rate_Bps"]), ("good", 512))
            self.assertEqual(telemetry["queue_work_B"], backlog)
            self.assertEqual(telemetry["queue_wait_s"], backlog / 512)
        clock.now = delivery
        self.assertEqual(clock.telemetry()["queue_work_B"], 0)

    def test_future_outage_cannot_be_inferred_from_telemetry_or_estimates(self):
        clocks = [Landscape("D", self.costs, variant=v) for v in (1, 2)]
        finishes = []
        for clock in clocks:
            clock.now = 52
            finishes.append(clock.schedule(self.transfer, "w1")["finish"])
            clock.now = 53 - 1 / 512

        self.assertGreater(finishes[1], finishes[0])
        self.assertEqual(clocks[0].telemetry(), clocks[1].telemetry())
        self.assertEqual(clocks[0].estimate(self.transfer, "w1"),
                         clocks[1].estimate(self.transfer, "w1"))
        for clock in clocks:
            clock.now = 53
        self.assertTrue(math.isfinite(clocks[0].estimate(self.transfer, "w1")))
        self.assertTrue(math.isinf(clocks[1].estimate(self.transfer, "w1")))

    def test_repeated_outages_are_d_only_and_scale_with_kernel_cost(self):
        for scenario in ("A", "B", "C"):
            with self.subTest(scenario=scenario):
                with self.assertRaisesRegex(ValueError, "variant"):
                    Landscape(scenario, self.costs, variant=2)

        single = Landscape("D", self.costs, variant=1, scale=2, fast_worker="w0").describe()
        repeated = Landscape("D", self.costs, variant=2, scale=2, fast_worker="w0").describe()
        self.assertEqual(repeated["calendar"][:3], single["calendar"])
        self.assertEqual([phase["start_s"] for phase in repeated["calendar"]],
                         [0, 26, 56, 106, 136, 186, 216])
        self.assertEqual(repeated["speeds"], single["speeds"])
