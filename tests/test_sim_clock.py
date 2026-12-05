import json
import math
import unittest

from lisa.sim_clock import Landscape, cost_key


def mlp_gate():
    return {"instance": "block.mlp", "rule": "gate", "op": "linear", "shape": [12],
            "inputs": [{"location": "w0", "shape": [8]},
                       {"location": "host", "shape": [12, 8]}]}


class ClockTests(unittest.TestCase):
    def setUp(self):
        self.job = mlp_gate()
        self.costs = {cost_key(self.job): 1.0}

    def test_signature_is_independent_of_location_and_preserves_input_order(self):
        job = mlp_gate()
        job["inputs"][0]["location"] = "w1"
        self.assertEqual(cost_key(job), cost_key(self.job))
        job["inputs"].reverse()
        self.assertNotEqual(cost_key(job), cost_key(self.job))

    def test_distinct_latency_per_remote_nonempty_operand_and_shared_fifo(self):
        job = {"op": "concat", "shape": [4], "inputs": [
            {"location": "w0", "shape": [2]}, {"location": "w0", "shape": [2]},
            {"location": "w0", "shape": [0]}]}
        clock = Landscape("A", {cost_key(job): 1})
        ahead = clock.schedule(job, "w1")
        reverse = {**job, "inputs": [{**arg, "location": "w1"} for arg in job["inputs"]]}
        behind = clock.schedule(reverse, "w0")
        self.assertEqual((ahead["operands"], ahead["bytes"]), (2, 16))
        self.assertEqual(ahead["transfer_s"], (16 + 2 * 8) / 512)
        self.assertEqual(behind["queue_wait_s"], ahead["transfer_s"])
        self.assertEqual(behind["finish"], 1 + 2 * ahead["transfer_s"])

    def test_cut_mid_latency_keeps_partial_service_and_queued_traffic(self):
        clock = Landscape("D", self.costs)
        clock.now = 9 - 4 / 512
        # Four of the eight bytes of latency service elapse before the cut.
        first = clock.schedule(self.job, "w1")
        self.assertEqual(first["finish"], 22 + (4 + 32) / 512 + 0.25)
        clock.now = 9
        self.assertEqual(clock.telemetry()["queue_work_B"], 36)
        self.assertTrue(math.isinf(clock.estimate(self.job, "w1")))
        json.dumps(clock.telemetry(), allow_nan=False)
        reverse = mlp_gate()
        reverse["inputs"][0]["location"] = "w1"
        second = clock.schedule(reverse, "w0")
        self.assertEqual(second["queue_wait_s"], 13 + 36 / 512)
        self.assertEqual(second["finish"], 22 + (36 + 40) / 512 + 1)
        clock.now = 21
        self.assertEqual(clock.telemetry()["queue_work_B"], 76)
        clock.now = 22 + 36 / 512
        self.assertEqual(clock.telemetry()["queue_work_B"], 40)
        clock.now = 22 + 76 / 512
        self.assertEqual(clock.telemetry()["queue_work_B"], 0)

    def test_causal_prediction_never_leaks_future_regime_through_the_fifo(self):
        clocks = [Landscape("D", self.costs, variant=v) for v in (0, 1)]
        finishes = []
        for clock in clocks:
            clock.now = 8.95
            finishes.append(clock.schedule(self.job, "w1")["finish"])
            clock.now = 8.99
        self.assertNotEqual(*finishes)
        self.assertEqual(clocks[0].telemetry(), clocks[1].telemetry())
        self.assertEqual(clocks[0].estimate(self.job, "w1"), clocks[1].estimate(self.job, "w1"))
        for clock in clocks:
            clock.now = 9
        self.assertTrue(math.isinf(clocks[0].estimate(self.job, "w1")))
        self.assertTrue(math.isfinite(clocks[1].estimate(self.job, "w1")))

    def test_mlp_gate_placement_crosses_over_on_loss_and_recovery(self):
        clock = Landscape("D", self.costs)
        def preferred():
            return min(clock.speeds, key=lambda worker: clock.estimate(self.job, worker))

        self.assertEqual(preferred(), "w1")  # Moving 32 B buys a 4x faster linear.
        clock.now = 9
        self.assertEqual(preferred(), "w0")
        clock.now = 22
        self.assertEqual(preferred(), "w1")

    def test_speed_inversion_and_shared_time_scale(self):
        clocks = [Landscape("B", self.costs, fast_worker=w) for w in ("w0", "w1")]
        for fast, clock in zip(("w0", "w1"), clocks):
            self.assertEqual(min(clock.speeds, key=lambda w: clock.estimate(self.job, w)), fast)
        base, scaled = (Landscape("C", self.costs, scale=s) for s in (1, 7))
        for clock in (base, scaled):
            clock.now = 9 * clock.scale
        costs = [clock.schedule(self.job, "w1") for clock in (base, scaled)]
        self.assertEqual(costs[0]["transfer_s"], (8 + 32) / 4)
        for field in ("finish", "compute_s", "transfer_s"):
            self.assertAlmostEqual(costs[1][field], 7 * costs[0][field])
        self.assertEqual(costs[0]["bytes"], costs[1]["bytes"])

    def test_empty_remote_or_host_only_operand_needs_no_service_during_cut(self):
        job = {"op": "append", "shape": [1, 8], "inputs": [
            {"location": "w0", "shape": [0, 8]}, {"location": "host", "shape": [8]}]}
        clock = Landscape("D", {cost_key(job): 1})
        clock.now = 9
        self.assertEqual(clock.estimate(job, "w1"), 0.25)
        reservation = clock.schedule(job, "w1")
        self.assertEqual(reservation["transfer_s"], 0)
        self.assertEqual(reservation["finish"], 9.25)
        json.dumps(clock.describe(), allow_nan=False)


if __name__ == "__main__":
    unittest.main()
