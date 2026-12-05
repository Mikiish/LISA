"""Verify virtual completion order and calibration with the native workers."""

import json
import os
from pathlib import Path
import unittest
from unittest.mock import patch

from lisa.driver import Execution, local_decision, replay
from lisa.fixture import Fixture, load_fixture
from lisa.kernel import KernelError
from lisa.language import parse
from lisa.oracle import block
from lisa.sim_clock import Landscape, cost_key
from lisa.simulation import calibrate, simulate
from lisa.workers import Tensor, WorkerPool


ROOT = Path(__file__).resolve().parents[1]
WORKER = ROOT / "build/lisa-worker"


class FixedLandscape:
    def __init__(self, durations):
        self.now = 0.0
        self.durations = durations

    def schedule(self, job, worker):
        duration = self.durations[worker]
        return {"finish": self.now + duration, "compute_s": duration,
                "transfer_s": 0.0, "bytes": 0}


def choose_first(observation, landscape):
    return local_decision(observation, "deterministic"), 0.0


@unittest.skipUnless(os.name == "posix", "the native GGML worker runs under Linux / WSL")
class SimulationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not WORKER.is_file():
            raise RuntimeError("run bash scripts/build-worker.sh before these tests")
        path = ROOT / "examples/block.lisa"
        cls.source = path.read_bytes()
        cls.program = parse(cls.source.decode(), str(path))
        cls.fixture = load_fixture(ROOT / "examples/block-five.json", cls.program)

    def execution(self, count=5):
        fixture = Fixture(self.fixture.parameters, {"demo": self.fixture.streams["demo"][:count]})
        return Execution(self.program, fixture, 2, self.source)

    def check_replay(self, execution, count):
        runs = replay(self.program, self.source, json.loads(json.dumps(execution.trace)))
        self.assertEqual(runs["demo"]["frontier"], count)

    def test_charged_consultation_dispatches_before_publishing_a_waiting_reply(self):
        reports = {}
        outputs = {}
        for charge in (False, True):
            with self.subTest(charge=charge), WorkerPool(WORKER) as pool:
                execution = self.execution(count=1)
                observations = []

                def choose(observation, landscape):
                    observations.append((observation, landscape.now))
                    elapsed = 5.0 if len(observations) == 3 else 0.0
                    return choose_first(observation, landscape)[0], elapsed

                reports[charge] = simulate(
                    execution, pool, FixedLandscape({"w0": 1.0, "w1": 1.0}), choose, charge
                )
                outputs[charge] = execution.outputs()
                observation, now = observations[2]
                self.assertEqual(now, 1.0)
                first, second, completion = reports[charge]["timeline"][2:5]
                self.assertEqual(observation["busy"], {"w0": first["activation"]})
                self.assertEqual((first["event"], second["event"], completion["event"]),
                                 ("dispatch", "dispatch", "complete"))
                self.assertEqual(completion["activation"], first["activation"])
                self.assertEqual(second["time_s"], 6.0 if charge else 1.0)
                self.assertEqual(completion["finish_s"], 2.0)
                self.assertEqual(completion["time_s"], 6.0 if charge else 2.0)
                self.check_replay(execution, 1)

        self.assertEqual(outputs[True], outputs[False])
        self.assertEqual(reports[True]["consultation_s"], 5.0)
        self.assertEqual(reports[False]["consultation_s"], 5.0)
        self.assertEqual(reports[True]["charged_consultation_s"], 5.0)
        self.assertEqual(reports[False]["charged_consultation_s"], 0.0)
        self.assertGreater(reports[True]["makespan_s"], reports[False]["makespan_s"])

    def test_virtual_replies_follow_finish_times_and_submission_order_for_ties(self):
        for duration, winner in [(2.0, "w1"), (1.0, "w0")]:
            with self.subTest(duration=duration), WorkerPool(WORKER) as pool:
                execution = self.execution(count=1)
                report = simulate(execution, pool, FixedLandscape({"w0": duration, "w1": 1.0}),
                                  choose_first, charge_calls=False)
                timeline = report["timeline"]
                first_completion = next(i for i, event in enumerate(timeline)
                                        if event["event"] == "complete" and event["time_s"] > duration)
                self.assertEqual(timeline[first_completion]["worker"], winner)
                self.assertEqual([(e["event"], e["activation"], e["worker"]) for e in timeline],
                                 [(e["event"], e["activation"], e["worker"])
                                  for e in execution.trace["events"]
                                  if e["event"] in ("dispatch", "complete")])
                self.check_replay(execution, 1)

    def test_calibration_covers_concrete_shapes_and_retains_native_outputs(self):
        execution = self.execution()
        with WorkerPool(WORKER) as pool, patch.object(pool, "submit", wraps=pool.submit) as submit:
            costs = calibrate(execution, pool, repeats=2)
        keys = set()

        def capture(observation, event):
            job = next(row for row in observation["ready"] if row["activation"] == event["activation"])
            keys.add(cost_key(job))

        replay(self.program, self.source, execution.trace, inspect_dispatch=capture)
        self.assertEqual(costs.keys(), keys)
        self.assertTrue(all(value > 0 for value in costs.values()))
        self.assertEqual(submit.call_count, 135 + 2 * len(keys))
        actual = execution.outputs()["demo"]["output"]
        expected = block(self.fixture, "demo")["output"]
        for actual_row, expected_row in zip(actual, expected, strict=True):
            for value, reference in zip(actual_row, expected_row, strict=True):
                self.assertLessEqual(abs(value - reference), 1e-5 + 1e-4 * abs(reference))

        for scenario in ("A", "B", "C", "D"):
            with self.subTest(scenario=scenario), WorkerPool(WORKER) as pool:
                simulation = self.execution()
                report = simulate(simulation, pool, Landscape(scenario, costs),
                                  choose_first, charge_calls=False)
                self.assertEqual(simulation.outputs(), execution.outputs())
                self.assertEqual((report["dispatches"], report["completions"]), (135, 135))
                self.assertEqual(report["transfer_bytes"], report["traffic"]["cross_worker_bytes"])
                self.assertEqual(report["makespan_s"], report["timeline"][-1]["time_s"])
                self.assertGreater(report["transfer_bytes"], 0)
                self.assertGreater(report["transfer_s"], 0.0)
                self.check_replay(simulation, 5)

    def test_wrong_native_reply_shape_is_a_terminal_kernel_failure(self):
        execution = self.execution(count=1)
        with WorkerPool(WORKER) as pool, patch.object(
            pool, "receive", return_value=(0, Tensor((1,), (0.0,)))
        ):
            with self.assertRaisesRegex(KernelError, "expected tensor shape"):
                simulate(execution, pool, FixedLandscape({"w0": 1.0, "w1": 1.0}),
                         choose_first, charge_calls=False)
        event = execution.trace["events"][-1]
        self.assertEqual((event["event"], event["worker"]), ("failure", "w0"))


if __name__ == "__main__":
    unittest.main()
