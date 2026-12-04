"""End-to-end tests, run under Linux after scripts/build-worker.sh."""

import json
import os
from pathlib import Path
import signal
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from lisa.driver import Execution, local_decision, replay
from lisa.fixture import Fixture, demo, load_fixture
from lisa.kernel import KernelError
from lisa.language import parse
from lisa.oracle import attention
from lisa.workers import Tensor, WorkerPool


ROOT = Path(__file__).resolve().parents[1]
SOURCE = (ROOT / "examples/attention.lisa").read_bytes()
PROGRAM = parse(SOURCE.decode(), "examples/attention.lisa")
WORKER = ROOT / "build/lisa-worker"


class DeadlinePool(WorkerPool):
    """A broken dependency must fail the controlled overlap test instead of hanging."""

    def receive(self, timeout=5):
        result = super().receive(timeout)
        if result is None:
            raise AssertionError("timed out waiting for an admissible worker result")
        return result


@unittest.skipUnless(os.name == "posix", "the native GGML worker runs under Linux / WSL")
class AcceptanceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not WORKER.is_file():
            raise RuntimeError("run bash scripts/build-worker.sh before the acceptance tests")

    def check_results(self, fixture, result):
        self.assertEqual(set(result), set(fixture.streams))
        for run in fixture.streams:
            expected = attention(fixture, run)
            actual = result[run]["output"]
            self.assertEqual(len(expected), len(actual))
            for t, (want, got) in enumerate(zip(expected, actual)):
                self.assertEqual(len(want), len(got))
                for j, (reference, observed) in enumerate(zip(want, got)):
                    self.assertLessEqual(abs(observed - reference), 1e-5 + 1e-4 * abs(reference),
                                         msg=f"{run} output[{t},{j}] {observed} vs {reference}")

    def compute(self, fixture, policy="deterministic", window=2):
        execution = Execution(PROGRAM, fixture, window, SOURCE)
        with DeadlinePool(WORKER) as pool:
            self.assertEqual(len(set(pool.pids)), 2)
            outputs = execution.run(pool, policy)
        self.check_results(fixture, outputs)
        restored = replay(PROGRAM, SOURCE, json.loads(json.dumps(execution.trace)))
        self.assertEqual({name: row["frontier"] for name, row in restored.items()},
                         {name: len(xs) for name, xs in fixture.streams.items()})
        return outputs, execution

    def test_reference_and_opposite_placements(self):
        fixture = demo(PROGRAM)
        for placement in ("deterministic", "keys-first", "values-first"):
            with self.subTest(placement=placement):
                _, execution = self.compute(fixture, placement)
                if placement == "deterministic":
                    _, repeated = self.compute(fixture, placement)
                    self.assertEqual(execution.trace, repeated.trace)
                    continue
                jobs = {e["activation"]: e["worker"] for e in execution.trace["events"]
                        if e["event"] == "dispatch"}
                self.assertEqual(jobs["demo:0:v"], "w1" if placement == "keys-first" else "w0")
                self.assertNotEqual(jobs["demo:0:weights"], jobs["demo:0:output"])
                self.assertGreater(execution.transfers, 0)

    def test_interleaved_and_empty_streams(self):
        base = demo(PROGRAM)
        xs = base.streams["demo"]
        fixture = Fixture(base.parameters, {"normal": xs, "reverse": list(reversed(xs)),
                                            "empty": [], "single": xs[:1]})
        outputs, execution = self.compute(fixture, window=1)
        self.assertEqual(outputs["empty"]["output"], [])
        self.assertNotEqual(outputs["normal"]["output"][0], outputs["reverse"]["output"][0])
        admissions = [(e["run"], e["t"]) for e in execution.trace["events"] if e["event"] == "offer"]
        self.assertLess(admissions.index(("reverse", 0)), admissions.index(("normal", 1)))

    def test_two_token_trace_from_language_guide(self):
        data = {
            "parameters": {
                "Wq": [0] * 24, "Wk": [0] * 24,
                "Wv": [2, 6, 0, 0, 0, 0, 0, 0, 4, 8, 0, 0, 0, 0, 0, 0],
            },
            "runs": {"trace": [[1, 0, 0, 0, 0, 0, 0, 0], [0, 1, 0, 0, 0, 0, 0, 0]]},
        }
        with TemporaryDirectory() as directory:
            path = Path(directory) / "trace.json"
            path.write_text(json.dumps(data), encoding="utf-8")
            fixture = load_fixture(path, PROGRAM)
        outputs, _ = self.compute(fixture)
        self.assertEqual(outputs["trace"]["output"], [[2.0, 4.0], [4.0, 6.0]])

    def test_future_token_does_not_change_prefix(self):
        fixture = demo(PROGRAM)
        xs = fixture.streams["demo"]
        changed = Tensor(xs[-1].shape, tuple(-x + 2.0 for x in xs[-1].values))
        both = Fixture(fixture.parameters, {"original": xs, "altered": [*xs[:-1], changed]})
        outputs, _ = self.compute(both)
        original, altered = (outputs[name]["output"] for name in both.streams)
        self.assertEqual(original[:-1], altered[:-1])
        self.assertNotEqual(original[-1], altered[-1])

    def test_loss_of_idle_worker_is_attributed_to_its_process(self):
        execution = Execution(PROGRAM, demo(PROGRAM), 1, SOURCE)
        with DeadlinePool(WORKER) as pool:
            pid = pool.pids[1]
            os.kill(pid, signal.SIGKILL)
            os.waitid(os.P_PID, pid, os.WEXITED | os.WNOWAIT)
            # The first decision targets w0; it is the idle peer w1 that died.
            with self.assertRaises(KernelError):
                execution.run(pool)
        event = execution.trace["events"][-1]
        self.assertEqual((event["event"], event["worker"]), ("failure", "w1"))

    def test_worker_reply_with_wrong_shape_is_a_terminal_failure(self):
        execution = Execution(PROGRAM, demo(PROGRAM), 1, SOURCE)
        with DeadlinePool(WORKER) as pool, patch.object(
            pool, "receive", return_value=(0, Tensor((1,), (0.0,)))
        ):
            with self.assertRaisesRegex(KernelError, "expected tensor shape"):
                execution.run(pool)
        event = execution.trace["events"][-1]
        self.assertEqual((event["event"], event["worker"]), ("failure", "w0"))
        with self.assertRaisesRegex(KernelError, "expected tensor shape"):
            replay(PROGRAM, SOURCE, execution.trace)

    def test_independent_projections_can_finish_in_opposite_orders(self):
        fixture = demo(PROGRAM)
        for held_rule, free_rule in (("v", "scores"), ("q", "v")):
            with self.subTest(held_rule=held_rule), DeadlinePool(WORKER) as pool:
                execution = Execution(PROGRAM, fixture, 1, SOURCE)
                held, free = f"demo:0:{held_rule}", f"demo:0:{free_rule}"
                pid = pool.pids[1]
                os.kill(pid, signal.SIGSTOP)
                _, status = os.waitpid(pid, os.WUNTRACED)
                self.assertTrue(os.WIFSTOPPED(status))
                released = False

                def pilot(observation):
                    nonlocal released
                    if held in [a["activation"] for a in observation["ready"]]:
                        return {"observation": observation["observation"], "activation": held,
                                "worker": "w1"}
                    if not released and any(e["event"] == "complete" and e["activation"] == free
                                            for e in execution.trace["events"]):
                        self.assertEqual(observation["busy"].get("w1"), held)
                        os.kill(pid, signal.SIGCONT)
                        released = True
                    return local_decision(observation, "deterministic")

                try:
                    outputs = execution.run(pool, pilot=pilot)
                finally:
                    if not released:
                        os.kill(pid, signal.SIGCONT)
                self.assertTrue(released)
                self.check_results(fixture, outputs)
                done = [e["activation"] for e in execution.trace["events"] if e["event"] == "complete"]
                self.assertLess(done.index(free), done.index(held))


if __name__ == "__main__":
    unittest.main()
