"""Component examples on the two native FP32 workers, checked against batch math."""

from collections import Counter
import os
from pathlib import Path
import signal
import unittest
from unittest.mock import patch

from lisa.driver import Execution, replay
from lisa.fixture import Fixture, demo, load_fixture
from lisa.language import parse
from lisa.oracle import block
from lisa.workers import Tensor, WorkerPool


ROOT = Path(__file__).resolve().parents[1]
WORKER = ROOT / "build/lisa-worker"
H0 = ("block", "attn", "h0")
H1 = ("block", "attn", "h1")
MLP = ("block", "mlp")


def example(name):
    path = ROOT / f"examples/{name}.lisa"
    source = path.read_bytes()
    return parse(source.decode(), str(path)), source


def rule_at(program, path, local_name):
    rule, = (r for r in program.rules if r.instance_path == path and r.local_name == local_name)
    return rule


class DeadlinePool(WorkerPool):
    def receive(self, timeout=5):
        result = super().receive(timeout)
        if result is None:
            raise AssertionError("timed out waiting for a worker result")
        return result


@unittest.skipUnless(os.name == "posix", "the native GGML worker runs under Linux / WSL")
class BlockTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not WORKER.is_file():
            raise RuntimeError("run bash scripts/build-worker.sh before these tests")
        cls.program, cls.source = example("block")
        cls.fixture = load_fixture(ROOT / "examples/block-five.json", cls.program)

    def check_tensor(self, tensor, rows, shape):
        self.assertEqual(tensor.shape, shape)
        for actual, expected in zip(tensor.values, rows, strict=True):
            self.assertLessEqual(abs(actual - expected), 1e-5 + 1e-4 * abs(expected),
                                 f"{actual} vs {expected}")

    def check_block(self, fixture, execution):
        self.assertEqual(len(execution.program.states), 4)
        counts = Counter(e["activation"].rsplit(":", 1)[0] for e in execution.trace["events"]
                         if e["event"] == "dispatch")
        expected_counts = {}
        for run, tokens in fixture.streams.items():
            reference = block(fixture, run)
            # Inspect the retained event values so that checking private ports
            # and final states does not add outputs or jobs to the example.
            events = execution.runtime._runs[run].values
            for path, local, key in ((H0, "output", "h0"), (H1, "output", "h1"),
                                     (("block",), "residual", "residual"),
                                     (MLP, "output", "mlp"), (("block",), "output", "output")):
                target = rule_at(self.program, path, local).target
                for t, row in enumerate(reference[key]):
                    with self.subTest(run=run, t=t, port=target):
                        tensor = execution.tensors[events[t, target].id]
                        self.check_tensor(tensor, row, (len(row),))
            for path in (H0, H1):
                for name in ("keys", "values"):
                    rule = rule_at(self.program, path, name)
                    self.assertEqual((rule.advance, rule.op), (1, "identity"))
                    target = rule.target
                    cache_rows = reference[f"{path[-1]}.{name}"]
                    width = self.program.states[target][1]
                    for t in range(len(tokens) + 1):
                        with self.subTest(run=run, t=t, state=target):
                            flat = [x for row in cache_rows[:t] for x in row]
                            tensor = execution.tensors[events[t, target].id]
                            self.check_tensor(tensor, flat, (t, width))
            for t in range(len(tokens)):
                expected_counts[f"{run}:{t}"] = 27
        self.assertEqual(counts, expected_counts)
        restored = replay(self.program, self.source, execution.trace)
        self.assertEqual({name: row["frontier"] for name, row in restored.items()},
                         {name: len(xs) for name, xs in fixture.streams.items()})

    def test_head_matches_original_tokens_outputs_and_job_count(self):
        flat, flat_source = example("attention")
        head, head_source = example("head")
        fixture = demo(flat)
        self.assertEqual(self.fixture.streams, fixture.streams)
        with DeadlinePool(WORKER) as pool:
            original = Execution(flat, fixture, 2, flat_source)
            expected = original.run(pool)
            execution = Execution(head, fixture, 2, head_source)
            self.assertEqual(execution.run(pool), expected)
        flat_values = original.runtime._runs["demo"].values
        head_values = execution.runtime._runs["demo"].values
        for name in ("keys", "values"):
            target = rule_at(head, ("head",), name).target
            for t in range(len(fixture.streams["demo"]) + 1):
                with self.subTest(state=name, t=t):
                    self.assertEqual(original.tensors[flat_values[t, name].id],
                                     execution.tensors[head_values[t, target].id])
        dispatches = [event for event in execution.trace["events"] if event["event"] == "dispatch"]
        self.assertEqual(Counter(e["activation"].rsplit(":", 1)[0] for e in dispatches),
                         {f"demo:{t}": 8 for t in range(5)})
        self.assertEqual(replay(head, head_source, execution.trace)["demo"]["frontier"], 5)

    def test_full_block_private_caches_and_interleaved_runs(self):
        xs = self.fixture.streams["demo"]
        changed = Tensor(xs[-1].shape, tuple(2 - x for x in xs[-1].values))
        runs = {"demo": xs, "altered": [*xs[:-1], changed], "reverse": list(reversed(xs)),
                "single": xs[:1], "empty": []}
        fixture = Fixture(self.fixture.parameters, runs)
        execution = Execution(self.program, fixture, 2, self.source)
        with DeadlinePool(WORKER) as pool:
            outputs = execution.run(pool, policy="keys-first")
        self.check_block(fixture, execution)
        self.assertEqual(outputs["empty"]["output"], [])
        original, altered = (outputs[name]["output"] for name in ("demo", "altered"))
        self.assertEqual(original[:-1], altered[:-1])
        self.assertNotEqual(original[-1], altered[-1])
        offers = [(e["run"], e["t"]) for e in execution.trace["events"] if e["event"] == "offer"]
        self.assertLess(offers.index(("reverse", 0)), offers.index(("demo", 2)))

    def test_independent_branches_finish_in_opposite_orders(self):
        fixture = Fixture(self.fixture.parameters, {"one": self.fixture.streams["demo"][:1]})
        pairs = [
            ((H1, "q"), (H0, "scores")), ((H0, "scores"), (H1, "q")),
            ((H0, "q"), (H1, "scores")), ((H1, "scores"), (H0, "q")),
            ((MLP, "gate"), (MLP, "up")), ((MLP, "up"), (MLP, "gate")),
        ]
        first_output = None
        for held_rule, free_rule in pairs:
            held, free = (f"one:0:{rule_at(self.program, *r).name}" for r in (held_rule, free_rule))
            with self.subTest(held=held, free=free), DeadlinePool(WORKER) as pool:
                execution = Execution(self.program, fixture, 1, self.source)
                pid = pool.pids[1]
                stopped = False
                released = False

                def schedule(state, policy):
                    nonlocal stopped
                    ready = [row["activation"] for row in state["ready"]]
                    if held in ready:
                        self.assertIn("w1", state["idle"])
                        os.kill(pid, signal.SIGSTOP)
                        stopped = True
                        _, status = os.waitpid(pid, os.WUNTRACED)
                        self.assertTrue(os.WIFSTOPPED(status))
                        chosen, worker = held, "w1"
                    else:
                        # Keep the second branch ready until the first is running.
                        choices = [a for a in ready if a != free or stopped]
                        if "w0" not in state["idle"] or not choices:
                            return None
                        chosen, worker = choices[0], "w0"
                    return {"observation": state["observation"], "activation": chosen, "worker": worker}

                receive = pool.receive

                def receive_then_release():
                    nonlocal stopped, released
                    index, tensor = receive()
                    if execution.inflight[index].activation == free:
                        self.assertTrue(stopped)
                        self.assertEqual(execution.inflight[1].activation, held)
                        os.kill(pid, signal.SIGCONT)
                        stopped, released = False, True
                    return index, tensor

                try:
                    with patch("lisa.driver.local_decision", side_effect=schedule), \
                            patch.object(pool, "receive", side_effect=receive_then_release):
                        outputs = execution.run(pool, policy="keys-first")
                finally:
                    if stopped:
                        os.kill(pid, signal.SIGCONT)
                if first_output is None:
                    first_output = outputs
                self.assertEqual(outputs, first_output)
                self.assertTrue(released)
                done = [e["activation"] for e in execution.trace["events"] if e["event"] == "complete"]
                self.assertLess(done.index(free), done.index(held))
                self.check_block(fixture, execution)


if __name__ == "__main__":
    unittest.main()
