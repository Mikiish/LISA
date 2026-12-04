import unittest
from pathlib import Path

from lisa.kernel import KernelError, Ref, Runtime
from lisa.language import parse


ROOT = Path(__file__).resolve().parents[1]


class EventKernelTests(unittest.TestCase):
    def setUp(self):
        self.program = parse((ROOT / "examples/attention.lisa").read_text())
        self.runtime = Runtime(self.program, window=2)
        self.parameters = {
            name: Ref(name, shape, "host") for name, shape in self.program.parameters.items()
        }
        self.seeds = {
            name: Ref(name, shape, "host") for name, shape in self.program.states.items()
        }
        self.start("a")

    def start(self, run):
        self.runtime.start(run, self.parameters, self.seeds)

    def input(self, run="a", t=0):
        return Ref(f"input-{run}-{t}", (8,), "host")

    def launch(self, port, worker="w0", run="a", t=0):
        observation = self.runtime.observe()
        action, = [a for a in observation["ready"]
                   if (a["run"], a["t"], a["rule"]) == (run, t, port)]
        return self.runtime.dispatch(observation["observation"], action["activation"], worker)

    def finish(self, job):
        ref = Ref("result-" + job.activation, self.program.shape(job.rule, job.t), job.worker)
        self.runtime.complete(job.worker, ref, activation=job.activation)
        return ref

    def drain(self):
        while True:
            observation = self.runtime.observe()
            if not observation["ready"]:
                break
            action = observation["ready"][0]
            self.finish(self.runtime.dispatch(
                observation["observation"], action["activation"], observation["idle"][0]
            ))
        self.runtime.check_quiescence()

    def test_scores_ready_without_v_and_late_end(self):
        self.runtime.offer("a", 0, self.input())
        v = self.launch("v", "w1")
        # Reverse the arrival order of the two vector projections with equal shapes.
        self.finish(self.launch("k"))
        keys = self.finish(self.launch("prefix_k"))
        q = self.finish(self.launch("q"))
        scores = self.launch("scores")
        self.assertEqual(scores.args, (q, keys))
        self.runtime.end("a", 1)
        self.assertFalse(self.runtime.observe()["ready"])
        self.runtime.check_quiescence()  # V and scores can still arrive.
        self.finish(scores)
        self.finish(self.launch("weights"))
        self.assertFalse(self.runtime.observe()["ready"])
        self.assertEqual(self.runtime.observe()["busy"], {"w1": v.activation})
        self.finish(v)
        self.drain()
        self.assertEqual(self.runtime.observe()["runs"]["a"]["status"], "done")
        self.assertEqual(self.runtime.output("a", 0).shape, (2,))

    def test_window_counts_positions_and_advances_contiguous_prefix(self):
        self.assertTrue(self.runtime.offer("a", 1, self.input(t=1)))
        self.assertTrue(self.runtime.offer("a", 0, self.input()))
        before = self.runtime.observe()
        self.assertFalse(self.runtime.offer("a", 2, self.input(t=2)))
        self.assertEqual(before, self.runtime.observe())
        self.drain()
        self.assertEqual(self.runtime.observe()["runs"]["a"]["frontier"], 2)
        self.assertTrue(self.runtime.offer("a", 2, self.input(t=2)))
        self.runtime.end("a", 3)
        self.drain()
        self.assertEqual(self.runtime.observe()["runs"]["a"]["frontier"], 3)

    def test_completed_work_cannot_be_submitted_again(self):
        self.runtime.offer("a", 0, self.input())
        obs = self.runtime.observe()
        v = self.launch("v")
        before = self.runtime.observe()
        for revision, key, worker in [
            (obs["observation"], obs["ready"][0]["activation"], "w1"),
            (before["observation"], v.activation, "w1"),
            (before["observation"], before["ready"][0]["activation"], "w0"),
            (before["observation"], before["ready"][0]["activation"], "unknown"),
        ]:
            with self.assertRaises(KernelError):
                self.runtime.dispatch(revision, key, worker)
        self.assertEqual(before, self.runtime.observe())
        result = self.finish(v)
        q = self.launch("q")  # w0 is already serving another job.
        before = self.runtime.observe()
        self.runtime.complete("w0", result, activation=v.activation)
        for value, key in [
            (Ref("wrong", (2,), "w0"), v.activation),
            (Ref("wrong-shape", (2,), "w0"), q.activation),
            (Ref("wrong-worker", (3,), "w1"), q.activation),
            (Ref("wrong-activation", (3,), "w0"), "unknown"),
            (Ref(self.input().id, (3,), "w0"), q.activation),
        ]:
            with self.assertRaises(KernelError):
                self.runtime.complete("w0", value, activation=key)
        self.assertEqual(before, self.runtime.observe())
        self.finish(q)

    def test_input_and_end_duplicates_are_idempotent(self):
        self.runtime.offer("a", 0, self.input())
        self.runtime.end("a", 1)
        self.drain()
        before = self.runtime.observe()
        self.assertTrue(self.runtime.offer("a", 0, self.input()))
        self.runtime.end("a", 1)
        with self.assertRaises(KernelError):
            self.runtime.offer("a", 0, Ref("different", (8,), "host"))
        with self.assertRaises(KernelError):
            self.runtime.end("a", 2)
        self.assertEqual(before, self.runtime.observe())

    def test_late_completion_of_same_shape_requires_activation_identity(self):
        self.runtime.offer("a", 0, self.input())
        first = self.launch("k")
        late = self.finish(first)
        current = self.launch("q")
        self.assertEqual(late.shape, self.program.shape("q", 0))
        before = self.runtime.observe()
        with self.assertRaises(TypeError):
            self.runtime.complete(current.worker, late)
        with self.assertRaises(KernelError):
            self.runtime.complete(current.worker, late, activation=None)
        with self.assertRaises(KernelError):
            self.runtime.complete(current.worker, late, activation="never-dispatched")
        self.runtime.complete(current.worker, late, activation=first.activation)
        self.assertEqual(before, self.runtime.observe())
        self.assertEqual(before["busy"], {current.worker: current.activation})
        self.finish(current)

    def test_state_and_outputs_are_scoped_by_run(self):
        self.start("b")
        self.runtime.offer("a", 0, self.input("a"))
        self.runtime.offer("b", 0, self.input("b"))
        k_a = self.launch("k", "w0", "a")
        k_b = self.launch("k", "w1", "b")
        self.assertEqual(k_a.args[0], self.input("a"))
        self.assertEqual(k_b.args[0], self.input("b"))
        self.finish(k_b)
        self.assertFalse(any(action["rule"] == "prefix_k" and action["run"] == "a"
                             for action in self.runtime.observe()["ready"]))
        self.finish(k_a)
        self.runtime.end("a", 1)
        self.runtime.end("b", 1)
        self.drain()
        self.assertNotEqual(self.runtime.output("a", 0), self.runtime.output("b", 0))

    def test_closed_streams_detect_missing_input_and_accept_empty(self):
        self.runtime.end("a", 0)
        self.runtime.check_quiescence()
        self.assertEqual(self.runtime.observe()["runs"]["a"]["status"], "done")
        self.start("b")
        self.runtime.offer("b", 1, self.input("b", 1))
        with self.assertRaises(KernelError):
            self.runtime.end("b", 1)
        self.runtime.end("b", 2)
        with self.assertRaisesRegex(KernelError, "missing events at position 0"):
            self.drain()

    def test_worker_loss_terminates_even_with_other_activations_ready(self):
        self.runtime.offer("a", 0, self.input())
        self.launch("q")
        with self.assertRaisesRegex(KernelError, "pipe closed"):
            self.runtime.failed("w0", "pipe closed")
        self.assertEqual(self.runtime.journal[-1]["event"], "failure")
        with self.assertRaisesRegex(KernelError, "pipe closed"):
            self.runtime.observe()


if __name__ == "__main__":
    unittest.main()
