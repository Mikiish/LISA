"""Resident KV integration on two native workers, against a binary64 oracle."""

from collections import Counter
import os
from pathlib import Path
import signal
import unittest
from unittest.mock import patch

from lisa.driver import replay
from lisa.fixture import Fixture, load_fixture
from lisa.kernel import KernelError
from lisa.language import parse
from lisa.oracle import block
from lisa.workers import Tensor, WorkerPool


ROOT = Path(__file__).resolve().parents[1]
WORKER = ROOT / "build/lisa-worker"
HEADS = tuple(f"block.attn.h{i}" for i in range(4))
BLOCK_PORTS = {
    "block": ("norm_attn", "residual", "norm_mlp"),
    "block.attn": ("heads01", "heads23", "heads", "output"),
    "block.mlp": ("gate", "up", "activated", "gated", "output"),
}
PORT_ALIASES = {("block.attn", "output"): "attention", ("block.mlp", "output"): "mlp"}
HEAD_PORTS = {"q": ".q", "k": ".keys", "v": ".values", "scores": ".scores",
              "weights": ".weights", "output": ""}


class DeadlinePool(WorkerPool):
    def receive_completion(self, timeout=None):
        if timeout is not None:
            return super().receive_completion(timeout=timeout)
        result = super().receive_completion(timeout=5)
        if result is None:
            raise AssertionError("timed out waiting for a worker completion")
        return result


@unittest.skipUnless(os.name == "posix", "the native GGML worker runs under Linux / WSL")
class ResidentBlockTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not WORKER.is_file():
            raise RuntimeError("run bash scripts/build-worker.sh before these tests")
        path = ROOT / "examples/block-four.lisa"
        cls.source = path.read_bytes()
        cls.program = parse(cls.source.decode(), str(path))
        cls.fixture = load_fixture(ROOT / "examples/block-four-five.json", cls.program)
        cls.rules = {(".".join(rule.instance_path), rule.local_name): rule
                     for rule in cls.program.rules}

    def execute(self, streams, policy="split", mirrored=False, choose=None, window=2):
        from lisa.resident import ResidentExecution

        fixture = Fixture(self.fixture.parameters, streams)
        execution = ResidentExecution(self.program, fixture, window, self.source, mirrored=mirrored)
        with DeadlinePool(WORKER) as pool:
            outputs = execution.run(pool, policy=policy, choose=choose)
        self.check_execution(execution, fixture, outputs)
        return execution, outputs

    def check_rows(self, actual, expected):
        for left, right in zip(actual, expected, strict=True):
            self.assertLessEqual(abs(left - right), 1e-5 + 1e-4 * abs(right),
                                 f"{left} vs {right}")

    def check_port(self, execution, run, component, port, expected):
        events = execution.runtime._runs[run].values
        rule = self.rules[component, port]
        for t, row in enumerate(expected):
            with self.subTest(run=run, t=t, component=component, port=port):
                tensor = execution.tensors[events[t, rule.target].id]
                self.assertEqual(tensor.shape, (len(row),))
                self.check_rows(tensor.values, row)

    def check_execution(self, execution, fixture, outputs):
        journal = execution.trace["events"]
        counts = Counter(event["activation"].rsplit(":", 1)[0] for event in journal
                         if event["event"] == "dispatch")
        expected_counts = {f"{run}:{t}": 45 for run, tokens in fixture.streams.items()
                           for t in range(len(tokens))}
        self.assertEqual(counts, expected_counts)
        self.assertEqual(set(outputs), set(fixture.streams))
        resident = execution.trace["resident"]
        self.assertEqual(len(resident["activations"]), sum(expected_counts.values()))
        for activation in resident["activations"]:
            for leg in activation["legs"]:
                for direction in ("request", "response"):
                    wire = leg[direction]
                    self.assertEqual(wire["total_bytes"], wire["header_bytes"] +
                                     wire["tensor_bytes"] + wire["kv_bytes"])
            if activation["op"] == "append":
                self.assertEqual(activation["worker"], activation["owner"])
                self.assertEqual(self.kv_bytes(activation), (4 * activation["width"], 0))
        expected_caches = {}
        cache_refs = set()
        self.assertEqual(set(resident["owners"]), set(HEADS))
        self.assertEqual(Counter(resident["owners"].values()), {"w0": 2, "w1": 2})
        for run, tokens in fixture.streams.items():
            reference = block(fixture, run, include_scores=True)
            self.assertEqual(set(outputs[run]), {"output"})
            events = execution.runtime._runs[run].values
            for t, (actual, expected) in enumerate(zip(outputs[run]["output"], reference["output"],
                                                       strict=True)):
                with self.subTest(run=run, t=t, port="output"):
                    self.check_rows(actual, expected)
            for component, ports in BLOCK_PORTS.items():
                for port in ports:
                    oracle_port = PORT_ALIASES.get((component, port), port)
                    self.check_port(execution, run, component, port, reference[oracle_port])
            for i, head in enumerate(HEADS):
                for port, suffix in HEAD_PORTS.items():
                    self.check_port(execution, run, head, port, reference[f"h{i}{suffix}"])
                for kind, state, width in (("K", "keys", 3), ("V", "values", 2)):
                    rule = self.rules[head, state]
                    owner = resident["owners"][head]
                    expected_caches[run, head, kind] = (owner, len(tokens), width)
                    for t in range(len(tokens) + 1):
                        with self.subTest(run=run, t=t, head=head, state=state):
                            ref = events[t, rule.target]
                            self.assertEqual(ref.shape, (t, width))
                            self.assertEqual(ref.location, owner)
                            self.assertNotIn(ref.id, execution.tensors)
                            self.assertNotIn(ref.id, cache_refs)
                            cache_refs.add(ref.id)
        caches = {(row["run"], row["head"], row["kind"]):
                  (row["owner"], row["length"], row["width"]) for row in resident["caches"]}
        self.assertEqual(len(caches), len(resident["caches"]))
        self.assertEqual(caches, expected_caches)

    def score(self, execution, head=HEADS[0], run="demo", t=2):
        score_rule = self.rules[head, "scores"].name
        score, = (row for row in execution.trace["resident"]["activations"]
                  if (row["run"], row["t"], row["rule"]) == (run, t, score_rule))
        return score

    @staticmethod
    def kv_bytes(activation):
        return tuple(sum(leg[side]["kv_bytes"] for leg in activation["legs"])
                     for side in ("request", "response"))

    def test_interleaved_two_and_four_streams_keep_distinct_causal_caches(self):
        tokens = self.fixture.streams["demo"]
        altered_last = Tensor(tokens[-1].shape, tuple(2 - x for x in tokens[-1].values))
        pair = {"demo": tokens, "altered": [*tokens[:-1], altered_last]}
        four = {**pair, "reverse": list(reversed(tokens)),
                "shift": [*tokens[1:], tokens[0]]}
        for streams in (pair, four):
            with self.subTest(streams=len(streams)):
                execution, outputs = self.execute({**streams, "empty": []})
                self.assertEqual(outputs["empty"]["output"], [])
                original, altered = (outputs[run]["output"] for run in ("demo", "altered"))
                self.assertEqual(original[:-1], altered[:-1])
                self.assertNotEqual(original[-1], altered[-1])
                offers = [(e["run"], e["t"]) for e in execution.trace["events"]
                          if e["event"] == "offer"]
                for run in streams:
                    self.assertLess(offers.index((run, 0)), offers.index(("demo", 2)))
                if len(streams) == 4:
                    self.assertEqual(sum(e["event"] == "dispatch"
                                         for e in execution.trace["events"]), 900)

    def test_free_placement_is_reproducible_across_processes(self):
        first, _ = self.execute(self.fixture.streams, policy="free")
        second, _ = self.execute(self.fixture.streams, policy="free")
        self.assertEqual(first.trace["events"], second.trace["events"])
        jobs = first.resident["activations"]
        self.assertTrue(any(row["owner"] != row["worker"] for row in jobs
                            if row["head"] and row["op"] == "linear"))
        self.assertTrue(all(row["owner"] == row["worker"] for row in jobs if row["op"] == "append"))

    def test_local_remote_and_mirrored_score_placement(self):
        streams = self.fixture.streams
        local, expected = self.execute(streams, policy="route-query")
        remote, result = self.execute(streams, policy="forced-remote")
        mirrored, reflected = self.execute(streams, policy="forced-remote", mirrored=True)
        self.assertEqual(expected, result)
        self.assertEqual(expected, reflected)
        for execution, is_remote in ((local, False), (remote, True), (mirrored, True)):
            self.assertEqual(sum(e["event"] == "dispatch" for e in execution.trace["events"]), 225)
            score = self.score(execution)
            self.assertEqual(set(score["choices"]), {"w0", "w1"})
            self.assertEqual((score["kind"], score["length"], score["width"]), ("K", 3, 3))
            self.assertEqual(score["worker"] != score["owner"], is_remote)
            self.assertEqual(self.kv_bytes(score), (36, 36) if is_remote else (0, 0))
            if is_remote:
                reads = [(leg["worker"], leg["response"]["kv_bytes"]) for leg in score["legs"]
                         if leg["response"]["kv_bytes"]]
                use = [(leg["worker"], leg["request"]["kv_bytes"]) for leg in score["legs"]
                       if leg["request"]["kv_bytes"]]
                self.assertEqual(reads, [(score["owner"], 36)])
                self.assertEqual(use, [(score["worker"], 36)])
            query, = (event for event in execution.trace["events"]
                      if event["event"] == "complete"
                      and event["activation"] == self.activation(HEADS[0], "q", t=2))
            self.assertNotEqual(query["worker"], score["owner"])
            if execution is not mirrored:
                self.assertEqual(query["worker"], "w1")
        self.assertEqual(local.trace["resident"]["owners"], remote.trace["resident"]["owners"])
        flip = {"w0": "w1", "w1": "w0"}
        self.assertEqual(mirrored.trace["resident"]["owners"],
                         {head: flip[owner] for head, owner in remote.trace["resident"]["owners"].items()})

    def test_reciprocal_remote_reads_complete_without_deadlock(self):
        execution, _ = self.execute(self.fixture.streams, policy="crossed")
        left, right = (self.score(execution, head) for head in HEADS[:2])
        self.assertNotEqual(left["owner"], right["owner"])
        self.assertEqual((left["worker"], right["worker"]), (right["owner"], left["owner"]))
        for score in (left, right):
            self.assertEqual(self.kv_bytes(score), (36, 36))
        activations = {f"demo:2:{score['rule']}" for score in (left, right)}
        ready_at_dispatch = []

        def inspect_dispatch(observation, event):
            if event["activation"] in activations:
                ready_at_dispatch.append({row["activation"] for row in observation["ready"]}
                                         & activations)

        restored = replay(self.program, self.source, execution.trace, inspect_dispatch=inspect_dispatch)
        self.assertEqual(restored["demo"]["frontier"], 5)
        self.assertEqual(len(ready_at_dispatch), 2)
        self.assertEqual(ready_at_dispatch[0], activations)
        self.assertEqual(len(ready_at_dispatch[1]), 1)

    def activation(self, head, local, t=0):
        return f"demo:{t}:{self.rules[head, local].name}"

    def event_index(self, execution, event_name, activation):
        index, = (i for i, event in enumerate(execution.trace["events"])
                  if event["event"] == event_name and event["activation"] == activation)
        return index

    def test_remote_read_retains_exact_historical_prefix_after_later_append(self):
        execution, _ = self.execute(self.fixture.streams, policy="historical", window=3)
        score = self.score(execution)
        appended = self.event_index(execution, "complete", self.activation(HEADS[0], "prefix_k", t=3))
        launched = self.event_index(execution, "dispatch", self.activation(HEADS[0], "scores", t=2))
        self.assertLess(appended, launched)
        self.assertNotEqual(score["owner"], score["worker"])
        self.assertEqual((score["kind"], score["length"], score["width"]), ("K", 3, 3))
        self.assertEqual(self.kv_bytes(score), (36, 36))

    def test_two_remote_consumers_of_one_version_each_export_the_prefix(self):
        from lisa.resident import ResidentExecution

        # A second ordinary DSL consumer of the same (q, prefix_k).
        source = self.source.decode().replace("    port scores:",
                                              "    port extra: f32[t+1]\n    port scores:")
        source = source.replace("    on scores(t, s)",
                                "    on q(t, qv), prefix_k(t, ks) emit extra(t, scaled_dot(qv, ks))\n"
                                "    on scores(t, s)")
        program = parse(source, "shared-prefix.lisa")
        execution = ResidentExecution(program, self.fixture, 2, source.encode())
        with DeadlinePool(WORKER) as pool:
            execution.run(pool, policy="forced-remote")
        records = [row for row in execution.resident["activations"]
                   if row["head"] == HEADS[0] and row["t"] == 2 and row["op"] == "scaled_dot"]
        self.assertEqual(len(records), 2)
        for row in records:
            self.assertEqual((row["owner"], row["worker"], row["length"]), ("w0", "w1", 3))
            self.assertEqual([leg["phase"] for leg in row["legs"]], ["export", "snapshot"])
            self.assertEqual(self.kv_bytes(row), (36, 36))

    def test_scores_can_finish_before_value_projection_starts(self):
        value = self.activation(HEADS[0], "v")
        scores = self.activation(HEADS[0], "scores")
        fallback = self.activation(HEADS[0], "weights")
        scores_finished = False

        def choose(observation, options):
            nonlocal scores_finished
            ready = {row["activation"] for row in observation["ready"]}
            scores_finished = scores_finished or fallback in ready
            return next((option for option in options if option[0] != value or scores_finished), None)

        execution, _ = self.execute(self.fixture.streams, policy="free", choose=choose)
        self.assertLess(self.event_index(execution, "complete", scores),
                        self.event_index(execution, "dispatch", value))

    def test_owner_loss_aborts_remote_read_without_publishing_a_score(self):
        from lisa.resident import ResidentExecution

        execution = ResidentExecution(self.program, self.fixture, 2, self.source)
        with DeadlinePool(WORKER) as pool:
            submit = pool.submit_kv_export
            lost = []

            def kill_owner(handle):
                lost.append(handle.worker)
                os.kill(pool.pids[handle.worker], signal.SIGKILL)
                return submit(handle)

            with patch.object(pool, "submit_kv_export", side_effect=kill_owner):
                with self.assertRaisesRegex(KernelError, "worker 'w0' failed"):
                    execution.run(pool, policy="forced-remote")
        self.assertEqual(lost, [0])
        self.assert_failed_read(execution, "w0")

    def test_destination_loss_after_export_does_not_publish_a_score(self):
        from lisa.resident import ResidentExecution

        execution = ResidentExecution(self.program, self.fixture, 2, self.source)
        exported = []
        with DeadlinePool(WORKER) as pool:
            submit = pool.submit_kv_snapshot_compute

            def kill_destination(worker, op, vector, matrix):
                exported.append((worker, op, matrix.shape))
                os.kill(pool.pids[worker], signal.SIGKILL)
                return submit(worker, op, vector, matrix)

            with patch.object(pool, "submit_kv_snapshot_compute", side_effect=kill_destination):
                with self.assertRaisesRegex(KernelError, "worker 'w1' failed"):
                    execution.run(pool, policy="forced-remote")
        self.assertEqual(exported, [(1, "scaled_dot", (3, 3))])
        self.assert_failed_read(execution, "w1")

    def assert_failed_read(self, execution, worker):
        journal = execution.trace["events"]
        score = self.activation(HEADS[0], "scores", t=2)
        self.assertTrue(any(event["event"] == "dispatch" and event["activation"] == score
                            for event in journal))
        self.assertFalse(any(event["event"] == "complete" and event["activation"] == score
                             for event in journal))
        self.assertEqual((journal[-1]["event"], journal[-1]["worker"]), ("failure", worker))


if __name__ == "__main__":
    unittest.main()
