import os
from pathlib import Path
import unittest

from lisa.fixture import Fixture, load_fixture
from lisa.language import parse
from lisa.resident import ResidentExecution
from lisa.resident_sim import _schedule, simulate_resident
from lisa.sim_clock import Landscape, cost_key
from lisa.workers import WorkerPool


ROOT = Path(__file__).resolve().parents[1]


class ResidentClockTests(unittest.TestCase):
    def test_prefix_is_one_message_across_cut_then_owner_is_free(self):
        clock = Landscape("D", {"cost": 2.0}, variant=2, unit_s=1.0)
        clock.now = 12.99
        clock.reserve_work(20)
        timing = _schedule(clock, dict(snapshot_bytes=36, remote_bytes=48,
                                       operand_count=2, compute_s=2))
        # 20 queued work bytes, 36+8 for prefix, 12+8 for query. The 15s
        # outage interrupts prior work. Neither pipe leg duplicates FIFO work.
        self.assertAlmostEqual(timing["owner_release_s"], 12.99 + 15 + 64 / 512)
        self.assertAlmostEqual(timing["finish_s"], 12.99 + 15 + 84 / 512 + 2)
        self.assertEqual(clock.telemetry()["queue_work_B"], 84)

    @unittest.skipUnless(os.name == "posix", "native GGML worker runs under Linux / WSL")
    def test_two_pipe_legs_and_owner_reuse_before_consumer_completion(self):
        path = ROOT / "examples/block-four.lisa"
        source = path.read_bytes()
        program = parse(source.decode(), str(path))
        example = load_fixture(ROOT / "examples/block-four-five.json", program)
        tokens = example.streams["demo"][:1]
        fixture = Fixture(example.parameters, {"demo": tokens, "other": tokens})
        costs = {}
        for rule in program.rules:
            row = dict(op=rule.op, inputs=[dict(shape=program.parameters.get(port) or program.shape(port, 0))
                                          for port in rule.args],
                       shape=program.shape(rule.target, rule.advance))
            costs[cost_key(row)] = 2 if rule.op == "scaled_dot" else 0.1

        class Remote:
            def choose(self, observation, options, telemetry):
                for row in observation["ready"]:
                    if row["run"] == "demo" and row["op"] == "scaled_dot" and row["rule"] == score:
                        remote = next((opt for opt in options if opt["activation"] == row["activation"]
                                       and opt["snapshot_bytes"]), None)
                        return ((remote["activation"], remote["worker"]) if remote else None), 0
                opt = options[0]
                return (opt["activation"], opt["worker"]), 0

            def accept(self, observation, pair):
                pass

        score, = (rule.name for rule in program.rules if rule.op == "scaled_dot" and rule.instance_path[-1] == "h0")
        execution = ResidentExecution(program, fixture, 2, source)
        with WorkerPool(ROOT / "build/lisa-worker") as pool:
            report = simulate_resident(execution, pool, Landscape("D", costs, unit_s=1), Remote())
        self.assertEqual((report["dispatches"], report["completions"]), (90, 90))
        remote, = [r for r in execution.resident["activations"] if r["head"] == "block.attn.h0"
                   and r["op"] == "scaled_dot" and r["run"] == "demo"]
        first, second = remote["legs"]
        self.assertEqual((first["response"]["kv_bytes"], second["request"]["kv_bytes"]), (12, 12))
        dispatch, release, complete = [e for e in report["timeline"] if e["activation"] == remote["activation"]]
        self.assertEqual(dispatch["snapshot_bytes"], 12)
        self.assertEqual(release["time_s"], dispatch["owner_release_s"])
        self.assertTrue(any(e["event"] == "dispatch" and e["worker"] == remote["owner"]
                            and release["time_s"] <= e["time_s"] < complete["time_s"]
                            for e in report["timeline"]))
        self.assertFalse(any(e["event"] == "dispatch" and e["worker"] == remote["worker"]
                             and e is not dispatch and dispatch["time_s"] < e["time_s"] < complete["time_s"]
                             for e in report["timeline"]))
        baseline = ResidentExecution(program, fixture, 2, source)
        with WorkerPool(ROOT / "build/lisa-worker") as pool:
            self.assertEqual(execution.outputs(), baseline.run(pool, policy="split"))
