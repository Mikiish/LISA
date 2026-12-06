"""Tamper checks for the offline resident benchmark audit."""

from copy import deepcopy
from pathlib import Path
import os
import unittest

from lisa.fixture import four_streams, load_fixture
from lisa.language import parse
from lisa.resident import ResidentExecution
from lisa.resident_audit import audit
from lisa.resident_policy import MODEL, make_policy
from lisa.resident_sim import simulate_resident
from lisa.sim_clock import Landscape, cost_key
from lisa.workers import WorkerPool


ROOT = Path(__file__).resolve().parents[1]


@unittest.skipUnless(os.name == "posix", "native GGML worker runs under Linux / WSL")
class ResidentAuditTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        path = ROOT / "examples/block-four.lisa"
        cls.source = path.read_bytes()
        cls.program = parse(cls.source.decode(), str(path))
        cls.fixture = four_streams(load_fixture(ROOT / "examples/block-four-five.json", cls.program))
        cls.costs = {}
        for rule in cls.program.rules:
            for t in range(5):
                inputs = [{"shape": cls.program.parameters.get(port) or cls.program.shape(port, t)}
                          for port in rule.args]
                row = {"op": rule.op, "inputs": inputs, "shape": cls.program.shape(rule.target, t + rule.advance)}
                cls.costs[cost_key(row)] = 0.1
        cls.locality = cls.make_case(make_policy("locality"))

    @classmethod
    def make_case(cls, policy):
        execution = ResidentExecution(cls.program, cls.fixture, 2, cls.source)
        execution.trace["fixture_sha256"] = cls.fixture.digest()
        landscape = Landscape("D", cls.costs, variant=2)
        charge_calls = policy.name == MODEL
        with WorkerPool(ROOT / "build/lisa-worker") as pool:
            report = simulate_resident(execution, pool, landscape, policy, charge_calls=charge_calls)
        return dict(policy=policy.name, horizon=policy.horizon, charge_calls=charge_calls,
                    trace=execution.trace, report=report, calls=policy.calls, outputs=execution.outputs(),
                    landscape=landscape.describe(), wall_s=20.0)

    def check(self, case):
        return audit(case, self.source, self.program, self.fixture)

    def test_control_labels_cannot_reclassify_a_schedule(self):
        row = self.check(self.locality)
        self.assertEqual((row["tokens"], row["dispatches"], row["verified_values"], row["cache_releases"]),
                         (20, 900, 160, 32))
        forged = deepcopy(self.locality)
        forged["policy"] = forged["trace"]["resident"]["policy"] = "earliest"
        with self.assertRaisesRegex(ValueError, "earliest replay selected a different pair"):
            self.check(forged)

    def test_charged_retry_and_recorded_snapshot(self):
        next_time = iter(i / 8 for i in range(116))
        replies = iter([{"priority": "invalid"}] + [{"priority": "earliest"}] * 57)
        policy = make_policy(MODEL, ask=lambda *args, **kwargs: next(replies), clock=lambda: next(next_time))
        case = self.make_case(policy)
        row = self.check(case)
        self.assertEqual((row["pilot_calls"], row["pilot_validations"], row["pilot_rejections"]), (58, 57, 1))
        self.assertEqual(row["pilot_wall_s"], 58 / 8)
        self.assertEqual(row["charged_pilot_s"], 58 / 8)
        self.assertEqual(row["output_sha256"], self.check(self.locality)["output_sha256"])
        self.assertGreater(row["logical_k_prefixes"] + row["logical_v_prefixes"], 0)
        for kind in ("k", "v"):
            self.assertEqual(row[f"logical_{kind}_bytes"], row[f"physical_{kind}_export_bytes"])
            self.assertEqual(row[f"logical_{kind}_bytes"], row[f"physical_{kind}_relay_bytes"])

        forged = deepcopy(case)
        forged["calls"][0]["snapshot"]["telemetry"]["queue_work_B"] += 1
        with self.assertRaisesRegex(ValueError, "consultations differ from replay"):
            self.check(forged)

        forged = deepcopy(case)
        remote = next(record for record in forged["trace"]["resident"]["activations"] if len(record["legs"]) == 2)
        export = remote["legs"][0]["response"]
        export["kv_bytes"] += 4
        export["total_bytes"] += 4
        with self.assertRaisesRegex(ValueError, "export response byte accounting"):
            self.check(forged)


if __name__ == "__main__":
    unittest.main()
