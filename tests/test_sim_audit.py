"""Exercise the saved simulation evidence against native and independent references."""

from copy import deepcopy
from contextlib import ExitStack
from itertools import cycle
import json
import os
from pathlib import Path
import unittest

from lisa.driver import Execution
from lisa.fixture import load_fixture
from lisa.language import parse
from lisa.sim_audit import audit_case
from lisa.sim_clock import Landscape
from lisa.sim_policy import MODEL, make_policy
from lisa.simulation import calibrate, simulate
from lisa.workers import WorkerPool


ROOT = Path(__file__).resolve().parents[1]
WORKER = ROOT / "build/lisa-worker"


@unittest.skipUnless(os.name == "posix", "the native GGML worker runs under Linux / WSL")
class SimulationAuditTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        path = ROOT / "examples/block.lisa"
        cls.source = path.read_bytes()
        cls.program = parse(cls.source.decode(), str(path))
        cls.fixture = load_fixture(ROOT / "examples/block-five.json", cls.program)
        stack = ExitStack()
        cls.addClassCleanup(stack.close)
        cls.pool = stack.enter_context(WorkerPool(WORKER))
        keys = calibrate(Execution(cls.program, cls.fixture, 2, cls.source), cls.pool, repeats=1)
        cls.costs = dict.fromkeys(keys, 0.125)

    def make_case(self, policy_name, horizon, charge_calls):
        case = {"scenario": "D", "policy": policy_name, "horizon": horizon, "charge_calls": charge_calls,
                "scale": 1.0, "fast_worker": "w1", "variant": 1, "window": 2}
        landscape = Landscape(case["scenario"], self.costs, scale=case["scale"],
                              fast_worker=case["fast_worker"], variant=case["variant"])
        case["landscape"] = landscape.describe()

        attempts = 0

        def ask(model, prompt, schema, *, context_usage):
            nonlocal attempts
            attempts += 1
            if attempts == 1:
                raise RuntimeError("synthetic transport failure")
            context_usage.append((64, 10))
            return {"priority": "locality"}

        ticks = cycle((0.0, 0.0625))
        policy = make_policy(policy_name, horizon or 1, ask=ask, clock=ticks.__next__)
        execution = Execution(self.program, self.fixture, 2, self.source)
        execution.trace["fixture_sha256"] = self.fixture.digest()
        case.update(report=simulate(execution, self.pool, landscape, policy, charge_calls),
                    calls=policy.calls, trace=execution.trace, outputs=execution.outputs())
        return json.loads(json.dumps(case, allow_nan=False))

    def audit(self, case):
        audit_case(case, self.source, self.program, self.fixture, self.costs, self.pool)

    def test_round_trip_accepts_charged_and_uncharged_consultations(self):
        for charged in (False, True):
            with self.subTest(charged=charged):
                case = self.make_case(MODEL, 4, charged)
                # The documented block uses 27 native jobs per token, hence 34 renewals and one retry.
                self.assertEqual(len(case["calls"]), 35)
                self.assertEqual(case["report"]["charged_consultation_s"], 35 / 16 if charged else 0)
                self.audit(case)

    def test_rejects_timing_observation_and_bit_corruption(self):
        original = self.make_case(MODEL, 16, False)
        case = deepcopy(original)
        case["report"]["timeline"][0]["finish_s"] += 0.01
        with self.assertRaisesRegex(ValueError, "finish_s differs"):
            self.audit(case)

        case = deepcopy(original)
        case["calls"][1]["snapshot"]["busy_count"] += 1
        with self.assertRaisesRegex(ValueError, "observations or choices differ"):
            self.audit(case)

        case = deepcopy(original)
        value = case["outputs"]["demo"]["output"][0][0]
        case["outputs"]["demo"]["output"][0][0] = value + 1e-6
        with self.assertRaisesRegex(ValueError, "FP32 bit level"):
            self.audit(case)

    def test_audits_local_policy_and_rejects_swapped_worker_calibration(self):
        case = self.make_case("earliest", 0, False)
        self.assertEqual(case["calls"], [])
        self.audit(case)
        swapped = deepcopy(case)
        swapped["fast_worker"] = "w0"
        with self.assertRaisesRegex(ValueError, "landscape configuration differs"):
            self.audit(swapped)

        altered = deepcopy(case)
        altered["trace"]["fixture_sha256"] = "0" * 64
        with self.assertRaisesRegex(ValueError, "incorrect fixture fingerprint"):
            self.audit(altered)

        del case["trace"]["fixture_sha256"]
        with self.assertRaisesRegex(ValueError, "missing or incorrect fixture fingerprint"):
            self.audit(case)
