"""Audit both streams and the early-renewal evidence without a live model."""

from contextlib import ExitStack
from copy import deepcopy
import hashlib
from itertools import cycle
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from zipfile import ZipFile

from lisa.driver import Execution
from lisa.fixture import Fixture, load_fixture
from lisa.language import parse
from lisa.sim_audit import audit_case
from lisa.sim_clock import Landscape
from lisa.sim_policy import MODEL, make_policy
from lisa.simulation import calibrate, simulate
from lisa.workers import WorkerPool


ROOT = Path(__file__).resolve().parents[1]


@unittest.skipUnless(os.name == "posix", "the native GGML worker runs under Linux")
class BatchCampaignTests(unittest.TestCase):
    def test_batch_uses_archived_costs_and_pins_the_local_worker(self):
        worker = ROOT / "build/lisa-worker"
        with ZipFile(ROOT / "examples/traces/batch-link-five.zip") as archive:
            historical = json.loads(archive.read("calibration.json"))
        with TemporaryDirectory() as directory:
            path = Path(directory) / "calibration.json"
            command = [sys.executable, "-B", str(ROOT / "scripts/benchmark_heterogeneous.py"),
                       directory, "--batch", "--stage", "controls"]
            subprocess.run(command, check=True, capture_output=True)
            config = json.loads(path.read_text())
            actual = hashlib.sha256(worker.read_bytes()).hexdigest()
            self.assertEqual(config, dict(historical, execution_worker_sha256=actual))

            config["execution_worker_sha256"] = "0" * 64
            path.write_text(json.dumps(config))
            result = subprocess.run(command, capture_output=True, text=True)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("worker differs from campaign", result.stderr)

            config["execution_worker_sha256"] = actual
            config["costs"] = {}
            path.write_text(json.dumps(config))
            result = subprocess.run(command, capture_output=True, text=True)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("batch calibration differs", result.stderr)


@unittest.skipUnless(os.name == "posix", "the native GGML worker runs under Linux / WSL")
class BatchAuditTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        path = ROOT / "examples/block.lisa"
        cls.source = path.read_text(encoding="utf-8").encode()
        cls.program = parse(cls.source.decode(), str(path))
        base = load_fixture(ROOT / "examples/block-five.json", cls.program)
        tokens = base.streams["demo"]
        cls.fixture = Fixture(base.parameters, {"r0": tokens, "r1": tokens[::-1]})
        stack = ExitStack()
        cls.addClassCleanup(stack.close)
        cls.pool = stack.enter_context(WorkerPool(ROOT / "build/lisa-worker"))
        keys = calibrate(Execution(cls.program, cls.fixture, 2, cls.source), cls.pool, repeats=1)
        # Fixed dyadic costs make the test independent of benchmark timings.
        cls.costs = {key: 0.25 if json.loads(key)[0] == "silu" else 0.125 for key in keys}

    def make_case(self, scenario, variant=1, elapsed=0.0625):
        case = {"scenario": scenario, "policy": MODEL, "horizon": 16, "early_link": True,
                "charge_calls": True, "scale": 1, "fast_worker": "w1", "variant": variant, "window": 2}
        landscape = Landscape(scenario, self.costs, scale=1, fast_worker="w1", variant=variant)
        case["landscape"] = landscape.describe()
        rejected = False

        def ask(model, prompt, schema, *, context_usage):
            nonlocal rejected
            context_usage.append((64, 10))
            if not rejected and '"regime":"down"' in prompt:
                rejected = True
                return {"priority": "unsupported"}
            return {"priority": "earliest"}

        policy = make_policy(MODEL, 16, ask=ask, clock=cycle((0.0, elapsed)).__next__, early_link=True)
        execution = Execution(self.program, self.fixture, 2, self.source)
        execution.trace["fixture_sha256"] = self.fixture.digest()
        case.update(report=simulate(execution, self.pool, landscape, policy, True),
                    calls=policy.calls, trace=execution.trace, outputs=execution.outputs())
        return json.loads(json.dumps(case, allow_nan=False))

    def audit(self, case):
        audit_case(case, self.source, self.program, self.fixture, self.costs, self.pool)

    def test_round_trip_on_two_streams_with_and_without_early_renewal(self):
        for scenario in "BD":
            with self.subTest(scenario=scenario):
                case = self.make_case(scenario)
                commits = [event for event in case["trace"]["events"] if event["event"] == "dispatch"]
                indices = {event["observation"]: i for i, event in enumerate(commits)}
                accepted = [call for call in case["calls"] if call["rejection"] is None]
                self.assertEqual(len(commits), 2 * 5 * 27)
                self.assertEqual({run: len(result["output"]) for run, result in case["outputs"].items()},
                                 {"r0": 5, "r1": 5})
                links = [call for call in case["calls"] if call["renewal_reason"] == "link"]
                if scenario == "B":
                    self.assertEqual([indices[call["observation"]] for call in accepted], list(range(0, 270, 16)))
                    self.assertEqual(links, [])
                else:
                    first, retry = links[:2]
                    self.assertIsNotNone(first["rejection"])
                    self.assertIsNone(retry["rejection"])
                    self.assertEqual(first["link_certificate"], retry["link_certificate"])
                    certificate = retry["link_certificate"]
                    self.assertEqual(indices[retry["observation"]], 59)
                    self.assertEqual(certificate["lease_remaining"], 5)
                    self.assertEqual(certificate["previous_pair"],
                                     {"activation": "r0:1:block.attn.h0.prefix_v", "worker": "w1",
                                      "delay_s": 0.125 / 4 + 16 / 4096})
                    self.assertEqual(certificate["current_pair"],
                                     {"activation": "r0:0:block.mlp.activated", "worker": "w1",
                                      "delay_s": 0.25 / 4})
                    self.assertEqual(case["report"]["consultation_s"], len(case["calls"]) / 16)
                self.audit(case)

    def test_round_trip_on_the_three_outage_profile(self):
        case = self.make_case("D", variant=2, elapsed=0.5)
        calendar = case["landscape"]["calendar"]
        phases = [(entry["start_s"], entry["regime"], entry["rate_Bps"]) for entry in calendar]
        self.assertEqual(phases, [(0, "good", 4096), (13 / 8, "down", 0), (28 / 8, "good", 4096),
                                  (53 / 8, "down", 0), (68 / 8, "good", 4096),
                                  (93 / 8, "down", 0), (108 / 8, "good", 4096)])
        self.assertGreater(case["report"]["makespan_s"], 108 / 8)
        self.audit(case)

        case["landscape"]["calendar"][-2]["start_s"] += 0.125
        with self.assertRaisesRegex(ValueError, "landscape configuration differs"):
            self.audit(case)

        case = self.make_case("B")
        case["variant"] = 2
        with self.assertRaisesRegex(ValueError, "invalid calendar variant"):
            self.audit(case)

    def test_rejects_missing_or_tampered_link_evidence(self):
        original = self.make_case("D")
        for field in ("queue_work_B", "lease_remaining", "previous_rate_Bps"):
            with self.subTest(field=field):
                case = deepcopy(original)
                link = next(call for call in case["calls"] if call["renewal_reason"] == "link")
                link["link_certificate"][field] += 1
                with self.assertRaisesRegex(ValueError, "incorrect link certificate"):
                    self.audit(case)

        case = deepcopy(original)
        link = next(call for call in case["calls"] if call["renewal_reason"] == "link")
        link["link_certificate"]["previous_pair"]["worker"] = "w0"
        with self.assertRaisesRegex(ValueError, "incorrect link certificate"):
            self.audit(case)

        case = deepcopy(original)
        observation = link["observation"]
        case["calls"] = [call for call in case["calls"] if call["observation"] != observation]
        with self.assertRaisesRegex(ValueError, "missing or unexpected renewal"):
            self.audit(case)

        case = deepcopy(original)
        link = next(call for call in case["calls"] if call["renewal_reason"] == "link")
        link["snapshot"]["telemetry"]["now_s"] += 0.125
        with self.assertRaisesRegex(ValueError, "incorrect pre-consultation link state"):
            self.audit(case)

    def test_rejects_an_extra_consultation_without_an_inversion(self):
        case = self.make_case("B")
        commits = [event for event in case["trace"]["events"] if event["event"] == "dispatch"]
        extra = deepcopy(case["calls"][0])
        extra["decision"] = {key: value for key, value in commits[1].items() if key != "event"}
        extra["observation"] = commits[1]["observation"]
        extra["renewal_reason"] = "link"
        case["calls"].insert(1, extra)
        with self.assertRaisesRegex(ValueError, "missing or unexpected renewal"):
            self.audit(case)

    def test_rejects_bit_corruption_in_the_second_stream(self):
        case = self.make_case("B")
        case["outputs"]["r1"]["output"][0][0] += 1e-6
        with self.assertRaisesRegex(ValueError, "FP32 bit level"):
            self.audit(case)
