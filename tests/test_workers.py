import json
import math
import os
from pathlib import Path
import signal
import struct
import subprocess
from tempfile import TemporaryDirectory
import time
from types import SimpleNamespace
import unittest

from lisa.fixture import load_fixture
from lisa.workers import Tensor, WorkerError, WorkerPool


WORKER = Path(__file__).resolve().parents[1] / "build" / "lisa-worker"


class TensorTests(unittest.TestCase):
    def test_rounds_values_to_f32_on_construction(self):
        rounded_up = (1 << 80) + (1 << 57)
        above_midpoint = (1 << 80) + (1 << 56) + 1
        tensor = Tensor((5,), (16777217, 0.1, above_midpoint, -above_midpoint, 3.4028235e38))
        self.assertEqual(tensor.values, (
            16777216.0, 0.10000000149011612, float(rounded_up), -float(rounded_up),
            float.fromhex("0x1.fffffep127"),
        ))

    def test_rejects_nonfinite_or_out_of_range_inputs(self):
        for value in (float("inf"), float("nan"), 1e39, -1e39, 10**500, 2**128):
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, "FP32"):
                Tensor((1,), (value,))

    def test_fixture_uses_the_same_f32_boundary_at_load_time(self):
        program = SimpleNamespace(parameters={"weight": (1,)}, input="token",
                                  shape=lambda port, t: (1,))
        data = {"parameters": {"weight": [16777217]}, "runs": {"run": [[0.1]]}}
        with TemporaryDirectory() as directory:
            path = Path(directory) / "fixture.json"
            path.write_text(json.dumps(data), encoding="utf-8")
            fixture = load_fixture(path, program)
            self.assertEqual(fixture.parameters["weight"].values, (16777216.0,))
            self.assertEqual(fixture.streams["run"][0].values, (0.10000000149011612,))
            for value in (1e39, 10**500, float("inf")):
                data["runs"]["run"] = [[value]]
                path.write_text(json.dumps(data), encoding="utf-8")
                with self.subTest(value=value), self.assertRaisesRegex(ValueError, "FP32"):
                    load_fixture(path, program)


@unittest.skipUnless(WORKER.is_file() and os.name == "posix", "build the GGML worker under Linux")
class WorkerTests(unittest.TestCase):
    def compute(self, pool, worker, op, *inputs):
        pool.submit(worker, op, inputs)
        result = pool.receive(timeout=2)
        self.assertIsNotNone(result)
        producer, tensor = result
        self.assertEqual(producer, worker)
        return tensor

    def compare(self, tensor, shape, reference):
        self.assertEqual(tensor.shape, shape)
        for actual, expected in zip(tensor.values, reference, strict=True):
            self.assertTrue(math.isclose(actual, expected, abs_tol=1e-5, rel_tol=1e-4))

    def test_pipeline_passes_tensors_between_processes(self):
        with WorkerPool(WORKER, count=2) as pool:
            pids = pool.pids
            self.assertEqual(len(set(pids)), 2)

            query = self.compute(pool, 0, "linear", Tensor((2,), (1, 2)),
                                 Tensor((3, 2), (1, 0, 0, 1, 2, 1)))
            self.compare(query, (3,), (1, 2, 4))

            empty = Tensor((0, 3), ())
            keys = self.compute(pool, 1, "append", empty, Tensor((3,), (1, 2, 0)))
            keys = self.compute(pool, 1, "append", keys, Tensor((3,), (0, 3, 1)))
            scores = self.compute(pool, 1, "scaled_dot", query, keys)
            expected_scores = [5 / math.sqrt(3), 10 / math.sqrt(3)]
            self.compare(scores, (2,), expected_scores)

            weights = self.compute(pool, 0, "softmax", scores)
            odds = math.exp(expected_scores[0] - expected_scores[1])
            first = odds / (1 + odds)
            second = 1 - first
            self.compare(weights, (2,), (first, second))

            result = self.compute(pool, 1, "weighted_sum", weights, Tensor((2, 3), (2, 1, 3, 1, 6, 4)))
            self.compare(result, (3,), (2 * first + second, first + 6 * second, 3 * first + 4 * second))
            self.assertEqual(pool.pids, pids)

    def test_elementwise_arithmetic_preserves_shapes(self):
        with WorkerPool(WORKER, count=1) as pool:
            for shape in ((6,), (2, 3), (0, 3)):
                count = math.prod(shape)
                left = Tensor(shape, (1, -2, 0, 4, -5, 6)[:count])
                right = Tensor(shape, (2, 5, -3, 1, 2, -4)[:count])
                with self.subTest(shape=shape):
                    self.assertEqual(
                        self.compute(pool, 0, "add", left, right),
                        Tensor(shape, (3, 3, -3, 5, -3, 2)[:count]),
                    )
                    self.assertEqual(
                        self.compute(pool, 0, "mul", left, right),
                        Tensor(shape, (2, -10, 0, 4, -10, -24)[:count]),
                    )

    def test_concat_orders_vectors_with_different_lengths(self):
        left = Tensor((2,), (3.125, -0.5))
        right = Tensor((3,), (1.5, 0, -2))
        with WorkerPool(WORKER, count=1) as pool:
            self.assertEqual(self.compute(pool, 0, "concat", left, right),
                             Tensor((5,), left.values + right.values))

    def test_rms_norm_matches_binary64_reference(self):
        with WorkerPool(WORKER, count=1) as pool:
            for values, gains in (
                ((0, 0, 0), (1, -2, 3)),
                ((1e-4, -3e-4, 2e-4), (-2, 3, 0)),
                ((3, 4, -8), (2, -1, 0.125)),
                ((3.4028235e38,), (3.4028235e38,)),
                ((1e20, -1e20, 1e-35), (1, -1, 1e38)),
                ((1e17, -1e17, 1e-35), (1, -1, 1e38)),
            ):
                shape = (len(values),)
                with self.subTest(values=values):
                    inputs, gain = Tensor(shape, values), Tensor(shape, gains)
                    result = self.compute(pool, 0, "rms_norm", inputs, gain)
                    self.assertEqual(result.shape, shape)
                    divisor = math.sqrt(math.fsum(x * x for x in inputs.values) / len(values) + 1e-5)
                    for actual, x, weight in zip(result.values, inputs.values, gain.values, strict=True):
                        self.assertTrue(math.isclose(actual, x / divisor * weight, rel_tol=2e-6))

    def test_silu_matches_stable_reference_over_f32_range(self):
        values = (-1000, -99, -90, -15, -2, -0.125, 0, 0.125, 2, 15, 1000, 3e38, -90)
        inputs = Tensor((len(values),), values)
        with WorkerPool(WORKER, count=1) as pool:
            result = self.compute(pool, 0, "silu", inputs)
            self.assertEqual(result.shape, inputs.shape)
            for actual, x in zip(result.values, inputs.values, strict=True):
                exp_neg_abs = math.exp(-abs(x))
                expected = x * exp_neg_abs / (1 + exp_neg_abs) if x < 0 else x / (1 + exp_neg_abs)
                self.assertTrue(math.isclose(actual, expected, rel_tol=2e-6, abs_tol=2**-149),
                                (x, actual, expected))

    def test_new_operations_reject_bad_shapes(self):
        vector = Tensor((2,), (1, 2))
        row = Tensor((1, 2), (1, 2))
        for op, inputs, error in (
            ("rms_norm", (vector, Tensor((1,), (1,))), "same length"),
            ("rms_norm", (row, row), "two vectors"),
            ("concat", (vector, row), "two vectors"),
            ("add", (vector, row), "identical shapes"),
            ("mul", (Tensor((0, 2), ()), Tensor((0, 3), ())), "identical shapes"),
            ("silu", (row,), "expected a vector"),
        ):
            with self.subTest(op=op, shapes=[value.shape for value in inputs]):
                with WorkerPool(WORKER, count=1) as pool:
                    pool.submit(0, op, inputs)
                    with self.assertRaisesRegex(WorkerError, error):
                        pool.receive(timeout=2)

    def test_exact_arity_is_checked_before_reading_operands(self):
        tensor = Tensor((1,), (1,))
        with WorkerPool(WORKER, count=1) as pool:
            with self.assertRaisesRegex(ValueError, "silu expects 1 operand"):
                pool.submit(0, "silu", (tensor, tensor))
            with self.assertRaisesRegex(ValueError, "add expects 2 operands"):
                pool.submit(0, "add", (tensor,))
            self.assertEqual(self.compute(pool, 0, "identity", tensor), tensor)

        requests = struct.pack("<9I", 8, 11, 2, 8, 9, 1, 8, 12, 1)
        requests += struct.pack("<5If", 20, 6, 1, 1, 1, 1.0)
        reply = subprocess.run([WORKER], input=requests, capture_output=True, timeout=2, check=True)
        offset = 0
        for error in (b"wrong number of operands", b"wrong number of operands", b"unknown operation"):
            size, status = struct.unpack_from("<II", reply.stdout, offset)
            self.assertEqual(status, 1)
            self.assertEqual(reply.stdout[offset + 8:offset + 4 + size], error)
            offset += 4 + size
        self.assertEqual(reply.stdout[offset:], struct.pack("<4If", 16, 0, 1, 1, 1.0))

    def test_numeric_overflow_reports_failure(self):
        inputs = Tensor((1,), (3e38,))
        for op, operands in (
            ("add", (inputs, inputs)),
            ("mul", (inputs, inputs)),
            ("rms_norm", (Tensor((2,), (1e20, 0)), Tensor((2,), (3e38, 1)))),
        ):
            with self.subTest(op=op), WorkerPool(WORKER, count=1) as pool:
                pool.submit(0, op, operands)
                with self.assertRaisesRegex(WorkerError, "non-finite result"):
                    pool.receive(timeout=2)

    def test_poll_and_receive_two_outstanding_requests(self):
        with WorkerPool(WORKER) as pool:
            self.assertIsNone(pool.receive(timeout=0))
            for worker in (0, 1):
                pool.submit(worker, "softmax", [Tensor((2,), (10000, 10000))])
            result_a = pool.receive(timeout=2)
            result_b = pool.receive(timeout=2)
            self.assertIsNotNone(result_a)
            self.assertIsNotNone(result_b)
            self.assertEqual({result_a[0], result_b[0]}, {0, 1})
            for _, tensor in (result_a, result_b):
                self.compare(tensor, (2,), (0.5, 0.5))

    def test_multiple_frames_larger_than_a_pipe_buffer(self):
        source = Tensor((128 * 1024,), (0.5,) * (128 * 1024))
        with WorkerPool(WORKER) as pool:
            for worker in (0, 1):
                pool.submit(worker, "identity", [source])
            results = dict(pool.receive(timeout=2) for _ in range(2))
            self.assertEqual(results, {0: source, 1: source})

    def test_identity_across_workers_preserves_normalized_f32_values(self):
        source = Tensor((2,), (16777217, 0.1))
        with WorkerPool(WORKER) as pool:
            pool.submit(0, "identity", [source])
            _, transferred = pool.receive(timeout=2)
            pool.submit(1, "identity", [transferred])
            self.assertEqual(pool.receive(timeout=2), (1, source))

    def test_worker_loss_identifies_worker(self):
        with WorkerPool(WORKER) as pool:
            os.kill(pool.pids[1], signal.SIGKILL)
            deadline = time.monotonic() + 2
            with self.assertRaises(WorkerError) as failure:
                # Polling the idle pool must detect a process exit as well.
                while time.monotonic() < deadline:
                    pool.receive(timeout=0)
                    time.sleep(0.005)
            self.assertEqual(failure.exception.worker, 1)

    def test_invalid_operation_input_reports_worker_and_preserves_no_result(self):
        with WorkerPool(WORKER) as pool:
            pool.submit(0, "linear", [Tensor((2,), (1, 2)), Tensor((3, 1), (2, 3, 4))])
            with self.assertRaisesRegex(WorkerError, "matrix width differs") as failure:
                pool.receive(timeout=2)
            self.assertEqual(failure.exception.worker, 0)
            with self.assertRaises(WorkerError):
                pool.receive(timeout=0)

    def test_partial_frame_fails_at_end_of_pipe(self):
        result = subprocess.run(
            [WORKER], input=struct.pack("<I", 12) + b"\0",
            capture_output=True, timeout=2, check=False,
        )
        self.assertEqual(result.returncode, 1)
        self.assertIn(b"truncated frame", result.stderr)


if __name__ == "__main__":
    unittest.main()
