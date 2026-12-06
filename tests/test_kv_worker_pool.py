"""Exercise the resident KV framing through the asynchronous pool API."""

import math
import os
from pathlib import Path
from threading import Event
import unittest
from unittest.mock import patch

from lisa.workers import KVHandle, KVName, Tensor, WireBytes, WorkerError, WorkerPool


WORKER = Path(__file__).resolve().parents[1] / "build" / "lisa-worker"


@unittest.skipUnless(WORKER.is_file() and os.name == "posix", "build the GGML worker under Linux")
class KVWorkerPoolTests(unittest.TestCase):
    def complete(self, pool, worker):
        completion = pool.receive_completion(timeout=2)
        self.assertIsNotNone(completion)
        self.assertEqual(completion.worker, worker)
        return completion

    def test_exact_framing_for_local_and_transient_reads_of_historical_prefix(self):
        k = KVName(run=2, head=1, kind="K")
        row = Tensor((3,), (1, 2, 0))
        query = Tensor((3,), (2, 1, 4))
        with WorkerPool(WORKER) as pool:
            pool.submit_kv_init(0, k, row.shape[0])
            initial = self.complete(pool, 0)
            self.assertIsInstance(initial.result, KVHandle)
            self.assertEqual((initial.result.name, initial.result.length, initial.result.width), (k, 0, 3))
            self.assertEqual(initial.request, WireBytes(36, 0, 0))
            self.assertEqual(initial.response, WireBytes(20, 0, 0))

            pool.submit_kv_append(initial.result, row)
            appended = self.complete(pool, 0)
            first = appended.result
            self.assertEqual(first.length, 1)
            self.assertEqual(appended.request, WireBytes(44, 12, 0))
            self.assertEqual(appended.response, WireBytes(20, 0, 0))

            pool.submit_kv_append(first, Tensor((3,), (2, 0, 1)))
            latest = self.complete(pool, 0).result
            self.assertEqual((first.length, latest.length), (1, 2))

            pool.submit_kv_compute(first, "scaled_dot", query)
            local = self.complete(pool, 0)
            self.assertEqual(local.result.shape, (1,))
            self.assertAlmostEqual(local.result.values[0], 4 / math.sqrt(3), places=6)
            self.assertEqual(local.request, WireBytes(44, 0, 12))
            self.assertEqual(local.response, WireBytes(16, 0, 4))

            pool.submit_kv_export(first)
            export = self.complete(pool, 0)
            self.assertEqual(export.result, Tensor((1, 3), row.values))
            self.assertEqual(export.request, WireBytes(36, 0, 0))
            self.assertEqual(export.response, WireBytes(20, 12, 0))

            pool.submit_kv_snapshot_compute(1, "scaled_dot", query, export.result)
            remote = self.complete(pool, 1)
            self.assertEqual(remote.result, local.result)
            self.assertEqual(remote.request, WireBytes(32, 12, 12))
            self.assertEqual(remote.request.total_bytes, 56)
            self.assertEqual(remote.response, local.response)

            pool.submit_kv_drop(latest)
            dropped = self.complete(pool, 0)
            self.assertIsNone(dropped.result)
            self.assertEqual(dropped.request, WireBytes(36, 0, 0))
            self.assertEqual(dropped.response, initial.response)

    def test_name_ownership_is_reserved_until_drop_acknowledgement(self):
        k = KVName(run=0, head=0, kind="K")
        v = KVName(run=0, head=0, kind="V")
        with WorkerPool(WORKER) as pool:
            pool.submit_kv_init(0, k, 3)
            with self.assertRaisesRegex(WorkerError, "assigned to worker 0"):
                pool.submit_kv_init(1, k, 3)
            pool.submit_kv_init(1, v, 2)
            completions = [pool.receive_completion(timeout=2) for _ in range(2)]
            self.assertTrue(all(completion is not None for completion in completions))
            handles = {reply.worker: reply.result for reply in completions}
            self.assertEqual({worker: handle.name for worker, handle in handles.items()}, {0: k, 1: v})

            pool.submit_kv_drop(handles[0])
            with self.assertRaisesRegex(WorkerError, "assigned to worker 0"):
                pool.submit_kv_init(1, k, 3)
            self.complete(pool, 0)

            pool.submit_kv_init(1, k, 3)
            rebound = self.complete(pool, 1).result
            with self.assertRaisesRegex(WorkerError, "inactive generation"):
                pool.submit_kv_export(handles[0])
            pool.submit_kv_drop(rebound)
            self.complete(pool, 1)
            pool.submit_kv_init(1, k, 3)
            recreated = self.complete(pool, 1).result
            with self.assertRaisesRegex(WorkerError, "inactive generation"):
                pool.submit_kv_export(rebound)
            pool.submit_kv_export(recreated)
            self.assertEqual(self.complete(pool, 1).result, Tensor((0, 3), ()))

    def test_worker_rejects_stale_mutations_and_preserves_independent_kv_matrices(self):
        with WorkerPool(WORKER, count=1) as pool:
            pool.submit_kv_init(0, KVName(run=0, head=0, kind="K"), 2)
            key = self.complete(pool, 0).result
            pool.submit_kv_init(0, KVName(run=0, head=0, kind="V"), 2)
            value = self.complete(pool, 0).result

            row = Tensor((2,), (2, 4))
            pool.submit_kv_append(value, row)
            latest = self.complete(pool, 0).result
            for submit, argument in ((pool.submit_kv_append, (value, row)),
                                     (pool.submit_kv_drop, (value,))):
                with self.subTest(operation=submit.__name__):
                    submit(*argument)
                    with self.assertRaisesRegex(WorkerError, "latest view") as caught:
                        pool.receive_completion(timeout=2)
                    self.assertEqual(caught.exception.worker, 0)
                    self.assertIsNotNone(caught.exception.request)
                    self.assertIsNotNone(caught.exception.response)
                    self.assertEqual(caught.exception.response.kv_bytes, 0)

            pool.submit_kv_compute(latest, "weighted_sum", Tensor((1,), (0.5,)))
            self.assertEqual(self.complete(pool, 0).result, Tensor((2,), (1, 2)))
            pool.submit_kv_export(key)
            self.assertEqual(self.complete(pool, 0).result, Tensor((0, 2), ()))

    def test_owner_loss_takes_precedence_over_a_queued_transient_result(self):
        with WorkerPool(WORKER) as pool:
            row = Tensor((2,), (1, 2))
            pool.submit_kv_init(0, KVName(run=0, head=0, kind="K"), 2)
            initial = self.complete(pool, 0).result
            pool.submit_kv_append(initial, row)
            handle = self.complete(pool, 0).result
            pool.submit_kv_export(handle)
            matrix = self.complete(pool, 0).result

            queued = Event()
            enqueue = pool._results.put

            def signal_completion(completion):
                enqueue(completion)
                queued.set()

            with patch.object(pool._results, "put", side_effect=signal_completion):
                pool.submit_kv_snapshot_compute(1, "scaled_dot", row, matrix)
                self.assertTrue(queued.wait(timeout=2))
            owner = pool._workers[0].process
            owner.kill()
            owner.wait(timeout=2)
            with self.assertRaisesRegex(WorkerError, "exited with status") as caught:
                pool.receive_completion(timeout=2)
            self.assertEqual(caught.exception.worker, 0)
            with self.assertRaises(WorkerError):
                pool.receive_completion(timeout=0)

    def test_handles_cannot_cross_pool_sessions(self):
        name = KVName(run=4, head=2, kind="K")
        pool = WorkerPool(WORKER, count=1)
        with pool:
            pool.submit_kv_init(0, name, 2)
            initial = self.complete(pool, 0).result
            with WorkerPool(WORKER, count=1) as other:
                other.submit_kv_init(0, name, 2)
                self.complete(other, 0)
                with self.assertRaisesRegex(WorkerError, "another pool session"):
                    other.submit_kv_export(initial)
                self.assertIsNone(other.receive_completion(timeout=0))
        with pool:
            pool.submit_kv_init(0, name, 2)
            current = self.complete(pool, 0).result
            with self.assertRaisesRegex(WorkerError, "another pool session"):
                pool.submit_kv_append(initial, Tensor((2,), (0, 0)))
            pool.submit_kv_export(current)
            self.assertEqual(self.complete(pool, 0).result, Tensor((0, 2), ()))

    def test_legacy_requests_can_be_accounted_for_or_received_as_tuples(self):
        vector = Tensor((2,), (1, 2))
        with WorkerPool(WORKER, count=1) as pool:
            self.assertIsNone(pool.submit(0, "identity", (vector,)))
            measured = self.complete(pool, 0)
            self.assertEqual(measured.result, vector)
            self.assertEqual(measured.request, WireBytes(20, 0, 8))
            self.assertEqual(measured.response, WireBytes(16, 0, 8))
            pool.submit(0, "identity", (vector,))
            self.assertEqual(pool.receive(timeout=2), (0, vector))


if __name__ == "__main__":
    unittest.main()
