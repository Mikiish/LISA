"""Measure native worker round trips for the four-head resident workload."""

from collections import deque
from statistics import median
from time import perf_counter_ns

from .driver import WORKERS
from .fixture import four_streams
from .resident import ResidentExecution
from .sim_clock import cost_key
from .workers import KVHandle, WorkerError, WorkerPool


class _CalibrationPass:
    def __init__(self, pool):
        self.pool = pool
        self.replies = deque()
        self.samples = {}

    def _exchange(self, worker, submit, args, *, op=None, shapes=()):
        # Isolate each physical round trip while preserving the driver's
        # submit/receive contract and using its actual operands and KV handles.
        started = perf_counter_ns()
        submit(*args)
        reply = self.pool.receive_completion()
        elapsed = perf_counter_ns() - started
        if reply is None or reply.worker != worker:
            raise WorkerError("no matching reply to a calibration request", worker=worker)
        self.replies.append(reply)
        if op is not None:
            result = reply.result
            output_shape = (result.length, result.width) if isinstance(result, KVHandle) else result.shape
            key = cost_key({"op": op, "inputs": [{"shape": shape} for shape in shapes],
                            "shape": output_shape})
            self.samples.setdefault(key, elapsed)

    def submit(self, worker, op, inputs):
        self._exchange(worker, self.pool.submit, (worker, op, inputs),
                       op=op, shapes=[arg.shape for arg in inputs])

    def submit_kv_append(self, handle, row):
        self._exchange(handle.worker, self.pool.submit_kv_append, (handle, row),
                       op="append", shapes=((handle.length, handle.width), row.shape))

    def submit_kv_compute(self, handle, op, vector):
        self._exchange(handle.worker, self.pool.submit_kv_compute, (handle, op, vector),
                       op=op, shapes=(vector.shape, (handle.length, handle.width)))

    def submit_kv_init(self, worker, name, width):
        self._exchange(worker, self.pool.submit_kv_init, (worker, name, width))

    def submit_kv_drop(self, handle):
        self._exchange(handle.worker, self.pool.submit_kv_drop, (handle,))

    def receive_completion(self):
        return self.replies.popleft() if self.replies else None

    def close(self):
        self.pool.close()


def calibrate_resident(program, base_fixture, source_bytes, worker_path, repeats=9):
    """Return warmed median CPU round-trip seconds by operation and concrete shape.

    Run the canonical split placement once for warmup, then take the first
    occurrence of each signature in each repeated four-stream run. Cache
    creation and teardown are required for each pass and excluded from samples.
    """
    if type(repeats) is not int or repeats < 1:
        raise ValueError("calibration repeats must be a positive integer")
    fixture = four_streams(base_fixture)
    samples = []
    with WorkerPool(worker_path, len(WORKERS)) as pool:
        for _ in range(repeats + 1):
            calibration = _CalibrationPass(pool)
            execution = ResidentExecution(program, fixture, 2, source_bytes)
            execution.run(calibration, "split")
            samples.append(calibration.samples)
    warmup, *sampled = samples
    if any(sample.keys() != warmup.keys() for sample in sampled):
        raise RuntimeError("calibration passes covered different operation shapes")
    return {key: median(sample[key] for sample in sampled) / 1e9 for key in warmup}
