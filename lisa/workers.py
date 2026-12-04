"""Tensor primitives executed in persistent local GGML processes."""

from collections.abc import Sequence
from dataclasses import dataclass
import math
import os
from pathlib import Path
from queue import Empty, Queue
import struct
import subprocess
from threading import Thread
import time
from typing import BinaryIO


_MAX_FRAME = 32 * 1024 * 1024
_OPCODES = {
    "linear": 1,
    "append": 2,
    "scaled_dot": 3,
    "softmax": 4,
    "weighted_sum": 5,
    "identity": 6,
    "rms_norm": 7,
    "concat": 8,
    "add": 9,
    "mul": 10,
    "silu": 11,
}


class WorkerError(RuntimeError):
    """A worker exited or could not complete its request."""

    def __init__(self, message: str, *, worker: int | None = None):
        self.worker = worker
        super().__init__(message if worker is None else f"worker {worker}: {message}")


@dataclass(frozen=True)
class Tensor:
    """Contiguous row-major tensor for the FP32 worker protocol."""

    shape: tuple[int, ...]
    values: tuple[float, ...]

    def __post_init__(self) -> None:
        shape = tuple(self.shape)
        values = tuple(self.values)
        _check_shape(shape)
        if len(values) != math.prod(shape):
            raise ValueError(f"{shape} does not describe {len(values)} values")
        format_ = f"<{len(values)}f"
        try:
            normalized = struct.unpack(format_, struct.pack(format_, *map(_round_integer, values)))
        except (OverflowError, struct.error) as error:
            raise ValueError("tensor value cannot be represented in FP32") from error
        if any(not math.isfinite(value) for value in normalized):
            raise ValueError("tensor values must be finite FP32 numbers")
        object.__setattr__(self, "shape", shape)
        object.__setattr__(self, "values", normalized)


def _round_integer(value: int | float) -> int | float:
    if type(value) not in (int, float):
        raise ValueError("tensor data must be numbers")
    if type(value) is not int or value.bit_length() <= 53:
        return value
    if value.bit_length() > 128:
        raise OverflowError("integer exceeds the FP32 range")
    # Round large integers directly to 24 significand bits to avoid rounding
    # twice through a Python float (binary64) and then FP32.
    unit = 1 << (value.bit_length() - 24)
    quotient, remainder = divmod(value, unit)
    if remainder * 2 > unit or (remainder * 2 == unit and quotient % 2):
        quotient += 1
    return quotient * unit


def _check_shape(shape: tuple[int, ...]) -> None:
    if len(shape) not in (1, 2):
        raise ValueError("only tensors of rank 1 or 2 are supported")
    if any(type(size) is not int or not 0 <= size <= _MAX_FRAME // 4 for size in shape):
        raise ValueError("invalid tensor extent")
    if shape[-1] == 0:
        raise ValueError("only matrices may have zero rows")
    if math.prod(shape) > _MAX_FRAME // 4:
        raise ValueError("tensor too large")


def _request(op: str, inputs: Sequence[Tensor]) -> bytes:
    if op not in _OPCODES:
        raise ValueError(f"unknown worker operation {op!r}")
    expected_count = 1 if op in ("softmax", "identity", "silu") else 2
    if len(inputs) != expected_count:
        raise ValueError(f"{op} expects {expected_count} operands")
    size = 8 + sum(4 * (1 + len(tensor.shape) + len(tensor.values)) for tensor in inputs)
    if size > _MAX_FRAME:
        raise ValueError("worker request too large")
    data = bytearray(struct.pack("<III", size, _OPCODES[op], len(inputs)))
    for tensor in inputs:
        data.extend(struct.pack(f"<I{len(tensor.shape)}I", len(tensor.shape), *tensor.shape))
        data.extend(struct.pack(f"<{len(tensor.values)}f", *tensor.values))
    return bytes(data)


def _read(stream: BinaryIO, size: int) -> bytes:
    data = stream.read(size)
    if len(data) != size:
        raise WorkerError("worker pipe closed in the middle of a response")
    return data


def _response(stream: BinaryIO) -> Tensor:
    (size,) = struct.unpack("<I", _read(stream, 4))
    if not 4 <= size <= _MAX_FRAME:
        raise WorkerError("invalid response frame length")
    data = _read(stream, size)
    (status,) = struct.unpack_from("<I", data)
    if status == 1:
        raise WorkerError(data[4:].decode("utf-8", errors="replace"))
    if status != 0 or size < 12:
        raise WorkerError("invalid response status or tensor header")
    (rank,) = struct.unpack_from("<I", data, 4)
    if rank not in (1, 2) or size < 8 + rank * 4:
        raise WorkerError("invalid response tensor rank")
    shape = struct.unpack_from(f"<{rank}I", data, 8)
    _check_shape(shape)
    count = math.prod(shape)
    offset = 8 + rank * 4
    if size != offset + count * 4:
        raise WorkerError("response length does not match the shape")
    return Tensor(shape, struct.unpack_from(f"<{count}f", data, offset))


@dataclass
class _Worker:
    process: subprocess.Popen
    requests: Queue
    thread: Thread


class WorkerPool:
    """One outstanding request per worker, with completions in arrival order."""

    def __init__(self, executable: str | Path, count: int = 2):
        if type(count) is not int or count < 1:
            raise ValueError("at least one worker is required")
        self._executable = Path(executable).resolve()
        self._count = count
        self._workers: list[_Worker] = []
        self._busy: set[int] = set()
        self._results: Queue[tuple[int, Tensor | WorkerError]] = Queue()
        self._failure: WorkerError | None = None

    @property
    def pids(self) -> tuple[int, ...]:
        return tuple(worker.process.pid for worker in self._workers)

    def __enter__(self):
        if self._workers:
            raise WorkerError("worker pool is already running")
        self._failure = None
        self._results = Queue()
        try:
            for index in range(self._count):
                try:
                    process = subprocess.Popen(
                        [str(self._executable)], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                    )
                except OSError as error:
                    raise WorkerError(str(error), worker=index) from error
                requests = Queue()
                thread = Thread(target=self._serve, args=(index, process, requests), daemon=True)
                self._workers.append(_Worker(process, requests, thread))
                thread.start()
        except BaseException:
            self.close()
            raise
        return self

    def __exit__(self, exc_type, exc, traceback):
        self.close()

    def close(self) -> None:
        for worker in self._workers:
            worker.requests.put(None)
        for worker in self._workers:
            process = worker.process
            try:
                process.wait(timeout=0.25)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
            if worker.thread.ident is not None:
                worker.thread.join()
            else:
                process.stdin.close()
                process.stdout.close()
        self._workers.clear()
        self._busy.clear()

    def _serve(self, index: int, process: subprocess.Popen, requests: Queue) -> None:
        with process.stdin as incoming, process.stdout as outgoing:
            while (request := requests.get()) is not None:
                try:
                    remaining = memoryview(request)
                    while remaining:
                        written = os.write(incoming.fileno(), remaining)
                        if written == 0:
                            raise WorkerError("worker pipe refused the request")
                        remaining = remaining[written:]
                    result = _response(outgoing)
                except (OSError, ValueError, WorkerError) as error:
                    self._results.put((index, WorkerError(str(error), worker=index)))
                    return
                self._results.put((index, result))

    def _check(self) -> None:
        if self._failure is not None:
            raise self._failure
        if not self._workers:
            raise WorkerError("worker pool is closed")
        for index, worker in enumerate(self._workers):
            status = worker.process.poll()
            if status is not None:
                self._failure = WorkerError(f"exited with status {status}", worker=index)
                raise self._failure

    def submit(self, worker: int, op: str, inputs: Sequence[Tensor]) -> None:
        self._check()
        if type(worker) is not int or not 0 <= worker < len(self._workers):
            raise ValueError(f"unknown worker {worker!r}")
        if worker in self._busy:
            raise WorkerError("already has a pending request", worker=worker)
        request = _request(op, inputs)
        self._busy.add(worker)
        self._workers[worker].requests.put(request)

    def receive(self, timeout: float | None = None) -> tuple[int, Tensor] | None:
        if timeout is not None and (not math.isfinite(timeout) or timeout < 0):
            raise ValueError("timeout must be finite and nonnegative")
        deadline = None if timeout is None else time.monotonic() + timeout
        while True:
            if self._failure is not None:
                raise self._failure
            if not self._busy:
                self._check()
                return None
            wait = 0.05 if deadline is None else min(0.05, max(0, deadline - time.monotonic()))
            try:
                index, result = self._results.get(timeout=wait)
            except Empty:
                self._check()
                if deadline is not None and time.monotonic() >= deadline:
                    return None
                continue
            self._busy.remove(index)
            if isinstance(result, WorkerError):
                self._failure = result
                raise result
            return index, result
