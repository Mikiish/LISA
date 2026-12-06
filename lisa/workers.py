"""Tensor primitives executed in persistent local GGML processes."""

from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from itertools import count
import math
import os
from pathlib import Path
from queue import Empty, Queue
import struct
import subprocess
from threading import Thread
import time
from typing import BinaryIO, Literal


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
_KV_OPCODES = {
    "init": 32,
    "append": 33,
    "export": 34,
    "scaled_dot": 35,
    "weighted_sum": 36,
    "drop": 37,
}
_KV_KINDS = {"K": 0, "V": 1}
_KV_COMPUTE_OPS = ("scaled_dot", "weighted_sum")
_MAX_UINT32 = (1 << 32) - 1
_SESSIONS = count(1)


class WorkerError(RuntimeError):
    """A worker exited or could not complete its request."""

    def __init__(self, message: str, *, worker: int | None = None,
                 request: "WireBytes | None" = None, response: "WireBytes | None" = None):
        self.worker = worker
        self.request = request
        self.response = response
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


@dataclass(frozen=True)
class KVName:
    """The stream, head and matrix kind within one pool session."""

    run: int
    head: int
    kind: Literal["K", "V"]

    def __post_init__(self) -> None:
        if any(type(value) is not int or not 0 <= value <= _MAX_UINT32
               for value in (self.run, self.head)):
            raise ValueError("KV run and head must be unsigned 32-bit integers")
        if self.kind not in ("K", "V"):
            raise ValueError("KV kind must be K or V")


@dataclass(frozen=True)
class KVHandle:
    """An immutable prefix of one session's worker-resident KV matrix."""

    worker: int
    name: KVName
    length: int
    width: int
    _session: int = field(repr=False)
    _generation: int = field(repr=False)


@dataclass(frozen=True)
class WireBytes:
    """Bytes in a full wire frame, including its length prefix."""

    header_bytes: int
    kv_bytes: int
    tensor_bytes: int

    @property
    def total_bytes(self) -> int:
        return self.header_bytes + self.kv_bytes + self.tensor_bytes


@dataclass(frozen=True)
class WorkerCompletion:
    worker: int
    result: Tensor | KVHandle | None
    request: WireBytes
    response: WireBytes


@dataclass(frozen=True)
class _PendingRequest:
    data: bytes
    wire: WireBytes
    operation: str | None = None
    handle: KVHandle | None = None


@dataclass(frozen=True)
class _Reply:
    value: Tensor | None
    wire: WireBytes


class _RejectedRequest(WorkerError):
    """A complete error reply that leaves the wire synchronized."""


def _pack_tensor(data: bytearray, tensor: Tensor) -> None:
    data.extend(struct.pack(f"<I{len(tensor.shape)}I", len(tensor.shape), *tensor.shape))
    data.extend(struct.pack(f"<{len(tensor.values)}f", *tensor.values))


def _request(op: str, inputs: Sequence[Tensor], *, snapshot: bool = False) -> _PendingRequest:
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
        _pack_tensor(data, tensor)
    payload_bytes = 4 * sum(len(tensor.values) for tensor in inputs)
    kv_bytes = 4 * len(inputs[1].values) if snapshot else 0
    wire = WireBytes(len(data) - payload_bytes, kv_bytes, payload_bytes - kv_bytes)
    return _PendingRequest(bytes(data), wire, "snapshot" if snapshot else None)


def _kv_request(op: str, handle: KVHandle, operand: Tensor | None = None) -> _PendingRequest:
    shape_bytes = 0 if operand is None else 4 * (1 + len(operand.shape))
    payload_bytes = 0 if operand is None else 4 * len(operand.values)
    size = 32 + shape_bytes + payload_bytes
    if size > _MAX_FRAME:
        raise ValueError("worker request too large")
    data = bytearray(struct.pack(
        "<9I", size, _KV_OPCODES[op], handle._session, handle.name.run, handle.name.head,
        _KV_KINDS[handle.name.kind], handle.length, handle.width, handle._generation,
    ))
    if operand is not None:
        _pack_tensor(data, operand)
    kv_bytes = payload_bytes if op == "append" else 0
    wire = WireBytes(len(data) - payload_bytes, kv_bytes, payload_bytes - kv_bytes)
    return _PendingRequest(bytes(data), wire, op, handle)


def _read(stream: BinaryIO, size: int) -> bytes:
    data = stream.read(size)
    if len(data) != size:
        raise WorkerError("worker pipe closed in the middle of a response")
    return data


def _response(stream: BinaryIO, request: _PendingRequest) -> _Reply:
    (size,) = struct.unpack("<I", _read(stream, 4))
    if not 4 <= size <= _MAX_FRAME:
        raise WorkerError("invalid response frame length")
    data = _read(stream, size)
    (status,) = struct.unpack_from("<I", data)
    if status == 1:
        raise _RejectedRequest(data[4:].decode("utf-8", errors="replace"),
                               request=request.wire, response=WireBytes(size + 4, 0, 0))
    if status != 0:
        raise WorkerError("invalid response status")
    handle = request.handle
    if request.operation in ("init", "append", "drop"):
        assert handle is not None
        expected = (handle.length + (request.operation == "append"),
                    handle.width, handle._generation)
        if size != 16 or struct.unpack_from("<3I", data, 4) != expected:
            raise WorkerError("invalid KV acknowledgement")
        return _Reply(None, WireBytes(size + 4, 0, 0))
    if size < 12:
        raise WorkerError("invalid response status or tensor header")
    (rank,) = struct.unpack_from("<I", data, 4)
    if rank not in (1, 2) or size < 8 + rank * 4:
        raise WorkerError("invalid response tensor rank")
    shape = struct.unpack_from(f"<{rank}I", data, 8)
    _check_shape(shape)
    count = math.prod(shape)
    offset = 8 + rank * 4
    payload_bytes = count * 4
    if size != offset + payload_bytes:
        raise WorkerError("response length does not match the shape")
    if handle is not None:
        expected_shape = {
            "export": (handle.length, handle.width),
            "scaled_dot": (handle.length,),
            "weighted_sum": (handle.width,),
        }[request.operation]
        if shape != expected_shape:
            raise WorkerError("KV response shape differs from request")
    tensor = Tensor(shape, struct.unpack_from(f"<{count}f", data, offset))
    kv_bytes = payload_bytes if request.operation == "export" else 0
    return _Reply(tensor, WireBytes(size + 4 - payload_bytes, kv_bytes, payload_bytes - kv_bytes))


def _exchange(incoming: BinaryIO, outgoing: BinaryIO, request: _PendingRequest) -> _Reply:
    remaining = memoryview(request.data)
    while remaining:
        written = os.write(incoming.fileno(), remaining)
        if written == 0:
            raise WorkerError("worker pipe refused the request")
        remaining = remaining[written:]
    return _response(outgoing, request)


@dataclass
class _Worker:
    process: subprocess.Popen
    requests: Queue
    thread: Thread


class WorkerPool:
    """One dispatcher, one outstanding request per worker, completion order by arrival."""

    def __init__(self, executable: str | Path, count: int = 2):
        if type(count) is not int or count < 1:
            raise ValueError("at least one worker is required")
        self._executable = Path(executable).resolve()
        self._count = count
        self._workers: list[_Worker] = []
        self._busy: set[int] = set()
        self._results: Queue[tuple[int, _PendingRequest, _Reply | WorkerError]] = Queue()
        self._failure: WorkerError | None = None
        self._session: int | None = None
        self._generation = 0
        self._owners: dict[KVName, KVHandle] = {}

    @property
    def pids(self) -> tuple[int, ...]:
        return tuple(worker.process.pid for worker in self._workers)

    def __enter__(self):
        if self._workers:
            raise WorkerError("worker pool is already running")
        session = next(_SESSIONS)
        if session > _MAX_UINT32:
            raise WorkerError("worker pool session identifiers exhausted")
        self._session = session
        self._generation = 0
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
        self._owners.clear()
        self._session = None
        self._results = Queue()

    def _serve(self, index: int, process: subprocess.Popen, requests: Queue) -> None:
        with process.stdin as incoming, process.stdout as outgoing:
            while (request := requests.get()) is not None:
                try:
                    result = _exchange(incoming, outgoing, request)
                except _RejectedRequest as error:
                    error_type = WorkerError if request.operation is None else _RejectedRequest
                    result = error_type(str(error), worker=index, request=error.request,
                                        response=error.response)
                except (OSError, ValueError, WorkerError) as error:
                    result = WorkerError(str(error), worker=index)
                self._results.put((index, request, result))
                if isinstance(result, WorkerError) and not isinstance(result, _RejectedRequest):
                    return
                del request, result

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

    def _check_worker(self, worker: int) -> None:
        self._check()
        if type(worker) is not int or not 0 <= worker < len(self._workers):
            raise ValueError(f"unknown worker {worker!r}")
        if worker in self._busy:
            raise WorkerError("already has a pending request", worker=worker)

    def _enqueue(self, worker: int, request: _PendingRequest) -> None:
        self._busy.add(worker)
        self._workers[worker].requests.put(request)

    def submit(self, worker: int, op: str, inputs: Sequence[Tensor]) -> None:
        self._check_worker(worker)
        self._enqueue(worker, _request(op, inputs))

    def submit_kv_init(self, worker: int, name: KVName, width: int) -> None:
        """Create an empty KV matrix. The completion returns its initial handle."""
        self._check_worker(worker)
        if not isinstance(name, KVName):
            raise TypeError("expected a KVName")
        _check_shape((0, width))
        if name in self._owners:
            owner = self._owners[name].worker
            raise WorkerError(f"KV name is already assigned to worker {owner}", worker=worker)
        if self._generation == _MAX_UINT32:
            raise WorkerError("KV generation identifiers exhausted", worker=worker)
        assert self._session is not None
        self._generation += 1
        handle = KVHandle(worker, name, 0, width, self._session, self._generation)
        request = _kv_request("init", handle)
        self._owners[name] = handle
        self._enqueue(worker, request)

    def _submit_kv(self, operation: str, handle: KVHandle, operand: Tensor | None = None) -> None:
        if not isinstance(handle, KVHandle):
            raise TypeError("expected a KVHandle")
        self._check_worker(handle.worker)
        if handle._session != self._session:
            raise WorkerError("KV handle belongs to another pool session", worker=handle.worker)
        owner = self._owners.get(handle.name)
        if owner is None or (owner.worker, owner._generation) != (handle.worker, handle._generation):
            raise WorkerError("KV handle has an inactive generation", worker=handle.worker)
        self._enqueue(handle.worker, _kv_request(operation, handle, operand))

    def submit_kv_append(self, handle: KVHandle, row: Tensor) -> None:
        """Append one row to the current version and return its successor handle."""
        if not isinstance(row, Tensor):
            raise TypeError("expected a KV row tensor")
        self._submit_kv("append", handle, row)

    def submit_kv_compute(self, handle: KVHandle, op: str, vector: Tensor) -> None:
        """Compute on a resident prefix and return only the derived vector."""
        if op not in _KV_COMPUTE_OPS:
            raise ValueError(f"unknown KV compute operation {op!r}")
        if not isinstance(vector, Tensor):
            raise TypeError("expected a KV compute operand tensor")
        self._submit_kv(op, handle, vector)

    def submit_kv_export(self, handle: KVHandle) -> None:
        """Return exactly the requested prefix as an ordinary FP32 matrix."""
        self._submit_kv("export", handle)

    def submit_kv_snapshot_compute(self, worker: int, op: str, vector: Tensor, matrix: Tensor) -> None:
        """Send a transient KV matrix with the other operand to a remote worker."""
        self._check_worker(worker)
        if op not in _KV_COMPUTE_OPS:
            raise ValueError(f"unknown KV compute operation {op!r}")
        if not isinstance(vector, Tensor) or not isinstance(matrix, Tensor):
            raise TypeError("expected KV compute operand tensors")
        self._enqueue(worker, _request(op, (vector, matrix), snapshot=True))

    def submit_kv_drop(self, handle: KVHandle) -> None:
        """Release the matrix and invalidate every handle for its generation."""
        self._submit_kv("drop", handle)

    def receive(self, timeout: float | None = None) -> tuple[int, Tensor] | None:
        """Receive the next legacy tensor result."""
        completion = self.receive_completion(timeout)
        if completion is None:
            return None
        if not isinstance(completion.result, Tensor):
            raise WorkerError("use receive_completion to receive KV acknowledgements",
                              worker=completion.worker)
        return completion.worker, completion.result

    def receive_completion(self, timeout: float | None = None) -> WorkerCompletion | None:
        """Receive the next result with actual request and reply byte counts."""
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
                index, request, reply = self._results.get(timeout=wait)
            except Empty:
                self._check()
                if deadline is not None and time.monotonic() >= deadline:
                    return None
                continue
            self._busy.remove(index)
            handle = request.handle
            if isinstance(reply, WorkerError):
                if request.operation == "init":
                    assert handle is not None
                    if self._owners.get(handle.name) == handle:
                        del self._owners[handle.name]
                if not isinstance(reply, _RejectedRequest):
                    self._failure = reply
                raise reply
            if self._owners or request.operation is not None:
                self._check()
            result = reply.value
            if request.operation == "init":
                assert handle is not None
                result = handle
            elif request.operation == "append":
                assert handle is not None
                result = replace(handle, length=handle.length + 1)
            elif request.operation == "drop":
                assert handle is not None
                del self._owners[handle.name]
            return WorkerCompletion(index, result, request.wire, reply.wire)
