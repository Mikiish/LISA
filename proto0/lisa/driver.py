"""Coordinate input admission, placement, worker pipes and the audit trail."""

import hashlib
import json

from .kernel import KernelError, Ref, Runtime
from .metrics import Traffic
from .priority import dispatch_for
from .workers import Tensor, WorkerError


WORKERS = ("w0", "w1")


def observation_line(observation):
    return {"type": "observation", **observation}


class StdioPilot:
    """One observable scheduling decision per line, on a dedicated control channel."""

    def __init__(self, source, sink):
        self.source = source
        self.sink = sink

    def send(self, message):
        print(json.dumps(message, separators=(",", ":"), allow_nan=False),
              file=self.sink, flush=True)

    def __call__(self, observation):
        self.send(observation_line(observation))
        line = self.source.readline()
        if not line:
            raise EOFError("pilot disconnected while a dispatch decision was required")
        try:
            decision = json.loads(line)
            if not isinstance(decision, dict) or set(decision) != {"observation", "activation", "worker"}:
                raise ValueError("expected observation, activation and worker")
            if (type(decision["observation"]) is not int or
                    not isinstance(decision["activation"], str) or
                    not isinstance(decision["worker"], str)):
                raise ValueError("invalid dispatch field types")
            return decision
        except ValueError as exc:
            self.reject(str(exc))
            return None

    def reject(self, reason):
        self.send({"type": "rejected", "reason": reason})


def local_decision(observation, policy):
    if policy in ("oldest", "locality"):
        return dispatch_for(policy, observation)
    ready, idle = observation["ready"], observation["idle"]
    if policy == "deterministic":
        chosen, worker = ready[0], idle[0]
    else:
        # Pin the two branches to opposite processes. Waiting here lets each
        # placement remain reproducible even when the preferred worker is busy.
        values_first = policy == "values-first"
        ordering = (("v", "prefix_v", "q", "k", "prefix_k", "scores", "weights", "output")
                    if values_first else
                    ("q", "k", "prefix_k", "scores", "weights", "v", "prefix_v", "output"))
        rank = {name: position for position, name in enumerate(ordering)}
        for chosen in sorted(ready, key=lambda x: (x["t"], rank.get(x["rule"], len(rank)), x["run"])):
            value_branch = chosen["rule"] in {"v", "prefix_v", "output"}
            worker = WORKERS[int(value_branch != values_first)]
            if worker in idle:
                break
        else:
            return None
    return {"observation": observation["observation"], "activation": chosen["activation"],
            "worker": worker}


class Execution:
    def __init__(self, program, fixture, window, source_bytes):
        self.program = program
        self.fixture = fixture
        self.runtime = Runtime(program, window=window, workers=WORKERS)
        self.tensors = {}
        self.trace = {"version": 1, "program_sha256": hashlib.sha256(source_bytes).hexdigest(),
                      "window": window, "workers": list(WORKERS), "events": self.runtime.journal}
        self.sent = {run: 0 for run in fixture.streams}
        self.closed = set()
        self.inflight = {}
        self.traffic = Traffic()

        params = {name: self.store(tensor, "host") for name, tensor in fixture.parameters.items()}
        for run in fixture.streams:
            seeds = {name: self.store(Tensor(shape, ()), "host")
                     for name, shape in program.states.items()}
            self.runtime.start(run, params, seeds)

    @property
    def transfers(self):
        return self.traffic.cross_worker_operands

    def store(self, tensor, location):
        identifier = f"h{len(self.tensors)}"
        self.tensors[identifier] = tensor
        return Ref(identifier, tensor.shape, location)

    def admit(self):
        for run, tokens in self.fixture.streams.items():
            if run in self.closed:
                continue
            while self.sent[run] < len(tokens):
                t = self.sent[run]
                tensor = tokens[t]
                ref = Ref(f"h{len(self.tensors)}", tensor.shape, "host")
                if not self.runtime.offer(run, t, ref):
                    break
                self.tensors[ref.id] = tensor
                self.sent[run] += 1
            if self.sent[run] == len(tokens):
                self.runtime.end(run, len(tokens))
                self.closed.add(run)

    def run(self, pool, policy="deterministic", pilot=None):
        while True:
            self.admit()
            state = self.runtime.observe()
            if all(run["status"] == "done" for run in state["runs"].values()):
                return self.outputs()
            # Serialize the reference policy so even completion order is repeatable.
            dispatch_allowed = pilot is not None or policy != "deterministic" or not self.inflight
            if dispatch_allowed and state["ready"] and state["idle"]:
                if pilot is not None:
                    decision = pilot(state)
                    if decision is None:
                        continue
                else:
                    decision = local_decision(state, policy)
                if decision is not None:
                    try:
                        job = self.runtime.dispatch(**decision)
                    except KernelError as exc:
                        if pilot is None:
                            raise
                        pilot.reject(str(exc))
                        continue
                    index = WORKERS.index(job.worker)
                    self.inflight[index] = job
                    try:
                        pool.submit(index, job.op, [self.tensors[ref.id] for ref in job.args])
                    except ValueError as exc:
                        self.runtime.failed(job.worker, str(exc))
                    except (OSError, WorkerError) as exc:
                        self.worker_failure(exc)
                    self.traffic.dispatch(job)
                    continue
            if self.inflight:
                try:
                    index, tensor = pool.receive()
                except (OSError, WorkerError) as exc:
                    self.worker_failure(exc)
                job = self.inflight.pop(index)
                ref = self.store(tensor, job.worker)
                try:
                    self.runtime.complete(job.worker, ref, activation=job.activation)
                    self.traffic.complete(ref)
                except KernelError as exc:
                    self.runtime.failed(job.worker, str(exc))
            else:
                self.runtime.check_quiescence()
                raise RuntimeError("no event or decision can advance the execution")

    def worker_failure(self, error):
        index = getattr(error, "worker", None)
        worker = WORKERS[index] if type(index) is int and 0 <= index < len(WORKERS) else "pool"
        self.runtime.failed(worker, str(error))

    def outputs(self):
        return {run: {port: [list(self.tensors[self.runtime.output(run, t, port).id].values)
                             for t in range(length)] for port in self.program.outputs}
                for run, length in self.sent.items()}


def replay(program, source_bytes, trace, traffic=None, inspect_dispatch=None):
    """Reapply committed events in their recorded order, without computing tensors."""
    if trace["version"] != 1 or trace["program_sha256"] != hashlib.sha256(source_bytes).hexdigest():
        raise ValueError("unsupported trace version or program fingerprint")
    runtime = Runtime(program, window=trace["window"], workers=tuple(trace["workers"]))
    for line, event in enumerate(trace["events"], 1):
        kind = event["event"]
        if kind == "start":
            runtime.start(event["run"], {k: Ref.from_meta(v) for k, v in event["parameters"].items()},
                          {k: Ref.from_meta(v) for k, v in event["seeds"].items()})
        elif kind == "offer":
            runtime.offer(event["run"], event["t"], Ref.from_meta(event["value"]))
        elif kind == "end":
            runtime.end(event["run"], event["n"])
        elif kind == "dispatch":
            if inspect_dispatch is not None:
                inspect_dispatch(runtime.observe(), event)
            job = runtime.dispatch(event["observation"], event["activation"], event["worker"])
            if traffic is not None:
                traffic.dispatch(job)
        elif kind == "complete":
            ref = Ref.from_meta(event["result"])
            runtime.complete(event["worker"], ref, activation=event["activation"])
            if traffic is not None:
                traffic.complete(ref)
        elif kind == "failure":
            runtime.failed(event["worker"], event["reason"])
        else:
            raise ValueError(f"unknown trace event {kind!r}")
        if len(runtime.journal) != line or runtime.journal[-1] != event:
            raise ValueError(f"trace diverged at event {line}")
    runs = runtime.observe()["runs"]
    if not runs or not all(run["status"] == "done" for run in runs.values()):
        raise ValueError("trace ended with unfinished runs")
    return runs
