"""Run component attention heads with versioned K/V prefixes on their owners."""

import hashlib
import math
from collections import Counter
from dataclasses import dataclass

from .driver import Execution, WORKERS
from .kernel import KernelError, Ref, Runtime
from .workers import KVName, WorkerError


POLICIES = ("split", "free", "route-query", "forced-remote", "crossed", "historical")
READS = {"scaled_dot": "K", "weighted_sum": "V"}


@dataclass(frozen=True)
class Cache:
    run: str
    head: str
    kind: str
    owner: str
    width: int
    name: KVName

    def ref(self, length):
        identifier = f"kv:{self.name.run}:{self.name.head}:{self.kind}:{length}"
        return Ref(identifier, (length, self.width), self.owner)

    def metadata(self, length):
        return dict(run=self.run, head=self.head, kind=self.kind, owner=self.owner,
                    width=self.width, length=length)


def _wire(counter):
    return {field: getattr(counter, field) for field in
            ("header_bytes", "tensor_bytes", "kv_bytes", "total_bytes")}


class ResidentExecution(Execution):
    """Single writer for kernel events, cache capabilities and both pipe reservations.

    An export holds the kernel's consumer slot and the owner's physical pipe.
    Its completion hands the snapshot directly to the consumer request, freeing
    the owner's pipe for an unrelated activation before the consumer completes.
    """

    def __init__(self, program, fixture, window, source_bytes, *, mirrored=False):
        self.program = program
        self.fixture = fixture
        self.runtime = Runtime(program, window=window, workers=WORKERS)
        self.tensors = {}
        self.sent = dict.fromkeys(fixture.streams, 0)
        self.closed = set()
        self.inflight = {}  # kernel jobs indexed by their reserved consumer
        self._pending = {}  # one physical request per pipe
        self._handles = {}  # immutable logical ref -> native prefix capability
        self._latest = {}   # cache -> last acknowledged append
        self._caches = {}   # (run, head, kind) -> cache identity
        self._tick = 0
        self._dispatch_count = Counter()
        self._crossed = set()
        self._rules = {rule.name: rule for rule in program.rules}
        self._heads = {rule.name: ".".join(rule.instance_path) for rule in program.rules}

        # The reader determines the kind of its append, independently of
        # spelling or flattening of the state and intermediate port names.
        self._kinds = {}
        states = {}
        for rule in program.rules:
            if rule.op in READS:
                prefix = self._rules.get(rule.args[1])
                head = self._heads[rule.name]
                if prefix is None or prefix.op != "append" or prefix.args[0] not in program.states:
                    continue
                kind = READS[rule.op]
                state = prefix.args[0]
                alias = self._rules.get(state)
                if (not head or prefix.instance_path != rule.instance_path or
                        states.get((head, kind), state) != state or alias is None or alias.op != "identity" or
                        alias.advance != 1 or alias.args != (prefix.name,) or prefix.advance != 0):
                    raise ValueError(f"invalid resident cache binding for {rule.name}")
                states[head, kind] = state
                self._kinds[prefix.name] = self._kinds[rule.name] = kind
        heads = sorted({head for head, kind in states})
        if (len(heads) != 4 or len(states) != 8 or
                set(states.values()) != set(program.states) or len(program.states) != len(states)):
            raise ValueError("resident execution requires four heads with independent K and V states")
        cache_ports = set(program.states) | {
            name for name in self._kinds if self._rules[name].op == "append"
        }
        if cache_ports.intersection(program.outputs):
            raise ValueError("a resident cache cannot be a materialized output")
        for rule in program.rules:
            cache_slots = [i for i, port in enumerate(rule.args) if port in cache_ports]
            if rule.name in program.states or (rule.name in self._kinds and rule.op == "append"):
                expected_slots = [0]
            elif rule.name in self._kinds:
                expected_slots = [1]
            else:
                expected_slots = []
            if cache_slots != expected_slots:
                raise ValueError(f"unsupported resident cache operands in {rule.name}")
        self._head_order = heads
        self.owners = {head: WORKERS[(i + int(mirrored)) % 2] for i, head in enumerate(heads)}
        self.resident = {"owners": self.owners, "activations": [], "caches": [], "control_legs": []}
        self.trace = {"version": 1, "program_sha256": hashlib.sha256(source_bytes).hexdigest(),
                      "window": window, "workers": list(WORKERS), "events": self.runtime.journal,
                      "resident": self.resident}
        params = {name: self.store(tensor, "host") for name, tensor in fixture.parameters.items()}
        for run_index, run in enumerate(fixture.streams):
            seeds = {}
            for head_index, head in enumerate(heads):
                for kind in ("K", "V"):
                    state = states[head, kind]
                    cache = Cache(run, head, kind, self.owners[head], program.states[state][1],
                                  KVName(run_index, head_index, kind))
                    self._caches[run, head, kind] = cache
                    seeds[state] = cache.ref(0)
            self.runtime.start(run, params, seeds)

    def _time(self):
        self._tick += 1
        return self._tick

    def _start_leg(self, worker, phase, record, *, job=None, cache=None):
        leg = {"phase": phase, "worker": worker, "submitted": self._time()}
        if job is None:
            leg.update(run=cache.run, head=cache.head, kind=cache.kind)
        record.append(leg)
        index = WORKERS.index(worker)
        self._pending[index] = (leg, job, cache)

    def _init_caches(self, pool):
        for cache in self._caches.values():
            index = WORKERS.index(cache.owner)
            self._start_leg(cache.owner, "init", self.resident["control_legs"], cache=cache)
            pool.submit_kv_init(index, cache.name, cache.width)
            self._receive(pool)

    def _drop_finished(self, pool, state, serial):
        if serial and self._pending:
            return
        for cache, handle in self._latest.items():
            index = WORKERS.index(cache.owner)
            if (state["runs"][cache.run]["status"] == "done" and
                    index not in self.inflight and index not in self._pending):
                self._start_leg(cache.owner, "drop", self.resident["control_legs"], cache=cache)
                pool.submit_kv_drop(handle)
                if serial:
                    return

    def _placements(self, row, idle):
        if row["rule"] in self._kinds:
            owner = self.owners[self._heads[row["rule"]]]
            if owner not in idle:
                return []
            if row["op"] == "append":
                return [owner]
        return [worker for worker in WORKERS if worker in idle]

    def _policy_workers(self, row, policy):
        head = self._heads[row["rule"]]
        owner = self.owners.get(head)
        if owner is None or policy == "free":
            return WORKERS
        other = WORKERS[1 - WORKERS.index(owner)]
        if row["t"] == 2:
            local = self._rules[row["rule"]].local_name
            if head == self._head_order[0]:
                if local == "q" and policy in ("route-query", "forced-remote"):
                    return (other,)
                if row["op"] == "scaled_dot" and policy in ("forced-remote", "crossed", "historical"):
                    return (other,)
            if head == self._head_order[1] and row["op"] == "scaled_dot" and policy == "crossed":
                return (other,)
        return (owner,)

    def _held_read(self, row, policy, ready, idle):
        if row["t"] != 2 or self._kinds.get(row["rule"]) != "K" or row["op"] != "scaled_dot":
            return False
        run = row["run"]
        head = self._heads[row["rule"]]
        if head == self._head_order[0] and policy in ("route-query", "forced-remote"):
            # The comparison deliberately offers both routes at the same
            # decision point, including when its policy selects a local read.
            return len(idle) < len(WORKERS)
        if (policy == "historical" and head == self._head_order[0] and
                len(self.fixture.streams[run]) >= 4):
            cache = self._caches[run, head, "K"]
            return self._latest[cache].length < 4
        if policy == "crossed" and head in self._head_order[:2] and run not in self._crossed:
            # Start neither reciprocal read until both are logically ready.
            peer = self._head_order[1] if head == self._head_order[0] else self._head_order[0]
            return not any(other["run"] == run and other["t"] == 2 and
                           other["op"] == "scaled_dot" and self._heads[other["rule"]] == peer
                           for other in ready)
        return False

    def _choices(self, state, policy):
        idle = set(state["idle"]) - {WORKERS[i] for i in self._pending}
        ready = sorted(state["ready"], key=lambda r: (self._dispatch_count[r["run"]], r["t"]))
        options = {}
        for row in ready:
            if self._held_read(row, policy, ready, idle):
                continue
            placements = self._placements(row, idle)
            allowed = self._policy_workers(row, policy)
            for worker in placements:
                if worker in allowed:
                    options[row["activation"], worker] = (row, placements)
        return options

    def _launch(self, pool, state, row, worker, placements, policy):
        job = self.runtime.dispatch(state["observation"], row["activation"], worker)
        index = WORKERS.index(worker)
        self.inflight[index] = job
        self._dispatch_count[job.run] += 1
        head = self._heads[job.rule]
        kind = self._kinds.get(job.rule)
        cache = self._caches.get((job.run, head, kind))
        transfers = [{"ref": ref.id, "origin": ref.location, "worker": worker,
                      "bytes": 4 * math.prod(ref.shape)}
                     for ref in job.args if ref.id in self.tensors and ref.location not in ("host", worker)]
        record = {"activation": job.activation, "observation": state["observation"],
                  "run": job.run, "t": job.t, "rule": job.rule,
                  "op": job.op, "head": head if head in self.owners else None, "worker": worker,
                  "owner": self.owners.get(head), "kind": kind, "length": None, "width": None,
                  "choices": placements, "legs": [], "operand_transfers": transfers,
                  "cross_worker_tensor_bytes": sum(item["bytes"] for item in transfers)}
        self.resident["activations"].append(record)
        self._records[job.activation] = record
        if cache is not None:
            is_append = job.op == "append"
            prefix, vector = job.args if is_append else reversed(job.args)
            handle = self._handles[prefix.id]
            value = self.tensors[vector.id]
            record.update(length=handle.length + int(is_append), width=handle.width,
                          owner_length=self._latest[cache].length)
            if is_append:
                self._start_leg(worker, "append", record["legs"], job=job, cache=cache)
                pool.submit_kv_append(handle, value)
            elif worker == cache.owner:
                self._start_leg(worker, "local", record["legs"], job=job, cache=cache)
                pool.submit_kv_compute(handle, job.op, value)
            else:
                if policy == "crossed" and job.t == 2 and job.op == "scaled_dot":
                    self._crossed.add(job.run)
                self._start_leg(cache.owner, "export", record["legs"], job=job, cache=cache)
                pool.submit_kv_export(handle)
        else:
            self._start_leg(worker, "ordinary", record["legs"], job=job)
            pool.submit(index, job.op, [self.tensors[ref.id] for ref in job.args])

    def _receive(self, pool):
        try:
            reply = pool.receive_completion()
        except WorkerError as exc:
            if exc.worker in self._pending and exc.request is not None and exc.response is not None:
                # The worker rejected a complete, measured exchange. A broken
                # pipe may yield no full frame and therefore no measured sizes.
                leg, _, _ = self._pending[exc.worker]
                leg.update(received=self._time(), request=_wire(exc.request),
                           response=_wire(exc.response), error=str(exc))
            raise
        if reply is None:
            raise WorkerError("no response to an outstanding resident request")
        leg, job, cache = self._pending.pop(reply.worker)
        leg.update(received=self._time(), request=_wire(reply.request), response=_wire(reply.response))
        result = reply.result
        phase = leg["phase"]
        if phase == "drop":
            handle = self._latest.pop(cache)
            self.resident["caches"].append(cache.metadata(handle.length))
            for length in range(handle.length + 1):
                del self._handles[cache.ref(length).id]
            return
        if phase in ("init", "append"):
            ref = cache.ref(result.length)
            self._handles[ref.id] = self._latest[cache] = result
            if phase == "init":
                return
        elif phase == "export":
            record = self._records[job.activation]
            self._start_leg(job.worker, "snapshot", record["legs"], job=job, cache=cache)
            vector = self.tensors[job.args[0].id]
            pool.submit_kv_snapshot_compute(WORKERS.index(job.worker), job.op, vector, result)
            return
        else:
            ref = self.store(result, job.worker)
        self.runtime.complete(job.worker, ref, activation=job.activation)
        del self.inflight[WORKERS.index(job.worker)]
        del self._records[job.activation]

    def run(self, pool, policy="split", *, choose=None):
        """Return ordinary outputs after dropping every run's final native caches.

        An optional choose(observation, options) selects an admissible
        (activation, worker) pair or waits for a pending completion with None.
        """
        if policy not in POLICIES:
            raise ValueError(f"unknown resident policy {policy!r}")
        if "policy" in self.resident:
            runs = self.runtime.observe()["runs"]  # re-raises a terminal worker failure
            if not self._latest and all(run["status"] == "done" for run in runs.values()):
                return self.outputs()
            raise KernelError("resident execution has already started")
        if (policy == "historical" and self.runtime.window < 2 and
                any(len(tokens) >= 4 for tokens in self.fixture.streams.values())):
            raise ValueError("historical read after the fourth append requires window >= 2")
        self.resident["policy"] = policy
        # A reproducible free-placement baseline must not rank its next pair
        # by which native pipe happens to finish first.
        serial = policy == "free" and choose is None
        self._records = {}
        try:
            self._init_caches(pool)
            while True:
                self.admit()
                state = self.runtime.observe()
                self._drop_finished(pool, state, serial)
                if serial and self._pending:
                    self._receive(pool)
                    continue
                if not self._latest and all(r["status"] == "done" for r in state["runs"].values()):
                    self.resident["caches"].sort(key=lambda c: (c["run"], c["head"], c["kind"]))
                    return self.outputs()
                options = self._choices(state, policy)
                choice = next(iter(options), None)
                if serial and choice is not None:
                    preferred = WORKERS[len(self.resident["activations"]) % len(WORKERS)]
                    if (choice[0], preferred) in options:
                        choice = (choice[0], preferred)
                if choose is not None and options:
                    choice = choose(state, list(options))
                if choice is not None:
                    if choice not in options:
                        raise ValueError(f"inadmissible resident choice {choice!r}")
                    row, placements = options[choice]
                    self._launch(pool, state, row, choice[1], placements, policy)
                elif self._pending:
                    self._receive(pool)
                else:
                    self.runtime.check_quiescence()
                    raise KernelError("resident schedule cannot advance with all pipes idle")
        except (WorkerError, OSError) as exc:
            pool.close()
            self.worker_failure(exc)
        except BaseException:
            pool.close()
            raise
