"""Replay real resident worker exchanges on a deterministic two-worker clock."""

import heapq
import itertools
import math

from .driver import WORKERS
from .kernel import KernelError
from .resident import _wire
from .sim_clock import cost_key
from .workers import WorkerError


class _Delivery:
    """Deliver one buffered reply through the resident driver's normal callback."""

    def __init__(self, pool, reply):
        self.reply = reply
        self.submit_kv_snapshot_compute = pool.submit_kv_snapshot_compute

    def receive_completion(self):
        return self.reply


def _options(execution, state, landscape, telemetry):
    idle = set(state["idle"])
    result = []
    routes = {}
    for row in state["ready"]:
        placements = execution._placements(row, idle)
        if not placements:
            continue
        head = execution._heads[row["rule"]]
        owner = execution.owners.get(head)
        kind = execution._kinds.get(row["rule"])
        inputs = row["inputs"]
        append = kind is not None and row["op"] == "append"
        prefix_index = 0 if append else 1
        length = width = None
        if kind is not None:
            length, width = inputs[prefix_index]["shape"]
            length += int(append)
        base_compute = landscape.scale * landscape.costs[cost_key(row)]
        for worker in placements:
            ordinary = row_bytes = snapshot = operands = 0
            for index, arg in enumerate(inputs):
                if arg["location"] in ("host", worker):
                    continue
                size = 4 * math.prod(arg["shape"])
                operands += int(size > 0)
                if kind is not None and index == prefix_index:
                    snapshot += size
                elif append:
                    row_bytes += size
                else:
                    ordinary += size
            remote = ordinary + row_bytes + snapshot
            compute = base_compute / landscape.speeds[worker]
            queue = telemetry["queue_work_B"]
            rate = telemetry["rate_Bps"]
            work = remote + operands * landscape.LATENCY_BYTES
            estimate = compute
            if work:
                estimate += (queue + work) / rate if rate else math.inf
            release = 0.0
            if snapshot:
                release = (queue + snapshot + landscape.LATENCY_BYTES) / rate if rate else math.inf
            option = {key: row[key] for key in ("activation", "run", "t", "rule", "op")}
            option.update(worker=worker, head=head if owner else None, owner=owner, kind=kind,
                          length=length, width=width, ordinary_bytes=ordinary, row_bytes=row_bytes,
                          snapshot_bytes=snapshot, operand_count=operands, remote_bytes=remote,
                          compute_s=compute, estimate_s=estimate, finish_s=landscape.now + estimate,
                          owner_release_s=release)
            result.append(option)
            routes[row["activation"], worker] = (row, placements, option)
    return result, routes


def _schedule(clock, opt):
    """Queue prefix before ordinary operands. Release its owner upon delivery."""
    snapshot = opt["snapshot_bytes"]
    total = opt["remote_bytes"]
    latency = clock.LATENCY_BYTES
    work = total + opt["operand_count"] * latency
    release = None
    if snapshot:
        prefix_work = snapshot + latency
        start, release = clock.reserve_work(prefix_work)
        delivered = release
        if work > prefix_work:
            _, delivered = clock.reserve_work(work - prefix_work)
    else:
        start, delivered = clock.reserve_work(work)
    return dict(bytes=total, operands=opt["operand_count"], owner_release_s=release,
                queue_wait_s=start - clock.now, service_s=delivered - start,
                transfer_s=delivered - clock.now, finish_s=delivered + opt["compute_s"])


def _collect(pool, execution, worker):
    try:
        reply = pool.receive_completion()
    except WorkerError as exc:
        if exc.worker in execution._pending and exc.request is not None and exc.response is not None:
            leg, _, _ = execution._pending[exc.worker]
            leg.update(received=execution._time(), request=_wire(exc.request),
                       response=_wire(exc.response), error=str(exc))
        raise
    if reply is None or reply.worker != WORKERS.index(worker):
        raise WorkerError("no matching native reply to the submitted resident leg")
    return reply


def _drop_idle(execution, pool, state):
    # Control frames have real measured bytes and zero simulated duration.
    # Drop each completed run on its owner's first available slot.
    for cache, handle in list(execution._latest.items()):
        index = WORKERS.index(cache.owner)
        if (state["runs"][cache.run]["status"] == "done" and
                index not in execution._pending and index not in execution.inflight):
            execution._start_leg(cache.owner, "drop", execution.resident["control_legs"], cache=cache)
            pool.submit_kv_drop(handle)
            execution._receive(pool)


def simulate_resident(execution, pool, landscape, policy, *, charge_calls=False):
    """Run actual native legs, publishing their replies at modelled event times.

    The logical FIFO counts each remote operand once. Both measured pipe frames
    for a snapshot remain available in execution.resident. The consumer is
    reserved from dispatch to completion, the owner only through prefix delivery.
    A paid consultation pauses the single dispatcher. Waiting replies are buffered.
    """
    if "policy" in execution.resident:
        raise ValueError("resident simulation requires a fresh execution")
    execution.resident["policy"] = getattr(policy, "name", type(policy).__name__)
    execution._records = {}
    pending = []
    sequence = itertools.count()
    timeline = []
    started = landscape.now
    consultation_s = 0.0
    consultations = 0

    def publish():
        due, _, reply, dispatch, exporting = heapq.heappop(pending)
        landscape.now = max(landscape.now, due)
        timeline.append(dict(event="export" if exporting else "complete", time_s=landscape.now,
                             finish_s=due, activation=dispatch["activation"], worker=WORKERS[reply.worker]))
        execution._receive(_Delivery(pool, reply))
        if exporting:
            result = _collect(pool, execution, dispatch["worker"])
            heapq.heappush(pending, (dispatch["finish_s"], next(sequence), result, dispatch, False))

    try:
        execution._init_caches(pool)
        while True:
            while pending and pending[0][0] <= landscape.now:
                publish()
            execution.admit()
            state = execution.runtime.observe()
            _drop_idle(execution, pool, state)
            if not execution._latest and all(r["status"] == "done" for r in state["runs"].values()):
                break
            state["idle"] = [worker for worker in state["idle"]
                             if WORKERS.index(worker) not in execution._pending]
            for index, (leg, job, _) in execution._pending.items():
                if leg["phase"] == "export":
                    state["busy"][WORKERS[index]] = job.activation
            telemetry = landscape.telemetry()
            options, routes = _options(execution, state, landscape, telemetry)
            pair = None
            if options:
                pair, elapsed = policy.choose(state, options, telemetry)
                if not math.isfinite(elapsed) or elapsed < 0:
                    raise ValueError("pilot duration must be finite and nonnegative")
                consultation_s += elapsed
                consultations += int(elapsed > 0)
                if charge_calls:
                    landscape.now += elapsed
            if pair is None:
                transition = landscape.next_transition() if options else math.inf
                if pending and pending[0][0] <= transition:
                    publish()
                elif math.isfinite(transition):
                    landscape.now = transition
                else:
                    execution.runtime.check_quiescence()
                    raise KernelError("resident simulation cannot advance with all pipes idle")
                continue
            if pair not in routes:
                raise ValueError(f"inadmissible resident choice {pair!r}")
            row, placements, opt = routes[pair]
            usage = _schedule(landscape, opt)
            dispatch = {key: value for key, value in opt.items()
                        if key not in ("estimate_s", "finish_s", "owner_release_s")}
            dispatch.update(event="dispatch", time_s=landscape.now, **usage)
            worker = opt["worker"]
            execution._launch(pool, state, row, worker, placements, "free")
            exporting = usage["owner_release_s"] is not None
            reply = _collect(pool, execution, opt["owner"] if exporting else worker)
            timeline.append(dispatch)
            due = usage["owner_release_s"] if exporting else usage["finish_s"]
            heapq.heappush(pending, (due, next(sequence), reply, dispatch, exporting))
            policy.accept(state, pair)
    except (WorkerError, OSError) as exc:
        pool.close()
        execution.worker_failure(exc)
    except BaseException:
        pool.close()
        raise
    execution.resident["caches"].sort(key=lambda cache: (cache["run"], cache["head"], cache["kind"]))
    launches = [row for row in timeline if row["event"] == "dispatch"]
    sums = {field: sum(row[field] for row in launches)
            for field in ("compute_s", "transfer_s", "ordinary_bytes", "row_bytes", "snapshot_bytes")}
    return dict(timeline=timeline, makespan_s=landscape.now - started,
                transfer_bytes=sum(row["bytes"] for row in launches), **sums,
                dispatches=len(launches), completions=sum(row["event"] == "complete" for row in timeline),
                consultations=consultations, consultation_s=consultation_s,
                charged_consultation_s=consultation_s if charge_calls else 0.0)
