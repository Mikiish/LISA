"""Audit the archived four-stream resident KV benchmark without a model server."""

from collections import Counter
import hashlib
import math
import struct

from .__main__ import check_vectors
from .driver import replay
from .oracle import block
from .resident import ResidentExecution
from .resident_policy import make_policy
from .resident_sim import _options, _schedule
from .sim_audit import _finish_transfer
from .sim_clock import Landscape, cost_key


_WIDENESS = {"K": 3, "V": 2}
_READ_KIND = {"scaled_dot": "K", "weighted_sum": "V"}
_LOCAL_POLICIES = ("locality", "earliest")
_MODEL = "gpt-oss:20b"
_HORIZON = 16
_TRAFFIC_FIELDS = (
    "logical_ordinary_bytes", "logical_k_prefixes", "logical_k_bytes", "logical_v_prefixes",
    "logical_v_bytes", "physical_k_export_bytes", "physical_k_relay_bytes",
    "physical_v_export_bytes", "physical_v_relay_bytes", "remote_append_rows",
    "remote_append_bytes", "remote_k_append_rows", "remote_k_append_bytes",
    "remote_v_append_rows", "remote_v_append_bytes", "physical_append_bytes",
    "physical_exchanges", "cache_releases",
) + tuple(f"physical_{side}_{part}_bytes" for side in ("request", "response")
          for part in ("kv", "tensor", "header", "total"))


def _require(condition, label):
    if not condition:
        raise ValueError(f"resident benchmark audit: {label}")


def _seconds(value, label):
    _require(type(value) in (float, int) and math.isfinite(value) and value >= 0, label)
    return value


def _same_time(actual, expected, label):
    _require(math.isclose(_seconds(actual, label), expected, rel_tol=1e-10, abs_tol=1e-12), label)


def _policy(case, commits):
    policy = case["policy"]
    calls = case["calls"]
    _require(policy in (*_LOCAL_POLICIES, _MODEL), "unknown policy")
    if policy in _LOCAL_POLICIES:
        _require(not calls and case["horizon"] == 0, "local policy consulted a pilot")
        return []

    _require(case["horizon"] == _HORIZON, "wrong H16 horizon")
    validations = []
    attempt = 1
    for call in calls:
        index = len(validations) * _HORIZON
        _require(index < len(commits), "unexpected extra pilot consultation")
        commit = commits[index]
        _require(call["attempt"] == attempt and call["accepted_before"] == index
                 and call["observation"] == commit["observation"], "invalid consultation boundary or retry")
        _seconds(call["elapsed_s"], "invalid pilot call duration")
        if call["rejection"] is not None:
            _require(isinstance(call["rejection"], str) and call["choice"] is None
                     and call["decision"] is None and attempt < 3,
                     "invalid rejected consultation")
            attempt += 1
            continue
        _require(isinstance(call["choice"], str) and call["response"] == {"priority": call["choice"]}
                 and call["choice"] in call["snapshot"]["choices"] and
                 call["decision"] == [commit["activation"], commit["worker"]],
                 "validated pilot decision differs from the committed dispatch")
        validations.append(call)
        attempt = 1
    _require(len(validations) == 57 and attempt == 1, "H16 must validate 57 consultations")
    return validations


class _RecordedPilot:
    def __init__(self, calls):
        self.calls = iter(calls)
        self.elapsed = None

    def ask(self, model, prompt, schema, *, context_usage):
        call = next(self.calls, None)
        # A ValueError here would be treated as a rejected model response.
        if model != _MODEL or call is None:
            raise AssertionError("resident benchmark audit: unexpected pilot consultation during replay")
        self.elapsed = call["elapsed_s"]
        if call["prompt_tokens"] is not None or call["response_tokens"] is not None:
            context_usage.append((call["prompt_tokens"], call["response_tokens"]))
        if call["response"] is None and call["rejection"] != "expected one supported priority":
            raise RuntimeError(call["rejection"])
        return call["response"]

    def clock(self):
        if self.elapsed is None:
            return 0.0
        elapsed, self.elapsed = self.elapsed, None
        return elapsed


def _policy_replay(case, source_bytes, program, fixture, observations):
    """Recreate the visible scheduler state and replay all accepted decisions."""
    trace = case["trace"]
    resident = trace["resident"]
    recorded = _RecordedPilot(case["calls"])
    policy = make_policy(case["policy"], ask=recorded.ask, clock=recorded.clock)
    execution = ResidentExecution(program, fixture, trace["window"], source_bytes)
    # Ownership has already been checked against the actual frame destinations.
    execution.owners = resident["owners"]
    landscape = case["landscape"]
    faster = max(landscape["speeds"], key=landscape["speeds"].get)
    configuration = (landscape["scenario"], landscape["kernel_costs_s"], landscape["scale"],
                     faster, landscape["variant"])
    clock = Landscape(*configuration)
    if clock.describe() != landscape:
        clock = Landscape(*configuration, unit_s=landscape["unit_s"])
    _require(clock.describe() == landscape, "invalid landscape configuration")
    idle = set(trace["workers"])
    for row in case["report"]["timeline"]:
        worker, event = row["worker"], row["event"]
        if event != "dispatch":
            idle.add(worker)
            clock.now = row["time_s"]
            continue
        state = observations[row["activation"]]
        state = {**state, "idle": [worker for worker in state["idle"] if worker in idle]}
        telemetry = clock.telemetry()
        options, routes = _options(execution, state, clock, telemetry)
        selected, paid = policy.choose(state, options, telemetry)
        _require(selected == (row["activation"], worker),
                 f"{case['policy']} replay selected a different pair at {row['activation']}")
        if case["charge_calls"]:
            clock.now += paid
        _same_time(clock.now, row["time_s"], f"policy charge at {row['activation']}")
        _, _, option = routes[selected]
        _schedule(clock, option)
        idle.remove(worker)
        if option["snapshot_bytes"]:
            idle.remove(option["owner"])
        policy.accept(state, selected)
    _require(next(recorded.calls, None) is None and policy.calls == case["calls"]
             and policy.accepted_dispatches == 900, "recorded consultations differ from replay")


def _frame(leg, phase, worker, request, response, frames, totals):
    _require(leg["phase"] == phase and leg["worker"] == worker and "error" not in leg,
             f"unexpected {phase} frame on {worker}")
    submitted, received = leg["submitted"], leg["received"]
    _require(type(submitted) is int and type(received) is int and 0 < submitted < received,
             f"invalid {phase} frame sequencing")
    frames[worker].append((submitted, received))
    fields = ("header_bytes", "tensor_bytes", "kv_bytes")
    for side, (kv, tensor) in (("request", request), ("response", response)):
        wire = leg[side]
        components = [wire[field] for field in fields]
        _require(set(wire) == {*fields, "total_bytes"}
                 and all(type(value) is int and value >= 0 for value in components)
                 and wire["kv_bytes"] == kv and wire["tensor_bytes"] == tensor
                 and wire["total_bytes"] == sum(components)
                 and wire["header_bytes"] >= 4, f"incorrect {phase} {side} byte accounting")
        for field, value in wire.items():
            totals[f"physical_{side}_{field}"] += value


def _resident(trace, fixture, commits, ready):
    resident = trace["resident"]
    owners = resident["owners"]
    _require(len(owners) == 4 and Counter(owners.values()) == dict.fromkeys(trace["workers"], 2),
             "expected four heads split across the two workers")
    frames = {worker: [] for worker in trace["workers"]}
    totals = Counter()
    latest = dict.fromkeys(((run, head, kind) for run in fixture.streams
                            for head in owners for kind in _WIDENESS), 0)
    completions = {event["activation"]: i for i, event in enumerate(trace["events"])
                   if event["event"] == "complete"}
    indexes = {event["activation"]: i for i, event in enumerate(trace["events"])
               if event["event"] == "dispatch"}
    pending = {}
    first_activity = {}
    last_activity = {}
    activity_ticks = {}
    for commit, row in zip(commits, resident["activations"], strict=True):
        activation = commit["activation"]
        worker = commit["worker"]
        job = ready[activation]
        _require(all(row[field] == commit[field] for field in ("activation", "worker", "observation"))
                 and all(row[field] == job[field] for field in ("run", "t", "rule", "op")),
                 f"resident record differs from dispatch {activation}")
        owner, head, kind, op = (row[field] for field in ("owner", "head", "kind", "op"))
        _require(head in (None, *owners) and owner == owners.get(head) and worker in row["choices"],
                 f"wrong placement metadata at {activation}")
        run = row["run"]
        legs = row["legs"]
        result_bytes = 4 * math.prod(job["shape"])
        if op == "append" or op in _READ_KIND:
            _require(kind in _WIDENESS and head in owners, f"invalid cache identity at {activation}")
            cache = (run, head, kind)
            append = op == "append"
            prefix = job["inputs"][0 if append else 1]
            length = job["t"] + int(not append)
            width = _WIDENESS[kind]
            _require(prefix["shape"] == [length, width] and prefix["location"] == owner
                     and row["width"] == width and row["length"] == job["t"] + 1,
                     f"wrong cache version at {activation}")

            previous = pending.pop(cache, None)
            if previous is not None:
                _require(completions[previous] < indexes[activation], f"use before append at {activation}")
                latest[cache] += 1
            _require(row["owner_length"] == latest[cache] and length <= latest[cache],
                     f"prefix is not resident at {activation}")
            if append:
                _require(length == latest[cache] and worker == owner and row["choices"] == [owner],
                         f"append placement or version differs at {activation}")
                pending[cache] = activation
                size = 4 * width
                phases = (("append", worker, (size, 0), (0, 0)),)
                totals["physical_append_bytes"] += size
                vector = job["inputs"][1]
                _require(vector["shape"] == [width], f"wrong append row shape at {activation}")
                if vector["location"] not in ("host", owner):
                    totals["remote_append_rows"] += 1
                    totals["remote_append_bytes"] += size
                    totals[f"remote_{kind.lower()}_append_rows"] += 1
                    totals[f"remote_{kind.lower()}_append_bytes"] += size
            else:
                _require(_READ_KIND[op] == kind, f"wrong prefix kind at {activation}")
                vector = 4 * math.prod(job["inputs"][0]["shape"])
                if worker == owner:
                    phases = (("local", worker, (0, vector), (0, result_bytes)),)
                else:
                    size = 4 * width * length
                    phases = (("export", owner, (0, 0), (size, 0)),
                              ("snapshot", worker, (size, vector), (0, result_bytes)))
                    key = kind.lower()
                    totals[f"logical_{key}_prefixes"] += 1
                    totals[f"logical_{key}_bytes"] += size
                    totals[f"physical_{key}_export_bytes"] += size
                    totals[f"physical_{key}_relay_bytes"] += size
        else:
            _require(kind is None and row["length"] is row["width"] is None,
                     f"unexpected cache metadata at {activation}")
            input_bytes = 4 * sum(math.prod(operand["shape"]) for operand in job["inputs"])
            phases = (("ordinary", worker, (0, input_bytes), (0, result_bytes)),)

        transfers = [{"ref": operand["ref"], "origin": operand["location"], "worker": worker,
                      "bytes": 4 * math.prod(operand["shape"])}
                     for operand in job["inputs"] if not operand["ref"].startswith("kv:")
                     and operand["location"] not in ("host", worker)]
        ordinary = sum(item["bytes"] for item in transfers)
        _require(row["operand_transfers"] == transfers and row["cross_worker_tensor_bytes"] == ordinary,
                 f"ordinary cross-worker operands differ at {activation}")
        totals["logical_ordinary_bytes"] += ordinary if op != "append" else 0
        for leg, (phase, destination, request, response) in zip(legs, phases, strict=True):
            _frame(leg, phase, destination, request, response, frames, totals)
        if len(legs) == 2:
            _require(legs[0]["received"] < legs[1]["submitted"], f"prefix relayed before export at {activation}")
        first_activity[run] = min(first_activity.get(run, math.inf), legs[0]["submitted"])
        last_activity[run] = max(last_activity.get(run, 0), legs[-1]["received"])
        activity_ticks[activation] = legs

    expected_caches = {cache: {"run": cache[0], "head": cache[1], "kind": cache[2],
                               "owner": owners[cache[1]], "width": _WIDENESS[cache[2]],
                               "length": len(fixture.streams[cache[0]])} for cache in latest}
    for cache in pending:
        latest[cache] += 1
    _require(all(latest[cache] == metadata["length"] for cache, metadata in expected_caches.items()),
             "cache did not receive every appended row")
    def cache_id(row):
        return row["run"], row["head"], row["kind"]

    released = resident["caches"]
    _require(len(released) == len(expected_caches)
             and {cache_id(row): row for row in released} == expected_caches,
             "final released cache versions differ")
    controls = resident["control_legs"]
    seen = Counter()
    for leg in controls:
        phase = leg["phase"]
        cache = cache_id(leg)
        run = cache[0]
        _require(cache in expected_caches and phase in ("init", "drop"), "unrecognized cache control frame")
        _frame(leg, phase, expected_caches[cache]["owner"], (0, 0), (0, 0), frames, totals)
        _require(leg["received"] < first_activity[run] if phase == "init"
                 else leg["submitted"] > last_activity[run], f"invalid cache {phase} lifecycle for {cache}")
        seen[cache, phase] += 1
    _require(seen == {(cache, phase): 1 for cache in expected_caches for phase in ("init", "drop")},
             "cache initialization or release acknowledgments missing or duplicated")
    for worker, intervals in frames.items():
        intervals.sort()
        _require(all(end < next_start for (_, end), (next_start, _) in zip(intervals, intervals[1:])),
                 f"overlapping physical frame exchanges on {worker}")
    ticks = sorted(tick for intervals in frames.values() for interval in intervals for tick in interval)
    _require(ticks == list(range(1, len(ticks) + 1)), "wire exchange sequence has gaps or duplicates")
    totals["cache_releases"] = len(released)
    totals["physical_exchanges"] = len(ticks) // 2
    return totals, activity_ticks


def _timeline(case, ready, activity_ticks):
    report, trace = case["report"], case["trace"]
    resident = {row["activation"]: row for row in trace["resident"]["activations"]}
    landscape = case["landscape"]
    calendar = [(phase["start_s"], phase["rate_Bps"]) for phase in landscape["calendar"]]
    latency = landscape["latency_equivalent_bytes"]
    charge_calls = case["charge_calls"]
    _require(type(charge_calls) is bool, "invalid consultation charging flag")
    call_delays = Counter()
    for call in case["calls"]:
        call_delays[call["observation"]] += call["elapsed_s"]
    logical = iter(event for event in trace["events"] if event["event"] in ("dispatch", "complete"))
    totals = Counter()
    now = link_tail = compute_s = transfer_s = 0.0
    expected_events = {}
    free = set(trace["workers"])
    physical_tick = 0
    for row in report["timeline"]:
        event = row["event"]
        activation, worker = row["activation"], row["worker"]
        legs = activity_ticks[activation]
        if event != "export":
            commit = next(logical, None)
            _require(commit is not None
                     and all(commit[key] == row[key] for key in ("event", "activation", "worker")),
                     "simulation event differs from logical journal")
        if event in ("complete", "export"):
            first = min(expected_events.values(), default=math.inf)
            expected_finish = expected_events.pop((event, activation, worker), None)
            _require(expected_finish is not None and worker not in free,
                     f"unreserved {event} on {worker} for {activation}")
            _same_time(expected_finish, first, f"out-of-order {event} at {activation}")
            _same_time(row["finish_s"], expected_finish, f"physical {event} time at {activation}")
            now = max(now, expected_finish)
            _same_time(row["time_s"], now, f"publication of {event} at {activation}")
            tick = legs[0 if event == "export" else -1]["received"]
            _require(tick > physical_tick, f"wire {event} order differs at {activation}")
            physical_tick = tick
            free.add(worker)
            if event == "complete":
                totals["completions"] += 1
            continue

        _require(event == "dispatch" and worker in free, f"double reservation at {activation}")
        _require(all(due >= now or math.isclose(due, now, rel_tol=1e-10, abs_tol=1e-12)
                     for due in expected_events.values()), f"overdue reply before {activation}")
        record, job = resident[activation], ready[activation]
        _require(all(row[key] == record[key] for key in ("run", "t", "rule", "op", "head", "owner",
                                                        "kind", "length", "width")),
                 f"dispatch metadata differs at {activation}")
        tick = legs[0]["submitted"]
        _require(tick > physical_tick, f"wire dispatch order differs at {activation}")
        physical_tick = tick
        if charge_calls:
            now += call_delays[commit["observation"]]
        _same_time(row["time_s"], now, f"dispatch time at {activation}")
        free.remove(worker)
        launch = delivered = now
        operands = [item["bytes"] for item in record["operand_transfers"] if item["bytes"]]
        ordinary, appended = (0, sum(operands)) if record["op"] == "append" else (sum(operands), 0)
        snapshot = legs[0]["response"]["kv_bytes"] if len(legs) == 2 else 0
        if snapshot:
            operands.insert(0, snapshot)
        if operands:
            launch = max(now, link_tail)
        owner_release = None
        for index, size in enumerate(operands):
            delivered = _finish_transfer(max(launch, delivered), size + latency, calendar)
            if index == 0 and snapshot:
                owner = record["owner"]
                _require(owner in free and owner != worker, f"prefix owner is reserved at {activation}")
                free.remove(owner)
                expected_events["export", activation, owner] = delivered
                owner_release = delivered
        if operands:
            link_tail = delivered
        if owner_release is None:
            _require(row["owner_release_s"] is None, f"unexpected owner reservation at {activation}")
        else:
            _same_time(row["owner_release_s"], owner_release, f"owner release time at {activation}")
        compute = landscape["scale"] * landscape["kernel_costs_s"][cost_key(job)] / landscape["speeds"][worker]
        finish = delivered + compute
        expected_events["complete", activation, worker] = finish
        compute_s += compute
        transfer_s += delivered - now
        for field, value in (("compute_s", compute), ("transfer_s", delivered - now),
                             ("queue_wait_s", launch - now), ("service_s", delivered - launch),
                             ("finish_s", finish)):
            _same_time(row[field], value, f"{field} at {activation}")
        for field, value in (("ordinary_bytes", ordinary), ("row_bytes", appended),
                             ("snapshot_bytes", snapshot), ("bytes", sum(operands)),
                             ("operands", len(operands))):
            _require(row[field] == value, f"{field} differs at {activation}")
            totals[field] += value
        totals["dispatches"] += 1

    _require(next(logical, None) is None and not expected_events and free == set(trace["workers"]),
             "simulation has missing events or outstanding reservations")
    for field in ("dispatches", "completions", "ordinary_bytes", "row_bytes", "snapshot_bytes"):
        _require(report[field] == totals[field], f"incorrect simulation total {field}")
    _require(report["transfer_bytes"] == totals["bytes"], "incorrect simulation total transfer bytes")
    _require(report["consultations"] == sum(delay > 0 for delay in call_delays.values()),
             "incorrect count of timed consultations")
    consultation_s = math.fsum(call_delays.values())
    for field, value in (("makespan_s", now), ("compute_s", compute_s), ("transfer_s", transfer_s),
                         ("consultation_s", consultation_s),
                         ("charged_consultation_s", consultation_s if charge_calls else 0.0)):
        _same_time(report[field], value, f"incorrect simulation total {field}")
    return totals


def _outputs(outputs, program, fixture):
    _require(outputs.keys() == fixture.streams.keys() and tuple(program.outputs) == ("output",),
             "unexpected output runs or ports")
    errors = {}
    digest = hashlib.sha256()
    values = 0
    for run in sorted(outputs):
        _require(set(outputs[run]) == {"output"}, f"unexpected output ports for {run}")
        rows = outputs[run]["output"]
        errors[run] = check_vectors(rows, block(fixture, run)["output"])
        for row in rows:
            values += len(row)
            digest.update(struct.pack(f"<{len(row)}f", *row))
    return digest.hexdigest(), errors, values


def audit(case, source_bytes, program, fixture):
    """Revalidate an archived case and return a flat comparison row."""
    trace = case["trace"]
    tokens_by_run = {run: len(tokens) for run, tokens in fixture.streams.items()}
    _require(list(tokens_by_run.values()) == [5, 5, 5, 5], "expected four five-token streams")
    _require(trace["fixture_sha256"] == fixture.digest(), "fixture fingerprint differs")
    _require(trace["resident"]["policy"] == case["policy"], "resident policy label differs")
    jobs = {}
    observations = {}

    def inspect(state, event):
        activation = event["activation"]
        observations[activation] = state
        jobs[activation] = next(job for job in state["ready"] if job["activation"] == activation)

    runs = replay(program, source_bytes, trace, inspect_dispatch=inspect)
    _require({run: state["frontier"] for run, state in runs.items()} == tokens_by_run,
             "logical replay did not complete all 20 tokens")
    commits = [event for event in trace["events"] if event["event"] == "dispatch"]
    _require(len(commits) == len(jobs) == 900 and Counter(job["run"] for job in jobs.values())
             == {run: 225 for run in tokens_by_run}, "expected 225 dispatches per stream")
    validations = _policy(case, commits)
    resident, ticks = _resident(trace, fixture, commits, jobs)
    simulated = _timeline(case, jobs, ticks)
    _require(simulated["ordinary_bytes"] == resident["logical_ordinary_bytes"]
             and simulated["row_bytes"] == resident["remote_append_bytes"]
             and simulated["snapshot_bytes"] == resident["logical_k_bytes"] + resident["logical_v_bytes"],
             "simulated transfer totals differ from resident records")
    _policy_replay(case, source_bytes, program, fixture, observations)
    output_hash, errors, values = _outputs(case["outputs"], program, fixture)
    report = case["report"]
    makespan = report["makespan_s"]
    wall_s = _seconds(case["wall_s"], "invalid elapsed wall time")
    _require(makespan > 0 and wall_s > 0, "missing elapsed times")
    _require(report["consultation_s"] <= wall_s + 1e-12, "pilot calls exceed measured wall time")
    tokens = sum(tokens_by_run.values())
    return {
        "policy": case["policy"], "tokens": tokens, "dispatches": len(commits),
        "simulated_s": makespan, "tokens_per_s": tokens / makespan,
        "wall_s": wall_s, "wall_tokens_per_s": tokens / wall_s,
        "pilot_calls": len(case["calls"]), "pilot_validations": len(validations),
        "pilot_rejections": len(case["calls"]) - len(validations),
        "pilot_wall_s": report["consultation_s"],
        "charged_pilot_s": report["charged_consultation_s"],
        "output_sha256": output_hash, "max_abs_error": max(errors.values()),
        "verified_values": values, "verified_runs": len(errors),
        "logical_replay_runs": len(runs),
        **{field: resident[field] for field in _TRAFFIC_FIELDS},
    }
