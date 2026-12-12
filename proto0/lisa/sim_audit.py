"""Recompute simulation evidence with native CPU workers and recorded model replies."""

from collections import Counter, defaultdict
import hashlib
import json
import math
import statistics
import struct

from .__main__ import verify_component
from .driver import Execution, replay
from .sim_clock import Landscape, cost_key
from .sim_policy import MODEL, make_policy
from .simulation import simulate


def _require(condition, description):
    if not condition:
        raise ValueError(f"simulation audit: {description}")


def _json_equal(actual, expected, description):
    def canonical(value):
        return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)

    _require(canonical(actual) == canonical(expected), description)


def _configuration(case):
    policy = case["policy"]
    _require(policy in ("locality", "earliest", MODEL), "unknown policy")
    _require(case["scenario"] in ("A", "B", "C", "D"), "unknown scenario")
    _require(case["fast_worker"] in ("w0", "w1"), "unknown fast worker")
    variants = (0, 1, 2) if case["scenario"] == "D" else (0, 1)
    _require(type(case["variant"]) is int and case["variant"] in variants, "invalid calendar variant")
    _require(type(case["window"]) is int and case["window"] == 2, "invalid simulation window")
    _require(type(case["horizon"]) is int and case["horizon"] in ((4, 16) if policy == MODEL else (0,)),
             "invalid policy horizon")
    early_link = case.get("early_link", False)
    _require(type(early_link) is bool and (not early_link or policy == MODEL and case["horizon"] == 16),
             "early link renewals require the model policy with horizon 16")
    _require(type(case["charge_calls"]) is bool, "invalid consultation charging option")
    _require(type(case["scale"]) in (int, float) and math.isfinite(case["scale"]) and case["scale"] > 0,
             "invalid time scale")


class _RecordedConsultations:
    def __init__(self, calls):
        self.calls = calls
        self.index = 0
        self.elapsed = None

    def ask(self, model, prompt, schema, *, context_usage):
        # A ValueError from here would be caught by the policy as a rejection.
        if model != MODEL or self.index >= len(self.calls):
            raise AssertionError("simulation audit: unexpected model call")
        record = self.calls[self.index]
        self.index += 1
        self.elapsed = record["elapsed_s"]
        if record["prompt_tokens"] is not None:
            context_usage.append((record["prompt_tokens"], record["response_tokens"]))
        if record["response"] is None and record["rejection"] != "expected one supported priority":
            raise RuntimeError(record["rejection"])
        return record["response"]

    def clock(self):
        if self.elapsed is None:
            return 0.0
        elapsed, self.elapsed = self.elapsed, None
        return elapsed


def _calls_by_dispatch(case, commits):
    calls = case["calls"]
    _require(isinstance(calls, list), "call register must be a list")
    horizon = case["horizon"]
    if not horizon:
        _require(not calls, "local policy made a model call")
        return {}, {}

    groups = defaultdict(list)
    for record in calls:
        observation = record["observation"]
        attempt = record["attempt"]
        elapsed = record["elapsed_s"]
        _require(type(observation) is int, "invalid consultation observation")
        _require(type(attempt) is int and attempt == len(groups[observation]) + 1 and attempt <= 3,
                 "invalid consultation attempt sequence")
        _require(type(elapsed) in (float, int) and math.isfinite(elapsed) and elapsed >= 0,
                 "invalid recorded consultation duration")
        prompt = record["prompt_tokens"]
        response = record["response_tokens"]
        if prompt is None and response is None:
            _require(record["rejection"] is not None, "accepted consultation has no context usage")
        else:
            _require(type(prompt) is int and 0 < prompt <= 3584 and type(response) is int and 0 < response <= 512,
                     "consultation exceeded its token budget")
        groups[observation].append(record)

    if case.get("early_link"):
        expected_order = [event["observation"] for event in commits if event["observation"] in groups]
    else:
        expected_order = [event["observation"] for event in commits[::horizon]]
    _require(list(groups) == expected_order,
             "consultations did not renew at the configured horizon")
    elapsed_by_dispatch = {}
    committed = {event["observation"]: event for event in commits}
    for observation, records in groups.items():
        _require(all(record["choice"] is None and isinstance(record["rejection"], str)
                     for record in records[:-1]), "consultation retried after accepting a priority")
        accepted = records[-1]
        _require(isinstance(accepted["choice"], str) and accepted["rejection"] is None,
                 "consultation ended without an accepted priority")
        _require({"event": "dispatch", **accepted["decision"]} == committed[observation],
                 "accepted consultation did not produce the committed dispatch")
        elapsed_by_dispatch[observation] = sum(record["elapsed_s"] for record in records)
    return groups, elapsed_by_dispatch


def _calendar(case, costs):
    """Independent reference for the benchmark's documented link configurations."""
    unit = case["scale"] * statistics.median(costs.values())
    good = 512 / unit
    calendar = [(0.0, "good", good)]
    if case["scenario"] in ("C", "D"):
        intervals = (((9, 22),), ((13, 28),), ((13, 28), (53, 68), (93, 108)))[case["variant"]]
        name, rate = ("degraded", 4 / unit) if case["scenario"] == "C" else ("down", 0.0)
        for start, stop in intervals:
            calendar.extend([(start * unit, name, rate), (stop * unit, "good", good)])
    speeds = dict.fromkeys(("w0", "w1"), 1)
    if case["scenario"] in ("B", "D"):
        speeds[case["fast_worker"]] = 4
    expected_calendar = [{"start_s": start, "regime": name, "rate_Bps": rate,
                          "latency_s": 8 / rate if rate else None} for start, name, rate in calendar]
    recorded = case["landscape"]
    _require(recorded["calendar"] == expected_calendar and recorded["speeds"] == speeds
             and recorded["unit_s"] == unit and recorded["latency_equivalent_bytes"] == 8,
             "link calendar, latency or worker speeds do not match the scenario")
    return unit, speeds, calendar


def _finish_transfer(start, work, calendar):
    """Integrate available service from the previous transfer's physical FIFO tail."""
    for index, (phase_start, rate) in enumerate(calendar):
        end = calendar[index + 1][0] if index + 1 < len(calendar) else math.inf
        cursor = max(phase_start, start)
        if rate and cursor < end:
            capacity = (end - cursor) * rate
            if work <= capacity:
                return cursor + work / rate
            work -= capacity
    raise ValueError("simulation audit: FIFO transfer never completes")


def _remaining_work(reserved_at, work, now, calendar):
    """Debit only service already delivered between the reservation and this observation."""
    for (start, rate), (end, _) in zip(calendar, calendar[1:] + [(now, 0)]):
        begin, stop = max(start, reserved_at), min(end, now)
        if begin < stop:
            work -= (stop - begin) * rate
        if work <= 0:
            return 0.0
    return work


def _earliest_pair(observation, cost_scale, costs, speeds, queue, rate):
    ranked = []
    for position, job in enumerate(observation["ready"]):
        for worker in observation["idle"]:
            remote = [4 * math.prod(item["shape"]) for item in job["inputs"]
                      if item["location"] not in ("host", worker)]
            work = sum(size + 8 for size in remote if size)
            compute = cost_scale * costs[cost_key(job)] / speeds[worker]
            delay = compute if not work else compute + ((queue + work) / rate if rate else math.inf)
            ranked.append((delay, position, worker))
    delay, position, worker = min(ranked)
    if not math.isfinite(delay):
        return None
    return {"activation": observation["ready"][position]["activation"], "worker": worker, "delay_s": delay}


class _RenewalAudit:
    def __init__(self, costs, scale, speeds):
        self.costs = costs
        self.scale = scale
        self.speeds = speeds
        self.lease_remaining = 0
        self.regime = None
        self.rate = None

    def inspect(self, observation, now, queue, regime, rate, records):
        reason = "initial" if self.regime is None else "horizon" if not self.lease_remaining else None
        certificate = None
        if reason is None and rate != self.rate:
            previous = _earliest_pair(observation, self.scale, self.costs, self.speeds, queue, self.rate)
            current = _earliest_pair(observation, self.scale, self.costs, self.speeds, queue, rate)
            if previous and current:
                change = next((field for field in ("worker", "activation")
                               if previous[field] != current[field]), None)
                if change:
                    reason = "link"
                    certificate = {"observation": observation["observation"],
                                   "lease_remaining": self.lease_remaining, "queue_work_B": queue,
                                   "previous_regime": self.regime, "previous_rate_Bps": self.rate,
                                   "current_regime": regime, "current_rate_Bps": rate,
                                   "previous_pair": previous, "current_pair": current, "change": change}

        revision = observation["observation"]
        _require(bool(records) == bool(reason),
                 f"missing or unexpected renewal at observation {revision}")
        if reason:
            for record in records:
                _require(record.get("renewal_reason") == reason, f"incorrect renewal reason at observation {revision}")
                telemetry = record["snapshot"]["telemetry"]
                _require(telemetry["now_s"] == now and telemetry["queue_work_B"] == queue
                         and telemetry["regime"] == regime and telemetry["rate_Bps"] == rate,
                         f"incorrect pre-consultation link state at observation {revision}")
                if certificate is None:
                    _require("link_certificate" not in record, f"unexpected link certificate at observation {revision}")
                else:
                    _json_equal(record.get("link_certificate"), certificate,
                                f"incorrect link certificate at observation {revision}")
            self.lease_remaining = 16
            self.regime, self.rate = regime, rate
        self.lease_remaining -= 1


def _check_timeline(case, costs, source, program, groups, delays):
    unit, speeds, calendar = _calendar(case, costs)
    report, trace = case["report"], case["trace"]
    service = [(start, rate) for start, _, rate in calendar]
    renewals = _RenewalAudit(costs, case["scale"], speeds) if case.get("early_link") else None
    jobs = {}
    observations = {}

    def inspect(state, event):
        jobs[event["activation"]] = next(job for job in state["ready"] if job["activation"] == event["activation"])
        if renewals:
            observations[event["observation"]] = state

    replay(program, source, trace, inspect_dispatch=inspect)

    def check_time(actual, expected, label):
        _require(math.isclose(actual, expected, rel_tol=1e-12, abs_tol=1e-10 * unit), label)

    now = link_tail = compute_s = transfer_s = reserved_at = reserved_work = 0.0
    pending = {}
    placements = Counter()
    cross_worker_operands = cross_worker_bytes = sent_bytes = received_bytes = 0
    journal = (event for event in trace["events"] if event["event"] in ("dispatch", "complete"))
    for event, row in zip(journal, report["timeline"], strict=True):
        activation, worker = event["activation"], event["worker"]
        job = jobs[activation]
        _require(all(row[key] == event[key] for key in ("event", "activation", "worker"))
                 and all(row[key] == job[key] for key in ("op", "run", "t", "rule")),
                 f"timeline identity differs for {activation}")
        if event["event"] == "complete":
            _require(min(pending, key=pending.get) == activation,
                     f"out-of-order completion for {activation}")
            finish, _ = pending.pop(activation)
            now = max(now, finish)
            check_time(row["finish_s"], finish, f"completion finish differs for {activation}")
            check_time(row["time_s"], now, f"completion publication differs for {activation}")
            received_bytes += 4 * math.prod(event["result"]["shape"])
            continue

        if renewals:
            _, regime, rate = next(phase for phase in reversed(calendar) if phase[0] <= now)
            queue = _remaining_work(reserved_at, reserved_work, now, service)
            revision = event["observation"]
            renewals.inspect(observations.pop(revision), now, queue, regime, rate, groups.get(revision, ()))
        if case["charge_calls"]:
            now += delays.get(event["observation"], 0.0)
        sizes = [(item["location"], 4 * math.prod(item["shape"])) for item in job["inputs"]]
        remote = [size for location, size in sizes if size and location not in ("host", worker)]
        placements[worker] += 1
        sent_bytes += sum(size for _, size in sizes)
        cross_worker_bytes += sum(remote)
        cross_worker_operands += sum(location not in ("host", worker) for location, _ in sizes)
        start = delivered = now
        if remote:
            start = max(now, link_tail)
            work = sum(remote) + 8 * len(remote)
            link_tail = delivered = _finish_transfer(start, work, service)
            if renewals:
                reserved_work = _remaining_work(reserved_at, reserved_work, now, service) + work
                reserved_at = now
        compute = case["scale"] * costs[cost_key(job)] / speeds[worker]
        _require(row["bytes"] == sum(remote) and row["operands"] == len(remote),
                 f"remote operand accounting differs for {activation}")
        for field, expected in (("time_s", now), ("compute_s", compute), ("transfer_s", delivered - now),
                                ("queue_wait_s", start - now), ("service_s", delivered - start),
                                ("finish_s", delivered + compute)):
            check_time(row[field], expected, f"{field} differs for {activation}")
        compute_s += compute
        transfer_s += delivered - now
        # Use the verified stored float for tie-breaking and the next publication time.
        pending[activation] = (row["finish_s"], sum(placements.values()))

    traffic = {"placements": dict(placements), "cross_worker_operands": cross_worker_operands,
               "cross_worker_bytes": cross_worker_bytes, "sent_bytes": sent_bytes,
               "received_bytes": received_bytes}
    _require(report["traffic"] == traffic and report["transfer_bytes"] == cross_worker_bytes,
             "reported transfers or placements differ from the journal")
    _require(not pending and report["dispatches"] == report["completions"] == sum(placements.values()),
             "dispatch or completion counts differ from the journal")
    consultation_s = sum(delays.values())
    for label, expected in (("makespan_s", now), ("compute_s", compute_s), ("transfer_s", transfer_s),
                            ("consultation_s", consultation_s),
                            ("charged_consultation_s", consultation_s if case["charge_calls"] else 0.0)):
        check_time(report[label], expected, f"reported {label} differs from the journal")
    _require(report["consultations"] == sum(delay > 0 for delay in delays.values()),
             "reported consultation count differs from the journal")


def _output_bits(outputs):
    return {run: {port: [struct.pack(f"<{len(row)}f", *row) for row in rows] for port, rows in ports.items()}
            for run, ports in outputs.items()}


def audit_case(case, source, program, fixture, costs, pool):
    """Audit a block benchmark case in an open native CPU worker pool without Ollama."""
    _configuration(case)
    landscape = Landscape(case["scenario"], costs, scale=case["scale"],
                          fast_worker=case["fast_worker"], variant=case["variant"])
    _json_equal(case["landscape"], landscape.describe(), "landscape configuration differs")
    fingerprints = {"program_sha256": hashlib.sha256(source).hexdigest(), "fixture_sha256": fixture.digest()}
    _require(case["trace"].get("fixture_sha256") == fingerprints["fixture_sha256"],
             "missing or incorrect fixture fingerprint")
    commits = [event for event in case["trace"]["events"] if event["event"] == "dispatch"]
    groups, delays = _calls_by_dispatch(case, commits)
    _check_timeline(case, costs, source, program, groups, delays)

    recorded = _RecordedConsultations(case["calls"])
    policy = make_policy(case["policy"], case["horizon"] or 1, ask=recorded.ask, clock=recorded.clock,
                         early_link=case.get("early_link", False))
    execution = Execution(program, fixture, case["window"], source)
    execution.trace.update(fingerprints)
    report = simulate(execution, pool, landscape, policy, case["charge_calls"])
    _require(recorded.index == len(recorded.calls), "unused model consultations")
    _json_equal(policy.calls, case["calls"], "regenerated consultation observations or choices differ")
    _json_equal(execution.trace, case["trace"], "regenerated journal differs")
    _json_equal(report, case["report"], "regenerated simulation report differs")

    verify_component({"version": 2, **fingerprints, "outputs": case["outputs"]},
                     program, fixture, fingerprints, "block")
    _require(_output_bits(case["outputs"]) == _output_bits(execution.outputs()),
             "native CPU output differs at the FP32 bit level")
