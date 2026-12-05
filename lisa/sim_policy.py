"""Work-conserving policies for the simulated scheduler."""

import json
import math
import time

from .pilot_models import ask_ollama
from .priority import BRANCHES, dispatch_for, priorities_for, remote_bytes


MODEL = "gpt-oss:20b"
_TELEMETRY_FIELDS = (
    "now_s", "regime", "rate_Bps", "latency_s", "speeds", "queue_work_B", "queue_wait_s",
)


def _branch(job, observation):
    if "focus_instances" in observation:
        instance = job.get("instance")
        return "focus:" + instance if instance in observation["focus_instances"] else "shared"
    return next((branch for branch, rules in BRANCHES.items() if job["rule"] in rules), "shared")


def _ranked_pairs(observation, landscape, **link):
    return sorted(
        (landscape.estimate(job, worker, **link), order, worker)
        for order, job in enumerate(observation["ready"])
        for worker in observation["idle"]
    )


def _decision(observation, pair):
    _, order, worker = pair
    return {"observation": observation["observation"],
            "activation": observation["ready"][order]["activation"], "worker": worker}


def _safe_json(value):
    """Keep the audit data independent of its source and valid in strict JSON."""
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, dict):
        return {key: _safe_json(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_safe_json(item) for item in value]
    return value


def _renewal_snapshot(observation, landscape, horizon):
    pairs = _ranked_pairs(observation, landscape)
    jobs = observation["ready"]
    groups = {}
    branches = [_branch(job, observation) for job in jobs]
    for job, branch in zip(jobs, branches):
        group = groups.setdefault(branch, {"ready": 0, "oldest_t": job["t"]})
        group["ready"] += 1
        group["oldest_t"] = min(group["oldest_t"], job["t"])

    best_by_branch = {}
    for pair in pairs:
        delay, order, _ = pair
        best_by_branch.setdefault(branches[order], pair)
        groups[branches[order]].setdefault("best_delay_s", delay)

    locality = dispatch_for("locality", observation)
    local_pair = next(pair for pair in pairs
                      if jobs[pair[1]]["activation"] == locality["activation"]
                      and pair[2] == locality["worker"])
    candidates = {"locality": local_pair, "earliest": pairs[0]}
    for branch in priorities_for(observation)[2:]:
        preferred = best_by_branch.get(branch)
        if preferred is not None and math.isfinite(preferred[0]):
            candidates[branch] = preferred

    options = {}
    for name, (delay, order, worker) in candidates.items():
        job = jobs[order]
        options[name] = {"branch": branches[order], "rule": job["rule"], "t": job["t"],
                         "worker": worker, "delay_s": delay, "remote_B": remote_bytes(job, worker)}

    telemetry = landscape.telemetry()
    snapshot = _safe_json({
        "accepted_dispatches": horizon,
        "idle": observation["idle"],
        "busy_count": len(observation["busy"]),
        "telemetry": {field: telemetry[field] for field in _TELEMETRY_FIELDS if field in telemetry},
        "groups": groups,
        "choices": options,
    })
    decisions = {name: _decision(observation, pair) for name, pair in candidates.items()}
    return snapshot, decisions


class _Policy:
    def __init__(self, name, horizon, ask, clock, early_link):
        self.name = name
        self.horizon = horizon
        self.calls = []
        self._ask = ask
        self._clock = clock
        self._active = None
        self._remaining = 0
        self._early_link = early_link
        self._last_capacity = None

    def __call__(self, observation, landscape):
        if self.name == "locality":
            return dispatch_for("locality", observation), 0.0
        if self.name == "earliest":
            return _decision(observation, _ranked_pairs(observation, landscape)[0]), 0.0

        # The driver commits every returned dispatch on this same observation.
        certificate = None
        if not self._remaining:
            reason = "initial" if self._active is None else "horizon"
        elif self._early_link:
            certificate = self._link_certificate(observation, landscape)
            reason = "link" if certificate is not None else None
        else:
            reason = None
        if reason is not None:
            decision, elapsed = self._renew(observation, landscape, reason, certificate)
            self._remaining = self.horizon - 1
            return decision, elapsed

        self._remaining -= 1
        if self._active == "locality":
            return dispatch_for("locality", observation), 0.0
        pairs = _ranked_pairs(observation, landscape)
        pair = next((pair for pair in pairs if math.isfinite(pair[0]) and
                     _branch(observation["ready"][pair[1]], observation) == self._active), pairs[0])
        return _decision(observation, pair), 0.0

    def _link_certificate(self, observation, landscape):
        telemetry = landscape.telemetry()
        previous_regime, previous_rate = self._last_capacity
        current_rate = telemetry["rate_Bps"]
        if current_rate == previous_rate:
            return None

        backlog = telemetry["queue_work_B"]
        previous = _ranked_pairs(observation, landscape, rate_Bps=previous_rate,
                                 queue_work_B=backlog)[0]
        current = _ranked_pairs(observation, landscape, rate_Bps=current_rate,
                                queue_work_B=backlog)[0]
        if (not math.isfinite(previous[0]) or not math.isfinite(current[0])
                or previous[1:] == current[1:]):
            return None

        def describe(pair):
            delay, order, worker = pair
            return {"activation": observation["ready"][order]["activation"],
                    "worker": worker, "delay_s": delay}

        return {
            "observation": observation["observation"],
            "lease_remaining": self._remaining,
            "queue_work_B": backlog,
            "previous_regime": previous_regime,
            "previous_rate_Bps": previous_rate,
            "current_regime": telemetry["regime"],
            "current_rate_Bps": current_rate,
            "previous_pair": describe(previous),
            "current_pair": describe(current),
            "change": "worker" if previous[2] != current[2] else "activation",
        }

    def _renew(self, observation, landscape, reason, certificate):
        revision = observation["observation"]
        snapshot, decisions = _renewal_snapshot(observation, landscape, self.horizon)
        previous = decisions.get(self._active)
        if self._active is not None and previous is None:
            # A previously chosen branch may currently have no reachable pairs.
            previous = decisions["earliest"]
        schema = {
            "type": "object",
            "properties": {"priority": {"type": "string", "enum": list(decisions)}},
            "required": ["priority"],
            "additionalProperties": False,
        }
        prompt = (
            "Choose a scheduling priority for the specified number of accepted dispatches. "
            "Minimize makespan using current link conditions, worker speeds and transfer queue. "
            "locality minimizes remote bytes. earliest minimizes finish delay from now. "
            "Branch choices prefer ready jobs from that branch and place them by earliest finish. "
            "Consider branches that may unblock joins for older tokens. Choices show their next "
            "dispatch; groups summarize the ready frontier. A null delay means blocked now. "
            "Return JSON with one listed priority.\n"
            + json.dumps(snapshot, separators=(",", ":"), allow_nan=False)
        )
        elapsed_total = 0.0
        rejection = None
        for attempt in range(1, 4):
            context_usage = []
            reply = None
            request = prompt
            if rejection is not None:
                request += "\nYour previous attempt was rejected. Return one listed priority."
            start = self._clock()
            try:
                reply = self._ask(MODEL, request, schema, context_usage=context_usage)
            except (RuntimeError, ValueError, OSError, KeyError, TypeError) as error:
                rejection = str(error)
            else:
                if (isinstance(reply, dict) and set(reply) == {"priority"}
                        and isinstance(reply["priority"], str) and reply["priority"] in decisions):
                    rejection = None
                else:
                    rejection = "expected one supported priority"
            elapsed = self._clock() - start
            elapsed_total += elapsed
            prompt_tokens, response_tokens = context_usage[-1] if context_usage else (None, None)
            choice = reply["priority"] if rejection is None else None
            decision = decisions.get(choice)
            call = {
                "observation": revision,
                "attempt": attempt,
                "snapshot": snapshot,
                "response": _safe_json(reply),
                "elapsed_s": elapsed,
                "prompt_tokens": prompt_tokens,
                "response_tokens": response_tokens,
                "choice": choice,
                "rejection": rejection,
                "previous_choice": self._active,
                "previous_decision": previous,
                "decision": decision,
                "changed_next_pair": decision is not None and previous is not None and decision != previous,
            }
            if self._early_link:
                call["renewal_reason"] = reason
                if certificate is not None:
                    call["link_certificate"] = _safe_json(certificate)
            self.calls.append(call)
            if rejection is None:
                self._active = choice
                if self._early_link:
                    telemetry = snapshot["telemetry"]
                    self._last_capacity = telemetry["regime"], telemetry["rate_Bps"]
                return decision.copy(), elapsed_total
        raise RuntimeError(f"Ollama scheduling failed after three attempts: {rejection}")


def make_policy(name, horizon=16, *, ask=None, clock=None, early_link=False):
    """Construct a policy and its per-attempt consultation log.

    With early_link, the H16 model also renews when the observed capacity
    changes the finite earliest pair on the current dispatch observation.
    """
    if name not in ("locality", "earliest", MODEL):
        raise ValueError(f"unknown simulation policy: {name}")
    if type(horizon) is not int or horizon < 1:
        raise ValueError("horizon must be a positive number of accepted dispatches")
    if type(early_link) is not bool or (early_link and (name != MODEL or horizon != 16)):
        raise ValueError("early_link must be a bool and can only be enabled for the model with horizon 16")
    return _Policy(name, horizon, ask_ollama if ask is None else ask,
                   time.monotonic if clock is None else clock, early_link)
