"""Metadata-only placement policies for the resident K/V scheduler."""

import json
import math
import time

from .pilot_models import ask_ollama


MODEL = "gpt-oss:20b"
HORIZON = 16
_TELEMETRY_FIELDS = (
    "now_s", "regime", "rate_Bps", "latency_s", "speeds", "queue_work_B", "queue_wait_s",
)


def _json_value(value):
    """Make metadata and a structured model response safe to record in strict JSON."""
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, dict):
        return {key: _json_value(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_json_value(item) for item in value]
    return value


def _pair(option):
    return option["activation"], option["worker"]


def _priority_options(options):
    # Keep the driver's fair frontier order. Break placement ties for a job
    # by worker name, as in the existing locality policy.
    order = {}
    for option in options:
        order.setdefault(option["activation"], len(order))

    def locality(option):
        return option["remote_bytes"], option["t"], order[option["activation"]], option["worker"]

    def earliest(option):
        return option["finish_s"], order[option["activation"]], option["worker"]

    local = min(options, key=locality)
    ranked = sorted((option for option in options if math.isfinite(option["finish_s"])), key=earliest)
    choices = {"locality": local, "earliest": ranked[0] if ranked else local}
    for option in ranked:
        head = option["head"]
        group = "shared" if head is None else f"focus:{head}"
        choices.setdefault(group, option)
    return choices


def _snapshot(observation, options, telemetry, choices):
    now = telemetry["now_s"]
    return _json_value({
        "accepted_dispatches": HORIZON,
        "idle": observation["idle"],
        "ready_count": len(observation["ready"]),
        "legal_placements": len(options),
        "telemetry": {field: telemetry[field] for field in _TELEMETRY_FIELDS if field in telemetry},
        "choices": {
            name: {
                "t": option["t"],
                "op": option["op"],
                "worker": option["worker"],
                "owner": option["owner"],
                "delay_s": option["finish_s"] - now,
                "remote_B": option["remote_bytes"],
                "snapshot_B": option["snapshot_bytes"],
                "owner_release_s": option["owner_release_s"],
            }
            for name, option in choices.items()
        },
    })


class _Policy:
    def __init__(self, name, ask, clock):
        self.name = name
        self.horizon = HORIZON if name == MODEL else 0
        self.calls = []
        self.accepted_dispatches = 0
        self.pilot_wall_s = 0.0
        self._ask = ask
        self._clock = clock
        self._active = None
        self._pending = None

    def choose(self, observation, options, telemetry):
        """Return a legal (activation, worker) pair and pilot seconds to charge."""
        if self._pending is not None:
            raise RuntimeError("previous resident policy choice has not been accepted")
        if not options:
            return None, 0.0

        choices = _priority_options(options)
        priority = self.name
        elapsed = 0.0
        if self.name == MODEL:
            priority = self._active
            if self.accepted_dispatches % HORIZON == 0:
                priority, elapsed = self._renew(observation, options, telemetry, choices)
        decision = _pair(choices.get(priority, choices["earliest"]))
        self._pending = (observation["observation"], decision, priority)
        return decision, elapsed

    def accept(self, observation, decision):
        """Count a choice after the driver has successfully launched it."""
        if self._pending is None or self._pending[:2] != (observation["observation"], decision):
            raise ValueError("resident dispatch does not match the outstanding policy choice")
        self._active = self._pending[2]
        self._pending = None
        self.accepted_dispatches += 1

    def _renew(self, observation, options, telemetry, choices):
        snapshot = _snapshot(observation, options, telemetry, choices)
        decisions = {priority: list(_pair(option)) for priority, option in choices.items()}
        previous = decisions.get(self._active, decisions["earliest"]) if self._active else None
        schema = {
            "type": "object",
            "properties": {"priority": {"type": "string", "enum": list(choices)}},
            "required": ["priority"],
            "additionalProperties": False,
        }
        prompt = (
            "Choose a scheduling priority for the next 16 accepted launches. Minimize makespan. "
            "locality minimizes logical remote bytes. earliest minimizes finish delay. "
            "focus priorities prefer their attention head and shared prefers work outside the heads, "
            "then use earliest finish. Choices show their next legal launch. A remote K/V read "
            "holds its owner until owner_release_s elapses. A null delay means the link is down "
            "and the transfer can queue. Consider older tokens and work that can unblock joins. "
            "Return JSON with one listed priority.\n"
            + json.dumps(snapshot, separators=(",", ":"), allow_nan=False)
        )
        total = 0.0
        rejection = None
        for attempt in range(1, 4):
            usage = []
            reply = None
            request = prompt
            if rejection is not None:
                request += "\nYour previous attempt was rejected. Return one listed priority."

            start = self._clock()
            try:
                reply = self._ask(MODEL, request, schema, context_usage=usage)
            except (RuntimeError, ValueError, OSError, KeyError, TypeError) as error:
                rejection = str(error) or type(error).__name__
            else:
                if (isinstance(reply, dict) and set(reply) == {"priority"}
                        and isinstance(reply["priority"], str) and reply["priority"] in choices):
                    rejection = None
                else:
                    rejection = "expected one supported priority"
            elapsed = self._clock() - start
            total += elapsed
            self.pilot_wall_s += elapsed
            choice = reply["priority"] if rejection is None else None
            decision = decisions.get(choice)
            prompt_tokens, response_tokens = usage[-1] if usage else (None, None)
            self.calls.append({
                "observation": observation["observation"],
                "accepted_before": self.accepted_dispatches,
                "attempt": attempt,
                "snapshot": snapshot,
                "response": _json_value(reply),
                "elapsed_s": elapsed,
                "prompt_tokens": prompt_tokens,
                "response_tokens": response_tokens,
                "choice": choice,
                "rejection": rejection,
                "previous_choice": self._active,
                "previous_decision": previous,
                "decision": decision,
                "changed_next_pair": decision is not None and previous is not None and decision != previous,
            })
            if rejection is None:
                return choice, total
        raise RuntimeError(f"Ollama resident scheduling failed after three attempts: {rejection}")


def make_policy(name, *, ask=None, clock=None):
    """Build locality, earliest finish, or the real fixed-H16 Ollama pilot."""
    if name not in ("locality", "earliest", MODEL):
        raise ValueError(f"unknown resident simulation policy: {name}")
    return _Policy(name, ask_ollama if ask is None else ask, time.monotonic if clock is None else clock)
