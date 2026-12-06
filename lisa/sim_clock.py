"""Discrete-event clock for two workers and a shared, half-duplex FIFO link.

The driver reserves an idle worker until all of its inputs arrive and its
compute completes. Host inputs are replicated. Each nonempty remote operand
is a distinct message, including repeated uses of the same reference.
"""

import json
import math
import statistics


def cost_key(job):
    """Identify a native kernel measurement independently of placement or run."""
    signature = [job["op"], [arg["shape"] for arg in job["inputs"]], job["shape"]]
    return json.dumps(signature, separators=(",", ":"))


class Landscape:
    # One latency charge lasts as long as serializing this many payload bytes.
    # This represents both latency and payload as conserved work during a cut.
    LATENCY_BYTES = 8
    GOOD_BYTES_PER_UNIT = 512
    DEGRADED_BYTES_PER_UNIT = 4
    PHASE_STARTS = ((9, 22), (13, 28))
    REPEATED_OUTAGES = (PHASE_STARTS[1], (53, 68), (93, 108))

    def __init__(self, scenario, costs, scale=1, fast_worker="w1", variant=0, *, unit_s=None):
        if scenario not in ("A", "B", "C", "D"):
            raise ValueError(f"unknown landscape {scenario!r}")
        variants = (0, 1, 2) if scenario == "D" else (0, 1)
        if fast_worker not in ("w0", "w1") or variant not in variants:
            raise ValueError("invalid fast worker or calendar variant")
        if not math.isfinite(scale) or scale <= 0:
            raise ValueError("time scale must be finite and positive")
        if not costs or any(not math.isfinite(s) or s <= 0 for s in costs.values()):
            raise ValueError("kernel costs must be finite, positive seconds")
        self.scenario = scenario
        self.costs = dict(costs)
        self.scale = scale
        self.variant = variant
        self.speeds = {"w0": 1, "w1": 1}
        if scenario in ("B", "D"):
            self.speeds[fast_worker] = 4
        if unit_s is not None and (not math.isfinite(unit_s) or unit_s <= 0):
            raise ValueError("fixed calendar unit must be finite and positive")
        self.unit_s = scale * statistics.median(costs.values()) if unit_s is None else unit_s
        self._unit_definition = ("scale * median(native kernel costs in seconds)"
                                 if unit_s is None else "fixed historical calendar unit in seconds")
        good = self.GOOD_BYTES_PER_UNIT / self.unit_s
        self._phases = [(0.0, "good", good)]
        if scenario in ("C", "D"):
            intervals = self.REPEATED_OUTAGES if variant == 2 else (self.PHASE_STARTS[variant],)
            name, rate = ("degraded", self.DEGRADED_BYTES_PER_UNIT / self.unit_s)
            if scenario == "D":
                name, rate = "down", 0.0
            for enter, exit_ in intervals:
                self._phases.extend([(enter * self.unit_s, name, rate),
                                     (exit_ * self.unit_s, "good", good)])
        self._now = 0.0
        self._reserved_at = 0.0
        self._reserved_work = 0.0

    @property
    def now(self):
        return self._now

    @now.setter
    def now(self, value):
        if not math.isfinite(value) or value < self._now:
            raise ValueError("simulated time must be finite and monotonic")
        self._now = float(value)

    def _index(self, when):
        return next(i for i in reversed(range(len(self._phases)))
                    if self._phases[i][0] <= when)

    def _segments(self, start):
        """Yield piecewise-constant capacity from start in chronological order."""
        for i in range(self._index(start), len(self._phases)):
            end = self._phases[i + 1][0] if i + 1 < len(self._phases) else math.inf
            yield start, end, self._phases[i][2]
            start = end

    def _backlog(self):
        # Account only for service that has occurred by now. A projected tail
        # timestamp would reveal a future cut to the scheduler through the FIFO.
        work = self._reserved_work
        for start, end, rate in self._segments(self._reserved_at):
            work -= (min(end, self.now) - start) * rate
            if work <= 0:
                return 0.0
            if end >= self.now:
                break
        return work

    def _delivered_at(self, work):
        """Physical completion under the full calendar. Used only on dispatch."""
        if not work:
            return self.now
        for start, end, rate in self._segments(self.now):
            if rate:
                capacity = (end - start) * rate
                if work <= capacity:
                    return start + work / rate
                work -= capacity
        raise RuntimeError("calendar contains no future service")

    def _demand(self, job, worker):
        compute = self.scale * self.costs[cost_key(job)] / self.speeds[worker]
        remote = [4 * math.prod(arg["shape"]) for arg in job["inputs"]
                  if arg["location"] not in ("host", worker)]
        operands = sum(size > 0 for size in remote)
        payload = sum(remote)
        return compute, payload, operands, payload + operands * self.LATENCY_BYTES

    def estimate(self, job, worker, *, rate_Bps=None, queue_work_B=None):
        """Delay on an idle worker under constant capacity.

        Explicit estimates may vary the rate while holding the observed queue
        work fixed. Payload and operand latency both draw on the same capacity.
        """
        compute, _, _, work = self._demand(job, worker)
        if not work:
            return compute
        if rate_Bps is None:
            rate_Bps = self._phases[self._index(self.now)][2]
        if not rate_Bps:
            return math.inf
        if queue_work_B is None:
            queue_work_B = self._backlog()
        return compute + (queue_work_B + work) / rate_Bps

    def schedule(self, job, worker):
        """Reserve link service in dispatch order and return the physical event."""
        compute, payload, operands, work = self._demand(job, worker)
        start, delivered = self.reserve_work(work)
        return {"finish": delivered + compute, "compute_s": compute,
                "transfer_s": delivered - self.now, "bytes": payload,
                "operands": operands, "queue_wait_s": start - self.now,
                "service_s": delivered - start}

    def reserve_work(self, work):
        """Reserve payload plus operand latency on the FIFO, in equivalent bytes."""
        start = delivered = self.now
        if work:
            backlog = self._backlog()
            start = self._delivered_at(backlog)
            delivered = self._delivered_at(backlog + work)
            self._reserved_at = self.now
            self._reserved_work = backlog + work
        return start, delivered

    def next_transition(self):
        """Next physical regime event for an idle simulation waiting for progress."""
        return next((start for start, _, _ in self._phases if start > self.now), math.inf)

    def telemetry(self):
        """Public snapshot. Calendar dates and physical future completions are private."""
        _, name, rate = self._phases[self._index(self.now)]
        work = self._backlog()
        wait_s = (work / rate if rate else None) if work else 0.0
        return {"now_s": self.now, "regime": name, "rate_Bps": rate,
                "latency_s": self.LATENCY_BYTES / rate if rate else None,
                "speeds": dict(self.speeds), "queue_work_B": work,
                "queue_wait_s": wait_s}

    def describe(self):
        """Offline experiment metadata for reproduction, separate from telemetry."""
        return {"scenario": self.scenario, "variant": self.variant, "scale": self.scale,
                "speeds": dict(self.speeds), "unit_s": self.unit_s,
                "unit_definition": self._unit_definition,
                "kernel_costs_s": dict(self.costs), "latency_equivalent_bytes": self.LATENCY_BYTES,
                "compute_definition": "scale * kernel_cost_s / worker_speed",
                "link": "bidirectional shared FIFO, replicated host inputs, no cache",
                "calendar": [{"start_s": start, "regime": name, "rate_Bps": rate,
                              "latency_s": self.LATENCY_BYTES / rate if rate else None}
                             for start, name, rate in self._phases]}
