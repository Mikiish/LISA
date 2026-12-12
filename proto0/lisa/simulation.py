"""Use the production driver and native worker results with a virtual transport."""

import heapq
import math
import statistics
import time

from .driver import WORKERS
from .kernel import KernelError
from .sim_clock import cost_key
from .workers import WorkerError


def _round_trip(pool, index, op, inputs):
    pool.submit(index, op, inputs)
    reply = pool.receive()
    if reply is None or reply[0] != index:
        raise WorkerError("no matching reply to a single worker request", worker=index)
    return reply[1]


class _Simulation:
    def __init__(self, pool, landscape, choose, charge_calls):
        self.pool = pool
        self.landscape = landscape
        self.choose = choose
        self.charge_calls = charge_calls
        self.ready_job = None
        self.pending = []
        self.timeline = []
        self.dispatches = 0
        self.completions = 0
        self.consultations = 0
        self.consultation_s = 0.0
        self.started = landscape.now

    def __call__(self, observation):
        decision, elapsed = self.choose(observation, self.landscape)
        if not math.isfinite(elapsed) or elapsed < 0:
            raise ValueError("consultation time must be finite and nonnegative")
        if elapsed:
            self.consultations += 1
            self.consultation_s += elapsed
        if self.charge_calls:
            self.landscape.now += elapsed
        if not isinstance(decision, dict) or set(decision) != {"observation", "activation", "worker"}:
            raise ValueError("simulation policy must return observation, activation and worker")
        self.ready_job = next(
            (job for job in observation["ready"] if job["activation"] == decision["activation"]), None
        )
        return decision

    def reject(self, reason):
        # A simulation has no external pilot to send a refusal and a new observation to.
        raise KernelError(reason)

    def submit(self, index, op, inputs):
        job = self.ready_job
        worker = WORKERS[index]
        timing = self.landscape.schedule(job, worker)
        finish = timing["finish"]
        event = {"op": op, "worker": worker, "activation": job["activation"],
                 "run": job["run"], "t": job["t"], "rule": job["rule"], "finish_s": finish}
        usage = {key: value for key, value in timing.items() if key != "finish"}
        self.timeline.append({"event": "dispatch", "time_s": self.landscape.now, **event, **usage})
        tensor = _round_trip(self.pool, index, op, inputs)
        heapq.heappush(self.pending, (finish, self.dispatches, index, tensor, event))
        self.dispatches += 1

    def receive(self):
        finish, _, index, tensor, event = heapq.heappop(self.pending)
        # The driver consumes its next reply only when it has no dispatch to make.
        # During a consultation a finished reply may be waiting in the virtual pipe.
        self.landscape.now = max(self.landscape.now, finish)
        self.timeline.append({"event": "complete", "time_s": self.landscape.now, **event})
        self.completions += 1
        return index, tensor

    def report(self, traffic):
        dispatches = [event for event in self.timeline if event["event"] == "dispatch"]
        return {
            "timeline": self.timeline,
            "makespan_s": self.landscape.now - self.started,
            "compute_s": sum(event["compute_s"] for event in dispatches),
            "transfer_s": sum(event["transfer_s"] for event in dispatches),
            "transfer_bytes": sum(event["bytes"] for event in dispatches),
            "dispatches": self.dispatches,
            "completions": self.completions,
            "consultations": self.consultations,
            "consultation_s": self.consultation_s,
            "charged_consultation_s": self.consultation_s if self.charge_calls else 0.0,
            "traffic": traffic.report(),
        }


def simulate(execution, pool, landscape, choose, charge_calls):
    """Run a fresh execution and return virtual timing and physical traffic metrics.

    ``choose(observation, landscape)`` supplies a dispatch and the duration in seconds
    of any consultation for that decision. A positive duration counts as one
    consultation. The virtual time of a physical reply can precede its publication
    by the driver.
    """
    simulation = _Simulation(pool, landscape, choose, charge_calls)
    execution.run(simulation, pilot=simulation)
    return simulation.report(execution.traffic)


class _Calibration:
    def __init__(self, pool, repeats):
        self.pool = pool
        self.repeats = repeats
        self.costs = {}

    def submit(self, index, op, inputs):
        # Evaluate the real activation once for warmup and to obtain its output shape.
        tensor = _round_trip(self.pool, index, op, inputs)
        key = cost_key({"op": op, "inputs": [{"shape": arg.shape} for arg in inputs],
                        "shape": tensor.shape})
        if key not in self.costs:
            samples = []
            for _ in range(self.repeats):
                start = time.perf_counter_ns()
                _round_trip(self.pool, index, op, inputs)
                samples.append(time.perf_counter_ns() - start)
            self.costs[key] = statistics.median(samples) / 1e9
        self.reply = (index, tensor)

    def receive(self):
        return self.reply


def calibrate(execution, pool, repeats=5):
    """Measure warmed median CPU worker round trips by operation and concrete shape."""
    if type(repeats) is not int or repeats < 1:
        raise ValueError("calibration repeats must be a positive integer")
    calibration = _Calibration(pool, repeats)
    execution.run(calibration)
    return calibration.costs
