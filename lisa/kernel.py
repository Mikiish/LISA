"""Single-writer event kernel. Tensor bytes belong to the transport."""

from dataclasses import dataclass, field

from .priority import leaf_instances


class KernelError(ValueError):
    """A rejected event, scheduling decision, or terminal execution error."""


@dataclass(frozen=True)
class Ref:
    id: str
    shape: tuple[int, ...]
    location: str

    def __post_init__(self):
        if not isinstance(self.id, str) or not self.id:
            raise KernelError("a tensor reference needs a nonempty id")
        if not isinstance(self.location, str) or not self.location:
            raise KernelError("a tensor reference needs a location")
        if not isinstance(self.shape, tuple) or any(
            type(dim) is not int or dim < 0 for dim in self.shape
        ):
            raise KernelError("invalid concrete tensor shape")

    def meta(self):
        return {"ref": self.id, "shape": list(self.shape), "location": self.location}

    @classmethod
    def from_meta(cls, value):
        return cls(value["ref"], tuple(value["shape"]), value["location"])


@dataclass(frozen=True)
class Job:
    activation: str
    run: str
    t: int
    rule: str
    op: str
    args: tuple[Ref, ...]
    worker: str


@dataclass
class _Run:
    parameters: dict[str, Ref]
    values: dict[tuple[int, str], Ref]
    # (position, rule name) has a single producer and is launched only once.
    launched: set[tuple[int, str]] = field(default_factory=set)
    frontier: int = 0
    end: int | None = None


class Runtime:
    """Apply one input, scheduling decision, or completion at a time.

    A position enters its run's window when the input port arrives. A
    finished contiguous prefix releases credit. Unrelated runs have their
    own window, events, and immutable parameter bindings.
    """

    def __init__(self, program, window=2, workers=("w0", "w1")):
        if type(window) is not int or window <= 0:
            raise KernelError("window must be a positive integer")
        self.program = program
        self.window = window
        self.workers = tuple(workers)
        if not self.workers or len(set(self.workers)) != len(self.workers):
            raise KernelError("workers must be nonempty and distinct")
        if any(not isinstance(w, str) or not w for w in self.workers):
            raise KernelError("invalid worker id")
        self.journal = []
        self._runs = {}
        self._busy = {}
        self._completed = {}
        self._refs = {}
        self._rules = {rule.name: rule for rule in program.rules}
        self._focus_instances = leaf_instances(program)
        self._terminal_error = None

    @property
    def revision(self):
        return len(self.journal)

    def _healthy(self):
        if self._terminal_error is not None:
            raise KernelError(self._terminal_error)

    def _run(self, run):
        self._healthy()
        if run not in self._runs:
            raise KernelError(f"unknown run {run!r}")
        return self._runs[run]

    @staticmethod
    def _shape(ref, expected):
        if not isinstance(ref, Ref) or ref.shape != expected:
            raise KernelError(f"expected tensor shape {expected}, got {ref!r}")

    def _remember(self, refs):
        # A reference carries its canonical producer location even when
        # the transport has also cached a copy on the other worker.
        new = {}
        for ref in refs:
            previous = new.get(ref.id, self._refs.get(ref.id))
            if previous is not None and previous != ref:
                raise KernelError(f"reference {ref.id!r} reused with different metadata")
            new[ref.id] = ref
        self._refs.update(new)

    def start(self, run, parameters, seeds):
        self._healthy()
        if not isinstance(run, str) or not run or run in self._runs:
            raise KernelError(f"invalid or duplicate run {run!r}")
        for supplied, expected in ((parameters, self.program.parameters), (seeds, self.program.states)):
            if supplied.keys() != expected.keys():
                raise KernelError(f"expected bindings {sorted(expected)}, got {sorted(supplied)}")
            for name, shape in expected.items():
                self._shape(supplied[name], shape)
        self._remember((*parameters.values(), *seeds.values()))
        self._runs[run] = _Run(dict(parameters), {(0, name): ref for name, ref in seeds.items()})
        self.journal.append({
            "event": "start", "run": run,
            "parameters": {k: v.meta() for k, v in parameters.items()},
            "seeds": {k: v.meta() for k, v in seeds.items()},
        })

    def offer(self, run, t, ref):
        state = self._run(run)
        if type(t) is not int or t < 0 or (state.end is not None and t >= state.end):
            raise KernelError(f"position {t!r} outside run {run!r}")
        key = (t, self.program.input)
        self._shape(ref, self.program.shape(self.program.input, t))
        if key in state.values:
            if state.values[key] != ref:
                raise KernelError(f"conflicting duplicate input {run!r} at {t}")
            return True
        if t >= state.frontier + self.window:
            return False
        self._remember((ref,))
        state.values[key] = ref
        self._settle(state)
        self.journal.append({"event": "offer", "run": run, "t": t, "value": ref.meta()})
        return True

    def end(self, run, n):
        state = self._run(run)
        if type(n) is not int or n < 0:
            raise KernelError("end count must be a nonnegative integer")
        if state.end is not None:
            if state.end != n:
                raise KernelError(f"conflicting end count for {run!r}")
            return
        if any(port == self.program.input and t >= n for t, port in state.values):
            raise KernelError(f"end({run!r}, {n}) excludes an admitted token")
        state.end = n
        self.journal.append({"event": "end", "run": run, "n": n})

    def _positions(self, state):
        stop = state.frontier + self.window
        if state.end is not None:
            stop = min(stop, state.end)
        return (t for t in range(state.frontier, stop) if (t, self.program.input) in state.values)

    @staticmethod
    def _enabled(state, rule, t):
        return (t, rule.name) not in state.launched and all(
            (t, port) in state.values for port in rule.inputs
        )

    @staticmethod
    def _args(state, rule, t):
        return tuple(
            state.parameters[name] if name in state.parameters else state.values[t, name]
            for name in rule.args
        )

    def _publish(self, state, rule, t, ref):
        key = (t + rule.advance, rule.target)
        self._shape(ref, self.program.shape(rule.target, key[0]))
        if key in state.values and state.values[key] != ref:
            raise KernelError(f"conflicting event on {rule.target} at {key[0]}")
        state.values[key] = ref

    def _settle(self, state):
        # An alias publishes the same immutable object. It consumes no
        # worker. Iterate because later aliases may unlock earlier rules.
        changed = True
        while changed:
            changed = False
            for t in self._positions(state):
                for rule in self.program.rules:
                    if rule.op == "identity" and self._enabled(state, rule, t):
                        value, = self._args(state, rule, t)
                        self._publish(state, rule, t, value)
                        state.launched.add((t, rule.name))
                        changed = True
        # Wait for the corresponding output of *every* activation, including
        # optional side branches; advancing earlier would lose a ready job.
        while (state.frontier, self.program.input) in state.values:
            t = state.frontier
            if not all(
                (t, rule.name) in state.launched and (t + rule.advance, rule.target) in state.values
                for rule in self.program.rules
            ):
                break
            state.frontier += 1

    def _ready(self):
        for run, state in self._runs.items():
            for t in self._positions(state):
                for rule in self.program.rules:
                    if rule.op != "identity" and self._enabled(state, rule, t):
                        activation = f"{run}:{t}:{rule.name}"
                        yield activation, run, t, rule, self._args(state, rule, t)

    def _status(self, state):
        if state.end is None:
            return "open"
        if state.frontier == state.end:
            return "done"
        return "closed"

    def observe(self):
        self._healthy()
        ready = [
            {"activation": key, "run": run, "rule": rule.name, "t": t, "op": rule.op,
             "inputs": [ref.meta() for ref in args],
             "shape": list(self.program.shape(rule.target, t + rule.advance))}
            for key, run, t, rule, args in self._ready()
        ]
        observation = {
            "observation": self.revision,
            "ready": ready,
            "idle": [worker for worker in self.workers if worker not in self._busy],
            "busy": {worker: job.activation for worker, job in self._busy.items()},
            "runs": {run: {"status": self._status(state), "end": state.end,
                           "frontier": state.frontier} for run, state in self._runs.items()},
        }
        if self._focus_instances:
            observation["focus_instances"] = list(self._focus_instances)
            for job in ready:
                job["instance"] = ".".join(self._rules[job["rule"]].instance_path)
        return observation

    def dispatch(self, observation, activation, worker):
        self._healthy()
        if type(observation) is not int or observation != self.revision:
            raise KernelError("stale observation")
        if not isinstance(worker, str) or worker not in self.workers or worker in self._busy:
            raise KernelError(f"unavailable worker {worker!r}")
        for key, run, t, rule, args in self._ready():
            if key == activation:
                job = Job(key, run, t, rule.name, rule.op, args, worker)
                self._runs[run].launched.add((t, rule.name))
                self._busy[worker] = job
                self.journal.append({"event": "dispatch", "observation": observation,
                                     "activation": key, "worker": worker})
                return job
        raise KernelError(f"inadmissible activation {activation!r}")

    def complete(self, worker, result, *, activation):
        self._healthy()
        if not isinstance(activation, str) or not activation:
            raise KernelError("a completion must identify its activation")
        if activation in self._completed:
            if self._completed[activation] != (worker, result):
                raise KernelError(f"conflicting duplicate completion for {activation!r}")
            return
        job = self._busy.get(worker)
        if job is None or activation != job.activation:
            raise KernelError(f"unexpected completion for worker {worker!r}")
        if not isinstance(result, Ref) or result.location != worker:
            raise KernelError(f"completion must identify producer {worker!r}")
        rule = self._rules[job.rule]
        state = self._runs[job.run]
        self._shape(result, self.program.shape(rule.target, job.t + rule.advance))
        self._remember((result,))
        self._publish(state, rule, job.t, result)
        del self._busy[worker]
        self._completed[job.activation] = (worker, result)
        self._settle(state)
        self.journal.append({"event": "complete", "worker": worker,
                             "activation": job.activation, "result": result.meta()})

    def output(self, run, t, port=None):
        state = self._run(run)
        if port is None:
            port, = self.program.outputs
        if port not in self.program.outputs or (t, port) not in state.values:
            raise KernelError(f"unavailable output {port!r} at {t}")
        return state.values[t, port]

    def failed(self, worker, reason):
        self._healthy()
        # A broken transport can report a pool-wide failure before a
        # response header identifies one worker.
        if worker != "pool" and worker not in self.workers:
            raise KernelError(f"unknown failed worker {worker!r}")
        self.journal.append({"event": "failure", "worker": worker, "reason": str(reason)})
        self._terminal_error = f"worker {worker!r} failed: {reason}"
        raise KernelError(self._terminal_error)

    def check_quiescence(self):
        self._healthy()
        can_progress = {run for _, run, _, _, _ in self._ready()}
        can_progress.update(job.run for job in self._busy.values())
        for run, state in self._runs.items():
            if self._status(state) == "closed" and run not in can_progress:
                raise KernelError(f"closed run {run!r} is missing events at position {state.frontier}")
