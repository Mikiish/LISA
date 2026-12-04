"""Flat event IR and its static shape and causality checks."""

from dataclasses import dataclass
from graphlib import CycleError, TopologicalSorter
import re


Dimension = int | str
Shape = tuple[Dimension, ...]
NAME = r"[A-Za-z_][A-Za-z0-9_]*"
DECLARATION = re.compile(
    rf"(input|param|port|output|state)\s+({NAME})\s*:\s*f32\s*\[([^\]]+)\]"
    r"(?:\s*=\s*(empty))?"
)
BINDING = re.compile(rf"({NAME})\s*\(\s*t\s*,\s*({NAME})\s*\)")
EMISSION = re.compile(rf"({NAME})\s*\(\s*(next\(t\)|t)\s*,\s*(.+?)\s*\)")
EXPRESSION = re.compile(rf"({NAME})(?:\s*\(\s*({NAME}(?:\s*,\s*{NAME})*)\s*\))?")


class LanguageError(ValueError):
    """Source-located syntax or static semantic error."""

    def __init__(self, source: str, line: int, message: str, instance_path=(), call_lines=()):
        self.source = source
        self.line = line
        self.instance_path = instance_path
        if instance_path:
            stack = " -> ".join(f"{name} (line {site})"
                                for name, site in zip(instance_path, call_lines))
            message += f" [instance {'.'.join(instance_path)}: {stack}]"
        super().__init__(f"{source}:{line}: {message}")


@dataclass(frozen=True)
class Rule:
    target: str
    inputs: tuple[str, ...]
    args: tuple[str, ...]
    op: str
    advance: int
    line: int
    instance_path: tuple[str, ...] = ()
    component: str = ""
    local_name: str = ""

    @property
    def name(self) -> str:
        return self.target


@dataclass(frozen=True)
class Program:
    input: str
    outputs: tuple[str, ...]
    parameters: dict[str, tuple[int, ...]]
    states: dict[str, tuple[int, ...]]
    rules: tuple[Rule, ...]
    shapes: dict[str, Shape]

    def shape(self, port: str, t: int) -> tuple[int, ...]:
        if t < 0:
            raise ValueError("negative event position")
        return tuple(dim if isinstance(dim, int) else t + (dim == "t+1")
                     for dim in self.shapes[port])


def _fixed_dimension(token: str, constants: dict[str, int]) -> int:
    if re.fullmatch(r"[1-9][0-9]*", token):
        return int(token)
    if token in constants:
        return constants[token]
    product = re.fullmatch(rf"([1-9][0-9]*)\s*\*\s*({NAME})", token)
    if product and product[2] in constants:
        return int(product[1]) * constants[product[2]]
    raise ValueError(f"invalid dimension {token!r}; expected a positive integer or a bound dimension")


def _dimensions(text: str, constants: dict[str, int]) -> Shape:
    shape = []
    for token in text.split(","):
        dim = token.strip()
        if dim in {"t", "t+1"}:
            shape.append(dim)
        else:
            shape.append(_fixed_dimension(dim, constants))
    if len(shape) not in (1, 2):
        raise ValueError("the FP32 transport supports rank 1 or 2")
    if shape[-1] == "t":
        raise ValueError("the last dimension must be positive at t=0")
    return tuple(shape)


def _rule(text: str, line: int, parameters: set[str], ports: set[str]) -> Rule:
    parts = re.split(r"\s+emit\s+", text, maxsplit=1)
    if len(parts) != 2:
        raise ValueError("expected 'on ... emit ...'")
    bindings = {}
    seen_ports = set()
    remaining = parts[0]
    while True:
        match = BINDING.match(remaining)
        if not match:
            raise ValueError("expected an input binding port(t, name) at the current position")
        port, var = match.groups()
        if port not in ports:
            raise ValueError(f"unknown event port {port!r}")
        if port in seen_ports:
            raise ValueError(f"duplicate binding for port {port!r}")
        if var in bindings or var in parameters:
            raise ValueError(f"ambiguous argument name {var!r}")
        seen_ports.add(port)
        bindings[var] = port
        remaining = remaining[match.end():].strip()
        if not remaining:
            break
        if not remaining.startswith(","):
            raise ValueError("expected a comma between input bindings")
        remaining = remaining[1:].lstrip()

    emission = EMISSION.fullmatch(parts[1])
    if not emission:
        raise ValueError("expected output port(t, expr) or state(next(t), expr)")
    target, position, expr = emission.groups()
    if target not in ports:
        raise ValueError(f"unknown target port {target!r}")
    expression = EXPRESSION.fullmatch(expr)
    if not expression:
        raise ValueError(f"invalid expression {expr!r}")
    head, arguments = expression.groups()
    if arguments is None:
        op, names = "identity", [head]
    else:
        op, names = head, [arg.strip() for arg in arguments.split(",")]
    resolved = []
    for name in names:
        if name in bindings:
            resolved.append(bindings[name])
        elif name in parameters:
            resolved.append(name)
        else:
            raise ValueError(f"unbound argument {name!r}")
    return Rule(target, tuple(bindings.values()), tuple(resolved), op,
                int(position == "next(t)"), line, local_name=target)


def _successor(dim: Dimension) -> Dimension:
    if isinstance(dim, int):
        return dim + 1
    return "t+1" if dim == "t" else "t+2"


def _result_shape(op: str, args: tuple[Shape, ...]) -> Shape:
    ranks = {
        "linear": (1, 2), "append": (2, 1), "scaled_dot": (1, 2),
        "softmax": (1,), "weighted_sum": (1, 2), "silu": (1,),
        "rms_norm": (1, 1), "concat": (1, 1),
    }
    if op == "identity" and len(args) == 1:
        return args[0]
    if op in {"add", "mul"}:
        if len(args) == 2 and args[0] == args[1]:
            return args[0]
        raise ValueError(f"{op}: expected two arguments of the same shape, received {args}")
    if op not in ranks:
        raise ValueError(f"unknown operation {op!r}")
    if tuple(map(len, args)) != ranks[op]:
        raise ValueError(f"{op}: expected argument ranks {ranks[op]}, received {args}")
    first = args[0]
    if op in {"softmax", "silu"}:
        return first
    second = args[1]
    if op == "rms_norm" and first == second:
        return first
    if op == "concat" and isinstance(first[0], int) and isinstance(second[0], int):
        return (first[0] + second[0],)
    if op == "linear" and first[0] == second[1]:
        return (second[0],)
    if op == "append" and first[1] == second[0]:
        return (_successor(first[0]), first[1])
    if op == "scaled_dot" and first[0] == second[1]:
        return (second[0],)
    if op == "weighted_sum" and first[0] == second[0]:
        return (second[1],)
    raise ValueError(f"{op}: incompatible input shapes {args}")


@dataclass(frozen=True)
class Declaration:
    kind: str
    shape: Shape
    line: int
    instance_path: tuple[str, ...]


def _validate(declarations: dict[str, Declaration], rules: list[Rule], error) -> Program:
    """Check all event edges after wiring. Component boundaries carry no runtime work."""
    inputs = [p for p, decl in declarations.items() if decl.kind == "input"]
    outputs = tuple(p for p, decl in declarations.items() if decl.kind == "output")
    if len(inputs) != 1 or not outputs:
        line = declarations[inputs[1]].line if len(inputs) > 1 else 1
        raise error(line, (), "a program requires one input and at least one output")
    parameters = {p: d.shape for p, d in declarations.items() if d.kind == "param"}
    shapes = {p: d.shape for p, d in declarations.items() if d.kind != "param"}
    states = {p: (0, d.shape[1]) for p, d in declarations.items() if d.kind == "state"}

    producers = {}
    for rule in rules:
        try:
            if rule.target == inputs[0] or rule.target in producers:
                raise ValueError(f"multiple producers for {rule.target!r}")
            if bool(rule.advance) != (rule.target in states):
                raise ValueError("use next(t) exactly when writing a seeded state")
            args = tuple(declarations[arg].shape for arg in rule.args)
            actual = _result_shape(rule.op, args)
            expected = shapes[rule.target]
            if rule.advance:
                expected = tuple(_successor(d) if isinstance(d, str) else d for d in expected)
            if actual != expected:
                raise ValueError(f"{rule.target!r}: declared shape {expected}, expression produces {actual}")
        except ValueError as exc:
            raise error(rule.line, rule.instance_path, str(exc)) from exc
        producers[rule.target] = rule

    for name in shapes:
        if name != inputs[0] and name not in producers:
            decl = declarations[name]
            raise error(decl.line, decl.instance_path, f"port {name!r} has no producer")
    instant = {rule.target: rule.inputs for rule in rules if not rule.advance}
    try:
        tuple(TopologicalSorter(instant).static_order())
    except CycleError as exc:
        cycle = exc.args[1]
        rule = producers[cycle[0]]
        raise error(rule.line, rule.instance_path, "instantaneous cycle: " + " -> ".join(cycle)) from exc
    return Program(inputs[0], outputs, parameters, states, tuple(rules), shapes)


def parse(text: str, source: str = "<string>") -> Program:
    """Resolve declarations and expand instances, then validate the resulting flat IR."""
    from .components import expand

    return expand(text, source)
