"""Lexically scoped component templates and direct wiring into the flat event IR."""

from dataclasses import dataclass, field, replace
import re

from .language import (DECLARATION, NAME, Declaration, LanguageError, _dimensions,
                       _fixed_dimension, _rule, _validate)


HEADER = re.compile(rf"component\s+({NAME})(?:\s*<([^<>]+)>)?")
INSTANCE = re.compile(rf"instance\s+({NAME})\s*=\s*({NAME})(?:\s*<([^<>]+)>)?"
                      rf"\s*\(([^()]*)\)\s*->\s*({NAME})")


@dataclass(frozen=True)
class Instance:
    name: str
    component: str
    dimensions: tuple[str, ...]
    bindings: dict[str, str]
    target: str
    line: int


@dataclass(frozen=True)
class DeclSource:
    kind: str
    dimensions: str
    seed: str | None
    line: int


@dataclass
class Body:
    name: str = ""
    dimensions: tuple[str, ...] = ()
    line: int = 1
    declarations: dict[str, DeclSource] = field(default_factory=dict)
    instance_names: set[str] = field(default_factory=set)
    actions: list[Instance | tuple[int, str]] = field(default_factory=list)

    def declare(self, name, line, source):
        if name in self.declarations:
            previous = self.declarations[name].line
            raise LanguageError(source, line, f"{name!r} already declared on line {previous}")
        if name in self.instance_names:
            raise LanguageError(source, line, f"duplicate instance or declaration {name!r}")


def _items(text):
    return tuple(s.strip() for s in text.split(",")) if text else ()


def _read(text, source):
    root = body = Body()
    components = {}
    for line, raw in enumerate(text.splitlines(), 1):
        statement = raw.partition("#")[0].strip()
        if not statement:
            continue
        if match := HEADER.fullmatch(statement):
            name, dims = match.groups()
            if body is not root or name in components:
                raise LanguageError(source, line, f"nested or duplicate component {name!r}")
            formals = _items(dims)
            if (any(not re.fullmatch(NAME, d) or d == "t" for d in formals)
                    or len(set(formals)) != len(formals)):
                raise LanguageError(source, line, f"invalid formal dimensions {formals}")
            body = components[name] = Body(name, formals, line)
        elif statement == "end":
            if body is root:
                raise LanguageError(source, line, "unexpected 'end' outside a component")
            body = root
        elif match := DECLARATION.fullmatch(statement):
            kind, name, dims, seed = match.groups()
            body.declare(name, line, source)
            body.declarations[name] = DeclSource(kind, dims, seed, line)
        elif match := INSTANCE.fullmatch(statement):
            name, component, dims, connections, target = match.groups()
            body.declare(name, line, source)
            body.instance_names.add(name)
            bindings = {}
            for item in _items(connections):
                pair = re.fullmatch(rf"({NAME})\s*=\s*({NAME})", item)
                if not pair or pair[1] in bindings:
                    raise LanguageError(source, line, f"invalid or duplicate instance binding {item!r}")
                bindings[pair[1]] = pair[2]
            body.actions.append(Instance(name, component, _items(dims), bindings, target, line))
        elif re.match(r"on\s", statement):
            body.actions.append((line, statement[2:].lstrip()))
        else:
            raise LanguageError(source, line, "expected a typed declaration, component, instance or 'on ... emit ...'")
    if body is not root:
        raise LanguageError(source, body.line, f"missing 'end' for component {body.name!r}")
    return root, components


class Compiler:
    def __init__(self, source, components):
        self.source = source
        self.components = components
        self.declarations = {}
        self.rules = []
        self.local_rules = {}
        self.local_connections = {}
        self.calls = {(): ()}

    def error(self, line, path, message):
        return LanguageError(self.source, line, message, path, self.calls[path])

    def check_definitions(self, root):
        # Check the whole definition graph, including unreachable recursion.
        checked = set()

        def visit(body, active, path):
            if body.name in checked:
                return
            parameters = {n for n, d in body.declarations.items() if d.kind == "param"}
            ports = body.declarations.keys() - parameters
            if body.name:
                kinds = [decl.kind for decl in body.declarations.values()]
                if kinds.count("input") != 1 or kinds.count("output") != 1:
                    raise self.error(body.line, path, "a component requires one input and one output")
            # Check names, rank, time dimensions and seed syntax even in an unused
            # template. Equality of concrete extents is checked on specialization.
            known = dict.fromkeys(body.dimensions, 1)
            self.specialize(body, known, path)
            for call in body.actions:
                if not isinstance(call, Instance):
                    line, statement = call
                    try:
                        self.local_rules[line] = _rule(statement, line, parameters, ports)
                    except ValueError as exc:
                        raise self.error(line, path, str(exc)) from exc
                    continue
                child = path + (call.name,)
                self.calls[child] = self.calls[path] + (call.line,)
                if call.component not in self.components:
                    raise self.error(call.line, child, f"unknown component {call.component!r}")
                if call.component in active:
                    chain = " -> ".join((*active, call.component))
                    raise self.error(call.line, child, f"recursive component cycle: {chain}")
                visit(self.components[call.component], (*active, call.component), child)
                self.local_connections[call.line] = self.connections(call, body.declarations, child)
                try:
                    for argument in call.dimensions:
                        _fixed_dimension(argument, known)
                except ValueError as exc:
                    raise self.error(call.line, child, str(exc)) from exc
            checked.add(body.name)

        visit(root, (), ())
        for component in self.components.values():
            if component.name not in checked:
                visit(component, (component.name,), ())

    def specialize(self, body, constants, path):
        declarations = {}
        for name, raw in body.declarations.items():
            try:
                shape = _dimensions(raw.dimensions, constants)
                if raw.kind == "state":
                    if not raw.seed or len(shape) != 2 or shape[0] != "t" or not isinstance(shape[1], int):
                        raise ValueError("state requires f32[t,D] = empty for a fixed D")
                elif raw.seed:
                    raise ValueError("only a state can have an empty seed")
                if raw.kind == "param" and not all(isinstance(d, int) for d in shape):
                    raise ValueError("parameter dimensions must be fixed")
            except ValueError as exc:
                raise self.error(raw.line, path, str(exc)) from exc
            declarations[name] = Declaration(raw.kind, shape, raw.line, path)
        return declarations

    def connections(self, call, scope, child):
        body = self.components[call.component]
        if len(call.dimensions) != len(body.dimensions):
            raise self.error(call.line, child, f"{body.name} expects {len(body.dimensions)} dimension arguments")
        inner = body.declarations
        required = {n for n, d in inner.items() if d.kind in {"input", "param"}}
        output = next(n for n, d in inner.items() if d.kind == "output")
        if required != call.bindings.keys():
            raise self.error(call.line, child, f"expected bindings {sorted(required)}, got {sorted(call.bindings)}")
        connections = {**call.bindings, output: call.target}
        for formal, actual in connections.items():
            expected = inner[formal]
            actual_decl = scope.get(actual)
            if actual_decl is None:
                raise self.error(call.line, child, f"unknown binding {actual!r} for {formal!r}")
            if formal == output:
                if actual_decl.kind not in {"port", "output"} or actual_decl.line > call.line:
                    raise self.error(call.line, child, f"target {actual!r} must be a previously declared port or output")
            elif (expected.kind == "param") != (actual_decl.kind == "param"):
                raise self.error(call.line, child, f"binding {formal!r} expects {expected.kind}, got {actual_decl.kind}")
        return connections

    def wire(self, call, constants, scope, names, path):
        child = path + (call.name,)
        self.calls[child] = self.calls[path] + (call.line,)
        body = self.components[call.component]
        dimensions = dict(zip(body.dimensions, (_fixed_dimension(d, constants) for d in call.dimensions)))
        inner = self.specialize(body, dimensions, child)
        links = {}
        for formal, actual in self.local_connections[call.line].items():
            expected, supplied = inner[formal].shape, scope[actual].shape
            if expected != supplied:
                raise self.error(call.line, child, f"{formal!r} expects shape {expected}, {actual!r} has {supplied}")
            links[formal] = names[actual]
        self.lower(body, dimensions, inner, links, child)

    def lower(self, body, constants, scope, links, path):
        names = dict(links)
        for name, declaration in scope.items():
            if name not in links:
                qualified = ".".join((*path, name))
                self.declarations[qualified] = declaration
                names[name] = qualified
        driven = set()
        for action in body.actions:
            if isinstance(action, Instance):
                self.wire(action, constants, scope, names, path)
                target = action.target
            else:
                line, _ = action
                local = self.local_rules[line]
                target = local.target
                if path and scope[target].kind == "input":
                    raise self.error(line, path, f"multiple producers for component input {target!r}")
                self.rules.append(replace(local, target=names[target],
                                          inputs=tuple(names[n] for n in local.inputs),
                                          args=tuple(names[n] for n in local.args),
                                          instance_path=path, component=body.name))
            driven.add(target)
        # The public output belongs to the caller in the IR. An unrelated
        # rule in that caller cannot satisfy the component's own obligation.
        if path:
            for name, decl in scope.items():
                if decl.kind == "output" and name not in driven:
                    raise self.error(decl.line, path, f"component output {name!r} has no producer")


def expand(text: str, source: str):
    root, components = _read(text, source)
    compiler = Compiler(source, components)
    compiler.check_definitions(root)
    scope = compiler.specialize(root, {}, ())
    compiler.lower(root, {}, scope, {}, ())
    return _validate(compiler.declarations, compiler.rules, compiler.error)
