import unittest
from pathlib import Path
from textwrap import dedent

from lisa.kernel import Ref, Runtime
from lisa.language import LanguageError, parse


PAIR = """\
component Scale<D>
  input x: f32[D]
  param gain: f32[D]
  output y: f32[D]
  on x(t,a) emit y(t,mul(a,gain))
end
component Pair<V>
  input x: f32[V]
  param first: f32[V]
  param second: f32[V]
  port a: f32[V]
  port b: f32[V]
  output joined: f32[2*V]
  instance left = Scale<V>(x=x,gain=first) -> a
  instance right = Scale<V>(gain=second,x=x) -> b
  on a(t,u), b(t,v) emit joined(t,concat(u,v))
end
input token: f32[2]
param a: f32[2]
param b: f32[2]
output out: f32[4]
instance pair = Pair<2>(x=token,first=a,second=b) -> out
"""


class ComponentTests(unittest.TestCase):
    def test_nested_wiring_provenance_and_source_order(self):
        program = parse(PAIR)
        self.assertEqual(program, parse(PAIR))
        self.assertEqual(program.outputs, ("out",))
        self.assertEqual(program.parameters, {"a": (2,), "b": (2,)})
        self.assertEqual(program.shapes, {"token": (2,), "out": (4,), "pair.a": (2,), "pair.b": (2,)})
        self.assertEqual([
            (r.target, r.inputs, r.args, r.instance_path, r.component, r.local_name, r.line)
            for r in program.rules
        ], [
            ("pair.a", ("token",), ("token", "a"), ("pair", "left"), "Scale", "y", 5),
            ("pair.b", ("token",), ("token", "b"), ("pair", "right"), "Scale", "y", 5),
            ("out", ("pair.a", "pair.b"), ("pair.a", "pair.b"), ("pair",), "Pair", "joined", 16),
        ])

    def test_trace_both_completion_orders_and_no_call_dispatch(self):
        # Exact vector arithmetic for this trace, with the normal kernel selecting jobs.
        for order in [("pair.a", "pair.b"), ("pair.b", "pair.a")]:
            with self.subTest(order=order):
                rt = Runtime(parse(PAIR))
                data = {"token": (2, 3), "a": (1, 2), "b": (4, 1)}
                def ref(name):
                    return Ref(name, (len(data[name]),), "host")
                rt.start("r", {"a": ref("a"), "b": ref("b")}, {})
                rt.offer("r", 0, ref("token"))
                rt.end("r", 1)
                def ready():
                    return {a["rule"]: a for a in rt.observe()["ready"]}
                def launch(name, worker):
                    obs = rt.observe()
                    return rt.dispatch(obs["observation"], ready()[name]["activation"], worker)
                self.assertEqual(set(ready()), set(order))
                jobs = {p: launch(p, w) for p, w in zip(("pair.a", "pair.b"), ("w0", "w1"))}
                for p in order:
                    self.assertFalse(ready())
                    job = jobs[p]
                    self.assertEqual(job.op, "mul")
                    x, w = (data[arg.id] for arg in job.args)
                    data[p] = tuple(a * b for a, b in zip(x, w))
                    rt.complete(job.worker, Ref(p, (2,), job.worker), activation=job.activation)
                self.assertEqual(set(ready()), {"out"})
                job = launch("out", "w0")
                self.assertEqual(job.op, "concat")
                left, right = (data[arg.id] for arg in job.args)
                self.assertEqual(left + right, (2, 6, 8, 3))
                rt.complete("w0", Ref("out", (4,), "w0"), activation=job.activation)
                self.assertEqual(rt.observe()["runs"]["r"]["status"], "done")
                self.assertEqual(sum(event["event"] == "dispatch" for event in rt.journal), 3)

    def test_component_version_matches_complete_flat_attention(self):
        text = (Path(__file__).resolve().parents[1] / "examples/attention.lisa").read_text()
        top = "\n".join(line for line in text.splitlines() if line.startswith(("input", "output", "param")))
        source = ("component Head\n" + text + "\nend\n" + top
                  + "\ninstance h = Head(token=token,Wq=Wq,Wk=Wk,Wv=Wv) -> output")
        flat, component = parse(text), parse(source)
        self.assertEqual(component.states, {"h.keys": (0, 3), "h.values": (0, 2)})
        def q(name):
            return name if name in {"token", "output", *flat.parameters} else f"h.{name}"
        self.assertEqual({q(n): s for n, s in flat.shapes.items()}, component.shapes)
        self.assertEqual(len(flat.rules), len(component.rules))
        for direct, expanded in zip(flat.rules, component.rules):
            self.assertEqual((direct.instance_path, direct.component, direct.local_name),
                             ((), "", direct.name))
            self.assertEqual((q(direct.target), tuple(map(q, direct.inputs)), tuple(map(q, direct.args)),
                              direct.op, direct.advance, direct.line + 1), (
                                  expanded.target, expanded.inputs, expanded.args,
                                  expanded.op, expanded.advance, expanded.line))
        twins = source + "\noutput other: f32[2]\ninstance g = Head(token=token,Wq=Wq,Wk=Wk,Wv=Wv) -> other"
        self.assertEqual(set(parse(twins).states), {"h.keys", "h.values", "g.keys", "g.values"})

    def test_rejects_bad_wiring_with_source_and_instance_stack(self):
        for old, new, line, stack, reason in [
            ("gain=first", "gain=x", 14, ("pair", "left"), "expects param"),
            ("x=x,gain=first", "x=first,gain=first", 14, ("pair", "left"), "expects input"),
            ("gain=first", "wrong=first", 14, ("pair", "left"), "expected bindings"),
            ("gain=first", "gain=missing", 14, ("pair", "left"), "unknown binding"),
            ("Scale<V>", "Scale<2*V>", 14, ("pair", "left"), "expects shape"),
            ("Scale<V>", "Scale<K>", 14, ("pair", "left"), "invalid dimension"),
            ("Scale<V>", "Scale<V,V>", 14, ("pair", "left"), "dimension arguments"),
            ("Scale<V>", "Missing<V>", 14, ("pair", "left"), "unknown component"),
            ("2*V", "3*V", 22, ("pair",), "expects shape"),
            ("mul(a,gain)", "concat(a,gain)", 5, ("pair", "left"), "declared shape"),
            ("mul(a,gain)", "mul(a,first)", 5, ("pair", "left"), "unbound argument"),
            ("emit y(t,", "emit x(t,", 5, ("pair", "left"), "multiple producers"),
            ("on x(t,a) emit y(t,mul(a,gain))", "# missing", 4, ("pair", "left"), "no producer"),
            (" -> b", " -> a", 5, ("pair", "right"), "multiple producers"),
        ]:
            with self.subTest(new=new), self.assertRaises(LanguageError) as caught:
                parse(PAIR.replace(old, new), "pair.lisa")
            error = caught.exception
            self.assertEqual(error.line, line)
            self.assertEqual(error.instance_path, stack)
            self.assertIn(f"pair.lisa:{line}:", str(error))
            self.assertIn(reason, str(error))

    def test_component_scope_and_definition_errors(self):
        for old, new, reason in [
            ("left = Scale", "a = Scale", "already declared"),
            ("right = Scale", "left = Scale", "duplicate instance"),
            ("<D>", "<D,D>", "formal dimensions"),
            ("<D>", "<t>", "formal dimensions"),
            ("  param first:", "  input first:", "one input and one output"),
            ("x=x,gain=first", "x=x,x=first", "duplicate instance binding"),
            (" -> a", " -> x", "previously declared port or output"),
            (" -> a", " -> gain", "unknown binding"),
            ("x=token", "x=pair.a", "invalid or duplicate instance binding"),
            ("port a: f32[V]", "# removed", "unknown binding"),
        ]:
            with self.subTest(new=new), self.assertRaises(LanguageError) as caught:
                parse(PAIR.replace(old, new))
            self.assertIn(reason, str(caught.exception))
        moved = PAIR.replace("  port a: f32[V]\n", "").replace("  instance right", "  port a: f32[V]\n  instance right")
        with self.assertRaisesRegex(LanguageError, "previously declared"):
            parse(moved)

    def test_causality_and_definition_cycles(self):
        with self.assertRaisesRegex(LanguageError, "instantaneous cycle") as caught:
            parse(PAIR.replace("Scale<V>(x=x,gain=first)", "Scale<V>(x=a,gain=first)"))
        self.assertEqual(caught.exception.instance_path, ("pair", "left"))
        recursive = dedent("""\
            component A
              input x: f32[2]
              output y: f32[2]
              instance b = B(x=x) -> y
            end
            component B
              input x: f32[2]
              output y: f32[2]
              instance a = A(x=x) -> y
            end
            input x: f32[2]
            output y: f32[2]
            """)
        for main in ("instance outer = A(x=x) -> y", "on x(t,v) emit y(t,v)"):
            with self.subTest(main=main), self.assertRaisesRegex(LanguageError, "A -> B -> A"):
                parse(recursive + main)

    def test_uninstantiated_definitions_resolve_names(self):
        complete = PAIR[:PAIR.index("input token:")] + "input x:f32[1]\noutput y:f32[1]\non x(t,a) emit y(t,a)"
        for old, new, reason in [
            ("f32[2*V]", "f32[2*K]", "invalid dimension"),
            ("Scale<V>", "Scale<K>", "invalid dimension"),
            ("gain=second", "gain=outer", "unknown binding"),
            ("mul(a,gain)", "mul(a,outer)", "unbound argument"),
        ]:
            with self.subTest(new=new), self.assertRaisesRegex(LanguageError, reason):
                parse(complete.replace(old, new))

    def test_new_operation_signatures(self):
        for op, args, shape, output, valid in [
            ("silu", "v", "3", "3", True), ("silu", "v", "2,3", "2,3", False),
            ("rms_norm", "v,W", "3", "3", True), ("rms_norm", "v,W", "2", "2", False),
            ("add", "v,v", "t,3", "t,3", True), ("add", "v,W", "2,3", "2,3", False),
            ("mul", "v,v", "2,3", "2,3", True), ("mul", "v,W", "2", "2", False),
            ("concat", "v,W", "2", "5", True), ("concat", "v,W", "t+1", "5", False),
        ]:
            src = (f"input x:f32[{shape}]\nparam W:f32[3]\noutput y:f32[{output}]\n"
                   f"on x(t,v) emit y(t,{op}({args}))")
            with self.subTest(op=op, shape=shape):
                if valid:
                    self.assertEqual(parse(src).rules[0].op, op)
                else:
                    with self.assertRaises(LanguageError):
                        parse(src)
