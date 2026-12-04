import unittest
from pathlib import Path

from lisa.language import LanguageError, parse


EXAMPLE = Path(__file__).resolve().parents[1] / "examples" / "attention.lisa"


class LanguageTests(unittest.TestCase):
    def test_attention_contract(self):
        program = parse(EXAMPLE.read_text(encoding="utf-8"), str(EXAMPLE))
        self.assertEqual(program.input, "token")
        self.assertEqual(program.outputs, ("output",))
        self.assertEqual(program.states, {"keys": (0, 3), "values": (0, 2)})
        self.assertEqual(program.parameters["Wq"], (3, 8))
        self.assertEqual(program.shape("weights", 4), (5,))
        self.assertEqual(program.shape("prefix_k", 4), program.shape("keys", 5))
        rules = {rule.name: rule for rule in program.rules}
        self.assertEqual(rules["keys"].advance, 1)
        self.assertEqual(rules["keys"].op, "identity")
        self.assertEqual(rules["prefix_k"].inputs, ("k", "keys"))
        self.assertEqual(rules["prefix_k"].args, ("keys", "k"))
        self.assertEqual(rules["scores"].inputs, ("q", "prefix_k"))
        self.assertEqual(rules["output"].args, ("weights", "prefix_v"))

    def test_forward_declarations(self):
        program = parse("on x(t, val) emit out(t, val) # alias\noutput out: f32[3]\ninput x: f32[3]")
        self.assertEqual(program.rules[0].args, ("x",))

    def assert_invalid(self, program, line, message):
        with self.assertRaises(LanguageError) as error:
            parse(program, "invalid.lisa")
        self.assertEqual(error.exception.line, line)
        self.assertIn(f"invalid.lisa:{line}:", str(error.exception))
        self.assertIn(message, str(error.exception))

    def test_shape_and_binding_errors_have_source_locations(self):
        declarations = "input x: f32[3]\noutput y: f32[2]\nparam W: f32[2,3]\n"
        for rule, reason in [
            ("on x(t,a) emit y(t,a)", "declared shape"),
            ("on x(t,a) emit y(t,linear(W,a))", "expected argument ranks"),
            ("on x(t,a) emit y(t,linear(a,b))", "unbound argument"),
            ("on x(t,a) emit y(t,norm(a))", "unknown operation"),
            ("on other(t,a) emit y(t,linear(a,W))", "unknown event port"),
            ("on x(t,a) emit other(t,linear(a,W))", "unknown target port"),
            ("on x(t,W) emit y(t,linear(W,W))", "ambiguous argument"),
            ("on x(t,a), x(t,b) emit y(t,linear(a,W))", "duplicate binding"),
            ("on x(next(t),a) emit y(t,linear(a,W))", "current position"),
        ]:
            with self.subTest(rule=rule):
                self.assert_invalid(declarations + rule, 4, reason)

    def test_instantaneous_cycle(self):
        text = "input x:f32[3]\noutput y:f32[3]\nport z:f32[3]\non z(t, v) emit y(t, v)\non y(t, v) emit z(t, v)"
        with self.assertRaisesRegex(LanguageError, "instantaneous cycle") as error:
            parse(text)
        self.assertIn(error.exception.line, (4, 5))

    def test_producers_and_state_initialization(self):
        self.assert_invalid("input x:f32[3]\noutput z:f32[3]", 2, "no producer")
        simple = "input x:f32[3]\noutput z:f32[3]\non x(t,a) emit z(t,a)\n"
        self.assert_invalid(simple + "on x(t,b) emit z(t,b)", 4, "multiple producers")
        self.assert_invalid(simple + "state cache:f32[t,3]", 4, "empty")
        self.assert_invalid(simple + "state cache:f32[t,3] = empty", 4, "no producer")
        self.assert_invalid(simple + "param W:f32[t,3]", 4, "fixed")
        self.assert_invalid(simple.replace("emit z(t,a)", "emit z(next(t),a)"), 3, "seeded state")

    def test_symbolic_dimensions_checked_at_every_position(self):
        # A plain identity on the cache would leave its length at t instead of t+1.
        bad = EXAMPLE.read_text(encoding="utf-8").replace("append(cache, row)", "cache", 1)
        with self.assertRaisesRegex(LanguageError, "prefix_k.*declared shape"):
            parse(bad)

    def test_only_shapes_supported_by_the_worker_transport(self):
        for dims, reason in [("2,2,2", "rank"), ("t", "positive at t=0"), ("3,t", "positive at t=0")]:
            with self.subTest(dims=dims):
                self.assert_invalid(f"input x:f32[{dims}]\noutput y:f32[3]\non x(t,a) emit y(t,a)",
                                    1, reason)


if __name__ == "__main__":
    unittest.main()
