"""tiercompute: the rewrites the solver's flipped rules imply (synthetic fixtures, no compiler)."""

import unittest

from tools.dk.core import cbody
from tools.dk.platforms.gc_mwcc import tiercompute as tc
from tools.dk.platforms.gc_mwcc.rewrites import Site

PRE = """struct Ent { int k; int b; int v; };
struct Tab { int cnt; Ent e[1]; };
struct GA { int mC; int m18; };
struct GB { int m0; int mB; };
static inline Ent* FindOwn(GA* a, GB* b, int key) {
    Tab* kt = (Tab*)((char*)a + a->m18);
    int cnt = kt->cnt;
    Ent* t = kt->e;
    int bk = b->m0;
    int i;
    for (i = 0; i < cnt; i++) {
        if (key == t[i].k && bk == t[i].b) {
            return &t[i];
        }
    }
    return 0;
}
"""
FN = """int getkern(GA* a, GB* b, int key) {
    int r = 0;
    int n = b->mB;
    if (n != 0) {
        Ent* found = FindOwn(a, b, key);
        if (found != 0) {
            r = found->v;
        }
    }
    return r;
}
"""


def site(src: str) -> Site:
    fs = cbody.functions(src)
    return Site(src, cbody.parse_body(src, fs[-1].open, cbody.type_names(src)), None, True)


def rules(*pairs):
    """RuleViews of (a, b) value dicts."""
    from tools.dk.platforms.gc_mwcc.regdirect import RuleView
    return [RuleView("gpr", a, b, "cross-tier", set()) for a, b in pairs]


def run(src: str, tg: tc.Targets, name: str):
    s = site(src)
    return [(label, new) for kind, label, new in tc.candidates(s, tg) if kind == f"compute:{name}"]


def flat(text: str) -> str:
    return " ".join(text.split())


class TargetsTest(unittest.TestCase):
    def test_helper_names_and_roles_come_from_the_rule_origins(self):
        r = rules(({"kind": "local", "name": "r", "line": 3},
                   {"kind": "fe-temp", "name": "@9", "origin": {"phase": "front", "inline": "FindOwn", "role": "local", "line": 3}}))
        t = tc.targets(PRE + FN, r)
        self.assertEqual(t.helpers, {"FindOwn": {"local"}})
        self.assertIn("r", t.names)
        self.assertFalse(t.deferred)

    def test_callees_on_the_rules_lines(self):
        src = "extern int g(int);\nint f(int x) {\n    int y = g(x);\n    return y;\n}\n"
        r = rules(({"kind": "temp", "origin": {"phase": "cse0", "line": 3, "first_line": 3}}, {"kind": "local", "name": "y", "line": 3}))
        self.assertEqual(tc.targets(src, r).callees, ["g"])

    def test_degree_model_deferral_switches_partition_moves_off(self):
        an = {"classes": {"gpr": {"degree": {"deferred": [{"index": 3}]}}}}
        t = tc.targets("int f() { return 0; }\n", [], an)
        self.assertTrue(t.deferred)
        t.helpers["FindOwn"] = {"local"}
        self.assertEqual(tc.candidates(site(PRE + FN), t), [])
        t.deferred = False
        self.assertTrue(tc.candidates(site(PRE + FN), t))


class LiftLocalTest(unittest.TestCase):
    def tg(self):
        t = tc.Targets()
        t.helpers = {"FindOwn": {"local"}}
        return t

    def test_table_pointer_becomes_a_named_caller_local_passed_in(self):
        got = {label: flat(new) for label, new in run(PRE + FN, self.tg(), "lift-local")}
        new = got["lift kt, t of FindOwn to the caller"]
        self.assertIn("static inline Ent* FindOwn(GA* a, GB* b, int key, Tab* kt, Ent* t) { int cnt = kt->cnt; int bk", new)
        self.assertIn("Tab* kt = (Tab*)((char*)a + a->m18); Ent* t = kt->e; Ent* found = FindOwn(a, b, key, kt, t);", new)

    def test_only_closed_initializers_lift(self):
        # `i` has no initializer: never a candidate; `t` needs `kt`, so it lifts with it
        labels = [label for label, _ in run(PRE + FN, self.tg(), "lift-local")]
        self.assertFalse(any(label.startswith("lift i ") for label in labels))
        self.assertNotIn("lift t of FindOwn to the caller", labels)

    def test_helper_called_elsewhere_is_left_alone(self):
        other = "int other(GA* a, GB* b) {\n    return FindOwn(a, b, 1) != 0;\n}\n"
        self.assertEqual(run(PRE + other + FN, self.tg(), "lift-local"), [])

    def test_caller_name_clash_gets_a_fresh_name(self):
        fn = FN.replace("int r = 0;", "int r = 0;\n    int kt = 0;")
        new = flat(dict(run(PRE + fn, self.tg(), "lift-local"))["lift kt of FindOwn to the caller"])
        self.assertIn("Tab* kt0 = (Tab*)((char*)a + a->m18); Ent* found = FindOwn(a, b, key, kt0);", new)

    def test_every_candidate_still_parses(self):
        for _label, new in run(PRE + FN, self.tg(), "lift-local"):
            cbody.parse_body(new, cbody.functions(new)[-1].open, cbody.type_names(new))


class NameArgTest(unittest.TestCase):
    def test_computed_argument_named(self):
        src = "static inline int Max(int a, int b) {\n    return a > b ? a : b;\n}\nint f(int x, int y) {\n    int r = Max(x + 1, y);\n    return r;\n}\n"
        t = tc.Targets()
        t.helpers = {"Max": {"arg"}}
        got = run(src, t, "name-arg")
        self.assertEqual(len(got), 1)
        self.assertIn("__typeof__(x + 1) a0 = x + 1;", got[0][1])
        self.assertIn("Max(a0, y)", got[0][1])


class RetypeProtoTest(unittest.TestCase):
    SRC = "extern \"C\" void* alloc(int heap, unsigned long size, int tag);\nint f(int n) {\n    void* p = alloc(0, n, 3);\n    return p != 0;\n}\n"

    def test_each_int_like_parameter_takes_the_other_types(self):
        t = tc.Targets()
        t.callees = ["alloc"]
        labels = [label for label, _ in run(self.SRC, t, "retype-proto")]
        self.assertIn("alloc: parameter 2 as int", labels)
        self.assertIn("alloc: parameter 1 as unsigned long", labels)
        self.assertNotIn("alloc: parameter 2 as unsigned long", labels)       # already that type
        self.assertFalse(any("parameter 3" in label and "void" in label for label in labels))

    def test_prototype_and_definition_change_together(self):
        src = "extern int h(unsigned long a);\nint h(unsigned long a) {\n    return 1;\n}\nint f(int n) {\n    return h(n);\n}\n"
        t = tc.Targets()
        t.callees = ["h"]
        new = dict(run(src, t, "retype-proto"))["h: parameter 1 as int"]
        self.assertIn("extern int h(int a);", new)
        self.assertIn("int h(int a) {", new)


class ReuseParamTest(unittest.TestCase):
    def test_dead_parameter_replaces_the_local(self):
        src = "extern int g(int);\nint f(int p, int q) {\n    int l = g(p);\n    return l + q;\n}\n"
        t = tc.Targets()
        t.names = {"l"}
        got = run(src, t, "reuse-param")
        self.assertEqual(len(got), 1)
        self.assertIn("p = g(p);", got[0][1])
        self.assertIn("return p + q;", got[0][1])
        self.assertNotIn("int l", got[0][1])

    def test_live_parameter_is_kept(self):
        src = "extern int g(int);\nint f(int p, int q) {\n    int l = g(p);\n    return l + p;\n}\n"
        t = tc.Targets()
        t.names = {"l"}
        self.assertEqual(run(src, t, "reuse-param"), [])

    def test_address_taken_parameter_is_kept(self):
        src = "extern int g(int*);\nint f(int p) {\n    int l = g(&p);\n    return l;\n}\n"
        t = tc.Targets()
        t.names = {"l"}
        self.assertEqual(run(src, t, "reuse-param"), [])


class DupHelperTest(unittest.TestCase):
    def test_helper_equal_to_an_earlier_function_becomes_a_call_of_it(self):
        src = ("int twice(int v) {\n    return v + v;\n}\n"
               "static inline int dbl(int a) {\n    return a + a;\n}\n"
               "int f(int x) {\n    return dbl(x);\n}\n")
        t = tc.Targets()
        t.helpers = {"dbl": {"local"}}
        got = run(src, t, "dup-helper")
        self.assertEqual(len(got), 1)
        self.assertIn("return twice(x);", got[0][1])

    def test_different_body_is_not_a_duplicate(self):
        src = ("int twice(int v) {\n    return v + v;\n}\n"
               "static inline int dbl(int a) {\n    return a * 2;\n}\n"
               "int f(int x) {\n    return dbl(x);\n}\n")
        t = tc.Targets()
        t.helpers = {"dbl": {"local"}}
        self.assertEqual(run(src, t, "dup-helper"), [])


class DealTest(unittest.TestCase):
    def test_no_targets_no_candidates(self):
        self.assertEqual(tc.candidates(site(PRE + FN), tc.Targets()), [])

    def test_generators_are_dealt_in_turn_and_candidates_are_distinct(self):
        t = tc.Targets()
        t.helpers = {"FindOwn": {"local"}}
        t.names = {"r"}
        out = tc.candidates(site(PRE + FN), t)
        self.assertEqual(len({new for _k, _l, new in out}), len(out))
        self.assertTrue(all(new != PRE + FN for _k, _l, new in out))


if __name__ == "__main__":
    unittest.main()
