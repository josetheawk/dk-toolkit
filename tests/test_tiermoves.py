"""tiermoves: shape moves that move a value between the temporary and named-local colouring tiers."""

import unittest

from tools.dk.core import cbody
from tools.dk.platforms.gc_mwcc import tiermoves
from tools.dk.platforms.gc_mwcc.rewrites import Site

FIND = """struct E { int k; int v; };
static inline E* Find(E* t, int n, int key) {
    int i;
    for (i = 0; i < n; i++) {
        if (t[i].k == key) {
            return &t[i];
        }
    }
    return 0;
}
static inline int Clamp(int a, int lo) {
    if (a < lo) {
        return lo;
    }
    return a;
}
static inline int Max(int a, int b) {
    return a > b ? a : b;
}
"""


def site(body: str, head: str = "int f(E* t, int n, int key, int* p)", pre: str = FIND, cplusplus: bool = True) -> Site:
    src = pre + head + " {\n" + body + "}\n"
    return Site(src, cbody.parse_body(src, src.index("{", len(pre))), None, cplusplus)


def run(gen, body: str, **kw) -> list[str]:
    s = site(body, **kw)
    out = []
    for _label, edits in gen(s):
        new = cbody.apply_edits(s.src, edits)
        out.append(" ".join(new[new.index("{", len(kw.get("pre", FIND))) + 1:].split()))
    return out


class InlineExpandTest(unittest.TestCase):
    def test_search_loop_return_becomes_break(self):
        got = run(tiermoves.r_inline_expand, "    E* e;\n    e = Find(t, n, key);\n    return e != 0;\n")
        want = ("E* e; { int i; e = 0; for (i = 0; i < n; i++) { if (t[i].k == key) { e = &t[i]; break; } } } "
                "return e != 0; }")
        self.assertIn(want, got)

    def test_arguments_that_are_not_plain_are_declared(self):
        got = run(tiermoves.r_inline_expand, "    E* e = Find(t, n, *p);\n    return e->v;\n")
        self.assertIn("E* e; { int key = *p; int i; e = 0; for (i = 0; i < n; i++) { if (t[i].k == key) "
                      "{ e = &t[i]; break; } } } return e->v; }", got)

    def test_argument_a_helper_name_would_capture_is_refused(self):
        self.assertEqual(run(tiermoves.r_inline_expand, "    E* e = Find(t, n + 1, key);\n    return e->v;\n"), [])

    def test_guard_clause_becomes_else(self):
        got = run(tiermoves.r_inline_expand, "    int r;\n    r = Clamp(n, key);\n    return r;\n")
        self.assertIn("int r; { if (n < key) { r = key; } else { r = n; } } return r; }", got)

    def test_return_call_keeps_returns(self):
        got = run(tiermoves.r_inline_expand, "    return Clamp(n, key);\n")
        self.assertIn("{ if (n < key) { return key; } return n; } }", got)

    def test_call_inside_a_condition_written_out_before_it(self):
        got = run(tiermoves.r_inline_expand, "    if (Clamp(n, key) > 3) {\n        return 1;\n    }\n    return 0;\n")
        self.assertIn("int clampResult; { if (n < key) { clampResult = key; } else { clampResult = n; } } "
                      "if (clampResult > 3) { return 1; } return 0; }", got)
        self.assertEqual(run(tiermoves.r_inline_expand, "    if (g() && Clamp(n, key)) {\n        return 1;\n    }\n    return 0;\n"), [])

    def test_caller_local_named_like_a_helper_global_is_refused(self):
        pre = "extern int g;\nstatic inline int G(int a) {\n    return a + g;\n}\n"
        self.assertEqual(run(tiermoves.r_inline_expand, "    int g = 1;\n    int r = G(g);\n    return r;\n",
                             head="int f(int a)", pre=pre), [])


class InlineFoldTest(unittest.TestCase):
    def test_hand_copy_folded_into_the_call(self):
        got = run(tiermoves.r_inline_fold, "    int r = n > key ? n : key;\n    return r;\n")
        self.assertIn("int r = Max(n, key); return r; }", got)

    def test_mismatched_repeat_is_not_folded(self):
        self.assertEqual(run(tiermoves.r_inline_fold, "    int r = n > key ? key : n;\n    return r;\n"), [])


class EarlyReturnTest(unittest.TestCase):
    BODY = ("    int r = 0;\n    if (n != 0) {\n        E* e = Find(t, n, key);\n        if (e != 0) {\n"
            "            r = e->v;\n        }\n    }\n    return r;\n")

    def test_result_local_returned_at_once(self):
        got = run(tiermoves.r_early_return, self.BODY)
        self.assertIn("if (n != 0) { E* e = Find(t, n, key); if (e != 0) { return e->v; } } return 0; }", got)

    def test_not_when_the_local_is_read_or_assigned_mid_path(self):
        body = "    int r = 0;\n    if (n) {\n        r = 1;\n        *p = r;\n    }\n    return r;\n"
        self.assertEqual([g for g in run(tiermoves.r_early_return, body) if "returned at once" in g], [])

    def test_tail_returns_gathered(self):
        got = run(tiermoves.r_early_return, "    if (n) {\n        return key;\n    }\n    return 0;\n")
        self.assertIn("int result = 0; if (n) { result = key; } return result; }", got)


class NameRepeatTest(unittest.TestCase):
    def test_address_named_once(self):
        got = run(tiermoves.r_name_repeat, "    g(&t->v, 1);\n    g(&t->v, 2);\n    return 0;\n")
        self.assertIn("__typeof__(&t->v) t0 = &t->v; g(t0, 1); g(t0, 2); return 0; }", got)

    def test_not_when_the_base_changes_between(self):
        self.assertEqual(run(tiermoves.r_name_repeat, "    g(&t->v, 1);\n    t = h();\n    g(&t->v, 2);\n    return 0;\n"), [])

    def test_repeated_load_named_but_never_a_written_one(self):
        got = run(tiermoves.r_name_repeat, "    g(t->v, 1);\n    g(t->v, 2);\n    return 0;\n")
        self.assertIn("__typeof__(t->v) t0 = t->v; g(t0, 1); g(t0, 2); return 0; }", got)
        self.assertEqual(run(tiermoves.r_name_repeat, "    g(t->v, 1);\n    t->v = 3;\n    g(t->v, 2);\n    return 0;\n"), [])

    def test_frame_addresses_are_not_named(self):
        self.assertEqual(run(tiermoves.r_name_repeat, "    int x;\n    g(&x, 1);\n    g(&x, 2);\n    return 0;\n"), [])


class CandidatesTest(unittest.TestCase):
    def test_rule_lines_first_and_registered(self):
        s = site("    int r = 0;\n    r = Clamp(n, key);\n    g(&t->v, 1);\n    g(&t->v, 2);\n    return r;\n")
        line = cbody.line_of(s.src, s.src.index("g(&t->v, 2)"))
        got = tiermoves.candidates(s, {line})
        self.assertTrue(got)
        self.assertEqual(got[0][0], "tier:name-repeat")
        from tools.dk.platforms.gc_mwcc.rewrites import BY_NAME
        self.assertIn("tier-shape", BY_NAME)


if __name__ == "__main__":
    unittest.main()
