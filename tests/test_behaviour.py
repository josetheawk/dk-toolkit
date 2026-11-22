import unittest

from tools.dk.core import cbody
from tools.dk.core.behaviour import flags
from tools.dk.platforms.gc_mwcc.judge import review


def fl(before: str, after: str, params=None):
    return flags(before, cbody.parse_body(before, before.index("{")), after,
                 cbody.parse_body(after, after.index("{")), params or {})


class BehaviourTest(unittest.TestCase):
    def test_dropped_condition_and_call(self):
        out = fl("{ if (n > 1) { g(n); } h(); }", "{ k(); h(); }")
        self.assertTrue(any("removes call(s) to g" in f for f in out))
        self.assertTrue(any("adds call(s) to k" in f for f in out))

    def test_read_moved_above_its_write(self):
        out = fl("{ S v; S w; int z; v.x = 1; w = v; z = 2; }", "{ S v; S w; int z; w = v; v.x = 1; z = 2; }")
        self.assertEqual(len(out), 1)
        self.assertIn("writes v", out[0])

    def test_call_moved_across_global_store(self):
        out = fl("{ gA = t; gB = 1; f(&q); }", "{ f(&q); gA = t; gB = 1; }")
        self.assertTrue(out and all("swap order" in f for f in out))

    def test_statement_moved_across_volatile_read(self):
        out = fl("{ int c = *(volatile int*)&gC; int* p = &gT[i]; }", "{ int* p = &gT[i]; int c = *(volatile int*)&gC; }")
        self.assertTrue(any("volatile" in f for f in out))

    def test_independent_locals_swap_cleanly(self):
        self.assertEqual(fl("{ int a, c, e; a = b[1]; c = d + 2; e = f(a, c); }", "{ int a, c, e; c = d + 2; a = b[1]; e = f(a, c); }", {"b": "int*", "d": "int"}), [])

    def test_value_constructor_is_not_a_call(self):
        src = "struct V { V(int); };\nvoid f(int a, int* p) { int s; V r = V(a); s = *p; }"
        dst = "struct V { V(int); };\nvoid f(int a, int* p) { int s; s = *p; V r = V(a); }"
        self.assertEqual(flags(src, cbody.parse_body(src, src.index("{", 20), cbody.type_names(src)), dst,
                               cbody.parse_body(dst, dst.index("{", 20), cbody.type_names(dst)), {"a": "int", "p": "int*"}), [])

    def test_local_pure_value_may_cross_a_call(self):
        self.assertEqual(fl("{ int i; g(); i = 0; }", "{ int i; i = 0; g(); }"), [])

    def test_review_marks_it_needs_judgment(self):
        before = "extern int gA; void g(int);\nvoid f(int t) {\n    gA = t;\n    g(t);\n}\n"
        after = "extern int gA; void g(int);\nvoid f(int t) {\n    g(t);\n    gA = t;\n}\n"
        cat, flags_ = review(before, after, "f")
        self.assertEqual(cat, "needs-judgment")
        self.assertTrue(any(f.startswith("behaviour:") for f in flags_))
        self.assertEqual(review(before, before.replace("gA = t;", "gA = t ;"), "f")[0], "clean")


if __name__ == "__main__":
    unittest.main()
