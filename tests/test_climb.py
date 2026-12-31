import re
import unittest

from tools.dk.platforms.gc_mwcc import climbcmd
from tools.dk.platforms.gc_mwcc.climbmoves import decl_moves, independent, order_moves, share_moves

HEAD = "int f(int n, float* v) "
BODY = """
    int total = 0;
    for (int i = 0; i < n; i++) {
        total += g(i);
    }
    use(total);
    int count = 0;
    for (int i = 0; i < n; i++) {
        count++;
    }
    return count;
"""


def texts(gen, head=HEAD, body=BODY):
    return dict((label, text) for label, text in gen(head, body))


class ShareTest(unittest.TestCase):
    def test_dead_local_is_reused(self):
        out = texts(share_moves)
        text = out["share total<count"]
        self.assertIn("    total = 0;\n    for (int i", text)
        self.assertIn("total++;", text)
        self.assertIn("return total;", text)
        self.assertNotIn("count", text)

    def test_loop_counters_become_one(self):
        text = texts(share_moves)["share i<i (first)"]
        self.assertTrue(text.lstrip("\n").startswith("    int i;\n"))
        self.assertEqual(text.count("for (i = 0;"), 2)

    def test_live_or_loop_carried_values_are_left_alone(self):
        live = "\n    int a = g(1);\n    int b = g(2);\n    use(a + b);\n"
        self.assertNotIn("share a<b", texts(share_moves, "void f() ", live))
        carried = "\n    int a = 0;\n    while (h()) {\n        use(a);\n        int b = g(2);\n        use(b);\n    }\n"
        self.assertNotIn("share a<b", texts(share_moves, "void f() ", carried))

    def test_an_address_or_another_type_blocks(self):
        taken = "\n    int a = 0;\n    g(&a);\n    int b = 1;\n    use(b);\n"
        self.assertNotIn("share a<b", texts(share_moves, "void f() ", taken))
        types = "\n    int a = 0;\n    use(a);\n    float b = 1.0f;\n    use(b);\n"
        self.assertNotIn("share a<b", texts(share_moves, "void f() ", types))

    def test_a_dead_parameter_is_a_variable_too(self):
        body = "\n    use(n);\n    int b = 1;\n    use(b);\n"
        self.assertIn("\n    n = 1;\n    use(n);", texts(share_moves, "void f(int n) ", body)["share n<b"])


class DeclTest(unittest.TestCase):
    def test_a_local_moves_to_the_top_and_keeps_its_assignment(self):
        text = texts(decl_moves)["decl count"]
        self.assertTrue(text.lstrip("\n").startswith("    int count;\n    int total = 0;\n"))
        self.assertIn("    count = 0;\n", text)

    def test_class_locals_stay(self):
        body = "\n    Vec3 p;\n    int a = 1;\n    use(p, a);\n"
        self.assertEqual(set(texts(decl_moves, "void f() ", body)), {"decl a"})


class OrderTest(unittest.TestCase):
    def test_independence(self):
        ok = [("    a = b;", "    c = d;"), ("    p.x = q.x;", "    p.y = q.y;"), ("    float a = s->m0;", "    float b = s->m4;"),
              ("    int a = 1;", "    int c = g(b);")]
        no = [("    a = b;", "    c = a;"), ("    a = b;", "    b = c;"), ("    g(a);", "    h(b);"),
              ("    p->x = 1;", "    a = q->x;"), ("    p->x = 1;", "    g(b);"), ("    p.x = 1;", "    q = p;"),
              ("    *p = 1;", "    a = q->x;"), ("    a = i++;", "    b = i;"), ("    a = g(&c);", "    b = c;"),
              ("    a = b = c;", "    d = b;"), ("    a = 1;", "    a = 2;"),
              ("    float a = s->m0;", "    g(b);"),
              ("    int a = 1;", "    g(b);")]      # a bare call stays where it is
        for a, b in ok:
            self.assertTrue(independent(a, b) and independent(b, a), (a, b))
        for a, b in no:
            self.assertFalse(independent(a, b) or independent(b, a), (a, b))

    def test_operands_swap_but_never_regroup(self):
        out = texts(order_moves, "void f() ", "\n    a = b * c;\n    d = e - f + g;\n    h = (i + j) * k;\n    l = m + n * o;\n")
        swaps = {k for k in out if k.startswith("swap")}
        self.assertEqual(swaps, {"swap b * c", "swap i + j", "swap (i + j) * k", "swap n * o"} & swaps)
        self.assertIn("swap b * c", swaps)
        self.assertIn("swap n * o", swaps)
        self.assertFalse(any("e - g" in t or "m + o" in t.replace("m + o * n", "") for t in out.values()))

    def test_statements_do_not_leave_their_block(self):
        body = "\n    a = b;\n    if (x) {\n        c = d;\n    }\n    e = f;\n"
        self.assertFalse([k for k in texts(order_moves, "void f() ", body) if k.startswith("line")])


class ClimbTest(unittest.TestCase):
    SRC = "int f__Fi(int n) {" + "\n    int a = 1;\n    int b = 2;\n    int c = 3;\n    return a + b + c;\n" + "}\n"

    def score_by(self, wanted):
        def evaluate(text, tag):
            order = re.findall(r"int (\w) = \d", text)
            return {"f__Fi": 100.0 if order == wanted else 50.0 + (order[:1] == wanted[:1]) * 10, "other": 90.0}
        return evaluate

    def test_it_reaches_an_order_two_moves_away(self):
        src = self.SRC.replace("f__Fi", "f")
        base = {"f__Fi": 50.0, "other": 90.0}
        best, moves, text, tried = climbcmd.climb(src, "f__Fi", base, self.score_by(["c", "b", "a"]), ["order"], 20)
        self.assertEqual(best, 100.0)
        self.assertTrue(moves and tried)
        self.assertLess(text.index("int c"), text.index("int a"))

    def test_a_candidate_that_hurts_another_function_is_refused(self):
        src = self.SRC.replace("f__Fi", "f")
        better = lambda text, tag: {"f__Fi": 99.0, "other": 89.0}
        best, moves, text, _ = climbcmd.climb(src, "f__Fi", {"f__Fi": 50.0, "other": 90.0}, better, ["order"], 20)
        self.assertEqual((best, moves, text), (50.0, [], src))


if __name__ == "__main__":
    unittest.main()
