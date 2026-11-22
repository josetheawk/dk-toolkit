import unittest
from types import SimpleNamespace

from tests.test_shaperules import has, outs
from tools.dk.platforms.gc_mwcc import declorder
from tools.dk.platforms.gc_mwcc.regwrite import edit_size, rule_names


class DeclOrderTest(unittest.TestCase):
    BODY = "    int index, node;\n    T* path = g(a);\n    index = h(path);\n    node = path->m[b];\n    use(index, node);\n"

    def test_list_split_and_pointer_moved_with_initializer_in_place(self):
        got = outs("decl-layout", self.BODY)
        # anchored early: path keeps its initializer, index declared right after it, before its first use
        self.assertTrue(has(got, "int node; T* path = g(a); int index; index = h(path); node = path->m[b]; use(index, node);"), got)
        # top: every local declared bare first, the initializer left as an assignment
        self.assertTrue(has(got, "T* path; int index; int node; path = g(a); index = h(path); node = path->m[b]; use(index, node);"), got)
        # the list itself split in place, same order
        self.assertTrue(has(got, "int index; int node; T* path; path = g(a); index = h(path); node = path->m[b]; use(index, node);"), got)

    def test_never_declared_after_a_use(self):
        got = outs("decl-layout", self.BODY)
        for g in got:
            self.assertLess(g.index("int index;"), g.index("index = h"), g)
            self.assertLess(g.index("int node;"), g.index("node = path"), g)

    def test_const_static_class_and_array_locals_stay(self):
        self.assertEqual(outs("decl-layout", "    const int k = a;\n    int n = b;\n    use(k, n);\n"), [])
        self.assertEqual(outs("decl-layout", "    S s;\n    int n = b;\n    use(&s, n);\n"), [])
        self.assertEqual(outs("decl-layout", "    int buf[4];\n    int n = b;\n    use(buf, n);\n"), [])

    def test_c_keeps_declarations_first(self):
        got = outs("decl-layout", "    int n = a;\n    int m;\n    m = b;\n    use(n, m);\n", cplusplus=False)
        self.assertTrue(got)
        self.assertTrue(all(g.index("int m;") < g.index("n = a") or "int n = a;" in g and g.index("int m;") < g.index("m = b")
                            for g in got), got)
        self.assertFalse(any("decl-layout anchored" in g for g in got))

    def test_orders_bounded_and_preferred_first(self):
        names = [f"v{i}" for i in range(8)]
        got = declorder.orders(names, {"v7"})
        self.assertLessEqual(len(got), declorder.MAX_ORDERS)
        self.assertNotIn(tuple(names), got)
        self.assertNotEqual(got[0].index("v7"), 7)
        self.assertEqual(len(declorder.orders(["a", "b", "c"])), 5)

    def test_nested_local_hoisted_into_each_place(self):
        got = outs("decl-layout", "    int n = a;\n    int m;\n    if (b) {\n        int k = g(n);\n        use(k);\n    }\n    m = n;\n")
        self.assertTrue(has(got, "int k; int n = a; int m; if (b) { k = g(n); use(k); } m = n;"), got)
        self.assertTrue(has(got, "int n = a; int k; int m; if (b) { k = g(n); use(k); } m = n;"), got)
        self.assertTrue(has(got, "int n = a; int m; int k; if (b) { k = g(n); use(k); } m = n;"), got)

    def test_edit_size_and_rule_names(self):
        self.assertEqual(edit_size("a\nb\nc\n", "a\nc\nb\n"), 2)
        closer = SimpleNamespace(rules=[{"flip": True, "before": {"name": "path"}, "after": {"name": "@12"}},
                                        {"flip": False, "before": {"name": "x"}, "after": {"name": "y"}}])
        self.assertEqual(rule_names(closer), frozenset({"path"}))


if __name__ == "__main__":
    unittest.main()
