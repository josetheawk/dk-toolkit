import tempfile
import unittest
from pathlib import Path

from tools.dk.core import cbody
from tools.dk.platforms.gc_mwcc.helpercmd import rank
from tools.dk.platforms.gc_mwcc.helpermoves import Types, callees, candidates, element_moves, local_moves, getter_moves, math_moves, part_moves, setter_moves, parameter_moves, type_moves, with_includes

SRC = """struct Body { float mass; int kind; };
struct Car : Base { Body* body; int slot; char name[4]; };
extern Car* gCar;
static inline int small(Car* c) { return c->slot; }
int f(Car* car, float k) {
    int n = car->slot + car->slot;
    car->slot = 3;
    float m = car->body->mass; // car->slot
    g(&car->slot, "car->slot", car->name[1]);
    m = m + k * 2.0f;
    n = n * 2;
    return gCar->slot + small(car);
}
int Car::own() {
    return slot;
}
"""


def spans(name):
    return [(f.head_start, f.close + 1) for f in cbody.functions(SRC) if f.name.split("::")[-1] == name]


class GetterTest(unittest.TestCase):
    def setUp(self):
        self.moves = dict(getter_moves(SRC, spans("f"), Types(SRC)))

    def test_reads_alone_and_together(self):
        both = next(t for label, t in self.moves.items() if "getter of car->slot, 2 of 2" in label)
        self.assertIn("int n = UnkGet_slot(car) + UnkGet_slot(car);", both)
        self.assertIn("static inline int UnkGet_slot(Car* p) {\n    return p->slot;\n}", both)
        alone = [t for label, t in getter_moves(SRC, spans("f"), Types(SRC)) if "getter of car->slot, 1 of 2" in label]
        self.assertEqual(len(set(alone)), 2)

    def test_writes_addresses_strings_comments_and_arrays_stay(self):
        for text in self.moves.values():
            self.assertIn("    car->slot = 3;", text)
            self.assertIn('g(&car->slot, "car->slot", car->name[1]);', text)
            self.assertIn("// car->slot", text)

    def test_chains_and_globals(self):
        labels = " ".join(self.moves)
        for expr in ("car->body,", "car->body->mass,", "gCar,", "gCar->slot,"):
            self.assertIn(f"getter of {expr}", labels)
        self.assertTrue(any("static inline Car* UnkGet_gCar()" in t for t in self.moves.values()))

    def test_own_member(self):
        (label, text), = getter_moves(SRC, spans("own"), Types(SRC))
        self.assertIn("return UnkGet_slot(this);", text)


class MathTest(unittest.TestCase):
    def test_same_operation_and_floats_only(self):
        out = dict(math_moves(SRC, spans("f")))
        self.assertTrue(any("m = UnkMulAddF(m, k, 2.0f);" in t for t in out.values()))
        self.assertTrue(all("n = n * 2;" in t for t in out.values()))

    def test_no_regrouping(self):
        src = "void f(float a, float b, float c) {\n    a = a - b + c;\n    b = a * b * c;\n    c = (a + b) * c;\n}\n"
        for text in dict(math_moves(src, [(0, len(src) - 1)])).values():
            self.assertNotIn("(b, c)", text)


class PlaceTest(unittest.TestCase):
    def one(self, gen, body, *more):
        src = "void f() {\n" + body + "}\n"
        return [t for _, t in gen(src, [(0, len(src) - 1)], *more)]

    def test_setter(self):
        texts = self.one(setter_moves, "    p->m = a + b;\n    q.n = 1;\n    int k = 2;\n    gX = k;\n", Types("extern int gX;\n"))
        self.assertTrue(any("    UnkSet_m(p, a + b);" in t for t in texts))
        self.assertTrue(any("    UnkSet_n(&q, 1);" in t for t in texts))
        self.assertTrue(any("    UnkSet_gX(k);" in t for t in texts))
        self.assertTrue(all("int k = 2;" in t for t in texts))

    def test_element(self):
        texts = self.one(element_moves, "    int a[4];\n    p->t[i + 1] = a[2];\n")
        self.assertEqual(len(texts), 2)
        self.assertTrue(any("UnkAt(p->t, i + 1) = a[2];" in t for t in texts))
        self.assertTrue(all("int a[4];" in t for t in texts))

    def test_part_reads_only(self):
        texts = self.one(part_moves, "    v.x = w.y * w.y;\n    g(&w.z);\n")
        self.assertEqual(len(texts), 3)
        self.assertTrue(all("v.x = " in t and "g(&w.z)" in t for t in texts))
        self.assertTrue(any("UnkY(w) * UnkY(w)" in t for t in texts))


class TypeTest(unittest.TestCase):
    SRC = ("struct S {\n    int m8;\n    int unused;\n};\nextern int gX;\n"
           "void other() {\n    int k = 1;\n}\n"
           "void f(S* p) {\n    int k = p->m8 + gX;\n}\n")

    def test_used_declarations_only(self):
        lo = self.SRC.index("void f(")
        texts = [t for _, t in type_moves(self.SRC, [(lo, len(self.SRC))], {})]
        self.assertTrue(any("    volatile int m8;" in t for t in texts))
        self.assertTrue(any("extern unsigned int gX;" in t for t in texts))
        self.assertTrue(any("    unsigned int k = p->m8" in t for t in texts))
        self.assertTrue(all("    int unused;" in t and "    int k = 1;" in t for t in texts))

    def test_parameters(self):
        src = "void f(int a, short b, S* p) {\n    int k = a;\n}\n"
        texts = [t for _, t in parameter_moves(src, [(0, len(src))])]
        self.assertTrue(any("f(int a, int b, S* p)" in t for t in texts))
        self.assertTrue(any("f(unsigned int a, short b" in t for t in texts))
        self.assertTrue(all("S* p) {\n    int k = a;" in t for t in texts))

    def test_header_goes_first(self):
        head = "#ifndef H\n#define H\nstruct S {\n    int m8;\n};\n#endif\n"
        src = '#include "h.h"\nvoid f(S* p) {\n    p->m8 = 1;\n}\n'
        texts = [t for _, t in type_moves(src, [(src.index("void"), len(src))], {"h.h": head})]
        self.assertEqual(len(texts), 2)
        self.assertTrue(all(t.startswith("#ifndef H") and t.endswith(src) for t in texts))


class LocalTest(unittest.TestCase):
    SRC = """void f(P* p) {
    int d = g(&lbl_1, p->m2);
    p->m4 = p->m2 + d;
}
"""

    def moves(self, src):
        return dict(local_moves(src, [(0, len(src))]))

    def test_address_and_field_are_named_before_the_statement(self):
        got = self.moves(self.SRC)
        self.assertIn("    __typeof__(&lbl_1) unkLocal = &lbl_1;\n    int d = g(unkLocal, p->m2);\n    p->m4 = p->m2 + d;",
                      got["f: local for &lbl_1, line 2"])
        self.assertIn("    int d = g(&lbl_1, unkLocal);\n    p->m4 = unkLocal + d;",
                      got["f: local for p->m2 in the rest of the block, line 2"])
        self.assertNotIn("unkLocal =  ", "".join(got.values()))
        self.assertFalse([k for k in got if "p->m4" in k])       # what is assigned is not a read

    def test_local_written_out_unless_changed(self):
        self.assertIn("p->m4 = p->m2 + (g(&lbl_1, p->m2));", self.moves(self.SRC)["f: local d written out at its 1 use(s), line 2"])
        changed = self.SRC.replace("}\n", "    d++;\n}\n")
        self.assertFalse([k for k in self.moves(changed) if "written out" in k])


class SearchTest(unittest.TestCase):
    def test_callees_are_small_and_defined_before(self):
        known = [(f.name, f.head_start, f.close + 1) for f in cbody.functions(SRC)]
        self.assertEqual(set(callees(SRC, spans("f"), known)), set(spans("f") + spans("small")))
        self.assertEqual(callees(SRC, spans("small"), known), spans("small"))

    def test_candidates_are_distinct(self):
        out = candidates(SRC, spans("f"), ["getter", "math"], lambda: Types(SRC))
        self.assertGreater(len(out), 5)
        self.assertNotIn(SRC, out)

    def test_rank(self):
        self.assertIsNone(rank({"a": 99.0, "b": 100.0}, {"a": 98.0, "b": 100.0}))
        self.assertEqual(rank({"a": 99.0, "b": 100.0}, {"a": 100.0, "b": 99.5})[:3], (0, 0.5, -0.5))

    def test_types_come_from_headers(self):
        with tempfile.TemporaryDirectory() as d:
            (Path(d) / "a.h").write_text("class A {\npublic:\n    unsigned char* flag; // int x;\n};\nextern A* gA;\n")
            types = Types(with_includes('#include "a.h"\n', [Path(d)]))
        self.assertEqual(types.field("A", "flag"), "unsigned char*")
        self.assertEqual(types.globals["gA"], "A*")


if __name__ == "__main__":
    unittest.main()
