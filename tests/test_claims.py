import tempfile
import unittest
from pathlib import Path

from tools.dk.core import nextcmd
from tools.dk.core.claims import Claims


def fn(name, pct, size, addr, source="src/a/Thing.cpp", unit="main/a/Thing"):
    return {"unit": unit, "source": source, "function": name, "address": addr, "size": size, "fuzzy": pct}


ROWS = [fn("fn_80001000", 98.0, 0x200, 0x80001000), fn("fn_80002000__3FooFv", 99.0, 0x100, 0x80002000),
        fn("vf3__3BarFv", 97.5, 0x400, 0x80003000, "src/b/Bar.cpp", "main/b/Bar"),
        fn("fn_80004000", 60.0, 0x800, 0x80004000, "src/b/Tree.cpp", "main/b/Tree"),
        fn("fn_80005000", 99.9, 0x40, 0x80005000, "src/b/Tree.cpp", "main/b/Tree")]


class ClaimsTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.path = Path(self.tmp.name) / "assigned.txt"
        self.path.write_text("fn_80002000 vf3__3Bar   # agent 1\nTree, fn_8000\n")

    def tearDown(self):
        self.tmp.cleanup()

    def test_names_claim_functions_and_units(self):
        c = Claims.load(self.path)
        self.assertEqual(c.function("fn_80002000__3FooFv"), "fn_80002000")       # the part before the mangled suffix
        self.assertEqual(c.function("vf3__3BarFv"), "vf3__3Bar")
        self.assertIsNone(c.function("fn_80001000"))                               # `fn_8000` is no prefix claim
        self.assertIsNone(c.function("fn_800020001"))
        self.assertEqual(c.unit("src/b/Tree.cpp"), "Tree")
        self.assertEqual(c.of("fn_80004000", "src/b/Tree.cpp", "main/b/Tree"), "Tree")
        self.assertEqual(c.named_in("fn_80002000__3FooFv is at 99.2%"), ["fn_80002000"])
        self.assertFalse(Claims.load(""))

    def test_a_class_name_claims_its_member_functions(self):
        from tools.dk.core.claims import owner_classes
        self.assertEqual(owner_classes("Update__3FooFi"), ["Foo"])
        self.assertEqual(owner_classes("__ct__8Car_tObjFv"), ["Car_tObj"])
        self.assertEqual(owner_classes("Step__Q22AI6SystemFv"), ["AI", "System"])
        self.assertEqual(owner_classes("Draw__3MapCFP3GDC"), ["Map"])
        self.assertEqual(owner_classes("fn_80001000"), [])
        self.assertEqual(owner_classes("__sinit_Thing_cpp"), [])
        c = Claims({"Car_tObj", "System", "GDC"})
        self.assertEqual(c.function("__ct__8Car_tObjFv"), "Car_tObj")
        self.assertEqual(c.function("Step__Q22AI6SystemFv"), "System")
        self.assertIsNone(c.function("Draw__3MapCFP3GDC"))                         # GDC is only a parameter's type

    def test_pool_filters_and_says_how(self):
        rows, note = nextcmd.pool(ROWS, "97:99.5", "0x100", str(self.path), "size")
        self.assertEqual([r["function"] for r in rows], ["fn_80001000"])
        self.assertIn("97-99.5%", note)
        self.assertIn(">= 0x100 bytes", note)
        self.assertIn("2 claimed in", note)
        rows, note = nextcmd.pool(ROWS, "97:99.5", "256", "", "size")
        self.assertEqual([r["function"] for r in rows], ["vf3__3BarFv", "fn_80001000", "fn_80002000__3FooFv"])
        self.assertEqual([r["function"] for r in nextcmd.pool(ROWS, "", "", "", "percent")[0]][:2], ["fn_80005000", "fn_80002000__3FooFv"])
        self.assertEqual(nextcmd.pool(ROWS), (ROWS, ""))
        with self.assertRaises(ValueError):
            nextcmd.pool(ROWS, "near")


if __name__ == "__main__":
    unittest.main()
