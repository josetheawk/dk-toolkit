import struct
import tempfile
import unittest
from pathlib import Path

from tests.helpers import make_dol, make_project
from tools.dk.platforms.gc_mwcc.dol import Dol
from tools.dk.platforms.gc_mwcc.dtk_symbols import SymbolIndex, read_symbols, read_units
from tools.dk.platforms.gc_mwcc.firstdiff import first_diff

TEXT = struct.pack(">4I", 0x3860002A, 0x4E800020, 0x38600015, 0x4E800020)      # li r3, 42; blr; li r3, 21; blr
DATA = b"\x3f\x80\x00\x00" * 2

SYMBOLS = """\
fn_80403100 = .text:0x80403100; // type:function size:0x8 scope:global align:4
fn_80403108 = .text:0x80403108; // type:function size:0x8
lbl_80404000 = .rodata:0x80404000; // type:object size:0x8 scope:local data:float
"""

SPLITS = """\
Sections:
\t.text       type:code align:4

game/a.cpp:
\t.text       start:0x80403100 end:0x80403108
\t.rodata     start:0x80404000 end:0x80404008

game/b.cpp:
\t.text       start:0x80403108 end:0x80403110
"""


class DolTest(unittest.TestCase):
    def test_parse_and_read(self):
        dol = Dol.parse(make_dol([("T1", 0x80403100, TEXT), ("D4", 0x80404000, DATA)], bss=(0x80405000, 0x40), entry=0x80403100))
        self.assertEqual([s.slot for s in dol.sections], ["T1", "D4"])
        self.assertEqual(dol.entry, 0x80403100)
        self.assertEqual(dol.read(0x80403104, 4), struct.pack(">I", 0x4E800020))
        self.assertEqual(dol.address_of_offset(0x100 + 8), 0x80403108)
        self.assertIsNone(dol.section_at(0x80409000))
        self.assertEqual(dol.words(dol.sections[0])[1], 0x4E800020)

    def test_rejects_truncated(self):
        with self.assertRaises(ValueError):
            Dol.parse(b"\0" * 16)
        bad = bytearray(make_dol([("T0", 0x80403100, TEXT)]))
        with self.assertRaises(ValueError):
            Dol.parse(bytes(bad[:-4]))


class SymbolsTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        (self.root / "symbols.txt").write_text(SYMBOLS)
        (self.root / "splits.txt").write_text(SPLITS)

    def tearDown(self):
        self.tmp.cleanup()

    def test_symbols(self):
        syms = read_symbols(self.root / "symbols.txt")
        self.assertEqual([s.name for s in syms], ["fn_80403100", "fn_80403108", "lbl_80404000"])
        self.assertEqual(syms[0].size, 8)
        self.assertEqual(syms[0].type, "function")
        index = SymbolIndex(syms)
        self.assertEqual(index.describe(0x8040310C), ".text fn_80403108+0x4")
        self.assertEqual(index.describe(0x80400000), "0x80400000")

    def test_units(self):
        units = read_units(self.root / "splits.txt")
        self.assertEqual([u.name for u in units], ["game/a.cpp", "game/b.cpp"])
        self.assertEqual(units[0].splits[1], (".rodata", 0x80404000, 0x80404008))


class FirstDiffTest(unittest.TestCase):
    def test_reports_symbol_and_words(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg = make_project(root, files={"config/symbols.txt": SYMBOLS})
            orig = root / "orig.dol"
            built = root / "built.dol"
            orig.write_bytes(make_dol([("T1", 0x80403100, TEXT), ("D4", 0x80404000, DATA)]))
            changed = bytearray(TEXT)
            changed[12:16] = struct.pack(">I", 0x60000000)
            built.write_bytes(make_dol([("T1", 0x80403100, bytes(changed)), ("D4", 0x80404000, DATA)]))
            lines = first_diff(cfg, built, orig)
            self.assertEqual(len(lines), 1)
            self.assertIn("0x8040310C", lines[0])
            self.assertIn("fn_80403108+0x4", lines[0])
            self.assertIn("original 4e800020", lines[0])
            self.assertIn("built 60000000", lines[0])

    def test_layout_change(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg = make_project(root)
            orig = root / "orig.dol"
            built = root / "built.dol"
            orig.write_bytes(make_dol([("T1", 0x80403100, TEXT)]))
            built.write_bytes(make_dol([("T1", 0x80403100, TEXT + TEXT)]))
            lines = first_diff(cfg, built, orig)
            self.assertTrue(lines[0].startswith("section layout differs"))


class GoldenTest(unittest.TestCase):
    """Checks against the real original binary; skipped when it is not present."""

    def test_original_dol(self):
        from tools.dk.core.config import load
        from tools.dk.core.util import sha1_file

        from tools.dk.core.config import ConfigError
        try:
            cfg = load()
        except ConfigError:
            self.skipTest("no project here (the toolkit repo has no dk.toml)")
        if cfg.platform != "gc_mwcc":
            self.skipTest(f"project platform is {cfg.platform}, not gc_mwcc")
        if not cfg.original.is_file():
            self.skipTest("original binary not present")
        self.assertEqual(sha1_file(cfg.original), cfg.sha1)
        dol = Dol.parse(cfg.original.read_bytes())
        self.assertTrue(dol.sections)
        self.assertIsNotNone(dol.section_at(dol.entry))


if __name__ == "__main__":
    unittest.main()


class CompileErrorsTest(unittest.TestCase):
    OUTPUT = ("### mwcceppc.exe Compiler:\n#    File: build\\dk\\try\\v1\\Wing.cpp\n# -----------------------------------\n"
              "#       3: return y + undeclared_thing;\n#   Error:            ^^^^^^^^^^^^^^^^\n"
              "#   undefined identifier 'undeclared_thing'\n#   Too many errors printed, aborting program\n\n"
              "User break, cancelled...")

    def test_the_compilers_message_not_the_note_that_it_stopped(self):
        from tools.dk.platforms.gc_mwcc.matching import compile_errors
        self.assertEqual(compile_errors(self.OUTPUT),
                         ["line 3: undefined identifier 'undeclared_thing'  (return y + undeclared_thing;)"])

    def test_an_error_in_a_header_names_the_header_and_two_errors_are_two_lines(self):
        from tools.dk.platforms.gc_mwcc.matching import compile_errors
        text = ("### mwcceppc.exe Compiler:\n#    File: include\\air\\Wing.h\n# ---------\n#      12: int flap(Span s);\n"
                "#   Error:          ^^^^\n#   illegal use of incomplete struct/union/class 'Span'\n#   (second line of it)\n"
                "### mwcceppc.exe Compiler:\n#    File: src\\air\\Wing.cpp\n# ---------\n#      40: x = ;\n#   Error:     ^\n"
                "#   expression syntax error\n")
        self.assertEqual(compile_errors(text), [
            "Wing.h line 12: illegal use of incomplete struct/union/class 'Span' (second line of it)  (int flap(Span s);)",
            "line 40: expression syntax error  (x = ;)"])

    def test_output_without_an_error_block_falls_back_to_its_last_lines(self):
        from tools.dk.platforms.gc_mwcc.matching import compile_errors
        self.assertEqual(compile_errors("wibo: cannot open file\n\n"), ["wibo: cannot open file"])
        self.assertEqual(compile_errors(""), ["compile error"])
