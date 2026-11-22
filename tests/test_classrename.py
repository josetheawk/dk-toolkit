"""dk rename --class: mangled names rewritten token by token, sources and docs by whole word, all restored on failure."""

import argparse
import contextlib
import io
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from tests.helpers import make_project
from tools.dk.platforms.gc_mwcc import classrename as cr
from tools.dk.platforms.gc_mwcc import renamecmd

SYMBOLS = """\
__ct__4WingFv = .text:0x80000000; // type:function size:0x10
flap__4WingFP4Wingi = .text:0x80000010; // type:function size:0x10
__vt__4Wing = .data:0x80001000; // type:object size:0x10
__RTTI__4Wing = .data:0x80001010; // type:object size:0x8
count__4Wing = .sbss:0x80002000; // type:object size:0x4
glide__Q23Air4WingCFv = .text:0x80000020; // type:function size:0x10
attach__5PlaneFR4WingPC8WingSpan = .text:0x80000030; // type:function size:0x10
get__16Holder<4Wing,10>FP4Wing = .text:0x80000040; // type:function size:0x10
fn_80000050 = .text:0x80000050; // type:function size:0x10
Wing_Init = .text:0x80000060; // type:function size:0x10
"""


class MangledNameTest(unittest.TestCase):
    def rename(self, name):
        return cr.rename_symbol(name, "Wing", "Aileron")

    def test_members_vtable_and_statics(self):
        self.assertEqual(self.rename("__ct__4WingFv"), "__ct__7AileronFv")
        self.assertEqual(self.rename("__vt__4Wing"), "__vt__7Aileron")
        self.assertEqual(self.rename("count__4Wing"), "count__7Aileron")
        self.assertEqual(self.rename("@12@flap__4WingFv"), "@12@flap__7AileronFv")

    def test_parameters_and_namespaces(self):
        self.assertEqual(self.rename("flap__4WingFP4Wingi"), "flap__7AileronFP7Aileroni")
        self.assertEqual(self.rename("glide__Q23Air4WingCFv"), "glide__Q23Air7AileronCFv")
        self.assertEqual(self.rename("f__FRC4WingA10_4Wing"), "f__FRC7AileronA10_7Aileron")

    def test_a_template_gets_its_own_length_recomputed(self):
        self.assertEqual(self.rename("get__16Holder<4Wing,10>FP4Wing"), "get__19Holder<7Aileron,10>FP7Aileron")
        self.assertEqual(self.rename("__vt__25Outer<16Holder<4Wing,10>>"), "__vt__28Outer<19Holder<7Aileron,10>>")
        self.assertEqual(self.rename("sort<P4Wing,i>__3AirFPP4Wing"), "sort<P7Aileron,i>__3AirFPP7Aileron")
        self.assertEqual(self.rename("sort<P4Wing,i>__3AirFi"), "sort<P7Aileron,i>__3AirFi")

    def test_other_names_are_left_alone(self):
        for name in ("attach__5PlaneFv", "span__8WingSpanFv", "Wing_Init", "fn_80000050", "__sinit_Wing_cpp",
                     "f__8Vec34WinFv",          # one 8-letter name that happens to contain "4Win"
                     "get4Wing"):
            self.assertEqual(self.rename(name), name, name)
        self.assertEqual(self.rename("f__4Vec3F4Wing"), "f__4Vec3F7Aileron")      # a digit ending the name before

    def test_every_symbol_of_a_file(self):
        pairs = dict(cr.symbol_pairs(SYMBOLS, "Wing", "Aileron"))
        self.assertEqual(len(pairs), 8)
        self.assertEqual(pairs["attach__5PlaneFR4WingPC8WingSpan"], "attach__5PlaneFR7AileronPC8WingSpan")
        self.assertNotIn("Wing_Init", pairs)


class TextTest(unittest.TestCase):
    def test_whole_words_only_and_never_file_names(self):
        text = ('#include "air/Wing.h"\n'
                "class Wing : public WingBase { Wing(); ~Wing(); Wing* next; };   // see Wing.cpp, air/Wing\n"
                "void Wing::flap(Wing* w) { WingSpan s; }\n"
                'extern "C" void flap__4WingFP4Wingi(Wing*, int);\n')
        out = cr.rewrite_text(text, "Wing", "Aileron", {"flap__4WingFP4Wingi": "flap__7AileronFP7Aileroni"})
        self.assertEqual(out, '#include "air/Wing.h"\n'
                              "class Aileron : public WingBase { Aileron(); ~Aileron(); Aileron* next; };   // see Wing.cpp, air/Wing\n"
                              "void Aileron::flap(Aileron* w) { WingSpan s; }\n"
                              'extern "C" void flap__7AileronFP7Aileroni(Aileron*, int);\n')


class CommandTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.cfg = make_project(Path(self._tmp.name), files={
            "config/symbols.txt": SYMBOLS,
            "config/config.yml": "force_active: [count__4Wing]\n",
            "include/air/Wing.h": "class Wing { Wing(); };\n",
            "src/air/Wing.cpp": '#include "air/Wing.h"\nWing::Wing() {}\n',
            "docs/demo/notes.md": "Wing owns `flap__4WingFP4Wingi`; unit air/Wing.\n",
            "docs/generated/classes.md": "Wing (tool output)\n",
        })
        (self.cfg.root / "src/air/latin.cpp").write_bytes(b"// caf\xe9 Wing\n")       # not UTF-8: bytes must survive
        self.files = {p: p.read_bytes() for p in self.cfg.root.rglob("*") if p.is_file()}

    def tearDown(self):
        self._tmp.cleanup()

    def run_rename(self, build_code, **kw):
        builds = []
        def build(cfg, targets=None, timeout=0, own=()):
            builds.append(targets)
            return subprocess.CompletedProcess([], build_code if len(builds) == 1 else 0, "", "")
        out = io.StringIO()
        with mock.patch.object(renamecmd.fresh, "build", build), \
                mock.patch.object(renamecmd.dtkconfig, "path", lambda cfg: "config/config.yml"), \
                contextlib.redirect_stdout(out):
            code = renamecmd.run(self.cfg, argparse.Namespace(class_=True, names=["Wing", "Aileron"], unit=None,
                                                              dry_run=kw.get("dry_run", False)))
        return code, out.getvalue()

    def read(self, rel):
        return (self.cfg.root / rel).read_bytes().decode("latin-1")

    def test_symbols_sources_headers_and_docs_change_together(self):
        code, out = self.run_rename(0)
        self.assertEqual(code, 0, out)
        self.assertIn("8 symbol(s)", out)
        self.assertIn("__ct__7AileronFv = .text:0x80000000;", self.read("config/symbols.txt"))
        self.assertNotIn("4Wing", self.read("config/symbols.txt").replace("8WingSpan", ""))
        self.assertEqual(self.read("config/config.yml"), "force_active: [count__7Aileron]\n")
        self.assertEqual(self.read("include/air/Wing.h"), "class Aileron { Aileron(); };\n")
        self.assertEqual(self.read("src/air/Wing.cpp"), '#include "air/Wing.h"\nAileron::Aileron() {}\n')
        self.assertEqual(self.read("docs/demo/notes.md"), "Aileron owns `flap__7AileronFP7Aileroni`; unit air/Wing.\n")
        self.assertEqual(self.read("docs/generated/classes.md"), "Wing (tool output)\n")
        self.assertEqual((self.cfg.root / "src/air/latin.cpp").read_bytes(), b"// caf\xe9 Aileron\n")
        self.assertEqual(cr.leftovers(self.cfg, "Wing"), [])

    def test_a_build_that_no_longer_matches_restores_every_byte(self):
        code, out = self.run_rename(1)
        self.assertEqual(code, 1, out)
        self.assertIn("REJECTED", out)
        self.assertIn("Wing has RTTI", out)
        self.assertEqual({p: p.read_bytes() for p in self.cfg.root.rglob("*") if p.is_file()}, self.files)

    def test_a_dry_run_and_a_taken_name_change_nothing(self):
        code, out = self.run_rename(0, dry_run=True)
        self.assertEqual(code, 0)
        self.assertIn("__vt__4Wing -> __vt__7Aileron", out)
        with (self.cfg.root / "config/symbols.txt").open("a") as f:
            f.write("__vt__7Aileron = .data:0x80001100; // type:object size:0x10\n")
        self.files = {p: p.read_bytes() for p in self.cfg.root.rglob("*") if p.is_file()}
        code, out = self.run_rename(0)
        self.assertEqual(code, 2, out)
        self.assertIn("already exist", out)
        self.assertEqual({p: p.read_bytes() for p in self.cfg.root.rglob("*") if p.is_file()}, self.files)


if __name__ == "__main__":
    unittest.main()
