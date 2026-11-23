"""One resolver for every unit argument (check, save, accept, diff, ctx ...), and the clear errors around it."""

import argparse
from pathlib import Path
import io
import unittest
from contextlib import redirect_stdout
from types import SimpleNamespace
from unittest import mock

from tools.dk.platforms.gc_mwcc import ctxcmd, matching, matchcmds
from tools.dk.platforms.gc_mwcc.matching import MatchError, find_units, resolve_unit

UNITS = [
    {"name": "Lib/game/UIStudio", "base_path": "b/1.o", "metadata": {"source_path": "src/game/UIStudio.c"}},
    {"name": "Lib/game/IStudio", "base_path": "b/2.o", "metadata": {"source_path": "src/game/IStudio.cpp"}},
    {"name": "Lib/game/hearingvolume", "base_path": "b/3.o", "metadata": {"source_path": "src/game/hearingvolume.cpp"}},
    {"name": "Lib/PPC/Src/Gecko", "base_path": "b/4.o", "metadata": {"source_path": "src/PPC/Src/Gecko.cp"}},
    {"name": "Lib/game/util", "base_path": "b/5.o", "metadata": {"source_path": "src/game/util.cpp"}},
    {"name": "Lib/ai/util", "base_path": "b/6.o", "metadata": {"source_path": "src/ai/util.cpp"}},
]


def names(q):
    return [u["name"] for u in find_units(UNITS, q)]


class FindUnitsTest(unittest.TestCase):
    def test_spellings_of_one_unit(self):
        for q in ("Lib/game/hearingvolume", "game/hearingvolume", "game/hearingvolume.cpp", "src/game/hearingvolume.cpp",
                  "src/game/hearingvolume", "hearingvolume.cpp", "hearingvolume", "./game/hearingvolume.cpp"):
            self.assertEqual(names(q), ["Lib/game/hearingvolume"], q)

    def test_extension_may_differ(self):
        self.assertEqual(names("game/UIStudio.cpp"), ["Lib/game/UIStudio"])      # the source is .c
        self.assertEqual(names("PPC/Src/Gecko.cpp"), ["Lib/PPC/Src/Gecko"])      # the source is .cp

    def test_suffix_stops_at_a_slash(self):
        self.assertEqual(names("Studio"), [])                                    # not IStudio / UIStudio
        self.assertEqual(names("IStudio.cpp"), ["Lib/game/IStudio"])

    def test_ambiguous_bare_name_lists_both(self):
        self.assertEqual(sorted(names("util.cpp")), ["Lib/ai/util", "Lib/game/util"])
        self.assertEqual(names("game/util.cpp"), ["Lib/game/util"])

    def test_case_is_a_last_resort(self):
        self.assertEqual(names("game/uistudio.cpp"), ["Lib/game/UIStudio"])


class ResolveUnitTest(unittest.TestCase):
    cfg = SimpleNamespace(root=Path("."), platform_options={"symbols": "s", "splits": "p"})

    def resolve(self, q):
        with mock.patch.object(matching, "load_objdiff_units", return_value=UNITS), \
                mock.patch.object(matching, "read_symbols", return_value=[]):
            return resolve_unit(self.cfg, q)

    def test_unique(self):
        self.assertEqual(self.resolve("hearingvolume.cpp")["name"], "Lib/game/hearingvolume")

    def test_ambiguous_lists_candidates(self):
        with self.assertRaises(MatchError) as cm:
            self.resolve("util.cpp")
        self.assertIn("ambiguous", str(cm.exception))
        self.assertIn("Lib/ai/util", str(cm.exception))
        self.assertIn("src/game/util.cpp", str(cm.exception))

    def test_unknown_message_says_what_is_accepted(self):
        with self.assertRaises(MatchError) as cm:
            self.resolve("nothing.cpp")
        self.assertIn("source path", str(cm.exception))


class CtxUnitArgTest(unittest.TestCase):
    sym = SimpleNamespace(name="F__1AFv", section=".text", address=0x100)

    def check(self, unit_query, owner):
        with mock.patch.object(matching, "load_objdiff_units", return_value=UNITS), \
                mock.patch.object(matching, "read_symbols", return_value=[]), \
                mock.patch.object(ctxcmd, "_owner_stem", return_value=owner):
            return ctxcmd.check_unit_arg(SimpleNamespace(root=Path("."), platform_options={"symbols": "s", "splits": "p"}),
                                         unit_query, self.sym)

    def test_consistent_unit_is_accepted(self):
        self.assertIsNone(self.check("game/hearingvolume.cpp", "game/hearingvolume"))

    def test_function_in_another_unit_is_an_error(self):
        self.assertIn("is in game/IStudio, not in Lib/game/hearingvolume", self.check("hearingvolume", "game/IStudio"))

    def test_unknown_unit_is_an_error(self):
        self.assertIn("no unit or symbol", self.check("zzz.cpp", "game/IStudio"))

    def test_parser_takes_one_or_two_names(self):
        p = argparse.ArgumentParser()
        ctxcmd._configure(p)
        self.assertEqual(p.parse_args(["F"]).names, ["F"])
        self.assertEqual(p.parse_args(["U", "F"]).names, ["U", "F"])


class CheckMessagesTest(unittest.TestCase):
    def test_build_error_ends_with_an_error_line(self):
        out = io.StringIO()
        with redirect_stdout(out):
            rc = matchcmds.report_build_error("Lib/a/b", "", "ninja: error: loading 'build.ninja': No such file", 1)
        lines = out.getvalue().splitlines()
        self.assertEqual(rc, 3)
        self.assertTrue(lines[-1].startswith("error: Lib/a/b did not build (exit 1): ninja: error"))

    def test_build_error_with_no_output_still_explains(self):
        out = io.StringIO()
        with redirect_stdout(out):
            matchcmds.report_build_error("Lib/a/b", "", "", 1)
        self.assertIn("error: Lib/a/b did not build", out.getvalue().splitlines()[-1])

    def test_check_without_target_says_how(self):
        args = argparse.Namespace(includers=None, all=False, target=None)
        out = io.StringIO()
        with redirect_stdout(out):
            rc = matchcmds.run_check(SimpleNamespace(), args)
        self.assertEqual(rc, 2)
        self.assertIn("./dk check game/scene.cpp", out.getvalue())

    def test_check_unknown_unit_prints_an_error(self):
        args = argparse.Namespace(includers=None, all=False, target="zzz.cpp")
        out = io.StringIO()
        with redirect_stdout(out), mock.patch.object(matchcmds, "resolve_unit", side_effect=MatchError("boom")):
            rc = matchcmds.run_check(SimpleNamespace(), args)
        self.assertEqual((rc, out.getvalue().strip()), (2, "error: boom"))


if __name__ == "__main__":
    unittest.main()
