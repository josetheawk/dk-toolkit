"""dk check --includers: which units include a header, the baseline tree, and the per-function report."""

import tempfile
import unittest
from pathlib import Path

from tests.helpers import git, make_git_project
from tools.dk.platforms.gc_mwcc import includers as inc
from tools.dk.platforms.gc_mwcc.matching import FunctionScore, MatchError, UnitScore

FILES = {
    "include/lib/shape.h": "struct Shape { int a; };\n",
    "include/lib/wrap.h": '#include "lib/shape.h"\n',
    "include/lib/other.h": "struct Other {};\n",
    "include/alt/other.h": "struct Other2 {};\n",
    "src/one.cpp": '#include "lib/shape.h"\n',
    "src/two.cpp": '#include "lib/wrap.h"\n',
    "src/three.cpp": '#include "lib/other.h"\n',
}
UNITS = [{"name": f"main/{n}", "base_path": f"build/{n}.o", "metadata": {"source_path": f"src/{n}.cpp"}}
         for n in ("three", "two", "one")]


def unit(*functions, data=None):
    return UnitScore("u", [FunctionScore(n, 0x10, p) for n, p in functions], data or {})


class IncludersTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.cfg = make_git_project(Path(self._tmp.name) / "repo", files=FILES)

    def tearDown(self):
        self._tmp.cleanup()

    def test_a_header_is_found_by_path_root_or_unique_name(self):
        for query in ("include/lib/shape.h", "lib/shape.h", "shape.h"):
            self.assertEqual(inc.resolve_header(self.cfg, query), "include/lib/shape.h")
        with self.assertRaisesRegex(MatchError, "several headers"):
            inc.resolve_header(self.cfg, "other.h")
        with self.assertRaisesRegex(MatchError, "no header"):
            inc.resolve_header(self.cfg, "missing.h")

    def test_units_that_reach_the_header_through_another_header_count(self):
        names = [u["name"] for u in inc.includers(self.cfg, "include/lib/shape.h", UNITS)]
        self.assertEqual(names, ["main/one", "main/two"])
        self.assertEqual([u["name"] for u in inc.includers(self.cfg, "include/lib/wrap.h", UNITS)], ["main/two"])

    def test_the_baseline_tree_has_the_revisions_sources_and_links_the_rest(self):
        (self.cfg.root / "include/lib/shape.h").write_text("struct Shape { int a, b; };\n")   # an uncommitted edit
        (self.cfg.root / "build").mkdir(exist_ok=True)
        (self.cfg.root / "build" / "tool").write_text("tool\n")
        base = Path(self._tmp.name) / "base"
        inc.baseline_tree(self.cfg, "HEAD", base)
        self.assertEqual((base / "include/lib/shape.h").read_text(), FILES["include/lib/shape.h"])
        self.assertEqual((base / "src/one.cpp").read_text(), FILES["src/one.cpp"])
        self.assertTrue((base / "build").is_symlink())
        self.assertEqual((base / "build" / "tool").read_text(), "tool\n")
        self.assertFalse((base / ".git").exists())
        self.assertEqual(git(self.cfg.root, "status", "--porcelain"), "M include/lib/shape.h")
        with self.assertRaisesRegex(MatchError, "cannot read the sources"):
            inc.baseline_tree(self.cfg, "no-such-rev", Path(self._tmp.name) / "base2")


class CompareTest(unittest.TestCase):
    def test_only_functions_whose_score_differs_are_listed(self):
        c = inc.compare("u", unit(("a", 100.0), ("b", 99.5), ("c", 80.0)), unit(("a", 100.0), ("b", 98.0), ("c", 90.0)))
        self.assertEqual(c.rows, [("b", 99.5, 98.0), ("c", 80.0, 90.0)])     # the worst change first
        self.assertTrue(c.worse)
        c = inc.compare("u", unit(("a", 90.0)), unit(("a", 100.0)))
        self.assertFalse(c.worse)

    def test_a_unit_that_stops_compiling_or_loses_a_function_is_worse(self):
        self.assertTrue(inc.compare("u", unit(("a", 100.0)), None).worse)
        self.assertFalse(inc.compare("u", None, None).worse)                  # broken before too: not this change
        self.assertFalse(inc.compare("u", None, unit(("a", 100.0))).worse)
        c = inc.compare("u", unit(("a", 100.0), ("b", 100.0)), unit(("a", 100.0)))
        self.assertEqual(c.rows, [("b", 100.0, None)])
        self.assertTrue(c.worse)

    def test_a_data_section_change_is_a_note(self):
        c = inc.compare("u", unit(("a", 100.0), data={".data": 100.0}), unit(("a", 100.0), data={".data": 50.0}))
        self.assertEqual(c.rows, [])
        self.assertEqual(c.notes, ["data .data: 100.00% -> 50.00%"])
        self.assertTrue(c.worse)

    def test_the_report_counts_and_the_exit_code(self):
        same = inc.compare("main/same", unit(("a", 100.0)), unit(("a", 100.0)))
        worse = inc.compare("main/worse", unit(("a", 100.0), ("b", 50.0)), unit(("a", 99.0), ("b", 60.0)))
        lines, code = inc.render("include/x.h", "HEAD", ["main/same", "main/worse"], [same, worse])
        self.assertEqual(code, 1)
        self.assertEqual(lines[0], "main/worse:")
        self.assertIn(" 100.00% ->   99.00%  a", lines[1])
        self.assertIn("2 unit(s) include it, 1 changed; 2 function(s) changed (1 worse, 1 better)", lines[-2])
        self.assertNotIn("main/same:", lines)
        lines, code = inc.render("include/x.h", "HEAD", ["main/same"], [same])
        self.assertEqual(code, 0)
        self.assertIn("OK: nothing got worse", lines[-1])


if __name__ == "__main__":
    unittest.main()
