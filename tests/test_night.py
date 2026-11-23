"""dk night's helpers: the register-order-only list from residue censuses, and the night's candidates."""

import json
import tempfile
import unittest
from pathlib import Path

from tools.dk.platforms.gc_mwcc.nightcmd import candidates_of, first_list


class NightTest(unittest.TestCase):
    def test_first_list_keeps_forced_exact_only(self):
        with tempfile.TemporaryDirectory() as d:
            a, b, out = Path(d) / "a.json", Path(d) / "b.json", Path(d) / "first.json"
            a.write_text(json.dumps([{"unit": "u", "function": "f", "forced": 100.0},
                                     {"unit": "u", "function": "g", "forced": 99.5},
                                     {"unit": "u", "function": "h", "error": "no oracle values"}]))
            b.write_text("not json")
            self.assertEqual(first_list([a, b, Path(d) / "missing.json"], out), 1)
            self.assertEqual(json.loads(out.read_text()), [["u", "f"]])

    def test_candidates_skip_non_records(self):
        with tempfile.TemporaryDirectory() as d:
            c = Path(d) / "candidates" / "2026-11-16"
            c.mkdir(parents=True)
            (c / "abc.json").write_text(json.dumps({"id": "abc", "unit": "u", "function": "f"}))
            (c / "labels.json").write_text(json.dumps({"abc": "approved"}))
            self.assertEqual([r["id"] for r in candidates_of(Path(d), "2026-11-16")], ["abc"])
            self.assertEqual(candidates_of(Path(d), "2000-01-01"), [])


if __name__ == "__main__":
    unittest.main()


class GenStageTest(unittest.TestCase):
    """The night's gen stage on synthetic fixtures: fake ./dk calls, real file flow and candidate files."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        (self.root / "src").mkdir()
        (self.root / "src" / "u.cpp").write_text("// unit\n")
        self.work = self.root / "work"
        self.work.mkdir()
        self.cfg = type("Cfg", (), {"root": self.root})()
        self.unit = {"name": "u", "metadata": {"source_path": "src/u.cpp"}}

    def tearDown(self):
        self.tmp.cleanup()

    def fake_run(self, merged: dict[str, str]):
        """`gen --harvest --wip --json` lists three drafts; a merge succeeds only for the functions in `merged`."""
        def run(cfg, argv, log):
            if "--harvest" in argv:
                Path(argv[argv.index("--json") + 1]).write_text(json.dumps({"u": ["a", "b", "c"]}))
                return 0
            fn = argv[argv.index("--only") + 1]
            into = Path(argv[argv.index("--into") + 1])
            if fn in merged:
                into.write_text(merged[fn])
                log.write_text(f"{into}: merged 1/1 exact drafts into src/u.cpp\n")
                if fn == "b":                                     # a merge that grew a header is refused
                    Path(str(into) + ".include").mkdir()
                return 0
            log.write_text(f"  left out {fn}: conflicts: struct X\n")
            return 1
        return run

    def stage(self, merged, category="clean", **kw):
        from tools.dk.platforms.gc_mwcc import nightgen
        written = []
        stats = nightgen.run_stage(self.cfg, self.work, 32, 2, say=lambda m: None, run=self.fake_run(merged),
                                   resolve=lambda u: self.unit, sizer=lambda u, f: 8,
                                   reviewer=lambda rec: (category, []), writer=lambda rec: written.append(rec) or "id%d" % len(written),
                                   **kw)
        return stats, written

    def test_exact_merges_become_candidates_in_the_review_format(self):
        stats, written = self.stage({"a": "// unit\nint a(){return 1;}\n", "b": "x", "c": "// unit\nint c(){return 2;}\n"})
        self.assertEqual((stats["harvested"], stats["merged"], stats["candidates"], stats["not_merged"]), (3, 2, 2, 1))
        rec = written[0]
        self.assertEqual((rec["route"], rec["origin"], rec["kind"], rec["after"]), ("gen", "gen", "lift", 100.0))
        self.assertEqual(rec["before_text"], "// unit\n")
        self.assertEqual(rec["source"], "src/u.cpp")
        self.assertEqual({r["function"] for r in written}, {"a", "c"})
        self.assertEqual((self.root / "src" / "u.cpp").read_text(), "// unit\n")      # src/ is never written
        self.assertTrue(any("header" in k for k in stats["why"]))

    def test_the_judge_category_is_counted(self):
        stats, written = self.stage({"a": "// unit\nint a(){return 1;}\n"}, category="reject")
        self.assertEqual((stats["candidates"], stats["rejected"], stats["categories"]), (1, 1, {"reject": 1}))

    def test_nothing_merged_writes_nothing(self):
        stats, written = self.stage({})
        self.assertEqual((stats["candidates"], stats["not_merged"], written), (0, 3, []))

    def test_limit_and_candidate_file_roundtrip(self):
        from tools.dk.platforms.gc_mwcc import nightgen
        from tools.dk.platforms.gc_mwcc.llmgrind import write_candidate
        stats, written = self.stage({"a": "// unit\nint a(){return 1;}\n"}, limit=1)
        self.assertEqual(stats["harvested"], 1)
        cid = write_candidate(self.root / "candidates" / "2026-11-23", written[0])
        got = candidates_of(self.root, "2026-11-23")
        self.assertEqual([r["id"] for r in got], [cid])
        self.assertEqual(got[0]["route"], "gen")
        self.assertIn("+int a()", got[0]["diff"])
