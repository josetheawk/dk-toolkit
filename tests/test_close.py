import tempfile
import unittest
from collections import Counter
from pathlib import Path

from tools.dk.platforms.gc_mwcc import closecmd, rewrites
from tools.dk.platforms.gc_mwcc.closecmd import Closer, Eval, Options, sample, source_diff
from tools.dk.platforms.gc_mwcc.linkproof import Proof
from tools.dk.platforms.gc_mwcc.matching import FunctionScore, UnitScore


class FakeCfg:
    def __init__(self, root: Path):
        self.root = root
        self.quality = {"forbidden": []}
        self.platform_options = {}


class FakeCloser(Closer):
    """The search with a scoring function in place of the compiler: `want(text)` -> percent."""

    def __init__(self, src: str, want, types=None, suffix=".cpp", **opts):
        self.tmp = tempfile.TemporaryDirectory()
        root = Path(self.tmp.name)
        (root / "src").mkdir()
        (root / "src" / f"u{suffix}").write_text(src)
        unit = {"name": "u", "metadata": {"source_path": f"src/u{suffix}"}, "target_path": "t.o"}
        super().__init__(FakeCfg(root), unit, "f__Fii", Options(jobs=2, **opts), log=lambda s: None)
        self.want, self.types, self.seen_texts, self.probe = want, types or {}, [], None

    def evaluate(self, text, slot):
        self.seen_texts.append(text)
        p = self.want(text)
        if p is None:
            return None
        sym = rewrites.Symptoms(Counter({"swap": 1}), Counter({2: 1}))
        return Eval(text, p, 0 if p == 100.0 else 3, sym, 1, dict(self.types) if "__typeof__" in text else {})

    def probe_types(self, text, body, names, first_line):
        return {}

    def cast_probe(self):
        return self.probe

    def unit_score(self, text, slot):
        p = self.want(text) if "__typeof__" not in text else 0.0
        return UnitScore("u", [FunctionScore("f__Fii", 8, p)]), Proof(p == 100.0, "fake"), ""


SRC = "int f(int a, int b) {\n    return a * 2 + b;\n}\n"


class SearchTest(unittest.TestCase):
    def test_a_swap_closes_the_function(self):
        c = FakeCloser("int f(int a, int b) {\n    return a + b;\n}\n", lambda t: 100.0 if "b + a" in t else 90.0)
        r = c.run()
        self.assertTrue(r.exact)
        self.assertEqual(r.labels, ["a + b -> b + a"])
        self.assertIn("return b + a;", r.text)

    def test_named_operand_gets_its_real_type_before_the_final_check(self):
        want = lambda t: 100.0 if ("t0 + b" in t or "value + b" in t) else 90.0
        r = FakeCloser(SRC, want, types={"t0": "int"}).run()
        self.assertTrue(r.exact)
        self.assertIn("    int value = a * 2;\n    return value + b;", r.text)   # the placeholder named from its type
        self.assertNotIn("__typeof__", r.text)

    def test_no_type_in_the_debug_info_means_rejected(self):
        r = FakeCloser(SRC, lambda t: 100.0 if "t0 + b" in t else 90.0).run()
        self.assertFalse(r.exact)
        self.assertEqual(r.reasons, ["no type in the debug info for t0"])

    def test_stacked_rewrites_need_more_than_one_level(self):
        src = "int f(int a, int b) {\n    a = a + b;\n    return a * 2;\n}\n"
        want = lambda t: 100.0 if ("b + a" in t and "2 * a" in t) else 95.0 if ("b + a" in t or "2 * a" in t) else 90.0
        r = FakeCloser(src, want).run()
        self.assertTrue(r.exact)
        self.assertEqual(len(r.labels), 2)

    def test_the_search_is_deterministic_and_respects_the_budget(self):
        src = "int f(int a, int b) {\n    a = a + b;\n    b = a * b;\n    return a - b;\n}\n"
        runs = []
        for _ in range(2):
            c = FakeCloser(src, lambda t: 90.0 + (len(t) % 7) / 10, budget=12)
            r = c.run()
            runs.append((r.best, r.labels, r.compiles))
        self.assertEqual(runs[0], runs[1])
        self.assertLessEqual(runs[0][2], 12)

    def test_an_exact_start_is_reported(self):
        self.assertEqual(FakeCloser(SRC, lambda t: 100.0).run().error, "already exact")


class SameTypeCastGateTest(unittest.TestCase):
    """The close path's final judge applies the same-type-cast rule llm-review does (it once passed no
    compiler probe, so a cast to the expression's own type that steers the code was accepted)."""
    HEAD = ("namespace Ns { struct NpcBase { int x; }; }\n"
            "struct Chase { Ns::NpcBase* NthFollower(unsigned int i); };\nextern Chase* g;\n")
    BEFORE = HEAD + "int f(int a, int b) {\n    Ns::NpcBase* first = g->NthFollower(a);\n    return first->x + b;\n}\n"
    AFTER = BEFORE.replace("= g->NthFollower(a)", "= (Ns::NpcBase*)g->NthFollower(a)")

    def reasons(self, steers: bool):
        def probe(text):                          # a stand-in compiler: the wrapped cast compiles (same type)
            if "__typeof__" in text:
                return 100.0
            return 100.0 if not steers or "(Ns::NpcBase*)g" in text else 98.5
        c = FakeCloser(self.BEFORE, lambda t: 100.0)
        c.probe = probe
        e = Eval(self.AFTER, 100.0, 0, rewrites.Symptoms(Counter(), Counter()), 1, {})
        before = UnitScore("u", [FunctionScore("f__Fii", 8, 90.0)])
        return c.final_check(e, self.BEFORE, before)[0].reasons

    FLAG = "cast of a call's result to the type the call already returns (Ns::NpcBase*)g->NthFollower(a)"

    def test_a_cast_of_a_call_to_its_own_type_that_steers_the_code_is_rejected(self):
        self.assertEqual(self.reasons(True), [self.FLAG])

    def test_one_without_effect_is_rejected_too(self):
        self.assertEqual(self.reasons(False), [self.FLAG])           # a no-op on a call only steers: never handed back


class TidyTest(unittest.TestCase):
    """What two moves together leave behind goes, but only when the function's code stays the same."""
    SRC = ("int f(int a, int b) {\n    int spare;\n    __typeof__(a * b) t0 = a * b;\n    int x = t0 + 1;\n"
           "    __typeof__(a * b) t1 = a * b;\n    return x + t1;\n}\n")
    START = "int f(int a, int b) {\n    int spare;\n    spare = a * b;\n    int x = spare + 1;\n    return x + spare;\n}\n"

    def closer(self, code_of):
        c = FakeCloser(self.START, lambda t: 99.0)
        plain = c.evaluate

        def evaluate(text, slot):
            e = plain(text, slot)
            e.code = code_of(text)
            return e
        c.evaluate = evaluate
        return c

    def test_edits_that_keep_the_code_are_kept(self):
        c = self.closer(lambda text: "same")
        got = c.tidy(c.evaluate(self.SRC, 0), self.START)
        self.assertEqual(got.text, "int f(int a, int b) {\n    __typeof__(a * b) t0 = a * b;\n    int x = t0 + 1;\n    return x + t0;\n}\n")
        self.assertEqual(got.percent, 99.0)

    def test_an_edit_that_changes_the_code_is_not(self):
        c = self.closer(lambda text: "merged" if "t1" not in text else "copies")       # merging the copies moves code
        got = c.tidy(c.evaluate(self.SRC, 0), self.START)
        self.assertIn("t1 = a * b", got.text)                                          # the copies stay
        self.assertNotIn("int spare", got.text)                                        # the dead declaration still goes

    def test_without_a_code_hash_nothing_is_touched(self):
        c = FakeCloser(self.START, lambda t: 99.0)
        e = c.evaluate(self.SRC, 0)
        self.assertIs(c.tidy(e, self.START), e)


class HelperTest(unittest.TestCase):
    def test_sample_is_a_stable_spread(self):
        items = [(f"u{i}", f"f{i}", 95.0) for i in range(50)]
        self.assertEqual(sample(items, 5), sample(list(reversed(items)), 5))
        self.assertEqual(len(sample(items, 5)), 5)

    def test_source_diff(self):
        got = source_diff("a\nb\nc\n", "a\nB\nc\n", "src/u.cpp")
        self.assertEqual(got[:2], ["--- src/u.cpp", "+++ src/u.cpp (closed)"])
        self.assertIn("-b", got)
        self.assertIn("+B", got)

    def test_baseline_uses_only_the_old_moves(self):
        self.assertEqual(set(closecmd.BASELINE_RULES) - set(rewrites.BY_NAME), set())


class HeldSetTests(unittest.TestCase):
    def test_released_sets_do_not_hold_but_others_do(self):
        frozen = {("u", "f"): "gate-lora2", ("u", "g"): "heldout", ("u", "h"): "near-sample-60"}
        thaw = ("gate-lora2", "near-sample-60")                             # an explicit --thaw
        self.assertIsNone(closecmd.held_set(frozen, "u", "f", thaw=thaw))
        self.assertIsNone(closecmd.held_set(frozen, "u", "h", thaw=thaw))
        self.assertEqual(closecmd.held_set(frozen, "u", "f"), "gate-lora2")  # default 2026-11-18: nothing thawed
        self.assertEqual(closecmd.held_set(frozen, "u", "g"), "heldout")    # never landed
        self.assertIsNone(closecmd.held_set(frozen, "u", "x"))
        self.assertEqual(closecmd.held_set(frozen, "u", "f", thaw=()), "gate-lora2")


class ReadPairsTests(unittest.TestCase):
    def test_from_accepts_pairs_results_and_frozen_sets(self):
        self.assertEqual(closecmd.read_pairs([["u", "f"]]), [("u", "f")])
        self.assertEqual(closecmd.read_pairs([{"unit": "u", "fn": "f", "exact": False}]), [("u", "f")])
        self.assertEqual(closecmd.read_pairs({"frozen": 1, "functions": [{"unit": "u", "function": "f"}]}),
                         [("u", "f")])



class SourceChangedDuringRunTest(unittest.TestCase):
    """close searches on copies of the source as it was at the start: an edit made meanwhile is reported, and
    --apply does not write over it."""

    def setUp(self):
        import tempfile
        from tests.helpers import make_project
        self._tmp = tempfile.TemporaryDirectory()
        self.cfg = make_project(Path(self._tmp.name), files={
            "src/air/wing.cpp": '#include "air/wing.h"\nint flap() { return 1; }\n',
            "include/air/wing.h": "int flap();\n"})
        self.unit = {"name": "main/air/wing", "metadata": {"source_path": "src/air/wing.cpp"}}

    def tearDown(self):
        self._tmp.cleanup()

    def close(self, during, apply=True):
        from unittest import mock
        cfg, lines = self.cfg, []

        class FakeCloser:
            def __init__(self, *a, **k):
                self.text = None

            def run(self):
                start = (cfg.root / "src/air/wing.cpp").read_text()
                during()
                return closecmd.Result("main/air/wing", "flap", 90.0, 100.0, exact=True, compiles=3, secs=2.0,
                                       text=start.replace("return 1;", "return 2 - 1;"))
        with mock.patch.object(closecmd, "Closer", FakeCloser):
            res = closecmd.close_one(cfg, self.unit, "flap", closecmd.Options(), apply, log=lines.append)
        return res, "\n".join(lines)

    def test_no_edit_no_warning_and_the_result_is_applied(self):
        res, out = self.close(lambda: None)
        self.assertNotIn("warning", out)
        self.assertTrue(res.applied)
        self.assertIn("return 2 - 1;", (self.cfg.root / "src/air/wing.cpp").read_text())

    def test_an_edit_of_the_source_is_reported_and_never_overwritten(self):
        src = self.cfg.root / "src/air/wing.cpp"
        res, out = self.close(lambda: src.write_text(src.read_text() + "// mine\n"))
        self.assertIn("warning: src/air/wing.cpp changed while close ran", out)
        self.assertIn("NOT applied: writing it would undo the edit made to src/air/wing.cpp", out)
        self.assertIs(res.applied, False)
        self.assertEqual(src.read_text(), '#include "air/wing.h"\nint flap() { return 1; }\n// mine\n')

    def test_an_edit_of_an_included_header_is_reported_too(self):
        header = self.cfg.root / "include/air/wing.h"
        res, out = self.close(lambda: header.write_text("int flap();\nint glide();\n"), apply=False)
        self.assertIn("warning: include/air/wing.h changed while close ran", out)
        self.assertIsNone(res.applied)

    def test_snapshot_sees_content_not_timestamps(self):
        import os
        src = self.cfg.root / "src/air/wing.cpp"
        before = closecmd.snapshot([src, self.cfg.root / "missing.h"])
        os.utime(src, (1, 1))
        self.assertEqual(closecmd.changed_since(before), [])
        (self.cfg.root / "missing.h").write_text("now here\n")
        self.assertEqual(closecmd.changed_since(before), [self.cfg.root / "missing.h"])


class MixDealTest(unittest.TestCase):
    """--moves mix: one candidate per generator in turn, repeats and explored sources skipped."""

    def test_round_robin_no_generator_fills_the_slots(self):
        gens = {"oracle": [("o", "o1", "O1"), ("o", "o2", "O2"), ("o", "o3", "O3")],
                "source": [("s", "s1", "S1")], "solver": [], "table": [("t", "t1", "T1"), ("t", "t2", "T2")]}
        out = closecmd.deal(gens, set(), set(), 5)
        self.assertEqual([x[2] for x in out], ["O1", "S1", "T1", "O2", "T2"])

    def test_skips_seen_and_explored(self):
        gens = {"oracle": [("o", "a", "A"), ("o", "b", "B")], "source": [("s", "a", "A"), ("s", "c", "C")]}
        seen = {"B"}
        out = closecmd.deal(gens, seen, {closecmd._sha("C")}, 10)
        self.assertEqual([x[2] for x in out], ["A"])
        self.assertIn("A", seen)

    def test_order_hook_reorders_only_the_dealt(self):
        gens = {"a": [("x", "1", "1"), ("x", "2", "2")], "b": [("y", "3", "3")]}
        out = closecmd.deal(gens, set(), set(), 2, order=lambda xs: list(reversed(xs)))
        self.assertEqual([x[2] for x in out], ["3", "1"])

    def test_mix_mode_proposals_use_every_generator(self):
        import os
        from unittest import mock
        with mock.patch.dict(os.environ, {"DK_ORACLE": ""}):
            c = FakeCloser("int f(int a, int b) { return a + b; }\n", lambda t: 50.0, moves="mix")
        self.assertIsNone(c.oracle_cmd)                  # no oracle configured: mix still runs (fuzzy % ranks)
        c.generators = lambda e, site: {"oracle": [("oracle:x", "o", "O")], "source": [("copy-modify", "s", "S")],
                                        "solver": [("rank-solver", "r", "R")], "table": [("t", "t", "T")]}
        c.site = lambda e: object()
        out = c.proposals(Eval("", 50.0, 1, rewrites.Symptoms(), None), set())
        self.assertEqual([x[0] for x in out], ["oracle:x", "copy-modify", "rank-solver", "t"])


class FixScoreTest(unittest.TestCase):
    """close --fixes: per-move counts from the search, the found-again score, the status line."""

    def test_the_search_counts_candidates_compiles_and_gains_per_move(self):
        c = FakeCloser("int f(int a, int b) {\n    return a + b;\n}\n", lambda t: 100.0 if "b + a" in t else 90.0)
        r = c.run()
        self.assertTrue(r.exact)
        rule = r.rules[0]
        cands, compiled, gains = r.moves[rule]
        self.assertGreaterEqual(cands, compiled)
        self.assertGreaterEqual(compiled, 1)
        self.assertEqual(gains, 1)
        self.assertLessEqual(sum(v[1] for v in r.moves.values()), r.compiles)   # + probes with the unit's flags

    def test_score_and_table(self):
        rows = [{"exact": True, "rules": ["swap", "swap"], "compiles": 10, "secs": 1800,
                 "moves": {"swap": [5, 4, 2], "named": [3, 3, 0]}},
                {"exact": False, "rules": [], "compiles": 6, "secs": 1800, "moves": {"named": [6, 6, 1]}},
                {"exact": False, "error": "already exact"}]
        sc = closecmd.fix_score(rows, "mix", 4)
        self.assertEqual((sc["found"], sc["n"], sc["not_run"], sc["compiles"]), (1, 2, 2, 16))
        self.assertAlmostEqual(sc["hours"], 1.0)
        self.assertEqual(list(sc["moves"]), ["swap", "named"])          # exacts first
        self.assertEqual(sc["moves"]["swap"], {"candidates": 5, "compiles": 4, "gains": 2, "exacts": 1})
        self.assertEqual(sc["moves"]["named"]["gains"], 1)
        table = closecmd.move_table(sc["moves"])
        self.assertEqual(table[2], "| swap | 5 | 4 | 2 | 1 |")

    def test_status_line_reads_the_standing_score(self):
        import json
        import os
        from unittest import mock
        with tempfile.TemporaryDirectory() as d, mock.patch.dict(os.environ, {"DK_LLM_DATA": d}):
            self.assertIsNone(closecmd.score_line(FakeCfg(Path(d))))
            (Path(d) / closecmd.FIX_SCORE).write_text(json.dumps({"found": 3, "n": 9, "moves_mode": "mix", "time": "t"}))
            self.assertIn("found again 3 of 9", closecmd.score_line(FakeCfg(Path(d))))


if __name__ == "__main__":
    unittest.main()


class OracleKeyLowerBestTest(SourceChangedDuringRunTest):
    """Under the oracle's ranking key the best state can rank above the start with a lower percent."""

    def close_with(self, best, apply_best=True):
        from unittest import mock
        cfg, lines = self.cfg, []

        class FakeCloser:
            def __init__(self, *a, **k):
                self.text = None

            def run(self):
                start = (cfg.root / "src/air/wing.cpp").read_text()
                return closecmd.Result("main/air/wing", "flap", 99.72, best, compiles=60, secs=2.0, best_reasons=[],
                                       labels=["move"], text=start.replace("return 1;", "return 2 - 1;"))
        with mock.patch.object(closecmd, "Closer", FakeCloser):
            res = closecmd.close_one(cfg, self.unit, "flap", closecmd.Options(), False, log=lines.append,
                                     apply_best=apply_best)
        return res, "\n".join(lines)

    def test_a_lower_best_is_never_worded_as_a_gain_nor_applied(self):
        res, out = self.close_with(99.56)
        self.assertIn("better by rules, lower by percent (99.56%, start 99.72%", out)
        self.assertNotIn("best 99.56% (was", out)
        self.assertNotIn("applied to", out)
        self.assertNotIn("best source written", out)
        self.assertIn("return 1;", (self.cfg.root / "src/air/wing.cpp").read_text())

    def test_a_higher_best_keeps_the_plain_line(self):
        res, out = self.close_with(99.80, apply_best=False)
        self.assertIn("flap: best 99.80% (was 99.72%, 60 compiles, 2.0 s) with move", out)

    test_no_edit_no_warning_and_the_result_is_applied = None      # the parent's setUp only, not its tests
    test_an_edit_of_the_source_is_reported_and_never_overwritten = None
    test_an_edit_of_an_included_header_is_reported_too = None
    test_snapshot_sees_content_not_timestamps = None


class TempsFallbackTest(unittest.TestCase):
    def test_a_start_that_fails_with_temp_origins_is_compiled_again_without_them(self):
        c = FakeCloser(SRC, lambda t: 90.0)
        calls = []
        plain = FakeCloser.evaluate

        def evaluate(text, slot):
            calls.append(c.temps)
            return None if c.temps else plain(c, text, slot)
        c.evaluate, c.temps = evaluate, True
        r = c.run()
        self.assertEqual(calls[:2], [True, False])
        self.assertFalse(r.error)
        self.assertEqual(r.start, 90.0)
