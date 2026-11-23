"""dk coach: facts -> diagnosis class and ordered recipes (coach.py), the progress ledger, and the search
commands' time cap (Closer.evaluate_all) and job default (regs --write)."""

import os
import time
import unittest
from types import SimpleNamespace
from unittest import mock

from tools.dk.platforms.gc_mwcc import coach
from tools.dk.platforms.gc_mwcc.closecmd import Closer, Options
from tools.dk.platforms.gc_mwcc.jobs import resolve


def local(name):
    return {"name": name, "kind": "local", "index": 1}


def param(name):
    return {"name": name, "kind": "param", "index": 2}


def temp(index, phase, **origin):
    return {"name": f"@{index}", "kind": "fe-temp", "index": index, "origin": dict(origin, phase=phase)}


def code(index):
    return {"name": None, "kind": "temp", "index": index}


def rule(a, b, cell="cross-tier"):
    return {"cls": "gpr", "cell": cell, "flip": True, "before": a, "after": b, "levers": ["solver lever text"]}


def reach(reachable=True, order_exact=True, rules=1, **extra):
    return dict({"analysis": {"classes": {"gpr": {"reachable": reachable, "wrong": 3, "reason": "stuck",
                                                   "rules": [{}] * rules}}},
                 "forced": {"order": {"exact": order_exact}, "target colours": {"exact": True}}}, **extra)


def names(recipes):
    return [r.name for r in recipes]


class RuleRecipes(unittest.TestCase):
    def test_two_locals_are_a_declaration_order(self):
        r = coach.rule_recipes(rule(local("r"), local("n"), "decl-order"), False, "u", "f")
        self.assertEqual(names(r), ["decl-order"])
        self.assertIn("regs --write u f --apply", r[0].auto)

    def test_param_before_local_is_a_reused_parameter_then_a_converted_local(self):
        r = coach.rule_recipes(rule(param("load"), local("file")), False)
        self.assertEqual(names(r), ["param-reuse", "handle-local"])
        self.assertIn("owner ruling", r[1].review)

    def test_local_before_an_inline_object_lifts_the_helper_local(self):
        e = rule(local("r"), temp(40, "front", role="local", inline="sndFindOwn"))
        self.assertEqual(names(coach.rule_recipes(e, False)), ["lift-local", "inline-depth"])
        cpp = coach.rule_recipes(e, True)
        self.assertEqual(names(cpp), ["lift-local", "ref-fill", "inline-depth"])      # references only in C++
        self.assertIn("sndFindOwn", cpp[0].edit)
        self.assertIn("--max-seconds", cpp[0].auto)

    def test_two_objects_of_one_expansion_swap_the_helper_declarations(self):
        e = rule(temp(1, "front", role="local", inline="H"), temp(2, "front", role="local", inline="H"), "temp-temp")
        self.assertEqual(names(coach.rule_recipes(e, False)), ["helper-decl-order"])

    def test_objects_of_two_inlines_change_the_expansion_depth(self):
        e = rule(temp(1, "front", role="local", inline="Velocity"), temp(2, "front", role="local", inline="Track"),
                 "temp-temp")
        r = coach.rule_recipes(e, False)
        self.assertEqual(names(r), ["inline-depth"])
        self.assertIn("Velocity", r[0].edit)

    def test_cse_temp_against_a_code_value_is_the_handle_helper(self):
        self.assertEqual(names(coach.rule_recipes(rule(temp(264, "cse0"), code(9), "temp-temp"), False)), ["handle-local"])

    def test_a_later_cse_temp_is_named_as_a_local(self):
        e = rule(temp(770, "cse1", line=981), temp(768, "cse0", line=981, first_line=978), "temp-temp")
        r = coach.rule_recipes(e, False)
        self.assertEqual(names(r)[:2], ["name-read", "retype-proto"])
        self.assertIn("line 978", r[0].edit)

    def test_a_propagation_or_split_temp_is_assigned_in_its_condition(self):
        r = coach.rule_recipes(rule(local("lp"), temp(5, "late")), False)
        self.assertEqual(names(r)[:2], ["cond-assign", "own-variable"])

    def test_a_cse_temp_before_an_inline_object_fills_the_callers_variable(self):
        e = rule(temp(90, "cse0", line=30, first_line=28), temp(60, "front", role="result", inline="NameHash"), "temp-temp")
        self.assertEqual(names(coach.rule_recipes(e, True)), ["lift-local", "ref-fill", "inline-depth"])

    def test_a_cse_temp_before_a_propagation_temp_checks_the_hidden_conversion(self):
        e = rule(temp(375, "cse0", line=129, first_line=125), temp(348, "prop0"), "temp-temp")
        self.assertEqual(names(coach.rule_recipes(e, True)), ["cond-assign", "own-variable", "retype-proto"])

    def test_a_local_before_a_linearize_temp_is_read_through_an_accessor(self):
        r = coach.rule_recipes(rule(local("effect"), temp(47, "linear", line=1176)), False)
        self.assertEqual(names(r), ["accessor-inline", "name-result"])

    def test_a_cse_temp_before_an_inline_argument_is_named_before_the_call(self):
        e = rule(temp(43, "cse1", line=1140), temp(53, "front", role="arg", inline="MulDiv"), "temp-temp")
        self.assertEqual(names(coach.rule_recipes(e, False))[0], "name-arg")

    def test_a_local_before_a_code_value_needs_a_degree_change(self):
        r = coach.rule_recipes(rule(local("kept"), code(139)), True, "u", "f")
        self.assertEqual(names(r), ["degree"])
        self.assertIn("close u f --moves degree --max-seconds", r[0].auto)

    def test_an_unknown_pair_falls_back_to_the_solver_lever(self):
        r = coach.rule_recipes(rule(temp(1, "unroll"), temp(2, "unroll"), "temp-temp"), False)
        self.assertEqual((names(r), r[0].edit), (["solver-lever"], "solver lever text"))


class Detectors(unittest.TestCase):
    def test_the_compilers_abs_against_a_written_out_one(self):
        target = ["srawi r0, r5, 31", "xor r9, r0, r5", "subf r9, r0, r9"]
        ours = ["srawi r6, r5, 31", "xor r0, r6, r5", "subf r6, r6, r0"]
        self.assertEqual(coach.detect_abs(target, ours), 1)
        self.assertIsNone(coach.detect_abs(target, target))

    def test_two_rows_swapped_right_after_a_call(self):
        target = ["bl rand", "lis r0, 0x4330", "clrlwi r3, r3, 16"]
        self.assertEqual(coach.detect_swap_after_call(target, ["bl rand", "clrlwi r3, r3, 16", "lis r0, 0x4330"]), 1)
        self.assertIsNone(coach.detect_swap_after_call(target, target))

    def test_one_constant_loaded_into_another_variable_first(self):
        target = ["li r8, 0x0", "mr r31, r7", "mr r5, r8", "mr r6, r8"]
        ours = ["li r5, 0x0", "mr r31, r7", "mr r6, r5", "mr r8, r5"]
        self.assertEqual(coach.detect_zero_order(target, ours), 0)
        self.assertIsNone(coach.detect_zero_order(target, ["li r9, 0x0", "mr r31, r7", "mr r5, r9", "mr r6, r9"]))

    def test_swapped_prologue_copies(self):
        target = ["stwu r1, -32(r1)", "mr r31, r5", "mr r26, r3"]
        self.assertEqual(coach.detect_prologue_swap(target, ["stwu r1, -32(r1)", "mr r26, r3", "mr r31, r5"]), 1)

    def test_copies_one_side_only(self):
        t, o = coach.copies([{"class": "COALESCE", "target": "mr r5, r9", "ours": ""},
                             {"class": "COALESCE", "target": "", "ours": "fmr f1, f2"},
                             {"class": "REGISTER", "target": "mr r3, r4", "ours": "mr r3, r5"}])
        self.assertEqual((len(t), len(o)), (1, 1))


class Diagnose(unittest.TestCase):
    def test_exact(self):
        self.assertEqual(coach.diagnose({"percent": 100.0}).klass, "exact")

    def test_unaligned_is_a_shape_problem_with_the_idioms_first(self):
        d = coach.diagnose({"percent": 90.0, "aligned": False, "raw": [],
                            "target": ["xor r9, r0, r5", "subf r9, r0, r9"], "ours": ["xor r0, r6, r5", "subf r6, r6, r0"]})
        self.assertEqual((d.klass, names(d.recipes)), ("shape", ["intrinsic-abs"]))

    def test_order_only_works_shape_rules_before_declaration_order(self):
        rules = [rule(local("dt"), local("sumHigh"), "decl-order"),
                 rule(local("r"), temp(40, "front", role="local", inline="H"))]
        d = coach.diagnose({"percent": 99.0, "aligned": True, "reach": reach(rules=2), "rules": rules, "raw": []}, "u", "f")
        self.assertEqual(d.klass, "order-only")
        self.assertEqual(names(d.recipes)[0], "lift-local")
        self.assertEqual(names(d.recipes)[-1], "decl-order")
        self.assertTrue(any("ONE rule at a time" in l for l in d.lines))

    def test_stuck_with_a_copy_only_the_target_has(self):
        raw = [{"class": "COALESCE", "target": "mr r5, r9", "ours": "", "line": None, "row": 7},
               {"class": "REGISTER", "target": "lwz r7, 0(r3)", "ours": "lwz r8, 0(r3)", "line": 12, "row": 8}]
        d = coach.diagnose({"percent": 94.0, "aligned": True, "reach": reach(reachable=False, rules=0), "rules": [],
                            "raw": raw, "forced": 100.0})
        self.assertEqual((d.klass, names(d.recipes)), ("stuck", ["own-variable", "conv-copy"]))
        self.assertIn("line 12", d.recipes[0].why)                      # the neighbour's line stands in
        self.assertIn("order-only", d.stop)

    def test_moved_rows_with_no_lever_are_a_second_scheduling_pass(self):
        raw = [{"class": "SCHEDULE", "target": "stw r5, 0x60(r31)", "ours": "", "line": 9, "row": 46}]
        r = reach(rules=0)
        r["analysis"]["classes"]["gpr"]["wrong"] = 0
        d = coach.diagnose({"percent": 96.0, "aligned": True, "reach": r, "rules": [], "raw": raw,
                            "sched": [{"status": "unmapped", "rows": [46, 46]}]})
        self.assertEqual((d.klass, names(d.recipes)[0]), ("schedule", "own-counter"))
        d = coach.diagnose({"percent": 96.0, "aligned": True, "reach": r, "rules": [], "raw": raw,
                            "sched": [{"levers": ["write `b` before `a` at line 9"], "decide": {"rule": "codegen order"}}]})
        self.assertEqual(names(d.recipes)[0], "sched-lever")

    def test_a_pure_order_swap_is_a_schedule_even_when_the_solver_says_stuck(self):
        raw = [{"class": "SCHEDULE", "target": "addi r4, r4, a@l", "ours": "addi r5, r5, b@l", "line": 86, "row": 3},
               {"class": "SCHEDULE", "target": "addi r5, r5, b@l", "ours": "addi r4, r4, a@l", "line": 86, "row": 4}]
        d = coach.diagnose({"percent": 99.5, "aligned": True, "reach": reach(reachable=False, rules=0), "rules": [],
                            "raw": raw})
        self.assertEqual(d.klass, "schedule")

    def test_spill_path_goes_to_the_stronger_model(self):
        d = coach.diagnose({"percent": 97.0, "aligned": True, "reach": reach(spill_path=True), "rules": [], "raw": []})
        self.assertEqual((d.klass, d.recipes), ("spill", []))
        self.assertIn("STOP", d.stop)

    def test_the_output_stays_short(self):
        rules = [rule(local(f"a{k}"), temp(k, "front", role="local", inline=f"H{k}")) for k in range(8)]
        d = coach.diagnose({"percent": 95.0, "aligned": True, "reach": reach(rules=8), "rules": rules, "raw": []}, "u", "f")
        out = coach.render("f", "u", 95.0, d)
        self.assertLessEqual(len(out), 45)
        self.assertTrue(any("more (`--all`)" in l for l in out))


class Ledger(unittest.TestCase):
    def step(self, history, source, sig, klass="order-only"):
        d = coach.Diagnosis(klass, "", signature=[klass] + sig)
        return coach.ledger_step(history, source, d, 99.0)

    def test_fewer_rules_is_progress_whatever_the_percent(self):
        h, line = self.step([], "s0", ["gpr/x/a>b", "gpr/x/c>d"])
        self.assertIn("first run", line)
        h, line = self.step(h, "s1", ["gpr/x/a>b"])
        self.assertIn("rules 2 -> 1 (BETTER", line)
        h, line = self.step(h, "s2", ["gpr/x/a>b", "gpr/x/c>d", "gpr/x/e>f"])
        self.assertIn("worse: undo", line)

    def test_the_same_source_is_not_a_step(self):
        h, _ = self.step([], "s0", ["gpr/x/a>b"])
        h2, line = self.step(h, "s0", ["gpr/x/a>b"])
        self.assertEqual((len(h2), "same source" in line), (1, True))

    def test_three_edits_without_a_change_say_stop(self):
        h, _ = self.step([], "s0", ["gpr/x/a>b"])
        for k in (1, 2):
            h, line = self.step(h, f"s{k}", ["gpr/x/a>b"])
            self.assertNotIn("STOP", line)
        h, line = self.step(h, "s3", ["gpr/x/a>b"])
        self.assertIn("STOP", line)

    def test_a_class_change_is_reported(self):
        h, _ = self.step([], "s0", ["why"], "stuck")
        _h, line = self.step(h, "s1", ["gpr/x/a>b"])
        self.assertIn("class stuck -> order-only", line)


class Triage(unittest.TestCase):
    def test_one_rule_order_only_first_spill_last(self):
        auto = [coach.Recipe("decl-order", "", "", auto="./dk regs --write u f --apply")]
        hand = [coach.Recipe("name-read", "", "")]
        keys = {"one": coach.triage_key("order-only", 1, hand), "one-auto": coach.triage_key("order-only", 1, auto),
                "five": coach.triage_key("order-only", 5, hand), "stuck": coach.triage_key("stuck", 0, hand),
                "spill": coach.triage_key("spill", 0, [])}
        self.assertEqual(sorted(keys, key=keys.get), ["one-auto", "one", "five", "stuck", "spill"])

    def test_the_line_names_class_rules_and_first_recipe(self):
        d = coach.Diagnosis("order-only", "", recipes=[coach.Recipe("name-read", "", "")],
                            signature=["order-only", "gpr/temp-temp/a>b"])
        self.assertIn("order-only", coach.triage_line("f", "u", 96.73, d))
        self.assertIn("rules 1", coach.triage_line("f", "u", 96.73, d))
        self.assertIn("first: name-read", coach.triage_line("f", "u", 96.73, d))


class SchedHint(unittest.TestCase):
    def test_rows_no_record_explains_point_at_the_second_pass(self):
        from tools.dk.platforms.gc_mwcc import schedcmd
        out = schedcmd.render([{"rows": [46, 46], "status": "unmapped"}])
        self.assertIn("no scheduler record", out[0])
        self.assertIn("own counter", out[1])


class Caps(unittest.TestCase):
    def closer(self, max_seconds):
        c = object.__new__(Closer)
        c.opts, c.cfg = Options(jobs=1, max_seconds=max_seconds), None
        c.deadline = time.monotonic() + max_seconds if max_seconds else None
        c.timed_out = False
        c.calls = []
        c.evaluate = lambda text, slot: c.calls.append(text) or text
        return c

    def test_past_the_time_cap_no_compile_starts(self):
        c = self.closer(5)
        self.assertEqual(c.evaluate_all(["a", "b"]), ["a", "b"])
        c.deadline = time.monotonic() - 1
        self.assertEqual(c.evaluate_all(["c", "d"]), [None, None])
        self.assertTrue(c.timed_out)
        self.assertEqual(c.calls, ["a", "b"])

    def test_no_cap_by_default(self):
        c = self.closer(0)
        self.assertEqual(c.evaluate_all(["a"]), ["a"])
        self.assertFalse(c.timed_out)

    def test_write_takes_the_environments_jobs_and_at_most_two_by_default(self):
        cfg = SimpleNamespace(platform_options={})
        with mock.patch.dict(os.environ, {"DK_JOBS": "1"}):
            self.assertEqual(resolve(0, cfg, cap=2), 1)
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("DK_JOBS", None)
            with mock.patch("os.getloadavg", return_value=(0.0, 0.0, 0.0)), mock.patch("os.cpu_count", return_value=16):
                self.assertEqual(resolve(0, cfg, cap=2), 2)


if __name__ == "__main__":
    unittest.main()


class ProbeCap(unittest.TestCase):
    """The probe recipe's auto command shows its time cap, and regs --write always ends with one result line."""

    def test_computed_autos_show_the_probe_cap(self):
        e = rule(local("r"), temp(40, "front", role="local", inline="H"))
        r = coach.rule_recipes(e, False, "u", "f")
        self.assertIn(f"--computed --max-seconds {coach.PROBE_SECONDS}", r[0].auto)
        self.assertEqual(coach.PROBE_SECONDS, 120)

    def test_result_line_says_what_was_found_or_nothing(self):
        from tools.dk.core.command import MISMATCH, OK
        from tools.dk.platforms.gc_mwcc.regwrite import key_text, result_line
        self.assertEqual(result_line(MISMATCH, {"compiles": 37, "seconds": 120.4, "timed_out": True}),
                         "result: nothing found in 37 compiles, 120 s (time cap reached)")
        best = SimpleNamespace(right=5, shape_rows=1, sat=3, wrong=2, percent=98.5)
        line = result_line(MISMATCH, {"compiles": 12, "seconds": 30, "best_key": key_text(best), "labels": ["decl a"],
                                      "start_key": "shape 2, sat 1, wrong 4, 97.00%"})
        self.assertTrue(line.startswith("result: best key found: shape 1, sat 3, wrong 2, 98.50% (decl a;"), line)
        self.assertIn("12 compiles, 30 s", line)
        self.assertTrue(result_line(OK, {"exact": True, "labels": ["x"], "compiles": 4, "seconds": 9}).startswith(
            "result: EXACT (x) in 4 compiles"))
        self.assertIn("stopped on an error", result_line(None, {}))
        self.assertEqual(key_text(SimpleNamespace(right=None, percent=91.0)), "91.00%")
