import json
import unittest

from tools.dk.platforms.gc_mwcc import llmpick

SRC = "int f(int a) {\n    int b = a + 1;\n    int c = a * 2;\n    return b + c;\n}\n"


def variant(old: str, new: str) -> str:
    return SRC.replace(old, new)


class MenuTest(unittest.TestCase):
    def gens(self):
        return {"oracle": [("oracle:order", "c first", variant("    int b = a + 1;\n    int c = a * 2;\n",
                                                                "    int c = a * 2;\n    int b = a + 1;\n"))],
                "table": [("operand-swap", f"swap {k}", variant("b + c", f"c + b /*{k}*/")) for k in range(6)],
                "source": [("expr-not-local", "inline c", variant("    int c = a * 2;\n", "").replace("b + c", "b + a * 2"))]}

    def test_grouped_by_cause_capped_and_hunked(self):
        items = llmpick.menu(self.gens(), SRC, set())
        rules = [i.rule for i in items]
        self.assertEqual(rules.count("operand-swap"), llmpick.PER_CAUSE)
        self.assertEqual(rules[0], "oracle:order")
        self.assertEqual(rules, sorted(rules, key=lambda r: [x for x in dict.fromkeys(rules)].index(r)))  # causes kept together
        swap = next(i for i in items if i.rule == "operand-swap")
        self.assertEqual(swap.search, "    return b + c;\n")
        self.assertIn("c + b", swap.replace)

    def test_seen_edits_left_out(self):
        g = self.gens()
        seen = {g["oracle"][0][2]}
        self.assertNotIn("oracle:order", [i.rule for i in llmpick.menu(g, SRC, seen)])

    def test_prompt_numbers_every_edit_with_its_cause(self):
        items = llmpick.menu(self.gens(), SRC, set())
        text = llmpick.prompt(SRC, ["3 instruction rows differ"], items, 97.5)[0]["content"]
        self.assertIn(f"{len(items)}. ", text)
        self.assertIn("Cause [operand-swap]", text)
        self.assertIn("97.50%", text)


class ReplyTest(unittest.TestCase):
    def test_parse(self):
        self.assertEqual(llmpick.parse('{"pick": 2}', 3).pick, 1)
        self.assertTrue(llmpick.parse('{"pick": 9}', 3).error)
        t = llmpick.parse(json.dumps({"search": "b + c", "replace": "c + b"}), 3)
        self.assertEqual(t.edit, ("b + c", "c + b"))
        self.assertTrue(llmpick.parse("pick two", 3).error)

    def test_schema_allows_only_menu_numbers(self):
        s = llmpick.schema(4)
        self.assertEqual(s["anyOf"][0]["properties"]["pick"]["enum"], [1, 2, 3, 4])

    def test_apply_edit_needs_one_occurrence_in_the_definition(self):
        lo, hi = SRC.index("{"), len(SRC)
        self.assertEqual(llmpick.apply_edit(SRC, lo, hi, "b + c", "c + b"), SRC.replace("b + c", "c + b"))
        self.assertIsNone(llmpick.apply_edit(SRC, lo, hi, "a", "x"))

    def test_random_picker_is_seeded(self):
        items = llmpick.menu(MenuTest().gens(), SRC, set())
        a = [llmpick.RandomPicker("s")(SRC, [], items, 90.0).pick for _ in range(1)]
        self.assertEqual(a, [llmpick.RandomPicker("s")(SRC, [], items, 90.0).pick])

    def test_model_picker_sends_schema_and_think_off(self):
        sent = {}

        class Client:
            def _call(self, path, body):
                sent.update(body)
                return {"message": {"content": '{"pick": 1}'}, "total_duration": 2e9, "eval_count": 3}
        p = llmpick.ModelPicker(Client(), "m")
        items = llmpick.menu(MenuTest().gens(), SRC, set())
        t = p(SRC, [], items, 90.0)
        self.assertEqual((t.pick, t.secs), (0, 2.0))
        self.assertIs(sent["think"], False)
        self.assertIn("anyOf", sent["format"])


class FreeEditTest(unittest.TestCase):
    def test_parse_edits_keeps_distinct_well_formed_blocks(self):
        reply = ("<think>maybe</think>\n"
                 "<<<<<<< SEARCH\n    return b + c;\n=======\n    return c + b;\n>>>>>>> REPLACE\n"
                 "<<<<<<< SEARCH\n    return b + c;\n=======\n    return c + b;\n>>>>>>> REPLACE\n"
                 "<<<<<<< SEARCH\n    int b = a + 1;\n=======\n    int b = a + 1;\n>>>>>>> REPLACE\n"
                 "<<<<<<< SEARCH\n    int c = a * 2;\n=======\n    int c = 2 * a;\n>>>>>>> REPLACE\n")
        edits = llmpick.parse_edits(reply, 4)
        self.assertEqual(edits, [("    return b + c;", "    return c + b;"), ("    int c = a * 2;", "    int c = 2 * a;")])
        self.assertEqual(len(llmpick.parse_edits(reply, 1)), 1)
        self.assertEqual(llmpick.parse_edits("no blocks", 4), [])
        self.assertEqual(llmpick.blocks(reply, 4)[1], 1)                     # the block that changes nothing

    def test_whole_definition_fences_count_when_there_is_no_block(self):
        new = SRC.replace("b + c", "c + b")
        reply = f"Swap them:\n```cpp\n{new}```\nor keep it:\n```cpp\n{SRC}```\n```cpp\nint g();\n```"
        edits, noop = llmpick.blocks(reply, 4, SRC)
        self.assertEqual((edits, noop), ([(SRC, new)], 1))

    def test_prompt_has_rows_history_and_siblings(self):
        msgs = llmpick.free_prompt(SRC, 97.5, ["  addi r3 | addi r4  arg"], ["2 instruction rows differ"],
                                   "## siblings\nint g() {}", [("`a` -> `b`", "96.00% (not better: reverted)")], 5)
        system, user = msgs[0]["content"], msgs[1]["content"]
        self.assertIn("up to 5", system)
        for part in ("97.50%", "addi r3 | addi r4", "2 instruction rows differ", "## siblings", "not better: reverted"):
            self.assertIn(part, user)

    def test_free_editor_sends_think_flag_and_counts_tokens(self):
        sent = {}

        class Client:
            def _call(self, path, body):
                sent.update(body)
                return {"message": {"content": "<<<<<<< SEARCH\nb + c\n=======\nc + b\n>>>>>>> REPLACE"},
                        "total_duration": 3e9, "eval_count": 20, "eval_duration": 2e9, "prompt_eval_count": 100}
        ed = llmpick.picker_for("model:m", "s", free=True, edits=3)
        ed.client = Client()
        t = ed(SRC, 90.0, [], [], "", [], seed=7)
        self.assertEqual((t.edits, t.secs, t.tokens, t.prompt_tokens, t.tps), ([("b + c", "c + b")], 3.0, 20, 100, 10.0))
        self.assertIs(sent["think"], False)
        self.assertEqual(sent["options"]["seed"], 7)
        self.assertNotIn("format", sent)
        self.assertNotIn("num_gpu", sent["options"])
        self.assertEqual(llmpick.picker_for("model:m", "s", free=True, num_gpu=20).options["num_gpu"], 20)

    def test_free_edit_needs_a_model(self):
        with self.assertRaises(ValueError):
            llmpick.picker_for("random", "s", free=True)

    def test_empty_reply_is_an_error(self):
        class Client:
            def _call(self, path, body):
                return {"message": {"content": "I would swap b and c."}}
        t = llmpick.FreeEditor(Client(), "m")(SRC, 90.0, [], [], "", [])
        self.assertIn("no SEARCH", t.error)
        self.assertEqual(t.edits, [])


class FreePhaseTest(unittest.TestCase):
    """closecmd.Closer.free_phase on a fake compiler: the score is the number of `c + b` in the source."""

    def closer(self, replies, budget=600, pick_budget=0, turns=3):
        from pathlib import Path
        from tools.dk.platforms.gc_mwcc import closecmd, rewrites

        def ev(text, slot=0):
            pct = 100.0 if "c + b" in text and "2 * a" in text else 99.0 if "c + b" in text else 90.0
            return closecmd.Eval(text, pct, int(100 - pct), rewrites.Symptoms(), None)

        class Model:
            name, free = "model:m", True

            def __init__(self):
                self.seen = []

            def __call__(self, definition, percent, rows, diag, siblings, history, seed=0):
                self.seen.append((percent, list(history)))
                return llmpick.FreeTurn(edits=llmpick.parse_edits(replies.pop(0) if replies else "", 6))
        c = object.__new__(closecmd.Closer)
        c.opts = closecmd.Options(budget=budget, picker=Model(), pick_turns=turns, pick_budget=pick_budget)
        c.cfg, c.unit, c.symbol, c.work, c.log = None, {"name": "u"}, "f", Path("/nonexistent"), lambda s: None
        c.evaluate_all = lambda texts: [ev(t) for t in texts]
        c.final_check = lambda r, text, before: (closecmd.Verdict([], ("clean", [])), r.text)
        c.device_free = lambda start, r, res: True
        return c, ev

    @staticmethod
    def block(old, new):
        return f"<<<<<<< SEARCH\n{old}\n=======\n{new}\n>>>>>>> REPLACE\n"

    def test_best_kept_history_fed_back_and_exact_judged(self):
        from tools.dk.platforms.gc_mwcc import closecmd
        replies = [self.block("    return b + c;", "    return c + b;") + self.block("nothing here", "x"),
                   self.block("    int c = a * 2;", "    int c = 2 * a;")]
        c, ev = self.closer(replies)
        start = ev(SRC)
        res = closecmd.Result("u", "f", 90.0, 90.0)
        best, exact, _i = c.free_phase(start, SRC, None, res, {SRC}, [], 1, [])
        self.assertIsNotNone(exact)
        self.assertTrue(res.exact)
        self.assertEqual(res.compiles, 2)                          # the inexact SEARCH is not compiled
        seen = c.opts.picker.seen
        self.assertEqual(seen[1][0], 99.0)                         # turn 2 starts from the kept best
        self.assertTrue(any("not applied" in r for _a, r in seen[1][1]))
        self.assertTrue(any("the new best" in r for _a, r in seen[1][1]))

    def test_pick_budget_caps_compiles(self):
        from tools.dk.platforms.gc_mwcc import closecmd
        replies = [self.block("    return b + c;", "    return c + b;") + self.block("    int b = a + 1;", "    int b = 1 + a;")]
        c, ev = self.closer(replies, pick_budget=1)
        res = closecmd.Result("u", "f", 90.0, 90.0)
        best, exact, _i = c.free_phase(ev(SRC), SRC, None, res, {SRC}, [], 1, [])
        self.assertEqual(res.compiles, 1)
        self.assertIsNone(exact)
        self.assertEqual(best.percent, 99.0)


if __name__ == "__main__":
    unittest.main()
