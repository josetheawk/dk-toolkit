"""dk diff's playbook hints: symptom rows parsed from the playbook tables and matched against an aligned diff."""

import tempfile
import unittest
from pathlib import Path

from tools.dk.platforms.gc_mwcc import symptomrows as sr
from tools.dk.platforms.gc_mwcc.diffcmd import names_unit, pick_function

PLAYBOOK = """\
# Matching

| asm symptom | source idiom |
|---|---|
| `addi; add` where ours reassociates to `add; addi` | Plain `a + b + K`, not `a + (b + K)` |
| `cmplwi` vs `cmpwi` against 0 | The field is unsigned vs signed |
| `fcmpu f, 0` vs `fcmpu 0, f` | `if (f)` vs `f != 0.0f` |
| `stbx` (a recomputed base) where the target does `add; stb` | A hoisted base local |
| `cmplwi r, 0` followed by `ble`/`bgt` where ours has `beq`/`bne` | The operand is a pointer: `p > (void*)0` |
| `x * 0.5f` with `x` loaded before the constant | `x / 2.0f` |
| Stores in reverse order | Chained assignment `a = b \\| c` |

| other table | notes |
|---|---|
| `add` vs `sub` | not a symptom table |
"""


def ins(text, diff=None):
    mnemonic, _, rest = text.partition(" ")
    parts = [{"opcode": {"mnemonic": mnemonic}}] + [{"arg": {"opaque": a.strip()}} for a in rest.split(",") if a.strip()]
    e = {"instruction": {"formatted": text, "parts": parts}}
    if diff:
        e["diff_kind"] = diff
    return e


def pair(target, ours):
    """Aligned rows: (target text, ours text); a pair that differs is marked on both sides."""
    t = [ins(a, None if a == b else "DIFF_REPLACE") if a else {"diff_kind": "DIFF_INSERT"} for a, b in zip(target, ours)]
    o = [ins(b, None if a == b else "DIFF_REPLACE") if b else {"diff_kind": "DIFF_DELETE"} for a, b in zip(target, ours)]
    return t, o


class RowsTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        root = Path(self._tmp.name)
        (root / "playbook").mkdir()
        (root / "playbook" / "matching.md").write_text(PLAYBOOK)
        self.rows = sr.load_rows(root / "playbook", root)

    def tearDown(self):
        self._tmp.cleanup()

    def test_only_symptom_tables_are_read_and_wordings_parsed(self):
        self.assertEqual(len(self.rows), 7)
        by = {r.symptom.split("`")[1] if "`" in r.symptom else r.symptom: r for r in self.rows}
        self.assertEqual((by["addi; add"].first, by["addi; add"].second, by["addi; add"].first_is),
                         ([[["addi", "add"]]], [[["add", "addi"]]], "target"))
        self.assertEqual(by["cmplwi"].first_is, "either")
        self.assertEqual((by["stbx"].first_is, by["stbx"].second), ("ours", [[["add", "stb"]]]))
        self.assertEqual(by["cmplwi r, 0"].first, [[["cmplwi"]], [["ble"], ["bgt"]]])       # `X`/`Y`: either
        self.assertIsNone(by["x * 0.5f"].first)                                             # source text, not instructions
        self.assertIsNone(by["Stores in reverse order"].first)
        self.assertEqual(by["Stores in reverse order"].idiom, "Chained assignment `a = b | c`")
        self.assertEqual((self.rows[0].path, self.rows[0].line), ("playbook/matching.md", 5))

    def hits(self, target, ours):
        t, o = pair(target, ours)
        return [r.symptom.split("`")[1] for r in self.rows if sr.fits(r, t, o)]

    def test_a_sequence_must_be_on_the_right_side_at_a_differing_row(self):
        same = ["lwz r3, 0(r4)", "blr"]
        self.assertEqual(self.hits(["addi r5, r4, 8", "add r3, r5, r6"] + same, ["add r5, r4, r6", "addi r3, r5, 8"] + same),
                         ["addi; add"])
        # the other way round is not what the row says (ours has the target's form)
        self.assertEqual(self.hits(["add r5, r4, r6", "addi r3, r5, 8"] + same, ["addi r5, r4, 8", "add r3, r5, r6"] + same), [])
        # the sequence in rows that do not differ is not a symptom
        self.assertEqual(self.hits(["addi r5, r4, 8", "add r3, r5, r6", "li r0, 1"], ["addi r5, r4, 8", "add r3, r5, r6", "li r0, 2"]), [])

    def test_a_vs_row_fits_both_ways_and_names_which(self):
        t, o = pair(["cmplwi r3, 0", "beq 0x10"], ["cmpwi r3, 0", "beq 0x10"])
        row = next(r for r in self.rows if r.symptom.startswith("`cmplwi` vs"))
        self.assertEqual(sr.fits(row, t, o), "target")
        self.assertEqual(sr.fits(row, o, t), "ours")

    def test_one_instruction_against_one_must_face_each_other_in_a_row(self):
        # a cmplwi on one side and a cmpwi on the other in the same stretch, each facing its own kind: registers only
        self.assertEqual(self.hits(["cmplwi r3, 0", "cmpwi r4, 1"], ["cmplwi r5, 0", "cmpwi r6, 1"]), [])
        self.assertEqual(self.hits(["li r0, 1", "cmplwi r3, 0"], ["li r0, 2", "cmpwi r3, 0"]), ["cmplwi"])
        # facing each other in a stretch that is out of step (other operands): not the row's symptom
        self.assertEqual(self.hits(["cmplwi r3, 0"], ["cmpwi r7, 12"]), [])

    def test_one_mnemonic_on_both_sides_needs_the_operands_in_another_order(self):
        self.assertEqual(self.hits(["fcmpu cr0, f1, f0"], ["fcmpu cr0, f0, f1"]), ["fcmpu f, 0"])
        self.assertEqual(self.hits(["fcmpu cr0, f1, f0"], ["fcmpu cr0, f2, f0"]), [])      # another register: not this row

    def test_alternatives_and_lines_printed(self):
        t, o = pair(["cmplwi r3, 0", "ble 0x20"], ["cmplwi r3, 0", "beq 0x20"])
        lines = sr.hints(self.rows, t, o)
        self.assertEqual(len(lines), 2)
        self.assertIn("playbook: `cmplwi r, 0` followed by `ble`/`bgt` where ours has `beq`/`bne`", lines[0])
        self.assertIn("-> The operand is a pointer: `p > (void*)0`  (playbook/matching.md:9)", lines[1])
        self.assertEqual(sr.hints(self.rows, *pair(["blr"], ["blr"])), [])


class PickFunctionTest(unittest.TestCase):
    NAMES = ["draw__4WingFv", "draw__4WingFi", "drawAll__4WingFv", "flap", "flapTwice", "fn_80001000__4WingFv"]

    def test_the_exact_symbol_wins_over_longer_names(self):
        self.assertEqual(pick_function(self.NAMES, "flap"), "flap")
        self.assertEqual(pick_function(self.NAMES, "draw__4WingFv"), "draw__4WingFv")

    def test_a_written_name_or_prefix_must_name_one_function(self):
        self.assertEqual(pick_function(self.NAMES, "fn_80001000"), "fn_80001000__4WingFv")
        self.assertEqual(pick_function(self.NAMES, "drawAll"), "drawAll__4WingFv")
        self.assertEqual(pick_function(self.NAMES, "draw"), ["draw__4WingFv", "draw__4WingFi"])
        self.assertEqual(pick_function(self.NAMES, "flapT"), "flapTwice")
        self.assertEqual(pick_function(self.NAMES, "glide"), [])
        self.assertIsNone(pick_function(self.NAMES, None))

    def test_a_unit_query_is_not_a_function(self):
        unit = {"name": "main/air/Wing", "metadata": {"source_path": "src/air/Wing.cpp"}}
        for q in ("main/air/Wing", "air/Wing", "src/air/Wing.cpp", "air/Wing.cpp"):
            self.assertTrue(names_unit(unit, q), q)
        self.assertFalse(names_unit(unit, "flap"))


if __name__ == "__main__":
    unittest.main()
