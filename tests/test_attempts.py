import os
import tempfile
import unittest
from pathlib import Path

from tools.dk.core import attempts


class AttemptMemoTest(unittest.TestCase):
    def setUp(self):
        self.was = os.environ.pop("DK_ATTEMPTS", None)        # `dk test` turns the memo off for every other test
        self.tmp = tempfile.TemporaryDirectory()
        self.main = Path(self.tmp.name) / "repo"
        (self.main / ".git" / "worktrees" / "a1").mkdir(parents=True)
        self.tree = self.main / "worktrees" / "a1"
        self.tree.mkdir(parents=True)
        (self.tree / ".git").write_text(f"gitdir: {self.main / '.git' / 'worktrees' / 'a1'}\n")

    def tearDown(self):
        self.tmp.cleanup()
        if self.was is not None:
            os.environ["DK_ATTEMPTS"] = self.was

    def test_a_worktree_writes_what_the_main_checkout_and_other_worktrees_read(self):
        a = "int f(int a) {\n    return a + 1;\n}"
        n = attempts.record(self.tree, "f__Fi", "try", [{"definition": a, "percent": 98.7, "what": "a + 1"},
                                                        {"definition": "int f(int a) { return 1 + a; }", "percent": None, "what": "does not compile"}], 97.0)
        self.assertEqual(n, 2)
        self.assertEqual(attempts.path(self.tree, "f__Fi"), self.main / "build" / "dk" / "attempts" / "f__Fi.jsonl")
        rows = attempts.load(self.main, "f__Fi")
        self.assertEqual([(r["worktree"], r["tool"], r["percent"], r["base"]) for r in rows], [("a1", "try", 98.7, 97.0), ("a1", "try", None, 97.0)])
        # the same definition, spaced differently, is the same attempt
        again = attempts.seen(rows)[attempts.key("int f(int a) {  return a + 1; }")]
        self.assertIn("tried before: a1", attempts.tried(again))
        self.assertIn("98.70%", attempts.tried(again))
        attempts.record(self.main, "f__Fi", "close", [{"definition": a, "percent": 99.5, "what": "swap"}])
        best = attempts.seen(attempts.load(self.tree, "f__Fi"))[attempts.key(a)]
        self.assertEqual((best["worktree"], best["percent"]), ("main", 99.5))           # the best score per attempt
        lines = attempts.summary(attempts.load(self.tree, "f__Fi"))
        self.assertIn("2 distinct attempt(s) so far (close 1, try 1; from a1, main)", lines[0])
        self.assertIn("99.50%", lines[1])
        self.assertEqual(attempts.summary([]), [])

    def test_a_torn_line_is_skipped_and_the_switch_turns_it_off(self):
        attempts.record(self.tree, "g", "try", [{"definition": "x", "percent": 1.0, "what": ""}])
        with open(attempts.path(self.tree, "g"), "a") as f:
            f.write('{"key": "abc", "perc')
        self.assertEqual(len(attempts.load(self.tree, "g")), 1)
        os.environ["DK_ATTEMPTS"] = "off"
        try:
            self.assertEqual(attempts.record(self.tree, "g", "try", [{"definition": "y", "percent": 2.0, "what": ""}]), 0)
        finally:
            os.environ.pop("DK_ATTEMPTS", None)
        self.assertEqual(attempts.path(self.tree, "odd name/with:chars").name, "odd_name_with_chars.jsonl")


if __name__ == "__main__":
    unittest.main()


class AttemptTextTest(unittest.TestCase):
    def test_variant_text_is_saved_with_its_score_and_read_back(self):
        was = os.environ.pop("DK_ATTEMPTS", None)
        try:
            with tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp) / "repo"
                (root / ".git").mkdir(parents=True)
                body = "int f(int a) {\n    return a + 1;\n}"
                attempts.record(root, "f__Fi", "try", [{"definition": body, "text": body, "percent": 98.7, "what": "a + 1"}])
                row = attempts.load(root, "f__Fi")[0]
                self.assertEqual(attempts.saved_text(root, row), body)
                self.assertIn(row["text_path"], attempts.tried(row))
                # a row without text records no path, and saved_text says so
                attempts.record(root, "f__Fi", "try", [{"definition": "x", "percent": 1.0, "what": "x"}])
                self.assertIsNone(attempts.saved_text(root, attempts.load(root, "f__Fi")[1]))
        finally:
            if was is not None:
                os.environ["DK_ATTEMPTS"] = was
