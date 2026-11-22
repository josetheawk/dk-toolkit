import unittest

from tools.dk.platforms.gc_mwcc.matching import PRE_EXISTING, FunctionScore, UnitScore, render


class PreExistingLayoutTest(unittest.TestCase):
    """`dk check` in a worktree: a layout mismatch the main checkout's build also has is not this worktree's doing."""

    def score(self, problems):
        return UnitScore("main/a/b", [FunctionScore("f", 8, 100.0)], layout_problems=list(problems))

    def test_all_problems_also_in_main(self):
        lines = render(self.score(["g: at .data+0x8, target .data+0x10"]), {"g: at .data+0x8, target .data+0x10", "other"})
        self.assertIn(f"  layout: MISMATCH {PRE_EXISTING}", lines)
        self.assertIn("    g: at .data+0x8, target .data+0x10", lines)

    def test_a_new_problem_is_told_apart(self):
        lines = render(self.score(["old one", "new one"]), {"old one"})
        self.assertIn(f"  layout: MISMATCH (1 of 2 {PRE_EXISTING}, the others are new here)", lines)
        self.assertIn(f"    old one  [{PRE_EXISTING}]", lines)
        self.assertIn("    new one", lines)

    def test_unlabelled_without_a_main_build_or_when_only_new(self):
        self.assertIn("  layout: MISMATCH", render(self.score(["x"])))
        self.assertIn("  layout: MISMATCH", render(self.score(["x"]), {"y"}))
        self.assertIn("  layout: OK", render(self.score([]), {"y"}))


if __name__ == "__main__":
    unittest.main()
