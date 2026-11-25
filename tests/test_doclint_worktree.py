"""doc-lint in a dk worktree: out-of-repo relative links resolve from the main checkout."""

import tempfile
import unittest
from pathlib import Path

from tests.helpers import make_project
from tools.dk.core import doclint
from tools.dk.core.config import load


def _layout(d: str, link: str):
    base = Path(d)
    (base / "sibling" / "docs").mkdir(parents=True)
    (base / "sibling" / "docs" / "x.md").write_text("x\n")
    main = base / "proj" / "main"
    main.mkdir(parents=True)
    make_project(main, files={"docs/a.md": f"[o]({link})\n[i](b.md)\n", "docs/b.md": "b\n"})
    wt = main / "worktrees" / "w1"
    wt.mkdir(parents=True)
    make_project(wt, files={"docs/a.md": f"[o]({link})\n[i](b.md)\n", "docs/b.md": "b\n"})
    (wt / ".git").write_text(f"gitdir: {main}/.git/worktrees/w1\n")
    (main / ".git").mkdir(exist_ok=True)
    return main, wt


def _broken(cfg):
    return [p.message for p in doclint.lint(cfg) if "broken link" in p.message]


class WorktreeLinksTest(unittest.TestCase):
    def test_out_of_repo_link_resolves_from_main_in_a_worktree(self):
        with tempfile.TemporaryDirectory() as d:
            main, wt = _layout(d, "../../../sibling/docs/x.md")
            self.assertEqual(_broken(load(main)), [])
            self.assertEqual(_broken(load(wt)), [])

    def test_dead_out_of_repo_link_still_fails_in_a_worktree(self):
        with tempfile.TemporaryDirectory() as d:
            main, wt = _layout(d, "../../../sibling/docs/nope.md")
            self.assertEqual(len(_broken(load(main))), 1)
            self.assertEqual(len(_broken(load(wt))), 1)

    def test_in_repo_broken_link_unchanged_in_a_worktree(self):
        with tempfile.TemporaryDirectory() as d:
            main, wt = _layout(d, "../../../sibling/docs/x.md")
            (wt / "docs" / "b.md").unlink()
            self.assertEqual(len(_broken(load(wt))), 1)


if __name__ == "__main__":
    unittest.main()
