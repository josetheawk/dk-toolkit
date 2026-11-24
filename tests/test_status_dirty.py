"""dk status names the uncommitted files (capped), so nobody needs raw git status."""

import tempfile
import unittest
from pathlib import Path

from tests.helpers import make_git_project
from tools.dk.core import status


class StatusDirtyTest(unittest.TestCase):
    def test_lines_cap_and_count(self):
        self.assertEqual(status.dirty_lines([]), [])
        files = [f"src/f{i}.cpp" for i in range(20)]
        lines = status.dirty_lines(files)
        self.assertEqual(lines[0], "git: 20 uncommitted change(s)")
        self.assertEqual(len(lines), 1 + 15 + 1)
        self.assertEqual(lines[-1], "  ... and 5 more")

    def test_names_come_from_the_working_tree(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg = make_git_project(Path(tmp) / "repo")
            self.assertEqual(status._git_dirty(cfg), [])
            (cfg.root / "src" / "a.txt").write_text("changed\n")
            (cfg.root / "src" / "new.txt").write_text("n\n")
            self.assertEqual(sorted(status._git_dirty(cfg)), ["src/a.txt", "src/new.txt"])


if __name__ == "__main__":
    unittest.main()
