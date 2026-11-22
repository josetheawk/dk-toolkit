"""dk prereg: marks stamped with the time and HEAD by the tool."""

import tempfile
import time
import unittest
from pathlib import Path

from tools.dk.core import preregcmd


class PreregTest(unittest.TestCase):
    def test_add_appends_a_stamped_line(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "sub" / "PREREG.md"
            now = time.mktime((2030, 1, 2, 3, 4, 0, 0, 0, -1))
            line = preregcmd.add(p, "PASS: 4 or more\n  exact", "abc123", now)
            self.assertEqual(line, "- [mark 2030-01-02 03:04, HEAD abc123] PASS: 4 or more exact")
            p.write_text(p.read_text() + "prose without newline")
            preregcmd.add(p, "KILL: 1 or fewer", "", now)
            self.assertEqual(len(preregcmd.marks(p)), 2)
            self.assertTrue(p.read_text().endswith("HEAD none] KILL: 1 or fewer\n"))
            self.assertIn("prose without newline\n- [mark", p.read_text())


if __name__ == "__main__":
    unittest.main()
