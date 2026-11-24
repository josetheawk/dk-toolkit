"""dk coach --batch prints a start line and one flushed line per function as each finishes."""

import io
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest import mock

from tools.dk.platforms.gc_mwcc import coachcmd


class BatchProgressTest(unittest.TestCase):
    def test_start_line_then_one_line_each_before_the_sorted_list(self):
        with tempfile.TemporaryDirectory() as tmp:
            f = Path(tmp) / "list.txt"
            f.write_text("# c\nfnA\nfnB\n")
            out = io.StringIO()
            with mock.patch("tools.dk.platforms.gc_mwcc.regs.unit_of_function", return_value=None), \
                    redirect_stdout(out):
                coachcmd.run_batch(mock.Mock(), f)
        lines = out.getvalue().splitlines()
        self.assertIn("2 function(s) to diagnose", lines[0])
        self.assertTrue(lines[1].startswith("[1/2]") and "fnA" in lines[1])
        self.assertTrue(lines[2].startswith("[2/2]") and "fnB" in lines[2])
        self.assertTrue(any("most workable first" in l for l in lines[3:]))


if __name__ == "__main__":
    unittest.main()
