"""dk save ends on `saved: <hash> (<n> files)`."""

import unittest

from tools.dk.platforms.gc_mwcc.savecmd import saved_line


class SavedLineTest(unittest.TestCase):
    def test_hash_and_file_count(self):
        self.assertEqual(saved_line("abcdef123 (3 file(s))"), "saved: abcdef123 (3 files)")

    def test_worktree_and_note_suffixes_do_not_hide_the_hash(self):
        self.assertEqual(saved_line("abcdef123 on shared (1 file(s)); left x.h at HEAD: another agent's edit"),
                         "saved: abcdef123 (1 files)")

    def test_run_prints_it_after_the_next_hint(self):
        import inspect
        from tools.dk.platforms.gc_mwcc import savecmd
        src = inspect.getsource(savecmd.run)
        self.assertLess(src.index('hint(f"check'), src.index("saved_line(detail)"))


if __name__ == "__main__":
    unittest.main()
