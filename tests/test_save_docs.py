"""dk save carries doc edits that name the unit: dk.toml save_docs globs, hunk by hunk."""

import dataclasses
import tempfile
import unittest
from pathlib import Path

from tests.helpers import git, make_git_project
from tools.dk.core import isolated
from tools.dk.platforms.gc_mwcc.unitcommit import doc_delta, save_docs_overlay

HEAD = """\
# Notes

## Wing
The wing flaps.

## Rudder
The rudder turns.

## Tail
Nothing yet.
"""


class DocDeltaTest(unittest.TestCase):
    def test_only_the_hunks_that_name_the_unit_ride(self):
        work = HEAD.replace("The wing flaps.", "The wing flaps twice (Wing.cpp).") \
                   .replace("The rudder turns.", "The rudder turns left.")
        out = doc_delta(HEAD, work, ["Wing", "air/Wing"])
        self.assertEqual(out, HEAD.replace("The wing flaps.", "The wing flaps twice (Wing.cpp)."))
        out = doc_delta(HEAD, work, ["Rudder", "air/Rudder"])
        self.assertEqual(out, HEAD.replace("The rudder turns.", "The rudder turns left."))    # named by its heading

    def test_a_whole_word_is_needed_and_no_naming_edit_means_nothing_rides(self):
        work = HEAD.replace("Nothing yet.", "WingSpan is measured here.")
        self.assertIsNone(doc_delta(HEAD, work, ["Wing", "air/Wing"]))
        self.assertIsNone(doc_delta(HEAD, HEAD, ["Wing"]))

    def test_an_added_and_a_removed_stretch(self):
        work = HEAD + "\n## Flap\nPart of air/Wing.\n"
        self.assertEqual(doc_delta(HEAD, work, ["Wing", "air/Wing"]), work)
        gone = HEAD.replace("## Wing\nThe wing flaps.\n\n", "")
        self.assertEqual(doc_delta(HEAD, gone, ["Wing"]), gone)                 # the removed lines named it
        self.assertEqual(doc_delta("", "About Wing.\n", ["Wing"]), "About Wing.\n")   # a new doc


class SaveDocsOverlayTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        cfg = make_git_project(Path(self._tmp.name) / "repo", files={
            "docs/demo/notes.md": HEAD, "docs/demo/other.md": "Other.\n", "docs/demo/deep/x.md": "Deep Wing.\n",
            "docs/ledger.md": "Ledger.\n"})
        self.cfg = dataclasses.replace(cfg, platform_options={**cfg.platform_options,
                                                              "save_docs": ["docs/ledger.md", "docs/demo/*.md"]})
        isolated._pinned = None

    def tearDown(self):
        self._tmp.cleanup()

    def test_a_glob_carries_the_docs_whose_edits_name_the_unit(self):
        root = self.cfg.root
        (root / "docs/demo/notes.md").write_text(HEAD.replace("The wing flaps.", "The wing flaps twice.")
                                                     .replace("The rudder turns.", "The rudder turns left."))
        (root / "docs/demo/other.md").write_text("Other, about Rudder only.\n")
        (root / "docs/demo/deep/x.md").write_text("Deep Wing, edited.\n")       # not matched by docs/demo/*.md
        (root / "docs/ledger.md").write_text("Ledger.\nWing: one helper.\n")
        got = save_docs_overlay(self.cfg, "air/Wing.cpp")
        self.assertEqual(sorted(got), ["docs/demo/notes.md", "docs/ledger.md"])
        self.assertEqual(got["docs/demo/notes.md"].decode(), HEAD.replace("The wing flaps.", "The wing flaps twice."))
        self.assertEqual(got["docs/ledger.md"], b"Ledger.\nWing: one helper.\n")
        rudder = save_docs_overlay(self.cfg, "air/Rudder.cpp")
        self.assertEqual(sorted(rudder), ["docs/demo/notes.md", "docs/demo/other.md"])
        self.assertIn("turns left", rudder["docs/demo/notes.md"].decode())
        self.assertNotIn("twice", rudder["docs/demo/notes.md"].decode())
        self.assertEqual(save_docs_overlay(self.cfg, "air/Tail.cpp"), {})
        self.assertEqual(git(root, "status", "--porcelain").count("docs/"), 4)   # the working tree is untouched


if __name__ == "__main__":
    unittest.main()
