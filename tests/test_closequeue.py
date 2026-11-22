import unittest

from tools.dk.platforms.gc_mwcc.closecmd import tally
from tools.dk.platforms.gc_mwcc.closequeue import (moveset_version, open_counts, order_points, points_summary,
                                                   queue_rows, signature)


def row(fn, size=200, fuzzy=98.0, klass="near-shape", worker="claude", unit="u/a", frozen="", address=0):
    return {"unit": unit, "function": fn, "size": size, "fuzzy": fuzzy, "class": klass, "worker": worker,
            "frozen": frozen, "address": address}


class QueueTest(unittest.TestCase):
    def test_skips_frozen_blocked_benchmark_and_far(self):
        rows = [row("a"), row("b", worker="frozen"), row("c", frozen="gate-lora2"), row("d", worker="blocked", klass="sinit"),
                row("e", unit="u/bench"), row("f", fuzzy=50.0), row("g", fuzzy=0.0, klass="fresh"), row("h"), row("i"),
                row("j", size=9000)]
        got = queue_rows(rows, {("u/a", "h")}, {"u/bench"}, {("u/a", "i")}, 80.0, 2048, 4096)
        self.assertEqual([r["function"] for r in got], ["a"])

    def test_small_first_then_closest(self):
        rows = [row("big", size=3000, fuzzy=99.9, klass="giant"), row("near", fuzzy=99.5), row("far", fuzzy=91.0, size=40),
                row("same", fuzzy=99.5, size=100)]
        got = queue_rows(rows, set(), set(), set(), 90.0, 2048, 4096)
        self.assertEqual([r["function"] for r in got], ["same", "near", "far", "big"])


class TallyTest(unittest.TestCase):
    def test_per_kind_counts(self):
        rows = [{"fix_kind": ["a", "b"], "exact": True}, {"fix_kind": ["a"], "exact": False}, {"fix_kind": [], "exact": False}]
        self.assertEqual(tally(rows, "fix_kind"), {"a": [1, 2], "-": [0, 1], "b": [1, 1]})


class PointsOrderTest(unittest.TestCase):
    def test_first_then_link_units_then_largest(self):
        items = [row("small", size=100, unit="u/a"), row("big", size=3000, unit="u/a"),
                 row("linker", size=200, unit="u/b"), row("forced", size=50, unit="u/a")]
        opens = open_counts({"units": [{"name": "u/a", "functions": [{"fuzzy_match_percent": 90.0}, {}, {"fuzzy_match_percent": 100.0}]},
                                       {"name": "u/b", "functions": [{"fuzzy_match_percent": 99.0}]}]})
        self.assertEqual(opens, {"u/a": 2, "u/b": 1})
        got = order_points(items, {("u/a", "forced")}, opens)
        self.assertEqual([r["function"] for r in got], ["forced", "linker", "big", "small"])

    def test_points_per_hour(self):
        rows = [{"size": 1000, "exact": True, "secs": 1800}, {"size": 500, "exact": False, "secs": 1800}]
        sm = points_summary(rows, 100000.0, 4)
        self.assertEqual((sm["exact"], sm["bytes"], sm["points"], sm["hours"]), (1, 1000, 1.0, 1.0))
        self.assertEqual((sm["per_hour"], sm["per_cpu_hour"]), (1.0, 0.25))
        self.assertEqual(points_summary([], None, 4)["per_hour"], 0.0)

    def test_signature_changes_with_source_or_moves(self):
        a, b = moveset_version("mix"), moveset_version("source")
        self.assertNotEqual(a, b)
        self.assertEqual(a, moveset_version("mix"))
        self.assertEqual(signature("int f;", a), signature("int f;", a))
        self.assertNotEqual(signature("int f;", a), signature("int g;", a))
        self.assertNotEqual(signature("int f;", a), signature("int f;", b))


if __name__ == "__main__":
    unittest.main()
