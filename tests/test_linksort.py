"""dk next --link's order: linked points per open byte, register-order-only first among equals."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from tools.dk.platforms.gc_mwcc import nightcmd
from tools.dk.platforms.gc_mwcc.matchcmds import sort_link_rows


def row(unit, code, open_bytes, regs_only=False, blockers=1, cost=10.0):
    return {"unit": unit, "code": code, "open_bytes": open_bytes, "regs_only": regs_only,
            "blockers": ["b"] * blockers, "cost": cost}


class LinkSortTest(unittest.TestCase):
    def test_points_per_open_byte_first(self):
        rows = [row("small", 0x100, 0x80), row("big", 0x4000, 0x100), row("mid", 0x800, 0x100)]
        self.assertEqual([r["unit"] for r in sort_link_rows(rows)], ["big", "mid", "small"])

    def test_register_order_only_breaks_ties_and_no_open_function_goes_last(self):
        rows = [row("a", 0x400, 0x100), row("b", 0x400, 0x100, regs_only=True), row("data", 0x9000, 0)]
        self.assertEqual([r["unit"] for r in sort_link_rows(rows)], ["b", "a", "data"])

    def test_cost_keeps_the_old_order(self):
        rows = [row("x", 0x4000, 0x100, blockers=2, cost=5), row("y", 0x10, 0x10, cost=50), row("z", 0x10, 0x10, cost=1)]
        self.assertEqual([r["unit"] for r in sort_link_rows(rows, "cost")], ["z", "y", "x"])


class RegisterOrderOnlyTest(unittest.TestCase):
    def test_forced_exact_pairs_from_every_census(self):
        with tempfile.TemporaryDirectory() as d:
            night = Path(d) / "build" / "dk" / "night"
            night.mkdir(parents=True)
            (night / "residue-a.json").write_text(json.dumps([{"unit": "u", "function": "f", "forced": 100.0},
                                                              {"unit": "u", "function": "g", "forced": 99.0}]))
            (night / "residue-b.json").write_text("broken")
            (night / "residue-c.json").write_text(json.dumps([{"unit": "v", "function": "h", "forced_linked": True}]))
            with mock.patch("tools.dk.platforms.gc_mwcc.objcache.main_root", lambda cfg: Path(d)):
                self.assertEqual(nightcmd.register_order_only(object()), {("u", "f"), ("v", "h")})


if __name__ == "__main__":
    unittest.main()
