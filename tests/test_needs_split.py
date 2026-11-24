"""dk check: a new named object inside an auto label of symbols.txt asks for a symbol split."""

import unittest

from tests.test_zero_filled_kept import GLOBAL, LOCAL, make_object
from tools.dk.platforms.gc_mwcc.elf import Elf
from tools.dk.platforms.gc_mwcc.matching import UnitScore, needs_split_at, render


class NeedsSplitTest(unittest.TestCase):
    def test_object_inside_an_auto_label_gets_its_address(self):
        target = Elf.parse(make_object({".data": bytes(0x40)}, [("lbl_80401000", ".data", 0, 0x40, LOCAL)]))
        got = needs_split_at(target, ".data", [(0x10, 0x18, "gTable")])
        self.assertEqual(got, {"gTable": 0x80401010})

    def test_a_label_of_the_same_extent_or_a_named_symbol_asks_for_nothing(self):
        target = Elf.parse(make_object({".data": bytes(0x40)}, [("lbl_80401000", ".data", 0, 0x40, LOCAL),
                                                               ("gNamed", ".data", 0, 0x40, GLOBAL)]))
        self.assertEqual(needs_split_at(target, ".data", [(0, 0x40, "gOther")]), {})
        self.assertEqual(needs_split_at(target, ".bss", [(0x10, 0x18, "gTable")]), {})

    def test_render_words_it_as_a_split_not_a_discarded_copy(self):
        s = UnitScore("u")
        s.weak_copies = ["gTable", "gOld"]
        s.needs_split = {"gTable": 0x80401010}
        text = "\n".join(render(s))
        self.assertIn("gTable: not in symbols.txt: needs a symbol split at 0x80401010 (dk symbol split)", text)
        self.assertIn("weak copies, used only by stripped code; ignored): gOld", text)
        self.assertNotIn("ignored): gTable", text)


if __name__ == "__main__":
    unittest.main()
