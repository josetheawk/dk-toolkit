"""regs: re-read vs reuse of a memory value and walking-pointer base copies (reuse.py). Synthetic rows."""

import unittest

from tools.dk.platforms.gc_mwcc import reuse


def rows(*texts):
    return [{"instruction": {"formatted": t}} if t else {} for t in texts]


class ReuseTest(unittest.TestCase):
    def test_target_rereads(self):
        t = rows("lwz r0, 0x24(r3)", "cmpw r24, r0", "lwz r24, 0x24(r3)")
        o = rows("lwz r0, 0x24(r3)", "cmpw r23, r0", "mr r23, r0")
        self.assertEqual(reuse.load_rows(t, o), (["lwz 0x24"], []))
        self.assertIn("re-reads lwz 0x24", reuse.advice(t, o)[0])
        self.assertIn("named pointer local declared before the first read", reuse.advice(t, o)[0])

    def test_target_reuses_padded(self):
        t = rows("lwz r5, 0x0(r3)", "stw r0, 0x0(r4)", "", "add r3, r5, r5")
        o = rows("lwz r5, 0x0(r3)", "stw r0, 0x0(r4)", "lwz r0, 0x0(r3)", "add r3, r5, r0")
        self.assertEqual(reuse.load_rows(t, o), ([], ["lwz 0x0"]))
        self.assertIn("reuses lwz 0x0", reuse.advice(t, o)[0])

    def test_unaligned_falls_back_to_counts(self):
        t = rows("lfs f1, 0x8(r3)", "lfs f0, 0x8(r3)")
        o = rows("lfs f1, 0x8(r3)", "fadds f1, f1, f1")
        self.assertEqual(reuse.load_rows(t, o)[0], ["lfs 0x8"])

    def test_base_copy(self):
        copy = rows("mr r31, r28", "lwz r3, 0x0(r31)", "addi r31, r31, 0x4")
        walk = rows("mr r31, r3", "lwz r3, 0x0(r31)", "bl f", "addi r30, r30, 0x1")
        self.assertEqual((reuse.base_copies(copy), reuse.base_copies(walk)), (1, 0))
        self.assertIn("target copies a base", reuse.advice(copy, rows("lwz r3, 0x0(r31)"))[-1])

    def test_same_code_no_advice(self):
        t = rows("lwz r0, 0x4(r3)", "mr r3, r0")
        self.assertEqual(reuse.advice(t, t), [])


if __name__ == "__main__":
    unittest.main()
