"""llm-try --context rich: sibling selection (synthetic rows, no game code)."""
import unittest

from tools.dk.platforms.gc_mwcc import llmrich


def row(name, addr, cls="", size=40):
    return {"name": name, "address": addr, "cls": cls, "source": f"void {name}() {{{'x' * size}}}"}


class PickTest(unittest.TestCase):
    def test_same_class_first_then_nearest(self):
        cands = [row("far", 0x9000), row("near", 0x1010), row("member", 0x5000, "Foo")]
        got = llmrich.pick(cands, 0x1000, "Foo", budget=1000, limit=2)
        self.assertEqual({c["name"] for c in got}, {"member", "near"})
        self.assertEqual([c["name"] for c in got], ["near", "member"])   # shown in address order

    def test_budget_skips_large_rows(self):
        cands = [row("huge", 0x1004, size=900), row("small", 0x2000)]
        got = llmrich.pick(cands, 0x1000, "", budget=1000)
        self.assertEqual([c["name"] for c in got], ["small"])

    def test_render(self):
        self.assertEqual(llmrich.render([]), "")
        text = llmrich.render([row("a", 1)])
        self.assertIn("already matched exactly", text)
        self.assertIn("```cpp\nvoid a()", text)

    def test_addresses_and_owner(self):
        rep = {"units": [{"name": "u", "functions": [{"name": "f", "metadata": {"virtual_address": "16"}}]}]}
        self.assertEqual(llmrich.addresses(rep, "u"), {"f": 16})
        self.assertEqual(llmrich.owner("not_mangled"), "")


if __name__ == "__main__":
    unittest.main()
