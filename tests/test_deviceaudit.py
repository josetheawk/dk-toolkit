"""dk llm-review --device-audit: forwarding inlines and call-result casts in landed sources (source-only parts)."""

import unittest

from tools.dk.platforms.gc_mwcc import deviceaudit

SRC = """int parse(const char* s);
int twice(int a, int b);
static inline int wrap(const char* text) {
    return parse(text);
}
static inline int helper(const char* text) {
    return parse(text) + 1;
}
static inline int swapper(int a, int b) {
    return twice(b, a);
}
int use(const char* f) {
    int w = wrap(f);
    w += wrap(f + 1);
    w += helper(f);
    return w + swapper(1, 2);
}
long other(const char* f) {
    long x = (long)parse(f);
    int y = (int)parse(f);
    return x + (int)y;
}
"""


class DeviceAuditTest(unittest.TestCase):
    def test_only_a_wrapper_that_passes_its_parameters_on_is_listed_with_its_callers(self):
        rows = deviceaudit.wrappers(SRC)
        self.assertEqual([(r["wrapper"], r["callee"], r["line"]) for r in rows], [("wrap", "parse", 3)])
        self.assertEqual(rows[0]["callers"], ["use (2)"])

    def test_casts_of_a_call_are_found_casts_of_a_variable_are_not(self):
        got = [(fn, t, op) for _e, t, op, fn in deviceaudit.call_casts(SRC)]
        self.assertEqual(got, [("other", "long", "parse(f)"), ("other", "int", "parse(f)")])

    def test_render_lists_both_kinds(self):
        rows = [{"kind": "forwarding inline", "unit": "u", "source": "src/u.cpp", "line": 3, "wrapper": "wrap",
                 "callee": "parse", "callers": ["use (2)"]},
                {"kind": "call-result cast", "unit": "u", "source": "src/u.cpp", "line": 20, "function": "other",
                 "cast": "(int)parse(f)", "effect": "no effect"}]
        text = "\n".join(deviceaudit.render(rows, "abc"))
        self.assertIn("| src/u.cpp:3 | `wrap` | `parse` | use (2) |", text)
        self.assertIn("| src/u.cpp:20 | `other` | `(int)parse(f)` | no effect |", text)


if __name__ == "__main__":
    unittest.main()
