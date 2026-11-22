import unittest

from tools.dk.core import cbody
from tools.dk.platforms.gc_mwcc import mathguard, rewrites


def site(src: str) -> rewrites.Site:
    f = cbody.functions(src)[0]
    return rewrites.Site(src, cbody.parse_body(src, f.open, cbody.type_names(src)))


def body(lines: str, head: str = "float f(float a, float b, float c, int i, int j, Obj* o)") -> str:
    return head + " {\n" + lines + "\n}\n"


def found(before: str, after: str, **kw):
    return mathguard.changes(site(body(before, **kw)), site(body(after, **kw)))


class ChangesTest(unittest.TestCase):
    def test_float_regroup_and_reorder_are_found(self):
        got = found("    return a * b * c;", "    return a * (b * c);")
        self.assertEqual([(c.what, c.kind) for c in got], [("regroup", "float")])
        got = found("    return 2.0f * o->x * o->y * o->z;", "    return 2.0f * o->x * o->z * o->y;")
        self.assertEqual([(c.what, c.kind) for c in got], [("regroup", "float")])
        got = found("    return a - b + c;", "    return a + c - b;")
        self.assertEqual([c.what for c in got], ["regroup"])

    def test_one_operation_swapped_is_the_same_value(self):
        self.assertEqual(found("    return a * b;", "    return b * a;"), [])
        self.assertEqual(found("    return a * b + c;", "    return c + b * a;"), [])
        self.assertEqual(found("    return i / j * 12;", "    return 12 * (i / j);"), [])

    def test_integers_and_pointers_are_not_reported(self):
        self.assertEqual(found("    return i + j + 4;", "    return i + (j + 4);"), [])
        # an integer sum regrouped inside a float expression is the same value
        self.assertEqual(found("    return i + j + 4 + a;", "    return i + (j + 4) + a;"), [])

    def test_the_type_that_decides_is_the_regrouped_part(self):
        # o->p, o->q, o->r regrouped, then added to a float: only those three need the integer check
        got = found("    return o->p + o->q + o->r + a;", "    return o->p + (o->q + o->r) + a;")
        self.assertEqual([(c.what, c.kind, c.operands) for c in got], [("regroup", "unknown", ["o->p", "o->q", "o->r"])])
        got = found("    return 2.0f * (360.0f * a) * o->x * o->y;", "    return 2.0f * (360.0f * a) * o->y * o->x;")
        self.assertEqual([(c.what, c.kind) for c in got], [("regroup", "float")])

    def test_unknown_types_are_left_to_the_compiler(self):
        got = found("    return o->x + o->y + o->z;", "    return o->x + (o->y + o->z);")
        self.assertEqual([(c.what, c.kind) for c in got], [("regroup", "unknown")])
        after = site(body("    return o->v * o->m;"))
        got = mathguard.changes(site(body("    return o->m * o->v;")), after)
        self.assertEqual([(c.what, c.kind) for c in got], [("swap", "unknown")])
        text = mathguard.guarded(after, got[0])
        self.assertIn("(void)sizeof(sizeof((int)(o->v)) + sizeof((int)(o->m))); /* dk-guard */\n    return", text)

    def test_a_temporary_neither_hides_nor_fakes_a_change(self):
        # naming a product keeps the grouping
        self.assertEqual(found("    return a * b * c;", "    float t = a * b;\n    return t * c;"), [])
        self.assertEqual(found("    float t = a * b;\n    return t * c;", "    return a * b * c;"), [])
        # naming the other pair changes it
        got = found("    return a * b * c;", "    float t = b * c;\n    return a * t;")
        self.assertEqual([(c.what, c.kind) for c in got], [("regroup", "float")])
        # a local changed again is not read through
        self.assertEqual(found("    float t = a * b;\n    t += c;\n    return t;",
                               "    float t = a;\n    t *= b;\n    t += c;\n    return t;"), [])

    def test_untouched_chains_and_new_code_are_quiet(self):
        same = "    float x = a * b * c;\n    return x + a * (b * c);"
        self.assertEqual(found(same, same), [])
        self.assertEqual(found("    return a;", "    return a * b * c;"), [])


class ReasonsTest(unittest.TestCase):
    def run_reasons(self, before, after, probe=None):
        b, a = site(body(before)), site(body(after))
        return mathguard.reasons(b.src, b.body, a.src, a.body, probe)

    def test_float_is_rejected_without_a_compiler(self):
        r = self.run_reasons("    return a * b * c;", "    return a * c * b;")
        self.assertEqual(len(r), 1)
        self.assertIn("floating point", r[0])

    def test_unknown_types_go_to_the_probe(self):
        before, after = "    return o->x + o->y + o->z;", "    return o->x + (o->y + o->z);"
        self.assertEqual(self.run_reasons(before, after), [])                       # no compiler: only what the text shows
        seen = []
        ok = self.run_reasons(before, after, lambda text: seen.append(text) or 100.0)
        self.assertEqual(ok, [])                                                    # the guard compiles: integers
        self.assertIn("sizeof((char*)(o->x))", seen[0])
        bad = self.run_reasons(before, after, lambda text: None)                    # the guard does not: floats
        self.assertIn("integer-only", bad[0])
        swap = self.run_reasons("    return o->m * o->v;", "    return o->v * o->m;", lambda text: None)
        self.assertIn("class may overload", swap[0])


class OperandSwapGuardTest(unittest.TestCase):
    def labels(self, lines: str, guards: bool):
        s = site(body(lines))
        s.guards = guards
        return [(label, cbody.apply_edits(s.src, edits)) for label, edits in rewrites.r_operand_swap(s)]

    def test_unknown_operands_carry_a_scalar_guard_in_close(self):
        got = self.labels("    return o->m * o->v;", True)
        self.assertTrue(got)
        for _label, text in got:
            self.assertIn("sizeof((int)(o->m))", text)
        declared = self.labels("    return a * b;", True)
        self.assertTrue(declared)
        self.assertNotIn("dk-guard", declared[0][1])                                # declared numbers need none
        mixed = self.labels("    return a * o->v;", True)
        self.assertIn("(void)sizeof(sizeof((int)(o->v)));", mixed[0][1])
        self.assertNotIn("dk-guard", self.labels("    return o->m * o->v;", False)[0][1])   # other callers: the judge


if __name__ == "__main__":
    unittest.main()


class SharedCopyTest(unittest.TestCase):
    def test_an_expression_already_named_in_the_block_is_not_named_again(self):
        lines = ("    __typeof__(a * c) t0 = a * c;\n    o->x = b * t0;\n    o->y = (a * c) * b;\n")
        s = site(body(lines))
        got = [(label, cbody.apply_edits(s.src, edits)) for label, edits in rewrites.r_operand_swap(s)]
        reuse = [text for label, text in got if "read from its copy t0" in label]
        self.assertTrue(reuse)
        self.assertTrue(any("    o->y = t0 * b;\n" in text for text in reuse))
        self.assertFalse(any("t1" in text for _label, text in got))                  # no second copy of a * c
        # after a write to one of its names the copy is stale: a new local as before
        stale = site(body(lines.replace("    o->y", "    a = b;\n    o->y")))
        self.assertTrue(any("__typeof__(a * c) t1" in cbody.apply_edits(stale.src, e) for _l, e in rewrites.r_operand_swap(stale)))


class GuardLineTest(unittest.TestCase):
    def test_a_guard_is_one_line_even_for_an_operand_written_on_two(self):
        from tools.dk.platforms.gc_mwcc.sourcemoves import strip_guards
        for line in (rewrites.scalar_guard(["o->get(1,\n        2)", "a"]), rewrites.int_guard(["o->get(1,\n   2)"])):
            self.assertNotIn("\n", line)
            self.assertEqual(strip_guards(f"    {line}\n    x = 1;\n"), "    x = 1;\n")


class AuditTest(unittest.TestCase):
    def cand(self, before: str, after: str) -> dict:
        head = "float f(float a, float b, float c, Obj* o)"
        return {"id": "x1", "function": "f", "unit": "u", "before_text": body(before, head=head), "text": body(after, head=head)}

    def test_verdicts(self):
        clean = mathguard.audit_candidate(self.cand("    return a * b;", "    return b * a;"))
        self.assertEqual(clean["verdict"], "clean")
        bad = mathguard.audit_candidate(self.cand("    return a * b * c;", "    return a * (b * c);"))
        self.assertEqual(bad["verdict"], "float")
        self.assertIn("(a * (b * c))", bad["changes"][0])
        before, after = "    return o->x + o->y + o->z;", "    return o->x + (o->y + o->z);"
        self.assertEqual(mathguard.audit_candidate(self.cand(before, after))["verdict"], "unchecked")
        self.assertEqual(mathguard.audit_candidate(self.cand(before, after), lambda t: 100.0)["verdict"], "clean")
        refuses_guard = lambda t: None if "dk-guard" in t else 100.0
        self.assertEqual(mathguard.audit_candidate(self.cand(before, after), refuses_guard)["verdict"], "class-or-float")
        self.assertEqual(mathguard.audit_candidate(self.cand(before, after), lambda t: None)["verdict"], "unchecked")
        self.assertIsNone(mathguard.audit_candidate({"id": "x2", "function": "f"}))


if __name__ == "__main__":
    unittest.main()
