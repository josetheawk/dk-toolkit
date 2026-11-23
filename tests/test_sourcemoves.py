import re
import unittest

from tools.dk.core import cbody
from tools.dk.platforms.gc_mwcc.rewrites import BY_NAME, RULES, SOURCE_RULES, Site, candidates
from tools.dk.platforms.gc_mwcc.sourcemoves import GUARD, guard, strip_guards
from tests.test_shaperules import has, norm, outs


def clean(got: list[str]) -> list[str]:
    return [strip_guards(g + "\n") for g in got]


def whole(rule: str, src: str, fn: str = "void f(") -> list[str]:
    """Candidates of one rule on the function `fn` of a whole file (helpers before it), guards removed."""
    at = src.index("{", src.index(fn))
    s = Site(src, cbody.parse_body(src, at, cbody.type_names(src)))
    return [strip_guards(new) for _, _, new in candidates(s, [BY_NAME[rule]], groups=False)]


class GuardTest(unittest.TestCase):
    def test_guard_lines_are_removed_whole(self):
        src = "    float t = p->m;\n    " + guard("p->m", "float") + "\n    t *= 2.0f;\n"
        self.assertIn(GUARD, src)
        self.assertEqual(strip_guards(src), "    float t = p->m;\n    t *= 2.0f;\n")
        self.assertEqual(guard("a", other="g.x"), "(void)sizeof((__typeof__(a)*)0 == (__typeof__(g.x)*)0); " + GUARD)

    def test_rules_are_named_and_stay_out_of_the_default_table(self):
        names = [r.name for r in SOURCE_RULES]
        self.assertEqual(names, ["copy-modify", "ternary-into-if", "decl-list", "expr-not-local", "hoist-counter",
                                 "inline-unwrap", "inline-wrap", "decl-slot-order", "inline-depth", "readback-global",
                                 "cast-mask", "param-order", "hoist-decl", "decl-layout", "tier-shape"])
        self.assertFalse(set(names) & {r.name for r in RULES})


class CopyModifyTest(unittest.TestCase):
    def test_declaration_becomes_copy_then_compound_assignment(self):
        raw = outs("copy-modify", "    float s = 4.0f * p->m;\n    float r = x;\n    p->n = s + r;\n")
        self.assertTrue(all(GUARD in g for g in raw if "s *=" in g), raw)
        got = clean(raw)
        self.assertTrue(has(got, "float s = 4.0f; s *= p->m; float r = x; p->n = s + r;"), got)
        self.assertTrue(has(got, "float s = p->m; s *= 4.0f; float r = x; p->n = s + r;"), got)
        self.assertTrue(has(got, "float s = p->m; float r = x; s *= 4.0f; p->n = s + r;"), got)

    def test_not_commuted_for_minus_and_not_past_a_declaration_that_reads_it(self):
        got = clean(outs("copy-modify", "    float s = x - p->m;\n    float r = s;\n    p->n = r;\n"))
        self.assertTrue(has(got, "float s = x; s -= p->m; float r = s; p->n = r;"), got)
        self.assertFalse(any("s -= x" in g for g in got), got)
        self.assertFalse(has(got, "float s = x; float r = s; s -= p->m; p->n = r;"), got)

    def test_sub_expression_copied_to_a_new_local(self):
        got = clean(outs("copy-modify", "    x += 2.0f;\n    int n = (int)((p->m - 4.0f) / 1.5f);\n    p->k = n;\n"))
        self.assertTrue(has(got, "x += 2.0f; __typeof__(p->m - 4.0f) t0 = p->m; t0 -= 4.0f; int n = (int)(t0 / 1.5f); p->k = n;"), got)
        self.assertTrue(has(got, "__typeof__(p->m - 4.0f) t0 = p->m; t0 -= 4.0f; x += 2.0f; int n = (int)(t0 / 1.5f); p->k = n;"), got)

    def test_no_copy_across_a_statement_that_writes_what_it_reads(self):
        got = clean(outs("copy-modify", "    x += 2.0f;\n    int n = (int)((x - 4.0f) / 1.5f);\n    p->k = n;\n"))
        self.assertFalse(any(g.strip().startswith("__typeof__") for g in got), got)
        self.assertEqual(outs("copy-modify", "    int n = g(a) + 1;\n    p->k = n;\n"), [])


class TernaryIntoIfTest(unittest.TestCase):
    def test_threshold_written_at_its_one_use(self):
        body = "    int full = 100;\n    if (p->m == 0) {\n        full = 50;\n    }\n    S* s = p;\n    if (a < full) {\n        s->k = 1;\n    }\n"
        got = clean(outs("ternary-into-if", body))
        self.assertTrue(has(got, "S* s = p; if (a < (p->m == 0 ? 50 : 100)) { s->k = 1; }"), got)

    def test_separate_declaration_goes_too(self):
        body = "    int full;\n    int d = a * 2;\n    full = 100;\n    if (p->m == 0) {\n        full = 50;\n    }\n    if (d < full) {\n        p->k = 1;\n    }\n"
        got = clean(outs("ternary-into-if", body))
        self.assertTrue(has(got, "int d = a * 2; if (d < (p->m == 0 ? 50 : 100)) { p->k = 1; }"), got)

    def test_refused_with_two_uses_a_call_between_or_a_loop_use(self):
        two = "    int full = 100;\n    if (b) {\n        full = 50;\n    }\n    if (a < full) {\n        p->k = full;\n    }\n"
        self.assertEqual(outs("ternary-into-if", two), [])
        call = "    int full = 100;\n    if (p->m) {\n        full = 50;\n    }\n    g(p);\n    if (a < full) {\n        p->k = 1;\n    }\n"
        self.assertEqual(outs("ternary-into-if", call), [])
        loop = "    int full = 100;\n    if (b) {\n        full = 50;\n    }\n    while (a < full) {\n        a++;\n    }\n"
        self.assertEqual(outs("ternary-into-if", loop), [])


class DeclListTest(unittest.TestCase):
    BODY = "    if (a) {\n        float u = p->m;\n        float v = p->n;\n        float w = x;\n        p->k = u + v + w;\n    }\n"

    def test_every_order_of_a_short_run_with_assignments_in_place(self):
        got = outs("decl-list", self.BODY)
        lists = [g for g in got if "float " in g and "," in g.split(";")[0]]
        self.assertEqual(len(lists), 6, got)
        self.assertTrue(has(got, "if (a) { float v, w, u; u = p->m; v = p->n; w = x; p->k = u + v + w; }"), got)

    def test_block_locals_declared_first(self):
        body = "    int n = a;\n    p->k = n;\n    S* q = p;\n    q->m = b;\n"
        got = outs("decl-list", body)
        self.assertTrue(has(got, "int n; S* q; n = a; p->k = n; q = p; q->m = b;"), got)

    def test_refused_when_an_initializer_reads_an_outer_variable_of_a_listed_name(self):
        body = "    if (a) {\n        float u = x;\n        float x = u;\n        p->k = x;\n    }\n"
        self.assertFalse(any("float u, x" in g or "float x, u" in g for g in outs("decl-list", body)))
        self.assertEqual([g for g in outs("decl-list", "    const float u = x;\n    const float v = x;\n    p->k = u + v;\n")], [])


class ExprNotLocalTest(unittest.TestCase):
    def test_local_written_out_at_two_uses(self):
        raw = outs("expr-not-local", "    int t = a / b;\n    p->m = t + 1;\n    p->n = t;\n")
        self.assertTrue(all(GUARD in g for g in raw), raw)
        self.assertTrue(has(clean(raw), "p->m = (a / b) + 1; p->n = (a / b);"), raw)

    def test_chain_and_scopes_that_repeat_a_name(self):
        body = ("    if (a) {\n        int q = a / b;\n        int r = a - q * b;\n        p->m = r;\n    } else {\n"
                "        int q = a / b;\n        p->n = q;\n    }\n")
        got = clean(outs("expr-not-local", body))
        self.assertTrue(has(got, "if (a) { int r = a % b; p->m = r; } else { int q = a / b; p->n = q; }"), got)
        self.assertTrue(has(got, "if (a) { p->m = a % b; } else { int q = a / b; p->n = q; }")
                        or has(got, "if (a) { p->m = (a % b); } else { int q = a / b; p->n = q; }"), got)

    def test_remainder_form(self):
        got = clean(outs("expr-not-local", "    int q = a / b;\n    int r = a - q * b;\n    p->m = r;\n"))
        self.assertTrue(has(got, "int r = a % b; p->m = r;"), got)
        self.assertTrue(has(got, "int r = a - (a / b) * b; p->m = r;"), got)

    def test_refused_when_written_between_used_in_a_later_loop_or_used_three_times(self):
        self.assertEqual(outs("expr-not-local", "    int t = a / b;\n    a = 3;\n    p->m = t;\n"), [])
        self.assertEqual(outs("expr-not-local", "    int t = a / b;\n    while (b) {\n        p->m = t;\n        b--;\n    }\n"), [])
        self.assertEqual(outs("expr-not-local", "    int t = a / b;\n    p->m = t;\n    p->n = t;\n    p->k = t;\n"), [])
        self.assertEqual(outs("expr-not-local", "    int t = g(a);\n    p->m = t;\n"), [])


class HoistCounterTest(unittest.TestCase):
    LOOPS = ("    p->k = 0;\n    for (unsigned int i = 0; i < p->n; i++) {\n        p->m[i] = 0;\n    }\n"
             "    if (a) {\n        for (unsigned int i = 0; i < p->n; i++) {\n            p->m[i] = b;\n        }\n    }\n")
    SHARED = ("    unsigned int i;\n    p->k = 0;\n    for (i = 0; i < p->n; i++) {\n        p->m[i] = 0;\n    }\n"
              "    if (a) {\n        for (i = 0; i < p->n; i++) {\n            p->m[i] = b;\n        }\n    }\n")

    def test_loops_share_one_function_scope_counter_and_back(self):
        got = outs("hoist-counter", self.LOOPS)
        self.assertTrue(has(got, self.SHARED), got)
        self.assertTrue(has(got, self.SHARED.replace("    unsigned int i;\n    p->k = 0;\n", "    p->k = 0;\n    unsigned int i;\n")), got)
        self.assertTrue(has(outs("hoist-counter", self.SHARED), self.LOOPS), outs("hoist-counter", self.SHARED))

    def test_refused_when_the_name_means_something_else_outside_the_loops(self):
        self.assertEqual(outs("hoist-counter", "    for (int a = 0; a < b; a++) {\n        p->m = a;\n    }\n"), [])
        used = "    int i;\n    for (i = 0; i < b; i++) {\n        p->m = i;\n    }\n    p->k = i;\n"
        self.assertEqual(outs("hoist-counter", used), [])


HELPERS = """struct S;
static inline void Clear(S* self, int v) {
    for (unsigned int i = 0; i < self->n; i++) {
        self->m[i] = v;
    }
}

static inline int Count(S* self) {
    return self->n + 1;
}

void f(int a, int b, float x, S* p) {
    Clear(p, a);
    p->k = Count(p) * b;
}
"""


class InlineUnwrapTest(unittest.TestCase):
    def test_void_helper_written_out_and_its_definition_kept(self):
        got = whole("inline-unwrap", HELPERS)
        hit = [g for g in got if "Clear(p" not in g]
        self.assertIn("static inline void Clear(S* self, int v) {", hit[0])
        self.assertEqual(len(hit), 1, got)
        self.assertIn("    for (unsigned int i = 0; i < p->n; i++) {\n        p->m[i] = a;\n    }\n    p->k = Count(p) * b;", hit[0])

    def test_expression_helper_written_as_its_expression(self):
        got = whole("inline-unwrap", HELPERS)
        self.assertTrue(any("p->k = (p->n + 1) * b;" in g for g in got), got)

    def test_written_out_loop_shares_the_callers_counter_in_one_candidate(self):
        src = HELPERS.replace("    Clear(p, a);\n", "    for (unsigned int i = 0; i < p->n; i++) {\n        p->m[i] = b;\n    }\n    Clear(p, a);\n")
        got = whole("inline-unwrap", src)
        want = ("    unsigned int i;\n    for (i = 0; i < p->n; i++) {\n        p->m[i] = b;\n    }\n"
                "    for (i = 0; i < p->n; i++) {\n        p->m[i] = a;\n    }\n")
        self.assertTrue(any(want in g and "Clear(p" not in g for g in got), got)

    def test_refused_for_a_compound_argument_or_a_captured_name(self):
        self.assertFalse(any("Clear(p" not in g for g in whole("inline-unwrap", HELPERS.replace("Clear(p, a);", "Clear(p, a + 1);"))))
        captured = HELPERS.replace("void f(int a, int b, float x, S* p) {", "void f(int a, int b, float x, S* p) {\n    int i = b;")
        self.assertFalse(any("Clear(p" not in g for g in whole("inline-unwrap", captured.replace("Clear(p, a);", "Clear(p, i);"))))



class NoForwardingInlineMoveTest(unittest.TestCase):
    def test_the_search_has_no_move_that_routes_a_call_through_a_wrapper(self):
        # a call through a forwarding inline is a device (it only moves registers): the judge refuses it
        self.assertNotIn("inline-wrap-call", [r.name for r in SOURCE_RULES])

    def test_prototype_reads_the_return_type(self):
        from tools.dk.platforms.gc_mwcc.sourcemoves import prototype
        src = 'struct S;\nextern "C" int parse(const char* text, int base);\nS* find(S* s);\nvoid f() {\n}\n'
        self.assertEqual(prototype(src, "parse", len(src))[:2], ("int", [("const char*", "text"), ("int", "base")]))
        self.assertEqual(prototype(src, "find", len(src))[0], "S*")
        self.assertIsNone(prototype(src, "missing", len(src)))

class InlineWrapTest(unittest.TestCase):
    def test_flag_block_moves_into_an_inline(self):
        src = "struct S;\nvoid f(int a, int b, float x, S* p) {\n    bool ok = true;\n    if (a < 2 || p->m != 0) {\n        ok = false;\n    }\n    p->k = ok;\n}\n"
        got = whole("inline-wrap", src)
        self.assertEqual(len(got), 1, got)
        self.assertIn("static inline bool UnkValue3(int a, S* p) {\n    bool ok = true;\n    if (a < 2 || p->m != 0) {\n        ok = false;\n    }\n"
                      "    return ok;\n}\n\nvoid f(", got[0])
        self.assertIn("    bool ok = UnkValue3(a, p);\n    p->k = ok;", got[0])

    def test_refused_when_the_condition_writes(self):
        src = "struct S;\nvoid f(int a, int b, float x, S* p) {\n    bool ok = true;\n    if (a++ < 2) {\n        ok = false;\n    }\n    p->k = ok;\n}\n"
        self.assertEqual(whole("inline-wrap", src), [])


class ReadbackGlobalTest(unittest.TestCase):
    BODY = ("    float ay = p->y;\n    gA.x = p->x;\n    gA.y = ay;\n    gB.x = x;\n"
            "    gC.x = (p->x + x) / 2.0f;\n    gC.y = (ay + x) / 2.0f;\n")

    def test_values_read_back_from_the_globals_just_written(self):
        raw = outs("readback-global", self.BODY)
        self.assertTrue(all(GUARD in g for g in raw), raw)
        got = clean(raw)
        self.assertTrue(has(got, "float ay = p->y; gA.x = p->x; gA.y = ay; gB.x = x; gC.x = (gA.x + gB.x) / 2.0f; gC.y = (gA.y + gB.x) / 2.0f;"), got)
        self.assertTrue(has(got, "float ay = p->y; gA.x = p->x; gA.y = ay; gB.x = x; gC.x = (p->x + gB.x) / 2.0f; gC.y = (gA.y + gB.x) / 2.0f;"), got)

    def test_the_alias_assumption_is_said_in_the_label(self):
        src = "void f(int a, int b, float x, S* p) {\n" + self.BODY + "}\n"
        s = Site(src, cbody.parse_body(src, src.index("{")))
        labels = [label for _, label, _ in candidates(s, [BY_NAME["readback-global"]], groups=False)]
        self.assertTrue(any("do not alias" in x for x in labels), labels)
        self.assertTrue(any("local value(s)" in x and "alias" not in x for x in labels), labels)

    def test_stops_at_a_call_a_pointer_store_or_a_rewrite_of_the_global(self):
        self.assertEqual(outs("readback-global", "    gA.x = x;\n    g(p);\n    gC.x = x;\n"), [])
        self.assertEqual(outs("readback-global", "    gA.x = x;\n    p->m = 1.0f;\n    gC.x = x;\n"), [])
        self.assertEqual(outs("readback-global", "    gA.x = x;\n    gA.x = 0.0f;\n    gC.x = x;\n"), [])
        self.assertEqual(outs("readback-global", "    gA.x = x;\n    x = 1.0f;\n    gC.x = x;\n"), [])
        self.assertEqual(outs("readback-global", "    float t;\n    t = x;\n    gC.x = x;\n"), [])


class SetterPatternTest(unittest.TestCase):
    def test_a_parameter_read_twice_matches_one_argument(self):
        from tools.dk.platforms.gc_mwcc.sourcemoves import _setter_pattern
        pat = _setter_pattern("mA = v + v;", "v")
        m = pat.match("mA = (x) + (x);")
        self.assertEqual(m.group("arg"), "(x)")
        self.assertIsNone(pat.match("mA = x + y;"))
        self.assertEqual(_setter_pattern("mA = v;", "v").match("mA = k * 2;").group("arg"), "k * 2")


if __name__ == "__main__":
    unittest.main()


SLOT_HEAD = """struct Vec { float x, y, z; };
struct Copy : Vec {
    Copy(const Vec& v) { *(Vec*)this = v; }
    ~Copy() {}
};
struct Tri : Vec {
    Tri(float a, float b, float c) { x = a; y = b; z = c; }
};
void use(Vec* a, Vec* b);
float dot(Vec* a, Vec* b);
"""


class DeclSlotOrderTest(unittest.TestCase):
    def test_two_class_locals_declared_first_in_either_order_then_filled(self):
        src = SLOT_HEAD + "void f(Vec* p, Vec* q) {\n    Copy a(p[0]);\n    Copy b(q[1]);\n    use(&a, &b);\n}\n"
        got = whole("decl-slot-order", src)
        self.assertTrue(any(g.count("\n    Copy() {}") == 1 and "Copy b; Copy a; static_cast<Vec&>(a) = p[0]; "
                            "static_cast<Vec&>(b) = q[1];" in norm(g) for g in got), got)
        self.assertTrue(any("Copy a; Copy b; static_cast<Vec&>(a) = p[0];" in norm(g) for g in got), got)

    def test_named_local_used_once_as_an_argument_becomes_a_temporary(self):
        src = SLOT_HEAD + "void f(Vec* p, Vec* d) {\n    Tri t(d->x, d->y, -d->z);\n    use(p, &t);\n}\n"
        self.assertTrue(any("use(p, &Tri(d->x, d->y, -d->z));" in norm(g) for g in whole("decl-slot-order", src)))
        src = SLOT_HEAD + ("float f(Vec* p, Vec* r) {\n    Vec n;\n    n.x = r->x;\n    n.y = r->y;\n    n.z = r->z;\n"
                           "    return dot(p, &n);\n}\n")
        got = [norm(g) for g in whole("decl-slot-order", src, "float f(")]
        self.assertTrue(any("Vec n;" not in g and "return dot(p, &Copy(*r));" in g for g in got), got)

    def test_refused_for_two_uses_a_stored_address_or_a_write_between(self):
        twice = SLOT_HEAD + "void f(Vec* p, Vec* d) {\n    Tri t(d->x, 1.0f, 2.0f);\n    use(p, &t);\n    use(&t, p);\n}\n"
        stored = SLOT_HEAD + "void f(Vec* p, Vec* d) {\n    Tri t(d->x, 1.0f, 2.0f);\n    Vec* k = &t;\n    use(p, k);\n}\n"
        written = SLOT_HEAD + "void f(Vec* p, Vec* d) {\n    Tri t(d->x, 1.0f, 2.0f);\n    d = p;\n    use(p, &t);\n}\n"
        for src in (twice, stored, written):
            self.assertFalse([g for g in whole("decl-slot-order", src) if "&Tri(" in g], src)

    def test_judge_takes_an_empty_default_constructor_as_a_note(self):
        from tools.dk.platforms.gc_mwcc.judge import _EMPTY_CTOR
        self.assertTrue(_EMPTY_CTOR.match("    Copy() {}"))
        self.assertFalse(_EMPTY_CTOR.match("    Copy() { x = 0; }"))


class InlineDepthTest(unittest.TestCase):
    def test_arguments_named_inside_a_copy_of_the_helper_in_argument_order(self):
        src = ("extern int dev[4];\nextern unsigned int eff[4];\nvoid push(int d, unsigned int* e, float s);\n"
               "static inline void Force(int d, unsigned int* e, float s) {\n    push(d, e, s > 0.0f ? 1.0f : s);\n}\n"
               "void f(int port, float s) {\n    Force(dev[port], &eff[port], s);\n}\n")
        got = [norm(g) for g in whole("inline-depth", src)]
        self.assertTrue(any("static inline void ForcePort(int port, float s) { int d = dev[port]; "
                            "unsigned int* e = &eff[port]; push(d, e, s > 0.0f ? 1.0f : s); }" in g
                            and "ForcePort(port, s);" in g for g in got), got)
        self.assertFalse([g for g in got if re.search(r"inline \w+\([^)]*\) \{ return Force\(", g)], got)

    def test_setter_called_and_helper_written_shallower_in_called_functions(self):
        src = ("struct T { int a, b; int len(); void set(int v); void move(int v); };\n"
               "static inline int clamp(int v, int n) { return v < n ? v : n; }\n"
               "static inline int pos(T* t) { return clamp(t->a, t->len()); }\n"
               "static inline int first(T* t) {\n    int c = pos(t);\n    return c < t->b ? c : t->b;\n}\n"
               "void T::set(int v) {\n    b = clamp(v, len());\n}\n"
               "void T::move(int v) {\n    a = v;\n    int p = a;\n    b = clamp(p, len());\n}\n"
               "void f(T* t) {\n    t->move(first(t));\n}\n")
        got = [norm(g) for g in whole("inline-depth", src, "void f(")]
        self.assertTrue(any("a = v; set(a); }" in g for g in got), got)
        self.assertTrue(any("int c = (clamp(t->a, t->len()));" in g for g in got), got)

    def test_judge_shows_edits_inside_called_functions_and_rejects_others(self):
        from tools.dk.platforms.gc_mwcc.judge import called_edits, review_split
        before = ("static inline int g(int v) {\n    int c = v;\n    return c;\n}\n"
                  "static inline int h(int v) {\n    return v;\n}\n"
                  "int f(int v) {\n    return g(v);\n}\n")
        after = before.replace("    int c = v;\n    return c;", "    return v;")
        self.assertEqual([n for n, _, _ in called_edits(before, after, "f")], ["g"])
        reject, judgment = review_split(before, after, "f")
        self.assertFalse([r for r in reject if "outside" in r], reject)
        self.assertTrue([j for j in judgment if "called function(s) g" in j], judgment)
        other = before.replace("    return v;\n}\nint f", "    return v + 0;\n}\nint f")
        reject, _ = review_split(before, other, "f")
        self.assertTrue([r for r in reject if "outside" in r], reject)


def unchanged_behaviour(src: str, new: str, fn: str = "void f(") -> list[str]:
    from tools.dk.core.behaviour import flags
    b = cbody.parse_body(src, src.index("{", src.index(fn)), cbody.type_names(src))
    a = cbody.parse_body(new, new.index("{", new.index(fn)), cbody.type_names(new))
    return flags(src, b, new, a)


class CastMaskTest(unittest.TestCase):
    def test_both_directions_with_an_int_guard(self):
        body = "    p->k = ((p->m & 0xFF) << 16) | (unsigned short)b;\n"
        raw = outs("cast-mask", body)
        self.assertTrue(raw and all("== (int*)0" in g for g in raw), raw)
        got = clean(raw)
        self.assertTrue(has(got, "p->k = ((unsigned char)p->m << 16) | (unsigned short)b;"), got)
        self.assertTrue(has(got, "p->k = ((p->m & 0xFF) << 16) | (b & 0xFFFF);"), got)

    def test_all_sites_at_once_and_the_units_spelling(self):
        body = "    u8 c = (u8)a;\n    p->k = (a & 0xFF) + (b & 0xFF);\n"
        got = clean(outs("cast-mask", body))
        self.assertTrue(has(got, "u8 c = (u8)a; p->k = (u8)a + (u8)b;"), got)
        self.assertTrue(has(got, "u8 c = (a & 0xFF); p->k = (a & 0xFF) + (b & 0xFF);"), got)

    def test_not_in_call_arguments_sizeof_or_on_literals(self):
        self.assertEqual(outs("cast-mask", "    g(a & 0xFF);\n    p->k = sizeof(a & 0xFF);\n    p->n = (unsigned char)1;\n"), [])
        got = clean(outs("cast-mask", "    g(a & 0xFF);\n", cplusplus=False))
        self.assertTrue(has(got, "g((unsigned char)a);"), got)

    def test_behaviour_stays_clean(self):
        src = "void f(int a, int b, float x, S* p) {\n    p->k = (p->m & 0xFF) << 16;\n    g(p);\n}\n"
        for new in clean(outs("cast-mask", src[src.index("{") + 2:-2])):
            whole_new = src[:src.index("{") + 2] + new + "}\n"
            self.assertEqual(unchanged_behaviour(src, whole_new), [], new)


class ParamOrderTest(unittest.TestCase):
    SRC = ('typedef void (*Fn)(int, float*, float);\n'
           'extern "C" void h(int k, float v);\n'
           'void f(int a, int b, float x, S* p) {\n'
           '    h(a, x * 2.0f);\n'
           '    ((Fn)p->fn)(a, p->buf, x);\n'
           '    ((void (*)(int, float))p->go)(b, 1.0f);\n'
           '}\n')

    def test_declaration_and_calls_reordered_across_register_files(self):
        got = whole("param-order", self.SRC)
        self.assertTrue(any('extern "C" void h(float v, int k);' in g and "h(x * 2.0f, a);" in g for g in got), got)
        self.assertTrue(any("typedef void (*Fn)(int, float, float*);" in g and "((Fn)p->fn)(a, x, p->buf);" in g
                            for g in got), got)
        self.assertTrue(any("((void (*)(float, int))p->go)(1.0f, b);" in g for g in got), got)
        self.assertFalse(any("(float*, int" in g or "(p->buf, a" in g for g in got), got)   # same file: never swapped

    def test_refused_for_cpp_symbols_other_users_and_impure_arguments(self):
        cpp = "void h(int k, float v);\nvoid f(int a, float x) {\n    h(a, x);\n}\n"
        self.assertEqual(whole("param-order", cpp), [])
        other = ('extern "C" void h(int k, float v);\nvoid g(int a) {\n    h(a, 1.0f);\n}\n'
                 'void f(int a, float x) {\n    h(a, x);\n}\n')
        self.assertEqual(whole("param-order", other), [])
        impure = 'extern "C" void h(int k, float v);\nvoid f(int a, float x) {\n    h(a++, x);\n}\n'
        self.assertEqual(whole("param-order", impure), [])

    def test_behaviour_stays_clean(self):
        for new in whole("param-order", self.SRC):
            self.assertEqual(unchanged_behaviour(self.SRC, new), [], new)


class HoistDeclTest(unittest.TestCase):
    BODY = ("    int n = 0;\n    if (a) {\n        int k = a * 2;\n        p->m = k + n;\n"
            "        for (int i = 0; i < k; i++) {\n            float t;\n            t = x;\n            p->f = t;\n        }\n    }\n")

    def test_block_local_declared_at_function_scope(self):
        got = outs("hoist-decl", self.BODY)
        self.assertTrue(has(got, self.BODY.replace("        int k = a * 2;", "        k = a * 2;").replace(
            "    int n = 0;\n", "    int k;\n    int n = 0;\n")), got)
        self.assertTrue(has(got, self.BODY.replace("        int k = a * 2;", "        k = a * 2;").replace(
            "    int n = 0;\n", "    int n = 0;\n    int k;\n")), got)
        self.assertTrue(has(got, self.BODY.replace("            float t;\n", "").replace(
            "    int n = 0;\n", "    int n = 0;\n    float t;\n")), got)
        every = [g for g in got if "int k;" in g and "float t;\n    if" in g]
        self.assertTrue(every, got)

    def test_and_back_where_it_is_first_assigned(self):
        body = "    int k;\n    p->n = 1;\n    if (a) {\n        k = a * 2;\n        p->m = k;\n    }\n"
        got = outs("hoist-decl", body)
        self.assertTrue(has(got, "p->n = 1; if (a) { int k = a * 2; p->m = k; }"), got)

    def test_refused_when_the_name_is_used_outside_its_block(self):
        body = "    if (a) {\n        int k = a;\n        p->m = k;\n    }\n    p->n = k;\n"
        self.assertEqual(outs("hoist-decl", body), [])
        back = "    int k;\n    if (a) {\n        p->m = k;\n        k = a;\n    }\n"
        self.assertEqual(outs("hoist-decl", back), [])

    def test_behaviour_stays_clean(self):
        src = "void f(int a, int b, float x, S* p) {\n" + self.BODY + "}\n"
        for new in outs("hoist-decl", self.BODY):
            whole_new = "void f(int a, int b, float x, S* p) {\n" + new + "}\n"
            self.assertEqual(unchanged_behaviour(src, whole_new), [], new)
