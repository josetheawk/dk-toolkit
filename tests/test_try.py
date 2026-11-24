import unittest

from tools.dk.platforms.gc_mwcc.trycmd import definition, label, split_variants, spliced

SRC = 'int g;\nextern "C" int f(int a) {\n    return a + 1;\n}\nint h() { return 2; }\n'


class TryTest(unittest.TestCase):
    def test_variants_replace_the_definition(self):
        vs = split_variants("int f2;\nextern \"C\" int f(int a) {\n    return 1 + a;\n}\n// ---\n\n"
                            "extern \"C\" int f(int a) {\n    return a + 1;\n}\n")
        self.assertEqual(len(vs), 2)
        span = definition(SRC, "f")
        new = spliced(SRC, span, vs[0])
        self.assertEqual(new, 'int g;\nint f2;\nextern "C" int f(int a) {\n    return 1 + a;\n}\nint h() { return 2; }\n')
        self.assertEqual(label(SRC[span[0]:span[1]], vs[0]), "line 1: int f2;")
        self.assertEqual(label(SRC[span[0]:span[1]], vs[1]), "(same as the current definition)")

    def test_a_new_function_goes_in_by_address(self):
        from tools.dk.platforms.gc_mwcc.trycmd import insertion_point
        src = "int a() {\n    return 1;\n}\n\n// c's comment\nint c() {\n    return 3;\n}\n"
        at = insertion_point(src, 0x200, {"a": 0x100, "c": 0x300})
        self.assertEqual(src[at:].splitlines()[0], "// c's comment")
        new = spliced(src, (at, at), "int b() {\n    return 2;\n}\n")
        self.assertIn("}\n\nint b() {\n    return 2;\n}\n\n// c's comment\nint c()", new)
        self.assertEqual(insertion_point(src, 0x400, {"a": 0x100, "c": 0x300}), len(src))

    def test_a_mangled_symbol_finds_its_definition(self):
        src = "struct A { void m(int); };\nvoid A::m(int x) {\n}\n"
        self.assertEqual(definition(src, "m__1AFi"), (src.index("void A::m"), len(src) - 1))
        self.assertIsNone(definition(src, "missing__Fv"))

    def test_a_variant_rewrites_a_helper_too(self):
        from tools.dk.platforms.gc_mwcc.trycmd import variant_text
        src = ("static inline int h(int x) {\n    return x;\n}\n\n"
               "int f(int a) {\n    return h(a);\n}\n\nint g() { return h(1); }\n")
        chunk = "static inline int h(int x) {\n    return x + 0;\n}\n\nint f(int a) {\n    return h(a);\n}\n"
        new = variant_text(src, "f", chunk, definition(src, "f"))
        self.assertEqual(new.count("static inline int h("), 1)
        self.assertIn("return x + 0;", new)
        self.assertLess(new.index("int h("), new.index("int f("))
        self.assertIn("int g() { return h(1); }", new)
        plain = "int f(int a) {\n    return 2;\n}\n"
        self.assertEqual(variant_text(src, "f", plain, definition(src, "f")),
                         spliced(src, definition(src, "f"), plain))

    def test_a_member_is_found_by_its_class_and_parameters(self):
        src = ("class A { public: virtual int vf1(int); };\nclass B { public: virtual int vf1(int); };\n"
               "int A::vf1(int x) {\n    return x;\n}\n\nint B::vf1(int x) {\n    return x + 1;\n}\n"
               "namespace N {\nstruct C {\n    void f(int a) {\n    }\n    void f(int a, int b) {\n    }\n};\n}\n")
        a = definition(src, "vf1__1AFi")
        b = definition(src, "vf1__1BFi")
        self.assertEqual(src[a[0]:a[1]].splitlines()[0], "int A::vf1(int x) {")
        self.assertEqual(src[b[0]:b[1]].splitlines()[0], "int B::vf1(int x) {")
        two = definition(src, "f__Q21N1CFii")
        self.assertEqual(src[two[0]:two[1]].split("{")[0].strip(), "void f(int a, int b)")
        self.assertIsNone(definition("int B::vf1(int x) {\n    return x;\n}\n", "vf1__1AFi"))   # another class's
        self.assertIsNotNone(definition('extern "C" int g() {\n    return 1;\n}\n', "g"))


class AttemptKey(unittest.TestCase):
    """The attempt memo's key: the definition, plus the lines a variant adds outside it."""
    BASE = "static inline int H(int a) { return a; }\n\nint f(int x) {\n    return H(x);\n}\n"

    def test_same_body_with_another_helper_is_another_attempt(self):
        from tools.dk.platforms.gc_mwcc.trycmd import attempt_key
        plain = attempt_key(self.BASE, "f", self.BASE)
        self.assertEqual(plain, attempt_key(self.BASE, "f"))                    # old keys stay valid
        self.assertEqual(plain, attempt_key(self.BASE.replace("    return", "\treturn"), "f", self.BASE))
        helper = "static inline int G(int a) { return a + 0; }\n" + self.BASE
        self.assertNotEqual(plain, attempt_key(helper, "f", self.BASE))
        other = "static inline int G(int a) { return 0 + a; }\n" + self.BASE
        self.assertNotEqual(attempt_key(helper, "f", self.BASE), attempt_key(other, "f", self.BASE))


if __name__ == "__main__":
    unittest.main()


class ShowRowsTest(unittest.TestCase):
    """`--show` output: the row cap and its note (trycmd.clip_rows), and the option's default."""

    def test_clip_rows_keeps_the_cap_and_says_how_many_are_left(self):
        from tools.dk.platforms.gc_mwcc.trycmd import clip_rows
        rows = [f"r{i}" for i in range(5)]
        self.assertEqual(clip_rows(rows, 0), "r0\nr1\nr2\nr3\nr4")
        self.assertEqual(clip_rows(rows, 5), "r0\nr1\nr2\nr3\nr4")
        out = clip_rows(rows, 2)
        self.assertTrue(out.startswith("r0\nr1\n"))
        self.assertIn("3 more rows", out)
        self.assertIn("--show-rows 0", out)

    def test_show_rows_defaults_to_80_and_show_mentions_atoms(self):
        import argparse
        from tools.dk.platforms.gc_mwcc.trycmd import _configure
        p = argparse.ArgumentParser()
        _configure(p)
        a = p.parse_args(["u", "f"])
        self.assertEqual(a.show_rows, 80)
        self.assertEqual(a.show, -1)
        self.assertEqual(p.parse_args(["u", "f", "--show", "2", "--show-rows", "0"]).show_rows, 0)
        self.assertIn("atoms", next(x for x in p._actions if "--show" in x.option_strings).help)


class MergeVariant(unittest.TestCase):
    """A variant with only helpers or inlines is merged into the unit by name; the function stays."""
    SRC = ("struct A {\n    int get() { return x; }\n    int x;\n};\n\n"
           "static inline int h(int x) {\n    return x;\n}\n\n"
           "int f(A* a) {\n    return h(a->get());\n}\n\nint g() { return h(1); }\n")

    def merge(self, chunk, src=None):
        from tools.dk.platforms.gc_mwcc.trycmd import definition, merge_variant
        src = src or self.SRC
        return merge_variant(src, "f", chunk, definition(src, "f"))

    def test_a_helper_alone_replaces_its_definition_and_keeps_the_function(self):
        text, note = self.merge("static inline int h(int x) {\n    return x + 0;\n}\n")
        self.assertEqual(text, self.SRC.replace("    return x;\n}\n\nint f", "    return x + 0;\n}\n\nint f"))
        self.assertIn("replaced h", note)
        self.assertIn("f kept as it is", note)

    def test_a_member_written_qualified_replaces_the_in_class_one(self):
        text, _ = self.merge("int A::get() { return x + 1; }\n")
        self.assertIn("struct A {\n    int get() { return x + 1; }", text)
        self.assertEqual(text.count("get()"), 2)                                 # the definition and the call

    def test_a_new_helper_and_a_declaration_go_in_before_the_first_replaced_one(self):
        text, note = self.merge("extern int k;\nstatic inline int j(int x) { return x + k; }\n"
                                "static inline int h(int x) {\n    return j(x);\n}\n")
        self.assertLess(text.index("extern int k;"), text.index("int j("))
        self.assertLess(text.index("int j("), text.index("int h("))
        self.assertIn("return j(x);", text)
        self.assertIn("added j", note)

    def test_a_variant_with_the_function_still_replaces_it(self):
        text, note = self.merge("int f(A* a) {\n    return a->x;\n}\n")
        self.assertIn("return a->x;", text)
        self.assertEqual(note, "")

    def test_what_cannot_be_merged_is_named(self):
        from tools.dk.platforms.gc_mwcc.trycmd import MergeError
        with self.assertRaisesRegex(MergeError, "without a `}`"):
            self.merge("static inline int h(int x) {\n    return x;\n")
        with self.assertRaisesRegex(MergeError, "defines no function"):
            self.merge("int k = 3;\n")
        overloads = self.SRC + "\nstatic int h(float y) { return 2; }\n"          # same parameter count
        with self.assertRaisesRegex(MergeError, "h has 2 definitions"):
            self.merge("static int h(float y) { return 3; }\n", overloads)
        from tools.dk.platforms.gc_mwcc.trycmd import merge_variant
        with self.assertRaisesRegex(MergeError, "not written yet"):
            merge_variant("int g() { return 1; }\n", "f", "static int h() { return 1; }\n", (0, 0))


class VariantLabels(unittest.TestCase):
    """Each variant is numbered and labelled, says what it changed, and repeats are collapsed."""

    def test_label_line_names_the_variant(self):
        from tools.dk.platforms.gc_mwcc.trycmd import variant_label
        self.assertEqual(variant_label("// label: own counter\nint f() {}\n"), ("own counter", "int f() {}\n"))
        self.assertEqual(variant_label("int f() {}\n"), ("", "int f() {}\n"))

    def test_change_summary_names_the_touched_definition_and_first_line(self):
        from tools.dk.platforms.gc_mwcc.trycmd import change_summary
        src = MergeVariant.SRC
        new = src.replace("    return x;\n", "    int y = x;\n    return y;\n")
        s = change_summary(src, new)
        self.assertTrue(s.startswith("h: +2 -1 lines, first line 7: int y = x;"), s)
        self.assertEqual(change_summary(src, src), "(same as the current source)")

    def test_duplicates_are_collapsed_onto_the_first(self):
        from tools.dk.platforms.gc_mwcc.trycmd import Variant, mark_duplicates
        vs = [Variant(1, "a", "", "X"), Variant(2, "b", "", "Y"), Variant(3, "c", "", "X"), Variant(4, "d", "", "S"),
              Variant(5, "e", "", None, error="bad")]
        mark_duplicates(vs, "S")
        self.assertEqual([v.same_as for v in vs], ["", "", "v1 [a]", "the current source", ""])
        self.assertEqual(vs[0].tag, "v1 [a]")

    def test_best_line_gives_the_key_and_why(self):
        from tools.dk.platforms.gc_mwcc import tryatoms
        base = tryatoms.Row((), "", percent=97.0, key=(0, 3, -1, 4, -97.0, 9, 0), e=object(), rules_left=["r1", "r2"])
        best = tryatoms.Row((), "", percent=96.5, key=(0, 1, -2, 2, -96.5, 9, 1), e=object(), rules_left=["r1"],
                            name="v2 [x.cpp#2]", note="f: +1 -1 lines")
        line = tryatoms.best_line(best, base, [], True)
        self.assertIn("best: v2 [x.cpp#2]", line)
        self.assertIn("shape 1, rules left 1, sat 2, wrong 2, 96.50%", line)
        self.assertIn("better than now", line)
        self.assertIn("fewest shape rows", line)
        plain = tryatoms.best_line(tryatoms.Row((), "", percent=90.0, key=(0, False, -90.0), name="v1 [a]"),
                                   tryatoms.Row((), "", percent=95.0, key=(0, False, -95.0)), [], False)
        self.assertIn("no better than now", plain)
        self.assertEqual(tryatoms.describe(best, [], long=True), "v2 [x.cpp#2]: f: +1 -1 lines")


class ApplyBestTest(unittest.TestCase):
    def test_apply_best_needs_a_strict_gain(self):
        from tools.dk.platforms.gc_mwcc.trycmd import _configure, apply_best_ok
        import argparse
        self.assertTrue(apply_best_ok(94.0, 91.7))
        self.assertFalse(apply_best_ok(91.7, 91.7))
        self.assertFalse(apply_best_ok(90.0, 91.7))
        p = argparse.ArgumentParser()
        _configure(p)
        self.assertTrue(p.parse_args(["u", "f", "v.cpp", "--apply-best"]).apply_best)
        self.assertFalse(p.parse_args(["u", "f", "v.cpp"]).apply_best)
