"""Drafts from an unstripped binary (compiler-named pooled data) and pointers that step back."""
import types
import unittest

from tools.dk.platforms.gc_mwcc import gen, gencmd, genmerge
from tools.dk.platforms.gc_mwcc.demangle import demangle


def sym(name, address):
    return types.SimpleNamespace(name=name, address=address)


def asm(*rows):
    """dtk-form rows from (op, args); the words are not used by the lifter."""
    return gen.parse("".join(f"/* {0x80001000 + 4 * i:08X} 00000000  00 00 00 00 */\t{op} {args}\n"
                             for i, (op, args) in enumerate(rows)))


no_literals = lambda s, size, offset=0: None


class AliasTest(unittest.TestCase):
    NAMED = {"@5": [sym("@5", 0x80101234), sym("@5", 0x80205678)], "@7": [sym("@7", 0x80308010), sym("@7", 0x80308020)]}

    def test_one_name_in_two_units_is_told_apart_by_the_instruction(self):
        row = '/* 80001000 00000000  38 63 56 78 */\taddi r3, r3, "@5"@l'
        self.assertIn("addi r3, r3, lbl_80205678@l", gencmd.alias_text(row, self.NAMED, {}))

    def test_small_data_is_resolved_from_its_base_register(self):
        row = '/* 80001000 00000000  C0 02 80 20 */\tlfs f0, "@7"@sda21(r0)'      # r2 - 0x7FE0
        self.assertIn("lbl_80308020@sda21", gencmd.alias_text(row, self.NAMED, {2: 0x80310000}))
        self.assertIn('"@7"@sda21', gencmd.alias_text(row, self.NAMED, {}))        # no base known: left alone

    def test_an_ambiguous_or_unknown_reference_keeps_its_name(self):
        row = '/* 80001000 00000000  3C 60 80 31 */\tlis r3, "@7"@ha'             # both objects share the high half
        self.assertEqual(gencmd.alias_text(row, self.NAMED, {}), row)
        row = '/* 80001000 00000000  38 63 99 99 */\taddi r3, r3, "@5"@l'
        self.assertEqual(gencmd.alias_text(row, self.NAMED, {}), row)


class StringTest(unittest.TestCase):
    def test_c_string(self):
        self.assertEqual(gencmd.c_string(b'a "b"\n\0\0'), '"a \\"b\\"\\n"')
        for raw in (b"\0\0\0\0", b"no end", b"a\0b\0", b"\x80\x12\0"):
            self.assertIsNone(gencmd.c_string(raw))

    def context(self, **aliases):
        ctx = gencmd.Context.__new__(gencmd.Context)
        ctx.aliases = aliases
        return ctx

    def test_a_pooled_string_is_written_as_a_literal_and_its_parameter_typed(self):
        ctx = self.context(lbl_80190F70='"no %s\\n"')
        out = ctx.write_strings('struct Unk80190F70;\nextern Unk80190F70 lbl_80190F70;\nextern "C" void f(int, void*, ...);\n'
                                "void g() {\n    f(1, &lbl_80190F70);\n}\n")
        self.assertEqual(out, 'extern "C" void f(int, const char*, ...);\nvoid g() {\n    f(1, "no %s\\n");\n}\n')

    def test_other_compiler_named_data_is_reported_not_declared(self):
        ctx = self.context(lbl_80190F70=None)
        self.assertEqual(ctx.unwritable("extern U lbl_80190F70;"), "lbl_80190F70")
        self.assertIsNone(ctx.unwritable("extern U lbl_80190F74;"))             # an ordinary auto name


class StepBackTest(unittest.TestCase):
    OWN = demangle("Pop__FPPiPv")

    def text(self, rows, name="Pop", own=None):
        lifted = gen.lift(asm(*rows), no_literals, own=own or self.OWN)
        return gen.render_tu(lifted, False, "G", name, gen.variants(lifted)[:1], {}, display=True, cxx_free=True)[0]

    def test_pop(self):
        src = self.text([("lha", "r4, count@sda21(r0)"), ("lwz", "r0, 0x0(r3)"), ("slwi", "r4, r4, 2"),
                         ("subf", "r0, r4, r0"), ("stw", "r0, 0x0(r3)"), ("blr", "")])
        self.assertIn("*arg0 = *arg0 - count;", src)

    def test_push_writes_through_the_stored_pointer(self):
        src = self.text([("lha", "r4, count@sda21(r0)"), ("lwz", "r5, 0x0(r3)"), ("slwi", "r4, r4, 2"), ("li", "r0, 0x7"),
                         ("subf", "r4, r4, r5"), ("stw", "r4, 0x0(r3)"), ("stw", "r0, 0x0(r4)"), ("blr", "")])
        self.assertIn("*arg0 = *arg0 - count;\n    **arg0 = 7;", src)

    def test_a_short_minus_one_is_an_index_not_a_pointer(self):
        src = self.text([("lha", "r4, count@sda21(r0)"), ("lwz", "r5, 0x0(r3)"), ("subi", "r4, r4, 0x1"), ("slwi", "r4, r4, 2"),
                         ("subf", "r4, r4, r5"), ("lwz", "r0, 0x0(r4)"), ("stw", "r0, out@sda21(r0)"), ("blr", "")])
        self.assertIn("out = *(*arg0 - (count - 1));", src)

    def test_without_pointer_evidence_the_subtraction_stays_integer(self):
        src = self.text([("slwi", "r4, r4, 2"), ("subf", "r3, r4, r3"), ("blr", "")], own=demangle("Pop__Fii"))
        self.assertIn("return arg0 - (arg1 << 2);", src)


class FusedTest(unittest.TestCase):
    def test_multiply_add(self):
        for op, want in (("fmadds", "(farg0 * farg1) + farg2"), ("fmsubs", "(farg0 * farg1) - farg2"),
                         ("fnmsubs", "farg2 - (farg0 * farg1)")):
            lifted = gen.lift(asm((op, "f1, f1, f2, f3"), ("blr", "")), no_literals, own=demangle("f__Ffff"))
            src = gen.render_tu(lifted, False, "G", "f", gen.variants(lifted)[:1], {}, display=True, cxx_free=True)[0]
            self.assertIn(want, src)


class SignatureTest(unittest.TestCase):
    def test_parameters_read_after_a_local_branch_count(self):
        body = asm(("lwz", "r0, active@sda21(r0)"), ("bne", ".L_80001010"), ("b", ".L_80001014"), ("li", "r4, 0x0"),
                   ("mr", "r28, r3"), ("blr", ""))
        self.assertEqual(gen.infer_signature(body), (1, 0))

    def test_a_result_of_a_call_is_no_parameter(self):
        # a loop entered at its condition: the body reads what the call there returned
        body = asm(("b", ".L_80001008"), ("stw", "r3, 0x0(r31)"), ("bl", "next"), ("cmpwi", "r3, 0x0"),
                   ("bne", ".L_80001004"), ("blr", ""))
        self.assertEqual(gen.infer_signature(body), (0, 0))


class VoidTest(unittest.TestCase):
    def test_a_leftover_float_can_be_void(self):
        lifted = gen.lift(asm(("lfs", "f1, 0x0(r3)"), ("stfs", "f1, 0x4(r3)"), ("blr", "")), no_literals, True)
        self.assertNotIn("void", {v.ret_mode for v in gen.variants(lifted)})
        lifted.void_first = True
        self.assertEqual(gen.variants(lifted)[0].ret_mode, "void")


class GrowTest(unittest.TestCase):
    SOURCE = "struct A {\n    int m0;\n    char _pad4[0xC];\n};\n"

    def test_a_field_outside_the_padding_leaves_the_others(self):
        out = genmerge.grow_class(self.SOURCE, "A", [(0x8, 4, "int m8;"), (0x20, 4, "int m20;")], ["void F();"], {"_pad4": (4, 12)})
        self.assertIn("int m8;", out)
        self.assertIn("void F();", out)
        self.assertNotIn("m20", out)

    def test_nothing_to_add_is_none(self):
        self.assertIsNone(genmerge.grow_class(self.SOURCE, "A", [(0x20, 4, "int m20;")], [], {"_pad4": (4, 12)}))


class PasteTest(unittest.TestCase):
    SOURCE = ("struct Entry {\n    char _pad0[0x8];\n    int m8;\n};\nextern Entry* g_table;\n"
              "struct Base {\n    virtual void Slot08() = 0;\n};\nstruct Derived : Base {\n    virtual int Own() = 0;\n};\n")
    DRAFT = ("struct Unk_g_table_elem;\nstruct Unk_g_table_elem {\n    char _pad0[0x8];\n    int m8;\n};\n"
             "extern Unk_g_table_elem* g_table;\nint Get(int arg0) {\n    return g_table[arg0].m8;\n}\n")

    def test_the_sources_type_of_a_global_replaces_the_placeholder(self):
        out = genmerge.Paste.of(self.SOURCE, self.SOURCE, {}).add(self.DRAFT, 0x80001000).render()
        self.assertNotIn("Unk_g_table_elem", out)
        self.assertEqual(out.count("extern Entry* g_table;"), 1)

    def test_a_written_derived_class_keeps_its_virtuals(self):
        out = genmerge.Paste.of(self.SOURCE, self.SOURCE, {}).add(self.DRAFT, 0x80001000).render()
        self.assertIn("struct Derived : Base {\n    virtual int Own() = 0;", out)

    def test_a_field_name_a_local_shares_is_not_renamed(self):
        d = genmerge.Unit().add("struct A {\n    int m0;\n};\nvoid F(A* arg0) {\n    float m0;\n    m0 = arg0->m0;\n}\n", 1)
        self.assertFalse(genmerge.Paste._rename_field(d, d.structs["A"], "m0", "count"))


class ResultUsedTest(unittest.TestCase):
    def used(self, *after):
        ctx = types.SimpleNamespace(_callers={"f": [asm(*after)]})
        return gencmd.Context._result_used(ctx, "f")

    def test_a_read_of_f1_after_r3_was_overwritten_is_a_use(self):
        self.assertTrue(self.used(("li", "r3, 0x0"), ("stfs", "f1, 0x0(r31)")))

    def test_a_register_written_first_is_not(self):
        self.assertFalse(self.used(("lfs", "f1, 0x0(r31)"), ("fmr", "f2, f1"), ("li", "r3, 0x0"), ("stw", "r3, 0x0(r31)")))


if __name__ == "__main__":
    unittest.main()
