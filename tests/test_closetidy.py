import unittest

from tools.dk.core import cbody
from tools.dk.platforms.gc_mwcc import closetidy


def parsed(src: str):
    f = cbody.functions(src)[0]
    return cbody.parse_body(src, f.open, cbody.type_names(src))


HEAD = "void f(Car* car, Vec* force, Vec* vel, float speed) {\n"


class SharedCopiesTest(unittest.TestCase):
    def test_copies_of_one_expression_become_one_local(self):
        src = (HEAD + "    __typeof__(-(0.5f * car->k)) t0 = -(0.5f * car->k);\n    force->x = vel->x * (t0 * speed);\n"
               "    __typeof__(-(0.5f * car->k)) t1 = -(0.5f * car->k);\n    force->y = vel->y * (t1 * speed);\n"
               "    __typeof__(-(0.5f * car->k)) t2 = -(0.5f  *  car->k);\n    force->z = vel->z * (t2 * speed);\n}\n")
        [(label, new)] = closetidy.shared_copies(src, parsed(src))
        self.assertEqual(new, HEAD + "    __typeof__(-(0.5f * car->k)) t0 = -(0.5f * car->k);\n    force->x = vel->x * (t0 * speed);\n"
                         "    force->y = vel->y * (t0 * speed);\n    force->z = vel->z * (t0 * speed);\n}\n")
        self.assertEqual(label, "3 copies of -(0.5f * car->k) -> the one local t0")

    def test_other_expressions_and_other_blocks_stay(self):
        src = (HEAD + "    __typeof__(car->k) t0 = car->k;\n    force->x = t0;\n    if (speed) {\n"
               "        __typeof__(car->k) t1 = car->k;\n        force->y = t1;\n    }\n"
               "    __typeof__(car->j) t2 = car->j;\n    force->z = t2;\n}\n")
        self.assertEqual(closetidy.shared_copies(src, parsed(src)), [])
        # a typed local is the author's, never merged
        typed = HEAD + "    float a = car->k;\n    float b = car->k;\n    force->x = a + b;\n}\n"
        self.assertEqual(closetidy.shared_copies(typed, parsed(typed)), [])


class DeadDeclarationsTest(unittest.TestCase):
    START = HEAD + "    Vec* entries;\n    int n, used, count;\n    entries = vel;\n    n = 1;\n    used = n;\n    count = used;\n    force->x = count + entries->x;\n}\n"

    def test_a_local_the_search_left_unused_goes(self):
        after = self.START.replace("    entries = vel;\n", "    Vec* t0 = vel;\n").replace("entries->x", "t0->x") \
            .replace("    used = n;\n    count = used;\n", "    count = n;\n")
        [(label, new)] = closetidy.dead_declarations(after, parsed(after), self.START, parsed(self.START))
        self.assertEqual(label, "dropped the unused declarations of entries, used")
        self.assertEqual(new, HEAD + "    int n, count;\n    Vec* t0 = vel;\n    n = 1;\n    count = n;\n    force->x = count + t0->x;\n}\n")

    def test_one_the_start_source_already_left_unused_stays(self):
        start = self.START.replace("    Vec* entries;\n", "    Vec* entries;\n    int spare;\n")
        self.assertEqual(closetidy.dead_declarations(start, parsed(start), start, parsed(start)), [])
        self.assertEqual(closetidy.dead_declarations(self.START, parsed(self.START)), [])
        # without a start source every unused, valueless declaration is listed
        [(label, _new)] = closetidy.dead_declarations(start, parsed(start))
        self.assertIn("spare", label)

    def test_a_declaration_with_a_value_is_never_dropped(self):
        src = HEAD + "    int unused = car->Next();\n    force->x = 1;\n}\n"
        self.assertEqual(closetidy.dead_declarations(src, parsed(src)), [])


if __name__ == "__main__":
    unittest.main()
