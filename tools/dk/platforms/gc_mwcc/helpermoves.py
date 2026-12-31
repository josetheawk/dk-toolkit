"""The candidates of `dk helpers`: one read or one float expression of a source moved behind an inline helper.

Pure text -> text. The original's small inline accessors and vector helpers leave no symbol, but a value that
comes through one takes another place in the compiler's numbering than the same expression written out. So a
function whose rows are right and whose registers are not is often one missing helper away, and one helper
usually completes every function that used it.

- `getter_moves`: a read of a global (`g`), a field (`p->m`) or an own member (`m`) becomes `UnkGet_m(p)`,
  each place alone and all of a function's places together. Types come from the unit's declarations.
- `math_moves`: `a + b * c`, `a - b * c`, `a * b`, `a / b`, `a + b`, `a - b`, `-a` and `fabs(a)` on floats
  become a call of a one-line helper with the same operation in the same order: nothing is regrouped.

- `setter_moves`, `element_moves`, `part_moves`: `p->m = v` through a setter taking the value, `a[i]` through
  an accessor returning a reference, a vector's `.x/.y/.z` through a getter.

- `type_moves`, `parameter_moves`: a declared field, global, local or parameter with the other signedness, or
  volatile; a local or parameter with another width too.

- `local_moves`: an address, field or element named in a local before its use, or a local written out.

Names are placeholders: a candidate is evidence for a helper, to be written by hand under a real name.
"""

from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Callable, Iterator

Span = tuple[int, int]
TYPE = (r"(?:const )?(?:struct |class )?(?:unsigned (?:char|short|int|long)|signed char|[A-Za-z_][\w:]*)(?:\s*\*+)?")
SCALARS = {"int", "float", "bool", "char", "short", "long", "unsigned char", "unsigned short", "unsigned int",
           "unsigned long", "signed char", "double"}
NOT_TYPES = {"return", "else", "delete", "goto", "case", "new", "throw", "using", "typedef"}
OPERAND = (r"(?:-?[A-Za-z_]\w*(?:(?:\.|->)\w+|\[[\w ]+\])*|\d+\.\d+f|\((?:[^()]|\([^()]*\))*\)"
           r"|\w+\((?:[^()]|\([^()]*\))*\))")


def with_includes(text: str, roots: list[Path], depth: int = 4, seen: set | None = None) -> str:
    """The text followed by the headers it includes, comments dropped."""
    seen = set() if seen is None else seen
    out = [text]
    for name in re.findall(r'^\s*#include "([^"]+)"', text, re.M):
        for root in roots:
            path = root / name
            if path.is_file():
                if path not in seen and depth:
                    seen.add(path)
                    out.append(with_includes(path.read_text(errors="replace"), roots, depth - 1, seen))
                break
    return re.sub(r"//[^\n]*", "", "\n".join(out))


class Types:
    """Field types per class and the globals' types, read off declarations."""

    def __init__(self, text: str):
        self.fields: dict[str, dict[str, str]] = {}
        self.bases: dict[str, str | None] = {}
        for m in re.finditer(r"\b(?:struct|class) (\w+)\s*(?::\s*(?:public )?(\w+)[^{;]*)?\{", text):
            depth, k = 1, m.end()
            while depth and k < len(text):
                depth += (text[k] == "{") - (text[k] == "}")
                k += 1
            into = self.fields.setdefault(m[1], {})
            self.bases[m[1]] = m[2]
            for f in re.finditer(r"(?:^|(?<=;))\s*(" + TYPE + r")\s*\b(\w+)(?=;)", text[m.end():k], re.M):
                into.setdefault(f[2], f[1].strip())
        self.globals = {m[2]: m[1].strip() for m in re.finditer(
            r'^(?:extern (?:"C" )?)?(?:static )?(' + TYPE + r")\s*\b(\w+)(?: = [^;{]*)?;", text, re.M)
            if m[1].split()[0] not in NOT_TYPES}

    def field(self, cls: str | None, name: str) -> str | None:
        for _ in range(8):
            if not cls:
                return None
            if name in self.fields.get(cls, {}):
                return self.fields[cls][name]
            cls = self.bases.get(cls)
        return None


def class_of(pointer: str) -> str:
    return re.sub(r"\b(?:const|struct|class)\b|\*|\s", "", pointer)


def returnable(t: str | None) -> bool:
    return bool(t) and (t.endswith("*") or t.replace("const ", "") in SCALARS)


def _name(head: str) -> str:
    m = re.search(r"([\w:~]+)\s*\(", head)
    return m[1] if m else "?"


def _line(src: str, at: int) -> int:
    return src.count("\n", 0, at) + 1


def _skipped(t: str, at: int) -> bool:
    """In a comment or a string."""
    before = t[t.rfind("\n", 0, at) + 1:at]
    return "//" in before or before.count('"') % 2 == 1


def _reads(t: str, body: int, types: Types) -> dict[tuple, list[Span]]:
    """(expression, object, its type, field, value type) -> the places that read it."""
    m = re.search(r"(\w+)::~?\w+\s*\([^{]*$", t[:body])
    this = m[1] if m else None
    names = {m[2]: m[1].strip() for m in re.finditer(r"(" + TYPE + r")\s*\b(\w+)\s*(?==|;|,|\))", t)
             if m[1].split()[0] not in NOT_TYPES}
    out: dict[tuple, list[Span]] = {}
    for q in re.finditer(r'(?<![\w.>"&])(\w+)((?:->\w+)*)', t[body:]):
        at = body + q.start()
        if _skipped(t, at):
            continue
        parts = q[0].split("->")
        first, steps = parts[0], []
        if first == "this" and this:
            now = this + "*"
        elif first in names:
            now = names[first]
        elif this and types.field(this, first):
            now = types.field(this, first)
            steps.append((first, "this", this + "*", first, now))
        elif first in types.globals:
            now = types.globals[first]
            steps.append((first, None, None, first, now))
        else:
            continue
        expr = first
        for f in parts[1:]:
            holder = now
            now = types.field(class_of(holder), f) if holder and holder.endswith("*") else None
            if not now:
                break
            steps.append((f"{expr}->{f}", expr, holder, f, now))
            expr += "->" + f
        for step in steps:
            end = at + len(step[0])
            if not returnable(step[4]):
                continue
            if re.match(r"\s*(=[^=]|\+\+|--|[-+*/|&^%]=|<<=|>>=|\[|\(|\.|:)", t[end:end + 12]):
                continue                             # written, indexed, called: not a plain read
            if re.search(r"(\+\+|--|&)$", t[:at].rstrip()):
                continue
            if step[0] == step[3] and re.search(TYPE + r"\s+$", t[max(0, at - 30):at]) and re.match(r"\s*[;,)=]", t[end:end + 3]) \
                    and not re.search(r"\b(?:return|else)\s+$", t[max(0, at - 30):at]):
                continue                             # a declaration of the name
            out.setdefault(step, []).append((at, end))
    return out


def getter_moves(src: str, spans: list[Span], types: Types) -> Iterator[tuple[str, str]]:
    """(label, new source) for every read in the functions at `spans`."""
    for lo, hi in spans:
        t = src[lo:hi]
        body = t.index("{")
        for (expr, obj, holder, f, value), places in _reads(t, body, types).items():
            name = f"UnkGet_{f}"
            while re.search(r"\b" + name + r"\(", src):
                name += "_"
            helper = (f"static inline {value} {name}({holder + ' p' if holder else ''}) {{\n"
                      f"    return {'p->' + f if holder else f};\n}}\n\n")
            for group in [[p] for p in places] + ([places] if len(places) > 1 else []):
                new = t
                for a, b in reversed(group):
                    new = new[:a] + f"{name}({obj or ''})" + new[b:]
                yield (f"{_name(t[:body])}: getter of {expr}, {len(group)} of {len(places)} reads, "
                       f"line {_line(src, lo + group[0][0])}"), src[:lo] + helper + new + src[hi:]


_OP = r"(?! ?[*/\w.(\[-])"
MATH = {
    "MulAdd": (re.compile(r"(?<![\w.>)\]*/] )(?<![\w.>*/(])(" + OPERAND + r") \+ (" + OPERAND + r") \* (" + OPERAND + ")" + _OP),
               "float a, float b, float c", "a + b * c"),
    "MulSub": (re.compile(r"(?<![\w.>)\]*/] )(?<![\w.>*/(])(" + OPERAND + r") - (" + OPERAND + r") \* (" + OPERAND + ")" + _OP),
               "float a, float b, float c", "a - b * c"),
    "Mul": (re.compile(r"(?<![\w.>/*] )(?<![\w.>])(" + OPERAND + r") \* (" + OPERAND + r")(?! ?[\w.(\[-])"),
            "float a, float b", "a * b"),
    "Div": (re.compile(r"(?<![\w.>/*] )(?<![\w.>])(" + OPERAND + ") / (" + OPERAND + r")(?! ?[\w.(\[-])"),
            "float a, float b", "a / b"),
    "Sub": (re.compile(r"(?<![-+*/%] )(?<![\w.>])(" + OPERAND + ") - (" + OPERAND + ")" + _OP), "float a, float b", "a - b"),
    "Add": (re.compile(r"(?<![-+*/%] )(?<![\w.>])(" + OPERAND + r") \+ (" + OPERAND + ")" + _OP), "float a, float b", "a + b"),
    "Neg": (re.compile(r"(?<=[=,(] )-(" + OPERAND + r")(?= ?[;,)])"), "float a", "-a"),
    "Abs": (re.compile(r"\b(?:fabsf?|__fabsf?)\((" + OPERAND + r")\)"), "float a", "__fabs(a)"),
}


def _is_float(x: str, floats: set[str]) -> bool:
    return (re.search(r"\(float\)|\d\.\d*f|\.[xyz]\b", x) is not None
            or re.sub(r"^[-(]*", "", x).split(".")[0].split("[")[0].rstrip(")") in floats)


def math_moves(src: str, spans: list[Span]) -> Iterator[tuple[str, str]]:
    for lo, hi in spans:
        t = src[lo:hi]
        body = t.index("{")
        floats = set(re.findall(r"\bfloat \*?(\w+)", t))
        for kind, (rule, params, value) in MATH.items():
            for m in rule.finditer(t, body):
                if _skipped(t, m.start()) or not any(_is_float(x, floats) for x in m.groups()):
                    continue
                helper = f"static inline float Unk{kind}F({params}) {{\n    return {value};\n}}\n\n"
                new = t[:m.start()] + f"Unk{kind}F({', '.join(m.groups())})" + t[m.end():]
                yield (f"{_name(t[:body])}: {kind} helper for {' '.join(m[0].split())[:60]}, "
                       f"line {_line(src, lo + m.start())}"), src[:lo] + helper + new + src[hi:]


PATH = r"(?<![\w.>\"])[A-Za-z_]\w*(?:(?:\.|->)\w+|\[[\w+ ]+\])*"
_WRITE = re.compile(r"^([ \t]+)(" + PATH + r") = ([^;\n]+);", re.M)
_INDEX = re.compile(r"(" + PATH + r")\[(" + PATH + r"(?: [-+] \d+)?|\d+)\]")
_PART = re.compile(r"(" + PATH + r")\.([xyz])\b(?!\s*(?:=[^=]|\+\+|--|[-+*/]=))")


def _apart(path: str) -> tuple[str, str, str] | None:
    """(object, `.` or `->`, field) of a path's last step."""
    m = re.fullmatch(r"(.+?)(\.|->)(\w+)", path)
    return (m[1], m[2], m[3]) if m and "[" not in m[3] else None


def _rewrites(src: str, spans: list[Span], find) -> Iterator[tuple[str, str]]:
    """Each place alone and all places with one key together. find(text, body) gives (key, what, start, end, new, helper)."""
    for lo, hi in spans:
        t = src[lo:hi]
        body = t.index("{")
        groups: dict[str, list[tuple]] = {}
        for item in find(t, body):
            if not _skipped(t, item[2]):
                groups.setdefault(item[0], []).append(item)
        for items in groups.values():
            for group in [[x] for x in items] + ([items] if len(items) > 1 else []):
                new = t
                for _, _, a, b, text, _ in reversed(group):
                    new = new[:a] + text + new[b:]
                yield (f"{_name(t[:body])}: {group[0][1]}, {len(group)} of {len(items)}, line {_line(src, lo + group[0][2])}",
                       src[:lo] + group[0][5] + new + src[hi:])


def setter_moves(src: str, spans: list[Span], types: Types) -> Iterator[tuple[str, str]]:
    """`p->m = v;` through a setter that takes the value as its parameter."""
    def find(t, body):
        for m in _WRITE.finditer(t, body):
            last = _apart(m[2])
            if last:
                obj, sep, f = last
                helper = f"template <class T, class V> static inline void UnkSet_{f}(T* p, V v) {{\n    p->{f} = v;\n}}\n\n"
                call = f"UnkSet_{f}({obj if sep == '->' else '&' + obj}, {m[3]})"
            elif m[2] in types.globals:
                helper = f"template <class V> static inline void UnkSet_{m[2]}(V v) {{\n    {m[2]} = v;\n}}\n\n"
                call = f"UnkSet_{m[2]}({m[3]})"
            else:
                continue
            yield m[2], f"setter of {m[2]}", m.start(2), m.end() - 1, call, helper
    return _rewrites(src, spans, find)


def element_moves(src: str, spans: list[Span]) -> Iterator[tuple[str, str]]:
    """`a[i]` through an accessor that returns the element by reference."""
    helper = "template <class T> static inline T& UnkAt(T* a, int i) {\n    return a[i];\n}\n\n"

    def find(t, body):
        for m in _INDEX.finditer(t, body):
            if re.search(r"\b(?:" + TYPE + r")\s+$", t[max(0, m.start() - 30):m.start()]) and not re.search(
                    r"\b(?:return|else)\s+$", t[max(0, m.start() - 30):m.start()]):
                continue                             # an array's declaration
            yield m[1], f"element of {m[1]}", m.start(), m.end(), f"UnkAt({m[1]}, {m[2]})", helper
    return _rewrites(src, spans, find)


def part_moves(src: str, spans: list[Span]) -> Iterator[tuple[str, str]]:
    """A read of a vector's `.x`, `.y` or `.z` through a getter."""
    def find(t, body):
        for m in _PART.finditer(t, body):
            if t[:m.start()].rstrip().endswith("&"):
                continue
            c = m[2].upper()
            yield (m[1], f"component getter of {m[1]}", m.start(), m.end(), f"Unk{c}({m[1]})",
                   "".join(f"template <class T> static inline float Unk{n.upper()}(const T& v) {{\n    return v.{n};\n}}\n\n"
                           for n in "xyz"))
    return _rewrites(src, spans, find)


OTHER_TYPES = {"int": ("unsigned int", "volatile int"), "unsigned int": ("int", "volatile unsigned int"),
               "unsigned": ("int",), "short": ("unsigned short",), "unsigned short": ("short",),
               "char": ("signed char", "unsigned char"), "signed char": ("unsigned char", "char"),
               "unsigned char": ("signed char", "bool"), "bool": ("unsigned char",), "float": ("volatile float",),
               "volatile int": ("int",)}
# A parameter or a local can also have another width.
OTHER_WIDTHS = {"int": ("short", "unsigned short", "unsigned char", "bool"), "short": ("int",), "unsigned short": ("int",),
                "unsigned char": ("int",), "signed char": ("int",), "char": ("int",), "bool": ("int",)}
_PARAMETER = re.compile(r"(?<=[(,])(\s*)((?:unsigned |signed )?[a-z]+) (\w+)(?=\s*[,)])")
_DECLARED = re.compile(r"^([ \t]*(?:extern (?:\"C\" )?|static )?)((?:volatile )?(?:unsigned |signed )?[a-z]+) (\w+)((?:\[\w+\])*(?: = [^;\n]+)?;)", re.M)


def headers(text: str, roots: list[Path], depth: int = 3, seen: dict | None = None) -> dict[str, str]:
    """The project headers a source includes, by the name it uses, that have an include guard."""
    seen = {} if seen is None else seen
    for name in re.findall(r'^\s*#include "([^"]+)"', text, re.M):
        path = next((r / name for r in roots if (r / name).is_file()), None)
        if path and name not in seen:
            body = path.read_text(errors="replace")
            if re.search(r"^#ifndef \w+\s*\n#define", body, re.M):
                seen[name] = body
            if depth:
                headers(body, roots, depth - 1, seen)
    return seen


def type_moves(src: str, spans: list[Span], includes: dict[str, str]) -> Iterator[tuple[str, str]]:
    """Another type for one declared field, global or local that the functions use: the other signedness, or
    volatile. A header's change goes in front of the source, where its include guard hides the original."""
    used = {w for lo, hi in spans for w in re.findall(r"\b[A-Za-z_]\w*\b", src[lo:hi])}
    for name, text in [("", src), *includes.items()]:
        for m in _DECLARED.finditer(text):
            if m[3] not in used or m[2] not in OTHER_TYPES:
                continue
            at = m.start(2)
            local = not name and any(lo <= at < hi for lo, hi in spans)
            if not name and not local and m[1].strip() == "" and m[1] and _inside_other(text, at, spans):
                continue
            owner = [c for c in re.finditer(r"^(?:struct|class) (\w+)[^;{]*\{|^\}", text[:at], re.M)]
            where = owner[-1][1] + "::" if owner and owner[-1][1] and not local else ""
            for new in OTHER_TYPES[m[2]] + (OTHER_WIDTHS.get(m[2], ()) if local else ()):
                changed = text[:at] + new + text[m.end(2):]
                yield (f"type of {where}{m[3]}: {m[2]} -> {new}, {name or 'source'} line {_line(text, at)}",
                       changed + "\n" + src if name else changed)


def parameter_moves(src: str, spans: list[Span]) -> Iterator[tuple[str, str]]:
    """Another type for one parameter (a C++ symbol's name changes with it, so those only score when it was wrong)."""
    for lo, hi in spans:
        head = src[lo:src.index("{", lo)]
        for m in _PARAMETER.finditer(head):
            for new in OTHER_TYPES.get(m[2], ()) + OTHER_WIDTHS.get(m[2], ()):
                if "volatile" in new:
                    continue
                yield (f"type of {_name(head)}'s parameter {m[3]}: {m[2]} -> {new}, line {_line(src, lo + m.start(2))}",
                       src[:lo + m.start(2)] + new + src[lo + m.end(2):])


def _inside_other(text: str, at: int, spans: list[Span]) -> bool:
    """Is the place in the body of a function outside the spans (not in a struct)?"""
    open_line = [m for m in re.finditer(r"^(?![ \t}#/])[^\n;]*\{[ \t]*$", text[:at], re.M)]
    return bool(open_line) and not re.match(r"(?:typedef )?(?:struct|class|union|namespace|extern)\b", open_line[-1][0])


_STATEMENT = re.compile(r"^([ \t]+)(?!else\b|for\b|while\b|case\b|default\b|do\b|static\b|#|//|\}|\{)([^\n;]*\([^\n]*\{|[^\n{}]*;)[ \t]*$", re.M)
_ATOM = re.compile(r"(?<![\w.>])&?[A-Za-z_]\w*(?:(?:\.|->)\w+|\[[^\[\]\n]+\])*(?![\w(\[.])(?!->)")
_LOCAL = re.compile(r"^[ \t]+(" + TYPE + r")\s*\b(\w+) = ([^;\n{]+);[ \t]*\n", re.M)


def _block_end(t: str, at: int) -> int:
    """Where the block around `at` closes."""
    depth = 0
    for k in range(at, len(t)):
        depth += (t[k] == "{") - (t[k] == "}")
        if depth < 0:
            return k
    return len(t)


def local_moves(src: str, spans: list[Span]) -> Iterator[tuple[str, str]]:
    """A global's address, a field or an element named in a local before its statement (there, or in the rest of
    the block too), and a local with a plain initializer written out where it is used. A candidate declares its
    local with `__typeof__`: write the real type by hand."""
    for lo, hi in spans:
        t = src[lo:hi]
        body = t.index("{")
        name = _name(t[:body])
        for m in _STATEMENT.finditer(t, body):
            text = m[2]
            assign = re.match(r"[^=(]*[^=!<>(]=(?!=)", text)
            begin = m.start(2) + (assign.end() if assign else 0)
            for atom in dict.fromkeys(a[0] for a in _ATOM.finditer(t, begin, m.end(2))):
                if re.fullmatch(r"&?\w+", atom) and not re.match(r"&?lbl_|&", atom) or atom in NOT_TYPES:
                    continue
                use = re.compile(r"(?<![\w.>&])" + re.escape(atom) + r"(?![\w(\[.])(?!->)")
                line = _line(src, lo + m.start())
                declare = f"{m[1]}__typeof__({atom}) unkLocal = {atom};\n"
                here = use.sub("unkLocal", t[begin:m.end()])
                yield f"{name}: local for {atom}, line {line}", src[:lo] + t[:m.start()] + declare + t[m.start():begin] + here + src[lo + m.end():]
                end = _block_end(t, m.start())
                rest = use.sub("unkLocal", t[begin:end])
                if rest != here + t[m.end():end]:
                    yield (f"{name}: local for {atom} in the rest of the block, line {line}",
                           src[:lo] + t[:m.start()] + declare + t[m.start():begin] + rest + src[lo + end:])
        for m in _LOCAL.finditer(t, body):
            if m[1].split()[0] in NOT_TYPES:
                continue
            end = _block_end(t, m.end())
            use = re.compile(r"(?<![\w.>])" + m[2] + r"\b")
            rest = t[m.end():end]
            if re.search(r"(?<![\w.>])" + m[2] + r"\s*(?:[-+*/|&^]?=(?!=)|\+\+|--)|(?:\+\+|--|&)" + m[2] + r"\b", rest):
                continue
            count = len(use.findall(rest))
            if 0 < count <= 4:
                yield (f"{name}: local {m[2]} written out at its {count} use(s), line {_line(src, lo + m.start())}",
                       src[:lo] + t[:m.start()] + use.sub(lambda _: f"({m[3]})", rest) + src[lo + end:])


KINDS = ("getter", "math", "setter", "element", "part", "type", "local")


def callees(src: str, start: list[Span], functions: list[tuple[str, int, int]], limit: int = 1500, depth: int = 3) -> list[Span]:
    """`start` and the small functions of the unit they reach, defined before them (those the compiler can inline)."""
    first: dict[str, Span] = {}
    for name, a, b in functions:
        first.setdefault(name.split("::")[-1], (a, b))
    out = dict.fromkeys(start)
    for root in start:
        todo = [root]
        for _ in range(depth):
            found = []
            for a, b in todo:
                for word in dict.fromkeys(re.findall(r"\b(\w+)\(", src[a:b])):
                    hit = first.get(word)
                    if hit and hit not in out and hit[1] - hit[0] < limit and hit[0] < root[0]:
                        out[hit] = None
                        found.append(hit)
            todo = found
    return list(out)


def candidates(src: str, spans: list[Span], kinds: list[str], types: Callable[[], Types],
               includes: Callable[[], dict[str, str]] = dict) -> dict[str, str]:
    """new source -> label, each source once."""
    out: dict[str, str] = {}
    for kind in kinds:
        moves = {"getter": lambda: getter_moves(src, spans, types()), "math": lambda: math_moves(src, spans),
                 "setter": lambda: setter_moves(src, spans, types()), "element": lambda: element_moves(src, spans),
                 "part": lambda: part_moves(src, spans), "local": lambda: local_moves(src, spans),
                 "type": lambda: [*parameter_moves(src, spans), *type_moves(src, spans, includes())]}[kind]
        for label, text in moves():
            out.setdefault(text, label)
    return out


def roots(root: Path, source: str) -> list[Path]:
    return [root / "include", root / "src", root / os.path.dirname(source)]
