"""The source moves of `dk climb`: pure text -> text, no compiler.

Each generator takes a function's head (`int f(int a) `) and body (the text between its braces)
and yields (label, new body):

- `decl_moves`: where scalar and pointer locals are declared. A local goes to the top of the function
  at some position (its initialiser stays in place as an assignment) or back; the compiler numbers
  variables in declaration order.
- `share_moves`: one variable reused for two values, the way C-style source does it. Two locals of one
  type (or a parameter and a local) become one when the first is dead before the second is written,
  and no loop carries the first round to the second.
- `order_moves`: independent neighbouring statements swapped, and the operands of a plain `a * b` or
  `a + b` swapped. Nothing is ever regrouped, and two statements only trade places when neither
  touches what the other writes and at most one of them calls or reaches memory the other may change.

The rules are textual and lean to refusing; a candidate is kept only by the caller's compile and score.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Iterator

TYPE = (r"(?:(?:const |struct )?(?:unsigned (?:char|short|long|int)|signed char|[A-Za-z_]\w*)"
        r"(?: ?\*+(?: const)?)?)")
DECL = re.compile(r"^([ \t]+)(" + TYPE + r")[ ]+(\w+)( = [^;\n]*(?:\n[^;\n]*){0,4})?;[ \t]*$", re.M)
FOR = re.compile(r"for \((" + TYPE + r") (\w+) = ")
KEYWORDS = {"return", "else", "goto", "case", "delete", "new", "typedef", "using", "static", "extern", "break", "throw"}
SCALARS = {"int", "float", "double", "bool", "char", "short", "long", "unsigned", "signed"}
WORDS = re.compile(r"[A-Za-z_]\w*")


def movable_type(t: str) -> bool:
    """Scalars and pointers: a class local's constructor runs where it is declared."""
    first = t.replace("const ", "").replace("struct ", "").split()[0]
    if first in KEYWORDS or (t.startswith("const ") and "*" not in t):
        return False
    return "*" in t or first in SCALARS


def close_of(s: str, i: int, o: str = "{", c: str = "}") -> int:
    depth = 0
    for k in range(i, len(s)):
        if s[k] == o:
            depth += 1
        elif s[k] == c:
            depth -= 1
            if depth == 0:
                return k
    return len(s)


def statement_end(s: str, i: int) -> int:
    """Past the statement that starts at i (a loop's body)."""
    while i < len(s) and s[i] in " \n\t":
        i += 1
    if s[i:i + 1] == "{":
        return close_of(s, i) + 1
    m = re.match(r"(?:for|while|if) \(", s[i:])
    if m:
        end = statement_end(s, close_of(s, i + m.end() - 1, "(", ")") + 1)
        tail = re.match(r"\s*else\b", s[end:])
        return statement_end(s, end + tail.end()) if tail else end
    return s.find(";", i) + 1 or len(s)


def loops(s: str) -> list[tuple[int, int]]:
    out = []
    for m in re.finditer(r"\b(?:for|while) \(", s):
        e = close_of(s, m.end() - 1, "(", ")")
        if s[e + 1:e + 2] != ";":
            out.append((m.start(), statement_end(s, e + 1)))
    for m in re.finditer(r"\bdo \{", s):
        out.append((m.start(), close_of(s, m.end() - 1) + 1))
    return out


# ---- where the locals are declared ---------------------------------------------------------------

class Locals:
    """A body's movable locals and the orders they can be declared in at the top."""

    def __init__(self, body: str):
        self.body = body.lstrip("\n")
        self.lead = body[:len(body) - len(self.body)]
        self.top: list[str] = []
        self.types: dict[str, str] = {}
        self.where: dict[str, list[tuple[int, int, str, str | None, bool]]] = {}
        pos = 0
        while m := DECL.match(self.body, pos):         # the plain declarations already at the top
            if m[4] or m[2].split()[0] in KEYWORDS or not movable_type(m[2]):
                break
            self.top.append(m[3])
            pos = m.end() + 1
        self.head_end = pos
        items = [(m.start(), m.end(), m[2], m[3], m[1], m[4], False) for m in DECL.finditer(self.body)]
        items += [(m.start(), m.end(), m[1], m[2], "", "", True) for m in FOR.finditer(self.body)]
        bad = set()
        for a, b, t, name, indent, init, loop in sorted(items):
            if t.split()[0] in KEYWORDS:
                continue
            if not movable_type(t) or self.types.get(name, t) != t:
                bad.add(name)
                continue
            self.types[name] = t
            self.where.setdefault(name, []).append((a, b, indent, init, loop))
        for name in bad:
            self.types.pop(name, None)
        self.top = [n for n in self.top if n in self.types]

    def render(self, order) -> str:
        edits = []
        for name in self.types:
            for a, b, indent, init, loop in self.where[name]:
                if a < self.head_end:
                    edits.append((a, b + 1, ""))
                elif name not in order:
                    continue
                elif loop:
                    edits.append((a, b, f"for ({name} = "))
                elif init:
                    edits.append((a, b, f"{indent}{name}{init};"))
                else:
                    edits.append((a, b + 1, ""))
        text = self.body
        for a, b, new in sorted(edits, reverse=True):
            text = text[:a] + new + text[b:]
        return self.lead + "".join(f"    {self.types[n]} {n};\n" for n in order) + text


def decl_moves(head: str, body: str) -> Iterator[tuple[str, str]]:
    found = Locals(body)
    names = list(found.types)
    if not names:
        return
    top = tuple(found.top)
    full = top + tuple(n for n in names if n not in top)
    by_place = tuple(sorted(full, key=lambda n: found.where[n][0][0]))
    orders = [full, tuple(reversed(full)), by_place]
    for name in names:
        rest = [n for n in top if n != name]
        orders += [tuple(rest[:p] + [name] + rest[p:]) for p in range(len(rest) + 1)]
        if name in top and any(w[3] is not None for w in found.where[name]):
            orders.append(tuple(rest))
    for order in dict.fromkeys(orders):
        if order != top:
            yield "decl " + ",".join(order), found.render(order)


# ---- one variable for two values -----------------------------------------------------------------

@dataclass
class Site:
    type: str
    name: str
    start: int                    # of the declaration; -1 for a parameter
    end: int
    init: str | None              # None: declared without a value
    indent: str
    kind: str                     # "decl", "for", "param"
    scope: tuple[int, int]
    uses: list[int] = field(default_factory=list)


def sites(head: str, s: str) -> list[Site]:
    out = []
    for m in DECL.finditer(s):
        if not movable_type(m[2]):
            continue
        depth, k = 0, m.start() - 1
        while k >= 0:
            if s[k] == "}":
                depth += 1
            elif s[k] == "{":
                if depth == 0:
                    break
                depth -= 1
            k -= 1
        out.append(Site(m[2], m[3], m.start(), m.end(), m[4], m[1], "decl",
                        (k, close_of(s, k) if k >= 0 else len(s))))
    for m in FOR.finditer(s):
        if movable_type(m[1]):
            e = close_of(s, m.start() + 4, "(", ")")
            out.append(Site(m[1], m[2], m.start(), m.end(), "", "", "for", (m.start(), statement_end(s, e + 1))))
    for p in head[head.find("(") + 1:head.rfind(")")].split(","):
        m = re.match(r"\s*(" + TYPE + r")[ ]*\b(\w+)\s*$", p)
        if m and movable_type(m[1].strip()):
            out.append(Site(m[1].strip(), m[2], -1, -1, "", "", "param", (-1, len(s))))
    for x in out:
        lo = max(x.end, 0)
        x.uses = [lo + u.start() for u in re.finditer(r"(?<![\w.>])" + x.name + r"\b", s[lo:x.scope[1]])]
    return [x for x in out if x.uses]


def can_share(a: Site, b: Site, all_loops: list[tuple[int, int]], s: str) -> bool:
    """Whether b's value may live in a's variable: a is dead before b is first written."""
    if a is b or a.type != b.type or b.kind == "param" or (a.kind != "param" and a.start >= b.start):
        return False
    if re.search(r"&" + b.name + r"\b|&" + a.name + r"\b", s):   # an address keeps the slot alive
        return False
    first = b.uses[0] if b.init is None else b.start
    if b.init is None and not re.match(r" = [^=]", s[first + len(b.name):]):
        return False
    inside = (lambda u: b.start <= u <= b.scope[1]) if a.name == b.name else (lambda u: False)
    if any(u >= first and not inside(u) for u in a.uses):
        return False
    return not any(x <= b.start < y and any(x <= u < y for u in a.uses) and not x <= a.start < y
                   for x, y in all_loops)


def shared(s: str, a: Site, group: list[Site]) -> tuple[bool, str] | None:
    """The body with every site of `group` written as a's variable: (a must be declared at the top, text)."""
    hoist = a.kind == "for" or (a.kind == "decl" and any(not a.scope[0] <= b.start <= a.scope[1] for b in group))
    edits = []

    def assign(x: Site) -> None:
        if x.kind == "for":
            edits.append((x.start, x.end, f"for ({a.name} = "))
        elif x.init:
            edits.append((x.start, x.end, f"{x.indent}{a.name}{x.init};"))
        else:
            edits.append((x.start, x.end + 1, ""))
    if hoist:
        assign(a)
    for b in group:
        assign(b)
        if b.name != a.name:
            edits += [(u, u + len(b.name), a.name) for u in b.uses]
    edits.sort()
    if any(q[0] < p[1] for p, q in zip(edits, edits[1:])):
        return None
    for x, y, new in reversed(edits):
        s = s[:x] + new + s[y:]
    return hoist, s


def share_moves(head: str, body: str) -> Iterator[tuple[str, str]]:
    lead = body[:len(body) - len(body.lstrip("\n"))]
    s = body[len(lead):]
    every, around = sites(head, s), loops(s)
    for a in every:
        partners = [b for b in every if can_share(a, b, around, s)]
        groups = [(f"share {a.name}<{b.name}", [b]) for b in partners]
        same = [b for b in partners if b.name == a.name]
        if len(same) > 1:
            groups.append((f"share {a.name}, every use", same))
        if a.kind == "for":
            groups.append((f"hoist {a.name}", []))
        for label, group in groups:
            done = shared(s, a, group)
            if done is None:
                continue
            hoist, text = done
            if not hoist:
                yield label, lead + text
                continue
            line = f"    {a.type} {a.name};\n"
            yield label + " (first)", lead + line + text
            pos = Locals(s).head_end
            if 0 < pos <= a.start:
                yield label + " (last)", lead + text[:pos] + line + text[pos:]


# ---- the order of independent statements, and of an operator's operands --------------------------

SIMPLE = re.compile(r"^[ \t]+(?!return\b|if\b|for\b|while\b|else\b|do\b|switch\b|case\b|break\b|continue\b|goto\b|default\b"
                    r"|\}|\{|//|#)[^{}\n]*;[ \t]*(?://.*)?$")
ASSIGN = re.compile(r"^(?:(" + TYPE + r") )?([^=;]*?[\w\]\)]) ([-+*/|&^%]|<<|>>)?= (?!=)(.*)$", re.S)
CALL = re.compile(r"\b([A-Za-z_]\w*)\s*\(")
OPERAND = (r"(?:-?[A-Za-z_]\w*(?:(?:\.|->)\w+|\[\w+\])*|\d+\.\d+f|\((?:[^()]|\([^()]*\))*\))")
BINARY = (re.compile(r"(?:(?<=[=,] )|(?<=\())(" + OPERAND + r") ([*+]) (" + OPERAND + r")(?=;|\)|,)"),
          re.compile(r"(?:(?<=[-+=,] )|(?<=\())(" + OPERAND + r") (\*) (" + OPERAND + r")(?= [-+] |;|\)|,)"))


@dataclass
class Effect:
    writes: str | None            # the place written, None when unknown
    reads: set[str]
    calls: bool
    memory: bool                  # reads or writes through a pointer, member or index


def effect(statement: str) -> Effect:
    t = statement.split("//")[0].strip().rstrip(";")
    d = re.match(r"^(" + TYPE + r")\s+(\w+)$", t)
    if d and d[1].split()[0] not in KEYWORDS:
        return Effect(d[2], set(), not movable_type(d[1]), False)
    m = ASSIGN.match(t)
    if not m:
        return Effect(None, set(WORDS.findall(t)), True, True)
    place, value = m[2], m[4]
    if "++" in t or "--" in t or re.search(r"[^=!<>]=[^=]", value):
        return Effect(None, set(WORDS.findall(t)), True, True)     # writes a second place
    plain = re.fullmatch(r"\w+", place) is not None
    reads = set(WORDS.findall(value)) | (set() if plain and not m[3] else set(WORDS.findall(place)))
    calls = (any(c not in SCALARS for c in CALL.findall(place + " " + value))
             or bool(m[1]) and not movable_type(m[1]))
    return Effect(place, reads, calls, not plain or re.search(r"->|\.\D|\[|&\w|\*\w|\*\(", value) is not None)


def independent(a: str, b: str) -> bool:
    """Whether two neighbouring simple statements may trade places."""
    x, y = effect(a), effect(b)
    if x.writes is None or y.writes is None or (x.calls and y.calls):
        return False
    if (x.calls and y.memory) or (y.calls and x.memory):
        return False
    for one, other in ((a, b), (b, a)):               # an address handed out: the place may be written
        if set(re.findall(r"&(\w+)", one)) & set(WORDS.findall(other)):
            return False
    for p, q, other in ((x, y, b), (y, x, a)):
        if re.fullmatch(r"\w+", p.writes):
            if re.search(r"(?<![\w.>])" + p.writes + r"\b", other.split("//")[0]):
                return False
        else:                                       # a store through memory
            words = WORDS.findall(p.writes)
            if not words or words[-1] in WORDS.findall(q.writes) or words[-1] in q.reads:
                return False                        # the same member, of any object
            if "*" in p.writes and q.memory:
                return False                        # an unknown place
            if re.search(r"(?<![\w.>])" + words[0] + r"(?!\w|\.|->|\[)", other.split("//")[0]):
                return False                        # the whole object read or written
    return True


def order_moves(head: str, body: str, reach: int = 8) -> Iterator[tuple[str, str]]:
    lines = body.split("\n")
    simple = [bool(SIMPLE.match(line)) for line in lines]
    for i, line in enumerate(lines):
        if not simple[i]:
            continue
        indent = len(line) - len(line.lstrip())
        for step in (1, -1):
            j = i
            while (0 <= j + step < len(lines) and simple[j + step] and abs(j + step - i) <= reach
                   and len(lines[j + step]) - len(lines[j + step].lstrip()) == indent
                   and independent(line, lines[j + step])):
                j += step
                if step == -1 and i - j == 1:
                    continue                        # the neighbour's own move down
                moved = lines[:i] + lines[i + 1:]
                moved.insert(j, line)
                yield f"line {i + 1} to {j + 1}", "\n".join(moved)
    seen = set()
    for rule in BINARY:
        for m in rule.finditer(body):
            if m[1] != m[3] and m.start() not in seen and "(" not in re.sub(r"^\(|\)$", "", m[1] + m[3]).replace("(float)", ""):
                seen.add(m.start())
                yield f"swap {m[1]} {m[2]} {m[3]}", body[:m.start()] + f"{m[3]} {m[2]} {m[1]}" + body[m.end():]


GENERATORS = {"decl": decl_moves, "share": share_moves, "order": order_moves}
