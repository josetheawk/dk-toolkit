"""Does a candidate keep the function's behaviour? A static check on two versions of one function body.

The match tools score bytes, and a near miss can score higher by changing what the code does: a dropped
condition and call, a read moved above the write it depends on, a call moved across stores to globals.
`flags()` names each such edit for a reviewer (needs judgment, not a reject: some are faithful rewrites):

- a call added or removed (callee names counted, both versions);
- a statement moved across another one when the two conflict: one writes a name or memory the other
  reads or writes, either is a call and the other touches memory, a global, an addressed local or makes
  a call, or either is a volatile access and the other touches memory or a global.

Statements are matched between the versions by their text (whitespace ignored); a statement that was
both moved and edited is not paired, so it is not checked. `if`/`while`/`switch` conditions and `for`
headers count as statements. Names not declared in the function (globals, members reached through an
implicit `this`) count as memory.
"""

from __future__ import annotations

import difflib
from collections import Counter
from dataclasses import dataclass, field

from . import cbody

_ASSIGN_OPS = {"=", "+=", "-=", "*=", "/=", "%=", "&=", "|=", "^=", "<<=", ">>="}


@dataclass
class Effects:
    reads: set[str] = field(default_factory=set)        # local names
    writes: set[str] = field(default_factory=set)
    mem_reads: set[tuple[str, str]] = field(default_factory=set)    # (base text, member) of memory accesses
    mem_writes: set[tuple[str, str]] = field(default_factory=set)
    call: bool = False
    volatile: bool = False

    @property
    def memory(self) -> bool:
        return bool(self.mem_reads or self.mem_writes)


@dataclass
class Item:
    key: str
    text: str
    eff: Effects


def _locals(src: str, body: cbody.Stmt, params: set[str]) -> tuple[dict[str, bool], set[str]]:
    """({local name: declared as an array or by value (not a pointer)}, addressed locals)."""
    loc = {p: not ("*" in t or "&" in t or "[" in t) for p, t in params.items()}
    for s in cbody.statements(body):
        if s.decl is not None:
            for d in s.decl.declarators:
                loc[d.name] = not d.ptr
    addressed = set()
    for s in cbody.statements(body):
        for top in cbody.statement_exprs(s):
            for e in cbody.expressions(top):
                if e.kind == "unary" and e.op == "&" and e.kids:
                    base = e.kids[0]
                    while base.kind in ("member", "index", "paren") and base.kids and not (
                            base.kind == "member" and base.op == "->"):
                        base = base.kids[0]
                    if base.kind == "name":
                        addressed.add(base.name)
    return loc, addressed


class _Walk:
    def __init__(self, src: str, loc: dict[str, bool], addressed: set[str]):
        self.src, self.loc, self.addressed = src, loc, addressed
        self.types = cbody.type_names(src)     # `T(args)` builds a value: not a call

    def _txt(self, e: cbody.Expr) -> str:
        return "".join(e.text(self.src).split())

    def name(self, n: str, eff: Effects, write: bool) -> None:
        if n in self.loc and n not in self.addressed:
            (eff.writes if write else eff.reads).add(n)
        else:
            (eff.mem_writes if write else eff.mem_reads).add((n, ""))

    def lvalue(self, e: cbody.Expr, eff: Effects, read_too: bool) -> None:
        """An assignment target: the written place, the names its address is computed from."""
        while e.kind == "paren" and e.kids:
            e = e.kids[0]
        if e.kind == "name":
            self.name(e.name, eff, True)
            if read_too:
                self.name(e.name, eff, False)
            return
        # a field or element of a by-value local (`v.m[3]`, `a[i].x`) writes that local, never memory
        root, subs = e, []
        while root.kids and (root.kind == "paren" or (root.kind == "member" and root.op == ".")
                             or root.kind == "index"):
            if root.kind == "index" and len(root.kids) == 2:
                subs.append(root.kids[1])
            root = root.kids[0]
        if root.kind == "name" and self.loc.get(root.name) and root.name not in self.addressed:
            eff.writes.add(root.name)
            if read_too:
                eff.reads.add(root.name)
            for x in subs:
                self.expr(x, eff)
        else:                                   # through a pointer: memory, keyed by base and member
            place = self.place(e)
            eff.mem_writes.add(place)
            if read_too:
                eff.mem_reads.add(place)
            for k in e.kids:
                self.expr(k, eff)

    def _local_place(self, e: cbody.Expr) -> bool:
        while e.kids and (e.kind == "paren" or (e.kind == "member" and e.op == ".") or e.kind == "index"):
            e = e.kids[0]
        return e.kind == "name" and bool(self.loc.get(e.name)) and e.name not in self.addressed

    def place(self, e: cbody.Expr) -> tuple[str, str]:
        if e.kind == "member" and e.kids:
            return self._txt(e.kids[0]), e.name
        if e.kind == "unary" and e.kids:
            return self._txt(e.kids[0]), ""
        if e.kind == "index" and e.kids:
            return self._txt(e.kids[0]), "[]"
        return self._txt(e), ""

    def expr(self, e: cbody.Expr | None, eff: Effects) -> None:
        if e is None:
            return
        k = e.kind
        if k == "assign" and len(e.kids) == 2:
            self.lvalue(e.kids[0], eff, e.op != "=")
            self.expr(e.kids[1], eff)
        elif k in ("postfix", "unary") and e.op in ("++", "--") and e.kids:
            self.lvalue(e.kids[0], eff, True)
        elif k == "call" and e.kids:
            callee = e.kids[0]
            eff.call = eff.call or not (callee.kind == "name" and callee.name in self.types)
            if callee.kind != "name":
                self.expr(callee, eff)
            for a in e.kids[1:]:
                self.expr(a, eff)
        elif k == "name":
            self.name(e.name, eff, False)
        elif k == "member" and e.op == "." and e.kids and not self._local_place(e):
            eff.mem_reads.add(self.place(e))
            self.expr(e.kids[0], eff)
        elif k == "member" and e.op == "->" and e.kids:
            eff.mem_reads.add(self.place(e))
            self.expr(e.kids[0], eff)
        elif k == "unary" and e.op == "*" and e.kids:
            eff.mem_reads.add(self.place(e))
            self.expr(e.kids[0], eff)
        elif k == "unary" and e.op == "&" and e.kids:
            self.address(e.kids[0], eff)
        elif k == "index" and len(e.kids) == 2:
            if not self._local_place(e):
                eff.mem_reads.add(self.place(e))
            self.expr(e.kids[0], eff)
            self.expr(e.kids[1], eff)
        else:
            for x in e.kids:
                self.expr(x, eff)

    def address(self, e: cbody.Expr, eff: Effects) -> None:
        """`&place`: only the names its address is computed from are read (a global's address reads nothing
        of it, but the global still counts as touched: memory)."""
        if e.kind == "name":
            if e.name in self.loc and e.name not in self.addressed:
                return
            eff.mem_reads.add((e.name, "&"))
            return
        if e.kind in ("member", "index", "paren") and e.kids:
            if e.kind == "member" and e.op == "->":
                self.expr(e.kids[0], eff)
            else:
                self.address(e.kids[0], eff)
            for x in e.kids[1:]:
                self.expr(x, eff)
            return
        self.expr(e, eff)


def _items(src: str, body: cbody.Stmt, params: dict[str, str]) -> list[Item]:
    loc, addressed = _locals(src, body, params)
    w = _Walk(src, loc, addressed)
    out = []
    for s in cbody.statements(body):
        if s.kind in ("expr", "return") and s.expr is not None:
            text = src[s.start:s.end]
        elif s.kind == "decl" and s.decl is not None and any(d.init is not None for d in s.decl.declarators):
            text = src[s.start:s.end]
        elif s.kind in ("if", "while", "do", "switch", "for") and s.head is not None:
            text = s.kind + "(" + src[s.head[0]:s.head[1]] + ")"
        else:
            continue
        eff = Effects()
        if s.kind == "decl":
            for d in s.decl.declarators:
                if d.init is not None:
                    eff.writes.add(d.name)
                    w.expr(d.init, eff)
        elif s.kind == "for":
            if s.init is not None:
                for top in cbody.statement_exprs(s.init):
                    w.expr(top, eff)
            for top in (s.cond, s.step):
                w.expr(top, eff)
        else:
            w.expr(s.expr, eff)
        eff.volatile = "volatile" in text
        out.append(Item(" ".join(text.split()), " ".join(text.split()), eff))
    return out


def _inlines(src: str) -> dict[str, cbody.Stmt]:
    """Bodies of the functions the file defines `inline` (their calls expand where they are called)."""
    import re
    out = {}
    for f in cbody.functions(src):
        if re.search(r"\binline\b", src[f.head_start:f.open]):
            try:
                out[f.name.split("::")[-1]] = cbody.parse_body(src, f.open, cbody.type_names(src))
            except cbody.ParseError:
                pass
    return out


def calls(src: str, body: cbody.Stmt, _inl: dict | None = None, depth: int = 0) -> Counter:
    """Callee names (the last name of a member or qualified callee) of every call in the body; a call to
    an inline function of the file counts as the calls inside it (written out or called, the same code)."""
    inl = _inlines(src) if _inl is None else _inl
    out: Counter = Counter()
    for s in cbody.statements(body):
        for top in cbody.statement_exprs(s):
            for e in cbody.expressions(top):
                if e.kind == "call" and e.kids:
                    c = e.kids[0]
                    while c.kind == "paren" and c.kids:
                        c = c.kids[0]
                    n = c.name if c.kind in ("name", "member") else "".join(c.text(src).split())
                    n = n.split("::")[-1] or "".join(c.text(src).split())
                    if n in inl and depth < 3:
                        out += calls(src, inl[n], inl, depth + 1)
                    else:
                        out[n] += 1
    return out


def conflict(a: Effects, b: Effects) -> str | None:
    """Why two statements may not swap, or None."""
    for x, y in ((a, b), (b, a)):
        if n := sorted(x.writes & (y.reads | y.writes)):
            return f"writes {n[0]}, which the other reads or writes"
        for wb, wm in x.mem_writes:
            for rb, rm in y.mem_reads | y.mem_writes:
                if wb != rb or wm == rm or "" in (wm, rm) or "[]" in (wm, rm):
                    return f"stores to {wb}{'->' + wm if wm not in ('', '[]') else ''}, which the other may access"
        if x.call and (y.call or y.memory):
            return "a call, and the other " + ("makes a call" if y.call else "touches memory or a global")
        if x.volatile and (y.volatile or y.memory or y.call):
            return "a volatile access, and the other touches memory, a global or a call"
    return None


def moved_pairs(before: list[Item], after: list[Item]) -> list[tuple[int, int]]:
    """(index before, index after) of each statement found in both versions (by text)."""
    bk, ak = [i.key for i in before], [i.key for i in after]
    pairs, used_b, used_a = [], set(), set()
    for blk in difflib.SequenceMatcher(None, bk, ak, autojunk=False).get_matching_blocks():
        for t in range(blk.size):
            pairs.append((blk.a + t, blk.b + t))
            used_b.add(blk.a + t)
            used_a.add(blk.b + t)
    left = [i for i in range(len(bk)) if i not in used_b]
    for j in range(len(ak)):
        if j in used_a:
            continue
        for i in left:
            if bk[i] == ak[j]:
                pairs.append((i, j))
                left.remove(i)
                break
    return sorted(pairs)


def flags(before_src: str, before_body: cbody.Stmt, after_src: str, after_body: cbody.Stmt,
          params: dict[str, str] | None = None, limit: int = 4) -> list[str]:
    """The behaviour changes a reviewer must look at (empty: none found)."""
    out = []
    cb, ca = calls(before_src, before_body), calls(after_src, after_body)
    gone, new = sorted((cb - ca).elements()), sorted((ca - cb).elements())
    if gone:
        out.append(f"behaviour: removes call(s) to {', '.join(dict.fromkeys(gone))}")
    if new:
        out.append(f"behaviour: adds call(s) to {', '.join(dict.fromkeys(new))}")
    b, a = _items(before_src, before_body, params or {}), _items(after_src, after_body, params or {})
    pairs = moved_pairs(b, a)
    seen = set()
    for x in range(len(pairs)):
        for y in range(x + 1, len(pairs)):
            (bi, ai), (bj, aj) = pairs[x], pairs[y]
            if (bi < bj) == (ai < aj):
                continue
            why = conflict(a[ai].eff, a[aj].eff)
            if why is None:
                continue
            moved, crossed = (a[ai], a[aj])
            key = (moved.key, crossed.key)
            if key in seen:
                continue
            seen.add(key)
            out.append(f"behaviour: `{_short(moved.text)}` and `{_short(crossed.text)}` swap order ({why})")
            if len(out) >= limit:
                return out
    return out


def _short(t: str, n: int = 48) -> str:
    return t if len(t) <= n else t[:n - 3] + "..."
