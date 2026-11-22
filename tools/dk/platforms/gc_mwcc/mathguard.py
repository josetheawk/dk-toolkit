"""Faithfulness check for arithmetic: did an edit regroup or reorder a `+ - * /` chain, or swap class operands?

Floating-point `+` and `*` are commutative but not associative: `a * b * c` and `a * (b * c)` round
differently, and so do `a * b * c` and `a * c * b`. A search move that only wants another instruction
order must never change that grouping (the original's math is the source of truth), and an operator a
class overloads need not commute at all. This module compares the function before and after an edit:

- every arithmetic chain (a tree of `+ - * /` through parentheses) is written two ways: `raw`, as the
  source groups and orders it, and `canon`, with the two operands of each `+` and `*` sorted (a swap of
  one operation's operands is the same value for numbers);
- a chain that is new after the edit and has the same operands and operators as a chain that is gone,
  but another `canon`, was regrouped or reordered;
- a chain with the same `canon` but another `raw` had operands swapped.

A local assigned once from an arithmetic expression is read through (`t = a * b; x = t * c` is the
chain `a * b * c`), on both sides, so naming or folding a temporary neither hides nor fakes a change.

What the text cannot show (a member, a call, a typedef'd local: kind "unknown") is settled by the
compiler when the caller has a probe: a guard line with no code that compiles only for integers and
pointers (regrouping) or only for scalars (swap).
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass

from ...core import cbody
from ...core.cbody import Expr
from . import rewrites

ARITH = ("+", "-", "*", "/")
COMMUTE = ("+", "*")


@dataclass
class Node:
    op: str                   # "" for an operand
    kids: list
    raw: str                  # grouping and operand order as written
    canon: str                # the operands of each + and * sorted; an all-integer + or * chain flattened
    key: tuple                # sorted operands and operators (what a regrouping keeps)
    leaves: list              # [(text, kind)]
    kind: str                 # "int" | "float" | "unknown"

    def subtrees(self):
        if self.op:
            yield self
            for k in self.kids:
                yield from k.subtrees()


@dataclass
class Chain:
    expr: Expr
    root: Node

    raw = property(lambda self: self.root.raw)
    canon = property(lambda self: self.root.canon)
    key = property(lambda self: self.root.key)
    kind = property(lambda self: self.root.kind)
    leaves = property(lambda self: [t for t, _ in self.root.leaves])
    leaf_kinds = property(lambda self: [k for _, k in self.root.leaves])
    ops = property(lambda self: len(self.root.key[1]))


@dataclass
class Change:
    what: str                 # "regroup" | "swap"
    kind: str                 # of the operands involved: "float" | "unknown" ("int" is never reported)
    before: str
    after: str
    chain: Chain              # the chain after the edit
    operands: list            # the operands whose type decides (regroup: all of the regrouped part)


def _strip(e: Expr) -> Expr:
    while e.kind == "paren":
        e = e.kids[0]
    return e


def _roots(e: Expr, under: bool = False):
    arith = e.kind == "binary" and e.op in ARITH
    if arith and not under:
        yield e
    for k in e.kids:
        yield from _roots(k, arith or (e.kind == "paren" and under))


def single_values(site: rewrites.Site) -> dict[str, Expr]:
    """local -> the arithmetic expression it is assigned exactly once (declaration or `=`); a local that
    is also changed any other way (a second `=`, `op=`, `++`, its address taken) is left out."""
    value: dict[str, Expr | None] = {}

    def put(name: str, e: Expr | None):
        value[name] = e if name not in value else None

    for s in cbody.statements(site.body):
        for d in (s, s.init) if s.kind == "for" else (s,):
            if d is not None and d.decl is not None:
                for dec in d.decl.declarators:
                    if dec.init is not None:
                        put(dec.name, dec.init if dec.init_kind in ("", "=") else None)
        for top in cbody.statement_exprs(s):
            for e in cbody.expressions(top):
                if e.kind == "assign" and e.kids[0].kind == "name":
                    put(site.text(e.kids[0]), e.kids[1] if e.op == "=" else None)
                elif e.kind in ("unary", "postfix") and e.op in ("++", "--", "&") and _strip(e.kids[0]).kind == "name":
                    put(site.text(_strip(e.kids[0])), None)
    return {n: e for n, e in value.items()
            if e is not None and _strip(e).kind == "binary" and _strip(e).op in ARITH}


def _kind(leaves: list) -> str:
    got = {k for _, k in leaves}
    return "float" if "float" in got else "unknown" if "unknown" in got else "int"


def _flat(n: Node, op: str) -> list[str]:
    """The operands of an all-integer chain of one commutative operator (any grouping is the same value)."""
    if n.op == op and n.kind == "int":
        return [x for k in n.kids for x in _flat(k, op)]
    return [n.canon]


def chains(site: rewrites.Site) -> list[Chain]:
    """Every arithmetic chain of the function, single-assigned arithmetic locals read through."""
    kinds = rewrites.declared_kinds(site)
    values = single_values(site)

    def node(e: Expr, seen: tuple) -> Node:
        e = _strip(e)
        if e.kind == "binary" and e.op in ARITH:
            a, b = node(e.kids[0], seen), node(e.kids[1], seen)
            leaves = a.leaves + b.leaves
            n = Node(e.op, [a, b], f"({a.raw} {e.op} {b.raw})", "",
                     (tuple(sorted(t for t, _ in leaves)), tuple(sorted(a.key[1] + b.key[1] + (e.op,)))),
                     leaves, _kind(leaves))
            if e.op in COMMUTE and n.kind == "int":
                n.canon = "(" + f" {e.op} ".join(sorted(_flat(a, e.op) + _flat(b, e.op))) + ")"
            else:
                x, y = (b.canon, a.canon) if e.op in COMMUTE and b.canon < a.canon else (a.canon, b.canon)
                n.canon = f"({x} {e.op} {y})"
            return n
        text = "".join(site.text(e).split())
        if e.kind == "name" and text in values and text not in seen and len(seen) < 6:
            return node(values[text], seen + (text,))
        leaf = [(text, rewrites.number_kind(site, e, kinds))]
        return Node("", [], text, text, ((text,), ()), leaf, leaf[0][1])

    out = []
    for s in cbody.statements(site.body):
        for top in cbody.statement_exprs(s):
            for root in _roots(top):
                out.append(Chain(root, node(root, ())))
    return out


def _regrouped(n: Node, was: dict[tuple, set[str]]) -> list[Node]:
    """The smallest parts of the chain that are grouped or ordered another way than before: a part whose
    own parts all existed before (same operands, same grouping) or are operands."""
    inner = []
    for k in n.kids:
        if not k.op:
            continue
        if k.key not in was:
            return [n]                                   # the regrouping crosses this part: n is the smallest
        if k.canon not in was[k.key]:
            inner += _regrouped(k, was)
    return inner or [n]


def changes(before: rewrites.Site, after: rewrites.Site) -> list[Change]:
    """The chains the edit regrouped or reordered (operands float or of unknown type), and the operand
    swaps on operands of unknown type (a number's swap is the same value; a class's operator need not
    commute)."""
    b, a = chains(before), chains(after)
    b_canon, a_canon = Counter(c.canon for c in b), Counter(c.canon for c in a)
    b_raw = Counter(c.raw for c in b)
    out: list[Change] = []
    gone: dict[tuple, list[Chain]] = {}
    for c in b:
        if b_canon[c.canon] > a_canon[c.canon]:
            gone.setdefault(c.key, []).append(c)
    seen_canon: Counter = Counter()
    seen_raw: Counter = Counter()
    for c in a:
        seen_canon[c.canon] += 1
        seen_raw[c.raw] += 1
        if seen_canon[c.canon] > b_canon[c.canon]:                     # a grouping the function did not have
            old = next((g for g in gone.get(c.key, ()) if g.canon != c.canon), None)
            if old is None or c.ops < 2:
                continue
            was: dict[tuple, set[str]] = {}
            for n in old.root.subtrees():
                was.setdefault(n.key, set()).add(n.canon)
            parts = _regrouped(c.root, was)
            leaves = [x for n in parts for x in n.leaves]
            if _kind(leaves) != "int":
                out.append(Change("regroup", _kind(leaves), old.raw, c.raw, c, list(dict.fromkeys(t for t, _ in leaves))))
        elif seen_raw[c.raw] > b_raw[c.raw] and c.kind == "unknown":   # same value for numbers: operands swapped
            old = next((g for g in b if g.canon == c.canon and g.raw != c.raw), None)
            if old is not None:
                out.append(Change("swap", "unknown", old.raw, c.raw, c,
                                  list(dict.fromkeys(t for t, k in c.root.leaves if k == "unknown"))))
    return out


def guarded(site: rewrites.Site, change: Change) -> str | None:
    """The source with the change's guard line before the chain's statement, or None when no line can
    go there (a statement that is not directly in a block)."""
    s = site.stmt_of(change.chain.expr)
    if s is None or not site.in_block(s):
        return None
    line = rewrites.int_guard(change.operands) if change.what == "regroup" else rewrites.scalar_guard(change.operands)
    return site.src[:s.start] + f"{line}\n{cbody.indent_at(site.src, s.start)}" + site.src[s.start:]


def describe(c: Change) -> str:
    if c.what == "regroup":
        return f"regroups or reorders arithmetic that is floating point: {c.before} -> {c.after}"
    return f"swaps the operands of an operator a class may overload: {c.before} -> {c.after}"


def reasons(before_src: str, before_body, after_src: str, after_body, probe=None, cplusplus: bool = True) -> list[str]:
    """Why the edit is not faithful arithmetic, for the judge. `probe(text)` -> None when the text does
    not compile (the unit's compiler); without one only what the text itself shows as float is judged."""
    if before_body is None or after_body is None:
        return []
    try:
        before = rewrites.Site(before_src, before_body, None, cplusplus)
        after = rewrites.Site(after_src, after_body, None, cplusplus)
        found = changes(before, after)
    except (cbody.ParseError, RecursionError):
        return []
    out = []
    for c in found:
        if c.kind == "float":
            out.append(describe(c))
        elif probe is not None:
            text = guarded(after, c)
            if text is None:
                out.append(describe(c) + " (operand types not shown and no place for a compiled check)")
            elif probe(text) is None:
                out.append(describe(c) + " (the compiler refuses the integer-only check)" if c.what == "regroup"
                           else describe(c) + " (an operand is not a number or pointer)")
    return out


# ---- audit of stored candidates ---------------------------------------------------------------------

def audit_candidate(cand: dict, probe=None) -> dict | None:
    """One stored candidate (its unit source before and after, the function) through the check:
    {"id", "function", "verdict": "clean" | "float" | "class-or-float" | "unchecked", "changes": [...]},
    None when it holds no before/after text. `probe`: the unit's compiler on the candidate's text."""
    from .judge import bodies
    before, after, fn = cand.get("before_text"), cand.get("text"), cand.get("function", "")
    if not before or not after or not fn:
        return None
    row = {"id": cand.get("id", ""), "function": fn, "unit": cand.get("unit", ""), "verdict": "clean", "changes": []}
    try:
        b_body, a_body, _ = bodies(before, after, fn)
        if a_body is None:
            return {**row, "verdict": "unchecked", "changes": ["the function's body could not be read"]}
        a_site = rewrites.Site(after, a_body)
        found = changes(rewrites.Site(before, b_body), a_site)
    except (cbody.ParseError, RecursionError, ValueError) as e:
        return {**row, "verdict": "unchecked", "changes": [f"could not parse: {e}"]}
    rank = {"clean": 0, "unchecked": 1, "class-or-float": 2, "float": 3}
    for c in found:
        verdict = "float"
        if c.kind != "float":
            text = guarded(a_site, c) if probe is not None else None
            if text is None or probe(after) is None:
                verdict = "unchecked"                        # no compiler, no place for the guard, or an old base
            elif probe(text) is None:
                verdict = "class-or-float"
            else:
                continue                                     # the compiler says integers / scalars
        row["changes"].append(f"{verdict}: {describe(c)}")
        if rank[verdict] > rank[row["verdict"]]:
            row["verdict"] = verdict
    return row


def run_math_audit(cfg, ddir, compile_unknown: bool = False) -> list[dict]:
    """Every stored candidate (candidates/<date>/*.json) through `audit_candidate`; prints the ones that
    are not clean and writes all rows to candidates/math-audit.json."""
    import json
    import tempfile
    rows = []
    for p in sorted((ddir / "candidates").glob("*/*.json")):
        try:
            cand = json.loads(p.read_text())
        except (OSError, ValueError):
            continue
        probe = None
        if compile_unknown:
            from .judge import unit_probe
            from .matching import MatchError, resolve_unit
            try:
                unit = resolve_unit(cfg, cand.get("source") or cand.get("unit", ""))
                probe = unit_probe(cfg, unit, cand.get("function", ""), tempfile.mkdtemp(prefix="dk-mathaudit-"))
            except MatchError:
                probe = None
        row = audit_candidate(cand, probe)
        if row is None:
            continue
        row["date"] = p.parent.name
        rows.append(row)
    tally = Counter(r["verdict"] for r in rows)
    for r in rows:
        if r["verdict"] != "clean":
            print(f"{r['date']} {r['id']} {r['function']} ({r['unit']}): {r['verdict']}")
            for c in r["changes"]:
                print(f"    {c}")
    out = ddir / "candidates" / "math-audit.json"
    out.write_text(json.dumps(rows, indent=1) + "\n")
    print(f"math audit: {len(rows)} candidates with before/after text: " +
          ", ".join(f"{tally[k]} {k}" for k in ("clean", "float", "class-or-float", "unchecked")) + f"  ({out})")
    return rows
