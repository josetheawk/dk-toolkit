"""Hygiene edits for a source `dk close` hands back: what its moves leave behind, removed.

A search composes moves, and two of them together leave debris that no one would write:

- copies: the same expression named again and again (`__typeof__(E) t0 = E; ... __typeof__(E) t1 = E;`,
  from a local written out at its uses and then each use named): one shared local, declared at the first;
- dead declarations: a local the start source used and no statement mentions any more (its assignments
  went to a new local, its declaration stayed in a `T a, b, c;` list).

Nothing here compiles. Each candidate is `(label, new source)`; the caller keeps one only when the
function's code is byte-identical with it (close.tidy), so an edit can neither change the score nor the
meaning: the compiler itself treats both sources as the same code.
"""

from __future__ import annotations

import re

from ...core import cbody
from ...core.cbody import Stmt

_TYPEOF = re.compile(r"^__typeof__\s*\((.*)\)$", re.S)


def _norm(t: str) -> str:
    return "".join(t.split())


def _name_tokens(src: str, lo: int, hi: int, name: str) -> list[cbody.Tok]:
    return [t for t in cbody.tokens(src, lo, hi) if t.kind == "id" and t.text == name]


def _line_span(src: str, s: Stmt) -> tuple[int, int]:
    """The statement with its own line (indentation and newline) when it has one to itself."""
    lo = src.rfind("\n", 0, s.start) + 1
    hi = src.find("\n", s.end)
    hi = len(src) if hi < 0 else hi + 1
    return (lo, hi) if not src[lo:s.start].strip() and not src[s.end:hi].strip() else (s.start, s.end)


def shared_copies(src: str, body: Stmt) -> list[tuple[str, str]]:
    """One candidate per expression that a block names more than once through `__typeof__(E) tN = E;`:
    the later copies go, their uses read the first."""
    out = []
    for block in cbody.statements(body):
        if block.kind != "block":
            continue
        groups: dict[str, list[tuple[Stmt, str]]] = {}
        for s in block.kids:
            if s.kind != "decl" or s.decl is None or len(s.decl.declarators) != 1:
                continue
            d = s.decl.declarators[0]
            m = _TYPEOF.match(src[s.decl.type_start:s.decl.type_end].strip())
            if m is None or d.init is None or d.init_kind != "=" or d.ptr or d.array:
                continue
            if _norm(m[1]) == _norm(src[d.init.start:d.init.end]):
                groups.setdefault(_norm(m[1]), []).append((s, d.name))
        for expr, copies in groups.items():
            if len(copies) < 2:
                continue
            (_first, keep), rest = copies[0], copies[1:]
            edits = []
            for s, name in rest:
                lo, hi = _line_span(src, s)
                edits.append((lo, hi, ""))
                edits += [(t.start, t.end, keep) for t in _name_tokens(src, s.end, block.end, name)]
            shown = " ".join(src[copies[0][0].decl.declarators[0].init.start:copies[0][0].decl.declarators[0].init.end].split())
            out.append((f"{len(copies)} copies of {shown[:50]} -> the one local {keep}", cbody.apply_edits(src, edits)))
    return out


def dead_declarations(src: str, body: Stmt, start_src: str | None = None, start_body: Stmt | None = None) -> list[tuple[str, str]]:
    """One candidate dropping every local that is declared without a value and never mentioned again. With
    the start source given, only locals that were alive there (or new): a local the start source already
    left unused is its author's business, not the search's."""
    was: dict[str, int] | None = None
    if start_src is not None and start_body is not None:
        was = {}
        for t in cbody.tokens(start_src, start_body.start, start_body.end):
            if t.kind == "id":
                was[t.text] = was.get(t.text, 0) + 1
    counts: dict[str, int] = {}
    for t in cbody.tokens(src, body.start, body.end):
        if t.kind == "id":
            counts[t.text] = counts.get(t.text, 0) + 1
    edits, names = [], []
    for s in cbody.statements(body):
        if s.kind != "decl" or s.decl is None:
            continue
        ds = s.decl.declarators
        dead = [d for d in ds if d.init is None and counts.get(d.name) == 1 and (was is None or was.get(d.name, 0) != 1)]
        if not dead:
            continue
        if len(dead) == len(ds):
            lo, hi = _line_span(src, s)
            edits.append((lo, hi, ""))
        else:
            keep = [d for d in ds if d not in dead]
            edits.append((ds[0].start, ds[-1].end, ", ".join(src[d.start:d.end] for d in keep)))
        names += [d.name for d in dead]
    if not edits:
        return []
    return [(f"dropped the unused declaration{'s' if len(names) > 1 else ''} of {', '.join(names)}", cbody.apply_edits(src, edits))]


def candidates(src: str, body: Stmt, start_src: str | None = None, start_body: Stmt | None = None) -> list[tuple[str, str]]:
    return shared_copies(src, body) + dead_declarations(src, body, start_src, start_body)
