"""decl-layout: one block's scalar and pointer locals declared in another order, lists split.

The allocator colours a function's locals by their creation order, and the front end creates them in
declaration order. `regs --reach` often finds the target's colouring reachable and forcing the solver's order
gives the exact function, but the order sits behind a declaration list (`int index, node;`), a pointer local,
or an initialised declaration, which the older moves (simple single-name declarations, initialised same-type
runs) do not move. This generator rewrites the declarations of one block in every order of its locals (a
bounded set when there are many), in two styles:

- `top`: every local of the run declared bare where the first declaration was, in the order; each
  initializer stays where it was as an assignment (`int a = e;` -> `a = e;`), so the code still computes
  every value at the same statement.
- `anchored`: initialised declarations stay where they are (one declarator each); only the bare ones move,
  each just before the next initialised one the order puts after it (after the last one otherwise), or
  (`early`) just after the initialised one the order puts before it.

Legal only for plain arithmetic types and pointers (no const, static, references, arrays or constructor
arguments), a name not used as another variable between the old and the new place, and (C) declarations
kept at the top of their block. Nothing here compiles; `regs --write` and `close --moves source` do.
"""

from __future__ import annotations

import itertools

from ...core import cbody
from ...core.cbody import Stmt
from .loopmoves import SCALAR_WORDS
from .rewrites import Site
from .shaperules import _ids

ALL_ORDERS = 5          # all permutations up to this many locals in a block
MAX_ORDERS = 120        # orders per block and style


def movable(site: Site, s: Stmt) -> bool:
    """A declaration of plain scalars or pointers, any number of declarators, initialised with `=` or not."""
    if s.kind != "decl" or s.decl is None or not s.decl.declarators or not site.in_block(s):
        return False
    words = site.src[s.decl.type_start:s.decl.type_end].split()
    if any(w in ("const", "static", "volatile", "extern", "register", "typedef") for w in words):
        return False
    for d in s.decl.declarators:
        if d.array or "&" in d.ptr or "const" in d.ptr or d.init_kind not in ("", "="):
            return False
        if not d.ptr and not all(w in SCALAR_WORDS for w in words):
            return False
    return True


def orders(names: list[str], prefer: frozenset | set = frozenset()) -> list[tuple[str, ...]]:
    """Orders to try, those that change where a preferred name sits first; the identity is left out."""
    n = len(names)
    if n <= ALL_ORDERS:
        out = list(itertools.permutations(names))
    else:
        out = [tuple(reversed(names))]
        for i, x in enumerate(names):                      # one local moved to every other place
            rest = names[:i] + names[i + 1:]
            out += [tuple(rest[:j] + [x] + rest[j:]) for j in range(n) if j != i]
        out += [tuple(names[:i] + [names[i + 1], names[i]] + names[i + 2:]) for i in range(n - 1)]
    base = tuple(names)
    out = [o for o in dict.fromkeys(out) if o != base]

    def moved(o: tuple[str, ...]) -> int:
        pos = {x: k for k, x in enumerate(o)}
        return sum(1 for a, b in itertools.combinations(names, 2) if (a in prefer or b in prefer) and pos[a] > pos[b])
    if prefer:
        out.sort(key=lambda o: (moved(o) == 0, sum(1 for a, b in zip(o, names) if a != b)))
    else:
        out.sort(key=lambda o: sum(1 for a, b in zip(o, names) if a != b))
    return out[:MAX_ORDERS]


class _Local:
    def __init__(self, site: Site, stmt: Stmt, d: cbody.Declarator):
        typ = " ".join(site.src[stmt.decl.type_start:stmt.decl.type_end].split())
        self.name, self.stmt = d.name, stmt
        self.decl = f"{typ}{d.ptr} {d.name}" if d.ptr else f"{typ} {d.name}"
        self.init = site.text(d.init) if d.init is not None else None


def _gap_after(site: Site, block: Stmt, k: int) -> str:
    return site.src[block.kids[k].end:block.kids[k + 1].start] if k + 1 < len(block.kids) else ""


def _rewrite(site: Site, block: Stmt, i0: int, i1: int, pieces: dict[int, list[str]]) -> tuple[int, int, str]:
    """One edit over kids i0..i1: each kid's pieces (statements, empty = the kid goes) joined at its indent,
    the original text between kids kept after every kid that stays."""
    out = []
    for k in range(i0, i1 + 1):
        got = pieces.get(k)
        if got is None:
            got = [site.text(block.kids[k])]
        if not got:
            continue
        ind = cbody.indent_at(site.src, block.kids[k].start)
        gap = _gap_after(site, block, k) if k < i1 else ""
        out.append(f"\n{ind}".join(got) + gap)
    text = "".join(out)
    if text and pieces.get(i1) == [] and out:                # the last kid went: drop the gap we copied after
        text = text.rstrip()
    return block.kids[i0].start, block.kids[i1].end, text


def _clear(site: Site, block: Stmt, lo: int, hi: int, name: str) -> bool:
    """No use of `name` as a variable in src[lo:hi]."""
    return lo >= hi or not _ids(site, lo, hi, name)


def r_decl_order(site: Site):
    """(label, edits) for every block with two or more movable locals: each order in the two styles; then a
    nested local hoisted into the function's declarations at each place."""
    yield from _orders_by_block(site)
    if site.cplusplus:
        yield from r_hoist_into(site)


def _orders_by_block(site: Site):
    for block in cbody.statements(site.body):
        if block.kind != "block" or not block.kids:
            continue
        idx = [k for k, s in enumerate(block.kids) if movable(site, s)]
        if not idx or not any(site.near(block.kids[k]) for k in idx):
            continue
        locs = [_Local(site, block.kids[k], d) for k in idx for d in block.kids[k].decl.declarators]
        names = [x.name for x in locs]
        if len(locs) < 2 or len(set(names)) != len(names):
            continue
        i0, i1 = idx[0], idx[-1]
        if not site.cplusplus and any(s.kind != "decl" for s in block.kids[:i1]):
            continue                                        # C: no declaration after a statement
        kid_of = {x.name: block.kids.index(x.stmt) for x in locs}
        by = {x.name: x for x in locs}
        listed = any(len(block.kids[k].decl.declarators) > 1 for k in idx)
        prefer = frozenset(site.prefer) & set(names)
        top_start = block.kids[i0].start
        # --- top: all bare at the first declaration, initializers as assignments in place
        ok_top = all(_clear(site, block, top_start, x.stmt.start, x.name) for x in locs)
        anchors = [x.name for x in locs if x.init is not None]
        for order in ([tuple(names)] if listed or anchors else []) + orders(names, prefer):
            if ok_top:
                pieces: dict[int, list[str]] = {k: [f"{by[n].name} = {by[n].init};" for n in names
                                                    if kid_of[n] == k and by[n].init is not None] for k in idx}
                pieces[i0] = [f"{by[n].decl};" for n in order] + pieces[i0]
                yield f"decl-layout top: {', '.join(order)}", [_rewrite(site, block, i0, i1, pieces)]
            for early in (True, False):
                ed = _anchored(site, block, idx, i0, i1, locs, by, kid_of, anchors, order, early)
                if ed is not None and order != tuple(names):
                    yield f"decl-layout anchored{' early' if early else ''}: {', '.join(order)}", [ed]


def r_hoist_into(site: Site):
    """(label, edits): a nested block's local declared bare among the function's top-level declarations, at each
    place in that run (its initializer stays in the block as an assignment)."""
    top = site.body
    idx = [k for k, s in enumerate(top.kids) if movable(site, s)]
    if not idx:
        return
    slots = [top.kids[k].start for k in idx] + [top.kids[idx[-1]].end]
    for s in cbody.statements(site.body):
        if s.kind != "decl" or not movable(site, s) or len(s.decl.declarators) != 1 or not site.near(s):
            continue
        block, i = site.parents[id(s)]
        if block is top:
            continue
        d = s.decl.declarators[0]
        x = _Local(site, s, d)
        if any(not block.start <= at < block.end for at in _ids(site, site.body.start, site.body.end, d.name)):
            continue                                        # the name means another variable outside the block
        if any(n.name == d.name for k in idx for n in top.kids[k].decl.declarators):
            continue
        keep = f"{d.name} = {x.init};" if x.init is not None else ""
        drop = (s.start, s.end if keep else _next_start(block, i, s), keep)
        for j, at in enumerate(slots):
            ind = cbody.indent_at(site.src, top.kids[idx[min(j, len(idx) - 1)]].start)
            text = f"{x.decl};\n{ind}" if j < len(idx) else f"\n{ind}{x.decl};"
            yield f"decl-layout hoisted: {d.name} at declaration {j + 1} of the function", [(at, at, text), drop]


def _next_start(block: Stmt, i: int, s: Stmt) -> int:
    return block.kids[i + 1].start if i + 1 < len(block.kids) else s.end


def _anchored(site, block, idx, i0, i1, locs, by, kid_of, anchors, order, early=False):
    """The anchored style for one order, or None when the order moves an initialised local or a bare one
    past a use."""
    if [n for n in order if n in anchors] != anchors:
        return None
    before: dict[str, list[str]] = {a: [] for a in anchors}
    trail: list[str] = []
    pending: list[str] = []
    after: dict[str, list[str]] = {a: [] for a in anchors}
    last = None
    for n in order:
        if n in before:
            if early and last is not None:
                after[last], pending = pending, []
            before[n], pending, last = pending, [], n
        else:
            pending.append(n)
    if early and last is not None:
        after[last], pending = pending, []
    trail = pending
    pieces: dict[int, list[str]] = {k: [] for k in idx}
    where: dict[str, int] = {}
    for k in idx:
        for d in block.kids[k].decl.declarators:
            x = by[d.name]
            if x.init is None:
                continue
            pieces[k] += [f"{by[b].decl};" for b in before[x.name]] + [f"{x.decl} = {x.init};"]
            pieces[k] += [f"{by[b].decl};" for b in after[x.name]]
            for b in before[x.name]:
                where[b] = block.kids[k].start
            for b in after[x.name]:
                where[b] = block.kids[k].end
            if x.name == anchors[-1]:
                pieces[k] += [f"{by[b].decl};" for b in trail]
                for b in trail:
                    where[b] = block.kids[k].end
    if not anchors:                                         # no anchor: the top style already covers it
        return None
    for n, at in where.items():
        home = by[n].stmt
        lo, hi = (at, home.start) if at <= home.start else (home.end, at)
        if not _clear(site, block, lo, hi, n):
            return None
    if not site.cplusplus:
        return None                                         # C keeps declarations first: top only
    return _rewrite(site, block, i0, i1, pieces)
