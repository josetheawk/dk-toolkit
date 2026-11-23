"""Source moves for `dk close --moves source`: rewrites agents found by hand, as search moves.

Each keeps the function's meaning and changes what the compiler names, copies or shares:

- copy-modify: `T x = e op k;` written `T x = e; x op= k;` (the copy keeps the early value in place; the
  constant becomes newer than the load); also a sub-expression `(e op k)` copied to a new local first.
- ternary-into-if: `v = A; if (c) v = B;` with one later use of v: the use reads `(c ? B : A)`, v goes.
- decl-list: a run of same-type locals declared as one list (`T a, b, c;`, every order of a short run) and
  assigned in place: declaration order sets the colour order, statement order the load order. Also a
  block's locals all declared first (C style).
- expr-not-local: a local read once or twice written out at its uses (it becomes a temporary); a
  `x - (x / n) * n` left by that is written `x % n`.
- hoist-counter: loop counters declared in their `for` share one function-scope declaration; and back.
- inline-unwrap: one call of a `static inline` helper of this file written out in place (a `void` helper
  called as a statement, or a helper that is one `return`); also with its loop sharing the caller's counter.
  The helper's definition stays (the judge refuses edits outside the function; `dk prune` drops it later).
- inline-wrap: a flag block (`T v = K; if (c) v = K2;`) moved into a `static inline` helper.
- readback-global: after `g.x = A;` a later read of A reads `g.x` instead.
- decl-slot-order: named locals take stack slots in declaration order but registers in fill order: two class
  locals built from values (`T a(e1); T b(e2);`) declared first, in either order, then filled in place (an empty
  default constructor added to the class when it has none); and a named local used once as a call argument
  written as a temporary there (temporaries sit below the named locals): `f(&T(args))`, or for a local filled
  field by field from one value, `f(&C(e))` with a class of this file constructed from that value's type.
- inline-depth: a value moved one inline level deeper or shallower (the inliner numbers values by round): a
  helper call's computed arguments named as locals inside a copy of the helper (whole body kept, never a
  forwarding inline); an existing one-statement setter called for its body written out, in the target or a
  function it calls; a one-`return` helper written as its expression inside an inline the target calls.
- cast-mask: `(unsigned char)x` for `x & 0xFF` or back (unsigned short / 0xFFFF; the unit's own spelling, `u8`):
  the same rlwinm locally, but the block schedules differently. Guarded to int-typed results (x promotes to int, so
  both forms are one value of one type); never in a C++ call argument (overloads) or under sizeof.
- param-order: a callee's int and float parameters reordered across the register files (adjacent int/float pairs
  swapped, floats first, ints first), declaration and every call: each file keeps its own order, so the callee's
  registers are the same and only the caller's argument order moves. For a function declared in this file with
  all its calls in this function (C, or `extern "C"`: a C++ symbol would be renamed), a function pointer (variable,
  member or typedef cast to) and a call through a written-out cast `((R (*)(A, B))e)(args)`; plain arguments only.
- hoist-decl: a block-scoped scalar local declared at function scope, C style (`T x;` at the top, `x = e;` in place;
  one at a time or all of them), and back: a function-scope local used only in one block declared where that block
  first assigns it.
- decl-layout: one block's scalar and pointer locals in every order (bounded), lists split, initializers kept in
  place (declorder.py, also `regs --write`).
- tier-shape: a value moved between the temporary and named-local tiers: an inline helper written out (early
  returns as assignments) or a hand copy folded back into a call, a result local returned at once or gathered,
  an address named once, a local written out at up to 6 uses (tiermoves.py, also `regs --write --shape`).

Legality comes from the parse (cbody), conservatively: pure expressions, scalars and pointers, nothing
written in between, no name captured. Where a rewrite is only the same when two types are equal (the copy
of `e` has x's type; a folded local has its initializer's type) the candidate carries a guard line,
`(void)sizeof((__typeof__(e)*)0 == (T*)0); /* dk-guard */`: no code, and a compile error when the types
differ, so a wrong candidate never scores. `strip_guards` removes the lines before the judge sees the source.
readback-global cannot prove that a read through a pointer does not alias the globals stored in between: such
a candidate says so in its label (an exact result is the original's code either way). Nothing here compiles.
"""

from __future__ import annotations

import itertools
import re

from ...core import cbody
from ...core.cbody import Expr, Stmt
from .loopmoves import _decl_counts, _scalar_decl
from .rewrites import GUARD, Rule, Site, exprs_of, needs_parens, pure, single_assign, stmts_of, wrap
from .shaperules import _ids, _stable

GUARD_LINE = re.compile(r"[ \t]*\(void\)sizeof\([^\n]*\); /\* dk-guard \*/\n")
LOOPS = ("for", "while", "do")
COMMUTES = ("+", "*", "&", "|", "^")
COPY_OPS = ("+", "-", "*", "/", "&", "|", "^", "<<", ">>")


def strip_guards(text: str) -> str:
    """The source without the search's type guards."""
    return GUARD_LINE.sub("", text) if GUARD in text else text


def guard(expr: str, typ: str | None = None, other: str | None = None) -> str:
    """A statement with no code that compiles only when `expr` has the type `typ` (or `other`'s type)."""
    right = f"({typ}*)0" if typ is not None else f"(__typeof__({other})*)0"
    return f"(void)sizeof((__typeof__({expr})*)0 == {right}); {GUARD}"


def _norm(t: str) -> str:
    return " ".join(t.split())


def _uses(site: Site, lo: int, hi: int, name: str) -> tuple[list[int], list[int]]:
    """Offsets of the variable `name` in src[lo:hi]: (in the code, inside earlier candidates' guard lines)."""
    spans = [(m.start(), m.end()) for m in GUARD_LINE.finditer(site.src)] if GUARD in site.src else []
    real, guarded = [], []
    for at in _ids(site, lo, hi, name):
        (guarded if any(a <= at < b for a, b in spans) else real).append(at)
    return real, guarded


def _decl_type(site: Site, s: Stmt) -> str | None:
    """A one-declarator scalar declaration's full type (`float`, `Car*`); None for const pointers."""
    d = s.decl.declarators[0]
    if "const" in d.ptr or "volatile" in d.ptr:
        return None
    return s.decl.base_type(site.src) + d.ptr


def _next_start(block: Stmt, i: int) -> int:
    return block.kids[i + 1].start if i + 1 < len(block.kids) else block.kids[i].end


def _params(site: Site) -> set[str] | None:
    from .inlinehelper import parameters, span_of
    span = span_of(site)
    found = parameters(site.src, span) if span is not None else None
    return None if found is None else {v.name for v in found}


def _addressed(site: Site, name: str) -> bool:
    return re.search(rf"&\s*{re.escape(name)}\b", site.src[site.body.start:site.body.end]) is not None


def _name_nodes(site: Site, s: Stmt, name: str) -> list[tuple[Expr, Expr | None]]:
    """(node, parent) of every read or write of the variable `name` in s's own expressions."""
    out = []
    for top in cbody.statement_exprs(s):
        stack = [(top, None)]
        while stack:
            e, par = stack.pop()
            if e.kind == "name" and e.name == name:
                out.append((e, par))
            stack += [(k, e) for k in e.kids]
    return out


def _in_loop_between(site: Site, inner: Stmt, outer: Stmt) -> bool:
    """A loop encloses `inner` and does not enclose `outer`."""
    x = inner
    while True:
        p = site.parents.get(id(x))
        if p is None:
            return False
        x = p[0]
        if x.start <= outer.start and outer.end <= x.end:
            return False
        if x.kind in LOOPS:
            return True


def _holder(site: Site, offset: int) -> Stmt | None:
    """The innermost non-block statement whose own expressions cover the offset."""
    best = None
    for s in cbody.statements(site.body):
        if s.kind != "block" and any(t.start <= offset < t.end for t in cbody.statement_exprs(s)):
            best = s
    return best


def _then(site: Site, label: str, edits: list[tuple[int, int, str]], gen, accept=lambda label: True):
    """Composite candidates: `edits`, then each edit `gen` proposes on the result (a first step that scores
    lower on its own never survives the beam; the pair is one candidate, one whole-source edit)."""
    try:
        mid = cbody.apply_edits(site.src, edits)
        shift = sum(len(t) - (b - a) for a, b, t in edits if b <= site.body.start)
        after = Site(mid, cbody.parse_body(mid, site.body.start + shift, cbody.type_names(mid)), None, site.cplusplus)
        for label2, edits2 in gen(after):
            if accept(label2):
                yield f"{label} + {label2}", [(0, len(site.src), cbody.apply_edits(mid, edits2))]
    except (cbody.ParseError, ValueError, KeyError, IndexError):
        return


# ---- copy-modify -----------------------------------------------------------------------------------

def _decl_run_end(site: Site, block: Stmt, i: int, name: str, later: Expr) -> int:
    """The last of the declarations right after block.kids[i] that `x op= later` may follow: pure
    initializers that do not read x, and no name `later` reads declared on the way."""
    reads = set(cbody.names(later))
    j = i
    for k in range(i + 1, len(block.kids)):
        s = block.kids[k]
        if s.kind != "decl" or s.decl is None:
            break
        if any(d.name in reads or d.name == name or (d.init is not None and (not pure(d.init) or name in cbody.names(d.init)))
               for d in s.decl.declarators):
            break
        j = k
    return j


def _independent(site: Site, prev: Stmt, e: Expr) -> bool:
    """`prev` neither reads memory `e` could change nor writes what `e` reads: a pure local assignment or
    declaration of a name e does not use (and whose address nobody takes)."""
    reads = set(cbody.names(e))
    if prev.kind == "expr" and prev.expr is not None and prev.expr.kind == "assign" and prev.expr.kids[0].kind == "name":
        n = prev.expr.kids[0].name
        return pure(prev.expr.kids[1]) and n not in reads and not _addressed(site, n)
    if prev.kind == "decl" and prev.decl is not None:
        return all(d.name not in reads and (d.init is None or pure(d.init)) for d in prev.decl.declarators)
    return False


def r_copy_modify(site: Site):
    for s in stmts_of(site, "decl"):
        if not _scalar_decl(site, s) or not site.in_block(s):
            continue
        d = s.decl.declarators[0]
        typ = _decl_type(site, s)
        e = d.init
        if e is None or typ is None or d.init_kind != "=" or e.kind != "binary" or e.op not in COPY_OPS or not pure(e):
            continue
        if d.name in cbody.names(e):
            continue
        block, i = site.parents[id(s)]
        ind = cbody.indent_at(site.src, s.start)
        head = site.src[s.decl.type_start:d.name_end]
        for first, second in [(e.kids[0], e.kids[1])] + ([(e.kids[1], e.kids[0])] if e.op in COMMUTES else []):
            copy = f"{head} = {site.text(first)};"
            mod = f"{d.name} {e.op}= {site.text(second)};\n{ind}{guard(site.text(first), typ)}"
            label = f"{d.name} = {_norm(site.text(e))} -> a copy of {_norm(site.text(first))}, then {e.op}="
            yield label, [(s.start, s.end, f"{copy}\n{ind}{mod}")]
            j = _decl_run_end(site, block, i, d.name, second)
            if j > i:
                yield label + " after the declarations", [(s.start, s.end, copy), (block.kids[j].end, block.kids[j].end, f"\n{ind}{mod}")]
    if not site.cplusplus:
        return
    for s in stmts_of(site, "decl", "expr"):
        if not site.in_block(s):
            continue
        if s.kind == "decl":
            top = s.decl.declarators[0].init if len(s.decl.declarators) == 1 and s.decl.declarators[0].init_kind == "=" else None
        else:
            top = s.expr.kids[1] if s.expr.kind == "assign" and s.expr.op == "=" and pure(s.expr.kids[0]) else None
        if top is None or not pure(top):
            continue
        block, i = site.parents[id(s)]
        stack = [(k, top) for k in top.kids]
        while stack:
            e, par = stack.pop(0)
            stack += [(k, e) for k in e.kids]
            if e.kind != "binary" or e.op not in ("+", "-", "*", "/"):
                continue
            a, b = e.kids
            if a.kind not in ("name", "member", "index") or b.kind not in ("num", "name", "member"):
                continue
            t = site.fresh("t")
            outer = par if par is not None and par.kind == "paren" else e
            label = f"{_norm(site.text(e))} -> a copy of {_norm(site.text(a))} in {t}, then {e.op}="
            for at, where in [(s, "")] + ([(block.kids[i - 1], " one statement earlier")]
                                          if i > 0 and site.in_block(block.kids[i - 1]) and _independent(site, block.kids[i - 1], e) else []):
                ind = cbody.indent_at(site.src, at.start)
                ins = f"__typeof__({site.text(e)}) {t} = {site.text(a)};\n{ind}{t} {e.op}= {site.text(b)};\n{ind}"
                yield label + where, [(at.start, at.start, ins), (outer.start, outer.end, t)]


# ---- ternary-into-if -------------------------------------------------------------------------------

def r_ternary_into_if(site: Site):
    for s in stmts_of(site, "if"):
        if len(s.kids) != 1 or not site.in_block(s) or s.expr is None:
            continue
        asg = single_assign(s.kids[0])
        if asg is None or asg.kids[0].kind != "name":
            continue
        v, b, c = asg.kids[0].name, asg.kids[1], s.expr
        if not pure(c) or not pure(b) or v in cbody.names(c) + cbody.names(b):
            continue
        block, i = site.parents[id(s)]
        if i == 0 or i + 1 >= len(block.kids):
            continue
        prev = block.kids[i - 1]
        drops = [(prev.start, block.kids[i + 1].start)]
        if prev.kind == "decl" and _scalar_decl(site, prev) and prev.decl.declarators[0].name == v \
                and prev.decl.declarators[0].init_kind == "=":
            a, decl, expect = prev.decl.declarators[0].init, prev, 3
        elif prev.kind == "expr" and prev.expr.kind == "assign" and prev.expr.op == "=" and prev.expr.kids[0].kind == "name" \
                and prev.expr.kids[0].name == v:
            a, expect = prev.expr.kids[1], 4
            found = [x for x in cbody.statements(site.body) if x.kind == "decl" and x.start < prev.start and site.in_block(x)
                     and any(d.name == v for d in x.decl.declarators)
                     and site.parents[id(x)][0].start <= s.start and s.end <= site.parents[id(x)][0].end]
            decl = found[-1] if found else None           # the declaration in scope: the nearest enclosing one
            if decl is None or not _scalar_decl(site, decl) or decl.decl.declarators[0].init is not None:
                continue
            holder, k = site.parents[id(decl)]
            drops.append((decl.start, _next_start(holder, k)))
        else:
            continue
        typ = _decl_type(site, decl)
        scope = site.parents[id(decl)][0]                # every mention of v in its scope is one of the four
        mentions, guarded = _uses(site, scope.start, scope.end, v)
        if typ is None or not pure(a) or v in cbody.names(a) or len(mentions) != expect:
            continue
        uses = _uses(site, s.end, block.end, v)[0]
        if len(uses) != 1:
            continue
        j = next((k for k in range(i + 1, len(block.kids)) if block.kids[k].start <= uses[0] < block.kids[k].end), None)
        if j is None:
            continue
        u = block.kids[j]
        between = block.kids[i + 1:j]
        if any(x.kind != "decl" or any(d.init is not None and not pure(d.init) for d in x.decl.declarators) for x in between):
            continue
        declared = {d.name for x in between for d in x.decl.declarators}
        if declared & set(cbody.names(a) + cbody.names(b) + cbody.names(c)):
            continue
        if u.kind not in ("if", "expr", "return", "decl", "switch") or not _name_nodes(site, u, v):
            continue
        tops = [t for t in cbody.statement_exprs(u) if t.start <= uses[0] < t.end]
        if len(tops) != 1:
            continue
        top = tops[0].kids[1] if tops[0].kind == "assign" and pure(tops[0].kids[0]) and uses[0] >= tops[0].kids[1].start else tops[0]
        if not pure(top):
            continue
        value = f"{site.text(c)} ? {site.text(b)} : {site.text(a)}"
        ind = cbody.indent_at(site.src, prev.start)
        edits = [(drops[0][0], drops[0][1], f"{guard(value, typ)}\n{ind}"), (uses[0], uses[0] + len(v), f"({value})")]
        edits += [(lo, hi, "") for lo, hi in drops[1:]] + [(at, at + len(v), f"({value})") for at in guarded]
        yield f"{v} = {_norm(site.text(a))}; if ({_norm(site.text(c))}) {v} = {_norm(site.text(b))}; -> ?: at its one use", edits


# ---- decl-list -------------------------------------------------------------------------------------

def _listable(site: Site, s: Stmt) -> bool:
    return _scalar_decl(site, s) and s.decl.declarators[0].init_kind == "=" and site.in_block(s) \
        and "register" not in s.decl.base_type(site.src).split()


def _orders(names: list[str]) -> list[tuple[str, ...]]:
    if len(names) <= 4:
        return list(itertools.permutations(names))
    out = [tuple(names), tuple(reversed(names))]
    for n in names:
        rest = [x for x in names if x != n]
        out += [tuple([n] + rest), tuple(rest + [n])]
    return list(dict.fromkeys(out))


def r_decl_list(site: Site):
    for block in stmts_of(site, "block", near=False):
        runs, run = [], []
        for k in block.kids + [None]:
            ok = k is not None and _listable(site, k) and not k.decl.declarators[0].ptr
            if ok and run and k.decl.base_type(site.src) == run[0].decl.base_type(site.src):
                run.append(k)
                continue
            if len(run) >= 2:
                runs.append(run)
            run = [k] if ok else []
        for run in runs:
            if not any(site.near(k) for k in run):
                continue
            ds = [k.decl.declarators[0] for k in run]
            if any(ds[k].name in cbody.names(ds[j].init) for j in range(len(ds)) for k in range(j, len(ds))):
                continue                                   # an initializer reads an outer variable of a later name
            ind = cbody.indent_at(site.src, run[0].start)
            base = run[0].decl.base_type(site.src)
            assigns = "".join(f"\n{ind}{d.name} = {site.text(d.init)};" for d in ds)
            for order in _orders([d.name for d in ds]):
                yield f"declared as one list: {', '.join(order)}", [(run[0].start, run[-1].end, f"{base} {', '.join(order)};{assigns}")]
        mine = [k for k in block.kids if _listable(site, k)]
        if len(mine) < 2 or not any(site.near(k) for k in mine) or not block.kids or not site.in_block(block.kids[0]):
            continue
        for at, where in ((mine[0], "where the first one was"), (block.kids[0], "at the top of the block")):
            if where.startswith("at") and at is mine[0]:
                continue
            if any(_ids(site, at.start, k.start, k.decl.declarators[0].name) for k in mine):
                continue                                   # the name means an outer variable before its declaration
            ind = cbody.indent_at(site.src, at.start)
            heads = "".join(f"{site.src[k.decl.type_start:k.decl.declarators[0].name_end]};\n{ind}" for k in mine)
            edits = [(at.start, at.start, heads)]
            edits += [(k.start, k.end, f"{k.decl.declarators[0].name} = {site.text(k.decl.declarators[0].init)};") for k in mine]
            yield f"the block's {len(mine)} locals declared first ({where}), assigned in place", edits


# ---- expr-not-local --------------------------------------------------------------------------------

def _mod_form(site: Site, use: Expr, par: Expr | None, init: Expr, parent_of: dict) -> tuple[Expr, str] | None:
    """`X - q * N` where q is the local being folded and its value is `X / N`: (the `-` node, `X % N`)."""
    while par is not None and par.kind == "paren":
        use, par = par, parent_of.get(id(par))
    if par is None or par.kind != "binary" or par.op != "*" or init.kind != "binary" or init.op != "/":
        return None
    n = par.kids[1] if par.kids[0] is use else par.kids[0]
    up = parent_of.get(id(par))
    while up is not None and up.kind == "paren":
        par, up = up, parent_of.get(id(up))
    if up is None or up.kind != "binary" or up.op != "-" or up.kids[1] is not par:
        return None
    x = up.kids[0]
    if _norm(site.text(x)) != _norm(site.text(init.kids[0])) or _norm(site.text(n)) != _norm(site.text(init.kids[1])):
        return None
    return up, f"{wrap(site, x)} % {wrap(site, n)}"


def r_expr_not_local(site: Site, chain: bool = True, max_uses: int = 2):
    for s in stmts_of(site, "decl"):
        if not _scalar_decl(site, s) or not site.in_block(s):
            continue
        d = s.decl.declarators[0]
        typ = _decl_type(site, s)
        if d.init is None or typ is None or d.init_kind != "=" or not pure(d.init) or d.init.kind in ("num", "chr", "str", "name"):
            continue
        block, i = site.parents[id(s)]
        uses, guarded = _uses(site, s.end, block.end, d.name)
        if not 1 <= len(uses) <= max_uses or _ids(site, block.start, s.start, d.name):
            continue
        if _addressed(site, d.name) or not _stable(site, d.init, s.end, max(uses) + len(d.name)):
            continue
        nodes, ok, parent_of = [], True, {}
        for at in uses:
            h = _holder(site, at)
            if h is None or _in_loop_between(site, h, s):
                ok = False
                break
            for top in cbody.statement_exprs(h):
                for x in cbody.expressions(top):
                    for k in x.kids:
                        parent_of[id(k)] = x
            found = [(e, p) for e, p in _name_nodes(site, h, d.name) if e.start == at]
            if not found or (found[0][1] is not None and (
                    (found[0][1].kind == "assign" and found[0][1].kids[0] is found[0][0])
                    or found[0][1].kind == "postfix" or (found[0][1].kind == "unary" and found[0][1].op in ("++", "--", "&")))):
                ok = False
                break
            nodes.append(found[0])
        if not ok:
            continue
        ind = cbody.indent_at(site.src, s.start)
        drop = (s.start, _next_start(block, i), f"{guard(site.text(d.init), typ)}\n{ind}")
        value = wrap(site, d.init)
        drops = [drop] + [(at, at + len(d.name), value) for at in guarded]
        found = [(f"{d.name} written out at its {len(uses)} use(s)", drops + [(e.start, e.end, value) for e, _ in nodes])]
        if len(nodes) == 1:
            mod = _mod_form(site, nodes[0][0], nodes[0][1], d.init, parent_of)
            if mod is not None:
                found.insert(0, (f"{d.name} written out as {_norm(mod[1])}", drops + [(mod[0].start, mod[0].end, mod[1])]))
        yield from found
        if chain:                                          # then the locals its value read, written out too
            reads = set(cbody.names(d.init))
            for label, edits in found:
                yield from _then(site, label, edits, lambda after: r_expr_not_local(after, chain=False),
                                 lambda label2: label2.split(" ")[0] in reads)


# ---- hoist-counter ---------------------------------------------------------------------------------

def _inside(spans: list[Stmt], offset: int) -> bool:
    return any(s.start <= offset < s.end for s in spans)


def r_hoist_counter(site: Site):
    params = _params(site)
    if params is None or not site.body.kids:
        return
    loops: dict[str, list[Stmt]] = {}
    for s in cbody.statements(site.body):
        if s.kind == "for" and s.init is not None and s.init.kind == "decl" and _scalar_decl(site, s.init) \
                and s.init.decl.declarators[0].init_kind == "=":
            loops.setdefault(s.init.decl.declarators[0].name, []).append(s)
    counts = _decl_counts(site)
    for name, group in loops.items():
        types = {_decl_type(site, s.init) for s in group}
        if name in params or len(types) != 1 or None in types or counts.get(name) != len(group):
            continue
        if any(a is not b and a.start <= b.start < a.end for a in group for b in group):
            continue
        if not all(_inside(group, at) for at in _ids(site, site.body.start, site.body.end, name)):
            continue
        if not any(site.near(s) for s in group):
            continue
        typ = _norm(site.src[group[0].init.decl.type_start:group[0].init.decl.declarators[0].name_start])
        top = next(k for k in site.body.kids if k.start <= group[0].start < k.end)
        places = [(site.body.kids[0], "at the top of the function")]
        if top is not site.body.kids[0]:
            places.append((top, "before its first loop"))
        strip = [(s.init.decl.type_start, s.init.decl.declarators[0].name_start, "") for s in group]
        for at, where in places:
            ind = cbody.indent_at(site.src, at.start)
            sep = "" if typ.endswith("*") else " "
            yield (f"{name}: one function-scope counter for {len(group)} loop(s), declared {where}",
                   [(at.start, at.start, f"{typ}{sep}{name};\n{ind}")] + strip)
    for s in stmts_of(site, "decl", near=False):
        if not _scalar_decl(site, s) or not site.in_block(s) or s.decl.declarators[0].init is not None:
            continue
        name = s.decl.declarators[0].name
        if counts.get(name) != 1 or name in params:
            continue
        fors = [f for f in cbody.statements(site.body) if f.kind == "for" and f.init is not None and f.init.kind == "expr"
                and f.init.expr is not None and f.init.expr.kind == "assign" and f.init.expr.op == "="
                and f.init.expr.kids[0].kind == "name" and f.init.expr.kids[0].name == name]
        if not fors or any(a is not b and a.start <= b.start < a.end for a in fors for b in fors):
            continue
        if not all(_inside(fors, at) for at in _ids(site, s.end, site.body.end, name)) or not any(site.near(f) for f in fors):
            continue
        block, i = site.parents[id(s)]
        head = site.src[s.decl.type_start:s.decl.declarators[0].name_start]
        yield (f"{name}: declared in each of its {len(fors)} loop(s)",
               [(s.start, _next_start(block, i), "")] + [(f.init.start, f.init.start, head) for f in fors])


# ---- inline-unwrap ---------------------------------------------------------------------------------

def _helpers(site: Site) -> dict[str, tuple]:
    """Free `inline` functions defined before this one: name -> (span, parameters, return type text, body)."""
    cached = getattr(site, "_inline_helpers", None)
    if cached is not None:
        return cached
    from .inlinehelper import parameters
    out: dict[str, tuple] = {}
    types = cbody.type_names(site.src)
    for f in cbody.functions(site.src):
        if f.open >= site.body.start:
            break
        head = site.src[f.head_start:f.open]
        if "inline" not in head.split() or "template" in head or "::" in f.name or not re.fullmatch(r"[A-Za-z_]\w*", f.name):
            continue
        m = re.search(rf"\b{re.escape(f.name)}\s*\(", head)
        params = parameters(site.src, f)
        if m is None or params is None:
            continue
        ret = " ".join(w for w in head[:m.start()].split() if w not in ("static", "inline", "extern", '"C"'))
        if head[m.end():].count(",") + 1 != len(params) and not (len(params) == 0 and re.fullmatch(r"\s*(void)?\s*\)\s*", head[m.end():])):
            continue
        try:
            body = cbody.parse_body(site.src, f.open, types)
        except cbody.ParseError:
            continue
        out[f.name] = (f, params, ret, body)
    site._inline_helpers = out
    return out


def _simple_arg(e: Expr) -> bool:
    return e.kind in ("name", "num", "chr") or (e.kind == "unary" and e.op == "&" and e.kids[0].kind == "name")


def _param_type(v) -> str | None:
    head, tail = v.decl[:v.name_at].strip(), v.decl[v.name_at + len(v.name):].strip()
    if tail or "(" in head or not head:
        return None
    return head[:-1].strip() if head.endswith("&") else head


def _expansion(site: Site, helper: tuple, args: list[Expr], lo: int, hi: int) -> tuple[str, list[str]] | None:
    """src[lo:hi] of the helper's body with each parameter written as its argument, and the type guards."""
    span, params, _ret, body = helper
    if len(args) != len(params) or not all(_simple_arg(a) for a in args):
        return None
    hsite = Site(site.src, body)
    inner = set(_decl_counts(hsite))
    pnames = {v.name for v in params}
    if inner & pnames or any(s.kind in ("label", "goto") for s in cbody.statements(body)):
        return None
    for s in cbody.statements(body):                                   # a parameter the helper changes is its own copy
        for top in cbody.statement_exprs(s):
            for x in cbody.expressions(top):
                if (x.kind in ("assign", "postfix") or (x.kind == "unary" and x.op in ("++", "--", "&"))) \
                        and x.kids[0].kind == "name" and x.kids[0].name in pnames:
                    return None
    arg_ids = {t.text for a in args for t in cbody.tokens(site.src, a.start, a.end) if t.kind == "id"}
    if inner & arg_ids:
        return None
    mine = set(_decl_counts(site)) | (_params(site) or set())
    toks = cbody.tokens(site.src, lo, hi)
    free = {t.text for k, t in enumerate(toks) if t.kind == "id" and not (k and toks[k - 1].text in (".", "->", "::"))}
    if (free - pnames - inner) & mine:
        return None                                                    # a caller's local would capture a helper's global
    guards, value = [], {}
    for v, a in zip(params, args):
        typ = _param_type(v)
        if typ is None:
            return None
        text = site.text(a)
        value[v.name] = f"({text})" if a.kind == "unary" else text
        if a.kind != "num" or not re.fullmatch(r"(?:(?:un)?signed\s+)?(?:int|long)", typ):
            guards.append(guard(text, typ))
    edits = [(t.start - lo, t.end - lo, value[t.text]) for k, t in enumerate(toks)
             if t.kind == "id" and t.text in value and not (k and toks[k - 1].text in (".", "->", "::"))]
    return cbody.apply_edits(site.src[lo:hi], edits), guards


def _reindent(text: str, ind: str) -> str:
    lines = text.strip("\n").split("\n")
    base = min((len(ln) - len(ln.lstrip()) for ln in lines if ln.strip()), default=0)
    return "\n".join((ind + ln[base:]) if ln.strip() else "" for ln in lines)


def r_inline_unwrap(site: Site):
    helpers = _helpers(site)
    if not helpers:
        return
    for s in stmts_of(site, "expr", "decl", "if", "return"):
        if not site.in_block(s):
            continue
        ind = cbody.indent_at(site.src, s.start)
        if s.kind == "expr" and s.expr.kind == "call" and s.expr.kids[0].kind == "name" and s.expr.kids[0].name in helpers:
            h = helpers[s.expr.kids[0].name]
            span, _params_, ret, body = h
            if ret == "void" and body.kids and not any(x.kind == "return" for x in cbody.statements(body)):
                got = _expansion(site, h, s.expr.kids[1:], span.open + 1, span.close)
                if got is not None:
                    text, guards = got
                    text = _reindent(text, ind + ("    " if any(k.kind == "decl" for k in body.kids) else "")).lstrip()
                    if any(k.kind == "decl" for k in body.kids):
                        text = "{\n" + ind + "    " + text + "\n" + ind + "}"
                    new = "".join(f"{g}\n{ind}" for g in guards) + text
                    label, edits = f"{span.name}(...) written out in place", [(s.start, s.end, new)]
                    yield label, edits
                    if any(x.kind == "for" for x in cbody.statements(body)):     # its loop sharing the caller's counter
                        yield from _then(site, label, edits, r_hoist_counter, lambda label2: "function-scope" in label2 and " 1 loop(s)" not in label2)
                    continue
        for top in cbody.statement_exprs(s):
            for e in cbody.expressions(top):
                if e.kind != "call" or e.kids[0].kind != "name" or e.kids[0].name not in helpers:
                    continue
                h = helpers[e.kids[0].name]
                span, _params_, ret, body = h
                if ret == "void" or len(body.kids) != 1 or body.kids[0].kind != "return" or body.kids[0].expr is None \
                        or "*" in ret and "const" in ret:
                    continue
                r = body.kids[0].expr
                got = _expansion(site, h, e.kids[1:], r.start, r.end)
                if got is None or not pure(r):
                    continue
                text, guards = got
                guards = guards + [guard(text, ret)]
                yield (f"{span.name}(...) written as its expression",
                       [(s.start, s.start, "".join(f"{g}\n{ind}" for g in guards)), (e.start, e.end, f"({text})")])


# ---- inline-wrap -----------------------------------------------------------------------------------

def r_inline_wrap(site: Site):
    from .inlinehelper import _insert_at, parameters, span_of, visible
    span = span_of(site)
    if span is None or not site.cplusplus or "template" in site.src[span.head_start:span.open]:
        return
    params = parameters(site.src, span)
    if params is None:
        return
    for s in stmts_of(site, "if"):
        if len(s.kids) != 1 or not site.in_block(s) or s.expr is None:
            continue
        asg = single_assign(s.kids[0])
        block, i = site.parents[id(s)]
        prev = block.kids[i - 1] if i > 0 else None
        if asg is None or asg.kids[0].kind != "name" or prev is None or prev.kind != "decl" or not _scalar_decl(site, prev):
            continue
        d = prev.decl.declarators[0]
        typ = _decl_type(site, prev)
        if d.name != asg.kids[0].name or d.init is None or d.init_kind != "=" or typ is None or not pure(d.init) or not pure(asg.kids[1]):
            continue
        if any(x.kind in ("assign", "postfix") or (x.kind == "unary" and x.op in ("++", "--", "&", "new", "delete"))
               for x in cbody.expressions(s.expr)):
            continue
        scope = visible(site, prev.start, s.end, params)
        used = []
        for e in [d.init, s.expr, asg.kids[1]]:
            for n in cbody.names(e):
                if n == "this" or n == d.name:
                    used = None
                    break
                if n in scope and n not in used:
                    used.append(n)
            if used is None:
                break
        if used is None or any(scope[n].decl.rstrip().endswith("]") for n in used):
            continue
        name = f"UnkValue{cbody.line_of(site.src, prev.start) + 1}"
        if re.search(rf"\b{name}\b", site.src):
            continue
        ind = cbody.indent_at(site.src, prev.start)
        body = _reindent(site.src[site.src.rfind("\n", 0, prev.start) + 1:s.end], "    ")
        helper = (f"static inline {typ} {name}({', '.join(scope[n].as_param('value') for n in used)}) {{\n"
                  f"{body}\n    return {d.name};\n}}\n\n")
        call = f"{site.src[prev.decl.type_start:d.name_end]} = {name}({', '.join(used)});"
        at = _insert_at(site.src, span)
        yield f"{d.name}'s flag block moved into the inline {name}", [(at, at, helper), (prev.start, s.end, call)]


# ---- decl-slot-order -------------------------------------------------------------------------------

def _class_info(src: str, name: str) -> tuple[str | None, bool, int, str] | None:
    """A class `name` defined in this file: (its one base or None, has a default constructor, the offset just after
    its `{`, the class body). None when it is not defined here."""
    m = re.search(rf"\b(?:struct|class)\s+{re.escape(name)}\s*(?::\s*(?:public\s+)?([A-Za-z_][\w:]*)\s*)?\{{", src)
    if m is None:
        return None
    close = cbody.matching_brace(src, m.end() - 1)
    if close is None:
        return None
    body = src[m.end():close]
    default = re.search(rf"(?<![~\w]){re.escape(name)}\s*\(\s*(?:void)?\s*\)", body) is not None
    return m.group(1), default, m.end(), body


def _copy_classes(src: str, typ: str) -> list[str]:
    """Classes of this file with a constructor from `const typ&` (a copy of a `typ` value as a class temporary)."""
    out = []
    for m in re.finditer(r"\b(?:struct|class)\s+([A-Za-z_]\w*)\s*(?::[^{;]*)?\{", src):
        info = _class_info(src, m.group(1))
        if info is not None and re.search(rf"(?<![~\w]){re.escape(m.group(1))}\s*\(\s*const\s+{re.escape(typ)}\s*&\s*\w*\s*\)",
                                          info[3]):
            out.append(m.group(1))
    return list(dict.fromkeys(out))


def _ctor_decl(site: Site, s: Stmt) -> tuple | None:
    """`T x(args);` of a class T defined in this file: (declarator, T, class info)."""
    if s.kind != "decl" or s.decl is None or len(s.decl.declarators) != 1 or not site.in_block(s):
        return None
    d = s.decl.declarators[0]
    typ = s.decl.base_type(site.src)
    if d.ptr or d.array or d.init_kind != "()" or d.init is None or not re.fullmatch(r"[A-Za-z_]\w*", typ):
        return None
    info = _class_info(site.src, typ)
    return None if info is None else (d, typ, info)


def _only_use(site: Site, name: str, lo: int, hi: int) -> tuple[Expr, Expr, Expr] | None:
    """The one read of `name` in src[lo:hi], when it is a call's argument (`f(name)`) or the address of one
    (`f(&name)`): (the argument, the call, its statement's first expression). A temporary there lives as long."""
    real, _guarded = _uses(site, lo, hi, name)
    if len(real) != 1:
        return None
    s = _holder(site, real[0])
    if s is None:
        return None
    for top in cbody.statement_exprs(s):
        stack = [(top, None, None)]
        while stack:
            e, par, gpar = stack.pop()
            if e.kind == "name" and e.name == name and e.start == real[0]:
                arg, call = (par, gpar) if par is not None and par.kind == "unary" and par.op == "&" else (e, par)
                if call is not None and call.kind == "call" and any(k is arg for k in call.kids[1:]):
                    return arg, call, top
                return None
            stack += [(k, e, par) for k in e.kids]
    return None


def _written_between(site: Site, lo: int, hi: int, names: set[str]) -> bool:
    for s in cbody.statements(site.body):
        if s.kind == "block" or s.end <= lo or s.start >= hi:
            continue
        for top in cbody.statement_exprs(s):
            for x in cbody.expressions(top):
                if (x.kind in ("assign", "postfix") or (x.kind == "unary" and x.op in ("++", "--", "&"))) \
                        and x.kids and x.kids[0].kind == "name" and x.kids[0].name in names and lo <= x.start < hi:
                    return True
    return False


def r_decl_slot_order(site: Site):
    if not site.cplusplus:
        return
    # (a) two class locals built from values: both declared first (either order), then filled in place. Stack
    # slots follow the declaration order, registers the order the values are filled.
    for s in stmts_of(site, "decl"):
        a = _ctor_decl(site, s)
        if a is None:
            continue
        block, i = site.parents[id(s)]
        if i + 1 >= len(block.kids):
            continue
        b = _ctor_decl(site, block.kids[i + 1])
        if b is None or b[1] != a[1] or a[0].init.kind == "comma" or b[0].init.kind == "comma":
            continue
        (da, typ, (base, default, inside, _body)), db = a, b[0]
        if da.name in cbody.names(db.init) or db.name in cbody.names(da.init) or not (pure(da.init) and pure(db.init)):
            continue
        ind = cbody.indent_at(site.src, s.start)
        guards, fills = [], []
        for d in (da, db):
            e = site.text(d.init)
            if base is not None:
                guards.append(guard(e, base))
                fills.append(f"static_cast<{base}&>({d.name}) = {e};")
            else:
                guards.append(guard(e, typ))
                fills.append(f"{d.name} = {e};")
        extra = [] if default else [(inside, inside, f"\n    {typ}() {{}}")]
        for first, second in ((db.name, da.name), (da.name, db.name)):
            text = "".join(f"{g}\n{ind}" for g in guards) + f"{typ} {first};\n{ind}{typ} {second};\n{ind}" \
                + f"\n{ind}".join(fills)
            yield (f"{first}, {second} declared first, then filled in place" + ("" if default else f" ({typ}() added)"),
                   extra + [(s.start, block.kids[i + 1].end, text)])
    # (b) a named local used once as a call argument written as a temporary there (a temporary sits below the
    # named locals): `T x(args); ... f(&x)` -> `f(&T(args))`; `V n; n.a = e.a; n.b = e.b; ... f(&n)` -> `f(&C(e))`
    for s in stmts_of(site, "decl"):
        if s.decl is None or len(s.decl.declarators) != 1 or not site.in_block(s):
            continue
        block, i = site.parents[id(s)]
        d = s.decl.declarators[0]
        c = _ctor_decl(site, s)
        note = " (assumes the calls in between do not change what it reads)"
        if c is not None:
            if not pure(d.init):
                continue
            use = _only_use(site, d.name, s.end, block.end)
            if use is None or _in_loop_between(site, _holder(site, use[0].start), s) \
                    or _written_between(site, s.end, use[0].start, set(cbody.names(d.init))):
                continue
            arg = use[0]
            temp = f"{c[1]}({site.text(d.init)})"
            yield (f"{d.name} written as a temporary at its use" + note,
                   [(s.start, _next_start(block, i), ""), (arg.start, arg.end, ("&" if arg.kind == "unary" else "") + temp)])
            continue
        typ = s.decl.base_type(site.src)
        if d.init is not None or d.ptr or d.array or not re.fullmatch(r"[A-Za-z_]\w*", typ):
            continue
        src_expr, k = None, i + 1
        while k < len(block.kids):
            asg = single_assign(block.kids[k]) if block.kids[k].kind == "expr" else None
            if asg is None or asg.op != "=" or asg.kids[0].kind != "member" or asg.kids[0].op != "." \
                    or asg.kids[0].kids[0].kind != "name" or asg.kids[0].kids[0].name != d.name \
                    or asg.kids[1].kind != "member" or asg.kids[1].name != asg.kids[0].name or not pure(asg.kids[1]):
                break
            base_e = asg.kids[1].kids[0]
            e = site.text(base_e) if asg.kids[1].op == "." else \
                ("*" + (site.text(base_e) if base_e.kind == "name" else f"({site.text(base_e)})"))
            if e is None or (src_expr is not None and e != src_expr) or d.name in cbody.names(asg.kids[1]):
                break
            src_expr, k = e, k + 1
        if src_expr is None or k - i - 1 < 2:
            continue
        use = _only_use(site, d.name, block.kids[k - 1].end, block.end)
        if use is None or _in_loop_between(site, _holder(site, use[0].start), s) \
                or _written_between(site, block.kids[k - 1].end, use[0].start, set(_ids_in(src_expr))):
            continue
        arg = use[0]
        hold = _holder(site, use[0].start)
        ind = cbody.indent_at(site.src, hold.start)
        for cls in _copy_classes(site.src, typ):
            yield (f"{d.name} written as the temporary {cls}({src_expr}) at its use" + note,
                   [(s.start, _next_start(block, k - 1), ""), (hold.start, hold.start, guard(src_expr, typ) + f"\n{ind}"),
                    (arg.start, arg.end, ("&" if arg.kind == "unary" else "") + f"{cls}({src_expr})")])


def _ids_in(text: str) -> list[str]:
    return re.findall(r"(?<![.>\w])[A-Za-z_]\w*", text)


# ---- inline-depth ----------------------------------------------------------------------------------

def _call_names(body: Stmt) -> set[str]:
    out = set()
    for st in cbody.statements(body):
        for top in cbody.statement_exprs(st):
            for e in cbody.expressions(top):
                if e.kind == "call" and e.kids and e.kids[0].kind in ("name", "member"):
                    out.add(e.kids[0].name)
    return out


def _called_sites(site: Site) -> list[tuple[cbody.FunctionSpan, Site]]:
    """The functions of this file the target calls (by their last name part), each as a Site of its own."""
    from .inlinehelper import span_of
    me = span_of(site)
    names = _call_names(site.body)
    types = cbody.type_names(site.src)
    out = []
    for f in cbody.functions(site.src):
        if f.name.split("::")[-1] not in names or (me is not None and f.open == me.open):
            continue
        try:
            out.append((f, Site(site.src, cbody.parse_body(site.src, f.open, types), None, site.cplusplus)))
        except cbody.ParseError:
            continue
    return out


def _setters(site: Site) -> list[tuple[str, str, str, str]]:
    """One-parameter functions of this file whose body is one expression statement: (name as called, class or
    "", parameter name, statement text)."""
    from .inlinehelper import parameters
    types = cbody.type_names(site.src)
    out = []
    for f in cbody.functions(site.src):
        params = parameters(site.src, f)
        if params is None or len(params) != 1:
            continue
        try:
            body = cbody.parse_body(site.src, f.open, types)
        except cbody.ParseError:
            continue
        if len(body.kids) != 1 or body.kids[0].kind != "expr" or body.kids[0].expr is None \
                or body.kids[0].expr.kind != "assign":
            continue
        cls, _, name = f.name.rpartition("::")
        out.append((name, cls, params[0].name, site.src[body.kids[0].start:body.kids[0].end]))
    return out


def _setter_pattern(stmt: str, param: str) -> re.Pattern:
    parts = re.split(rf"\b{re.escape(param)}\b", stmt)
    toks = [r"\s*".join(re.escape(c) for c in "".join(p.split())) for p in parts]
    out = r"\s*" + toks[0]                    # the parameter read twice or more: the same argument each time
    for k, t in enumerate(toks[1:]):
        out += (r"\s*(?P<arg>[^;]+?)\s*" if k == 0 else r"\s*(?P=arg)\s*") + t
    return re.compile(out + r"\s*$")


def _setter_calls(site: Site, fsite: Site, fname: str, setters: list) -> list[tuple[str, list]]:
    """Statements of `fsite` that are an existing setter's body (a once-read local before it folded in):
    the setter called instead."""
    cls = fname.rpartition("::")[0]
    out = []
    for st in cbody.statements(fsite.body):
        if st.kind != "expr" or st.expr is None or st.expr.kind != "assign" or not fsite.in_block(st):
            continue
        block, i = fsite.parents[id(st)]
        prev = block.kids[i - 1] if i > 0 else None
        text, lo = site.src[st.start:st.end], st.start
        if prev is not None and prev.kind == "decl" and prev.decl is not None and len(prev.decl.declarators) == 1:
            d = prev.decl.declarators[0]
            if d.init is not None and d.init_kind == "=" and not d.ptr and pure(d.init) \
                    and len(re.findall(rf"\b{re.escape(d.name)}\b", text)) == 1 \
                    and not _uses(fsite, st.end, block.end, d.name)[0]:
                text, lo = re.sub(rf"\b{re.escape(d.name)}\b", site.text(d.init), text), prev.start
        for name, scls, param, body in setters:
            if name == fname.split("::")[-1] or (scls and scls != cls):
                continue
            m = _setter_pattern(body, param).match(text)
            if m is None or m.group("arg").count("(") != m.group("arg").count(")"):
                continue
            out.append((f"in {fname}: {name}({m.group('arg').strip()}) called for its body written out",
                        [(lo, st.end, f"{name}({m.group('arg').strip()});")]))
            break
    return out


def r_inline_depth(site: Site):
    """Move a value one inline level deeper or shallower (the inliner numbers a helper's values by its round):
    (a) a helper call's computed arguments named as locals inside a copy of the helper (in argument order); (b)
    in the target or a function it calls, an existing setter called instead of its body written out; (c) in an
    inline helper the target calls, a one-`return` helper it calls written as its expression. Only helpers that
    already exist are used; the copy in (a) keeps the helper's whole body (never a forwarding inline)."""
    from .inlinehelper import _insert_at, parameters, span_of, visible
    span = span_of(site)
    if span is None:
        return
    helpers = _helpers(site)
    params = parameters(site.src, span) or []
    for st in stmts_of(site, "expr", "decl", "if", "return"):
        for top in cbody.statement_exprs(st):
            for e in cbody.expressions(top):
                if e.kind != "call" or e.kids[0].kind != "name" or e.kids[0].name not in helpers:
                    continue
                h = helpers[e.kids[0].name]
                hspan, hparams, ret, hbody = h
                args = e.kids[1:]
                if len(args) != len(hparams):
                    continue
                scope = visible(site, st.start, st.end, params)
                picks = [k for k, a in enumerate(args) if not _simple_arg(a) and pure(a)
                         and _param_type(hparams[k]) is not None and "&" not in hparams[k].decl[:hparams[k].name_at]]
                inner = set(_decl_counts(Site(site.src, hbody)))
                for chosen in ([picks] if len(picks) > 1 else []) + [[k] for k in picks]:
                    free: list[str] = []
                    for k in chosen:
                        for n in cbody.names(args[k]):
                            if n in scope and n not in free:
                                free.append(n)
                    kept = [v.name for k, v in enumerate(hparams) if k not in chosen]
                    if not free or set(free) & (set(kept) | inner | {hparams[k].name for k in chosen}) \
                            or any(scope[n].decl.rstrip().endswith("]") for n in free):
                        continue
                    name = f"{hspan.name}{free[0][:1].upper()}{free[0][1:]}"
                    if re.search(rf"\b{re.escape(name)}\b", site.src):
                        continue
                    new_params, done = [], False
                    for k, v in enumerate(hparams):
                        if k in chosen:
                            if not done:
                                new_params += [scope[n].as_param("value") for n in free]
                                done = True
                        else:
                            new_params.append(v.decl.strip())
                    locs = "".join(f"\n    {_param_type(hparams[k])} {hparams[k].name} = {site.text(args[k])};" for k in chosen)
                    body = site.src[hspan.open + 1:hspan.close]
                    head = site.src[hspan.head_start:hspan.open]
                    m = re.search(rf"\b{re.escape(hspan.name)}\s*\(", head)
                    helper = f"{head[:m.start()]}{name}({', '.join(new_params)}) {{{locs}{body}}}\n\n"
                    call_args, done = [], False
                    for k, a in enumerate(args):
                        if k in chosen:
                            if not done:
                                call_args += free
                                done = True
                        else:
                            call_args.append(site.text(a))
                    at = _insert_at(site.src, span)
                    yield (f"{', '.join(hparams[k].name for k in chosen)} named inside a copy of {hspan.name} ({name})",
                           [(at, at, helper), (e.start, e.end, f"{name}({', '.join(call_args)})")])
    setters = _setters(site)
    called = _called_sites(site)
    if setters:
        yield from _setter_calls(site, site, span.name, setters)
        for f, fsite in called:
            yield from _setter_calls(site, fsite, f.name, setters)
    for f, fsite in called:
        if f.name not in helpers:
            continue
        inner_helpers = _helpers(fsite)
        for st in cbody.statements(fsite.body):           # `T v = H(args);` / `return H(args);`: the call is the
            if st.kind == "decl" and st.decl is not None and len(st.decl.declarators) == 1:  # whole value, so a
                e = st.decl.declarators[0].init                                              # call inside keeps
            elif st.kind == "return":                                                        # its order
                e = st.expr
            else:
                continue
            if e is None or e.kind != "call" or e.kids[0].kind != "name" or e.kids[0].name not in inner_helpers:
                continue
            h = inner_helpers[e.kids[0].name]
            hspan, _hp, ret, hbody = h
            if ret == "void" or len(hbody.kids) != 1 or hbody.kids[0].kind != "return" or hbody.kids[0].expr is None:
                continue
            r = hbody.kids[0].expr
            got = _expansion(fsite, h, e.kids[1:], r.start, r.end)
            if got is None:
                continue
            text, guards = got
            ind = cbody.indent_at(site.src, st.start)
            yield (f"in {f.name}: {hspan.name}(...) written as its expression (one inline level shallower)",
                   [(st.start, st.start, "".join(f"{g}\n{ind}" for g in guards + [guard(text, ret)])),
                    (e.start, e.end, f"({text})")])


# ---- a free function's prototype (the judge's call-result cast check reads it) --------------------

_BASE_WORDS = ("void", "bool", "char", "short", "int", "long", "float", "double", "unsigned", "signed", "const", "volatile")


def prototype(src: str, name: str, before: int) -> tuple[str, list[tuple[str, str]], int, bool] | None:
    """The free function `name` as declared before offset `before`: its return type, its (type, name)
    parameters, the offset just after its first declaration (the line after the prototype, or after the
    body of a definition) and whether that declaration is a lone `extern "C"` one. None when it is not
    declared there, is declared in two ways (overloads), takes `...`, a function pointer or a default
    argument, or returns nothing."""
    found = []
    for m in re.finditer(rf'^[ \t]*((?:extern\s+"C"\s+)?(?:static\s+|inline\s+)*)([A-Za-z_][\w:<>\s\*&]*?[\s\*&]){re.escape(name)}'
                         r"\s*\(([^()]*)\)\s*(;|\{)", src[:before], re.M):
        words = m[2].split()
        if words[0] in ("return", "else", "new", "delete", "typedef", "case", "goto", "friend", "virtual"):
            continue
        ret = " ".join(w for w in words if w not in ("extern", "static", "inline", '"C"'))
        if not ret:
            continue
        params: list[tuple[str, str]] = []
        text = m[3].strip()
        for i, raw in enumerate([] if text in ("", "void") else text.split(",")):
            raw = " ".join(raw.split())
            if "..." in raw or "=" in raw or not raw:
                return None
            named = re.fullmatch(r"(.*[\s\*&])([A-Za-z_]\w*)", raw)
            if named and named[2] not in _BASE_WORDS:
                params.append((named[1].strip(), named[2]))
            else:
                params.append((raw, f"a{i}"))
        end = m.end()
        if m[4] == "{":                               # a definition: after its body
            span = next((f for f in cbody.functions(src) if f.open == m.end() - 1), None)
            if span is None:
                return None
            end = span.close + 1
        line_end = src.find("\n", end)
        found.append((ret, params, (line_end + 1) if line_end >= 0 else len(src), 'extern' in m[1] and '"C"' in m[1]))
    if not found or len({(r, tuple(t for t, _ in ps)) for r, ps, _, _ in found}) != 1:
        return None
    ret, params, after, lone_c = found[0]
    return None if ret == "void" or after > before else (ret, params, after, lone_c)


# ---- readback-global -------------------------------------------------------------------------------

def _dot_root(e: Expr) -> Expr | None:
    """The object of `g`, `g.a`, `g.a.b` (`.` members only); None for anything reached through a pointer."""
    while e.kind == "member" and e.op == ".":
        e = e.kids[0]
    return e if e.kind == "name" else None


def _through_pointer(e: Expr) -> bool:
    return any((x.kind == "member" and x.op == "->") or x.kind == "index" or (x.kind == "unary" and x.op == "*")
               for x in cbody.expressions(e))


def r_readback_global(site: Site):
    params = _params(site)
    if params is None:
        return
    local = set(_decl_counts(site)) | params | {"this"}
    for block in stmts_of(site, "block", near=False):
        hits: dict[tuple[int, int], tuple] = {}       # use span -> (use statement index, L, R, assumes no alias)
        for i, s in enumerate(block.kids):
            if s.kind != "expr" or s.expr is None or s.expr.kind != "assign" or s.expr.op != "=":
                continue
            lv, rv = s.expr.kids
            root = _dot_root(lv)
            if root is None or root.name in local or rv.kind not in ("name", "member") or not pure(rv) or not pure(lv):
                continue
            ltext, rtext = _norm(site.text(lv)), _norm(site.text(rv))
            if ltext == rtext or (rv.kind == "name" and not re.fullmatch(r"[A-Za-z_]\w*", rtext)) or rtext in ("true", "false", "this"):
                continue
            pointer, stored = _through_pointer(rv), False
            reads = set(cbody.names(rv)) | set(cbody.names(lv))
            for j in range(i + 1, len(block.kids)):
                t = block.kids[j]
                if t.kind != "expr" or t.expr is None or t.expr.kind != "assign" or not pure(t.expr.kids[1]) or not pure(t.expr.kids[0]):
                    break
                lhs, rhs = t.expr.kids
                for x in cbody.expressions(rhs):
                    if x.kind == rv.kind and _norm(site.text(x)) == rtext:
                        hits[(x.start, x.end)] = (j, ltext, rtext, pointer and stored)
                lt = _norm(site.text(lhs))
                if lt == ltext or lt == rtext or ltext.startswith(lt + ".") or lt.startswith(ltext + ".") \
                        or rtext.startswith(lt + ".") or lt.startswith(rtext + "."):
                    break
                if lhs.kind == "name" and lhs.name in local:
                    if lhs.name in reads or _addressed(site, lhs.name):
                        break
                    continue
                if _dot_root(lhs) is None:
                    break                              # a store through a pointer may change the global
                stored = True
        if not hits or not any(site.near(block.kids[j]) for j, *_ in hits.values()):
            continue

        def edits_for(keys: list[tuple[int, int]]) -> list[tuple[int, int, str]]:
            first = block.kids[min(hits[k][0] for k in keys)]
            ind = cbody.indent_at(site.src, first.start)
            pairs = list(dict.fromkeys((hits[k][1], hits[k][2]) for k in keys))
            guards = "".join(f"{guard(left, other=right)}\n{ind}" for left, right in pairs)
            return [(first.start, first.start, guards)] + [(a, b, hits[(a, b)][1]) for a, b in sorted(keys)]

        every = sorted(hits)
        sure = [k for k in every if not hits[k][3]]
        note = " (assumes the reads through a pointer do not alias the globals stored in between)"
        yield (f"{len(every)} value(s) read back from the globals just written" + (note if len(sure) != len(every) else ""),
               edits_for(every))
        if sure and len(sure) != len(every):
            yield f"{len(sure)} local value(s) read back from the globals just written", edits_for(sure)
        by_stmt: dict[int, list] = {}
        for k in every:
            by_stmt.setdefault(hits[k][0], []).append(k)
        if len(by_stmt) > 1:
            for j, keys in sorted(by_stmt.items())[:6]:
                if site.near(block.kids[j]):
                    yield (f"{_norm(site.text(block.kids[j]))[:48]}: {len(keys)} value(s) read back"
                           + (note if any(hits[k][3] for k in keys) else ""), edits_for(keys))


# ---- cast-mask -------------------------------------------------------------------------------------

NARROW = {"unsigned char": 0xFF, "u8": 0xFF, "uint8_t": 0xFF, "uchar": 0xFF,
          "unsigned short": 0xFFFF, "u16": 0xFFFF, "uint16_t": 0xFFFF, "ushort": 0xFFFF}


def _int_value(site: Site, e: Expr) -> int | None:
    if e.kind != "num":
        return None
    try:
        return int(site.text(e).rstrip("uUlL"), 0)
    except ValueError:
        return None


def _expr_parents(site: Site) -> dict[int, Expr]:
    out: dict[int, Expr] = {}
    for s in cbody.statements(site.body):
        for top in cbody.statement_exprs(s):
            for x in cbody.expressions(top):
                for k in x.kids:
                    out[id(k)] = x
    return out


def _spelling(site: Site, mask: int) -> str:
    """The unit's own spelling of the narrow unsigned type (the most used cast of that width)."""
    best, n = ("unsigned char" if mask == 0xFF else "unsigned short"), 0
    for name, m in NARROW.items():
        if m == mask:
            k = len(re.findall(rf"\(\s*{re.escape(name)}\s*\)", site.src))
            if k > n:
                best, n = name, k
    return best


def r_cast_mask(site: Site):
    parent_of = _expr_parents(site)

    def blocked(e: Expr) -> bool:
        """In a call's argument list (C++: the argument's type picks the overload), or under sizeof/__typeof__."""
        par = parent_of.get(id(e))
        if par is not None and par.kind == "call" and par.kids[0] is not e and site.cplusplus:
            return True
        while par is not None:
            if par.kind == "sizeof" or (par.kind == "call" and par.kids[0].kind == "name"
                                        and par.kids[0].name in ("__typeof__", "decltype")):
                return True
            par = parent_of.get(id(par))
        return False

    sites: dict[tuple[str, int], list[tuple[str, tuple[int, int, str], str]]] = {}
    for e in exprs_of(site):
        if e.kind == "cast" and e.type_span is not None and e.kids:
            typ = _norm(site.src[e.type_span[0]:e.type_span[1]])
            mask = NARROW.get(typ)
            inner = e.kids[0]
            if mask is None or inner.kind in ("num", "chr") or blocked(e):
                continue
            value = f"{wrap(site, inner)} & 0x{mask:X}"
            sites.setdefault(("cast as mask", mask), []).append(
                (f"{_norm(site.text(e))[:40]} as ({value})", (e.start, e.end, f"({value})"), guard(f"({value})", "int")))
        elif e.kind == "binary" and e.op == "&" and not blocked(e):
            for k in (1, 0):
                mask = _int_value(site, e.kids[k])
                other = e.kids[1 - k]
                if mask not in (0xFF, 0xFFFF) or other.kind in ("num", "chr"):
                    continue
                par = parent_of.get(id(e))
                node = par if par is not None and par.kind == "paren" and not blocked(par) else e
                cast = f"({_spelling(site, mask)}){wrap(site, other)}"
                sites.setdefault(("mask as cast", mask), []).append(
                    (f"{_norm(site.text(e))[:40]} as {cast}", (node.start, node.end, cast), guard(site.text(e), "int")))
                break
    for (how, mask), found in sites.items():
        for label, edit, g in found:
            at = _holder(site, edit[0])
            if at is None or not site.in_block(at):
                continue
            ind = cbody.indent_at(site.src, at.start)
            yield f"{how}: {label}", [(at.start, at.start, f"{g}\n{ind}"), edit]
        if len(found) > 1:                     # every site of this width and direction at once
            edits, heads = [], {}
            for _, edit, g in found:
                at = _holder(site, edit[0])
                if at is None or not site.in_block(at):
                    break
                heads.setdefault(at.start, []).append(g)
                edits.append(edit)
            else:
                for start, gs in heads.items():
                    ind = cbody.indent_at(site.src, start)
                    edits.append((start, start, "".join(f"{g}\n{ind}" for g in dict.fromkeys(gs))))
                yield f"{how}: all {len(found)} sites (0x{mask:X})", edits


# ---- param-order -----------------------------------------------------------------------------------

_FLOAT_WORDS = {"float", "double", "f32", "f64"}
_INT_WORDS = (cbody.TYPE_WORDS | cbody.COMMON_TYPES | {"enum"}) - _FLOAT_WORDS - {"void", "va_list"}


def _reg_class(param: str) -> str | None:
    """'F' for a float register argument, 'I' for an integer one (scalars, pointers, references), None otherwise."""
    t = re.sub(r"\b(const|volatile|register)\b", " ", param)
    if "*" in t or "&" in t or "[" in t:
        return "I"                                     # pointers, references, arrays (passed as pointers)
    words = re.findall(r"[A-Za-z_]\w*", t)
    types = [w for w in words if w in _FLOAT_WORDS | _INT_WORDS]
    if not types:
        return None
    if words[0] == "enum":
        return "I"
    if any(w in _FLOAT_WORDS for w in types):
        return "F" if "long" not in words else None
    rest = [w for w in words if w not in _INT_WORDS]
    return "I" if len(rest) <= 1 else None             # `int` or `int name`


def _split_params(text: str, angles: bool = True) -> list[str] | None:
    """A parameter (or, with angles=False, argument) list split at its top-level commas."""
    text = text.strip()
    if text in ("", "void"):
        return []
    parts, depth, cur = [], 0, ""
    for ch in text:
        if ch in ("(<[" if angles else "(["):
            depth += 1
        elif ch in (")>]" if angles else ")]"):
            depth -= 1
        if ch == "," and depth == 0:
            parts.append(cur.strip())
            cur = ""
        else:
            cur += ch
    parts.append(cur.strip())
    return None if any(not p or "..." in p or "=" in p or "(" in p for p in parts) else parts


def _orders_by_class(classes: list[str]) -> list[tuple[str, list[int]]]:
    """Reorders that move parameters only across the other register file (each file keeps its own order,
    so the callee's registers stay the same): each adjacent int/float pair swapped, floats first, ints first."""
    n = len(classes)
    if classes.count("I") > 8 or classes.count("F") > 8 or "I" not in classes or "F" not in classes:
        return []
    out = []
    for i in range(n - 1):
        if classes[i] != classes[i + 1]:
            order = list(range(n))
            order[i], order[i + 1] = order[i + 1], order[i]
            out.append((f"parameters {i + 1} and {i + 2} swapped", order))
    for first, name in (("F", "floats first"), ("I", "ints first")):
        order = [i for i in range(n) if classes[i] == first] + [i for i in range(n) if classes[i] != first]
        if order != list(range(n)):
            out.append((name, order))
    seen, uniq = set(), []
    for label, order in out:
        if tuple(order) not in seen:
            seen.add(tuple(order))
            uniq.append((label, order))
    return uniq


def _call_edit(site: Site, call: Expr, order: list[int]) -> tuple[int, int, str] | None:
    args = call.kids[1:]
    if len(args) != len(order):
        return None
    moved = [k for k, j in enumerate(order) if k != j]
    if not all(pure(args[k]) for k in moved):
        return None                            # the arguments' evaluation order would change
    return (args[0].start, args[-1].end, ", ".join(site.text(args[j]) for j in order))


def _extern_c(src: str, at: int) -> bool:
    """`at` lies in an `extern "C" { ... }` block or on an `extern "C"` declaration line."""
    line = src.rfind("\n", 0, at) + 1
    if re.match(r'\s*extern\s+"C"\s+[^{]', src[line:at + 1]):
        return True
    for m in re.finditer(r'extern\s+"C"\s*\{', src[:at]):
        depth = 0
        for ch in src[m.end() - 1:at]:
            depth += (ch == "{") - (ch == "}")
        if depth > 0:
            return True
    return False


def _callee_decls(site: Site, name: str) -> list[tuple[int, int]] | None:
    """The (start, end) of the parameter list of every declaration of `name` outside the function: a free
    function (prototype or definition) or a function pointer (`(*name)(...)`: a variable, member or typedef).
    None when `name` is used anywhere else outside the function, or when the change would rename a C++ symbol."""
    body = (site.body.start, site.body.end)
    decls, other = [], []
    pat = re.compile(rf"(\(\s*\*\s*{re.escape(name)}\s*\)|(?<![\w.>:]){re.escape(name)})\s*\(([^()]*)\)\s*(?=[;{{,)]|const\b)")
    for m in re.finditer(rf"(?<![\w]){re.escape(name)}\b", site.src):
        if body[0] <= m.start() < body[1]:
            continue
        other.append(m.start())
    for m in pat.finditer(site.src):
        if body[0] <= m.start() < body[1]:
            continue
        pointer = m[1].startswith("(")
        before = site.src[site.src.rfind("\n", 0, m.start()) + 1:m.start()]
        if not pointer:
            if not re.search(r"[\w\*&]\s*$", before) or re.search(r"\b(return|else|new|delete)\s*$", before) \
                    or re.search(r"[=(,]", before):
                continue                       # a call or an expression, not a declaration
            if site.cplusplus and not _extern_c(site.src, m.start()):
                return None                    # a C++ function: the mangled name has the parameter types
        decls.append((m.start(2), m.end(2)))
        if pointer:
            other = [o for o in other if not m.start() <= o < m.end()]
        else:
            other = [o for o in other if o != m.start(1)]
    return decls if decls and not other else None


_CAST_CALL = re.compile(r"\(\s*\(\s*[\w\s\*&]+\(\s*\*\s*\)\s*\(([^()]*)\)\s*\)\s*[\w\.\->\[\]\s]+\)\s*\(([^()]*)\)")
_SIMPLE_ARG = re.compile(r"[\w\s\.\[\]\*&+-]*(->[\w\s\.\[\]]*)*")


def r_param_order(site: Site):
    # a call through a cast to a function pointer type written out: `((R (*)(A, B))e)(args)` (text level: the
    # parser keeps such a statement whole), plain arguments only
    for m in _CAST_CALL.finditer(site.src, site.body.start, site.body.end):
        params, args = _split_params(m[1]), _split_params(m[2], angles=False)
        if not params or args is None or len(args) != len(params):
            continue
        if any("++" in a or "--" in a or not _SIMPLE_ARG.fullmatch(a) for a in args):
            continue
        classes = [_reg_class(p) for p in params]
        if None in classes:
            continue
        lo, hi = site.line(m.start()), site.line(m.end())
        if site.focus is not None and not any(lo <= ln <= hi for ln in site.focus):
            continue
        for label, order in _orders_by_class(classes):
            yield (f"cast call {_norm(m[0])[:32]}: {label}",
                   [(m.start(1), m.end(1), ", ".join(params[j] for j in order)),
                    (m.start(2), m.end(2), ", ".join(args[j] for j in order))])
    # a callee declared in this file whose calls are all in this function: a function, a function pointer
    # (variable or member), or a function pointer typedef every call casts to (`((Fn)e)(args)`)
    calls: dict[str, list[Expr]] = {}
    for e in exprs_of(site, near=False):
        if e.kind != "call":
            continue
        callee = e.kids[0]
        while callee.kind == "paren":
            callee = callee.kids[0]
        if callee.kind in ("name", "member"):
            calls.setdefault(callee.name, []).append(e)
        elif callee.kind == "cast" and callee.type_span is not None:
            typ = _norm(site.src[callee.type_span[0]:callee.type_span[1]])
            if re.fullmatch(r"[A-Za-z_]\w*", typ):
                calls.setdefault(typ, []).append(e)
    for name, group in calls.items():
        if not any(site.near(c) for c in group):
            continue
        decls = _callee_decls(site, name)
        if not decls:
            continue
        lists = [_split_params(site.src[a:b]) for a, b in decls]
        if any(p is None for p in lists) or len({tuple(_reg_class(x) for x in p) for p in lists}) != 1:
            continue
        classes = [_reg_class(x) for x in lists[0]]
        if None in classes:
            continue
        for label, order in _orders_by_class(classes):
            edits = [(a, b, ", ".join(p[j] for j in order)) for (a, b), p in zip(decls, lists)]
            for c in group:
                call = _call_edit(site, c, order)
                if call is None:
                    break
                edits.append(call)
            else:
                yield f"{name}({', '.join(classes)}): {label}, {len(group)} call(s)", edits


# ---- hoist-decl ------------------------------------------------------------------------------------

def r_hoist_decl(site: Site):
    """A block-scoped local declared at function scope (C style) with its assignment in place; and back."""
    params = _params(site)
    if params is None or not site.body.kids:
        return
    counts = _decl_counts(site)
    top = site.body
    lead = 0
    while lead < len(top.kids) and top.kids[lead].kind == "decl":
        lead += 1
    places = [(top.kids[0].start, "at the top of the function")]
    if 0 < lead < len(top.kids):
        places.append((top.kids[lead].start, "after the function's declarations"))
    nested = []
    for s in cbody.statements(site.body):
        if s.kind != "decl" or not _scalar_decl(site, s) or not site.in_block(s):
            continue
        block, i = site.parents[id(s)]
        if block is top:
            continue
        d = s.decl.declarators[0]
        if d.name in params or counts.get(d.name) != 1 or d.init_kind not in ("", "="):
            continue
        if any(not block.start <= at < block.end for at in _ids(site, site.body.start, site.body.end, d.name)):
            continue                           # the name means another variable outside the block
        typ = _norm(site.src[s.decl.type_start:d.name_start])
        sep = "" if typ.endswith("*") else " "
        keep = f"{d.name} = {site.text(d.init)};" if d.init is not None else ""
        drop = (s.start, s.end if keep else _next_start(block, i), keep)
        nested.append((s, f"{typ}{sep}{d.name};", drop))
    for s, decl, drop in nested:
        if not site.near(s):
            continue
        for at, where in places:
            ind = cbody.indent_at(site.src, at)
            yield f"{s.decl.declarators[0].name} declared {where}", [(at, at, f"{decl}\n{ind}"), drop]
    if len(nested) > 1 and any(site.near(s) for s, _, _ in nested):
        at = places[-1][0]
        ind = cbody.indent_at(site.src, at)
        yield (f"all {len(nested)} block locals declared at function scope (C style)",
               [(at, at, "".join(f"{d}\n{ind}" for _, d, _ in nested))] + [x for _, _, x in nested])
    # back: a function-scope local whose uses all sit in one nested block that assigns it first
    for i, s in enumerate(top.kids[:lead]):
        if not _scalar_decl(site, s) or s.decl.declarators[0].init is not None:
            continue
        name = s.decl.declarators[0].name
        if name in params or counts.get(name) != 1 or _addressed(site, name):
            continue
        uses = _ids(site, s.end, site.body.end, name)
        if not uses:
            continue
        inner = None
        for b in cbody.statements(site.body):
            if b.kind == "block" and b is not top and all(b.start <= at < b.end for at in uses):
                inner = b                      # innermost last
        if inner is None or not inner.kids:
            continue
        first = next((k for k in inner.kids if any(k.start <= at < k.end for at in uses)), None)
        if first is None or first.kind != "expr" or first.expr is None or first.expr.kind != "assign" \
                or first.expr.op != "=" or first.expr.kids[0].kind != "name" or first.expr.kids[0].name != name \
                or name in cbody.names(first.expr.kids[1]) or not site.in_block(first) or not site.near(first):
            continue
        if not site.cplusplus and any(k.kind != "decl" for k in inner.kids[:inner.kids.index(first)]):
            continue                           # C: declarations stay at the top of the block
        typ = _norm(site.src[s.decl.type_start:s.decl.declarators[0].name_start])
        sep = "" if typ.endswith("*") else " "
        yield (f"{name} declared where it is first assigned",
               [(s.start, _next_start(top, i), ""), (first.start, first.start, f"{typ}{sep}")])


RULES: list[Rule] = [
    Rule("copy-modify", "A constant coloured after the load it scales; an early value the target keeps in its own register",
         "`T x = e; x op= k;` for `T x = e op k;` (or a copy of the sub-expression in a new local)", ("regs", "order"), r_copy_modify),
    Rule("ternary-into-if", "A threshold in a saved or volatile register that the target keeps as a temporary",
         "`if (d < (c ? B : A))` for `v = A; if (c) v = B; if (d < v)`", ("regs", "branch", "count"), r_ternary_into_if),
    Rule("decl-list", "Locals coloured in another order than they are loaded",
         "`T a, b, c;` in the colour order, then the assignments in the load order", ("regs", "order"), r_decl_list),
    Rule("expr-not-local", "A value in a callee-saved register that the target keeps in a volatile one",
         "the local written out at its one or two uses (`a - (a / n) * n` as `a % n`)", ("regs", "count"), r_expr_not_local),
    Rule("hoist-counter", "A loop counter coloured before the loop's strength-reduced offset (or after it)",
         "one function-scope `T i;` for the loops, or the counter declared in each `for`", ("regs",), r_hoist_counter),
    Rule("inline-unwrap", "A helper's values numbered as inline objects (coloured in another round)",
         "the helper's body written out at the call", ("regs", "order", "count"), r_inline_unwrap),
    Rule("inline-wrap", "A flag the target colours as an inline's local",
         "`T v = Helper(args);` for `T v = K; if (c) v = K2;`", ("regs", "zero"), r_inline_wrap),
    Rule("decl-slot-order", "Stack slots of two class locals swapped, or a copy the target keeps below the named locals",
         "`T b; T a;` then the fills in place, or `f(&T(e))` for a named local used once as a call argument",
         ("regs", "order", "stack"), r_decl_slot_order),
    Rule("inline-depth", "Two inline values in each other's registers that no creation order fixes (`regs --reach`)",
         "a call's argument named inside a copy of the helper, an existing setter called for its body, or a helper "
         "the inline calls written as its expression", ("regs", "order"), r_inline_depth),
    Rule("readback-global", "Address temporaries coloured before the row's values; a load from a global just stored",
         "`h.x = (g.x + k) / 2` after `g.x = a;` instead of `(a + k) / 2`", ("regs", "count", "order"), r_readback_global),
    Rule("cast-mask", "Same instructions locally (rlwinm/clrlwi), but loads or argument setup scheduled in another order",
         "`(unsigned char)x` for `x & 0xFF` or back (also unsigned short / 0xFFFF); for int operands they are one value",
         ("order", "regs"), r_cast_mask),
    Rule("param-order", "An integer argument (`li`/`mr`/`lwz`) set after a float argument's code, or before it",
         "the callee's int and float parameters in the other order (declaration and every call; each register file "
         "keeps its order, so the callee's code is the same)", ("order",), r_param_order),
    Rule("hoist-decl", "A block's local coloured or copied as if declared at function scope (or the other way)",
         "C style: `T x;` at the top of the function and `x = e;` in the block, or the declaration moved back to "
         "where the value is first assigned", ("regs", "order"), r_hoist_decl),
    Rule("decl-layout", "Locals reachable in the target's colour order (`regs --reach`) behind a list or initialised declaration",
         "one block's scalar and pointer locals declared in another order, lists split, initializers kept in place "
         "(declorder.py; `regs --write`)", ("regs", "order"), lambda site: _decl_order(site)),
    Rule("tier-shape", "A local and a compiler temporary coloured in the other order (`regs --reach`: cross-tier rule)",
         "a helper written out (early returns as assignments) or folded back into a call, a result local returned at "
         "once or gathered, an address named once, a local written out at up to 6 uses (tiermoves.py)",
         ("regs", "order"), lambda site: _tier_shape(site)),
]


def _tier_shape(site):
    from .tiermoves import r_tier_shape
    return r_tier_shape(site)


def _decl_order(site):
    from .declorder import r_decl_order
    return r_decl_order(site)
