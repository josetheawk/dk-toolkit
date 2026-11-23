"""Shape moves for cross-tier register rules (`regs --write --shape`, `close --moves directed`/`mix`).

The allocator colours compiler temporaries (newest first), then named locals (declaration order), then
parameters (playbook gamecube-mwcc.md "Register allocation"). A rule "colour local L before temporary T"
(or the reverse) therefore has no declaration-order answer: one of the two values must change tier, which
is a change of shape. Each move here keeps the function's meaning and moves values between the tiers:

- inline-expand: a call `x = H(args);`, `T x = H(args);`, `return H(args);` or `H(args);` of a `static inline`
  helper (this file or a header it includes) written out in place, inside a block: the helper's locals become
  declared locals, its parameters declared locals or the plain arguments themselves. Early returns become
  assignments: the last statement, guard clauses (`if (c) return a; rest` -> `if (c) x = a; else rest`) and a
  search loop (`for (...) if (c) return e; return z;` -> `x = z; for (...) if (c) { x = e; break; }`).
- inline-fold: the reverse: an expression that is a one-`return` helper's body with its parameters filled in
  written as a call of that helper (its values become the inline's front-end temporaries).
- early-return: a result local `T r = K; ... r = e; ... return r;` whose every assignment falls straight to the
  final return written as `return e;` (the local goes); and back: tail `return e;` statements gathered in one
  result local.
- name-repeat: an address computed twice or more (`&p->m`, `(char*)p + k`, no load on the way) named once in a
  local declared before its first use (a CSE temporary becomes a named local).
- local-out: a local with a pure initializer written out at up to 6 uses (`expr-not-local` widened: the local
  becomes a temporary).

Nothing here compiles: the caller (close, regs --write) compiles and judges every candidate.
"""

from __future__ import annotations

import re
from pathlib import Path

from ...core import cbody
from ...core.cbody import Expr, Stmt
from .rewrites import Rule, Site, pure

LOOPS = ("for", "while", "do")
SIMPLE = re.compile(r"[A-Za-z_]\w*|-?(?:0x[0-9A-Fa-f]+|\d+\.?\d*(?:[eE][-+]?\d+)?)[fFuUlL]*")


# ---- helpers visible to the function -------------------------------------------------------------

class Helper:
    def __init__(self, src: str, span: cbody.FunctionSpan, params: list, ret: str, body: Stmt):
        self.src, self.span, self.params, self.ret, self.body = src, span, params, ret, body
        self.name = span.name


def _scan_helpers(src: str, stop: int | None = None) -> dict[str, Helper]:
    from .inlinehelper import parameters
    out: dict[str, Helper] = {}
    types = cbody.type_names(src)
    for f in cbody.functions(src):
        if stop is not None and f.open >= stop:
            break
        head = src[f.head_start:f.open]
        words = head.split()
        if "inline" not in words or "template" in head or "::" in f.name or not re.fullmatch(r"[A-Za-z_]\w*", f.name):
            continue
        m = re.search(rf"\b{re.escape(f.name)}\s*\(", head)
        params = parameters(src, f)
        if m is None or params is None:
            continue
        ret = " ".join(w for w in head[:m.start()].split() if w not in ("static", "inline", "extern", '"C"'))
        if not ret:
            continue
        try:
            body = cbody.parse_body(src, f.open, types)
        except cbody.ParseError:
            continue
        out[f.name] = Helper(src, f, params, ret, body)
    return out


_HEADER_CACHE: dict[tuple[str, float], dict[str, Helper]] = {}


def header_helpers(paths: list[Path]) -> dict[str, Helper]:
    """`static inline` free functions of the given headers (cached by path and mtime)."""
    out: dict[str, Helper] = {}
    for p in paths:
        try:
            key = (str(p), p.stat().st_mtime)
        except OSError:
            continue
        if key not in _HEADER_CACHE:
            try:
                text = p.read_text(errors="replace")
            except OSError:
                continue
            _HEADER_CACHE[key] = _scan_helpers(text) if "inline" in text else {}
        for k, v in _HEADER_CACHE[key].items():
            out.setdefault(k, v)
    return out


def helpers(site: Site) -> dict[str, Helper]:
    """This file's inline helpers defined before the function, then the headers' (site.header_paths)."""
    cached = getattr(site, "_tier_helpers", None)
    if cached is not None:
        return cached
    out = _scan_helpers(site.src, site.body.start)
    for k, v in header_helpers(list(getattr(site, "header_paths", None) or [])).items():
        out.setdefault(k, v)
    site._tier_helpers = out
    return out


# ---- small utilities -------------------------------------------------------------------------------

def _free_ids(src: str, lo: int, hi: int) -> list[cbody.Tok]:
    toks = cbody.tokens(src, lo, hi)
    return [t for k, t in enumerate(toks) if t.kind == "id" and not (k and toks[k - 1].text in (".", "->", "::"))]


def _subst(src: str, lo: int, hi: int, value: dict[str, str]) -> str:
    edits = [(t.start - lo, t.end - lo, value[t.text]) for t in _free_ids(src, lo, hi) if t.text in value]
    return cbody.apply_edits(src[lo:hi], edits)


def _reindent(text: str, ind: str) -> str:
    lines = text.strip("\n").split("\n")
    base = min((len(ln) - len(ln.lstrip()) for ln in lines[1:] if ln.strip()), default=0)
    out = [ind + lines[0].strip()] + [(ind + ln[base:]) if ln.strip() else "" for ln in lines[1:]]
    return "\n".join(out)


def _declared(body: Stmt) -> set[str]:
    out = set()
    for s in cbody.statements(body):
        for d in (s.decl.declarators if s.decl is not None else []):
            out.add(d.name)
        if s.kind == "for" and s.init is not None and s.init.decl is not None:
            out |= {d.name for d in s.init.decl.declarators}
    return out


def _writes(body: Stmt) -> set[str]:
    out = set()
    for s in cbody.statements(body):
        for top in cbody.statement_exprs(s):
            for x in cbody.expressions(top):
                if (x.kind in ("assign", "postfix") or (x.kind == "unary" and x.op in ("++", "--", "&"))) \
                        and x.kids and x.kids[0].kind == "name":
                    out.add(x.kids[0].name)
    return out


def _simple(e: Expr) -> bool:
    if e.kind in ("name", "num", "chr"):
        return True
    if e.kind == "unary" and e.op == "&":
        k = e.kids[0]
        while k.kind in ("member", "index") and (k.kind == "member" or k.kids[1].kind == "num"):
            if k.kind == "member" and k.op == "->":
                return k.kids[0].kind == "name"
            k = k.kids[0]
        return k.kind == "name"
    return False


def _param_head(v) -> str | None:
    """`T name` of a parameter declaration usable as a local's (no arrays, no function pointers)."""
    d = v.decl.strip()
    if "(" in d or "[" in d or "..." in d:
        return None
    return d


def _ret_paths(body: Stmt) -> list[Stmt]:
    return [s for s in cbody.statements(body) if s.kind == "return"]


def _parents(body: Stmt) -> dict[int, tuple[Stmt, int]]:
    return cbody.parents(body)


# ---- inline-expand -----------------------------------------------------------------------------------

def _translate(h: Helper, target: str | None) -> str | None:
    """The helper's block text with its returns turned into `target = e;` (None: returns kept). None when a
    return sits where no structured rewrite reaches it."""
    src, body = h.src, h.body
    rets = _ret_paths(body)
    if target is None:
        return src[body.start:body.end]
    if not rets:
        return src[body.start:body.end] if h.ret == "void" else None
    par = _parents(body)
    kids = body.kids
    edits: list[tuple[int, int, str]] = []

    def in_loop_or_switch(s: Stmt) -> Stmt | None:
        x = s
        while id(x) in par:
            x = par[id(x)][0]
            if x.kind in LOOPS + ("switch",):
                return x
        return None

    def assign(r: Stmt) -> str:
        return f"{target} = {src[r.expr.start:r.expr.end]};"

    last = kids[-1] if kids else None
    if last is None or last.kind != "return" or last.expr is None:
        return None
    loops = {id(lp): lp for r in rets if (lp := in_loop_or_switch(r)) is not None}
    if loops:
        if len(loops) != 1:
            return None
        lp = next(iter(loops.values()))
        if lp.kind == "switch" or par.get(id(lp), (None,))[0] is not body:
            return None
        k = par[id(lp)][1]
        if k != len(kids) - 2 or not pure(last.expr) or any(n in _writes(body) for n in cbody.names(last.expr)):
            return None
        for r in rets:
            if r is last:
                continue
            if in_loop_or_switch(r) is not lp or r.expr is None:
                return None
            x = r                                           # no other loop between the return and lp
            while id(x) in par and par[id(x)][0] is not lp:
                x = par[id(x)][0]
                if x.kind in LOOPS + ("switch",):
                    return None
            ind_r = cbody.indent_at(src, r.start)
            bare = par.get(id(r), (None,))[0] is not None and par[id(r)][0].kind == "block"
            edits.append((r.start - body.start, r.end - body.start,
                          f"{assign(r)}\n{ind_r}break;" if bare else "{ " + assign(r) + " break; }"))
        pre = f"{assign(last)}\n"
        text = src[body.start:last.start]
        text = cbody.apply_edits(text, edits)
        at = lp.start - body.start
        ind = cbody.indent_at(src, lp.start)
        return text[:at] + pre + ind + text[at:].rstrip() + "\n}"
    # no loop: guard clauses at top level, tail returns elsewhere
    out = _guard_chain(src, body, kids, target, par)
    return out


def _tail(s: Stmt, par) -> bool:
    """s is the last statement of its block, up through if/else and blocks to the top."""
    x = s
    while id(x) in par:
        p, i = par[id(x)]
        if p.kind == "block":
            if i != len(p.kids) - 1:
                return False
        elif p.kind != "if":
            return False
        x = p
    return True


def _guard_chain(src: str, body: Stmt, kids: list[Stmt], target: str, par) -> str | None:
    """`{ a; if (c) { ...; return e1; } b; return e2; }` -> `{ a; if (c) { ...; x = e1; } else { b; x = e2; } }`."""
    def conv(lo: int, items: list[Stmt], depth: int) -> str | None:
        parts: list[str] = []
        for j, s in enumerate(items):
            inner = [r for r in cbody.statements(s) if r.kind == "return"]
            if not inner:
                parts.append(src[s.start:s.end])
                continue
            if s.kind == "return":
                if j != len(items) - 1 or s.expr is None:
                    return None
                parts.append(f"{target} = {src[s.expr.start:s.expr.end]};")
                continue
            if s.kind != "if" or len(s.kids) != 1:
                return None
            then = s.kids[0]
            stmts = then.kids if then.kind == "block" else [then]
            if not stmts or stmts[-1].kind != "return" or stmts[-1].expr is None \
                    or any(r.kind == "return" for x in stmts[:-1] for r in cbody.statements(x)):
                return None
            r = stmts[-1]
            head = src[s.start:then.start]
            pre = "".join(src[x.start:x.end] + "\n" for x in stmts[:-1])
            rest = conv(lo, items[j + 1:], depth + 1)
            if rest is None or not items[j + 1:]:
                return None
            parts.append(f"{head}{{\n{pre}{target} = {src[r.expr.start:r.expr.end]};\n}} else {{\n{rest}\n}}")
            return "\n".join(parts)
        return "\n".join(parts)
    got = conv(body.start, kids, 0)
    if got is None:
        return None
    return "{\n" + _indent_block(got) + "\n}"


def _indent_block(text: str) -> str:
    out, depth = [], 1
    for ln in text.split("\n"):
        s = ln.strip()
        if not s:
            continue
        if s.startswith("}"):
            depth -= 1
        out.append("    " * depth + s)
        depth += s.count("{") - s.count("}") + (1 if s.startswith("}") else 0)
    return "\n".join(out)


def _expansion(site: Site, h: Helper, args: list[Expr], target: str | None, mode: str) -> str | None:
    """The block that replaces one call: parameters declared (mode "locals") or written as their plain
    arguments (mode "subst": declared only when an argument is not plain)."""
    if len(args) != len(h.params):
        return None
    hsrc, body = h.src, h.body
    if any(s.kind in ("label", "goto") for s in cbody.statements(body)):
        return None
    inner = _declared(body)
    pnames = {v.name for v in h.params}
    if inner & pnames:
        return None
    arg_ids = {t.text for a in args for t in _free_ids(site.src, a.start, a.end)}
    same = {v.name for a, v in zip(args, h.params) if a.kind == "name" and a.name == v.name and v.name not in _writes(body)}
    if ((inner | pnames) & arg_ids) - same:
        return None                                         # an argument would be captured by a helper name
    own = _own_names(site)
    free = {t.text for t in _free_ids(hsrc, body.start, body.end)}
    if (free - pnames - inner) & own:
        return None                                         # a caller's local would capture a helper's global
    if target is not None and target in (inner | pnames | free):
        return None
    if any(not pure(a) for a in args) and mode == "subst":
        mode = "locals"
    written = _writes(body)
    value: dict[str, str] = {}
    decls: list[str] = []
    for v, a in zip(h.params, args):
        text = site.text(a)
        if mode == "subst" and _simple(a) and v.name not in written and "&" not in v.decl[:v.name_at]:
            value[v.name] = f"({text})" if a.kind == "unary" else text
            continue
        head = _param_head(v)
        if head is None:
            return None
        if v.name == text:
            continue                                        # same name, same value: nothing to declare
        decls.append(f"{head} = {text};")
    block = _translate(h, target)
    if block is None:
        return None
    lo = body.start
    # substitute in the translated text: re-tokenise it (it is helper text with assignments added)
    toks = cbody.tokens(block)
    edits = [(t.start, t.end, value[t.text]) for k, t in enumerate(toks)
             if t.kind == "id" and t.text in value and not (k and toks[k - 1].text in (".", "->", "::"))]
    block = cbody.apply_edits(block, edits)
    if decls:
        inside = block[block.index("{") + 1:]
        block = "{\n" + "\n".join(decls) + "\n" + inside
    return block


def _own_names(site: Site) -> set[str]:
    """The function's own locals and parameters."""
    from .sourcemoves import _params
    from .loopmoves import _decl_counts
    return set(_decl_counts(site)) | (_params(site) or set())


def _format(block: str, ind: str) -> str:
    """Re-indent a block built from pieces of two files."""
    lines = [ln.strip() for ln in block.split("\n") if ln.strip()]
    out, depth = [], 0
    for s in lines:
        lead = s.startswith("}")
        if lead:
            depth -= 1
        out.append(("    " * depth + s) if out else s)
        opens = s.count("{") - s.count("}") + (1 if lead else 0)
        depth += opens
    return ("\n" + ind).join(out)


def r_inline_expand(site: Site):
    hs = helpers(site)
    if not hs:
        return
    for s in cbody.statements(site.body):
        if s.kind not in ("expr", "decl", "return", "if") or not site.in_block(s) or not site.near(s):
            continue
        call, target, decl_head = None, None, None
        if s.kind == "return" and s.expr is not None and s.expr.kind == "call":
            call = s.expr
        elif s.kind == "expr" and s.expr is not None:
            e = s.expr
            if e.kind == "call":
                call = e
            elif e.kind == "assign" and e.op == "=" and e.kids[0].kind == "name" and e.kids[1].kind == "call":
                call, target = e.kids[1], e.kids[0].name
        elif s.kind == "decl" and s.decl is not None and len(s.decl.declarators) == 1:
            d = s.decl.declarators[0]
            if d.init is not None and d.init_kind == "=" and d.init.kind == "call" and not d.array:
                call, target = d.init, d.name
                if not site.cplusplus:
                    block, i = site.parents[id(s)]
                    if any(k.kind == "decl" for k in block.kids[i + 1:]):
                        continue
                decl_head = site.src[s.decl.type_start:d.name_end]
        if call is None and site.cplusplus:
            yield from _embedded(site, s, hs)
            continue
        if call is None or call.kids[0].kind != "name" or call.kids[0].name not in hs:
            continue
        h = hs[call.kids[0].name]
        if s.kind == "expr" and target is None and h.ret != "void" and _ret_paths(h.body):
            continue
        if s.kind == "return" and h.ret == "void":
            continue
        ind = cbody.indent_at(site.src, s.start)
        for mode in ("subst", "locals"):
            block = _expansion(site, h, call.kids[1:], target if s.kind != "return" else None, mode)
            if block is None:
                continue
            text = _format(block, ind)
            if decl_head is not None:
                text = f"{decl_head};\n{ind}{text}"
            yield f"{h.name}(...) written out in place ({'plain arguments' if mode == 'subst' else 'parameters as locals'})", \
                [(s.start, s.end, text)]


def _embedded(site: Site, s: Stmt, hs: dict[str, Helper]):
    """A helper call inside a larger expression (`if (H(a))`, `x = H(a) + 1`) evaluated first in its statement:
    its value in a new local written out just before, the statement reading the local."""
    tops = [s.expr] if s.kind in ("if", "expr", "return") and s.expr is not None else \
        [d.init for d in s.decl.declarators if d.init is not None] if s.kind == "decl" and s.decl is not None else []
    for top in tops[:1]:
        nodes = list(cbody.expressions(top))
        for e in sorted(nodes, key=lambda x: x.start):
            if e.kind != "call" or e is top and s.kind != "if":
                continue
            if e.kids[0].kind != "name" or e.kids[0].name not in hs:
                break                                   # the first call is not a helper's: nothing moves ahead of it
            h = hs[e.kids[0].name]
            if h.ret == "void" or "&" in h.ret:
                break
            before = [x for x in nodes if x.start < e.start and not (x.start <= e.start and e.end <= x.end)
                      and (x.kind in ("call", "assign", "postfix") or (x.kind == "unary" and x.op in ("++", "--")))]
            if before:
                break
            name = h.name[0].lower() + h.name[1:] + "Result"
            if name in site.taken:
                break
            ind = cbody.indent_at(site.src, s.start)
            for mode in ("subst", "locals"):
                block = _expansion(site, h, e.kids[1:], name, mode)
                if block is None:
                    continue
                text = f"{h.ret} {name};\n{ind}{_format(block, ind)}\n{ind}"
                yield (f"{h.name}(...) written out before its statement ({'plain arguments' if mode == 'subst' else 'parameters as locals'})",
                       [(s.start, s.start, text), (e.start, e.end, name)])
            break


# ---- inline-fold -------------------------------------------------------------------------------------

def _strip(e: Expr) -> Expr:
    while e.kind == "paren" and e.kids:
        e = e.kids[0]
    return e


def _match(p: Expr, psrc: str, e: Expr, esrc: str, params: set[str], bind: dict[str, Expr]) -> bool:
    p, e = _strip(p), _strip(e)
    if p.kind == "name" and p.name in params:
        old = bind.get(p.name)
        if old is None:
            bind[p.name] = e
            return True
        return " ".join(esrc[old.start:old.end].split()) == " ".join(esrc[e.start:e.end].split()) and pure(e)
    if p.kind != e.kind or p.op != e.op or len(p.kids) != len(e.kids):
        return False
    if p.kind in ("name", "member") and p.name != e.name:
        return False
    if p.kind in ("num", "str", "chr") and psrc[p.start:p.end] != esrc[e.start:e.end]:
        return False
    if p.kind in ("cast", "sizeof") and p.type_span is not None:
        if e.type_span is None or " ".join(psrc[slice(*p.type_span)].split()) != " ".join(esrc[slice(*e.type_span)].split()):
            return False
    return all(_match(a, psrc, b, esrc, params, bind) for a, b in zip(p.kids, e.kids))


def r_inline_fold(site: Site):
    hs = helpers(site)
    one = {}
    for name, h in hs.items():
        k = h.body.kids
        if len(k) == 1 and k[0].kind == "return" and k[0].expr is not None and h.params and h.ret != "void":
            body_e = _strip(k[0].expr)
            if body_e.kind not in ("name", "num"):
                one[name] = (h, k[0].expr)
    if not one:
        return
    mine = span_name(site)
    for s in cbody.statements(site.body):
        if s.kind == "block" or not site.near(s):
            continue
        for top in cbody.statement_exprs(s):
            lvals = {id(x.kids[0]) for x in cbody.expressions(top)
                     if (x.kind in ("assign", "postfix") or (x.kind == "unary" and x.op in ("++", "--", "&"))) and x.kids}
            for e in cbody.expressions(top):
                if e.kind in ("name", "num", "paren") or id(e) in lvals:
                    continue
                for name, (h, pe) in one.items():
                    if name == mine:
                        continue
                    bind: dict[str, Expr] = {}
                    pset = {v.name for v in h.params}
                    if not _match(pe, h.src, e, site.src, pset, bind) or set(bind) != pset:
                        continue
                    args, guards = [], []
                    for v in h.params:
                        a = bind[v.name]
                        args.append(site.text(a))
                        head = _param_head(v)
                        typ = head[:v.name_at].strip() if head else None
                        if typ and "&" not in typ and site.guards:      # the argument has the parameter's type
                            from .sourcemoves import guard
                            guards.append(guard(site.text(a), typ))
                    lead = [(s.start, s.start, "".join(f"{g}\n{cbody.indent_at(site.src, s.start)}" for g in guards))] \
                        if guards and site.in_block(s) else []
                    yield f"{site.text(e)[:40]} written as {name}(...)", lead + [(e.start, e.end, f"{name}({', '.join(args)})")]


def span_name(site: Site) -> str | None:
    from .inlinehelper import span_of
    sp = span_of(site)
    return sp.name if sp is not None else None


# ---- early-return ------------------------------------------------------------------------------------

def _top_follow(site: Site, s: Stmt, final: Stmt) -> bool:
    """s falls straight to `final` (the top-level statement after s's top ancestor), through if/else and
    blocks only."""
    x = s
    while True:
        p = site.parents.get(id(x))
        if p is None:
            return False
        blk, i = p
        if blk is site.body:
            return i + 1 < len(blk.kids) and blk.kids[i + 1] is final
        if blk.kind == "block":
            if i != len(blk.kids) - 1:
                return False
        elif blk.kind != "if":
            return False
        x = blk


def _forward_return(site: Site, kids: list[Stmt], final: Stmt, r: str):
    decl = next((k for k in kids if k.kind == "decl" and k.decl is not None and len(k.decl.declarators) == 1
                 and k.decl.declarators[0].name == r), None)
    if decl is None:
        return
    d = decl.decl.declarators[0]
    if d.init is None or d.init_kind != "=" or _strip(d.init).kind not in ("num", "chr") or d.ptr or d.array:
        return
    assigns = []
    for s in cbody.statements(site.body):
        if s is decl or s is final or s.kind == "block":
            continue
        uses = [x for top in cbody.statement_exprs(s) for x in cbody.expressions(top) if x.kind == "name" and x.name == r]
        if not uses:
            continue
        is_asg = (s.kind == "expr" and s.expr is not None and s.expr.kind == "assign" and s.expr.op == "="
                  and s.expr.kids[0].kind == "name" and s.expr.kids[0].name == r)
        if not is_asg or len(uses) != 1 or not _top_follow(site, s, final):
            return
        assigns.append(s)
    if not assigns:
        return
    blk, i = site.parents[id(decl)]
    nxt = blk.kids[i + 1].start if i + 1 < len(blk.kids) else decl.end
    edits = [(decl.start, nxt, ""), (final.expr.start, final.expr.end, site.text(d.init))]
    edits += [(a.start, a.end, f"return {site.text(a.expr.kids[1])};") for a in assigns]
    yield f"{r}: each assignment returned at once", edits


def r_early_return(site: Site):
    kids = site.body.kids
    if len(kids) < 2 or kids[-1].kind != "return" or kids[-1].expr is None:
        return
    final = kids[-1]
    fe = _strip(final.expr)
    # forward: `T r = K; ... r = e; ... return r;`
    if fe.kind == "name":
        yield from _forward_return(site, kids, final, fe.name)
    # backward: tail returns gathered in one local
    rets = [s for s in cbody.statements(site.body) if s.kind == "return" and s is not final]
    if rets and all(s.expr is not None and _top_follow(site, s, final) for s in rets) and fe.kind in ("num", "chr", "name"):
        from .inlinehelper import span_of
        sp = span_of(site)
        if sp is None:
            return
        head = site.src[sp.head_start:sp.open]
        m = re.search(r"([A-Za-z_][\w:<>]*\s*[*&]*)\s*(?:[A-Za-z_]\w*::)*(?:[A-Za-z_]\w*|operator\s*\S+)\s*\(", head)
        if m is None:
            return
        ret = " ".join(w for w in m.group(1).split() if w not in ("static", "inline", "extern"))
        if ret in ("void", "") or "&" in ret:
            return
        ret = re.sub(r'^.*"C"\s*', "", " ".join(head[:m.end(1)].split()))
        ret = " ".join(w for w in ret.split() if w not in ("static", "inline", "extern", "virtual"))
        name = "result"
        while name in site.taken:
            name += "_"
        ind = cbody.indent_at(site.src, kids[0].start)
        first = kids[0]
        if not site.cplusplus:
            first = next((k for k in kids if k.kind != "decl"), kids[0])
        edits = [(first.start, first.start, f"{ret} {name} = {site.text(final.expr)};\n{ind}"),
                 (final.expr.start, final.expr.end, name)]
        for s in rets:
            edits.append((s.start, s.end, f"{name} = {site.text(s.expr)};"))
        yield f"tail returns gathered in {name}", edits


# ---- name-repeat ---------------------------------------------------------------------------------------

def _address_only(e: Expr) -> bool:
    """An address or offset computed without a load: names, numbers, casts, + - *, and `&` of a member or
    constant element of a named pointer or object."""
    e = _strip(e)
    if e.kind in ("name", "num"):
        return True
    if e.kind == "cast":
        return _address_only(e.kids[0])
    if e.kind == "binary" and e.op in ("+", "-", "*", "<<"):
        return all(_address_only(k) for k in e.kids)
    if e.kind == "unary" and e.op == "&":
        k = _strip(e.kids[0])
        while k.kind in ("member", "index"):
            if k.kind == "index" and _strip(k.kids[1]).kind != "num":
                return False
            if k.kind == "member" and k.op == "->":
                return _address_only(k.kids[0]) and _strip(k.kids[0]).kind in ("name", "cast")
            k = _strip(k.kids[0])
        return k.kind == "name"
    return False


def _load_chain(e: Expr) -> bool:
    """A field or element read of a named pointer or object (`p->m`, `p->a.b`, `p->m[2]`, `a[i]`): CSE makes one
    temporary of it when nothing between may change it, and an exact result proves it did."""
    e = _strip(e)
    if e.kind == "member":
        return _load_chain(e.kids[0]) or _strip(e.kids[0]).kind in ("name", "cast") and _address_only(e.kids[0])
    if e.kind == "index":
        return _strip(e.kids[1]).kind in ("num", "name") and (_strip(e.kids[0]).kind == "name" or _load_chain(e.kids[0]))
    return False


def r_name_repeat(site: Site):
    groups: dict[str, list[tuple[Expr, Stmt]]] = {}
    lvalues: set[str] = set()
    for s in cbody.statements(site.body):
        if s.kind == "block":
            continue
        for top in cbody.statement_exprs(s):
            for x in cbody.expressions(top):
                if (x.kind in ("assign", "postfix") or (x.kind == "unary" and x.op in ("++", "--", "&"))) and x.kids:
                    lvalues.add(" ".join(site.text(x.kids[0]).split()))
            for e in cbody.expressions(top):
                if e.kind in ("name", "num", "paren") or not (_address_only(e) or _load_chain(e)):
                    continue
                x = _strip(e)
                if x.kind == "cast" and _strip(x.kids[0]).kind in ("name", "num"):
                    continue
                if x.kind == "unary" and _strip(x.kids[0]).kind == "name":
                    continue                    # `&local`: a frame address, not a temporary
                key = " ".join(site.text(e).split())
                groups.setdefault(key, []).append((e, s))
    for key, uses in groups.items():
        uniq = []
        for e, s in uses:                      # outermost occurrences only
            if not any(o is not e and o.start <= e.start and e.end <= o.end for o, _ in uses):
                uniq.append((e, s))
        if len(uniq) < 2 or key in lvalues or not any(site.near(e) for e, _ in uniq):
            continue
        e0, s0 = min(uniq, key=lambda u: u[0].start)
        names = set(cbody.names(e0))
        lo, hi = s0.start, max(e.end for e, _ in uniq)
        from .shaperules import _lhs_texts
        if any(re.fullmatch(r"[A-Za-z_]\w*", t) and t in names for t in _lhs_texts(site, lo, hi)):
            continue
        # the statement of the first use, in a block that encloses every use
        anchor = s0
        while True:
            p = site.parents.get(id(anchor))
            if p is None:
                break
            blk = p[0]
            if blk.kind == "block" and all(blk.start <= e.start and e.end <= blk.end for e, _ in uniq):
                break
            anchor = blk
        if site.parents.get(id(anchor)) is None or not site.in_block(anchor):
            continue
        if anchor.kind == "for" and anchor.init is not None and any(anchor.init.start <= e.start < anchor.init.end for e, _ in uniq):
            pass
        name = site.fresh("t")
        site.taken.discard(name)
        text = site.text(e0)
        decl = site.declare(anchor, f"__typeof__({text}) {name} = {text}" if site.cplusplus else f"__typeof__({text}) {name}")
        if decl is None or (not site.cplusplus):
            continue
        yield f"{key[:40]} named once as {name} ({len(uniq)} uses)", decl + [(e.start, e.end, name) for e, _ in uniq]


# ---- local-out -----------------------------------------------------------------------------------------

def r_local_out(site: Site):
    from .sourcemoves import r_expr_not_local
    for label, edits in r_expr_not_local(site, chain=False, max_uses=6):
        if re.search(r"at its [3-6] use", label):
            yield label, edits


GENS = {
    "inline-expand": r_inline_expand,
    "inline-fold": r_inline_fold,
    "early-return": r_early_return,
    "name-repeat": r_name_repeat,
    "local-out": r_local_out,
}


def r_tier_shape(site: Site):
    """Every tier move, dealt one per generator in turn."""
    lists = []
    for gen in GENS.values():
        try:
            lists.append(list(gen(site)))
        except (cbody.ParseError, ValueError, KeyError, IndexError, AttributeError, re.error):
            lists.append([])
    for k in range(max((len(x) for x in lists), default=0)):
        for x in lists:
            if k < len(x):
                yield x[k]


def candidates(site: Site, lines: set[int] | None = None) -> list[tuple[str, str, str]]:
    """(kind, label, new source) of every tier move, those touching `lines` (0-based) first."""
    out, seen = [], {site.src}
    focus = site.focus
    passes = ((lines, False), (None, True)) if lines else ((None, True),)
    try:
        for fl, _wide in passes:
            site.focus = fl
            for name, gen in GENS.items():
                try:
                    found = list(gen(site))
                except (cbody.ParseError, ValueError, KeyError, IndexError, AttributeError, re.error):
                    found = []
                for label, edits in found:
                    try:
                        new = cbody.apply_edits(site.src, edits)
                    except ValueError:
                        continue
                    if new not in seen:
                        seen.add(new)
                        out.append((f"tier:{name}", label, new))
    finally:
        site.focus = focus
    return out


RULE = Rule("tier-shape", "A local and a compiler temporary coloured in the other order (`regs --reach`: cross-tier rule)",
            "a helper written out or folded back into a call, a result local returned at once (or gathered), an address "
            "named once, or a local written out at its uses (tiermoves.py; `regs --write --shape`)",
            ("regs", "order"), r_tier_shape)
