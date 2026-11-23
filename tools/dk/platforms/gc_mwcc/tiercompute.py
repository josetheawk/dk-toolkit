"""Computed tier moves (`regs --write --computed`, `close --moves tier-compute`).

tiermoves.py tries every shape move near the rules' lines. This module reads the solver's flipped rules
(regdirect.Diagnosis: both values' kind, creating phase, inline expansion and role, line) and derives the few
rewrites that can flip exactly those rules (playbook gamecube-mwcc.md "Register allocation"). A rule "local L
before temporary T" has two answers: T becomes a caller local declared after L, or L becomes an inline's
object created before T. The first is computed here:

- lift-local: T is a local of an inline helper H of this file. The helper's local (and the helper locals its
  initializer reads) becomes a named local of the caller, declared before the call, with H's initializer and the
  call's arguments filled in, and H takes it as a parameter. The FONT_getkern fix: the kerning table is a
  named caller local passed to the helper, the helper's boundary was the wrong guess.
- name-arg: T is an argument object of an inline expansion: the call's computed argument becomes a named local.
- retype-proto: T is a CSE temporary on a statement that calls a guessed prototype of this file: each int-like
  parameter and the result take the other integer types (int, unsigned, long, unsigned long); an implicit
  int/unsigned conversion of a bare variable is a hidden temporary. All declarations of the callee change alike.
- reuse-param: a local first set from an expression that reads parameter P, with P dead afterwards, is P.
- dup-helper: an inline helper whose body is token-equal to a real function defined earlier in the unit is a call
  of that function.

Not computed: outlining a region into an inline (needs a human: the judge calls a pure wrapper a device).
Skipped when the solver's degree model says simplify defers values (a partition move cannot be predicted).
Nothing here compiles; the caller compiles every candidate and keeps only what close's final check accepts
(no hard-coded offsets, no type puns, no register-named locals, no inline asm: judge.py).
"""

from __future__ import annotations

import re

from ...core import cbody
from ...core.cbody import Stmt
from .rewrites import Site, needs_parens, pure
from . import tiermoves

INT_TYPES = ("int", "unsigned long", "unsigned int", "long", "unsigned")
NOT_CALLEES = {"if", "while", "for", "switch", "return", "sizeof", "catch", "new", "delete", "operator"}
SIMPLE_ARG = re.compile(r"[A-Za-z_]\w*")


# ---- what the rules name ---------------------------------------------------------------------------

class Targets:
    """Names the flipped rules point at, read once from the start source (later states keep the names)."""

    def __init__(self):
        self.helpers: dict[str, set[str]] = {}      # inline helper -> roles of its expansion objects in the rules
        self.callees: list[str] = []                # called names on the lines of the rules' values
        self.names: set[str] = set()                # locals and parameters the rules name
        self.deferred = False                       # the degree model says simplify defers values
        self.split = False                          # a rule names a propagation or lifetime-split temporary

    def __bool__(self):
        return bool(self.helpers or self.callees or self.names or self.split)


def _value_lines(v: dict) -> set[int]:
    o = v.get("origin") or {}
    return {n for n in (v.get("line"), o.get("line"), o.get("first_line")) if n}


def targets(src: str, rules: list, analysis: dict | None = None) -> Targets:
    """`rules`: regdirect.RuleView list (flipped rules). `src`: the source the rules were solved on."""
    t = Targets()
    lines = src.splitlines()
    seen: set[int] = set()
    for r in rules:
        for v in (r.a, r.b):
            o = v.get("origin") or {}
            if o.get("phase") == "front" and o.get("inline"):
                t.helpers.setdefault(o["inline"], set()).add(o.get("role") or "")
            if o.get("phase") in ("prop0", "prop1", "late"):
                t.split = True
            if v.get("name") and v.get("kind") in ("local", "param") and not v["name"].startswith("@"):
                t.names.add(v["name"])
            seen |= _value_lines(v)
    for n in sorted(seen):
        if 0 < n <= len(lines):
            for m in re.finditer(r"\b([A-Za-z_]\w*)\s*\(", lines[n - 1].split("//")[0]):
                nm = m.group(1)
                if nm not in NOT_CALLEES and nm not in t.callees:
                    t.callees.append(nm)
    for c in ((analysis or {}).get("classes") or {}).values():
        dg = c.get("degree")
        if isinstance(dg, dict) and dg.get("deferred"):
            t.deferred = True
    return t


def split_wrong(record: dict | None, values: list | None) -> bool:
    """A value in the wrong register is a propagation or lifetime-split temporary. The order solver gives no
    rule when the interference itself must change ("not reachable"), so the rules cannot say it: one variable
    in two registers, where the target has one, shows only here."""
    by = {v.get("index"): v for v in (record or {}).get("vregs") or []}
    for v in values or []:
        o = (by.get(v.index) or {}).get("origin") or {}
        if v.ok or not o:
            continue
        # a CSE temp made on the line of its own first occurrence is a variable's value read again (the test)
        if o.get("phase") in ("prop0", "prop1", "late") or \
                (o.get("phase") in ("cse0", "cse1") and o.get("line") and o.get("line") == o.get("first_line")):
            return True
    return False


# ---- lift-local ----------------------------------------------------------------------------------------

def _decl_text(src: str, s: Stmt, d) -> str | None:
    """`T *name` of a single-declarator scalar/pointer local usable as a parameter."""
    if d.array or d.init_kind not in ("", "="):
        return None
    ty = " ".join(src[s.decl.type_start:s.decl.type_end].split())
    ty = re.sub(r"\b(?:register|static|extern|auto)\s+", "", ty)
    if not ty or "const" in ty.split()[:0]:
        return None
    return f"{ty}{d.ptr} {d.name}"


def _param_close(src: str, h: tiermoves.Helper) -> int | None:
    """Offset of the `)` closing the helper's parameter list."""
    toks = cbody.tokens(src, h.span.head_start, h.span.open)
    depth, lp = 0, None
    for k, t in enumerate(toks):
        if t.text == "(" and k and toks[k - 1].text == h.name.split("::")[-1]:
            lp = k
            break
    if lp is None:
        return None
    for k in range(lp, len(toks)):
        depth += toks[k].text == "("
        depth -= toks[k].text == ")"
        if depth == 0:
            return toks[k].start
    return None


def _helper_calls(site: Site, name: str):
    """Call expressions of `name` inside the function: (call Expr, enclosing statement)."""
    out = []
    for s in cbody.statements(site.body):
        for top in cbody.statement_exprs(s):
            for e in cbody.expressions(top):
                if e.kind == "call" and e.kids and e.kids[0].kind == "name" and e.kids[0].name == name:
                    out.append((e, s))
    return out


def _owned(site: Site, s: Stmt) -> Stmt | None:
    """The statement that holds `s`'s expressions in a block (a loop head is refused: its init would run once)."""
    return s if s.kind in ("decl", "expr", "return", "if") else None


def _lift_closure(h: tiermoves.Helper, root: Stmt, names_to_stmt: dict) -> list[Stmt] | None:
    """The helper's local declarations `root` needs (those its initializer reads, transitively), in order."""
    need: list[Stmt] = []
    todo = [root]
    while todo:
        s = todo.pop()
        if s in need:
            continue
        need.append(s)
        d = s.decl.declarators[0]
        for n in cbody.names(d.init):
            dep = names_to_stmt.get(n)
            if dep is not None and dep is not s:
                if dep.start > s.start:
                    return None
                todo.append(dep)
    return sorted(need, key=lambda s: s.start)


def lift_local(site: Site, tg: Targets):
    for hname in tg.helpers:
        h = tiermoves.helpers(site).get(hname)
        if h is None or h.src is not site.src and h.src != site.src:
            continue
        calls = _helper_calls(site, hname)
        if not calls or len(re.findall(rf"\b{re.escape(hname)}\s*\(", site.src)) != len(calls) + 1:
            continue                # every call is in this function (the one definition is the other match)
        pnames = [p.name for p in h.params]
        top = [k for k in h.body.kids]
        locs: dict[str, Stmt] = {}
        for s in top:
            if s.kind == "decl" and s.decl is not None and len(s.decl.declarators) == 1:
                locs[s.decl.declarators[0].name] = s
        for name, root in list(locs.items()):
            d = root.decl.declarators[0]
            if d.init is None or d.init_kind != "=" or _decl_text(h.src, root, d) is None:
                continue
            chain = _lift_closure(h, root, locs)
            if chain is None:
                continue
            ok = True
            for s in chain:
                dd = s.decl.declarators[0]
                if dd.init is None or dd.init_kind != "=" or not pure(dd.init) or _decl_text(h.src, s, dd) is None:
                    ok = False
            if not ok:
                continue
            got = _lift(site, h, chain, pnames, calls)
            if got is not None:
                label = f"lift {', '.join(s.decl.declarators[0].name for s in chain)} of {hname} to the caller"
                yield label, got


def _lift(site: Site, h: tiermoves.Helper, chain: list[Stmt], pnames: list[str], calls: list):
    saved = set(site.taken)
    try:
        return _lift1(site, h, chain, pnames, calls)
    finally:
        site.taken = saved


def _lift1(site: Site, h: tiermoves.Helper, chain: list[Stmt], pnames: list[str], calls: list):
    src = site.src
    pc = _param_close(src, h)
    if pc is None:
        return None
    edits: list[tuple[int, int, str]] = []
    lifted = [(s, s.decl.declarators[0]) for s in chain]
    ptext = ", ".join(_decl_text(src, s, d) for s, d in lifted)
    lp = _lp_of(src, h)
    inner = src[lp + 1:pc].strip()
    if inner in ("", "void"):
        edits.append((lp + 1, pc, ptext))
    else:
        edits.append((pc, pc, ", " + ptext))
    for s, _d in lifted:                              # drop the declaration lines from the helper
        a = src.rfind("\n", 0, s.start) + 1
        b = src.find("\n", s.end)
        b = len(src) if b < 0 else b + 1
        if src[a:s.start].strip() or src[s.end:b].strip():
            edits.append((s.start, s.end, ""))
        else:
            edits.append((a, b, ""))
    for call, stmt in calls:
        st = _owned(site, stmt)
        if st is None or not site.in_block(st):
            return None
        args = call.kids[1:]
        if len(args) != len(pnames) or not all(pure(a) for a in args):
            return None
        sub = {p: (site.text(a) if SIMPLE_ARG.fullmatch(site.text(a)) or not needs_parens(a) else f"({site.text(a)})")
               for p, a in zip(pnames, args)}
        newname: dict[str, str] = {}
        decls = []
        for s, d in lifted:
            nm = d.name
            if nm in site.taken or nm in sub.values():
                nm = site.fresh(nm)
            else:
                site.taken.add(nm)
            newname[d.name] = nm
        for s, d in lifted:
            m = dict(sub)
            m.update({k: v for k, v in newname.items()})
            init = tiermoves._subst(src, d.init.start, d.init.end, m)
            decls.append(f"{_decl_text(src, s, d)[:-len(d.name)]}{newname[d.name]} = {init};")
        ind = cbody.indent_at(src, st.start)
        edits.append((st.start, st.start, f"\n{ind}".join(decls) + f"\n{ind}"))
        extra = ", ".join(newname[d.name] for _s, d in lifted)
        close = call.end - 1
        edits.append((close, close, (", " if args else "") + extra))
    return edits


def _lp_of(src: str, h: tiermoves.Helper) -> int:
    toks = cbody.tokens(src, h.span.head_start, h.span.open)
    nm = h.name.split("::")[-1]
    for k, t in enumerate(toks):
        if t.text == "(" and k and toks[k - 1].text == nm:
            return t.start
    return src.index("(", h.span.head_start)


# ---- name-arg ------------------------------------------------------------------------------------------

def name_arg(site: Site, tg: Targets):
    helpers = tiermoves.helpers(site)
    for hname, roles in tg.helpers.items():
        h = helpers.get(hname)
        if h is None or not ({"arg", "argument"} & roles or not roles):
            continue
        for call, stmt in _helper_calls(site, hname):
            st = _owned(site, stmt)
            if st is None or not site.in_block(st):
                continue
            for k, a in enumerate(call.kids[1:]):
                if a.kind in ("name", "num", "chr", "str") or not pure(a):
                    continue
                name = site.fresh("a")
                site.taken.discard(name)
                text = site.text(a)
                decl = site.declare(st, f"__typeof__({text}) {name} = {text}")
                if decl is None:
                    continue
                yield f"argument {k + 1} of {hname} named {name}", decl + [(a.start, a.end, name)]


# ---- retype-proto ----------------------------------------------------------------------------------------

def _prototypes(src: str, name: str):
    """(return-type span, [(param type span, type text)], whole text) of every declaration or definition of
    `name` outside function bodies."""
    out = []
    pat = re.compile(rf"(?m)^[ \t]*((?:(?:extern|static|inline|virtual)[ \t]+|extern[ \t]+\"C\"[ \t]+)*)"
                     rf"([A-Za-z_][\w \t:*&]*?)[ \t*&]+{re.escape(name)}[ \t]*\(([^;{{}}()]*)\)[ \t]*(;|\{{)")
    for m in pat.finditer(src):
        ret = m.group(2)
        if ret.strip() in ("return", "else", "new", "delete"):
            continue
        out.append(m)
    return out


def _norm(t: str) -> str:
    return " ".join(t.split())


def retype_proto(site: Site, tg: Targets):
    src = site.src
    for callee in tg.callees[:6]:
        protos = _prototypes(src, callee)
        if not protos:
            continue
        m0 = protos[0]
        slots: list[tuple[str, int]] = []        # ("ret", 0) or ("arg", k)
        if _norm(m0.group(2)) in INT_TYPES:
            slots.append(("ret", 0))
        params = [p for p in m0.group(3).split(",")]
        for k, p in enumerate(params):
            ty = re.sub(r"\b[A-Za-z_]\w*\s*$", "", p).strip() if re.search(r"[A-Za-z_]\w*\s*$", p) and \
                _norm(re.sub(r"\b[A-Za-z_]\w*\s*$", "", p)) in INT_TYPES else p.strip()
            if _norm(ty) in INT_TYPES:
                slots.append(("arg", k))
        for kind, k in slots:
            cur = None
            for alt in INT_TYPES:
                edits = []
                for m in protos:
                    if kind == "ret":
                        a, b = m.start(2), m.end(2)
                        t = m.group(2)
                        ty = _norm(t)
                        if ty != _norm(m0.group(2)) or ty == alt:
                            edits = None
                            break
                        edits.append((a, b, alt))
                    else:
                        ps = m.group(3).split(",")
                        if k >= len(ps):
                            edits = None
                            break
                        off = m.start(3) + sum(len(x) + 1 for x in ps[:k])
                        p = ps[k]
                        has_name = bool(re.search(r"[A-Za-z_]\w*\s*$", p)) and _norm(re.sub(r"[A-Za-z_]\w*\s*$", "", p)) in INT_TYPES
                        tyt = re.sub(r"[A-Za-z_]\w*\s*$", "", p) if has_name else p
                        if _norm(tyt) == alt or _norm(tyt) not in INT_TYPES:
                            edits = None
                            break
                        lead = len(tyt) - len(tyt.lstrip())
                        trail = len(tyt.rstrip()) if has_name else len(tyt.rstrip())
                        edits.append((off + lead, off + trail, alt))
                if not edits:
                    continue
                cur = _norm(m0.group(2)) if kind == "ret" else None
                what = "result" if kind == "ret" else f"parameter {k + 1}"
                yield f"{callee}: {what} as {alt}", edits


# ---- reuse-param -------------------------------------------------------------------------------------------

def reuse_param(site: Site, tg: Targets):
    from .inlinehelper import span_of, parameters
    span = span_of(site)
    if span is None:
        return
    params = parameters(site.src, span) or []
    src = site.src
    toks = cbody.tokens(src, site.body.start, site.body.end)
    if any(t.text == "&" and k + 1 < len(toks) and toks[k + 1].kind == "id" and toks[k + 1].text in {p.name for p in params}
           and (k == 0 or toks[k - 1].kind in ("op",) and toks[k - 1].text not in (")", "]")) for k, t in enumerate(toks)):
        return
    decls = [s for s in site.body.kids if s.kind == "decl" and s.decl is not None and len(s.decl.declarators) == 1]
    for p in params:
        pty = _norm(p.decl[:p.name_at])
        for s in decls:
            d = s.decl.declarators[0]
            if d.init is None or d.init_kind != "=" or d.array or p.name not in cbody.names(d.init):
                continue
            lty = _norm(src[s.decl.type_start:s.decl.type_end] + (" " + d.ptr if d.ptr else ""))
            if _norm(pty.replace(" *", "*")) != _norm(lty.replace(" *", "*")) and pty != lty:
                continue
            later = [t for t in toks if t.start >= s.end and t.kind == "id" and t.text == p.name]
            if later:
                continue
            if sum(1 for x in cbody.statements(site.body) if x.decl is not None
                   for dd in x.decl.declarators if dd.name == d.name) != 1:
                continue
            # the declaration is straight-line code of the function block (not inside a loop's body)
            edits = [(s.start, s.end, f"{p.name} = {site.text(d.init)};")]
            edits += [(t.start, t.end, p.name) for t in toks
                      if t.start >= s.end and t.kind == "id" and t.text == d.name
                      and not (toks[toks.index(t) - 1].text in (".", "->", "::") if toks.index(t) else False)]
            yield f"parameter {p.name} reused for {d.name}", edits
    # A rule "parameter P before local L": parameters are numbered in declaration order below every local, and
    # the lowest number is coloured last, so L ranks below P only as an earlier parameter. Reuse one that is
    # dead at L's declaration and has L's type (const aside; the compiler refuses a wrong one).
    bare = lambda t: re.sub(r"\bconst\b", "", t).replace(" ", "")
    ruled = [k for k, p in enumerate(params) if p.name in tg.names]
    for s in decls if ruled else ():
        d = s.decl.declarators[0]
        if d.name not in tg.names or d.init is None or d.init_kind != "=" or d.array:
            continue
        if sum(1 for x in cbody.statements(site.body) if x.decl is not None
               for dd in x.decl.declarators if dd.name == d.name) != 1:
            continue
        lty = bare(src[s.decl.type_start:s.decl.type_end] + (d.ptr or ""))
        for k, q in enumerate(params[:max(ruled)]):
            if q.name in tg.names or q.name in cbody.names(d.init) or bare(q.decl[:q.name_at]) != lty:
                continue
            if any(t.start >= s.start and t.kind == "id" and t.text == q.name for t in toks):
                continue
            edits = [(s.start, s.end, f"{q.name} = {site.text(d.init)};")]
            edits += [(t.start, t.end, q.name) for i, t in enumerate(toks)
                      if t.start >= s.end and t.kind == "id" and t.text == d.name
                      and not (i and toks[i - 1].text in (".", "->", "::"))]
            yield f"earlier parameter {q.name} reused for {d.name}", edits


# ---- dup-helper ----------------------------------------------------------------------------------------------

def _norm_body(src: str, span: cbody.FunctionSpan, params: list) -> list[str]:
    ren = {p.name: f"$p{k}" for k, p in enumerate(params)}
    return [ren.get(t.text, t.text) for t in cbody.tokens(src, span.open, span.close + 1)]


def dup_helper(site: Site, tg: Targets):
    from .inlinehelper import parameters
    src = site.src
    helpers = tiermoves.helpers(site)
    for hname in tg.helpers:
        h = helpers.get(hname)
        if h is None or h.src is not src:
            continue
        want = _norm_body(src, h.span, h.params)
        for f in cbody.functions(src):
            if f.open >= h.span.open or f.name == hname or "::" in f.name:
                continue
            head = src[f.head_start:f.open]
            if "inline" in head.split():
                continue
            ps = parameters(src, f)
            if ps is None or len(ps) != len(h.params) or _norm_body(src, f, ps) != want:
                continue
            edits = [(c.kids[0].start, c.kids[0].end, f.name) for c, _s in _helper_calls(site, hname)]
            if edits:
                yield f"{hname} replaced by the real function {f.name}", edits


# ---- cond-assign -----------------------------------------------------------------------------------------------

COMPARE = ("==", "!=", "<", ">", "<=", ">=")


def cond_assign(site: Site, tg: Targets):
    """`x = e; if (x OP …)` -> `if ((x = e) OP …)`. A value assigned on its own line and tested on the next gets
    a propagation temporary (or, when x is assigned again later, a lifetime-split one), coloured before every
    named local; assigned inside the condition it stays one named value. Only the plain shapes: `x = e;` or a
    one-name declaration with `=`, straight before an `if` (bare declarations may sit between) whose condition
    starts with x (or is `!x`) and names x once. Tried when a rule names x or a propagation/split temporary."""
    src = site.src
    for blk in cbody.statements(site.body):
        if blk.kind != "block":
            continue
        for k, a in enumerate(blk.kids):
            j = k + 1                               # bare declarations between the two do not count
            while j < len(blk.kids) and blk.kids[j].kind == "decl" and blk.kids[j].decl is not None and \
                    all(d.init is None for d in blk.kids[j].decl.declarators):
                j += 1
            b = blk.kids[j] if j < len(blk.kids) else None
            if b is None or b.kind != "if" or b.head is None:
                continue
            keep = None
            if a.kind == "expr":
                ta = cbody.tokens(src, a.start, a.end)
                if len(ta) < 4 or ta[0].kind != "id" or ta[1].text != "=" or ta[-1].text != ";":
                    continue
                name, rhs = ta[0].text, src[ta[2].start:ta[-1].start].strip()
            elif a.kind == "decl" and a.decl is not None and len(a.decl.declarators) == 1:
                d = a.decl.declarators[0]
                if d.init is None or d.init_kind != "=" or d.array or "&" in d.ptr:
                    continue
                name, rhs = d.name, site.text(d.init)
                keep = src[a.decl.type_start:d.name_end].rstrip() + ";"
            else:
                continue
            if not tg.split and name not in tg.names:
                continue
            th = cbody.tokens(src, b.head[0], b.head[1])
            if sum(1 for t in th if t.kind == "id" and t.text == name) != 1:
                continue
            if len(th) == 1 and th[0].text == name:
                head = f"({name} = {rhs}) != 0"
            elif len(th) == 2 and th[0].text == "!" and th[1].text == name:
                head = f"({name} = {rhs}) == 0"
            elif len(th) > 2 and th[0].text == name and th[1].text in COMPARE:
                head = f"({name} = {rhs}) " + src[th[1].start:b.head[1]].strip()
            else:
                continue
            lo = src.rfind("\n", 0, a.start) + 1
            if keep is None and src[lo:a.start].strip() == "":
                first = (lo, src.find("\n", a.end) + 1 or a.end, "")      # the whole line of `x = e;`
            else:
                first = (a.start, a.end, keep or "")
            yield f"{name} assigned inside the condition that tests it", [first, (b.head[0], b.head[1], head)]


GENS = {
    "lift-local": lift_local,
    "name-arg": name_arg,
    "retype-proto": retype_proto,
    "reuse-param": reuse_param,
    "dup-helper": dup_helper,
    "cond-assign": cond_assign,
}


def candidates(site: Site, tg: Targets, limit: int = 60) -> list[tuple[str, str, str]]:
    """(kind, label, new source) of every computed move for the rules `tg` names, one generator after the other
    in turn so none crowds out the rest. A partition move (lift-local, name-arg, dup-helper) is dropped when the
    degree model says simplify defers values (the rules cannot predict it)."""
    if not tg:
        return []
    saved = site.focus
    site.focus = None
    lists: list[list[tuple[str, str, str]]] = []
    seen = {site.src}
    try:
        for name, gen in GENS.items():
            if tg.deferred and name in ("lift-local", "name-arg", "dup-helper"):
                lists.append([])
                continue
            out = []
            try:
                found = list(gen(site, tg))
            except (cbody.ParseError, ValueError, KeyError, IndexError, AttributeError, TypeError, re.error):
                found = []
            for label, edits in found:
                try:
                    new = cbody.apply_edits(site.src, edits)
                except ValueError:
                    continue
                if new not in seen:
                    seen.add(new)
                    out.append((f"compute:{name}", label, new))
            lists.append(out)
    finally:
        site.focus = saved
    res = []
    for k in range(max((len(x) for x in lists), default=0)):
        for x in lists:
            if k < len(x):
                res.append(x[k])
    return res[:limit]
