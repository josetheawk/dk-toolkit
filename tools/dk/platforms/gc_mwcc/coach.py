"""The coach's reasoning, without a compiler: facts about one hard function -> a diagnosis class and a short,
ordered list of named recipes (exact edit, the dk move that automates it, how to tell it worked).

`dk coach` (coachcmd.py) gathers the facts with the existing diagnosis commands (`regs --reach`, `--why-temp`,
`--residue`, `sched`, the plain diff) and prints what this module returns. Every recipe is a fix that closed a
real function by hand; the playbook entry "the coach loop" tells how to work the list. Progress is measured in
RULES (the order solver's flipped rules) and in the diagnosis class, never in percent: a step that turns five
rules into one often lowers the percent first.

Facts (all optional except percent):
  percent        the function's score
  cplusplus      the unit is C++ (reference parameters exist)
  raw            residue.classify rows of the plain diff: {row, class, target, ours, line}
  target, ours   the aligned instruction texts (same length), for the idiom detectors
  aligned        the oracle's values lined up with the target (False: instruction counts differ)
  reach          `regs --reach`'s result (analysis.classes[cls] = {reachable, rules, degree}, forced, spill_path)
  rules          `regs --why-temp`'s entries (cell, before/after {name, kind, origin{phase, role, inline}, text})
  forced_rows    residue rows left once the target's colours are forced; forced = that compile's percent
  sched          `dk sched`'s regions ({status, decide{rule}, levers}), when rows moved
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

MAX_RECIPES = 6
PROBE_SECONDS = 120                  # regs --write --computed in a recipe: a visible cap under a worker's shell timeout
CHECK_RULE = "the rule is gone from `dk coach` (or its class changed); the percent may drop first"
CHECK_ROWS = "the rows are gone from `dk coach`"


@dataclass
class Recipe:
    name: str                       # the recipe's fixed name (playbook: the coach loop)
    why: str                        # what in the facts asks for it
    edit: str                       # the edit pattern, with this function's names
    auto: str = ""                  # the dk command that tries it without a hand edit ("" = by hand, `dk try`)
    check: str = CHECK_RULE
    review: str = ""                # what a reviewer must look at (a change outside the function body)


@dataclass
class Diagnosis:
    klass: str
    summary: str
    lines: list[str] = field(default_factory=list)       # the evidence, short
    recipes: list[Recipe] = field(default_factory=list)
    stop: str = ""
    signature: list[str] = field(default_factory=list)   # what the progress ledger compares between runs


# ---- names ------------------------------------------------------------------------------------------------

def _phase(v: dict) -> str:
    o = v.get("origin")
    return (o.get("phase") or "") if isinstance(o, dict) else ""


def _tier(v: dict) -> str:
    """local, param, object (an optimizer temp, with its phase) or code (a code-generation value)."""
    k = v.get("kind") or "?"
    return {"fe-temp": "object", "temp": "code"}.get(k, k)


def _name(v: dict) -> str:
    if v.get("name") and not str(v["name"]).startswith("@"):
        return f"`{v['name']}`"
    o = v.get("origin") if isinstance(v.get("origin"), dict) else {}
    if o.get("inline"):
        return f"the {o.get('role') or 'object'} of inline `{o['inline']}`"
    line = o.get("line") or v.get("line")
    return f"temp #{v.get('index')}" + (f" (line {line})" if line else "")


_PHASE = {"front": "inline object", "linear": "linearize temp (value of an inline call, `?:` or `&&`)",
          "prop0": "propagation temp", "prop1": "propagation temp", "loop": "loop-pass temp",
          "cse0": "CSE pass-0 temp (an expression written twice)",
          "cse1": "CSE pass-1 temp (an expression that became common after propagation)",
          "late": "lifetime-split temp", "unroll": "loop-unroller temp", "backend": "back-end temp"}


def describe(v: dict) -> str:
    """One value of a rule in a few words: what kind it is and the source lines to look at."""
    t = _tier(v)
    o = v.get("origin") if isinstance(v.get("origin"), dict) else {}
    m = re.search(r"\(line (\d+)", str(v.get("text") or ""))
    line = o.get("line") or v.get("line") or (int(m[1]) if m else None)
    at = f", line {line}" if line else ""
    if t in ("local", "param"):
        return f"{_name(v)} ({'named local' if t == 'local' else 'parameter'}{at})"
    if t == "code":
        return f"temp #{v.get('index')} (code-generation value, no source object{at})"
    p = _phase(v)
    what = _PHASE.get(p, "optimizer temp")
    if p == "front":
        what = f"{o.get('role') or 'object'} of inline `{o.get('inline') or '?'}`"
    if p.startswith("cse") and o.get("first_line"):
        at = f", lines {o['first_line']} and {line}" if line and line != o["first_line"] else f", line {o['first_line']} twice"
    return f"temp #{v.get('index')} ({what}{at})"


def _sig(e: dict) -> str:
    a, b = e.get("before", {}), e.get("after", {})
    key = lambda v: v.get("name") or f"{_tier(v)}:{_phase(v)}:{(v.get('origin') or {}).get('inline', '')}"
    return f"{e.get('cls')}/{e.get('cell')}/{key(a)}>{key(b)}"


# ---- recipes per flipped rule -----------------------------------------------------------------------------

def rule_recipes(e: dict, cplusplus: bool, u: str = "UNIT", f: str = "FN") -> list[Recipe]:
    """The recipes for one flipped rule "colour A before B", most likely first. The colouring order is:
    code-generation values, then optimizer objects in creation order (inline expansions in statement order,
    nested calls one round later, then linearize, loop, propagation, CSE temps), then named locals in
    declaration order, then parameters last-first. So each recipe changes what KIND of value A or B is."""
    a, b = e.get("before", {}), e.get("after", {})
    ta, tb, pa, pb = _tier(a), _tier(b), _phase(a), _phase(b)
    na, nb = _name(a), _name(b)
    ob = b.get("origin") if isinstance(b.get("origin"), dict) else {}
    oa = a.get("origin") if isinstance(a.get("origin"), dict) else {}
    computed = f"./dk regs --write {u} {f} --computed --max-seconds {PROBE_SECONDS}"
    out: list[Recipe] = []
    if e.get("cell") == "decl-order" or (ta == "local" and tb == "local"):
        return [Recipe("decl-order", f"{na} and {nb} are both named locals",
                       f"declare {na} before {nb} (keep each initializer on its own line; a `for (int i` counter "
                       f"moves to a declaration too)", f"./dk regs --write {u} {f} --apply")]
    if ta == "param" and tb == "local":
        out.append(Recipe("param-reuse", f"a local never ranks below a parameter, so {nb} is really a parameter",
                          f"drop the local {nb}: assign its value to an EARLIER parameter of the same type that is "
                          f"dead by then (`name = path;` for `char* file = path;`)", computed))
        out.append(Recipe("handle-local", f"or {na} is not the parameter but a converted local declared first",
                          f"make the parameter `void* {a.get('name') or 'p'}v` and write `T* {a.get('name') or 'p'} = "
                          f"(T*){a.get('name') or 'p'}v;` as the FIRST local. Only when the type is a guess anyway "
                          f"(check: does another unit declare this function with other parameter types?)",
                          review="owner ruling: allowed only where the type is unknown and it is the only exact "
                                 "form; say so in the save note"))
        return out
    if tb == "object" and pb == "front" and (ta in ("local", "param") or (ta == "object" and pa != "front")):
        h = ob.get("inline") or "the helper"
        role = ob.get("role") or "object"
        if ta == "object" and role == "arg":
            out.append(Recipe("name-arg", f"{na} is an expression passed to `{h}`; named in a local right before the "
                              f"call it takes the inline argument's place",
                              f"`T x = <the argument expression>;` on the line before the call of `{h}` (declared at "
                              f"the top of the function or helper), and pass `x`; try each computed argument"))
        out.append(Recipe("lift-local", f"{nb} belongs to inline `{h}`: an inline's objects are coloured before "
                          f"every named local", f"declare that value as a named local of THIS function after {na}, "
                          f"with `{h}`'s initializer, and pass it to `{h}` as a parameter", computed,
                          review=f"`{h}`'s signature changes: score its other callers (`dk check --includers H` "
                                 f"for a header)"))
        if cplusplus and role in ("result", "local"):
            out.append(Recipe("ref-fill", f"`{h}` returns a value the target keeps in the caller's own local",
                              f"`void {h}(args, T& out)`: every `return e;` becomes `out = e; return;`, the caller "
                              f"writes `T v; {h}(args, v);` with `v` declared after {na}",
                              review=f"`{h}`'s signature changes: score its other callers"))
        out.append(Recipe("inline-depth", f"or {na} belongs to a helper that is expanded before `{h}`",
                          f"move {na}'s loop or statement group into a `static inline` helper, and put `{h}`'s call "
                          f"inside a helper that does real work around it (2-4 statements; a wrapper that only "
                          f"forwards is a device and is refused)", f"./dk close {u} {f} --moves source --max-seconds 240"))
        return out
    if ta == "object" and tb == "object" and pa == "front" and pb == "front":
        if oa.get("inline") and oa.get("inline") == ob.get("inline"):
            return [Recipe("helper-decl-order", f"both are objects of one expansion of `{oa['inline']}` (made in the "
                           f"order: result, locals in REVERSE declaration order, arguments)",
                           f"inside `{oa['inline']}` swap the declarations of the two locals, or turn an argument "
                           f"into a local (name it first) or a local into an argument",
                           review=f"`{oa['inline']}` is shared: `dk try` names every other function that gets worse")]
        return [Recipe("inline-depth", f"objects are made when their call is expanded: calls written in the "
                       f"function first, in statement order, calls inside an inlined body one round later",
                       f"make `{oa.get('inline') or 'A-helper'}` expand before `{ob.get('inline') or 'B-helper'}`: "
                       f"call it directly in the function (write its caller's body out), or put "
                       f"`{ob.get('inline') or 'B-helper'}`'s call one helper level deeper (a helper with real work, "
                       f"2-4 statements), or move only the statements that make B's value into a helper nested in "
                       f"`{ob.get('inline') or 'B-helper'}`", f"./dk close {u} {f} --moves source --max-seconds 240")]
    if tb == "code" and ta in ("local", "param"):
        return [Recipe("degree", f"a code-generation value is coloured before every named value unless {na} is deferred: "
                       f"that happens when 29 or more values (32 floats) are live across it",
                       f"add ONE value that merges away across {na}'s range: name a call's result or an operand in a "
                       f"local, pass a value through an inline's argument, a `?:` result as an argument",
                       f"./dk close {u} {f} --moves degree --max-seconds 240")]
    if "code" in (ta, tb) and "object" in (ta, tb):
        t = a if ta == "object" else b
        return [Recipe("handle-local", f"{_name(t)} is an optimizer temp where the target has a plain code-generation "
                       f"value: the optimizer must not see the common subexpression",
                       "the unit-local helper on that line takes the handle (`void* handle` or the integer handle) "
                       "and converts it in its first local `T* p = (T*)handle;`, so caller and helper share no "
                       "expression", review="owner ruling: only where the type is unknown anyway; say so in the note")]
    late = [v for v in (a, b) if _tier(v) == "object" and _phase(v) in ("prop0", "prop1", "late")]
    if late:
        out.append(Recipe("cond-assign", f"{_name(late[0])} is a propagation or lifetime-split temp: a value assigned "
                          f"on one line and tested on the next", "`x = e; if (x OP k)` becomes `if ((x = e) OP k)`",
                          computed))
        out.append(Recipe("own-variable", "or the variable is reused for a second value",
                          "give the second value its own variable (`words`, `j`), assigned in the condition that tests it"))
    for v, other, later in ((b, a, True), (a, b, False)):
        if _tier(v) != "object":
            continue
        p = _phase(v)
        if p.startswith("cse"):
            if later:
                out.append(Recipe("name-read", f"{_name(v)} is a common-subexpression temp (an expression written "
                                  f"twice); a named local is coloured after every temp",
                                  f"name the repeated expression once: `T x = <expr>;` in the block before its first "
                                  f"use (line {(v.get('origin') or {}).get('first_line') or '?'}), and use `x` at both places"))
            out.append(Recipe("retype-proto", f"{'or ' if later else ''}the repeated expression of {_name(v)} is only a hidden conversion of a bare variable",
                              "if the two lines share only a variable passed to a call or header inline, give that "
                              "callee's parameter the variable's type (`int id` -> `unsigned int id`)", computed,
                              review="a shared declaration changes: `dk check --includers HEADER`"))
        elif p == "linear":
            if later and _tier(other) == "local":
                out.append(Recipe("accessor-inline", f"{_name(other)} must be coloured before a temp, so it is an "
                                  f"inline's object: a local that only receives an inline's result takes its rank",
                                  f"read {_name(other)}'s value through a small accessor inline that does the member "
                                  f"or array read (`static inline T* Slot(F* f, unsigned i) {{ return f->slots[i]; }}`, "
                                  f"`x = Slot(f, i);`); a helper that only forwards a call is refused",
                                  review="a new unit-local inline: placeholder name, say so in the note"))
            out.append(Recipe("name-result" if later else "ternary-if",
                              f"{_name(v)} is the value of an inline call, `?:` or `&&` used inside an expression",
                              (f"assign it to a named local declared after {_name(other)} and use the local"
                               if later else "write the `?:` as an if/else statement (or the reverse), so no linearize "
                                             "temp is made"), f"./dk close {u} {f} --moves source --max-seconds 240"))
        elif p == "loop":
            out.append(Recipe("loop-index", f"{_name(v)} is a loop-pass temp (strength-reduced pointer or count)",
                              "index the array plainly (`a[i]`) instead of walking a pointer, or the reverse; give "
                              "the loop its own counter", f"./dk close {u} {f} --moves source --max-seconds 240"))
    if not out:
        out = [Recipe("solver-lever", "no named recipe for this pair", lv) for lv in (e.get("levers") or [])[:2]]
    return out


# ---- idiom detectors on the plain diff --------------------------------------------------------------------

_INS = re.compile(r"^(\S+)\s*(.*)$")


def _split(text: str) -> tuple[str, list[str]]:
    m = _INS.match(text or "")
    return (m[1], [x.strip() for x in m[2].split(",")] if m[2] else []) if m else ("", [])


def detect_abs(target: list[str], ours: list[str]) -> int | None:
    """Row of the target's `xor rD, rT, rS; subf rD, rT, rD` (the compiler's own abs: destination reused) where
    ours computes the same value with another register pattern (`x < 0 ? -x : x` written out)."""
    for i in range(len(target) - 1):
        op1, a1 = _split(target[i])
        op2, a2 = _split(target[i + 1])
        if op1 == "xor" and op2 == "subf" and len(a1) == 3 and len(a2) == 3 and a1[0] == a2[0] == a2[2] and a1[1] == a2[1]:
            o1, b1 = _split(ours[i] if i < len(ours) else "")
            o2, b2 = _split(ours[i + 1] if i + 1 < len(ours) else "")
            if (o1, o2) == ("xor", "subf") and len(b1) == 3 and len(b2) == 3 and not (b1[0] == b2[0] == b2[2]):
                return i
    return None


def detect_swap_after_call(target: list[str], ours: list[str]) -> int | None:
    """Row of two adjacent instructions right after a `bl` that ours issues the other way round."""
    for i in range(1, len(target) - 1):
        if not (target[i - 1] or "").startswith("bl "):
            continue
        if target[i] and target[i + 1] and target[i] != target[i + 1] \
                and i + 1 < len(ours) and ours[i] == target[i + 1] and ours[i + 1] == target[i]:
            return i
    return None


def detect_prologue_swap(target: list[str], ours: list[str], edge: int = 14) -> int | None:
    """Row of two `mr rSaved, rArg` rows in the prologue that ours has in the other order, same registers."""
    for i in range(min(edge, len(target) - 1, len(ours) - 1)):
        t0, t1, o0, o1 = target[i], target[i + 1], ours[i], ours[i + 1]
        if t0.startswith("mr ") and t1.startswith("mr ") and t0 != t1 and (o0, o1) == (t1, t0):
            return i
    return None


def detect_zero_order(target: list[str], ours: list[str]) -> int | None:
    """Row where both sides load the same constant with `li` and copy it (`mr`) to other variables, but another
    variable gets the `li`: the one assigned first in the source."""
    for i in range(min(len(target), len(ours))):
        (o1, a1), (o2, a2) = _split(target[i]), _split(ours[i])
        if o1 == o2 == "li" and len(a1) == 2 and len(a2) == 2 and a1[1] == a2[1] and a1[0] != a2[0]:
            near = range(i + 1, min(i + 6, len(target), len(ours)))
            tdst = {_split(target[j])[1][0] for j in near if _split(target[j])[0] == "mr" and _split(target[j])[1][1:] == [a1[0]]}
            odst = {_split(ours[j])[1][0] for j in near if _split(ours[j])[0] == "mr" and _split(ours[j])[1][1:] == [a2[0]]}
            if a1[0] in odst and a2[0] in tdst:
                return i
    return None


def copies(raw: list[dict]) -> tuple[list[dict], list[dict]]:
    """(copies only the target has, copies only ours has) among the plain diff's rows."""
    is_copy = lambda t: (t or "").split(" ")[0] in ("mr", "fmr")
    t = [r for r in raw if is_copy(r.get("target")) and not r.get("ours")]
    o = [r for r in raw if is_copy(r.get("ours")) and not r.get("target")]
    return t, o


# ---- the diagnosis ----------------------------------------------------------------------------------------

def _idioms(facts: dict, u: str, f: str) -> list[Recipe]:
    t, o = facts.get("target") or [], facts.get("ours") or []
    out = []
    if detect_abs(t, o) is not None:
        out.append(Recipe("intrinsic-abs", "the target has the compiler's own abs (`xor rD, rT, rS; subf rD, rT, rD`)",
                          "write `abs(x)` (the SDK's stdlib.h: `#define abs(x) __abs(x)`) for `x < 0 ? -x : x`",
                          check=CHECK_ROWS))
    if detect_zero_order(t, o) is not None:
        out.append(Recipe("zero-order", "several variables get the same constant: the target loads it into another one "
                          "first (`li`) and copies it to the rest",
                          "the variable with the `li` is the one assigned first: put its `= 0` statement (or "
                          "initializer) before the others'", check=CHECK_ROWS))
    if detect_swap_after_call(t, o) is not None:
        out.append(Recipe("call-result-local", "two instructions right after a call are issued the other way round",
                          "in the innermost inline that makes the call, hold the result in a named local: "
                          "`T r = f(); return r OP K;` for `return f() OP K;`", check=CHECK_ROWS,
                          review="a shared inline changes: `dk check --includers HEADER`"))
    if detect_prologue_swap(t, o) is not None:
        out.append(Recipe("base-pointer", "two prologue `mr` rows are swapped with the same registers: a parameter is "
                          "copied by a statement, not at entry",
                          "call through a converted pointer local: `Base* b = this;` (or `void*`), declared after "
                          "the loop counters; the calls on the base's virtuals go through `b`", check=CHECK_ROWS))
    return out


def _copy_recipes(tc: list[dict], oc: list[dict], cplusplus: bool, u: str, f: str) -> list[Recipe]:
    out = []
    if tc:
        r = tc[0]
        out.append(Recipe("own-variable", f"the target keeps a copy ours merges (`{r['target']}`, line {r.get('line') or '?'})",
                          "the two values are two variables: give the result its own named variable (`int result = "
                          "mag;`), or stop reusing one variable for a second value"))
        out.append(Recipe("conv-copy", "or the copy is a conversion the optimizer cannot remove",
                          "the helper the FUNCTION calls ends where the copy sits and returns `int` where the "
                          "function's variable is `unsigned` (or the reverse; conversions between nested helpers "
                          "vanish); for pointers a base-class or `void*` local",
                          review="a helper's return type or boundary changes"))
    if oc:
        r = oc[0]
        out.append(Recipe("cond-assign", f"ours keeps a copy the target merges (`{r['ours']}`, line {r.get('line') or '?'})",
                          "`x = e; if (x OP k)` becomes `if ((x = e) OP k)`; or use ONE variable where ours has two",
                          f"./dk regs --write {u} {f} --computed --max-seconds {PROBE_SECONDS}"))
    return out


def diagnose(facts: dict, unit: str = "UNIT", fn: str = "FN") -> Diagnosis:
    u, f = unit, fn
    pct = float(facts.get("percent") or 0.0)
    if pct == 100.0:
        return Diagnosis("exact", "already exact", stop=f"./dk save {u} --note …")
    cpp = bool(facts.get("cplusplus"))
    raw = facts.get("raw") or []
    reach = facts.get("reach") or {}
    classes = (reach.get("analysis") or {}).get("classes") or {}
    rules = [e for e in (facts.get("rules") or []) if e.get("flip", True)]
    idioms = _idioms(facts, u, f)
    for i, r in enumerate(raw):                           # a row only one side has carries no line: its neighbour's
        if not r.get("line"):
            r["line"] = next((x.get("line") for x in raw[i + 1:i + 4] + raw[max(0, i - 3):i][::-1] if x.get("line")), None)
    tc, oc = copies(raw)
    sig = sorted(_sig(e) for e in rules)

    def done(d: Diagnosis) -> Diagnosis:
        seen, keep = set(), []
        for r in d.recipes:
            if (r.name, r.edit) not in seen:
                seen.add((r.name, r.edit))
                keep.append(r)
        d.recipes = keep
        d.signature = [d.klass] + (d.signature or sig)
        return d

    if facts.get("aligned") is False or (not classes and not rules and facts.get("forced") is None):
        d = Diagnosis("shape", "the instruction counts differ: not a register problem yet",
                      [f"  {r['class']:<12} l{r.get('line') or '?':<5} {r.get('target') or '-':<30} | {r.get('ours') or '-'}"
                       for r in raw[:6]],
                      idioms + _copy_recipes(tc, oc, cpp, u, f),
                      stop=f"read `./dk diff {u} --function {f}`: its playbook rows name the idiom; fix the shape, then run coach again")
        d.signature = ["shape", str(len(raw))]
        return done(d)
    moved = [r for r in raw if r["class"] == "SCHEDULE"]
    wrong = sum(int(c.get("wrong") or 0) for c in classes.values())
    if moved and not rules and (not wrong or len(moved) == len(raw)):     # a pure order swap reads as "stuck" to the solver
        regions = facts.get("sched") or []
        lv = [l for r in regions for l in (r.get("pre", r).get("levers") or [])]
        d = Diagnosis("schedule", f"every register is right; {len(moved)} row(s) are issued in another order",
                      [f"  l{r.get('line') or '?':<5} {r.get('target') or '-':<30} | {r.get('ours') or '-'}" for r in moved[:4]])
        for l in lv[:2]:
            d.recipes.append(Recipe("sched-lever", "the scheduler model reproduces the target with this order", l,
                                    check=CHECK_ROWS))
        d.recipes += idioms
        if not lv:
            d.lines.append("  no statement order gives the target on the scheduler model: the target's block was "
                           "scheduled again after colouring, which happens when an instruction in it is deleted")
            d.recipes.append(Recipe("own-counter", "a dead counter or a merged copy was deleted in the target's block",
                                    "give the loop next to these rows its own counter variable (`int j;` beside "
                                    "`int i;`), or a variable of its own for a value the block reuses", check=CHECK_ROWS))
            d.recipes.append(Recipe("call-result-local", "or an inline's expression is split at the wrong place",
                                    "in the inline used on that line, hold a call's result in a named local before "
                                    "the arithmetic", check=CHECK_ROWS))
        d.stop = "two recipes without a change: STOP, note `schedule: <rows>` and take the next function"
        d.signature = ["schedule"] + [f"{r.get('target')}|{r.get('ours')}" for r in moved[:6]]
        return done(d)
    if reach.get("spill_path"):
        return done(Diagnosis("spill", "the allocator ran out of registers and picked values by spill cost: the "
                              "solver's verdict is unreliable here", stop="STOP: leave it for Fable (note `spill path`)"))
    reachable = bool(classes) and all(c.get("reachable") is not False for c in classes.values())
    forced = reach.get("forced") or {}
    order_exact = bool((forced.get("order") or {}).get("exact"))
    colours_exact = bool((forced.get("target colours") or {}).get("exact")) or facts.get("forced") == 100.0
    lines = []
    for k, e in enumerate(rules[:5], 1):
        lines.append(f"  rule {k} [{e.get('cell')}]: {describe(e['before'])} must be coloured BEFORE {describe(e['after'])}")
    if len(rules) > 5:
        lines.append(f"  ... {len(rules) - 5} more rules (`./dk regs --why-temp {u} {f}`)")
    if reachable and rules:
        recipes: list[Recipe] = []
        order = sorted(rules, key=lambda e: (e.get("cell") == "decl-order", e.get("cell") != "cross-tier"))
        for e in order:                                   # shape rules first, declaration order last
            recipes += rule_recipes(e, cpp, u, f)
        if any(e.get("cell") != "decl-order" for e in rules) and len(rules) > 1:
            lines.append("  work ONE rule at a time, the cross-tier and temp-temp ones first; declaration order last "
                         "(`regs --write --apply` finishes it)")
        deg = [c.get("degree") for c in classes.values() if c.get("degree")]
        d = Diagnosis("order-only" if order_exact or colours_exact else "order+rows",
                      f"{len(rules)} flipped rule(s)" + ("; forcing the order gives the exact function" if order_exact
                                                         else "; other rows stay different after the order is forced"),
                      lines, idioms + recipes)
        if deg and any(x.get("levers") for x in deg if isinstance(x, dict)):
            d.recipes.append(Recipe("degree", "the solver printed a degree lever (one value more or fewer live across a range)",
                                    "add or drop one value that merges away at the lines the lever names",
                                    f"./dk close {u} {f} --moves degree --max-seconds 240"))
        d.stop = ("each recipe: one `dk try … --oracle` (2-3 variants), then `dk coach` again. Three recipes with the "
                  "same rules: STOP and note the rules")
        return done(d)
    if reachable and not rules:
        rows = facts.get("forced_rows") or raw
        d = Diagnosis("rows", "the registers follow the target's order; the rows left are not colouring",
                      [f"  {r['class']:<12} l{r.get('line') or '?':<5} {r.get('target') or '-':<30} | {r.get('ours') or '-'}"
                       for r in rows[:6]], idioms + _copy_recipes(tc, oc, cpp, u, f))
        for cls in dict.fromkeys(r["class"] for r in rows):
            if cls == "OPERAND-SWAP":
                r = next(x for x in rows if x["class"] == cls)
                d.recipes.append(Recipe("operand-swap", f"`{r['target']}` has its operands the other way round",
                                        f"write the operands of that expression or comparison the other way round at "
                                        f"line {r.get('line') or '?'} (never regroup float `+`/`*`)",
                                        f"./dk close {u} {f} --moves source --max-seconds 240", CHECK_ROWS))
            elif cls == "STACK":
                d.recipes.append(Recipe("reread", "the target re-reads memory where ours keeps a register (or the reverse)",
                                        "read the member or global again instead of a local, or name it once",
                                        f"./dk close {u} {f} --moves source --max-seconds 240", CHECK_ROWS))
        d.stop = "two recipes without a change: STOP and note the rows"
        d.signature = ["rows"] + [f"{r['class']}:{r.get('target')}" for r in rows[:6]]
        return done(d)
    # not reachable by any order: the interference itself must change
    why = "; ".join(sorted({str(c.get("reason")) for c in classes.values() if c.get("reachable") is False}))
    d = Diagnosis("stuck", f"no colouring order reaches the target ({why or 'interference'}): which values exist "
                  "must change" + ("; forcing the target's colours is exact, so the code is otherwise right"
                                   if colours_exact else ""),
                  [f"  {r['class']:<12} l{r.get('line') or '?':<5} {r.get('target') or '-':<30} | {r.get('ours') or '-'}"
                   for r in (tc + oc + [x for x in raw if x not in tc and x not in oc])[:6]],
                  idioms + _copy_recipes(tc, oc, cpp, u, f))
    for c in classes.values():
        if isinstance(c.get("degree"), dict) and c["degree"].get("levers"):
            d.recipes.append(Recipe("degree", "the solver printed a degree lever", "add or drop one value that merges "
                                    "away at the lines the lever names", f"./dk close {u} {f} --moves degree --max-seconds 240"))
            break
    if not d.recipes:
        d.recipes.append(Recipe("probe", "no copy, idiom or degree lever found",
                                "probe with ONE change that adds or removes a value: a named result variable, a "
                                "helper's value passed in as a caller local, `if ((x = e) …)`; keep it only if the "
                                "class becomes order-only; the run ends with one `result:` line", f"./dk regs --write {u} {f} --computed --max-seconds {PROBE_SECONDS}"))
    d.stop = "the class must become `order-only` (then the rules lead). Two recipes without that: STOP, leave it for Fable"
    d.signature = ["stuck", why, str(len(tc)), str(len(oc)), str(wrong)]
    return done(d)


# ---- progress ledger --------------------------------------------------------------------------------------

STALL = 3                           # runs on changed source with the same signature before the tool says stop


def ledger_step(history: list[dict], source: str, d: Diagnosis, percent: float) -> tuple[list[dict], str]:
    """(new history, the progress line). A run on the same source as the last one is not a new step."""
    entry = {"source": source, "klass": d.klass, "signature": d.signature, "percent": percent,
             "rules": sum(1 for s in d.signature[1:] if "/" in s)}
    if history and history[-1]["source"] == source:
        return history, f"progress: same source as the last run ({len(history)} step(s) so far)"
    if not history:
        return [entry], "progress: first run on this function"
    last = history[-1]
    history = history + [entry]
    same = 0
    for h in reversed(history):
        if h["signature"] != entry["signature"]:
            break
        same += 1
    if last["signature"] == entry["signature"]:
        line = f"progress: NO CHANGE since the last step ({same - 1} step(s) with the same diagnosis)"
        if same - 1 >= STALL:
            line += f". STOP: {STALL} edits changed nothing; restore the best source, write the note, next function"
        return history, line
    if last["klass"] != entry["klass"]:
        return history, f"progress: class {last['klass']} -> {entry['klass']} (keep this edit if the new class is order-only or rows)"
    if entry["rules"] != last["rules"]:
        better = entry["rules"] < last["rules"]
        return history, (f"progress: rules {last['rules']} -> {entry['rules']} "
                         + ("(BETTER: keep this edit, whatever the percent)" if better else "(worse: undo this edit)"))
    return history, "progress: the rules changed (another pair): keep the edit only if a later step lowers the count"


def render(symbol: str, unit: str, percent: float, d: Diagnosis, progress: str = "", tried: str = "",
           limit: int = MAX_RECIPES) -> list[str]:
    out = [f"{symbol}  ({unit})  {percent:.2f}%  class: {d.klass}", f"  {d.summary}"]
    if progress:
        out.append(progress)
    if tried:
        out.append(tried)
    out += d.lines
    if d.recipes:
        out.append("recipes, in this order (one at a time; stop at the first that works):")
    for k, r in enumerate(d.recipes[:limit], 1):
        out.append(f" {k}. {r.name}: {r.why}")
        out.append(f"      edit: {r.edit}")
        out.append(f"      auto: {r.auto}" if r.auto else "      auto: none (write 2-3 variants, `dk try … --oracle`)")
        out.append(f"      worked when: {r.check}")
        if r.review:
            out.append(f"      review: {r.review}")
    if len(d.recipes) > limit:
        out.append(f" ... {len(d.recipes) - limit} more (`--all`)")
    if d.stop:
        out.append(f"stop rule: {d.stop}")
    return out


# ---- triage: which functions to work first ----------------------------------------------------------------

EASE = ("order-only", "rows", "order+rows", "stuck", "schedule", "shape", "spill")


def triage_key(klass: str, rules: int, recipes: list[Recipe]) -> tuple:
    """Sort key, most workable first: the class, then few rules, then a first recipe a command can try."""
    return (EASE.index(klass) if klass in EASE else len(EASE), rules, 0 if recipes and recipes[0].auto else 1)


def triage_line(symbol: str, unit: str, percent: float, d: Diagnosis) -> str:
    rules = sum(1 for x in d.signature[1:] if "/" in x)
    first = d.recipes[0].name if d.recipes else "-"
    return f"{percent:6.2f}%  {d.klass:<10} rules {rules:<2} first: {first:<18} {symbol}  ({unit})"
