"""`dk llm-review --device-audit`: the landed sources against the judge's call devices, listed for a ruling.

Two shapes the judge refuses in a candidate (judge.rerouted_calls, judge.call_casts_by_text / same_type_casts)
may already sit in landed code, from before the rule:
- a forwarding inline: an `inline` function of the unit's source whose body is one call passing exactly its
  parameters on (judge.forwarding_inlines), with the functions that call it;
- a cast of a call's result to the type the call already returns: every cast in a function body whose operand
  is a call, settled by the compiler (judgeaudit.same_type_casts: one compile per unit when there is none, then
  halving), and each confirmed one compiled again without the cast: "changes the code" or "no effect".

Nothing is changed: rows go to a Markdown list (default llm-data/device-audit.md beside the main checkout) for a
person to rule on. Rows name files, lines and functions; the casts' text is the source's own (no asm, no bytes).
"""

from __future__ import annotations

import shutil
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from ...core import cbody
from . import judge, judgeaudit, llmtry


def wrappers(src: str) -> list[dict]:
    """Forwarding inlines of one source: name, callee, 1-based line, and the functions that call it."""
    found = judge.forwarding_inlines(src)
    if not found:
        return []
    out = []
    funcs = cbody.functions(src)
    for f in funcs:
        short = f.name.split("::")[-1]
        if short not in found:
            continue
        callers = []
        for g in funcs:
            if g is f:
                continue
            try:
                body = cbody.parse_body(src, g.open, cbody.type_names(src))
            except cbody.ParseError:
                continue
            n = judge._calls_of(src, body, short)
            if n:
                callers.append(f"{g.name} ({n})")
        out.append({"wrapper": f.name, "callee": found[short], "line": cbody.line_of(src, f.head_start) + 1,
                    "callers": callers})
    return out


def call_casts(src: str) -> list[tuple[cbody.Expr, str, str, str]]:
    """(cast, type, operand, function) for every cast in a function body whose operand is a call."""
    out = []
    for f in cbody.functions(src):
        try:
            body = cbody.parse_body(src, f.open, cbody.type_names(src))
        except (cbody.ParseError, RecursionError):
            continue
        for e, t, op in judgeaudit._casts(src, body):
            if judge._unparen(e.kids[0]).kind == "call":
                out.append((e, t, op, f.name))
    return out


def audit_unit(cfg, u: dict, compile_casts: bool = True) -> list[dict]:
    from .reorder import compile_variant
    path = u["metadata"].get("source_path", "")
    source = cfg.root / path
    if not path or not source.is_file():
        return []
    src = source.read_text(errors="replace")
    rows = [{"kind": "forwarding inline", "unit": u["name"], "source": path, **w} for w in wrappers(src)]
    casts = call_casts(src)
    if not casts or not compile_casts:
        return rows + [{"kind": "call-result cast (not compiled)", "unit": u["name"], "source": path,
                        "line": cbody.line_of(src, e.start) + 1, "function": fn,
                        "cast": f"({' '.join(t.split())}){' '.join(op.split())[:80]}"} for e, t, op, fn in casts]
    work = cfg.root / llmtry.LLM_DIR / "work" / f"devaudit_{abs(hash(u['name'])) % 10**8}"

    def compiles(text: str) -> bool:
        d = work / "c"
        try:
            return compile_variant(cfg, u, text, d)[0] is not None
        finally:
            shutil.rmtree(d, ignore_errors=True)
    try:
        if not compiles(src):
            return rows + [{"kind": "unit does not compile", "unit": u["name"], "source": path, "line": 0}]
        fn_of = {id(e): fn for e, _t, _op, fn in casts}
        hits = judgeaudit.same_type_casts(src, [(e, t, op) for e, t, op, _fn in casts], compiles,
                                          source.suffix != ".c")
        probes, start = {}, {}
        for e, t, op in hits:
            fn = fn_of[id(e)]
            if fn not in probes:
                probes[fn] = judge.unit_probe(cfg, u, fn, work / "p")
                start[fn] = probes[fn](src)
            bare = probes[fn](cbody.apply_edits(src, [(e.start, e.end, f"({op})")]))
            effect = ("does not compile without it" if bare is None else "no effect" if bare == start[fn]
                      else f"changes the code ({start[fn]:.2f}% with it, {bare:.2f}% without)")
            rows.append({"kind": "call-result cast", "unit": u["name"], "source": path,
                         "line": cbody.line_of(src, e.start) + 1, "function": fn,
                         "cast": f"({' '.join(t.split())}){' '.join(op.split())[:80]}", "effect": effect})
        return rows
    finally:
        shutil.rmtree(work, ignore_errors=True)


def _one(job) -> list[dict]:
    try:
        return audit_unit(*job)
    except Exception as e:                      # one bad unit must not stop the audit
        return [{"kind": "could not audit", "unit": job[1]["name"], "source": job[1]["metadata"].get("source_path", ""),
                 "line": 0, "why": str(e)[:200]}]


def render(rows: list[dict], head: str) -> list[str]:
    wraps = [r for r in rows if r["kind"] == "forwarding inline"]
    casts = [r for r in rows if r["kind"].startswith("call-result cast")]
    other = [r for r in rows if r not in wraps and r not in casts]
    out = [f"# Device audit of landed sources (HEAD {head})", "",
           "`dk llm-review --device-audit`: for a ruling, nothing changed. A forwarding inline only passes its "
           "parameters on; a call-result cast casts a call's result to the type it already returns "
           "(compiler-confirmed). The judge refuses both in new candidates.", "",
           f"## Forwarding inlines ({len(wraps)})", "", "| source:line | inline | forwards to | called by |",
           "|---|---|---|---|"]
    out += [f"| {r['source']}:{r['line']} | `{r['wrapper']}` | `{r['callee']}` | "
            f"{', '.join(r['callers']) or '(no caller in the file)'} |" for r in wraps]
    out += ["", f"## Casts of a call's result to its own type ({len(casts)})", "",
            "| source:line | function | cast | without the cast |", "|---|---|---|---|"]
    out += [f"| {r['source']}:{r['line']} | `{r['function']}` | `{r['cast']}` | {r.get('effect', 'not compiled')} |"
            for r in casts]
    if other:
        out += ["", f"## Not audited ({len(other)})", ""]
        out += [f"- {r['source'] or r['unit']}: {r['kind']}" + (f": {r['why']}" if r.get("why") else "") for r in other]
    return out + [""]


def run_device_audit(cfg, jobs: int = 4, only: str = "", out: str = "", compile_casts: bool = True,
                     say=print) -> list[dict]:
    from .matching import load_objdiff_units
    units = [u for u in load_objdiff_units(cfg) if (not only or only in u["name"])
             and u["metadata"].get("source_path", "").startswith("src/")]
    with ProcessPoolExecutor(max_workers=max(1, jobs)) as pool:
        rows = [r for rs in pool.map(_one, [(cfg, u, compile_casts) for u in units]) for r in rs]
    rows.sort(key=lambda r: (r["kind"], r["source"], r["line"]))
    path = Path(out) if out else llmtry.data_dir(cfg) / "device-audit.md"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(render(rows, llmtry._git(cfg, "rev-parse", "--short", "HEAD").strip())))
    kinds = {}
    for r in rows:
        kinds[r["kind"]] = kinds.get(r["kind"], 0) + 1
    say(f"{len(units)} unit sources: " + (", ".join(f"{k} {v}" for k, v in sorted(kinds.items())) or "nothing found"))
    say(f"list: {path}")
    return rows
