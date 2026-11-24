"""`regs --write`: turn a register-order-only near miss into a source change.

`regs --reach` proves the target's colouring is reachable (forcing the solver's order is exact) but writes
nothing. This compiles the faithful declaration rewrites of declorder.py (every block's scalar and pointer
locals in other orders, lists split, initializers kept in place), focused on the locals the solver's flipped
rules name, each with the compiler oracle when one is configured (ranked like close v2: shape rows, rules
satisfied, values in the wrong register), climbing from the best state for up to `--rounds` rounds. An exact
candidate goes through close's final check (hand-linked, nothing else in the unit worse, no device, judge);
`--apply` writes it into the unit. Exit 0 exact (and judged), 1 none, 2 usage, 3 build error.
"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

from ...core import cbody
from ...core.command import BUILD_ERROR, MISMATCH, OK, USAGE, hint
from .closecmd import Closer, Options
from .declorder import r_decl_order
from .matching import MatchError, resolve_unit


def candidates(closer: Closer, e, prefer: frozenset, seen: set[str], limit: int, shape: bool = False) -> list[tuple[str, str]]:
    """(label, source) of the declaration rewrites of e's function not compiled yet, rule names first; with
    `shape`, first the moves the oracle's diagnosis points at (regdirect, incl. tiermoves at the rules' lines),
    then every tier move in the function."""
    site = closer.site(e)
    if site is None:
        return []
    out: list[tuple[str, str]] = []
    if shape:
        found = closer.proposals(e, set(seen)) if closer.diag is not None else []
        from . import tiermoves
        site2 = closer.site(e)
        found += tiermoves.candidates(site2, None)
        for _kind, label, new in found:
            if new not in seen:
                seen.add(new)
                out.append((label, new))
        out = out[:limit // 2]
        if not getattr(e, "labels", None):
            return out                  # the start's declaration orders are plain `--write`'s: shape first
    site.focus, site.prefer = None, frozenset(prefer)
    for label, edits in r_decl_order(site):
        try:
            new = cbody.apply_edits(e.text, edits)
        except ValueError:
            continue
        if new not in seen:
            seen.add(new)
            out.append((label, new))
    if not shape:
        out.sort(key=lambda lt: not any(n in prefer for n in lt[0].split(": ", 1)[-1].split(", ")[:3]))
    return out[:limit]


def edit_size(old: str, new: str) -> int:
    """Lines an edit adds or removes."""
    import difflib
    return sum(1 for ln in difflib.unified_diff(old.splitlines(), new.splitlines(), n=0, lineterm="")
               if ln[:1] in "+-" and not ln.startswith(("+++", "---")))


def rule_names(closer: Closer) -> frozenset:
    """Names of the locals and parameters in the solver's flipped rules (empty without a v2 oracle)."""
    names = set()
    for r in closer.rules or []:
        if r.get("flip"):
            for k in ("before", "after"):
                n = (r.get(k) or {}).get("name") or ""
                if n and not n.startswith("@"):
                    names.add(n)
    return frozenset(names)


def key_text(e) -> str:
    """A search state's ranking key in words (closecmd.Eval.key): shape rows, rules satisfied, wrong values, %."""
    if getattr(e, "right", None) is None:
        return f"{e.percent:.2f}%"
    return f"shape {e.shape_rows}, sat {e.sat}, wrong {e.wrong}, {e.percent:.2f}%"


def result_line(code: int | None, out: dict) -> str:
    """The one line every `regs --write` run ends with (before its `next:` hint): what it found, in how many
    compiles and seconds. `code` None: the search stopped on an error."""
    n, t = out.get("compiles", 0), f"{out.get('seconds', 0.0):.0f} s"
    cap = " (time cap reached)" if out.get("timed_out") else ""
    if out.get("exact"):
        return f"result: EXACT ({' + '.join(out.get('labels') or [])}) in {n} compiles, {t}"
    if out.get("start") == 100.0 and code == OK:
        return "result: already exact, nothing to do"
    if code is None:
        return f"result: nothing found: the search stopped on an error ({n} compiles, {t})"
    if code == BUILD_ERROR:
        return f"result: nothing found: the start does not compile ({n} compiles, {t})"
    if out.get("best_key"):
        return (f"result: best key found: {out['best_key']} ({' + '.join(out.get('labels') or [])}; start "
                f"{out.get('start_key', '?')}) in {n} compiles, {t}{cap}; not exact")
    return f"result: nothing found in {n} compiles, {t}{cap}"


def write(cfg, unit: dict, symbol: str, text: str, jobs: int = 2, rounds: int = 2, limit: int = 160,
          width: int = 2, say=print, shape: bool = False, verbose: int = 0, computed: bool = False,
          max_seconds: int = 0, out: dict | None = None) -> tuple[int, dict]:
    """(exit code, result) for one function (filled into `out` when given); result["text"] is the judged exact source when found. `shape`
    adds the shape moves for cross-tier and temp/temp rules (regdirect's rows, tiermoves.py). result["seconds"]
    is the wall time, also when the search stops on an error (`run` prints result_line from it)."""
    import time
    t0 = time.monotonic()
    out = {} if out is None else out
    out["compiles"] = 0
    try:
        return _write(cfg, unit, symbol, text, jobs, rounds, limit, width, say, shape, verbose, computed,
                      max_seconds, out)
    finally:
        out["seconds"] = time.monotonic() - t0


def _write(cfg, unit, symbol, text, jobs, rounds, limit, width, say, shape, verbose, computed, max_seconds,
           out: dict) -> tuple[int, dict]:
    shape = shape or computed           # computed = shape + tiercompute.py's rewrites first
    closer = Closer(cfg, unit, symbol, Options(moves="tier-compute" if computed else "directed" if shape else "oracle", jobs=jobs, per_state=limit,
                                               max_seconds=max_seconds),
                    log=lambda s: None)
    out.update(unit=unit["name"], function=symbol)
    try:
        start = closer.evaluate(text, 0)
        if start is None and closer.temps:
            closer.temps = False        # a runner without temp origins for this compiler: plain v2 records
            start = closer.evaluate(text, 0)
        if start is None:
            say("BUILD ERROR or missing function")
            return BUILD_ERROR, out
        out["start"] = start.percent
        if start.percent == 100.0:
            say(f"{symbol}: already exact")
            return OK, out
        if closer.v2:
            closer.diagnose(start)
        prefer = rule_names(closer)
        before, _proof, err = closer.unit_score(text, "before")
        if before is None:
            say("the unit does not compile: " + err[-300:])
            return BUILD_ERROR, out
        say(f"{symbol}  {start.percent:.2f}%" + (f"  rules name: {', '.join(sorted(prefer))}" if prefer else ""))
        beam, seen, best = [start], {text}, start
        for rnd in range(rounds):
            batch: list[tuple[str, str, object]] = []
            for state in beam:
                batch += [(lab, new, state) for lab, new in candidates(closer, state, prefer, seen, limit, shape)]
            if not batch:
                break
            results = closer.evaluate_all([new for _, new, _ in batch])
            ran = sum(1 for r in results if r is not None) if closer.timed_out else len(batch)
            out["compiles"] += ran
            scored = []
            for (lab, new, parent), r in zip(batch, results):
                if r is None:
                    continue
                r.labels = list(getattr(parent, "labels", []) or []) + [lab]
                scored.append(r)
            scored.sort(key=lambda r: (r.key[0], edit_size(text, r.text), r.key))   # the smallest exact edit first
            for r in scored:
                if r.percent != 100.0:
                    break
                verdict, final = closer.final_check(r, text, before)
                if verdict.ok:
                    say(f"  round {rnd + 1}: {ran} compiles: EXACT with {' + '.join(r.labels)}")
                    out.update(exact=True, labels=r.labels, text=final, best=100.0)
                    return OK, out
                say(f"  exact but refused ({' + '.join(r.labels)}): {'; '.join(verdict.reasons)[:300]}")
            if verbose:
                for r in sorted(scored, key=lambda r: r.key)[:verbose]:
                    say(f"    {r.percent:6.2f}%  sat {r.sat}  wrong {r.wrong}  shape {r.shape_rows}  {' + '.join(r.labels)[:150]}")
            if scored and scored[0].key < best.key:
                best = scored[0]
            say(f"  round {rnd + 1}: {ran} compiles, best {best.percent:.2f}%"
                + (f" ({' + '.join(best.labels)})" if getattr(best, "labels", None) else ""))
            if closer.timed_out:
                say(f"  time cap ({max_seconds} s) reached after {out['compiles']} compiles: stopped with the best "
                    f"so far; not every candidate was tried (--max-seconds N to change it, 0 = none)")
                out["timed_out"] = True
                break
            beam, codes = [], set()
            for r in sorted((r for r in scored if r.percent < 100.0), key=lambda r: (r.key[:-1], edit_size(text, r.text))):
                if r.code and r.code in codes:
                    continue                # the same code from another edit: one state is enough
                codes.add(r.code)
                beam.append(r)
                if len(beam) >= width:
                    break
        out.update(exact=False, best=best.percent, labels=getattr(best, "labels", []),
                   best_text=best.text if best is not start else None,
                   best_key=key_text(best) if best is not start and best.key < start.key else None,
                   start_key=key_text(start))
        return MISMATCH, out
    finally:
        shutil.rmtree(closer.work, ignore_errors=True)


def run(cfg, args: argparse.Namespace) -> int:
    from .regs import unit_of_function
    unit_q, symbol = (args.unit, args.function) if args.function else (None, args.unit)
    if not symbol:
        print("usage: dk regs --write [UNIT] FN [--apply]")
        return USAGE
    unit_q = unit_q or unit_of_function(cfg, symbol)
    if unit_q is None:
        print(f"error: {symbol} is not in a declared unit (give the unit: regs --write UNIT FN)")
        return USAGE
    try:
        unit = resolve_unit(cfg, unit_q)
    except MatchError as e:
        print(f"error: {e}")
        return USAGE
    path = Path(args.source) if args.source else cfg.root / unit["metadata"]["source_path"]
    from . import oracle
    if oracle.runner(cfg) is None:
        print(f"error: {oracle.unavailable(cfg)}")
        return USAGE
    text = path.read_text()
    from .jobs import resolve
    code, res = None, {}
    try:
        code, res = write(cfg, unit, symbol, text, jobs=resolve(args.jobs, cfg, cap=2),
                          max_seconds=getattr(args, "max_seconds", 300) or 0, rounds=max(args.rounds, 3) if getattr(args, 'computed', False) else args.rounds,
                          limit=160 if args.limit == 40 else args.limit, shape=getattr(args, "shape", False),
                          computed=getattr(args, "computed", False),
                          width=4 if getattr(args, "computed", False) else 2,
                          verbose=8 if getattr(args, "verbose", False) else 0, out=res)
    finally:
        print(result_line(code, res))
    from ...core.usage import note
    note(unit=unit["name"], function=symbol, score_before=res.get("start"), score_after=res.get("best"),
         compiled=res.get("compiles"))
    if code == OK and res.get("text"):
        if args.apply and not args.source:
            if path.read_text() != text:
                print("  not applied: the source changed during the run")
                return MISMATCH
            path.write_text(res["text"])
            print(f"  applied to {cfg.rel(path)}")
            hint(f"check {unit['name']} --function {symbol} --private", f"save {unit['name']}")
        else:
            hint(f"regs --write {unit['name']} {symbol} --apply")
        return OK
    if code == MISMATCH and args.out and res.get("best_text"):
        Path(args.out).write_text(res["best_text"])
        print(f"  best ({res['best']:.2f}%) written to {args.out}")
        hint(f"close {unit['name']} {symbol} --source {args.out} --moves mix")
        return code
    if code == MISMATCH:
        hint(f"close {unit['name']} {symbol} --moves degree", f"regs --why-temp {unit['name']} {symbol}")
    return code
