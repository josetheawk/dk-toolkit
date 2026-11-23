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


def write(cfg, unit: dict, symbol: str, text: str, jobs: int = 2, rounds: int = 2, limit: int = 160,
          width: int = 2, say=print, shape: bool = False, verbose: int = 0, computed: bool = False) -> tuple[int, dict]:
    """(exit code, result) for one function; result["text"] is the judged exact source when found. `shape`
    adds the shape moves for cross-tier and temp/temp rules (regdirect's rows, tiermoves.py)."""
    shape = shape or computed           # computed = shape + tiercompute.py's rewrites first
    closer = Closer(cfg, unit, symbol, Options(moves="tier-compute" if computed else "directed" if shape else "oracle", jobs=jobs, per_state=limit),
                    log=lambda s: None)
    out: dict = {"unit": unit["name"], "function": symbol, "compiles": 0}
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
            out["compiles"] += len(batch)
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
                    say(f"  round {rnd + 1}: {len(batch)} compiles: EXACT with {' + '.join(r.labels)}")
                    out.update(exact=True, labels=r.labels, text=final, best=100.0)
                    return OK, out
                say(f"  exact but refused ({' + '.join(r.labels)}): {'; '.join(verdict.reasons)[:300]}")
            if verbose:
                for r in sorted(scored, key=lambda r: r.key)[:verbose]:
                    say(f"    {r.percent:6.2f}%  sat {r.sat}  wrong {r.wrong}  shape {r.shape_rows}  {' + '.join(r.labels)[:150]}")
            if scored and scored[0].key < best.key:
                best = scored[0]
            say(f"  round {rnd + 1}: {len(batch)} compiles, best {best.percent:.2f}%"
                + (f" ({' + '.join(best.labels)})" if getattr(best, "labels", None) else ""))
            beam, codes = [], set()
            for r in sorted((r for r in scored if r.percent < 100.0), key=lambda r: (r.key[:-1], edit_size(text, r.text))):
                if r.code and r.code in codes:
                    continue                # the same code from another edit: one state is enough
                codes.add(r.code)
                beam.append(r)
                if len(beam) >= width:
                    break
        out.update(exact=False, best=best.percent, labels=getattr(best, "labels", []),
                   best_text=best.text if best is not start else None)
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
    text = path.read_text()
    code, res = write(cfg, unit, symbol, text, jobs=args.jobs or 2, rounds=max(args.rounds, 3) if getattr(args, 'computed', False) else args.rounds,
                      limit=160 if args.limit == 40 else args.limit, shape=getattr(args, "shape", False),
                      computed=getattr(args, "computed", False),
                      width=4 if getattr(args, "computed", False) else 2,
                      verbose=8 if getattr(args, "verbose", False) else 0)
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
