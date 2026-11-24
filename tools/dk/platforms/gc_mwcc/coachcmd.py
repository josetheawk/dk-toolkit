"""`dk coach UNIT FN`: one hard function, diagnosed, with a short numbered list of what to try next.

Runs the diagnosis commands a closer would run by hand (`regs --reach`, `regs --why-temp`, `regs --residue`,
the plain diff, `sched` when rows moved; about ten compiles, a few seconds), puts the function in one class
(order-only, order+rows, rows, stuck, schedule, shape, spill) and prints the recipes for that class and for
each flipped rule, most likely first: the exact edit, the dk command that tries it, and how to tell it worked
(coach.py). It also keeps a ledger per function (build/dk/coach/): each run on a changed source says whether
the rules went down, and after three edits with no change it says STOP. Nothing is written to the source.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import tempfile
from pathlib import Path

from ...core.command import BUILD_ERROR, MISMATCH, OK, USAGE, Command, hint
from ...core.config import Config
from . import coach


def gather(cfg: Config, unit: dict, symbol: str, text: str) -> tuple[dict | None, str]:
    """The facts coach.diagnose reads, or (None, error)."""
    from . import residue, schedcmd, schedmodel
    from .regs import _diff, reach_report, residue_report, why_temp_report
    from .reorder import compile_variant
    quiet = lambda s: None
    work = Path(tempfile.mkdtemp(prefix="dk-coach-"))
    try:
        obj, err = compile_variant(cfg, unit, text, work, ("-sym", "on"))
        pair = _diff(cfg, unit, obj, symbol) if obj is not None else None
        if pair is None:
            return None, ("compile failed: " + err[-300:]) if obj is None else f"{symbol} is not in both objects"
        t, o = pair[0]["instructions"], pair[1]["instructions"]
        n = max(len(t), len(o))
        txt = lambda xs: [residue._text(x) for x in xs] + [""] * (n - len(xs))
        facts: dict = {"percent": float(pair[0].get("match_percent", 0.0)), "raw": residue.classify(t, o),
                       "target": txt(t), "ours": txt(o),
                       "cplusplus": not unit["metadata"]["source_path"].endswith(".c")}
        if facts["percent"] == 100.0:
            return facts, ""
        _c, reach = reach_report(cfg, unit, symbol, text, say=quiet)
        facts["reach"] = reach
        facts["aligned"] = "analysis" in reach
        if facts["aligned"]:
            _c, why = why_temp_report(cfg, unit, symbol, text, say=quiet)
            facts["rules"] = why.get("rules") or []
            _c, res = residue_report(cfg, unit, symbol, text, say=quiet)
            facts["forced"], facts["forced_rows"] = res.get("forced"), res.get("rows") or []
        if any(r["class"] == "SCHEDULE" for r in facts["raw"]) and not facts.get("rules"):
            got, _err = schedcmd.records_for(cfg, unit, text, symbol, work / "sched")
            if got is not None:
                facts["sched"] = schedmodel.explain(got[0], symbol, t, o, facts["raw"])
        return facts, ""
    finally:
        shutil.rmtree(work, ignore_errors=True)


def ledger_path(cfg: Config, symbol: str) -> Path:
    from .closecmd import memo_name
    return Path(cfg.root) / "build" / "dk" / "coach" / f"{memo_name(symbol)}.json"


def tried_line(cfg: Config, unit: str, symbol: str) -> str:
    from ...core import attempts
    rows = attempts.load(cfg.root, symbol)
    if not rows:
        return ""
    best = max((float(r.get("percent") or 0.0) for r in rows), default=0.0)
    return (f"tried before: {len(rows)} variant(s), best {best:.2f}% "
            f"(`./dk try {unit} {symbol} --tried` lists them: do not repeat those)")


def run_batch(cfg: Config, path: Path) -> int:
    """`--batch FILE`: one line per function (`UNIT FN` or `FN`), each diagnosed once, most workable first."""
    from .matching import MatchError, resolve_unit
    from .regs import unit_of_function
    rows = []
    entries = [w for w in (ln.split("#")[0].split() for ln in path.read_text().splitlines()) if w]
    print(f"coach batch: {len(entries)} function(s) to diagnose; one line each as it finishes, "
          f"then the list most workable first", flush=True)
    for done, words in enumerate(entries, 1):
        symbol = words[-1]
        unit_q = words[0] if len(words) > 1 else unit_of_function(cfg, symbol)
        try:
            unit = resolve_unit(cfg, unit_q) if unit_q else None
            text = (cfg.root / unit["metadata"]["source_path"]).read_text() if unit else ""
            facts, err = gather(cfg, unit, symbol, text) if unit else (None, "not in a declared unit")
        except (MatchError, OSError, KeyError) as e:
            facts, err = None, str(e)
        if facts is None:
            print(f"[{done}/{len(entries)}]    error    {symbol}: {err[:120]}", flush=True)
            continue
        d = coach.diagnose(facts, unit["name"], symbol)
        rules = sum(1 for x in d.signature[1:] if "/" in x)
        tline = coach.triage_line(symbol, unit["name"], facts["percent"], d)
        rows.append((coach.triage_key(d.klass, rules, d.recipes), tline))
        print(f"[{done}/{len(entries)}] {tline.strip()}", flush=True)
    for _key, line in sorted(rows):
        print(line)
    print(f"{len(rows)} function(s), most workable first: order-only with one rule, then rows; leave stuck, "
          f"schedule and spill for last")
    hint("coach UNIT FN")
    return OK


def run(cfg: Config, args: argparse.Namespace) -> int:
    from .matching import MatchError, resolve_unit
    from .oracle import runner, unavailable
    from .regs import unit_of_function
    if args.batch:
        if runner(cfg) is None:
            print(f"error: {unavailable(cfg)}")
            return USAGE
        return run_batch(cfg, Path(args.batch))
    unit_q, symbol = (args.unit, args.function) if args.function else (None, args.unit)
    if not symbol:
        print("usage: dk coach [UNIT] FN")
        return USAGE
    if runner(cfg) is None:
        print(f"error: {unavailable(cfg)}")
        return USAGE
    unit_q = unit_q or unit_of_function(cfg, symbol)
    try:
        unit = resolve_unit(cfg, unit_q) if unit_q else None
    except MatchError as e:
        print(f"error: {e}")
        return USAGE
    if unit is None:
        print(f"error: {symbol} is not in a declared unit (give the unit: dk coach UNIT FN)")
        return USAGE
    path = Path(args.source) if args.source else cfg.root / unit["metadata"]["source_path"]
    text = path.read_text()
    facts, err = gather(cfg, unit, symbol, text)
    if facts is None:
        print(f"error: {err}")
        return BUILD_ERROR
    d = coach.diagnose(facts, unit["name"], symbol)
    progress = ""
    if not args.no_ledger and d.klass != "exact":
        lp = ledger_path(cfg, symbol)
        try:
            history = json.loads(lp.read_text())
        except (OSError, ValueError):
            history = []
        history, progress = coach.ledger_step(history, hashlib.sha1(text.encode()).hexdigest()[:16], d, facts["percent"])
        lp.parent.mkdir(parents=True, exist_ok=True)
        lp.write_text(json.dumps(history[-20:]))
    tried = tried_line(cfg, unit["name"], symbol)
    for line in coach.render(symbol, unit["name"], facts["percent"], d, progress, tried,
                             limit=99 if args.all else coach.MAX_RECIPES):
        print(line)
    if args.json:
        Path(args.json).write_text(json.dumps({"unit": unit["name"], "function": symbol, "percent": facts["percent"],
                                               "class": d.klass, "summary": d.summary, "signature": d.signature,
                                               "recipes": [r.__dict__ for r in d.recipes], "stop": d.stop}, indent=1) + "\n")
    from ...core.usage import note
    note(unit=unit["name"], function=symbol, score_before=facts["percent"], klass=d.klass)
    if d.klass == "exact":
        hint(f"check {unit['name']} --private", f"save {unit['name']} --note …")
        return OK
    hint(f"try {unit['name']} {symbol} VARIANTS --oracle", f"coach {unit['name']} {symbol}")
    return MISMATCH


def _configure(p: argparse.ArgumentParser) -> None:
    p.add_argument("unit", nargs="?", help="unit (source path or name); optional when the function is unique")
    p.add_argument("function", nargs="?", help="function symbol, as dk check lists it")
    p.add_argument("--batch", metavar="FILE", help="triage: diagnose every function listed in FILE (`UNIT FN` or "
                   "`FN` per line) once and print one line each, most workable first (no ledger)")
    p.add_argument("--all", action="store_true", help=f"every recipe (default: the first {coach.MAX_RECIPES})")
    p.add_argument("--source", help="diagnose this file instead of the unit's source (a variant's whole unit text)")
    p.add_argument("--json", help="write the diagnosis and recipes as JSON")
    p.add_argument("--no-ledger", action="store_true", help="do not record this run in the progress ledger")


COMMAND = Command("coach", "matching", "one hard function: diagnosis class, the flipped rules, and a numbered list "
                  "of recipes to try in order, with a stop rule (needs the oracle runner)", run, _configure)
