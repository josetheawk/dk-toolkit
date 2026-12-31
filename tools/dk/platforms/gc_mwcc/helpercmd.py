"""dk helpers <unit> [fn,…] | --all: find the small inline helpers the original had and the source lacks.

Every read and float expression of the open functions, and of the unit's small functions they inline, is
moved behind a one-line inline helper (helpermoves.py), one at a time, and the whole unit is scored: about
0.1 s each, no oracle and no model. A right helper shows as several functions rising together, or as an exact one.

Nothing is written to the sources. The names are placeholders, so a hit is a lead: write the helper under
the name its users suggest, use it in every place that reads the same value, and check again. A gain of a
few hundredths with no other support is noise. The best candidates' whole sources are kept in
`build/dk/helpers/<unit>/` to compare with.
"""

from __future__ import annotations

import argparse
import json
import random
import shutil
import time
from concurrent.futures import ThreadPoolExecutor

from ...core import cbody
from ...core.command import BUILD_ERROR, OK, USAGE, Command, hint
from ...core.config import Config
from .climbcmd import Climber
from .helpermoves import KINDS, Types, callees, candidates, headers, roots, with_includes
from .jobs import default_jobs
from .matching import MatchError, resolve_unit
from .trycmd import definition

KEEP = 10


def rank(base: dict[str, float], got: dict[str, float]) -> tuple[int, float, float, dict[str, float]] | None:
    """(new exact functions minus lost ones, summed change, worst change, changes) when any function rose."""
    change = {n: round(got.get(n, 0.0) - p, 3) for n, p in base.items() if abs(got.get(n, 0.0) - p) > 1e-6}
    if not change or max(change.values()) <= 0:
        return None
    exact = sum((got.get(n, 0) >= 100) - (base[n] >= 100) for n in change)
    return exact, round(sum(change.values()), 3), min(change.values()), change


def search(cfg: Config, unit: dict, wanted: list[str], kinds: list[str], low: float, seconds: float, jobs: int) -> dict | None:
    source = unit["metadata"]["source_path"]
    src = (cfg.root / source).read_text()
    climber = Climber(cfg, unit, jobs)
    start = time.time()
    try:
        base = climber.scores(src, "base")
        if base is None:
            return None
        opened = [n for n, p in base.items() if p < 100 and (any(n.startswith(w) for w in wanted) if wanted else p >= low)]
        spans = [s for s in (definition(src, n) for n in opened) if s]
        known = [(f.name, f.head_start, f.close + 1) for f in cbody.functions(src)]
        types = Types(with_includes(src, roots(cfg.root, source)))
        found = list(candidates(src, callees(src, spans, known), kinds, lambda: types,
                                lambda: headers(src, roots(cfg.root, source))).items())
        random.Random(3).shuffle(found)

        def one(item):
            i, (text, label) = item
            if time.time() - start > seconds:
                return "late"
            got = climber.scores(text, f"h{i}")
            if got is None:
                return "error"
            r = rank(base, got)
            return (r, label, text) if r else None
        with ThreadPoolExecutor(jobs) as pool:
            results = list(pool.map(one, enumerate(found)))
    finally:
        climber.close()
    hits = sorted((r for r in results if isinstance(r, tuple)), key=lambda r: (-r[0][0], -r[0][1]))
    return {"unit": unit["name"], "open": len(opened), "tried": len(found) - results.count("late"), "of": len(found),
            "errors": results.count("error"), "seconds": round(time.time() - start), "hits": hits}


def report(cfg: Config, r: dict, top: int) -> None:
    print(f"{r['unit']}: {r['open']} open, {r['tried']} of {r['of']} candidates, {r['errors']} did not compile, {r['seconds']} s")
    out = cfg.root / "build" / "dk" / "helpers" / r["unit"].replace("/", "_")
    shutil.rmtree(out, ignore_errors=True)
    for k, ((exact, total, worst, change), label, text) in enumerate(r["hits"][:top], 1):
        out.mkdir(parents=True, exist_ok=True)
        (out / f"{k}.cpp").write_text(text)
        tag = f"exact {exact:+d}  " if exact else ""
        lost = f"  (worst {worst:+.2f})" if worst < 0 else ""
        names = ", ".join(f"{n} {v:+.2f}" for n, v in sorted(change.items(), key=lambda x: -x[1])[:4])
        print(f"  {k}. {tag}{total:+.2f}{lost}  {label}\n       {names}", flush=True)


def run(cfg: Config, args: argparse.Namespace) -> int:
    kinds = [k.strip() for k in args.kinds.split(",") if k.strip()]
    if not kinds or set(kinds) - set(KINDS):
        print(f"dk helpers: --kinds takes any of {', '.join(KINDS)}")
        return USAGE
    if bool(args.unit) == bool(args.all):
        print("dk helpers: name a unit, or pass --all")
        return USAGE
    jobs = args.jobs or default_jobs(cfg)
    if args.all:
        try:
            rows = json.loads((cfg.root / "build" / cfg.version / "report.json").read_text())["units"]
        except (OSError, ValueError, KeyError):
            print("dk helpers: no report yet (./dk progress --build)")
            return USAGE
        names = [u["name"] for u in rows if any(args.min <= float(f.get("fuzzy_match_percent", 0)) < 100
                                                 for f in u.get("functions", []))]
    else:
        names = [args.unit]
    bad = 0
    for name in names:
        try:
            unit = resolve_unit(cfg, name)
        except MatchError as e:
            print(f"dk helpers: {e}")
            bad += 1
            continue
        r = search(cfg, unit, [w for w in (args.functions or "").split(",") if w], kinds, args.min, args.max_seconds, jobs)
        if r is None:
            print(f"dk helpers: {name} does not compile")
            bad += 1
        elif r["hits"] or not args.all:
            report(cfg, r, args.top)
    hint("try <unit> <fn> VARIANTS.cpp", "check <unit>")
    return BUILD_ERROR if bad and not args.all else OK


def _configure(p: argparse.ArgumentParser) -> None:
    p.add_argument("unit", nargs="?", help="unit (source path or name)")
    p.add_argument("functions", nargs="?", help="symbols or their beginnings, comma separated (default: open ones from --min up)")
    p.add_argument("--all", action="store_true", help="every unit with an open function at --min or more")
    p.add_argument("--kinds", default=",".join(KINDS), help=f"any of {', '.join(KINDS)} (default all)")
    p.add_argument("--min", type=float, default=90, help="lowest percent of an open function to work on (default 90)")
    p.add_argument("--max-seconds", type=float, default=60, help="per unit (default 60)")
    p.add_argument("--top", type=int, default=KEEP, help=f"hits shown and kept (default {KEEP})")
    p.add_argument("--jobs", type=int, default=0, help="parallel compiles (default: idle cores)")


COMMAND = Command("helpers", "matching",
                  "find inline getters and math helpers the source lacks (each tried on the whole unit; writes nothing)", run, _configure)
