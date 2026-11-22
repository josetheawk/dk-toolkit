"""dk close --queue: the CPU enumerator over `dk route`'s open queue, before any model or agent grind.

Every open function that has a near miss (>= --min %), is not frozen (the LoRA-2 gate and near-samples:
gate.py, `route`'s `frozen` worker), not blocked, not in a benchmark or held-out unit and not
being edited in another worktree, gets `close` with the rewrite table and a compile budget. Functions of
the --first pairs, then functions whose unit has no other open function, then the largest
(--order points; --order size: <= --small bytes first, closest first), up to --max-size; a function run before on
the same source with the same move set (close-queue-seen.json) is skipped (--again runs it). A judged-exact result becomes a
candidate in llm-data/candidates/<date>/ (`llm-grind`'s format, route `close-table`), never applied:
`llm-review <date>` and `llm-land ID` take it from there. The state file makes a night resumable; the
frontier memo (build/dk/close/<fn>.json) makes the next night skip what this one compiled.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
from pathlib import Path

from ...core.command import OK, USAGE
from ...core.config import Config

STATE = "close-queue-state.json"
SKIP_WORKERS = ("frozen", "blocked")
SKIP_CLASSES = ("sinit", "unit-data", "fresh")


def queue_rows(rows: list[dict], frozen, exclude_units: set[str], extra_skip: set[tuple[str, str]],
               minimum: float, small: int, max_size: int) -> list[dict]:
    """The work list, in order: <= small bytes first (closest first, then smaller), then the rest."""
    out = []
    for r in rows:
        key = (r["unit"], r["function"])
        if r.get("worker") in SKIP_WORKERS or r.get("frozen") or key in frozen or key in extra_skip \
                or r.get("class") in SKIP_CLASSES or r["unit"] in exclude_units:
            continue
        if r["function"].startswith(("@", "__sinit")) or not minimum <= (r.get("fuzzy") or 0.0) < 100.0:
            continue
        if not 8 <= r["size"] <= max_size:
            continue
        out.append(r)
    out.sort(key=lambda r: (r["size"] > small, -(r.get("fuzzy") or 0.0), r["size"], r["address"]))
    return out


SEEN = "close-queue-seen.json"       # (unit:fn) -> signature of (unit source, move set) of its last run
LAST = "close-queue-last.json"       # the last run's summary (points found per hour: dk night's report)
MOVE_FILES = ("closecmd.py", "rewrites.py", "sourcemoves.py", "oracle.py", "ranksolve.py", "blockorders.py",
              "degmoves.py", "regdirect.py", "judge.py", "mathguard.py")


def moveset_version(moves: str) -> str:
    """A hash of the move generators' code and the run's settings (--moves mode, budget, beam): a function is
    worth another run on the same source only when this changes."""
    h = hashlib.sha1(moves.encode())
    here = Path(__file__).parent
    for name in MOVE_FILES:
        try:
            h.update((here / name).read_bytes())
        except OSError:
            pass
    return h.hexdigest()[:12]


def signature(source_text: str, moveset: str) -> str:
    return hashlib.sha1((moveset + "\0" + source_text).encode()).hexdigest()[:16]


def open_counts(report: dict | None) -> dict[str, int]:
    """unit -> its open functions (report.json), to find the units one function from linking."""
    out = {}
    for u in (report or {}).get("units") or []:
        out[u.get("name", "")] = sum(1 for f in u.get("functions") or [] if (f.get("fuzzy_match_percent") or 0.0) < 100.0)
    return out


def order_points(items: list[dict], first: set[tuple[str, str]], opens: dict[str, int]) -> list[dict]:
    """Expected points first: the --first pairs (register-order-only: exact once the colours are forced), then
    within each group the functions whose unit has no other open function (closing it links the unit), then the
    largest (points scale with the bytes; every function gets the same compile budget)."""
    return sorted(items, key=lambda r: ((r["unit"], r["function"]) not in first, opens.get(r["unit"], 2) != 1,
                                        -r["size"], r["address"]))


def points_summary(rows: list[dict], total_code: float | None, jobs: int) -> dict:
    """Points found by a run (judged-exact functions' bytes as a percent of all code) per wall and CPU hour."""
    secs = sum(r.get("secs") or 0.0 for r in rows)
    found = sum(r.get("size") or 0 for r in rows if r.get("exact"))
    pts = 100.0 * found / total_code if total_code else 0.0
    hours = secs / 3600
    return {"functions": len(rows), "exact": sum(1 for r in rows if r.get("exact")), "bytes": found,
            "points": round(pts, 4), "hours": round(hours, 3), "jobs": jobs,
            "per_hour": round(pts / hours, 4) if hours else 0.0,
            "per_cpu_hour": round(pts / (hours * jobs), 4) if hours and jobs else 0.0}


def read_skip(paths: list[str]) -> set[tuple[str, str]]:
    """[unit, fn] pairs from skip files: a list of pairs, {"functions": [...]} or records with unit/function."""
    from .closecmd import read_pairs
    out: set[tuple[str, str]] = set()
    for p in paths:
        path = Path(p).expanduser()
        if path.is_file():
            out |= set(read_pairs(json.loads(path.read_text())))
    return out


def run_queue(cfg: Config, args: argparse.Namespace, opts) -> int:
    from . import route
    from .closecmd import close_one
    from .gate import frozen_keys
    from .llmgrind import busy_sources, write_candidate
    from .llmtry import data_dir, never_train
    from .matching import MatchError, resolve_unit
    rows = route.table(cfg, 80.0, 2, None, "")
    if rows is None:
        print("error: no objdiff report yet (./dk build)")
        return USAGE
    ddir = data_dir(cfg)
    busy = busy_sources(cfg)
    frozen = frozen_keys(cfg)
    thaw = tuple(t for t in (getattr(args, "thaw", "") or "").split(",") if t)
    if thaw:                                              # CPU only; datasets keep filtering them (gate.never)
        from . import unlock
        rows = unlock.annotate(rows, route.unlock_ranking(cfg, rows, thaw))
        from ...core.frozen import FrozenMap
        frozen = FrozenMap({k: v for k, v in frozen.items() if v not in thaw})
    items = queue_rows(rows, frozen, never_train(cfg)[0], read_skip(args.skip_list or []),
                       args.min, args.small, args.max_size)
    classes = {c for c in (getattr(args, "only_class", "") or "").split(",") if c}
    if classes:                                           # e.g. near-register for `--moves degree`
        items = [r for r in items if r.get("class") in classes]
    first = read_skip(getattr(args, "first", None) or [])
    if getattr(args, "order", "points") == "points":
        from ...core.progress import load_report
        report = load_report(cfg)
        items = order_points(items, first, open_counts(report))
    elif first:                                           # e.g. `regs --residue`'s register-order-only functions
        items = [r for r in items if (r["unit"], r["function"]) in first] + \
                [r for r in items if (r["unit"], r["function"]) not in first]
    only = read_skip(getattr(args, "only", None) or [])
    if only:                                              # a mark's fixed list (e.g. a past night's functions)
        items = [r for r in items if (r["unit"], r["function"]) in only]
    if args.sample:
        items = items[:args.sample]
    state_path = ddir / STATE
    state = json.loads(state_path.read_text()) if args.resume and state_path.is_file() else {}
    if not state:
        state = {"run": f"close-queue-{time.strftime('%Y%m%d-%H%M')}", "date": time.strftime("%Y-%m-%d"), "done": {}}
    cdir = ddir / "candidates" / state["date"]
    log_path = ddir / f"{state['run']}.jsonl"
    until = 0.0
    if args.until:
        hh, mm = (int(x) for x in args.until.split(":"))
        t = time.localtime()
        until = time.mktime((t.tm_year, t.tm_mon, t.tm_mday, hh, mm, 0, 0, 0, -1))
        if until <= time.time():
            until += 86400
    seen_path = ddir / SEEN
    try:
        seen = json.loads(seen_path.read_text()) if seen_path.is_file() else {}
    except ValueError:
        seen = {}
    moveset = moveset_version(f"{opts.moves}/{opts.budget}/{opts.width}/{opts.depth}")   # a bigger budget may run again
    again = getattr(args, "again", False)
    repeats = 0
    run_rows: list[dict] = []
    print(f"{len(items)} function(s) in the queue ({len(busy)} source(s) busy elsewhere; frozen, blocked, "
          f"benchmark and held-out units left out); run {state['run']}, candidates to {cdir}", flush=True)
    found = 0
    with log_path.open("a") as fh:
        for k, r in enumerate(items, 1):
            key = f"{r['unit']}:{r['function']}"
            if key in state["done"]:
                continue
            if until and time.time() >= until:
                print("stop time reached", flush=True)
                break
            if (ddir / "close-queue.stop").exists():
                print("stop file found (llm-data/close-queue.stop)", flush=True)
                break
            try:
                unit = resolve_unit(cfg, r["unit"])
            except MatchError as e:
                state["done"][key] = {"result": "error", "why": str(e)}
                continue
            if k % 10 == 0:
                busy = busy_sources(cfg)                         # another agent may start on a source tonight
            if unit["metadata"]["source_path"] in busy:
                print(f"[{k}/{len(items)}] {r['function']}: source busy in another worktree, skipped", flush=True)
                continue
            src = cfg.root / unit["metadata"]["source_path"]
            before_text = src.read_text()
            sig = signature(before_text, moveset)
            if seen.get(key) == sig and not again:          # same source, same moves: the result would be the same
                repeats += 1
                continue
            print(f"[{k}/{len(items)}] {r['unit']} {r['function']} {r['size']} B {r.get('fuzzy', 0):.2f}% [{r['class']}]",
                  flush=True)
            try:
                res = close_one(cfg, unit, r["function"], opts, False, log=lambda *_: None)
            except Exception as e:                        # one function's crash (a move's bug) never ends the night
                import traceback
                where = traceback.extract_tb(e.__traceback__)[-1]
                why = f"crash: {type(e).__name__}: {e} ({Path(where.filename).name}:{where.lineno})"
                print(f"    {why}", flush=True)
                fh.write(json.dumps({"kind": "close-queue", "unit": r["unit"], "function": r["function"],
                                     "size": r["size"], "class": r["class"], "error": why,
                                     "time": time.strftime("%Y-%m-%d %H:%M")}) + "\n")
                state["done"][key] = {"error": why}
                continue
            out = {"kind": "close-queue", "unit": r["unit"], "function": r["function"], "size": r["size"],
                   "class": r["class"], "start": res.start, "best": res.best, "exact": res.exact, "compiles": res.compiles,
                   "secs": round(res.secs, 1), "labels": res.labels, "rules": res.rules, "rejected": res.reasons[:3],
                   "error": res.error, "time": time.strftime("%Y-%m-%d %H:%M")}
            if res.exact and res.text:
                if src.read_text() != before_text:                # the source moved under us: not a clean candidate
                    out["error"] = "source changed during the search"
                else:
                    out["id"] = write_candidate(cdir, {
                        "unit": r["unit"], "source": cfg.rel(src), "function": r["function"], "size": r["size"],
                        "kind": "register" if r["class"] == "near-register" else "shape", "route": "close-table",
                        "before": res.start, "after": 100.0, "labels": res.labels, "rules": res.rules,
                        "before_text": before_text, "text": res.text, "judge": [], "time": out["time"], "run": state["run"],
                        **({"review": list(res.review)} if res.review else {})})
                    out["review"] = res.review[0] if res.review else None
                    found += 1
            print(f"    {'EXACT (' + str(out.get('review')) + ') -> candidate ' + out['id'] if out.get('id') else out['error'] or f'best {res.best:.2f}%'}"
                  f" ({res.compiles} compiles, {res.secs:.0f} s)", flush=True)
            fh.write(json.dumps(out) + "\n")
            fh.flush()
            run_rows.append(out)
            if not out["error"]:
                seen[key] = sig
                tmp = seen_path.with_suffix(".tmp")
                tmp.write_text(json.dumps(seen, indent=0))
                os.replace(tmp, seen_path)
            state["done"][key] = {x: out.get(x) for x in ("exact", "best", "id", "compiles", "error")}
            tmp = state_path.with_suffix(".tmp")
            tmp.write_text(json.dumps(state, indent=1))
            os.replace(tmp, state_path)
    from ...core.progress import load_report
    from .jobs import resolve
    measures = (load_report(cfg) or {}).get("measures") or {}
    summary = {"run": state["run"], "moves": opts.moves, "moveset": moveset, "skipped_repeats": repeats,
               **points_summary(run_rows, float(measures.get("total_code") or 0) or None, resolve(opts.jobs, cfg))}
    (ddir / LAST).write_text(json.dumps(summary, indent=1) + "\n")
    print(f"points found: {summary['points']:.3f} in {summary['hours']:.2f} h ({summary['per_hour']:.3f} per hour, "
          f"{summary['per_cpu_hour']:.4f} per CPU-hour at {summary['jobs']} jobs); {repeats} function(s) skipped: "
          "same source and move set as their last run (--again runs them)", flush=True)
    done = [v for v in state["done"].values() if v.get("exact") is not None]
    print(f"queue: {sum(1 for v in done if v.get('exact'))} exact of {len(done)} worked this run ({found} new now); "
          f"log {log_path}; review with ./dk llm-review {state['date']}", flush=True)
    return OK
