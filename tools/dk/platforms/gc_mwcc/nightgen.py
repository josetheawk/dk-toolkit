"""dk night's `gen` stage: exact lifter drafts become morning candidates (never written to src/).

1. `gen --harvest --wip --json F`: the functions of unlinked WIP units that have an exact draft which compiles
   under its own names (the honest count; template instances are left out).
2. Each draft is merge-checked alone in a scratch copy: `gen --unit U --only FN --merge --into SCRATCH`. The
   merge keeps it only when the merged unit compiles, the function is exact there and no function scores lower.
   A merge that had to grow a header is left out (a candidate carries one source file only).
3. Every merge that is exact is written as a candidate in llm-data/candidates/<date>/ (route "gen", kind "lift"),
   the same format `llm-review` shows and `llm-land ID` lands. The judge (`review_candidate`) reads it as the
   morning review will: its category (clean / needs judgment / reject) is counted in the stats; `llm-review`
   lists rejects last and they are never landed.
"""

from __future__ import annotations

import json
import re
import shutil
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from ...core.config import Config

MERGED = re.compile(r"merged (\d+)/(\d+) exact drafts")


def harvest(cfg: Config, work: Path, max_insns: int, run=None) -> dict[str, list[str]]:
    """{unit: [function]}: the exact, writable drafts of the WIP units."""
    out = work / "gen-harvest.json"
    out.unlink(missing_ok=True)
    (run or _run)(cfg, ["gen", "--harvest", "--wip", "--max-insns", str(max_insns), "--json", str(out)], work / "gen.log")
    try:
        data = json.loads(out.read_text())
    except (OSError, ValueError):
        return {}
    return {u: list(f) for u, f in data.items() if isinstance(f, list)}


def _run(cfg: Config, argv: list[str], log: Path) -> int:
    with log.open("a") as fh:
        fh.write(f"\n$ ./dk {' '.join(argv)}  ({time.strftime('%H:%M')})\n")
        fh.flush()
        return subprocess.run([sys.executable, "-m", "tools.dk", *argv], cwd=cfg.root, stdout=fh,
                              stderr=subprocess.STDOUT).returncode


def merge_one(cfg: Config, unit: str, fn: str, scratch: Path, max_insns: int, run=None) -> tuple[str | None, str]:
    """(merged source or None, why not): the draft of `fn` alone, merged into a scratch copy of the unit's source."""
    into = scratch / "merged.cpp"
    for p in (into, scratch / "merged.cpp.include"):
        shutil.rmtree(p, ignore_errors=True) if p.is_dir() else p.unlink(missing_ok=True)
    scratch.mkdir(parents=True, exist_ok=True)
    log = scratch / "merge.log"
    log.unlink(missing_ok=True)
    code = (run or _run)(cfg, ["gen", "--unit", unit, "--only", fn, "--merge", "--into", str(into), "--max-insns",
                               str(max_insns), "--jobs", "1"], log)
    text = log.read_text() if log.is_file() else ""
    if (scratch / "merged.cpp.include").exists():
        return None, "the merge grew a header (a candidate carries one source file)"
    m = MERGED.search(text)
    if code != 0 or not m or m[1] != "1" or not into.is_file():
        why = next((x.strip() for x in text.splitlines() if "left out" in x or x.startswith("error")), "not exact once merged")
        return None, why[:160]
    return into.read_text(), ""


def make_candidate(unit: dict, fn: str, before: str, text: str, size: int, run_id: str) -> dict:
    """The candidate record (llm-review and llm-land read the same fields as for a close or grind candidate)."""
    return {"unit": unit["name"], "source": unit["metadata"]["source_path"], "function": fn, "size": size,
            "kind": "lift", "route": "gen", "origin": "gen", "before": 0.0, "after": 100.0, "before_text": before,
            "text": text, "judge": [], "time": time.strftime("%Y-%m-%d %H:%M"), "run": run_id}


def run_stage(cfg: Config, work: Path, max_insns: int = 32, jobs: int = 4, say=print, run=None,
              resolve=None, sizer=None, reviewer=None, writer=None, limit: int = 0) -> dict:
    """The whole stage. The hooks (`run` for ./dk calls, `resolve` unit -> record, `sizer`, `reviewer`, `writer`)
    exist for the tests; the defaults are the real ones."""
    from .llmgrind import review_candidate, write_candidate
    from .llmtry import data_dir
    from .matching import resolve_unit
    from .tryatoms import size_of
    from .judge import forbidden_rules
    resolve = resolve or (lambda u: resolve_unit(cfg, u))
    sizer = sizer or (lambda unit, fn: size_of(cfg, unit, fn) or 0)
    forbidden = forbidden_rules(cfg) if reviewer is None else ()
    reviewer = reviewer or (lambda rec: review_candidate(rec, forbidden))
    cdir = data_dir(cfg) / "candidates" / time.strftime("%Y-%m-%d")
    writer = writer or (lambda rec: write_candidate(cdir, rec))
    run_id = f"night-gen-{time.strftime('%Y%m%d-%H%M')}"
    found = harvest(cfg, work, max_insns, run)
    todo = [(u, f) for u, fns in found.items() for f in fns]
    if limit:
        todo = todo[:limit]
    stats = {"harvested": len(todo), "units": len(found), "merged": 0, "candidates": 0, "rejected": 0, "not_merged": 0,
             "ids": [], "why": {}, "categories": {}}
    say(f"  gen: {len(todo)} exact drafts in {len(found)} units")
    units: dict[str, dict | None] = {}

    def one(item):
        unit, fn = item
        scratch = work / "gen-scratch" / re.sub(r"\W", "_", f"{unit}_{fn}")[:120]
        try:
            return item, merge_one(cfg, unit, fn, scratch, max_insns, run)
        finally:
            shutil.rmtree(scratch, ignore_errors=True)

    with ThreadPoolExecutor(max_workers=max(1, jobs)) as pool:
        results = list(pool.map(one, todo))
    for (unit, fn), (text, why) in results:
        if text is None:
            stats["not_merged"] += 1
            stats["why"][why[:60]] = stats["why"].get(why[:60], 0) + 1
            continue
        stats["merged"] += 1
        if unit not in units:
            try:
                units[unit] = resolve(unit)
            except Exception:
                units[unit] = None
        u = units[unit]
        if u is None:
            stats["not_merged"] += 1
            continue
        src = cfg.root / u["metadata"]["source_path"]
        before = src.read_text() if src.is_file() else ""
        rec = make_candidate(u, fn, before, text, sizer(u, fn), run_id)
        category, flags = reviewer(rec)                    # the digest shows the category; a reject is never landed
        stats["categories"][category] = stats["categories"].get(category, 0) + 1
        if category == "reject":
            stats["rejected"] += 1
            key = "judge: " + re.sub(r"\d+", "N", flags[0] if flags else "?")[:50]
            stats["why"][key] = stats["why"].get(key, 0) + 1
        stats["ids"].append(writer(rec))
        stats["candidates"] += 1
    (work / "gen-stage.json").write_text(json.dumps(stats, indent=1) + "\n")
    say(f"  gen: {stats['candidates']} candidates written ({stats['categories']}); {stats['not_merged']} drafts not merged")
    return stats
