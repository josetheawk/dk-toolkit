"""dk night: the unattended night, deterministic tools only (no agent, no Claude).

Steps, each an ordinary `./dk` command with its own log under build/dk/night/<date>/:
  0. worktree sync            in a dk worktree, merge the shared branch's landings first (stale sources waste the
                               night: the queue would re-find what was landed today); stop if the merge is refused
  1. doctor                    stop on any FAIL (a missing tool or model would waste the night)
  2. next --ready              the units that already score MATCH, listed (accepting them is morning work)
  3. gen stage                 nightgen.py: every exact lifter draft that compiles under its own names is merge-checked
                               alone in a scratch copy; the exact, judge-clean ones become candidates (route "gen")
  4. close-data --census       the data sections open per WIP unit (a count for the morning, nothing applied)
  5. regs --residue --class C  only with --regorder (that search found nothing on a mature project)
  6. close --queue --moves mix small near-misses only (--max-size, default 0x200), up to --until; judged exacts
                               become candidates, never applied
  7. llm-grind (opt-in)        only with --lora MODEL (the GPU runs only when the owner asks for it)
  8. llm-review DATE           pre-review of the night's candidates into digest.md
Then build/dk/night/<date>.md: what ran, candidates found, the commands to land them. Nothing is committed.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

from ...core.command import OK, USAGE, Command, hint
from ...core.config import Config

FRESH_HOURS = 20
CLASSES = ("near-register", "giant")


def _dk(cfg: Config, argv: list[str], log: Path) -> int:
    with log.open("a") as fh:
        fh.write(f"\n$ ./dk {' '.join(argv)}  ({time.strftime('%H:%M')})\n")
        fh.flush()
        return subprocess.run([sys.executable, "-m", "tools.dk", *argv], cwd=cfg.root, stdout=fh,
                              stderr=subprocess.STDOUT).returncode


def first_list(paths: list[Path], out: Path) -> int:
    """Functions exact once the target colours are forced, from residue census files, as [unit, fn] pairs."""
    pairs = []
    for p in paths:
        try:
            pairs += [[r["unit"], r["function"]] for r in json.loads(p.read_text())
                      if r.get("forced") == 100.0 or r.get("forced_linked")]
        except (OSError, ValueError, KeyError):
            continue
    out.write_text(json.dumps(pairs) + "\n")
    return len(pairs)


def register_order_only(cfg: Config) -> set[tuple[str, str]]:
    """(unit, function) pairs exact once the target colours are forced, from the main checkout's census files
    (build/dk/night/residue-*.json); empty when no census has run."""
    from .objcache import main_root
    out: set[tuple[str, str]] = set()
    for p in sorted((main_root(cfg) / "build" / "dk" / "night").glob("residue-*.json")):
        try:
            out |= {(r["unit"], r["function"]) for r in json.loads(p.read_text())
                    if r.get("forced") == 100.0 or r.get("forced_linked")}
        except (OSError, ValueError, KeyError, TypeError):
            continue
    return out


def candidates_of(ddir: Path, date: str) -> list[dict]:
    cdir = ddir / "candidates" / date
    out = []
    for p in sorted(cdir.glob("*.json")) if cdir.is_dir() else []:
        try:
            rec = json.loads(p.read_text())
        except (OSError, ValueError):
            continue
        if isinstance(rec, dict) and rec.get("function"):
            out.append(rec)
    return out


GEN_ONLY = "gen"


def _jobs(cfg: Config) -> int:
    from .jobs import resolve
    return max(1, min(4, resolve(None, cfg)))


def run(cfg: Config, args: argparse.Namespace) -> int:
    from .llmtry import data_dir
    from .oracle import runner
    if args.only != GEN_ONLY and not args.until:
        print("error: --until HH:MM is needed (except with --only gen)")
        return USAGE
    date = time.strftime("%Y-%m-%d")
    night = cfg.root / "build" / "dk" / "night"
    work = night / date
    work.mkdir(parents=True, exist_ok=True)
    log = work / "night.log"
    steps: list[tuple[str, str]] = []

    def step(name: str, argv: list[str]) -> int:
        code = _dk(cfg, argv, log)
        steps.append((name, f"exit {code}"))
        print(f"  {name}: exit {code}", flush=True)
        return code

    print(f"night {date}: logs in {cfg.rel(work)}", flush=True)
    from ...core.landing import meta, sync
    if meta(cfg.root) is not None:
        ok, detail = sync(cfg.root)
        steps.append(("worktree sync", "ok" if ok else "refused"))
        print(f"  worktree sync: {detail.splitlines()[0] if detail else ('ok' if ok else 'refused')}", flush=True)
        if not ok:
            print("the worktree could not take the shared branch's landings; resolve that first")
            return USAGE
    from .objcache import prune
    gone = prune(cfg)                                       # the compile cache stays under its size cap (DK_OBJCACHE_MB)
    steps.append(("compile cache prune", f"{gone} entries removed"))
    print(f"  compile cache: {gone} old entries removed", flush=True)
    if step("doctor", ["doctor"] + (["--model", args.lora] if args.lora else [])) != OK:
        print(f"doctor failed: see {cfg.rel(log)}; nothing else ran")
        return USAGE
    oracle = runner(cfg) is not None
    only_gen = args.only == GEN_ONLY
    if not only_gen:
        step("next --ready (list only)", ["next", "--ready"])
    gen_stats = None
    if not args.no_gen:
        from . import nightgen
        gen_stats = nightgen.run_stage(cfg, work, args.gen_insns, _jobs(cfg), say=lambda m: print(m, flush=True),
                                       limit=args.gen_limit)
        steps.append(("gen stage", f"{gen_stats['candidates']} candidates of {gen_stats['harvested']} exact drafts "
                      f"({gen_stats['rejected']} judge-rejected, {gen_stats['not_merged']} not merged)"))
    n_first = 0
    if not only_gen:
        step("close-data --census", ["close-data", "--census"])
        census = []
        for klass in (c for c in args.classes.split(",") if c) if args.regorder else ():
            path = work.parent / f"residue-{klass}.json"
            if oracle and not args.no_census and not (path.is_file() and time.time() - path.stat().st_mtime < FRESH_HOURS * 3600):
                step(f"residue census {klass}", ["regs", "--residue", "--class", klass, "--json", str(path)])
            if path.is_file():
                census.append(path)
        first = work / "register-order-only.json"
        n_first = first_list(census, first)
        queue = ["close", "--queue", "--until", args.until, "--max-size", str(args.max_size), "--moves", "mix"]
        if census:
            queue += ["--first", str(first)]                # every generator in turn; the oracle's key ranks when it answers
        step(f"close --queue (<= {args.max_size:#x} bytes; {n_first} register-order-only first)", queue)
    if args.lora and not only_gen:
        step("llm-grind (GPU)", ["llm-grind", "--until", args.until, "--model", args.lora])
    try:
        if only_gen:
            raise OSError
        last = json.loads((data_dir(cfg) / "close-queue-last.json").read_text())
        steps.append(("close --queue points", f"{last['run']}: {last['points']:.3f} points from {last['exact']} exact of "
                      f"{last['functions']} in {last['hours']:.2f} h: {last['per_cpu_hour']:.4f} per CPU-hour "
                      f"({last['jobs']} jobs); {last['skipped_repeats']} repeats skipped"))
    except (OSError, ValueError, KeyError):
        pass
    found = candidates_of(data_dir(cfg), date)
    if found:
        step("llm-review", ["llm-review", date])
    lines = [f"# Night {date}", "", f"oracle: {'yes' if oracle else 'no (close --moves mix ranks by fuzzy %)'}; "
             f"register-order-only functions first: {n_first}", "", "| step | result |", "|---|---|"]
    lines += [f"| {name} | {res} |" for name, res in steps]
    lines += ["", f"candidates: {len(found)} (llm-data/candidates/{date}/)"]
    lines += [f"- {c.get('id', '?')}: {c.get('unit')} {c.get('function')} {c.get('before', 0):.2f}% -> "
              f"{c.get('after', 0):.0f}% ({c.get('route', '')}, review {', '.join(map(str, c.get('review') or [])) or '-'})"
              for c in found[:40]]
    if found:
        lines += ["", f"Next: read llm-data/candidates/{date}/digest.md, then `./dk llm-review {date} --approve ID…` "
                      "and `./dk llm-land ID…`."]
    (night / f"{date}.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    hint(f"llm-review {date}" if found else "status")
    return OK


def _configure(p: argparse.ArgumentParser) -> None:
    p.add_argument("--until", default="", metavar="HH:MM", help="stop time for the queue (and the grind); needed unless --only gen")
    p.add_argument("--only", choices=[GEN_ONLY], help="run only the gen stage (candidates, nothing applied)")
    p.add_argument("--no-gen", action="store_true", help="skip the gen stage")
    p.add_argument("--gen-insns", type=int, default=32, help="largest draft the gen stage tries, in instructions (default 32)")
    p.add_argument("--gen-limit", type=int, default=0, help="the gen stage merge-checks at most this many drafts (0: all)")
    p.add_argument("--regorder", action="store_true",
                   help="also run the register-order-only census and search those first (off by default: it has stopped finding functions on a mature project)")
    p.add_argument("--classes", default=",".join(CLASSES),
                   help=f"route classes for the residue census (default {','.join(CLASSES)})")
    p.add_argument("--max-size", type=int, default=0x200, help="largest function the close queue tries (default 0x200: small near-misses)")
    p.add_argument("--no-census", action="store_true", help="reuse the last census files whatever their age")
    p.add_argument("--lora", metavar="MODEL", help="also run llm-grind with this model (GPU; only when you ask for it)")


COMMAND = Command("night", "matching", "the unattended night: doctor, ready list, gen candidates, data census, small-near-miss close queue, review digest",
                  run, _configure)
