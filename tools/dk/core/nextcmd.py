"""dk next: a deterministic work queue built from the last objdiff report.

1. Unfinished functions in declared (source-backed) units, in link order: finish what's open.
2. Otherwise, undeclared auto units as candidates to split next: units containing names
   dtk already recognised (library code with known source) first, then smallest first.
"""

from __future__ import annotations

import argparse
import json

from .command import OK, USAGE, Command, hint
from .config import Config
from .progress import load_report


def _addr(entry: dict) -> int:
    return int(entry.get("metadata", {}).get("virtual_address", 0) or 0)


def queue(report: dict) -> tuple[list[dict], list[dict]]:
    open_functions = []
    candidates = []
    for unit in report.get("units", []):
        meta = unit.get("metadata", {})
        functions = unit.get("functions", [])
        if meta.get("auto_generated"):
            if functions:
                named = sorted(f["name"] for f in functions if not f["name"].startswith(("fn_", "lbl_")))
                candidates.append({
                    "unit": unit["name"],
                    "address": min(_addr(f) for f in functions),
                    "code": int(unit.get("measures", {}).get("total_code", 0) or 0),
                    "functions": len(functions),
                    "known_names": named[:6],
                })
            continue
        for f in functions:
            pct = float(f.get("fuzzy_match_percent", 0.0))
            if pct < 100.0:
                open_functions.append({
                    "unit": unit["name"],
                    "source": meta.get("source_path", ""),
                    "function": f["name"],
                    "address": _addr(f),
                    "size": int(f.get("size", 0) or 0),
                    "fuzzy": pct,
                })
    open_functions.sort(key=lambda f: (f["address"], f["function"]))
    candidates.sort(key=lambda c: (not c["known_names"], c["code"], c["address"], c["unit"]))
    return open_functions, candidates


def number(text: str) -> int:
    """A byte count as typed: decimal or 0x hex."""
    return int(text, 16) if text.lower().startswith("0x") else int(text)


def pool(open_functions: list[dict], span: str = "", least: str = "", exclude_file: str = "",
         order: str = "") -> tuple[list[dict], str]:
    """The open functions an agent may pick from, and the words that say how they were narrowed:
    `span` "LO:HI" keeps LO <= match % <= HI, `least` the smallest size in bytes, `exclude_file` leaves out
    what the claims file names (function or unit), `order` sorts (address, size: biggest first, percent:
    closest first)."""
    from .claims import Claims
    rows, notes = open_functions, []
    if span:
        try:
            lo, hi = (float(x) if x else d for x, d in zip(span.split(":"), (0.0, 100.0)))
        except ValueError:
            raise ValueError(f"--pool takes LO:HI in percent (97:99.5), not {span!r}") from None
        rows = [f for f in rows if lo <= f["fuzzy"] <= hi]
        notes.append(f"{lo:g}-{hi:g}%")
    if least:
        n = number(least)
        rows = [f for f in rows if f["size"] >= n]
        notes.append(f">= 0x{n:X} bytes")
    if exclude_file:
        claims = Claims.load(exclude_file)
        kept = [f for f in rows if not claims.of(f["function"], f.get("source", ""), f["unit"])]
        notes.append(f"{len(rows) - len(kept)} claimed in {exclude_file} left out")
        rows = kept
    if order == "size":
        rows = sorted(rows, key=lambda f: (-f["size"], f["address"]))
    elif order == "percent":
        rows = sorted(rows, key=lambda f: (-f["fuzzy"], f["address"]))
    return rows, (" (" + ", ".join(notes) + ")" if notes else "")


def _ready_rows(cfg: Config, args: argparse.Namespace) -> list[dict] | None:
    """Units that are not linked but score MATCH (None: this platform cannot tell)."""
    from .. import platforms
    fn = getattr(platforms.load(cfg.platform), "ready_units", None)
    if fn is None:
        print("error: this platform has no ready list")
        return None
    return fn(cfg)


def run_ready(cfg: Config, args: argparse.Namespace) -> int:
    """Unlinked units that score MATCH, scored now: `accept` links them."""
    rows = _ready_rows(cfg, args)
    if rows is None:
        return USAGE
    from .. import platforms
    if args.json:
        print(json.dumps(rows, indent=1))
        return OK
    platforms.load(cfg.platform).print_ready(rows)
    hint("accept --ready" if rows else "next --link")
    return OK


def run_link(cfg: Config, args: argparse.Namespace) -> int:
    """Units one step from linking: each with what still blocks it, most linked points per open byte first (or --link-sort cost)."""
    from .. import platforms
    queue_ = getattr(platforms.load(cfg.platform), "link_queue", None)
    if queue_ is None:
        print("error: this platform has no link queue")
        return USAGE
    ready = _ready_rows(cfg, args)
    if ready is None:
        return USAGE
    import inspect
    sort = getattr(args, "link_sort", "points")
    rows = queue_(cfg, args.open, sort) if "sort" in inspect.signature(queue_).parameters else queue_(cfg, args.open)
    from .claims import Claims
    claims = Claims.load(args.exclude_file)
    for r in rows:                                      # claimed: the unit, or a function a blocker line names
        r["claimed"] = sorted(set(([claims.unit(r["source"], r["unit"])] if claims.unit(r["source"], r["unit"]) else [])
                                  + [n for b in r["blockers"] for n in claims.named_in(b)])) if claims else []
    if args.json:
        print(json.dumps(rows[:args.n], indent=1))
        return OK
    if ready:
        platforms.load(cfg.platform).print_ready(ready)
        print()
    order = "most linked points per open byte first" if rows and "points" in rows[0] and sort != "cost" \
        else "cheapest to link first"
    print(f"{len(rows)} unit(s) with at most {args.open} open function(s), {order}"
          + (f" ({sum(1 for r in rows if r['claimed'])} claimed in {args.exclude_file})" if claims else "")
          + (f"; showing {args.n} (-n N for more)" if len(rows) > args.n else "") + ":")
    for r in rows[:args.n]:
        busy = f"  [edited in worktrees/{', worktrees/'.join(r['edited_in'])}]" if r["edited_in"] else ""
        busy += f"  [claimed: {', '.join(r['claimed'])}]" if r["claimed"] else ""
        size = (f"  [{r['points']:.2f} pts linked, " + (f"0x{r['open_bytes']:X} open bytes" if r["open_bytes"]
                                                          else "no open function")
                + (", register order only" if r.get("regs_only") else "") + "]") if r.get("points") is not None else ""
        print(f"  {r['source'] or r['unit']}{size}{busy}")
        for b in r["blockers"]:
            print(f"      {b}")
    if ready:
        hint("accept --ready")
    elif rows:
        free = next((r for r in rows if not r["edited_in"] and not r["claimed"]), None)
        if free:
            hint(f"check {free['source'].removeprefix('src/')} --private", "accept <unit>")
    return OK


def run(cfg: Config, args: argparse.Namespace) -> int:
    if getattr(args, "ready", False):
        return run_ready(cfg, args)
    if getattr(args, "link", False):
        return run_link(cfg, args)
    report = load_report(cfg)
    if report is None:
        print("error: no objdiff report yet")
        hint("build")
        return USAGE
    open_functions, candidates = queue(report)
    from .progress import stale
    why = stale(cfg)
    if why:                                             # stderr: the list below may name exact functions or old units
        import sys
        print(f"warning: {why} (./dk build, or ./dk route which rebuilds it)", file=sys.stderr)
    from .. import platforms
    frozen = (getattr(platforms.load(cfg.platform), "frozen_functions", None) or (lambda c: {}))(cfg)
    from .frozen import guard_on
    guarded = guard_on(cfg)                        # off: frozen functions may be decompiled, only queues skip them
    for f in open_functions:                       # the LoRA-2 gate and near-samples: nobody works these
        f["frozen"] = frozen.get((f["unit"], f["function"]), "")
    try:
        open_functions, pool_note = pool(open_functions, args.pool, args.min, args.exclude_file, args.sort)
    except (ValueError, OSError) as e:
        print(f"error: {e}")
        return USAGE
    if args.json:
        print(json.dumps({"open": open_functions[:args.n], "candidates": candidates[:args.n]}, indent=1))
        return OK
    if open_functions or pool_note:
        print(f"{len(open_functions)} unfinished function(s) in declared units{pool_note}:")
        for f in open_functions[:args.n]:
            print(f"  {f['fuzzy']:6.2f}%  0x{f['address']:08X}  {f['function']:<44} 0x{f['size']:X}  {f['source']}"
                  + ((f"  [FROZEN {f['frozen']}: do not work]" if guarded else f"  [eval set {f['frozen']}: open to decompile]")
                     if f["frozen"] else ""))
        if open_functions:
            free = next((f for f in open_functions if not (f["frozen"] and guarded)), open_functions[0])
            hint(f"ctx {free['function']}")
        return OK
    print(f"No open functions. {len(candidates)} undeclared auto unit(s); known names first, then smallest:")
    for c in candidates[:args.n]:
        names = ", ".join(c["known_names"])
        print(f"  0x{c['address']:08X}  {c['code']:>7} bytes  {c['functions']:>4} fn  {c['unit']}  {names}")
    hint("unit add <src path> --lib <lib> .text:0xSTART-0xEND")
    return OK


def _configure(p: argparse.ArgumentParser) -> None:
    p.add_argument("-n", type=int, default=15, help="how many entries to show (default 15)")
    p.add_argument("--json", action="store_true", help="machine-readable output")
    p.add_argument("--link", action="store_true", help="units one step from linking, each with what still blocks it "
                                                       "(open function, data, literal or emission order), cheapest first")
    p.add_argument("--ready", action="store_true", help="only the units that are not linked but score MATCH (code, data "
                   "and layout exact), scored now; `dk accept --ready` links them (--link lists them first too)")
    p.add_argument("--link-sort", choices=("points", "cost"), default="points", help="with --link: points = most "
                   "linked points per open byte first, units whose open functions are all register-order-only first "
                   "among equals (default); cost = fewest blockers, cheapest first")
    p.add_argument("--open", type=int, default=1, help="with --link: most open functions a unit may have (default 1)")
    p.add_argument("--pool", default="", metavar="LO:HI", help="only open functions matching LO to HI percent (97:99.5)")
    p.add_argument("--min", default="", metavar="BYTES", help="only open functions of at least this size (400 or 0x190)")
    p.add_argument("--exclude-file", default="", metavar="F", help="a claims file (names of functions or units, "
                   "space-separated, # comments): claimed functions are left out; with --link claimed units are marked")
    p.add_argument("--sort", choices=("address", "size", "percent"), default="address",
                   help="order of the open functions: address (default), size (biggest first), percent (closest first)")


COMMAND = Command("next", "matching", "what to work on: open functions first, else units to split", run, _configure)
