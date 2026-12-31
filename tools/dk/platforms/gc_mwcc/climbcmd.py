"""dk climb <unit> <fn[,fn…]|all>: hill-climb a near miss over three cheap, faithful families of edits.

The compiler gives registers and stack slots out in the order of the source's variables and
statements, so a function whose instructions are right and whose registers are not is often one
declaration, one reused variable or one swapped pair of statements away. This tries them all
(climbmoves.py), keeps the best few and goes on from there: `decl` (where locals are declared),
`share` (one variable for two values), `order` (independent statements and operands swapped).
About 0.1 s a compile, no oracle and no model; run it before `coach` or `close`.

A candidate counts only when no other function of the unit scores lower. An exact result goes
through close's judge. A gain that is not exact is written only with --apply and from --min-gain up:
a smaller one is more likely noise than the original source.
"""

from __future__ import annotations

import argparse
import random
import shutil
import time
from concurrent.futures import ThreadPoolExecutor

from ...core.command import BUILD_ERROR, MISMATCH, OK, USAGE, Command, hint
from ...core.config import Config
from .climbmoves import GENERATORS
from .jobs import default_jobs
from .matching import MatchError, resolve_unit, score
from .reorder import compile_variant
from .trycmd import definition

EPS = 1e-6
PER_STATE = 120                   # moves tried from one state in one round


class Climber:
    def __init__(self, cfg: Config, unit: dict, jobs: int):
        self.cfg, self.unit, self.jobs = cfg, unit, jobs
        self.work = cfg.root / "build" / "dk" / "climb" / f"{unit['name'].replace('/', '_')}-{time.time_ns()}"

    def scores(self, text: str, tag: str) -> dict[str, float] | None:
        work = self.work / tag
        try:
            obj, _ = compile_variant(self.cfg, self.unit, text, work)
            if obj is None:
                return None
            done = score(self.cfg, self.unit["name"], self.cfg.root / self.unit["target_path"], obj)
            return {f.name: f.percent for f in done.functions}
        except (MatchError, OSError):
            return None
        finally:
            shutil.rmtree(work, ignore_errors=True)

    def close(self) -> None:
        shutil.rmtree(self.work, ignore_errors=True)


def split_definition(src: str, symbol: str) -> tuple[int, int, str] | None:
    """(start of the body, end of the body, head) of the function's one definition."""
    span = definition(src, symbol)
    if span is None:
        return None
    text = src[span[0]:span[1]]
    depth = 0
    for i, c in enumerate(text):                  # the body's brace: the first one outside the parameters
        depth += (c == "(") - (c == ")")
        if c == "{" and depth == 0:
            return span[0] + i + 1, span[1] - 1, text[:i]
    return None


def climb(src: str, symbol: str, base: dict[str, float], evaluate, families: list[str], seconds: float,
          jobs: int = 1, width: int = 3, patience: int = 3, seed: int = 7):
    """(best score, moves made, best source, compiles). `evaluate(text, tag)` gives {function: percent} or None."""
    found = split_definition(src, symbol)
    if found is None:
        return None
    lo, hi, head = found
    rng, start, tried = random.Random(seed), time.time(), 0
    best = (base[symbol], [], src[lo:hi])
    front, seen, stale = [best], {best[2]}, 0
    others = {n: p for n, p in base.items() if n != symbol}

    def one(item):
        i, (moves, body) = item
        got = evaluate(src[:lo] + body + src[hi:], f"c{i}")
        if got is None or symbol not in got or any(got.get(n, 0) < p - EPS for n, p in others.items()):
            return None
        return got[symbol], moves, body
    with ThreadPoolExecutor(jobs) as pool:
        while best[0] < 100 and stale < patience and time.time() - start < seconds:
            batch, unfinished = [], []
            for state in front:
                _, moves, body = state
                options = [(label, text) for f in families for label, text in GENERATORS[f](head, body) if text not in seen]
                rng.shuffle(options)
                if len(options) > PER_STATE:
                    unfinished.append(state)      # it still has moves to try next round
                for label, text in options[:PER_STATE]:
                    if text not in seen:
                        seen.add(text)
                        batch.append((moves + [label], text))
            if not batch:
                break
            results = []
            for at in range(0, len(batch), jobs * 4):   # in slices, so the time limit holds
                if time.time() - start >= seconds:
                    break
                part = batch[at:at + jobs * 4]
                tried += len(part)
                results += [r for r in pool.map(one, enumerate(part)) if r]
                if any(r[0] >= 100 for r in results):
                    break
            results.sort(key=lambda r: (-r[0], len(r[1])))
            stale = 0 if results and results[0][0] > best[0] + EPS else stale + 1
            front = sorted(results + unfinished, key=lambda r: (-r[0], len(r[1])))[:width]
            if front and front[0][0] > best[0] + EPS:
                best = front[0]
    return best[0], best[1], src[:lo] + best[2] + src[hi:], tried


def in_turn(src: str, symbol: str, base: dict[str, float], evaluate, families: list[str], seconds: float, jobs: int = 1):
    """One family at a time, each from the last one's best, round again while something improves (mixed in one
    beam they crowd each other out: a three-step sharing needs its own places in it)."""
    t0, moves, tried, best = time.time(), [], 0, base[symbol]
    idle = i = 0
    while idle < len(families) and best < 100 and (left := seconds - (time.time() - t0)) > 0:
        done = climb(src, symbol, {**base, symbol: best}, evaluate, [families[i % len(families)]], left, jobs)
        if done is None:
            return None
        got, steps, text, n = done
        tried += n
        idle = 0 if got > best + EPS else idle + 1
        if got > best + EPS:
            best, src, moves = got, text, moves + steps
        i += 1
    return best, moves, src, tried


def run(cfg: Config, args: argparse.Namespace) -> int:
    families = [f.strip() for f in args.moves.split(",") if f.strip()]
    if unknown := [f for f in families if f not in GENERATORS]:
        print(f"dk climb: no such moves: {', '.join(unknown)} (have {', '.join(GENERATORS)})")
        return USAGE
    try:
        unit = resolve_unit(cfg, args.unit)
    except MatchError as e:
        print(f"dk climb: {e}")
        return USAGE
    path = cfg.root / unit["metadata"]["source_path"]
    src = path.read_text()
    jobs = args.jobs or default_jobs(cfg)
    climber = Climber(cfg, unit, jobs)
    try:
        base = climber.scores(src, "base")
        if base is None:
            print(f"dk climb: {unit['name']} does not compile")
            return BUILD_ERROR
        names = [n for n, p in base.items() if p < 100 and
                 (p >= args.min if args.function == "all" else any(n.startswith(w) for w in args.function.split(",")))]
        if not names:
            print("dk climb: no open function matches")
            return USAGE
        left = 0
        for name in names:
            t0 = time.time()
            done = in_turn(src, name, base, climber.scores, families, args.max_seconds, jobs)
            if done is None:
                print(f"{name}: no single definition in the source")
                left += 1
                continue
            new, moves, text, tried = done
            print(f"{name}: {base[name]:.2f}% -> {new:.2f}% ({tried} compiles, {time.time() - t0:.0f} s)"
                  + (f": {'; '.join(moves)}" if new > base[name] + EPS else ""), flush=True)
            left += new < 100
            if new >= 100:
                from .tryatoms import judge_exact
                ok, reasons, text = judge_exact(cfg, unit, name, src, text)
                if not ok:
                    print("  exact, refused by the judge: " + "; ".join(reasons))
                    left += 1
                    continue
            elif new - base[name] < args.min_gain:
                if new > base[name] + EPS:
                    print(f"  gain under --min-gain {args.min_gain}: not kept")
                continue
            if args.apply:
                if path.read_text() != src:
                    print("dk climb: the source changed during the run; nothing written")
                    return MISMATCH
                after = climber.scores(text, "after")
                if after is None:
                    continue
                path.write_text(text)
                src, base = text, after
                print(f"  written to {cfg.rel(path)}")
        hint(f"check {args.unit}" if args.apply else f"climb {args.unit} {args.function} --apply")
        return MISMATCH if left else OK
    finally:
        climber.close()


def _configure(p: argparse.ArgumentParser) -> None:
    p.add_argument("unit", help="unit (source path or name)")
    p.add_argument("function", help="symbol or its beginning, several with commas, or `all` (open ones from --min up)")
    p.add_argument("--moves", default="share,decl,order", help="families to use in turn (default: share,decl,order)")
    p.add_argument("--max-seconds", type=float, default=45, help="per function (default 45)")
    p.add_argument("--min", type=float, default=80, help="`all`: only functions at this percent or more (default 80)")
    p.add_argument("--min-gain", type=float, default=0.2, help="keep a result that is not exact only from this gain up (default 0.2)")
    p.add_argument("--jobs", type=int, default=0, help="parallel compiles (default: idle cores)")
    p.add_argument("--apply", action="store_true", help="write what was kept into the source")


COMMAND = Command("climb", "matching",
                  "hill-climb a near miss over declaration places, shared variables and statement order", run, _configure)
