"""dk check --includers HEADER [--baseline REV]: what a header change did to every unit that includes it.

Every source unit that reaches HEADER through #include "..." (recursively) is compiled twice in
private directories, without the project lock: once from the working tree and once from a tree
whose source roots are REV's (default HEAD; everything else, the compilers and build outputs, is
linked from this checkout). Both objects are scored against the target, and the functions whose
score differs are listed per unit. Exit 1 when a function got worse or a unit stopped compiling.
Nothing in the checkout is written outside build/dk/includers/<pid>, which is removed at the end.
"""

from __future__ import annotations

import os
import shutil
import subprocess
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

from ...core.command import MISMATCH, OK, USAGE
from ...core.config import Config
from .jobs import resolve as resolve_jobs
from .matching import (MatchError, UnitScore, compile_command, load_objdiff_units, quoted_includes, retarget,
                       run_compile, score)

HEADER_ROOTS = ("include",)


def resolve_header(cfg: Config, query: str) -> str:
    """The header's path relative to the checkout: as given, under a header root, or the one tracked
    file with that name. MatchError when it is missing or ambiguous."""
    roots = [cfg.root, *(cfg.root / r for r in (*HEADER_ROOTS, cfg.platform_options.get("src", "src")))]
    for base in roots:
        p = base / query
        if p.is_file():
            return str(p.resolve().relative_to(cfg.root.resolve()))
    name = Path(query).name
    hits = sorted({str(p.relative_to(cfg.root)) for base in roots[1:] if base.is_dir() for p in base.rglob(name)
                   if p.is_file() and str(p.relative_to(cfg.root)).endswith(query)})
    if len(hits) == 1:
        return hits[0]
    raise MatchError(f"no header {query!r}" if not hits else f"{query!r} names several headers: {', '.join(hits[:6])}")


def includers(cfg: Config, header: str, units: list[dict]) -> list[dict]:
    """The source units that include `header` (a checkout-relative path), directly or through other headers."""
    out = []
    for u in units:
        src = u.get("metadata", {}).get("source_path", "")
        if src and (src == header or header in quoted_includes(cfg, cfg.root / src)):
            out.append(u)
    return sorted(out, key=lambda u: u["name"])


def baseline_tree(cfg: Config, rev: str, dest: Path) -> None:
    """A tree to compile REV's sources in: the source roots as of REV, every other top-level entry
    of the checkout (compilers, build outputs, tools) a link to this checkout's."""
    roots = sorted({cfg.platform_options.get("src", "src").split("/")[0], *HEADER_ROOTS})
    dest.mkdir(parents=True)
    archive = subprocess.run(["git", "archive", rev, "--", *[r for r in roots if (cfg.root / r).exists()]],
                             cwd=cfg.root, capture_output=True)
    if archive.returncode != 0:
        raise MatchError(f"cannot read the sources at {rev}: {archive.stderr.decode(errors='replace').strip()}")
    subprocess.run(["tar", "-x", "-C", str(dest)], input=archive.stdout, check=True)
    for entry in cfg.root.iterdir():
        if entry.name not in roots and entry.name != ".git" and not (dest / entry.name).exists():
            (dest / entry.name).symlink_to(entry)


@dataclass
class Change:
    unit: str
    rows: list[tuple[str, float | None, float | None]] = field(default_factory=list)   # function, before %, after %
    notes: list[str] = field(default_factory=list)       # unit-level: stopped compiling, data or layout changed
    worse: bool = False


def compare(unit: str, before: UnitScore | None, after: UnitScore | None) -> Change:
    """The functions of one unit whose score differs between two builds (None = did not compile)."""
    c = Change(unit)
    if after is None:
        c.notes.append("does not compile now" + ("" if before is not None else " (nor at the baseline)"))
        c.worse = before is not None
        return c
    if before is None:
        c.notes.append("compiles now (not at the baseline)")
        return c
    old = {f.name: f.percent for f in before.functions}
    new = {f.name: f.percent for f in after.functions}
    for name in sorted(set(old) | set(new), key=lambda n: (new.get(n, old.get(n, 0.0)) - old.get(n, 0.0), n)):
        a, b = old.get(name), new.get(name)
        if a != b:
            c.rows.append((name, a, b))
            c.worse = c.worse or b is None or (a is not None and b < a)
    for section in sorted(set(before.data) | set(after.data)):
        a, b = before.data.get(section), after.data.get(section)
        if a != b:
            c.notes.append(f"data {section}: {_pct(a)} -> {_pct(b)}")
            c.worse = c.worse or b is None or (a is not None and b < a)
    if before.exact and not after.exact and not c.worse:
        c.notes.append("was exact, is not now (layout or data)")
        c.worse = True
    return c


def _pct(v: float | None) -> str:
    return "absent" if v is None else f"{v:.2f}%"


def render(header: str, rev: str, units: list[str], changes: list[Change]) -> tuple[list[str], int]:
    """The report and the exit code (1 when anything got worse)."""
    lines = []
    changed = [c for c in changes if c.rows or c.notes]
    for c in changed:
        lines.append(f"{c.unit}:")
        lines += [f"  {_pct(a):>8} -> {_pct(b):>8}  {name}" for name, a, b in c.rows]
        lines += [f"  {n}" for n in c.notes]
    rows = [r for c in changed for r in c.rows]
    worse = sum(1 for _, a, b in rows if b is None or (a is not None and b < a))
    better = sum(1 for _, a, b in rows if a is None or (b is not None and b > a))
    lines.append(f"{header} vs {rev}: {len(units)} unit(s) include it, {len(changed)} changed; "
                 f"{len(rows)} function(s) changed ({worse} worse, {better} better)")
    bad = any(c.worse for c in changes)
    lines.append("MISMATCH: something got worse" if bad else "OK: nothing got worse")
    return lines, (MISMATCH if bad else OK)


def _score_in(cfg: Config, unit: dict, command: str, cwd: Path, work: Path) -> UnitScore | None:
    work.mkdir(parents=True, exist_ok=True)
    ok, _ = run_compile(cfg, retarget(command, work), cwd=cwd)
    objs = list(work.glob("*.o"))
    if not ok or not objs:
        return None
    try:
        return score(cfg, unit["name"], cfg.root / unit["target_path"], objs[0])
    except MatchError:
        return None


def run(cfg: Config, query: str, rev: str = "HEAD", jobs: int = 0) -> int:
    try:
        header = resolve_header(cfg, query)
        units = includers(cfg, header, [u for u in load_objdiff_units(cfg) if u.get("base_path")])
    except MatchError as e:
        print(f"error: {e}")
        return USAGE
    if not units:
        print(f"no source unit includes {header}")
        return OK
    work = cfg.root / "build" / "dk" / "includers" / str(os.getpid())
    shutil.rmtree(work, ignore_errors=True)
    try:
        try:
            baseline_tree(cfg, rev, work / "base")
            commands = {u["name"]: compile_command(cfg, u["base_path"], locked=False) for u in units}
        except MatchError as e:
            print(f"error: {e}")
            return USAGE

        def both(item: tuple[int, dict]) -> Change:
            i, u = item
            before = _score_in(cfg, u, commands[u["name"]], work / "base", work / f"{i}.before")
            after = _score_in(cfg, u, commands[u["name"]], cfg.root, work / f"{i}.after")
            return compare(u["name"], before, after)

        with ThreadPoolExecutor(resolve_jobs(jobs, cfg)) as pool:
            changes = list(pool.map(both, enumerate(units)))
    finally:
        shutil.rmtree(work, ignore_errors=True)
    lines, code = render(header, rev, [u["name"] for u in units], changes)
    print("\n".join(lines))
    from ...core.usage import note
    note(header=header, units=len(units), changed=sum(1 for c in changes if c.rows or c.notes),
         worse=sum(1 for c in changes if c.worse))
    return code
