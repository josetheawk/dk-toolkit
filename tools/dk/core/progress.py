"""dk progress: summarise the objdiff report written by the build."""

from __future__ import annotations

import argparse
import json
import subprocess
import time
from typing import Any

from .command import OK, USAGE, Command, hint
from .config import Config


def _n(measures: dict[str, Any], key: str) -> int:
    # objdiff writes protobuf JSON: 64-bit ints are strings, zero values are omitted.
    return int(measures.get(key, 0) or 0)


def _pct(part: int, whole: int) -> str:
    return f"{100.0 * part / whole:6.2f}%" if whole else "   n/a "


CHECKED = "build/dk/report-checked"       # touched when ninja says the report is up to date (progress.refresh)


def load_report(cfg: Config) -> dict[str, Any] | None:
    if not cfg.report.is_file():
        return None
    return json.loads(cfg.report.read_text())


def stale(cfg: Config) -> str | None:
    """Why the report may not describe HEAD: it was written before HEAD's commit (other agents'
    landings move the shared branch without rebuilding this checkout). None when it is newer."""
    if not cfg.report.is_file():
        return None
    proc = subprocess.run(["git", "log", "-1", "--format=%ct %h"], cwd=cfg.root, capture_output=True, text=True)
    if proc.returncode != 0 or not proc.stdout.strip():
        return None
    when, rev = proc.stdout.split()
    written = cfg.report.stat().st_mtime
    stamp = cfg.root / CHECKED
    if stamp.is_file():                              # a later build found nothing to rebuild: as good as rewritten
        written = max(written, stamp.stat().st_mtime)
    if written >= int(when):
        newer = sources_newer(cfg, written)
        if not newer:
            return None
        return (f"{cfg.rel(cfg.report)} is older than {len(newer)} source file(s) ({newer[0]}"
                f"{', ...' if len(newer) > 1 else ''}; written {time.strftime('%H:%M', time.localtime(written))}): "
                f"scores, open functions and their units may be stale")
    ago = int(int(when) - written)
    return (f"{cfg.rel(cfg.report)} is older than HEAD ({rev}, committed {ago // 60} min after the report was "
            f"written, {time.strftime('%H:%M', time.localtime(written))}): the numbers may be stale")


def sources_newer(cfg: Config, written: float, limit: int = 20) -> list[str]:
    """Source, header and config files changed after the report was written (your own edits, or a sync
    that brought in a split unit): up to `limit` paths."""
    out: list[str] = []
    tops = [cfg.root / "src", cfg.root / "include"] + [cfg.root / cfg.platform_options[k] for k in ("splits", "symbols")
                                                         if cfg.platform_options.get(k)]
    for base in tops:
        for path in (base.rglob("*") if base.is_dir() else [base]):
            try:
                if path.is_file() and path.stat().st_mtime > written:
                    out.append(cfg.rel(path))
                    if len(out) >= limit:
                        return out
            except OSError:
                continue
    return out


def refresh(cfg: Config) -> tuple[str | None, str]:
    """Rebuild the report when it is stale, so a queue never lists a function that is exact by now or
    names the unit a function had before a split: (why it is still stale or None, what was done)."""
    why = stale(cfg)
    if why is None:
        return None, ""
    from .. import platforms
    from .util import run_ninja
    started = time.time()
    prebuild = getattr(platforms.load(cfg.platform), "prebuild", None)
    if prebuild:
        prebuild(cfg)
    proc = run_ninja(cfg.root, ["-k", "0", cfg.rel(cfg.report)])
    if proc.returncode == 0:                         # up to date even when ninja had nothing to rewrite
        stamp = cfg.root / CHECKED
        stamp.parent.mkdir(parents=True, exist_ok=True)
        stamp.write_text("the report was checked against the tree by ninja at this file's time\n")
    still = stale(cfg)
    if still is None:
        return None, f"the report was older than the tree: rebuilt it ({time.time() - started:.0f} s)"
    return still, f"the report could not be rebuilt (ninja exit {proc.returncode}): a unit does not compile?"


def summary_lines(cfg: Config, categories: bool = False) -> list[str]:
    report = load_report(cfg)
    if report is None:
        return []
    rows = [("all", report.get("measures", {}))]
    if categories:
        rows += [(c.get("id", "?"), c.get("measures", {})) for c in report.get("categories", [])]
    lines = []
    for name, m in rows:
        code, data = _n(m, "total_code"), _n(m, "total_data")
        if name != "all" and not code and not data:
            continue  # category with no units assigned yet
        lines.append(
            f"{name:>8}: code {_pct(_n(m, 'matched_code'), code)} matched, {_pct(_n(m, 'complete_code'), code)} linked"
            f" | data {_pct(_n(m, 'matched_data'), data)}"
            f" | functions {_n(m, 'matched_functions')}/{_n(m, 'total_functions')}"
            f" | units linked {_n(m, 'complete_units')}/{_n(m, 'total_units')}"
        )
    return lines


def run(cfg: Config, args: argparse.Namespace) -> int:
    why = stale(cfg)
    if why and getattr(args, "build", False):
        from .build import run as build
        code = build(cfg, argparse.Namespace(verbose=False, limit=8, lines=40, ninja_args=[]))
        if code != OK:
            return code
        why = stale(cfg)
    lines = summary_lines(cfg, categories=True)
    if not lines:
        print(f"error: no report at {cfg.rel(cfg.report)}")
        hint("build")
        return USAGE
    for line in lines:
        print(line)
    if why:
        print(f"warning: {why}")
        hint("build", "progress --build")
    return OK


def _configure(p: argparse.ArgumentParser) -> None:
    p.add_argument("--build", action="store_true", help="rebuild first when the report is older than HEAD")


COMMAND = Command("progress", "build", "matched / linked percentages from the last build's objdiff report "
                  "(warns when the report is older than HEAD; --build rebuilds it)", run, _configure)
