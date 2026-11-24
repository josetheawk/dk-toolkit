"""dk status: where the project stands and which command to run next."""

from __future__ import annotations

import argparse
import subprocess

from .. import platforms
from .command import OK, Command, hint
from .config import Config
from .progress import load_report, summary_lines
from .util import sha1_file


def _git_dirty(cfg: Config) -> list[str] | None:
    """The uncommitted paths (`git status --porcelain` names, renames as `old -> new`); None without git."""
    try:
        out = subprocess.run(["git", "status", "--porcelain"], cwd=cfg.root, capture_output=True, text=True, check=True)
    except (OSError, subprocess.CalledProcessError):
        return None
    return [line[3:] for line in out.stdout.splitlines() if line.strip()]


def dirty_lines(files: list[str], cap: int = 15) -> list[str]:
    """The status lines for uncommitted files: a count, the first `cap` names, and how many more."""
    if not files:
        return []
    out = [f"git: {len(files)} uncommitted change(s)"]
    out += [f"  {f}" for f in files[:cap]]
    if len(files) > cap:
        out.append(f"  ... and {len(files) - cap} more")
    return out


def checks(cfg: Config) -> list[tuple[bool, str, str]]:
    """(passed, description, next command if failed), in dependency order.

    A platform may supply `status_checks(cfg)`. GameCube keeps the checks below.
    """
    custom = platforms.hook(cfg.platform, "status_checks")
    if custom:
        return list(custom(cfg))
    rows = []
    orig_ok = cfg.original.is_file() and sha1_file(cfg.original) == cfg.sha1
    rows.append((orig_ok, f"original binary present and verified ({cfg.rel(cfg.original)})", "setup"))
    rows.append(((cfg.root / "build.ninja").is_file(), "build files generated (build.ninja)", "setup"))
    built_ok = cfg.built.is_file() and sha1_file(cfg.built) == cfg.sha1
    rows.append((built_ok, f"last build matches SHA-1 ({cfg.rel(cfg.built)})", "build"))
    rows.append((load_report(cfg) is not None, f"progress report present ({cfg.rel(cfg.report)})", "build"))
    return rows


def run(cfg: Config, args: argparse.Namespace) -> int:
    base = "".join(f" on {m.__name__.rsplit('.', 1)[-1]}" for m in platforms.chain(cfg.platform)[1:])
    print(f"{cfg.name} ({cfg.game_id + ', ' if cfg.game_id else ''}platform {cfg.platform}{base})")
    next_cmd = None
    for passed, text, fix in checks(cfg):
        print(f"  [{'x' if passed else ' '}] {text}")
        if not passed and next_cmd is None:
            next_cmd = fix
    for line in summary_lines(cfg, categories=True):
        print("  " + line)
    extra = platforms.hook(cfg.platform, "status_lines")
    for line in (extra(cfg) if extra else []):
        print("  " + line)
    dirty = _git_dirty(cfg)
    for line in dirty_lines(dirty or []):
        print("  " + line)
    print("  phase guide: playbook/process.md")
    if next_cmd:
        hint(next_cmd)
    else:
        ready = platforms.hook(cfg.platform, "status_ready_hint")
        hint(ready(cfg) if ready else "next")
    return OK


COMMAND = Command("status", "setup", "show project state and the next command to run", run)
