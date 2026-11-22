"""dk prereg: write a pre-registered mark with the time and HEAD stamped by the tool, not by the writer.

  ./dk prereg add PLAN/PREREG.md "PASS: 4 or more exact; KILL: 1 or fewer"

Appends `- [mark YYYY-MM-DD HH:MM, HEAD abc1234] TEXT` to the file (created if missing), so "written first" is a
fact the file shows: a mark stamped after a result's time was not written first. `list` prints the stamped lines.
"""

from __future__ import annotations

import argparse
import re
import time
from pathlib import Path

from .command import OK, USAGE, Command
from .config import Config
from .gitops import git

STAMP = re.compile(r"^- \[mark (\d{4}-\d\d-\d\d \d\d:\d\d), HEAD (\w+)\] ")


def stamp_line(text: str, head: str, now: float | None = None) -> str:
    when = time.strftime("%Y-%m-%d %H:%M", time.localtime(now if now is not None else time.time()))
    return f"- [mark {when}, HEAD {head or 'none'}] {' '.join(text.split())}"


def add(path: Path, text: str, head: str, now: float | None = None) -> str:
    line = stamp_line(text, head, now)
    old = path.read_text() if path.is_file() else ""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(old + ("" if not old or old.endswith("\n") else "\n") + line + "\n")
    return line


def marks(path: Path) -> list[str]:
    return [ln for ln in (path.read_text().splitlines() if path.is_file() else []) if STAMP.match(ln)]


def run(cfg: Config, args: argparse.Namespace) -> int:
    path = Path(args.file).expanduser()
    if args.action == "list":
        for ln in marks(path):
            print(ln)
        return OK
    if not args.text or not " ".join(args.text).strip():
        print("error: give the mark's text (PASS/KILL lines, written before the run)")
        return USAGE
    proc = git(cfg.root, "rev-parse", "--short=9", "HEAD")
    print(add(path, " ".join(args.text), proc.stdout.strip() if proc.returncode == 0 else ""))
    return OK


def _configure(p: argparse.ArgumentParser) -> None:
    p.add_argument("action", choices=("add", "list"), help="add a stamped mark / list the stamped marks")
    p.add_argument("file", help="the PREREG file")
    p.add_argument("text", nargs="*", help="with add: the mark")


COMMAND = Command("prereg", "setup", "append a pre-registered mark stamped with the time and HEAD by the tool", run,
                  _configure)
