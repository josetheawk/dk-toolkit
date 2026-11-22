"""dk wait: wait until the given processes have exited.

  ./dk wait 12345 12346              block until both are gone
  ./dk wait 12345 --timeout 600      give up after 10 minutes (exit 1)

Takes process IDs only: no name or command-line pattern, so it can never match the caller's own shell or
another agent's job (a pattern kill or wait did exactly that). Start a job, note its PID (`$!`), wait on it.
"""

from __future__ import annotations

import argparse
import os
import time
from pathlib import Path

from .command import MISMATCH, OK, USAGE, Command
from .config import Config


def alive(pid: int) -> bool:
    """The process exists and has not exited (a zombie waiting for its parent counts as exited)."""
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        pass                                  # exists, owned by someone else
    try:
        stat = Path(f"/proc/{pid}/stat").read_text()
        return stat.rsplit(")", 1)[1].split()[0] != "Z"
    except (OSError, IndexError):
        return True


def wait(pids: list[int], timeout: float | None = None, poll: float = 0.5, say=print, clock=time.monotonic,
         sleep=time.sleep, alive=alive) -> list[int]:
    """Block until every PID has exited or the timeout passes; the PIDs still running."""
    start = clock()
    left = list(dict.fromkeys(pids))
    for pid in [p for p in left if not alive(p)]:
        say(f"pid {pid}: not running")
        left.remove(pid)
    while left:
        if timeout is not None and clock() - start >= timeout:
            break
        sleep(poll)
        for pid in [p for p in left if not alive(p)]:
            say(f"pid {pid}: exited after {clock() - start:.0f} s")
            left.remove(pid)
    return left


def run(cfg: Config | None, args: argparse.Namespace) -> int:
    bad = [p for p in args.pid if p <= 1 or p == os.getpid()]
    if bad:
        print(f"error: not a process to wait for: {', '.join(map(str, bad))} (give the PIDs of the jobs you started)")
        return USAGE
    left = wait(args.pid, args.timeout, args.poll)
    if left:
        print(f"TIMEOUT after {args.timeout:.0f} s: still running: {', '.join(map(str, left))} (nothing was stopped)")
        return MISMATCH
    print("all exited")
    return OK


def _configure(p: argparse.ArgumentParser) -> None:
    p.add_argument("pid", nargs="+", type=int, help="process IDs to wait for (numbers only, no patterns)")
    p.add_argument("--timeout", type=float, default=None, metavar="SECONDS", help="stop waiting after this long (exit 1)")
    p.add_argument("--poll", type=float, default=0.5, metavar="SECONDS", help="how often to look (default 0.5)")


COMMAND = Command("wait", "setup", "wait until the given PIDs have exited (PIDs only, never a pattern)", run, _configure,
                  needs_config=False)
