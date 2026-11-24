"""What was already tried on a function, shared by every worktree: one JSON line per attempt.

`dk try` and `dk close` append to `build/dk/attempts/<function>.jsonl` in the main checkout (it outlives
worktrees and every agent's checkout reads the same file) and read it before they work, so an agent sees
that a variant it is about to compile scored 98.7% for someone else an hour ago. An attempt is keyed by
the function's definition with whitespace folded: the same text is the same attempt whoever wrote it.

Fields: key, percent (None: it did not compile), what (a short label), tool, worktree, time, base (the
match percent the function had when the attempt was made), text_path (when the caller gave the variant's
source text: a copy saved under `build/dk/attempts/<function>/<key>.txt`, so a best variant can be reproduced).
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import time
from pathlib import Path

from .usage import main_checkout, worktree_name


def path(root: Path, function: str) -> Path:
    safe = re.sub(r"[^A-Za-z0-9_.-]", "_", function)[:120]
    return main_checkout(root) / "build" / "dk" / "attempts" / f"{safe}.jsonl"


def text_file(root: Path, function: str, k: str) -> Path:
    return path(root, function).with_suffix("") / f"{k}.txt"


def saved_text(root: Path, row: dict) -> str | None:
    """The variant text kept for a memo row (None: none was recorded)."""
    rel = row.get("text_path")
    p = main_checkout(root) / rel if rel else None
    return p.read_text() if p is not None and p.is_file() else None


def key(definition: str) -> str:
    """The same for two definitions that differ only in whitespace."""
    return hashlib.sha1(" ".join(definition.split()).encode()).hexdigest()[:16]


def load(root: Path, function: str) -> list[dict]:
    p = path(root, function)
    if not p.is_file():
        return []
    out = []
    for line in p.read_text().splitlines():
        try:
            out.append(json.loads(line))
        except ValueError:
            continue                                   # a torn line from a killed writer
    return out


def record(root: Path, function: str, tool: str, rows: list[dict], base: float | None = None) -> int:
    """Append attempts ({"key" or "definition", "percent", "what"}); one write per line, so writers in
    several worktrees never interleave inside a line. Returns how many were written."""
    if os.environ.get("DK_ATTEMPTS") == "off" or not rows:
        return 0
    p = path(root, function)
    p.parent.mkdir(parents=True, exist_ok=True)
    stamp, who = time.strftime("%Y-%m-%d %H:%M"), worktree_name(root)
    n = 0
    with open(p, "a") as f:
        for r in rows:
            k = r.get("key") or (key(r["definition"]) if r.get("definition") else "")
            if not k:
                continue
            pct = r.get("percent")
            extra = {}
            if r.get("text"):
                t = text_file(root, function, k)
                if not t.is_file():
                    t.parent.mkdir(parents=True, exist_ok=True)
                    t.write_text(r["text"])
                extra["text_path"] = str(t.relative_to(main_checkout(root)))
            f.write(json.dumps({**extra, "key": k, "percent": None if pct is None else round(pct, 2), "what": " ".join(str(r.get("what", "")).split())[:160],
                                "tool": tool, "worktree": who, "time": stamp,
                                **({"base": round(base, 2)} if base is not None else {})}) + "\n")
            f.flush()
            n += 1
    return n


def seen(rows: list[dict]) -> dict[str, dict]:
    """key -> its best earlier attempt (the highest percent; a compile failure only when nothing else)."""
    out: dict[str, dict] = {}
    for r in rows:
        old = out.get(r["key"])
        if old is None or (r.get("percent") or -1.0) > (old.get("percent") or -1.0):
            out[r["key"]] = r
    return out


def tried(row: dict) -> str:
    pct = row.get("percent")
    return (f"tried before: {row.get('worktree', '?')} {row.get('time', '')[-5:]} with {row.get('tool', '?')}, "
            + ("did not compile" if pct is None else f"{pct:.2f}%")
            + (f"; text: {row['text_path']}" if row.get("text_path") else ""))


def summary(rows: list[dict], top: int = 3) -> list[str]:
    """Lines for the head of a run: how many distinct attempts, by whom, and the best ones."""
    best = seen(rows)
    if not best:
        return []
    tools: dict[str, int] = {}
    for r in best.values():
        tools[r.get("tool", "?")] = tools.get(r.get("tool", "?"), 0) + 1
    who = sorted({r.get("worktree", "?") for r in rows})
    out = [f"attempt memo: {len(best)} distinct attempt(s) so far ({', '.join(f'{t} {n}' for t, n in sorted(tools.items()))}; "
           f"from {', '.join(who)})"]
    ranked = sorted((r for r in best.values() if r.get("percent") is not None), key=lambda r: -r["percent"])
    out += [f"  {r['percent']:6.2f}%  {r.get('worktree', '?')} {r.get('time', '')[-5:]} {r.get('tool', '?')}: {r.get('what', '')[:110]}"
            for r in ranked[:top]]
    return out
