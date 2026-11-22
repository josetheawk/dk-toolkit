"""The playbook's symptom tables, matched against a function's diff (dk diff prints the rows that fit).

A playbook table whose first header cell says "symptom" is `| asm symptom | source idiom |`. A row can be
matched by machine when its symptom names instructions for both sides, in one of these wordings:

    `A` where ours has `B`        the target has A, ours B      (also "where ours reassociates to")
    `A` against the target's `B`  ours has A, the target B      (also "where the target has/loads/does")
    `A` vs `B`                    either way round

A and B are instruction sequences in backticks (`addi; add`): only the mnemonics are compared, in order and
adjacent. `X`/`Y` means either. A row fits a function when, in one stretch of differing rows of the aligned
diff (one row of context each side), the target's side has its sequences and ours has ours, one of each
side touching a row that differs; one instruction against one (`cmplwi` vs `cmpwi`) must face each other in
one aligned row and work on the same operands. When both sides name the same mnemonic (`fcmpu f, 0` vs `fcmpu 0, f`) the row fits an
aligned pair whose operands are the same ones in another order. Rows in other wordings are prose for people
and never match.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

_MNEMONIC = re.compile(r"[a-z][a-z0-9]*[.+-]?")
_SPLITS = (                                     # (wording, which side the text before it describes)
    (re.compile(r"\bwhere ours (?:has|reassociates to|keeps|is)\b"), "target"),
    (re.compile(r"\bagainst the target's\b"), "ours"),
    (re.compile(r"\bwhere the target (?:has|does|loads)\b"), "ours"),
    (re.compile(r"\bvs\b"), "either"),
)
Group = list[list[str]]                         # alternatives (`X`/`Y`), each a mnemonic sequence


@dataclass
class Row:
    path: str
    line: int
    symptom: str
    idiom: str
    first: list[Group] | None = None            # the side written first, and the other
    second: list[Group] | None = None
    first_is: str = ""                          # "target", "ours" or "either"


def _groups(text: str) -> list[Group] | None:
    """The backticked instruction sequences of one side; None when a snippet is not instructions."""
    groups: list[Group] = []
    last_end = None
    for m in re.finditer(r"`([^`]+)`", text):
        seq = []
        for piece in m[1].split(";"):
            word = piece.split()[0] if piece.split() else ""
            if not _MNEMONIC.fullmatch(word) or len(word) < 2:
                return None
            seq.append(word.rstrip("+-"))
        if last_end is not None and text[last_end:m.start()] == "/":
            groups[-1].append(seq)
        else:
            groups.append([seq])
        last_end = m.end()
    return groups or None


def parse_symptom(row: Row) -> Row:
    """Fill the row's two sides when its symptom is in a wording a machine can match."""
    for pattern, first_is in _SPLITS:
        m = pattern.search(row.symptom)
        if m is None:
            continue
        first, second = _groups(row.symptom[:m.start()]), _groups(row.symptom[m.end():])
        if first and second:
            row.first, row.second, row.first_is = first, second, first_is
        return row
    return row


def load_rows(playbook: Path, root: Path | None = None) -> list[Row]:
    """Every row of the playbook's symptom tables (a table whose first header cell says "symptom")."""
    rows = []
    for path in sorted(playbook.glob("*.md")):
        in_table = False
        for no, line in enumerate(path.read_text(errors="replace").splitlines(), 1):
            if not line.startswith("|"):
                in_table = False
                continue
            cells = [c.strip().replace("\\|", "|") for c in re.split(r"(?<!\\)\|", line.strip().strip("|"))]
            if not in_table:
                in_table = "symptom" in cells[0].lower()
                continue
            if len(cells) < 2 or set(cells[0]) <= set("-: "):
                continue
            rel = str(path.relative_to(root)) if root is not None else path.name
            rows.append(parse_symptom(Row(rel, no, cells[0], cells[1])))
    return rows


def _mnemonic(entry: dict) -> str | None:
    for part in entry.get("instruction", {}).get("parts", []):
        if "opcode" in part:
            return part["opcode"].get("mnemonic")
    return None


def _args(entry: dict) -> list[str]:
    out = []
    for part in entry.get("instruction", {}).get("parts", []):
        if "arg" in part:
            v = part["arg"]
            out.append(str(next(iter(v.values()))) if isinstance(v, dict) else str(v))
    return out


def _regions(differs: list[bool]) -> list[tuple[int, int]]:
    """Stretches of differing rows, each with one row of context either side: [lo, hi)."""
    out, i, n = [], 0, len(differs)
    while i < n:
        if not differs[i]:
            i += 1
            continue
        j = i
        while j < n and differs[j]:
            j += 1
        out.append((max(0, i - 1), min(n, j + 1)))
        i = j
    return out


def _has(side: list[tuple[str, bool]], groups: list[Group]) -> bool:
    """Every group has an alternative in the side's instructions (adjacent, in order), and one of them touches
    a row that differs (the others may sit in the context row beside it)."""
    names = [m for m, _ in side]
    touched = False
    for group in groups:
        found = None
        for seq in group:
            for at in range(len(names) - len(seq) + 1):
                if names[at:at + len(seq)] == seq:
                    differs = any(d for _, d in side[at:at + len(seq)])
                    found = differs if found is None else (found or differs)
        if found is None:
            return False
        touched = touched or found
    return touched


def _same_place(a: list[str], b: list[str]) -> bool:
    """Two instructions that face each other work on the same thing: with as many operands each, every operand
    after the first is the same (`lfs f0, 8(r3)` / `lwz r0, 8(r3)`, `cmplwi r4, 0` / `cmpwi r4, 0`); otherwise
    they share a register. Rows of a stretch that is merely out of step fail this."""
    if len(a) == len(b):
        return len(a) > 1 and a[1:] == b[1:]
    return bool({x for x in a if re.fullmatch(r"[rf]\d+", x)} & {x for x in b if re.fullmatch(r"[rf]\d+", x)})


def fits(row: Row, target: list[dict], ours: list[dict]) -> str:
    """"" when the row does not fit this aligned diff; else which way round: "target" (the target has the
    side written first) or "ours"."""
    if row.first is None or row.second is None:
        return ""
    n = max(len(target), len(ours))
    t = [target[i] if i < len(target) else {} for i in range(n)]
    o = [ours[i] if i < len(ours) else {} for i in range(n)]
    differs = [bool(t[i].get("diff_kind") or o[i].get("diff_kind")) for i in range(n)]
    same = row.first == row.second
    for way in (("target", "ours") if row.first_is == "either" else (row.first_is,)):
        on_target, on_ours = (row.first, row.second) if way == "target" else (row.second, row.first)
        if same:                                 # one mnemonic, operands in another order
            want = {seq[0] for group in row.first for seq in group if len(seq) == 1}
            for i in range(n):
                if differs[i] and _mnemonic(t[i]) in want and _mnemonic(t[i]) == _mnemonic(o[i]):
                    at, ao = _args(t[i]), _args(o[i])
                    if at != ao and sorted(at) == sorted(ao):
                        return way
            return ""
        if len(on_target) == 1 and len(on_ours) == 1 and all(len(q) == 1 for g in (on_target[0], on_ours[0]) for q in g):
            # one instruction against one: they must face each other in one aligned row (the instruction was
            # replaced), not merely both occur in a stretch that differs for another reason
            want_t, want_o = {q[0] for q in on_target[0]}, {q[0] for q in on_ours[0]}
            if any(differs[i] and _mnemonic(t[i]) in want_t and _mnemonic(o[i]) in want_o
                   and _same_place(_args(t[i]), _args(o[i])) for i in range(n)):
                return way
            continue
        for lo, hi in _regions(differs):
            ts = [(m, differs[i]) for i in range(lo, hi) if (m := _mnemonic(t[i]))]
            os_ = [(m, differs[i]) for i in range(lo, hi) if (m := _mnemonic(o[i]))]
            if _has(ts, on_target) and _has(os_, on_ours) and not (_has(os_, on_target) and _has(ts, on_ours)):
                return way
    return ""


def hints(rows: list[Row], target: list[dict], ours: list[dict], limit: int = 3) -> list[str]:
    """Lines for dk diff: the playbook rows that fit this function's diff, with the source idiom."""
    out = []
    for row in rows:
        way = fits(row, target, ours)
        if way:
            out.append(f"  playbook: {_clip(row.symptom)}")
            out.append(f"         -> {_clip(row.idiom)}  ({row.path}:{row.line})")
            if len(out) >= 2 * limit:
                break
    return out


def _clip(text: str, cap: int = 260) -> str:
    return text if len(text) <= cap else text[:cap - 1].rstrip() + "…"
