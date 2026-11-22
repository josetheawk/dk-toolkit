"""Re-read vs reuse of a memory value, and walking-pointer copies, between the target and ours.

Behaviour of the compiler's common-subexpression / alias rules, each checked with probes on the real
compiler (playbook/gamecube-mwcc.md, "re-read or reuse"):

- A load is reused (CSE, across branches and joins too) unless something between the two reads may write it.
- These writes kill every earlier load through a pointer (`p->x`, `this->m`, `a[i]`, a reference): any store
  through a pointer, whatever its type (int, float, char) or struct (also another field of the same object,
  `p->y = 0` kills `p->x`); a store to a scalar global (`g = 1`, a 4-byte struct global, a static); an
  array element at a variable index (`gi[i] = 1`); every call.
- A store to a global array element or struct member at a CONSTANT index/offset (`garr[1] = 0`, `gs.y = 0`)
  does not kill loads through pointers; but a store through a pointer does kill loads of such globals.
- A `const T*` / `const T&` pointee is also kept across scalar-global stores, never across pointer stores or
  calls.
- No size or distance limit: a long function CSEs as much as a short one.
- One exception keeps both loads with no write between them: one read through an expression of the base
  (`g->a->x`, an accessor `Acc()->x`) and the other through a named pointer local to the same base declared
  BEFORE the first read (`T* p = g->a;` ... `p->x`). The base register is shared but both loads stay. Any other
  arrangement merges them. Check this before reaching for `volatile`. Seen only with a base rooted in a
  global pointer (`g->a`); with a parameter, a stack object or a variable-index array element as the base
  the loads merge or the base is reloaded, so there a no-write re-read still means `volatile`.
- Loops: an index `p[i]` becomes a strength-reduced pointer (a loop-pass temp, coloured before the counter);
  the base register itself walks when the base is dead after the loop, else it is copied first (`mr`).
  `p++` written out walks the variable's own register (coloured with the locals/parameters).
"""

from __future__ import annotations

import re
from collections import Counter

LOAD = re.compile(r"(lbz|lhz|lha|lwz|lfs|lfd) ([rf]\d+), (-?(?:0x[0-9a-f]+|\d+)|[^,()]+@[a-z0-9]+)\((r\d+)\)")
COPY = re.compile(r"f?mr ([rf]\d+), ([rf]\d+)")
STEP = re.compile(r"addi (r\d+), \1, -?(?:0x[0-9a-f]+|\d+)")


def _text(entry: dict) -> str:
    return entry.get("instruction", {}).get("formatted", "") if entry else ""


def load_rows(target: list[dict], ours: list[dict]) -> tuple[list[str], list[str]]:
    """Aligned rows where one side loads `op ...(base)` and the other copies a register or has nothing:
    (offsets the target re-reads where ours reuses, offsets the target reuses where ours re-reads)."""
    reread, reuse = [], []
    for t, o in zip(target, ours):
        a, b = _text(t), _text(o)
        la, lb = LOAD.fullmatch(a), LOAD.fullmatch(b)
        if la and not lb and (not b or COPY.fullmatch(b)):
            reread.append(f"{la.group(1)} {la.group(3)}")
        elif lb and not la and (not a or COPY.fullmatch(a)):
            reuse.append(f"{lb.group(1)} {lb.group(3)}")
    if not reread and not reuse:   # unaligned: compare the load multisets
        ct = Counter(f"{m.group(1)} {m.group(3)}" for e in target if (m := LOAD.fullmatch(_text(e))))
        co = Counter(f"{m.group(1)} {m.group(3)}" for e in ours if (m := LOAD.fullmatch(_text(e))))
        reread = sorted((ct - co).elements())
        reuse = sorted((co - ct).elements())
    return reread, reuse


def base_copies(instructions: list[dict]) -> int:
    """`mr rA, rB` where rA is later stepped by `addi rA, rA, K`: a walking pointer copied from a base
    that stays alive."""
    text = [_text(e) for e in instructions]
    n = 0
    for i, t in enumerate(text):
        m = COPY.fullmatch(t)
        if m and m.group(1).startswith("r") and any(
                (s := STEP.fullmatch(u)) and s.group(1) == m.group(1) for u in text[i + 1:]):
            n += 1
    return n


def advice(target: list[dict], ours: list[dict]) -> list[str]:
    out = []
    reread, reuse = load_rows(target, ours)
    if reread:
        out.append("the target re-reads " + ", ".join(sorted(set(reread))) + " where ours reuses an earlier load: "
                   "in the target something between the two reads may write it. Look for the write the original "
                   "had between them: a store through any pointer (another field of the same object counts), a "
                   "scalar global or static, an array element at a variable index, or a call (a non-inlined "
                   "helper); a `const T*` pointer is kept across scalar-global stores, so drop the const there. "
                   "If there is no write between them, the original read one copy through the base expression "
                   "(or an accessor) and the other through a named pointer local declared before the first "
                   "read (only seen with a base rooted in a global pointer; with a parameter or stack base it means `volatile`): try that before `volatile`. Casts and operand order never stop the reuse")
    if reuse:
        out.append("the target reuses " + ", ".join(sorted(set(reuse))) + " where ours re-reads it: ours has a "
                   "write between the two reads that the target did not have there (move it before the first read "
                   "or after the second); a global's array element or member at a constant index does not kill "
                   "pointer loads but a scalar global does, and a `const T*` parameter survives scalar-global "
                   "stores")
    bt, bo = base_copies(target), base_copies(ours)
    if bt > bo:
        out.append("the target copies a base into a walking pointer (`mr` then `addi` per pass) where ours walks "
                   "the base itself: in the target the base stays alive (used after the loop or elsewhere in it), "
                   "or the loop indexes `p[i]` from a pointer that is used again")
    elif bo > bt:
        out.append("ours copies a base into a walking pointer where the target walks the base register itself: "
                   "the target's base is dead after the loop (no later use of it; write `p[i]` from the parameter "
                   "or step the parameter with `p++`)")
    return out
