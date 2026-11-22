"""close --picker: the toolkit diagnoses, a picker chooses (council T79).

Before close's beam search, K single-compile turns: at each turn the toolkit lists the candidate edits its move
generators make for the current best state (`close --moves mix`'s generators: oracle orders, source moves, rank
solver, rewrite table), grouped by cause (the rule that made them) with up to PER_CAUSE edits per cause, each
shown as a SEARCH/REPLACE of the definition. The picker chooses one edit by number, or (a model only) writes a
small edit of the same kind; the toolkit compiles and scores it, keeps the best state and goes on from it. After
K turns the beam search starts from that best state with the compiles left (equal budget). Every step but the
pick is deterministic.

Pickers: `random` (the control: does the choice add anything over the menu itself?) and a model through
Ollama (`model:NAME`): a short prompt (the definition, the diagnosis in plain words, the numbered menu), a reply
constrained to `{"pick": N}` or `{"search": ..., "replace": ...}` by a JSON schema, thinking off. Each turn is
appended to `--pick-log` (JSONL): menu size, the pick, the score, the model's seconds.

`--free-edit` (council T80): no menu; the model writes up to `--edits` SEARCH/REPLACE edits of its own per turn
from the definition, the unit's exact siblings, the objdiff rows, the diagnosis and its earlier attempts with their
scores (FreeEditor below).
"""

from __future__ import annotations

import difflib
import json
import re
import random
import time
from dataclasses import dataclass, field

PER_CAUSE = 4               # edits per cause on the menu
MAX_CAUSES = 5              # causes on the menu
MAX_ITEMS = 16
HUNK_LINES = 10             # longest SEARCH or REPLACE shown

PLAIN = {                   # cause -> plain words, for the moves without a rewrite-table Rule
    "rank-solver": "registers are numbered in another order; a declaration order changes it",
    "oracle": "the compiler oracle says values are created in the wrong order; these reorder declarations",
}


@dataclass
class Item:
    rule: str
    label: str
    new: str
    search: str = ""
    replace: str = ""


@dataclass
class Turn:
    pick: int | None = None             # 0-based menu index
    edit: tuple[str, str] | None = None
    secs: float = 0.0
    tokens: int = 0
    error: str = ""


def plain(rule: str) -> str:
    from . import rewrites
    r = rewrites.BY_NAME.get(rule) or next((x for x in rewrites.SOURCE_RULES if x.name == rule), None)
    if r is not None:
        return f"{r.symptom}; {r.idiom}"
    return PLAIN.get(rule.split(":")[0], rule)


def hunk(old: str, new: str) -> tuple[str, str]:
    """The smallest changed line stretch of two sources, as (search, replace) text (whole lines)."""
    a, b = old.splitlines(keepends=True), new.splitlines(keepends=True)
    ops = [o for o in difflib.SequenceMatcher(None, a, b, autojunk=False).get_opcodes() if o[0] != "equal"]
    if not ops:
        return "", ""
    i1, j1 = ops[0][1], ops[0][3]
    i2, j2 = ops[-1][2], ops[-1][4]
    if i1 == i2:                                     # a pure insertion: anchor it on the line before
        i1, j1 = max(0, i1 - 1), max(0, j1 - 1)
    return "".join(a[i1:i2]), "".join(b[j1:j2])


def menu(gens: dict[str, list[tuple[str, str, str]]], text: str, seen: set[str]) -> list[Item]:
    """Up to MAX_CAUSES causes (rules) dealt across the generators in their own order, PER_CAUSE edits each;
    an edit is listed once and never when it was compiled before."""
    groups: dict[str, list[Item]] = {}
    order: list[str] = []
    streams = [list(v) for v in gens.values()]
    k = 0
    while any(k < len(s) for s in streams):
        for s in streams:
            if k >= len(s):
                continue
            rule, label, new = s[k]
            if new in seen or new == text:
                continue
            g = groups.get(rule)
            if g is None:
                if len(order) >= MAX_CAUSES:
                    continue
                g = groups[rule] = []
                order.append(rule)
            if len(g) < PER_CAUSE and all(x.new != new for x in g):
                search, replace = hunk(text, new)
                if search and search.count("\n") <= HUNK_LINES and replace.count("\n") <= HUNK_LINES:
                    g.append(Item(rule, label, new, search, replace))
        k += 1
    out = [x for r in order for x in groups[r]]
    return out[:MAX_ITEMS]


def prompt(definition: str, diagnosis: list[str], items: list[Item], percent: float) -> list[dict]:
    lines = [f"A C/C++ function compiles to {percent:.2f}% of the original machine code. Pick the one edit most "
             "likely to make it match exactly.", "", "Function:", definition.rstrip(), "", "Diagnosis:"]
    lines += [f"- {d}" for d in diagnosis] or ["- (none)"]
    lines += ["", "Candidate edits (each SEARCH occurs once in the source):"]
    last = None
    for n, it in enumerate(items, 1):
        if it.rule != last:
            lines.append(f"Cause [{it.rule}]: {plain(it.rule)}")
            last = it.rule
        lines.append(f"{n}. {' '.join(it.label.split())[:80]}")
        lines.append("   SEARCH:\n" + _indent(it.search) + "   REPLACE:\n" + _indent(it.replace))
    lines += ["", 'Reply with JSON only: {"pick": N} for edit N, or {"search": "...", "replace": "..."} for a small '
              "edit of the same kind that is not listed."]
    return [{"role": "user", "content": "\n".join(lines)}]


def _indent(s: str) -> str:
    return "".join("     " + x + ("\n" if not x.endswith("\n") else "") for x in s.splitlines(keepends=True))


def schema(n: int) -> dict:
    return {"anyOf": [
        {"type": "object", "properties": {"pick": {"type": "integer", "enum": list(range(1, n + 1))}},
         "required": ["pick"], "additionalProperties": False},
        {"type": "object", "properties": {"search": {"type": "string", "minLength": 1}, "replace": {"type": "string"}},
         "required": ["search", "replace"], "additionalProperties": False}]}


def parse(reply: str, n: int) -> Turn:
    try:
        obj = json.loads((reply or "").strip())
    except ValueError:
        return Turn(error="not JSON")
    if isinstance(obj, dict) and isinstance(obj.get("pick"), int) and 1 <= obj["pick"] <= n:
        return Turn(pick=obj["pick"] - 1)
    if isinstance(obj, dict) and isinstance(obj.get("search"), str) and isinstance(obj.get("replace"), str) \
            and obj["search"].strip() and obj["search"] != obj["replace"]:
        return Turn(edit=(obj["search"], obj["replace"]))
    return Turn(error="no pick or edit")


class RandomPicker:
    name = "random"

    def __init__(self, seed: str):
        self.rng = random.Random(seed)

    def __call__(self, definition: str, diagnosis: list[str], items: list[Item], percent: float) -> Turn:
        return Turn(pick=self.rng.randrange(len(items)))


class ModelPicker:
    def __init__(self, client, model: str, temperature: float = 0.3, num_ctx: int = 8192):
        self.client, self.model, self.name = client, model, f"model:{model}"
        self.options = {"temperature": temperature, "num_ctx": num_ctx, "num_predict": 400}

    def __call__(self, definition: str, diagnosis: list[str], items: list[Item], percent: float) -> Turn:
        body = {"model": self.model, "messages": prompt(definition, diagnosis, items, percent), "stream": False,
                "options": self.options, "keep_alive": "15m", "format": schema(len(items)), "think": False}
        t0 = time.time()
        try:
            r = self.client._call("/api/chat", body)
        except (OSError, ValueError) as e:
            return Turn(error=f"model call failed: {e}"[:200], secs=time.time() - t0)
        t = parse(r.get("message", {}).get("content", ""), len(items))
        t.secs = (r.get("total_duration") or 0) / 1e9 or (time.time() - t0)
        t.tokens = int(r.get("prompt_eval_count") or 0) + int(r.get("eval_count") or 0)
        return t


def picker_for(spec: str, seed: str, url: str | None = None, free: bool = False, edits: int = 4,
               think: bool = False, num_ctx: int = 16384, num_gpu: int = 0):
    """`free` (--free-edit, a model only): the model writes its own edits, no menu (FreeEditor)."""
    if spec == "random" and not free:
        return RandomPicker(seed)
    if spec.startswith("model:"):
        from .llmtry import DEFAULT_URL, Ollama
        if free:
            return FreeEditor(Ollama(url or DEFAULT_URL), spec.split(":", 1)[1], edits, think, num_ctx=num_ctx,
                              num_gpu=num_gpu)
        return ModelPicker(Ollama(url or DEFAULT_URL), spec.split(":", 1)[1])
    raise ValueError(f"unknown picker {spec!r} (random, model:NAME)")


def apply_edit(text: str, lo: int, hi: int, search: str, replace: str) -> str | None:
    """The source with SEARCH replaced inside [lo, hi) (the definition), or None unless it occurs once there."""
    body = text[lo:hi]
    if body.count(search) != 1:
        return None
    return text[:lo] + body.replace(search, replace) + text[hi:]


@dataclass
class PickLog:
    turns: list[dict] = field(default_factory=list)

    def add(self, **kw) -> None:
        self.turns.append(kw)


# ---- --free-edit: the model writes its own edits (council T80) ------------------------------------------------
#
# No menu: each turn the model sees the current best definition, the unit's exact sibling functions (llmrich),
# the objdiff rows (target | ours), the toolkit's diagnosis and every earlier attempt with its score, and writes
# up to `edits` SEARCH/REPLACE blocks. Each block is applied alone to the current best definition, compiled and
# scored; the best state is kept (ties keep the older) and the next turn starts from it.

FREE_RULES = """You are matching a decompilation: C/C++ that Metrowerks CodeWarrior for GameCube (mwcc, optimized)
compiles to exactly the target's PowerPC instructions. You fix ONE function that is almost right.
- Keep the code faithful: what the original programmers wrote, with the declarations it already uses.
- Never use: volatile, #pragma, asm, the register keyword, pad/dummy variables or members, invented
  switch cases, casts to a type's own type, or field access as pointer plus offset.
- Do not add functions or globals. C++98 (C for a .c unit): no nullptr, auto, constexpr, lambdas.
- Typical levers: declaration order and scope of locals, a temporary named or folded, statement order,
  loop form (for/while, index vs pointer), signed vs unsigned, expression operand order, if/else vs ?:,
  early return vs nested if, an inline accessor vs a direct field read."""

FREE_FORMAT = """Write up to {n} DIFFERENT edits, each its own block. Each is applied ALONE to the current definition
(not on top of the others), compiled and scored. SEARCH must be copied character for character from the
current definition and occur in it exactly once; REPLACE must change the code (an edit that changes nothing
is rejected); keep each edit small. Before each block write ONE short line (at most 25 words): what the
target does differently and how this edit changes it. No other analysis: start with the first edit at once.
<<<<<<< SEARCH
old lines
=======
new lines
>>>>>>> REPLACE"""

HISTORY = 12                    # earlier attempts shown (the newest)


@dataclass
class FreeTurn:
    edits: list[tuple[str, str]] = field(default_factory=list)
    secs: float = 0.0
    tokens: int = 0             # generated
    prompt_tokens: int = 0
    tps: float = 0.0            # generated tokens per second (Ollama's eval_duration)
    noop: int = 0               # blocks whose REPLACE equals SEARCH
    error: str = ""
    reply: str = ""


def free_prompt(definition: str, percent: float, rows: list[str], diagnosis: list[str], siblings: str,
                history: list[tuple[str, str]], n: int) -> list[dict]:
    parts = []
    if siblings:
        parts += [siblings, ""]
    parts += [f"## The function now: {percent:.2f}% of the target", "```cpp", definition.rstrip(), "```", "",
              "Diff (target | ours; `arg` = operands differ, `op`/`rep` = another instruction, `+`/`-` = missing):"]
    parts += (rows or ["  (no rows)"]) + [""]
    if diagnosis:
        parts += ["Toolkit diagnosis:"] + [f"- {d}" for d in diagnosis] + [""]
    if history:
        parts += ["Earlier attempts (each applied alone to the best definition of its turn) and their results:"]
        parts += [f"- {a} -> {r}" for a, r in history[-HISTORY:]] + [""]
    parts.append(f"Your edits (up to {n}, each different from the earlier attempts):")
    return [{"role": "system", "content": FREE_RULES + "\n\n" + FREE_FORMAT.format(n=n)},
            {"role": "user", "content": "\n".join(parts)}]


def parse_edits(reply: str, n: int) -> list[tuple[str, str]]:
    """The reply's SEARCH/REPLACE blocks (thinking stripped), first n distinct well-formed ones."""
    return blocks(reply, n)[0]


_FENCE = re.compile(r"```[\w+]*\n(.*?)```", re.S)


def blocks(reply: str, n: int, definition: str = "") -> tuple[list[tuple[str, str]], int]:
    """(first n distinct well-formed edits, blocks that change nothing) of a reply, thinking stripped. A reply
    with no SEARCH/REPLACE block whose code fences hold whole definitions (starting with `definition`'s first
    line) counts each such fence as an edit of the whole definition."""
    from .llmagent import _EDIT, _THINK
    text = _THINK.sub("", reply or "")
    pairs = _EDIT.findall(text)
    head = definition.strip().split("\n", 1)[0].strip()
    if not pairs and head:
        pairs = [(definition, f.strip("\n") + ("\n" if definition.endswith("\n") else ""))
                 for f in _FENCE.findall(text) if f.strip().startswith(head)]
    out: list[tuple[str, str]] = []
    noop = 0
    for old, new in pairs:
        if old.strip() and old.strip() == new.strip():
            noop += 1
        elif old.strip() and (old, new) not in out:
            out.append((old, new))
        if len(out) == n:
            break
    return out, noop


def edit_summary(search: str, replace: str, width: int = 200) -> str:
    short = lambda t: " ".join(t.split())[:width // 2]
    return f"`{short(search)}` -> `{short(replace)}`"


class FreeEditor:
    free = True

    def __init__(self, client, model: str, edits: int = 4, think: bool = False, temperature: float = 0.7,
                 num_ctx: int = 16384, num_predict: int = 1536, num_gpu: int = 0):
        self.client, self.model, self.name, self.edits, self.think = client, model, f"model:{model}", edits, think
        self.options = {"temperature": temperature, "top_p": 0.9, "num_ctx": num_ctx,
                        "num_predict": num_predict * (4 if think else 1)}
        if num_gpu > 0:                 # layers on the GPU: leaves VRAM for the desktop on a shared card
            self.options["num_gpu"] = num_gpu

    def __call__(self, definition: str, percent: float, rows: list[str], diagnosis: list[str], siblings: str,
                 history: list[tuple[str, str]], seed: int = 0) -> FreeTurn:
        body = {"model": self.model, "messages": free_prompt(definition, percent, rows, diagnosis, siblings, history,
                                                             self.edits),
                "stream": False, "options": {**self.options, "seed": seed}, "keep_alive": "15m", "think": self.think}
        t0 = time.time()
        try:
            r = self.client._call("/api/chat", body)
        except (OSError, ValueError) as e:
            return FreeTurn(error=f"model call failed: {e}"[:200], secs=time.time() - t0)
        reply = r.get("message", {}).get("content", "")
        edits, noop = blocks(reply, self.edits, definition)
        t = FreeTurn(edits, reply=reply, noop=noop)
        t.secs = (r.get("total_duration") or 0) / 1e9 or (time.time() - t0)
        t.tokens, t.prompt_tokens = int(r.get("eval_count") or 0), int(r.get("prompt_eval_count") or 0)
        if r.get("eval_duration"):
            t.tps = t.tokens / (r["eval_duration"] / 1e9)
        if not t.edits:
            t.error = (f"{noop} block(s), each with REPLACE the same as SEARCH (no change)" if noop
                       else "no SEARCH/REPLACE block")
        return t
