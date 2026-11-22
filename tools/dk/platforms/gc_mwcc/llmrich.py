"""llm-try --context rich: the unit's already-matched sibling functions as worked examples.

A first draft of an unwritten or far function reads better when the model sees how this unit's
own exact functions were written: the same class's members first (their field names, call forms
and idioms), then the functions nearest by address (the same source file region), capped by a
character budget. The rest of the rich prompt (v7 declarations from the included headers, the
m2c draft, the one-definition contract) lives in llmtry.prepare / build_messages.
"""
from __future__ import annotations

import json

BUDGET_CHARS = 9000                 # about 2.5k tokens of sibling source
MAX_SIBLINGS = 6


def owner(symbol: str) -> str:
    """The class path of a mangled member (`A::B`), or "" for a free function or an unknown symbol."""
    try:
        from .demangle import demangle
        dm = demangle(symbol)
    except Exception:
        return ""
    return "::".join(dm.quals) if dm is not None and dm.quals else ""


def pick(cands: list[dict], target_addr: int, target_cls: str, budget: int = BUDGET_CHARS,
         limit: int = MAX_SIBLINGS) -> list[dict]:
    """Siblings to show: `cands` rows {name, address, cls, source}; the target's own class first,
    then the nearest by address; a row larger than half the budget is skipped, the rest fill it."""
    ranked = sorted(cands, key=lambda c: (not (target_cls and c.get("cls") == target_cls),
                                          abs(int(c.get("address", 0)) - target_addr), c["name"]))
    out, used = [], 0
    for c in ranked:
        cost = len(c["source"]) + 40
        if cost > budget // 2 or used + cost > budget:
            continue
        out.append(c)
        used += cost
        if len(out) == limit:
            break
    return sorted(out, key=lambda c: int(c.get("address", 0)))


def render(picked: list[dict]) -> str:
    if not picked:
        return ""
    parts = ["## Functions of this same unit already matched exactly (the house style: follow their types, "
             "field names and idioms)"]
    for c in picked:
        parts.append(f"```cpp\n{c['source'].strip()}\n```")
    return "\n\n".join(parts)


def addresses(report: dict, unit_name: str) -> dict[str, int]:
    for u in report.get("units", []):
        if u.get("name") == unit_name:
            return {f["name"]: int(f.get("metadata", {}).get("virtual_address", 0) or 0) for f in u.get("functions", [])}
    return {}


def unit_siblings(cfg, unit: dict, src: str, symbol: str, budget: int = BUDGET_CHARS) -> str:
    """The rendered sibling section for `symbol` in `unit` (exact functions with their own definition)."""
    from .llmtry import exact_functions
    from .trycmd import definition
    try:
        report = json.loads(cfg.report.read_text())
    except (OSError, ValueError):
        report = {}
    addr = addresses(report, unit["name"])
    cands = []
    for f in exact_functions(cfg, unit, src):
        if f["function"] == symbol:
            continue
        span = definition(src, f["function"])
        if span is None:
            continue
        cands.append({"name": f["function"], "address": addr.get(f["function"], 0), "cls": owner(f["function"]),
                      "source": src[span[0]:span[1]]})
    return render(pick(cands, addr.get(symbol, 0), owner(symbol), budget))
