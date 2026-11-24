"""dk try: compile alternative versions of one function and score each, without touching the source.

  ./dk try <unit> <fn> VARIANTS.cpp [--apply]
  ./dk try <unit> <fn> [VARIANTS.cpp] [--replace OLD NEW]… [--atoms FILE] [--grid] [--oracle]   (tryatoms.py)

VARIANTS.cpp holds the alternatives, separated by lines `// ---`; a variant may start with a line
`// label: …` that names it. A variant that defines the function replaces its definition in the unit's
source (it may bring its own helpers, types or statics with it; a function it defines again, such as an
inline helper it rewrites, replaces the source's copy). A variant that defines only helpers or inlines
is merged by name: each definition replaces the unit's one of that name and the function stays as it
is (merge_variant; what cannot be merged is named, not compiled). Each is compiled privately in
parallel and reported as `vK [label or FILE#K]` with the function's score, a one-line summary of what it
changed, any function of the unit that it makes worse, `same code as …` for a repeat; a variant whose
text repeats an earlier one is collapsed, not compiled; the last line says which is best and why.
`--apply` writes the best one into the source when it is exact and nothing else got worse;
`--apply-best` also writes a better near miss (strictly higher than the current source, nothing else worse).

Why: the inner loop of matching by hand is "write three versions of this body, see which one
scores best"; without this every agent scripts it again (copy the file, splice, compile, score).
"""

from __future__ import annotations

import argparse
import shutil
from dataclasses import dataclass
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from ...core import cbody
from ...core.command import BUILD_ERROR, MISMATCH, OK, USAGE, Command, hint
from ...core.config import Config
from .closecmd import plain_name
from .jobs import resolve
from .matching import MatchError, compile_errors, resolve_unit, score
from .reorder import compile_variant

SEPARATOR = "// ---"


def split_variants(text: str) -> list[str]:
    chunks, cur = [], []
    for line in text.splitlines(keepends=True):
        if line.strip() == SEPARATOR:
            chunks.append("".join(cur))
            cur = []
        else:
            cur.append(line)
    chunks.append("".join(cur))
    return [c.strip("\n") + "\n" for c in chunks if c.strip()]


def scopes(src: str) -> list[tuple[int, int, str]]:
    """(open, close, name) of each namespace, class, struct or union body in the file."""
    out, stack, head = [], [], 0
    toks = cbody.tokens(src)
    for i, t in enumerate(toks):
        if t.kind == "pp" or (t.kind == "op" and t.text in (";", "}")):
            if t.kind == "op" and t.text == "}" and stack:
                opened, name = stack.pop()
                if name:
                    out.append((opened, t.start, name))
            head = i + 1
        elif t.kind == "op" and t.text == "{":
            words = [x.text for x in toks[head:i]]
            name = ""
            for k, w in enumerate(words):
                if w in ("namespace", "class", "struct", "union") and k + 1 < len(words) and \
                        cbody.IDENT.fullmatch(words[k + 1]) and "=" not in words:
                    name = words[k + 1]
                    break
            stack.append((t.start, name))
            head = i + 1
    return out


def qualified(f, spans: list[tuple[int, int, str]]) -> list[str]:
    """The function's full name as parts: the scopes it is defined in, then its name as written."""
    outer = [name for lo, hi, name in sorted(spans) if lo < f.head_start < hi]
    return outer + f.name.split("::")


def _param_count(src: str, f) -> int | None:
    head = src[f.head_start:f.open]
    last = f.name.split("::")[-1]
    at = head.rfind(last)
    lo = head.find("(", at if at >= 0 else 0)
    if lo < 0:
        return None
    depth, parts, cur = 0, [], ""
    for c in head[lo:]:
        if c in "(<[":
            depth += 1
            if depth == 1:
                continue
        elif c in ")>]":
            depth -= 1
            if depth == 0:
                break
        if c == "," and depth == 1:
            parts.append(cur)
            cur = ""
        else:
            cur += c
    parts.append(cur)
    parts = [p.strip() for p in parts]
    return 0 if parts in ([""], ["void"]) else len(parts)


def _suffix(a: list[str], b: list[str]) -> bool:
    """One qualifier ends the other (a namespace may be written around the definition or not)."""
    n = min(len(a), len(b))
    return n > 0 and a[-n:] == b[-n:]


def candidates(src: str, symbol: str) -> list:
    """The definitions in `src` that the symbol may name: by name, then (when that leaves several or
    a member of another class) by the mangled class qualifiers and the parameter count."""
    from .demangle import demangle
    plain = plain_name(symbol)
    fns = cbody.functions(src)
    hits = [f for f in fns if f.name.split("::")[-1] == plain or f.name == plain]
    try:
        dm = demangle(symbol)
    except Exception:                                # not a mangled name
        dm = None
    want = list(dm.quals) if dm is not None and dm.quals else []
    if not hits or not want:
        return hits
    spans = scopes(src)
    def qual(f):
        return qualified(f, spans)[:-1]
    if len(hits) == 1:
        q = qual(hits[0])
        return hits if not q or _suffix(q, want) else []
    hits = [f for f in hits if _suffix(qual(f), want)]
    if len(hits) > 1 and dm is not None:
        same = [f for f in hits if _param_count(src, f) == len(dm.params)]
        hits = same or hits
    return hits


def in_header(cfg: Config, src: str, symbol: str, seen: set | None = None, depth: int = 0) -> str | None:
    """The header (followed through the source's quoted includes) that defines the function."""
    import re
    seen = set() if seen is None else seen
    for inc in re.findall(r'^\s*#\s*include\s+"([^"]+)"', src, re.M):
        for base in ("include", "src"):
            p = cfg.root / base / inc
            if p.is_file() and p not in seen:
                seen.add(p)
                text = p.read_text(errors="replace")
                if candidates(text, symbol):
                    return cfg.rel(p)
                if depth < 3 and (found := in_header(cfg, text, symbol, seen, depth + 1)):
                    return found
                break
    return None


def definition(src: str, symbol: str) -> tuple[int, int] | None:
    """The span (from its head to past its closing brace) of the function's definition."""
    hits = candidates(src, symbol)
    if len(hits) != 1:
        return None
    f = hits[0]
    return f.head_start, f.close + 1


def _definition_text(text: str, symbol: str) -> str:
    """The variant's definition of the function (the whole text when it has none), kept in the attempt memo."""
    span = definition(text, symbol)
    return text[span[0]:span[1]] if span else text


def attempt_key(text: str, symbol: str, base: str | None = None) -> str:
    """The attempt memo's key for a unit source: its definition of the function (core/attempts.py), so the
    same definition is the same attempt whether `try`, its atoms or `close` wrote it. With `base` (the unit's
    source the variant was made from), the lines the variant adds OUTSIDE the definition count too: two
    variants with one body and different helpers are different attempts."""
    from ...core import attempts
    span = definition(text, symbol)
    body = text[span[0]:span[1]] if span else text
    extra = ""
    bspan = definition(base, symbol) if base is not None and span else None
    if bspan:
        old = {line.strip() for line in (base[:bspan[0]] + base[bspan[1]:]).splitlines()}
        extra = "\n".join(line.strip() for line in (text[:span[0]] + text[span[1]:]).splitlines()
                          if line.strip() and line.strip() not in old)
    return attempts.key(body + ("\n//+ outside the definition\n" + extra if extra else ""))


def spliced(src: str, span: tuple[int, int], chunk: str) -> str:
    if span[0] == span[1]:                           # a new function: its own paragraph
        return src[:span[0]] + chunk.rstrip("\n") + "\n\n" + src[span[1]:]
    return src[:span[0]] + chunk.rstrip("\n") + src[span[1]:]


def without_redefined(src: str, symbol: str, chunk: str) -> tuple[str, list[str]]:
    """`src` without the other functions the variant defines again (a helper it rewrites), so
    the variant's version replaces them instead of clashing: (source, their names)."""
    plain = plain_name(symbol)
    mine = {f.name for f in cbody.functions(chunk)} - {plain}
    cuts = []
    for f in cbody.functions(src):
        if f.name in mine and f.name.split("::")[-1] != plain:
            cuts.append(f)
    by_name: dict[str, list] = {}
    for f in cuts:
        by_name.setdefault(f.name, []).append(f)
    cuts = [fs[0] for fs in by_name.values() if len(fs) == 1]   # an overload set stays as it is
    for f in sorted(cuts, key=lambda f: f.head_start, reverse=True):
        end = f.close + 1
        while end < len(src) and src[end] == "\n" and end - f.close <= 2:
            end += 1                                 # and the blank line after it
        src = src[:f.head_start] + src[end:]
    return src, sorted(f.name for f in cuts)


def variant_text(src: str, symbol: str, chunk: str, span: tuple[int, int],
                 locate=None) -> str:
    """The unit's source with the variant in place of the function (and of any helper it
    redefines). `locate(text)` finds the function's span again after a helper is cut."""
    base, cut = without_redefined(src, symbol, chunk)
    if not cut:
        return spliced(src, span, chunk)
    again = (locate or (lambda t: definition(t, symbol)))(base)
    return spliced(base, again if again is not None else span, chunk)


class MergeError(ValueError):
    """A variant that cannot be merged into the unit; the message names the definition at fault."""


LABEL = "// label:"


def variant_label(chunk: str) -> tuple[str, str]:
    """(label, chunk without it): a variant may start with a line `// label: …` that names it in the output."""
    first, _, rest = chunk.partition("\n")
    if first.strip().startswith(LABEL):
        return first.strip()[len(LABEL):].strip(), rest.lstrip("\n")
    return "", chunk


def _balance(chunk: str) -> None:
    try:
        toks = cbody.tokens(chunk)
    except Exception as e:                           # an unterminated string or comment
        raise MergeError(f"the variant does not tokenize ({e})") from None
    depth = {"{": 0, "(": 0}
    for t in toks:
        if t.kind == "op" and t.text in "{}()":
            k = "{" if t.text in "{}" else "("
            depth[k] += 1 if t.text in "{(" else -1
            if depth[k] < 0:
                raise MergeError(f"the variant has an unmatched `{t.text}` at line {chunk.count(chr(10), 0, t.start) + 1}")
    for k, close in (("{", "}"), ("(", ")")):
        if depth[k]:
            raise MergeError(f"the variant has {depth[k]} `{k}` without a `{close}`: a definition does not parse")


def _same_definition(src: str, src_fns: list, src_spans, chunk: str, f, chunk_spans) -> list:
    """The unit's definitions the variant's function `f` replaces: same name and scope (either may be written
    qualified or inside its class/namespace), then the same parameter count when several remain."""
    want = qualified(f, chunk_spans)
    hits = [g for g in src_fns if g.name.split("::")[-1] == want[-1] and _suffix(qualified(g, src_spans), want)]
    if len(hits) > 1:
        n = _param_count(chunk, f)
        hits = [g for g in hits if _param_count(src, g) == n] or hits
    return hits


def merge_variant(src: str, symbol: str, chunk: str, span: tuple[int, int], locate=None) -> tuple[str, str]:
    """(unit text, note) for one variant. A variant that defines the function replaces it (variant_text). One
    that defines only helpers or inlines is merged by name: each of its definitions replaces the unit's
    definition of that name (the function itself stays as it is), a definition the unit does not have yet and
    any declarations go in before the first replaced one. Raises MergeError naming what could not be merged."""
    if candidates(chunk, symbol):
        return variant_text(src, symbol, chunk, span, locate), ""
    _balance(chunk)
    fns = cbody.functions(chunk)
    target = plain_name(symbol)
    if span[0] == span[1]:
        raise MergeError(f"{target} is not written yet, so the variant must define it (it defines "
                         f"{', '.join(f.name for f in fns) or 'no function'})")
    if not fns:
        raise MergeError(f"the variant defines no function: neither {target} nor a helper parsed as a definition "
                         f"(a definition needs its head and a {{ }} body)")
    src_fns, src_spans, chunk_spans = cbody.functions(src), scopes(src), scopes(chunk)
    edits, replaced, added, added_names, taken = [], [], [], [], set()
    for f in fns:
        body = chunk[f.head_start:f.close + 1]
        hits = _same_definition(src, src_fns, src_spans, chunk, f, chunk_spans)
        if len(hits) > 1:
            where = ", ".join(f"line {src.count(chr(10), 0, g.head_start) + 1}" for g in hits[:4])
            raise MergeError(f"{f.name} has {len(hits)} definitions in the unit with that parameter count ({where}): "
                             f"write the variant with {target}'s whole definition instead")
        if not hits:
            added.append(body)
            added_names.append(f.name)
            continue
        g = hits[0]
        if g.head_start in taken:
            raise MergeError(f"the variant defines {f.name} twice")
        taken.add(g.head_start)
        if "::" in f.name and "::" not in g.name:   # written qualified, defined inside its class in the unit
            head = body[:f.open - f.head_start]
            body = head.replace(f.name, g.name, 1) + body[f.open - f.head_start:]
        edits.append((g.head_start, g.close + 1, body))
        replaced.append(g.name)
    rest, last = [], 0
    for f in fns:
        rest.append(chunk[last:f.head_start])
        last = f.close + 1
    rest.append(chunk[last:])
    extra = "".join(rest)
    meaningful = "\n".join(x for x in extra.splitlines() if x.strip() and not x.strip().startswith("//")).strip()
    if added or meaningful:
        top = [lo for lo, _hi, _b in edits if not any(a < lo < b for a, b, _n in src_spans)]
        at = min(top + [span[0]])
        at = src.rfind("\n", 0, at) + 1
        text = "\n\n".join(x.strip("\n") for x in ([meaningful] if meaningful else []) + added)
        edits.append((at, at, text + "\n\n"))
    out = src
    for lo, hi, new in sorted(edits, key=lambda e: e[0], reverse=True):
        out = out[:lo] + new + out[hi:]
    note = "merged: " + "; ".join(x for x in (
        f"replaced {', '.join(replaced)}" if replaced else "",
        f"added {', '.join(added_names)}" if added_names else "",
        "declarations added" if meaningful else "") if x) + f"; {target} kept as it is"
    return out, note


def change_summary(before: str, after: str) -> str:
    """One line for what a variant changed in the unit: the definitions it touched, lines added/removed and the
    first changed line (its line number in the variant's unit text)."""
    import difflib
    a, b = before.splitlines(), after.splitlines()
    lo = 0
    while lo < min(len(a), len(b)) and a[lo] == b[lo]:
        lo += 1
    hi = 0
    while hi < min(len(a), len(b)) - lo and a[-1 - hi] == b[-1 - hi]:
        hi += 1
    if lo == len(a) == len(b):
        return "(same as the current source)"
    plus = minus = 0
    first, touched = None, []
    lines_b = []
    for tag, i1, i2, j1, j2 in difflib.SequenceMatcher(a=a[lo:len(a) - hi], b=b[lo:len(b) - hi],
                                                        autojunk=False).get_opcodes():
        if tag == "equal":
            continue
        plus, minus = plus + j2 - j1, minus + i2 - i1
        lines_b += list(range(lo + j1, lo + max(j2, j1 + 1)))
        if first is None:
            first = (lo + j1 + 1, " ".join(b[lo + j1].split()) if j2 > j1 else "(lines removed)")
    if first is None:
        return "(whitespace only)"
    for f in cbody.functions(after):
        f0, f1 = after.count("\n", 0, f.head_start), after.count("\n", 0, f.close)
        if any(f0 <= n <= f1 for n in lines_b):
            touched.append(f.name)
    where = ", ".join(touched[:3]) + (" …" if len(touched) > 3 else "") if touched else "outside any function"
    return f"{where}: +{plus} -{minus} lines, first line {first[0]}: {first[1][:60]}"


def insertion_point(src: str, address: int, addresses: dict[str, int]) -> int:
    """Where a function not yet written goes: before the first defined function at a higher
    address (with the comment lines above it), else at the end of the file."""
    later = []
    for f in cbody.functions(src):
        plain = f.name.split("::")[-1]
        a = addresses.get(plain)
        if a is not None and a > address:
            later.append((a, f.head_start))
    if not later:
        return len(src.rstrip("\n")) + 1 if src.endswith("\n") else len(src)
    at = src.rfind("\n", 0, min(later)[1]) + 1
    while at > 0:
        prev = src.rfind("\n", 0, at - 1) + 1
        if src[prev:at].strip().startswith("//"):
            at = prev
        else:
            break
    return at


def locate_target(cfg: Config, src: str, source: Path, function: str):
    """Where the function's definition is in the unit's source: (span, locate, note). An unwritten
    function gets an empty span at its address and a `locate(text)` that finds that place again in
    a changed source; `note` says so. Raises MatchError when the function is not one definition."""
    span = definition(src, function)
    if span is not None:
        return span, None, ""
    from .dtk_symbols import read_symbols
    symbols = read_symbols(cfg.root / cfg.platform_options["symbols"])
    me = next((x for x in symbols if x.name == function), None)
    several = candidates(src, function)
    header = None if several else in_header(cfg, src, function)
    if header is not None:
        raise MatchError(f"{function} is defined in {header}, not in {cfg.rel(source)}: dk try changes "
                         f"only the unit's source (edit the header, or define the function out of line in the unit)")
    if me is None or several:
        spans = scopes(src)
        named = ", ".join("::".join(qualified(f, spans)) for f in several[:4])
        raise MatchError(f"{function} is not one definition in {cfg.rel(source)}"
                         + (f" (it could be any of {named})" if several else " nor a known symbol"))
    addresses = {}
    for x in symbols:
        if x.type == "function" and x.section == ".text":
            addresses.setdefault(plain_name(x.name) or x.name, x.address)
    at = insertion_point(src, me.address, addresses)

    def locate(text: str) -> tuple[int, int]:
        here = insertion_point(text, me.address, addresses)
        return here, here
    return (at, at), locate, (f"{function} is not written yet: each variant goes in by address "
                              f"(line {src.count(chr(10), 0, at) + 1})")


def label(current: str, variant: str) -> str:
    """The variant's first line that differs from the current definition (whitespace folded)."""
    import difflib
    a = [" ".join(x.split()) for x in current.splitlines()]
    b = [" ".join(x.split()) for x in variant.splitlines()]
    for tag, _i1, _i2, j1, j2 in difflib.SequenceMatcher(a=a, b=b, autojunk=False).get_opcodes():
        if tag in ("replace", "insert") and j1 < len(b):
            return f"line {j1 + 1}: {b[j1][:70]}"
        if tag == "delete":
            return f"line {j1 + 1}: (lines removed)"
    return "(same as the current definition)"


def diff_rows(cfg: Config, unit: dict, obj: Path, function: str) -> list[str]:
    """The function's target-vs-ours instruction rows (context 2) and stack map for one compiled object."""
    from .diffcmd import function_rows, stack_rows
    from .regs import _diff
    pair = _diff(cfg, unit, obj, function)
    if pair is None:
        return []
    return function_rows(pair[0], pair[1], 2) + stack_rows(pair[0], pair[1])


def clip_rows(rows: list[str], cap: int) -> str:
    """The rows joined, at most `cap` of them (0 = all), with a note when some are left out."""
    if cap <= 0 or len(rows) <= cap:
        return "\n".join(rows)
    return "\n".join(rows[:cap]) + f"\n    … {len(rows) - cap} more rows (--show-rows 0 prints them all)"


def show_variant(cfg: Config, unit: dict, text: str, function: str, work: Path, cap: int) -> None:
    """Compile one variant's unit text privately and print its diff (`--show` after an atoms run)."""
    obj, _err = compile_variant(cfg, unit, text, work)
    try:
        rows = diff_rows(cfg, unit, obj, function) if obj is not None else []
    finally:
        shutil.rmtree(work, ignore_errors=True)
    print(clip_rows(rows, cap) if rows else "    (no diff rows: the variant does not compile or the function is missing)")


def run(cfg: Config, args: argparse.Namespace) -> int:
    try:
        unit = resolve_unit(cfg, args.unit)
    except MatchError as e:
        print(f"error: {e}")
        return USAGE
    source = cfg.root / unit["metadata"]["source_path"]
    src = source.read_text()
    try:
        span, locate, note = locate_target(cfg, src, source, args.function)
    except MatchError as e:
        print(f"error: {e}")
        return USAGE
    if note:
        print(note)
    from ...core import attempts
    memo = attempts.load(cfg.root, args.function)
    if getattr(args, "tried", False):
        for line in attempts.summary(memo, top=40) or [f"attempt memo: nothing recorded for {args.function} yet"]:
            print(line)
        return OK
    for line in attempts.summary(memo):
        print(line)
    variants = split_variants(Path(args.variants).read_text()) if args.variants else []
    fname = Path(args.variants).name if args.variants else ""
    vs: list[Variant] = []
    for k, chunk in enumerate(variants, 1):
        lab, chunk = variant_label(chunk)
        v = Variant(k, lab or f"{fname}#{k}", chunk)
        try:
            v.text, v.note = merge_variant(src, args.function, chunk, span, locate)
            v.summary = change_summary(src, v.text)
        except MergeError as e:
            v.error = str(e)
            print(f"  {v.tag}: not merged: {e}")
        vs.append(v)
    mark_duplicates(vs, src)
    for v in vs:
        if v.same_as:
            print(f"  {v.tag}: same text as {v.same_as}: collapsed, not compiled")
    if args.replace or args.atoms or args.grid or args.oracle:
        from .tryatoms import run_atoms
        return run_atoms(cfg, args, unit, src, span, [v for v in vs if v.text is not None and not v.same_as])
    if not variants:
        print(f"error: no variants in {args.variants} (separate them with lines `{SEPARATOR}`)")
        return USAGE
    live = [v for v in vs if v.text is not None and not v.same_as]
    if not live:
        print("error: no variant could be merged into the unit")
        return USAGE
    work = cfg.root / "build" / "dk" / "try-variants"
    texts = [src] + [v.text for v in live]

    shown: list[str] = []

    def one(i: int):
        obj, err = compile_variant(cfg, unit, texts[i], work / f"v{i}")
        try:
            if obj is None:
                return None, compile_errors(err), ""
            if i and live[i - 1].k == args.show:
                shown.extend(diff_rows(cfg, unit, obj, args.function))
            from .tryatoms import code_of
            return score(cfg, unit["name"], cfg.root / unit["target_path"], obj), [], code_of(obj, args.function)
        except MatchError as e:
            return None, [str(e)], ""
        finally:
            shutil.rmtree(work / f"v{i}", ignore_errors=True)

    with ThreadPoolExecutor(max_workers=resolve(args.jobs, cfg)) as pool:
        results = list(pool.map(one, range(len(texts))))
    base, _, base_code = results[0]
    if base is None:
        print("error: the unit's current source does not compile")
        return BUILD_ERROR
    before = {f.name: f.percent for f in base.functions}
    now = before.get(args.function, 0.0)
    print(f"{args.function}: now {now:.2f}%" + ("" if span[0] != span[1] else " (not written)"))
    best = None
    earlier, rows = attempts.seen(memo), []
    codes: dict[str, str] = {base_code: "the current source"} if base_code else {}
    for v, (s, err, code) in zip(live, results[1:]):
        key = attempt_key(v.text, args.function, src)
        again = f"   [{attempts.tried(earlier[key])}]" if key in earlier else ""
        note = f"  ({v.note})" if v.note else ""
        if s is None:
            print(f"  {v.tag}: does not compile: {' / '.join(x.strip() for x in err)[:300]}   | {v.summary}{again}")
            rows.append({"key": key, "percent": None, "what": v.summary, "text": _definition_text(v.text, args.function)})
            continue
        got = {f.name: f.percent for f in s.functions}
        pct = got.get(args.function, 0.0)
        worse = [n for n, p in before.items() if n != args.function and got.get(n, -1.0) < p]
        same = f"  [same code as {codes[code]}]" if code and code in codes else ""
        if code:
            codes.setdefault(code, v.tag)
        print(f"  {v.tag}: {pct:6.2f}%" + (f"  (worse: {', '.join(worse[:4])})" if worse else "")
              + f"   | {v.summary}{note}{same}{again}")
        rows.append({"key": key, "percent": pct, "what": v.summary, "text": _definition_text(v.text, args.function)})
        if not worse and (best is None or pct > best[1]):
            best = (v, pct)
    attempts.record(cfg.root, args.function, "try", rows, before.get(args.function))
    from ...core.usage import note
    note(unit=unit["name"], function=args.function, variants=len(variants),
         score_before=round(now, 2), score_after=round(best[1], 2) if best else None,
         compiled=sum(1 for s, _, _ in results[1:] if s is not None))
    if shown:
        print(f"variant {args.show}, target vs ours:")
        print(clip_rows(shown, args.show_rows))
    if best is None:
        print("  best: none (every variant failed to compile or made another function worse)")
        return MISMATCH
    v, pct = best
    print(f"  best: {v.tag} at {pct:.2f}% (now {now:.2f}%): highest % with no other function worse; "
          + ("exact" if pct == 100.0 else "better than now" if pct > now else "no better than now"))
    if args.apply:
        if pct == 100.0:
            source.write_text(v.text)
            print(f"  applied {v.tag} to {cfg.rel(source)}")
            hint(f"check {args.unit} --function {args.function} --private")
            return OK
        print(f"  not applied: the best variant ({v.tag}) is {pct:.2f}%")
    if getattr(args, "apply_best", False):
        if apply_best_ok(pct, now):
            source.write_text(v.text)
            print(f"applied: {v.name} {now:.1f}% -> {pct:.1f}%")
            hint(f"check {args.unit} --function {args.function} --private")
        else:
            print(f"not applied: best variant {v.name} is {pct:.1f}%, not above the current {now:.1f}%")
    return OK if pct == 100.0 else MISMATCH


def apply_best_ok(pct: float, now: float) -> bool:
    """--apply-best: the best variant (already free of regressions elsewhere) must beat the source strictly."""
    return pct > now


@dataclass
class Variant:
    """One variant from the file: its number, its label (`// label:` or FILE#k) and the unit text it makes."""
    k: int
    name: str
    chunk: str
    text: str | None = None
    note: str = ""                  # how it was merged (helpers replaced, the function kept)
    summary: str = ""               # change_summary against the current source
    error: str = ""
    same_as: str = ""               # an earlier variant with the same unit text (collapsed, not compiled)

    @property
    def tag(self) -> str:
        return f"v{self.k} [{self.name}]"


def mark_duplicates(vs: list[Variant], src: str) -> None:
    """Variants whose unit text equals an earlier one's (or the current source) are collapsed onto it."""
    first: dict[str, str] = {src: "the current source"}
    for v in vs:
        if v.text is None:
            continue
        if v.text in first:
            v.same_as = first[v.text]
        else:
            first[v.text] = v.tag


def _configure(p: argparse.ArgumentParser) -> None:
    p.add_argument("unit", help="unit (source path or name)")
    p.add_argument("function", help="function symbol, as dk check lists it")
    p.add_argument("variants", nargs="?", help=f"a file of alternative definitions, separated by lines `{SEPARATOR}` "
                                               "(optional with --replace / --atoms)")
    p.add_argument("--apply", action="store_true", help="write the best variant when it is exact and nothing got worse")
    p.add_argument("--apply-best", action="store_true", help="write the best variant when it scores strictly higher "
                   "than the current source for the function and no other function got worse (a near miss too); "
                   "prints `applied: LABEL OLD%% -> NEW%%` or why not")
    p.add_argument("--tried", action="store_true", help="print the attempt memo for this function (what try and close "
                   "already compiled in any worktree, best first; build/dk/attempts/ in the main checkout) and stop")
    p.add_argument("--show", type=int, default=-1, metavar="K", help="also print variant K's instruction diff (1 = the "
                   "first; with atoms: the K-th in the ranking, one more compile)")
    p.add_argument("--show-rows", type=int, default=80, metavar="N", help="rows --show prints at most (default 80; 0 = all)")
    p.add_argument("--jobs", type=int, default=0, help="parallel compiles (default: dk.toml [platform] jobs, DK_JOBS, "
                                                       "else the idle cores)")
    p.add_argument("--replace", nargs=2, action="append", metavar=("OLD", "NEW"),
                   help="a line-level edit (atom): OLD, once in the function (else once in the file; whitespace may "
                        "differ), becomes NEW; repeatable; each atom is one variant, or see --grid")
    p.add_argument("--atoms", metavar="FILE", help="atoms from a file: blocks separated by `// ---`, each OLD lines, "
                                                   "a line `// =>`, NEW lines (first line `// label: …` optional)")
    p.add_argument("--grid", action="store_true", help="every combination of 1 to --grid-max atoms (best singles' "
                   "combinations first, repeated code skipped by a batched compile, at most --max-compiles)")
    p.add_argument("--grid-max", type=int, default=0, metavar="K", help="largest combination (default 3; 2 for a "
                                                                        "function over 2 KB)")
    p.add_argument("--max-compiles", type=int, default=150, metavar="N", help="compile cap with atoms (default 150)")
    p.add_argument("--oracle", action="store_true", help="score each variant under the compiler oracle (DK_ORACLE, "
                   "contract v2): values coloured as the target N/M, the solver's rules left K with their values, "
                   "and close v2's ranking key next to the fuzzy %%")
    p.add_argument("--top", type=int, default=20, help="variants listed with atoms (default 20)")
    p.add_argument("--json", metavar="PATH", help="with atoms or --oracle: every variant's verdict as JSON")


COMMAND = Command("try", "matching", "compile alternative versions of one function (a file, `// ---` between them) "
                  "and score each, without touching the source", run, _configure)
