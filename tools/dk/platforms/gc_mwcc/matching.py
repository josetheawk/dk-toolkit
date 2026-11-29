"""Compile a unit, score it against its target object, and check in-unit layout.

objdiff scores functions by name. It does not notice when every function matches but
their order inside the unit differs, which still breaks the linked binary, so layout is
compared separately from the ELF symbol offsets.
"""

from __future__ import annotations

import json
import re
import shlex
import subprocess
from dataclasses import dataclass, field
from pathlib import Path

from ...core import floor, quality
from ...core.config import Config
from ...core.util import run_ninja
from .dtk_symbols import read_symbols, read_units
from .elf import Elf


class MatchError(Exception):
    """Environment or input problem (unknown unit, missing build files)."""


@dataclass
class FunctionScore:
    name: str
    size: int
    percent: float
    note: str = ""          # why a function that differs only in relocations is not equivalent


@dataclass
class UnitScore:
    unit: str
    functions: list[FunctionScore] = field(default_factory=list)
    data: dict[str, float] = field(default_factory=dict)        # section -> percent
    layout_problems: list[str] = field(default_factory=list)
    stripped: list[str] = field(default_factory=list)    # in source, absent from target (linker drops them)
    weak_copies: list[str] = field(default_factory=list)  # data the original link discarded (weak copies, stripped-only)
    needs_split: dict[str, int] = field(default_factory=dict)  # name -> address: ours sits inside an auto label symbols.txt has
    data_problems: list[str] = field(default_factory=list)  # vtable slots pointing at other functions
    link_notes: list[str] = field(default_factory=list)     # what the link will do differently (not scored)

    @property
    def code_percent(self) -> float:
        total = sum(f.size for f in self.functions)
        return 100.0 if not total else sum(f.size * f.percent for f in self.functions) / total

    @property
    def exact(self) -> bool:
        return (all(f.percent == 100.0 for f in self.functions)
                and all(p == 100.0 for p in self.data.values())
                and not self.data_problems and not self.layout_problems)


def load_objdiff_units(cfg: Config) -> list[dict]:
    path = cfg.root / "objdiff.json"
    if not path.is_file():
        raise MatchError("objdiff.json missing (run ./dk setup or ./dk build)")
    return json.loads(path.read_text())["units"]


def _stem(path: str) -> str:
    """`game/UIStudio.cpp` -> `game/UIStudio` (only a short alphabetic extension is dropped)."""
    head, dot, ext = path.rpartition(".")
    return head if dot and head and not head.endswith("/") and ext.isalpha() and len(ext) <= 4 else path


def _unit_keys(u: dict) -> tuple[set[str], set[str]]:
    """(exact spellings, extension-less spellings) of one unit: its name, the name without the
    library prefix, and its source path with or without `src/`."""
    src = u.get("metadata", {}).get("source_path", "").removeprefix("src/")
    exact = {u["name"], u["name"].split("/", 1)[-1]} | ({src} if src else set())
    return exact, {_stem(k) for k in exact}


def find_units(units: list[dict], query: str) -> list[dict]:
    """Every unit the query can name, from the most to the least specific spelling; the first
    tier with a hit wins. Tiers: exact (unit name, name without library, source path with or
    without `src/`), same without the file extension, then a path suffix on a `/` boundary
    (so a bare `scene.cpp` or `game/scene` finds `Lib/game/scene`), case-insensitively last."""
    q = query.strip().removeprefix("./").removeprefix("src/")
    stem = _stem(q)
    keyed = [(u, *_unit_keys(u)) for u in units]
    for pick in (lambda e, x: q in e,
                 lambda e, x: stem in x or q in x,
                 lambda e, x: any(k.endswith("/" + stem) or k.endswith("/" + q) for k in e | x),
                 lambda e, x: any(k.lower() == stem.lower() or k.lower().endswith("/" + stem.lower()) for k in e | x)):
        hits = [u for u, e, x in keyed if pick(e, x)]
        if hits:
            exact_name = [u for u in hits if u["name"] == q]
            return exact_name or hits
    return []


def resolve_unit(cfg: Config, query: str) -> dict:
    """Find a source-backed objdiff unit by unit name, source path (with or without `src/` and the
    extension), a bare file name when unique, or a contained function. The one resolver behind
    every command that takes a unit: an ambiguous name lists the candidates instead of guessing."""
    units = [u for u in load_objdiff_units(cfg) if u.get("base_path")]
    hits = find_units(units, query)
    if len(hits) == 1:
        return hits[0]
    if len(hits) > 1:
        shown = "\n".join(f"  {u['name']}  ({u.get('metadata', {}).get('source_path', '?')})" for u in hits[:12])
        raise MatchError(f"{query!r} is ambiguous: {len(hits)} units match; give one of:\n{shown}")
    symbols = {s.name: s for s in read_symbols(cfg.root / cfg.platform_options["symbols"])}
    sym = symbols.get(query)
    if sym is None:
        raise MatchError(f"no unit or symbol named {query!r}: give a unit name (`Lib/path/file`), its source path "
                         f"(`path/file.cpp`, with or without src/), a unique file name, or a function symbol; "
                         f"declare a new unit with ./dk unit add")
    for split_unit in read_units(cfg.root / cfg.platform_options["splits"]):
        if any(sec == sym.section and start <= sym.address < end for sec, start, end in split_unit.splits):
            stem = split_unit.name.rsplit(".", 1)[0]
            for u in units:
                if u["name"].split("/", 1)[-1] == stem:
                    return u
            raise MatchError(f"{query} is in {split_unit.name}, which has no source unit in units.toml")
    raise MatchError(f"{query} at 0x{sym.address:08X} is not inside any declared unit (./dk unit add)")


def compile_command(cfg: Config, base_path: str, locked: bool = True) -> str:
    """The project's own compile command for an object, without the dependency post-step.
    `ninja -t commands` only reads build.ninja; locked=False skips the project lock.
    Private compiles run before any build may need the embedded assets: extracted here if missing."""
    from .assets import ensure
    ensure(cfg)
    proc = run_ninja(cfg.root, ["-t", "commands", base_path]) if locked else \
        subprocess.run(["ninja", "-t", "commands", base_path], cwd=cfg.root, capture_output=True, text=True)
    if proc.returncode != 0 or not proc.stdout.strip():
        raise MatchError(f"no build command for {base_path}: {proc.stderr.strip()}")
    return proc.stdout.strip().splitlines()[-1].split(" && ", 1)[0]


def retarget(command: str, out_dir: Path, compiler: str | None = None, extra_flags: tuple[str, ...] = ()) -> list[str]:
    """Rewrite a compile command: output dir, compiler version, extra trailing flags."""
    args = shlex.split(command)
    out: list[str] = []
    i = 0
    while i < len(args):
        a = args[i]
        if a == "-MMD":
            i += 1
            continue
        if a == "-o":
            out += ["-o", str(out_dir)]
            i += 2
            continue
        if compiler and re.search(r"compilers/[^/]+/[^/]+/mwcceppc\.exe$", a):
            a = re.sub(r"compilers/[^/]+/[^/]+/mwcceppc\.exe$", f"compilers/{compiler}/mwcceppc.exe", a)
        if a == "-c" and extra_flags:
            out += list(extra_flags)
        out.append(a)
        i += 1
    return out


def run_compile(cfg: Config, args: list[str], cwd: Path | None = None) -> tuple[bool, str]:
    proc = subprocess.run(args, cwd=cwd or cfg.root, capture_output=True, text=True)
    text = "\n".join(line for line in (proc.stdout + proc.stderr).splitlines()
                     if "Usage Warning" not in line and "Specified directory" not in line)
    return proc.returncode == 0, text.strip()


def _function_offsets(path: Path) -> dict[str, tuple[str, int, int]]:
    elf = Elf.parse(path.read_bytes())
    # -sym on makes mwcc put each weak function in a .text section of its own; the linker lays
    # same-named sections end to end in section order, so offsets are counted across them.
    start: dict[int, int] = {}
    end: dict[str, int] = {}
    for index, sec in enumerate(elf.sections):
        if index and sec.name:
            at = (end.get(sec.name, 0) + 3) & ~3
            start[index] = at
            end[sec.name] = at + sec.size
    out = {}
    for s in elf.symbols:
        if s.type == 2 and 0 < s.shndx < len(elf.sections):
            out[s.name] = (elf.sections[s.shndx].name, start.get(s.shndx, 0) + s.value, s.size)
    return out


STB_WEAK = 2


def _weak_extras(target: Path, base: Path) -> tuple[dict[str, list[tuple[int, int, str]]], set[str]]:
    """Data the compiled object has that the original link discarded, per section, and which of
    those names the original linker may have zero-filled in place (weak copies and their closure).

    Inline virtuals make every TU emit a weak copy of the base class's vtable (and similar);
    the linker keeps only the first. Objects referenced *only* by such discarded copies (the
    local RTTI record a weak vtable points at) were dead-stripped with them, transitively.
    Functions the target lacks were dead-stripped too, and with them the literals and statics
    only they referenced, plus objects the target lacks that nothing references (those are
    removed, never zero-filled).
    """
    want = {s.name for s in Elf.parse(target.read_bytes()).symbols if s.shndx != 0}   # defined there
    elf = Elf.parse(base.read_bytes())
    sized = [s for s in elf.symbols if 0 < s.shndx < len(elf.sections) and s.size and s.name]
    extras = {s.name for s in sized if s.bind == STB_WEAK and s.type != 2 and s.name not in want}

    # Who references each symbol: the sized symbol (function or object) containing each relocation.
    referrers: dict[str, set[str]] = {}
    by_section: dict[str, list[tuple[int, int, str]]] = {}
    for s in sized:
        by_section.setdefault(elf.sections[s.shndx].name, []).append((s.value, s.value + s.size, s.name))

    def symbol_at(section: str, offset: int) -> str | None:
        return next((n for lo, hi, n in by_section.get(section, []) if lo <= offset < hi), None)

    # -sym on: every weak function has a .text section of its own (offsets restart in each), and
    # the debug sections point at everything; the linker's dead-stripping ignores debug references.
    by_index: dict[int, list[tuple[int, int, str]]] = {}
    for s in sized:
        by_index.setdefault(s.shndx, []).append((s.value, s.value + s.size, s.name))

    def holder_at(index: int, offset: int) -> str | None:
        return next((n for lo, hi, n in by_index.get(index, []) if lo <= offset < hi), None)

    for sec in elf.sections:
        if sec.name.startswith((".debug", ".line")):
            continue
        relocs = elf.relocations(sec.index)
        if not relocs:
            continue
        for r in relocs:
            holder = holder_at(sec.index, r.offset) or f"@{sec.name}"
            # Resolve by address: references often go through a section symbol plus an addend.
            target_name = symbol_at(r.target_section, r.target_value + r.addend) if r.target_section else None
            referrers.setdefault(target_name or r.symbol, set()).add(holder)
    objects = {s.name for s in sized if s.type != 2 and s.name not in want}
    section_of = {s.name: elf.sections[s.shndx].name for s in sized}
    # A C++ __sinit that reaches a section through its section symbol ("...bss.0"+N,
    # "...data.0"+N) walks its global-object/destructor-chain records, or the literals of its
    # initializers, by register arithmetic: those objects have no relocation of their own, yet
    # the link keeps them. So does a kept function that copies a local array's initializer out
    # of a pool it addresses from the section start ("...rodata.0"+0, then base + offset); its
    # unused statics (.bss) are still stripped.
    sinit_secs = set()
    for sec in elf.sections:
        for r in elf.relocations(sec.index):
            holder = symbol_at(sec.name, r.offset) or ""
            if not (r.symbol.startswith("...") and r.target_section):
                continue
            pool = sec.name == ".text" and holder in want and getattr(elf.section(r.target_section), "type", 8) != 8
            if holder.startswith("__sinit") or pool:
                sinit_secs.add(r.target_section)
    # Objects flagged force-active (`#pragma force_active on`) are never dead-stripped, even when
    # nothing references them or only discarded weak copies do; weak copies still lose to the
    # first definition, so the flag only protects the unit's own (non-weak) objects.
    forced = {s.name for s in sized if s.bind != STB_WEAK and s.name in elf.force_active()}
    objects -= forced
    zero_fillable = _discarded(objects, referrers, extras)
    stripped = {s.name for s in sized if s.type == 2 and s.name not in want}
    # The target lacks these and nothing in the unit uses them: the link found no user at all.
    unused = {n for n in objects if not referrers.get(n) and section_of.get(n) not in sinit_secs}
    extras = _discarded(objects, referrers, zero_fillable | stripped | unused)

    out: dict[str, list[tuple[int, int, str]]] = {}
    for s in sized:
        if s.name in extras and s.type != 2:
            out.setdefault(elf.sections[s.shndx].name, []).append((s.value, s.value + s.size, s.name))
    return out, zero_fillable


def _kept_beside_zero_filled(base: Path, weak: dict[str, list[tuple[int, int, str]]],
                             zero_fillable: set[str]) -> set[str]:
    """Objects of `zero_fillable` that the link keeps after all: a local object in a section
    where weak copies are zero-filled in place keeps its slot, its bytes and its relocations,
    and so does everything it points at, transitively (a base-class list next to a zero-filled
    weak vtable keeps the base's RTTI record and class name in .sdata alive)."""
    elf = Elf.parse(base.read_bytes())
    sized = [s for s in elf.symbols if 0 < s.shndx < len(elf.sections) and s.size and s.name]
    by_section: dict[str, list[tuple[int, int, str]]] = {}
    for s in sized:
        by_section.setdefault(elf.sections[s.shndx].name, []).append((s.value, s.value + s.size, s.name))

    def symbol_at(section: str, offset: int) -> str | None:
        return next((n for lo, hi, n in by_section.get(section, []) if lo <= offset < hi), None)

    points_at: dict[str, set[str]] = {}
    for sec in elf.sections:
        for r in elf.relocations(sec.index) or []:
            holder = symbol_at(sec.name, r.offset)
            to = symbol_at(r.target_section, r.target_value + r.addend) if r.target_section else r.symbol
            if holder and to:
                points_at.setdefault(holder, set()).add(to)
    weak_names = {s.name for s in sized if s.bind == STB_WEAK}
    section_of = {s.name: elf.sections[s.shndx].name for s in sized}
    zero_filled_secs = {sec for sec, ranges in weak.items() if any(n in weak_names for _, _, n in ranges)}
    kept = {n for n in zero_fillable if n not in weak_names and section_of.get(n) in zero_filled_secs}
    todo = list(kept)
    while todo:
        for to in points_at.get(todo.pop(), set()):
            if to in zero_fillable and to not in weak_names and to not in kept:
                kept.add(to)
                todo.append(to)
    return kept


def _discarded(objects: set[str], referrers: dict[str, set[str]], seeds: set[str]) -> set[str]:
    """`seeds` plus every one of `objects` whose referrers are all discarded, transitively.
    An object with no known referrer is kept: it may be reached from outside the unit."""
    out = set(seeds)
    changed = True
    while changed:
        changed = False
        for name in sorted(objects - out):
            who = referrers.get(name, set())
            if who and who <= out:
                out.add(name)
                changed = True
    return out


def _alignment(value: int, size: int) -> int:
    """Natural alignment of an object: a power of two up to 8, no larger than its size and
    dividing its offset in the compiled object."""
    align = 8
    while align > 1 and (align > size or value % align):
        align //= 2
    return align


def _packed_offsets(base: Elf, section: str, dropped: set[str]) -> dict[str, int]:
    """Where the original link put each kept object of a section: in place when nothing was
    discarded, else packed in order at its alignment (the one mwcc recorded in `.comment`;
    guessed from the offset without one)."""
    b = next((x for x in base.sections if x.name == section), None)
    if b is None:
        return {}
    aligns = base.alignments()
    syms = sorted(((i, x) for i, x in enumerate(base.symbols) if x.shndx == b.index and x.size and x.name),
                  key=lambda p: p[1].value)
    if not any(x.name in dropped for _, x in syms):
        return {x.name: x.value for _, x in syms}
    out, cursor = {}, 0
    for i, x in syms:
        if x.name in dropped:
            continue
        align = aligns.get(i) or _alignment(x.value, x.size)
        cursor = (cursor + align - 1) & ~(align - 1)
        out[x.name] = cursor
        cursor += x.size
    return out


def _nobits_layout_problems(target: Elf, base: Elf, dropped: dict[str, set[str]]) -> list[str]:
    """BSS has no bytes, so a byte diff passes any order: compare the offsets of objects both
    sides name (after the link's discards)."""
    problems = []
    for t in target.sections:
        if t.type != 8 or not t.name:
            continue
        want = {x.name: x.value for x in target.symbols if x.shndx == t.index and x.size and x.name}
        have = _packed_offsets(base, t.name, dropped.get(t.name, set()))
        for name in sorted(set(want) & set(have), key=lambda n: want[n]):
            if want[name] != have[name]:
                problems.append(f"{name}: {t.name}+0x{have[name]:X}, target {t.name}+0x{want[name]:X}")
    return problems


def _object_at(elf: Elf, section: str, offset: int):
    """(symbol, offset inside it) of the sized object holding section+offset."""
    sec = elf.section(section)
    if sec is None:
        return None
    for s in elf.symbols:
        if s.shndx == sec.index and s.size and s.value <= offset < s.value + s.size:
            return s, offset - s.value
    return None


def _relocated_section_matches(target: Elf, base: Elf, section: str, dropped: dict[str, set[str]]) -> bool:
    """A data section whose bytes match and whose pointers point at the same things.

    objdiff compares a data relocation by where it points; when the original link dropped an
    object earlier in the pointed-to section (a weak vtable), our pointers land at shifted
    offsets of identical objects. Equal here: same size and bytes (relocated words masked),
    relocations at the same offsets and of the same type, each pointing at an object with the
    same bytes and the same offset inside it, under the same name unless both are local
    compiler/auto names. Only one level deep: what the pointed-at objects point to is not
    followed."""
    t, b = target.section(section), base.section(section)
    if t is None or b is None or t.type == 8:
        return False
    tr = {r.offset: r for r in target.relocations(t.index)}
    br = {r.offset: r for r in base.relocations(b.index)}
    data = b.data
    gone = dropped.get(section, set())
    if gone:                                       # re-pack the kept objects, relocations included
        packed = _packed_offsets(base, section, gone)
        syms = {x.name: x for x in base.symbols if x.shndx == b.index and x.size and x.name}
        end = max((packed[n] + syms[n].size for n in packed), default=0)
        buf = bytearray(end)
        moved = {}
        for n, new_off in packed.items():
            x = syms[n]
            buf[new_off:new_off + x.size] = b.data[x.value:x.value + x.size]
            for o, r in br.items():
                if x.value <= o < x.value + x.size:
                    moved[new_off + o - x.value] = r
        data, br = bytes(buf), moved
    if len(data) > t.size or t.size - len(data) >= 8 or t.data[len(data):].strip(b"\0"):
        return False                               # only zero alignment padding may follow
    if set(tr) != set(br):
        return False
    masked = lambda d, rels: bytes(0 if any(o <= i < o + 4 for o in rels) else x for i, x in enumerate(d))
    if masked(t.data[:len(data)], tr) != masked(data, br):
        return False
    # a unit's private copy (an RTTI record, a literal) has a local binding; dtk names the
    # original's copies lbl_/gap_, the compiler names ours, so only bytes and size must agree
    local = lambda sym: sym.bind == 0 or not sym.name or sym.name.startswith(("@", "lbl_", "gap_")) or "$" in sym.name
    for off, r in tr.items():
        q = br[off]
        if r.type != q.type:
            return False
        if not r.target_section or not q.target_section:
            if r.symbol != q.symbol or r.addend != q.addend:
                return False
            continue
        a = _object_at(target, r.target_section, r.target_value + r.addend)
        c = _object_at(base, q.target_section, q.target_value + q.addend)
        if a is None or c is None or a[1] != c[1] or a[0].size != c[0].size:
            return False
        if a[0].name != c[0].name and not (local(a[0]) and local(c[0])):
            return False
        ta = target.section(r.target_section)
        cb = base.section(q.target_section)
        da = ta.data[a[0].value:a[0].value + a[0].size] if ta.type != 8 else b""
        dc = cb.data[c[0].value:c[0].value + c[0].size] if cb.type != 8 else b""
        if masked(da, {x.offset - a[0].value for x in target.relocations(ta.index)
                        if a[0].value <= x.offset < a[0].value + a[0].size}) != \
                masked(dc, {x.offset - c[0].value for x in base.relocations(cb.index)
                            if c[0].value <= x.offset < c[0].value + c[0].size}):
            return False
    return True


def _packed_section_matches(target: Elf, base: Elf, section: str, dropped: set[str]) -> bool:
    """Model the original link of one relocation-free section: remove the discarded objects,
    pack the kept ones in order at their alignment, and compare with the target. Alignment gaps
    and the end may hold zero padding. BSS has no bytes, so each kept object must instead start
    where the target has a label, or lie inside one of dtk's auto labels (`lbl_`: code reaching
    several statics from one base makes dtk fold them into one). Literal pools lose entries from
    the middle this way, which objdiff's byte diff cannot line up."""
    t = next((x for x in target.sections if x.name == section), None)
    b = next((x for x in base.sections if x.name == section), None)
    if t is None or b is None or target.relocations(t.index) or base.relocations(b.index):
        return False
    aligns = base.alignments()
    kept = sorted((x.value, x.size, aligns.get(i)) for i, x in enumerate(base.symbols)
                  if x.shndx == b.index and x.size and x.name not in dropped)
    if not kept:
        return False
    nobits = b.type == 8
    labels = {x.value for x in target.symbols if x.shndx == t.index and x.size}
    folded = [(x.value, x.value + x.size) for x in target.symbols
              if x.shndx == t.index and x.size and x.name.startswith("lbl_")]
    cursor = 0
    for value, size, recorded in kept:
        align = recorded or _alignment(value, size)
        pos = (cursor + align - 1) & ~(align - 1)
        if nobits:
            if pos not in labels and not any(lo < pos and pos + size <= hi for lo, hi in folded):
                return False
        elif t.data[cursor:pos].strip(b"\0") or t.data[pos:pos + size] != b.data[value:value + size]:
            return False
        cursor = pos + size
    rest = t.size - cursor
    return 0 <= rest < 8 and (nobits or not t.data[cursor:].strip(b"\0"))


def section_symbol_reached(elf: Elf, discarded: set[str]) -> dict[str, str]:
    """Sections that an object the link keeps (not in `discarded`) reaches through the section
    symbol (`...data.0`+N) -> one such reference, for the message. The link cannot move anything
    in such a section, so a weak copy it discards there keeps its slot: its raw bytes stay and
    its relocations are dropped (a zero block for a plain vtable). Elsewhere it is removed and
    the kept objects are packed. References from discarded objects do not count."""
    sized: dict[int, list[tuple[int, int, str]]] = {}
    for x in elf.symbols:
        if x.name and x.size and 0 < x.shndx < len(elf.sections):
            sized.setdefault(x.shndx, []).append((x.value, x.value + x.size, x.name))
    out: dict[str, str] = {}
    for sec in elf.sections:
        if sec.type != 4 or not 0 < sec.info < len(elf.sections):
            continue
        for r in elf.relocations(sec.info):
            if not r.target_section or r.target_section in out or not (r.symbol.startswith("...") or r.symbol == r.target_section):
                continue
            holder = next((n for lo, hi, n in sized.get(sec.info, []) if lo <= r.offset < hi), None)
            if holder not in discarded:
                out[r.target_section] = f"{holder or elf.sections[sec.info].name} -> {r.symbol}+0x{r.addend:X}"
    return out


def zero_filled_problem(target: Elf, base: Elf, section: str, discarded_weak: set[str]) -> str | None:
    """Where our section, linked with its discarded weak copies kept in place (bytes kept,
    relocations dropped), differs from the target: its size, a global object's offset, the
    relocation offsets or the bytes. None when it lines up."""
    t, b = target.section(section), base.section(section)
    if t is None or b is None or t.type == 8 or b.type == 8:
        return None
    objs = sorted((x.value, x.size, x.name, x.bind) for x in base.symbols if x.shndx == b.index and x.size and x.name)
    kept_in_place = [(v, s, n) for v, s, n, _ in objs if n in discarded_weak]
    blocks = ", ".join(f"{n} at +0x{v:X}" for v, _, n in kept_in_place)
    br = {r.offset for r in base.relocations(b.index) if not any(v <= r.offset < v + s for v, s, _ in kept_in_place)}
    tr = {r.offset for r in target.relocations(t.index)}
    if b.size > t.size or t.size - b.size >= 8 or t.data[b.size:].strip(b"\0"):
        return f"ours links 0x{b.size:X} bytes with them, the target's {section} is 0x{t.size:X} (zero blocks: {blocks})"
    where = {x.name: x.value for x in target.symbols if x.shndx == t.index and x.name}
    for v, _, n, bind in objs:
        if bind == 1 and n in where and where[n] != v:
            return f"{n} lands at +0x{v:X}, target +0x{where[n]:X} (zero blocks: {blocks})"
    if br != tr:
        off = min(br ^ tr)
        return f"a relocation at +0x{off:X} only in {'ours' if off in br else 'the target'} (zero blocks: {blocks})"
    masked = lambda d, rels: bytes(0 if any(o <= i < o + 4 for o in rels) else x for i, x in enumerate(d))
    if masked(t.data[:b.size], tr) != masked(b.data, br):
        return f"the bytes differ (zero blocks: {blocks})"
    return None


def _only_trailing_padding(left: dict, right: dict) -> bool:
    """True if a data section differs only by zero bytes (< 32) at the end of the target's copy:
    alignment padding before the next object, which a split boundary may give to either side."""
    import base64

    chunks = left.get("data_diff", [])
    if [i for i, d in enumerate(chunks) if d.get("kind")] != [len(chunks) - 1]:
        return False
    raw = base64.b64decode(chunks[-1].get("data", ""))
    return (0 < len(raw) < 32 and not raw.strip(b"\0")
            and not any(d.get("kind") and d.get("data") for d in right.get("data_diff", [])))


def _only_weak_extras(left: dict, right: dict, ranges: list[tuple[int, int, str]],
                      zero_fillable: set[str] | None = None) -> bool:
    """True if a data section differs only where weak copies explain it.

    Two shapes, both from the original link discarding duplicate weak objects:
      - base-only bytes inside a weak symbol the target does not define (trailing copy dropped)
      - target bytes that are all zero, of the size of such a weak symbol (a copy in the middle
        of the section that the original linker zero-filled instead of removing)
    """
    import base64

    weak_sizes = sorted(hi - lo for lo, hi, name in ranges if zero_fillable is None or name in zero_fillable)
    for d in left.get("data_diff", []):
        if d.get("kind") and d.get("data"):
            raw = base64.b64decode(d["data"])
            if raw.strip(b"\0") or len(raw) not in weak_sizes:
                return False        # the target has real bytes the compiled object does not reproduce
            weak_sizes.remove(len(raw))
    # Base-only chunks must sit inside the extras, where adjacent extras (and the alignment
    # padding after each) form one span: objdiff reports a string, its padding and the next
    # weak object as a single chunk. All-zero chunks (objects whose pointers are relocations)
    # align ambiguously in objdiff's diff, so those may be explained by size.
    spans: list[list[int]] = []
    for lo, hi, _ in sorted(ranges):
        hi = (hi + 3) & ~3
        if spans and lo <= spans[-1][1]:
            spans[-1][1] = max(spans[-1][1], hi)
        else:
            spans.append([lo, hi])
    ranges = [(lo, hi, "") for lo, hi in spans]
    budget = sum(hi - lo for lo, hi, _ in ranges)
    offset = 0
    for d in right.get("data_diff", []):
        size = int(d.get("size", 0) or 0)
        if d.get("kind") and d.get("data"):
            raw = base64.b64decode(d["data"])
            # a chunk may start in the zero alignment padding just before a span
            if any(lo - 7 <= offset and offset + size <= hi and not raw[:max(0, lo - offset)].strip(b"\0")
                   for lo, hi, _ in ranges):
                budget -= size
            elif not base64.b64decode(d["data"]).strip(b"\0") and size <= budget:
                budget -= size
            else:
                return False
        if d.get("data"):
            offset += size
    return True


_AUTO_NAME = re.compile(r"^(?:fn|lbl)_[0-9A-F]{8}$")


def _slots(elf: Elf, sym) -> dict[int, tuple[str, int]]:
    """Offset in the object -> (function or object it points at, addend), section-relative
    relocations resolved to the symbol defined there."""
    defined = {(elf.sections[x.shndx].name, x.value): x.name for x in elf.symbols
               if 0 < x.shndx < len(elf.sections) and x.name and x.type in (1, 2)}
    out = {}
    for r in elf.relocations(sym.shndx):
        if sym.value <= r.offset < sym.value + sym.size:
            name, addend = r.symbol, r.addend
            if r.target_section and name == r.target_section:
                name = defined.get((r.target_section, r.target_value + r.addend), name)
                addend = 0 if name != r.target_section else addend
            out[r.offset - sym.value] = (name, addend)
    return out


def vtable_problems(target: Elf, base: Elf) -> list[str]:
    """Slots of the vtables both objects define that point at different functions.

    objdiff compares a vtable's bytes, which are zero where relocations go, so an override
    declared in the wrong slot scores 100% and only the link catches it. Names are compared:
    the target's come from symbols.txt, ours from the compiler. A slot is not judged while the
    target still has a placeholder (fn_ADDR) there that ours cannot be checked against: one of
    the unit's own functions not renamed yet, or an unnamed function elsewhere."""
    def kinds(elf):
        return {x.name: (x.type, x.bind) for x in elf.symbols if 0 < x.shndx < len(elf.sections) and x.name}
    t_kind, b_kind = kinds(target), kinds(base)
    data = lambda n, k: k.get(n, (0, 0))[0] == 1 or n.startswith(("__RTTI__", "lbl_")) or re.fullmatch(r"@\d+", n)
    vtables = lambda elf: {x.name: x for x in elf.symbols if x.type == 1 and 0 < x.shndx < len(elf.sections)
                           and x.name.startswith("__vt__")}
    tv, bv = vtables(target), vtables(base)
    problems = []
    for name in sorted(set(tv) & set(bv)):
        ts, bs = _slots(target, tv[name]), _slots(base, bv[name])
        size = min(tv[name].size, bv[name].size)      # dtk's symbol may run on over a weak copy after it
        for off in sorted(o for o in set(ts) | set(bs) if o < size):
            t, b = ts.get(off), bs.get(off)
            if t == b:
                continue
            if t and data(t[0], t_kind) or b and data(b[0], b_kind):
                continue                       # RTTI and other data pointers: judged with the data
            if t and b and _AUTO_NAME.match(t[0]):
                ours_override = b_kind.get(b[0]) == (2, 1)          # a global function this unit defines
                if t[0] in t_kind or not ours_override:
                    continue                   # unrenamed own function, or an unnamed one elsewhere
            problems.append(f"{name}+0x{off:X}: target {t[0] if t else 'null'}, ours {b[0] if b else 'null'}")
    return problems


# bits each relocation type writes, from the relocation's offset
_RELOC_MASK = {1: b"\xff\xff\xff\xff", 4: b"\xff\xff", 5: b"\xff\xff", 6: b"\xff\xff",
               10: b"\x03\xff\xff\xfc", 109: b"\x00\x1f\xff\xff"}


def _masked(code: bytes, relocs) -> bytes | None:
    out = bytearray(code)
    for r in relocs:
        mask = _RELOC_MASK.get(r.type)
        if mask is None:
            return None
        for i, m in enumerate(mask):
            if r.offset + i < len(out):
                out[r.offset + i] &= ~m & 0xFF
    return bytes(out)


def _linked_offset(base: Elf, section: str, offset: int, packed: dict[str, int] | None) -> int:
    """Where `offset` of our `section` lands once the link has dropped the discarded objects
    and packed the rest (`packed`: `_packed_offsets` of that section)."""
    sec = base.section(section)
    if not packed or sec is None:
        return offset
    for x in base.symbols:
        if x.shndx == sec.index and x.size and x.name in packed and x.value <= offset < x.value + x.size:
            return packed[x.name] + offset - x.value
    return offset


def relocation_difference(target: Elf, base: Elf, tf, bf, name_at=None,
                          packed: dict[str, dict[str, int]] | None = None) -> str | None:
    """None when two functions are the same once linked: equal code outside the relocated
    fields, and every relocation resolves to the same thing, either the same symbol or the same
    offset of the same section of this unit (our `.data.0+0xA0` or `@123` literal against dtk's
    `lbl_...`), with the same bytes there. Otherwise the first relocation that differs, or ""
    when the code itself differs. `name_at(address)`: symbols.txt's name there, to explain a
    call through a stale C name. `packed`: per section, where the link puts our objects once it
    drops the discarded weak copies (a string after a dropped RTTI record moves up)."""
    if len(tf.code) != len(bf.code):
        return ""
    tr, br = {r.offset: r for r in tf.relocs}, {r.offset: r for r in bf.relocs}
    mt, mb = _masked(tf.code, tf.relocs), _masked(bf.code, bf.relocs)
    if set(tr) != set(br) or mt is None or mb is None or mt != mb:
        return ""
    for off, r in sorted(tr.items()):
        q = br[off]
        if r.type != q.type:
            return ""
        if r.symbol == q.symbol and r.addend == q.addend:
            continue
        theirs, ours = r.target_value + r.addend, q.target_value + q.addend
        label = f"+0x{off:X}: target {r.symbol}{r.addend:+#x}, ours {q.symbol}{q.addend:+#x}"
        if r.target_section and q.target_section and r.target_section != q.target_section:
            return (f"{label}: the target has it in {r.target_section}, ours in {q.target_section} "
                    f"(a const literal where the original has a non-const static, or the reverse)")
        stale = _AUTO_NAME.match(q.symbol) and q.symbol.startswith("fn_") and (
            r.symbol.startswith(q.symbol + "__") or name_at is not None and name_at(int(q.symbol[3:], 16)) == r.symbol)
        if stale:
            return (f"{label}: ours still uses the C name {q.symbol}, which symbols.txt now names {r.symbol}: "
                    f"declare it as that member (its class's header) and call it as one")
        if not r.target_section and q.target_section and q.target_section != ".text":
            return (f"{label}: {r.symbol} lies outside this unit's split, so the unit's data range misses it "
                    f"(./dk unit propose shows the range; widen it with ./dk unit set)")
        if not r.target_section and q.target_section == ".text":
            return f"{label}: the original calls another unit's {r.symbol}, ours a function of this unit"
        if not r.target_section or r.target_section != q.target_section:
            return f"{label} (a different symbol)"
        if theirs != ours and theirs != _linked_offset(base, q.target_section, ours, (packed or {}).get(q.target_section)):
            return (f"{label}: the target has it at {r.target_section}+0x{theirs:X}, ours at +0x{ours:X} "
                    f"(define the unit's literals/strings in the target's order)")
        if r.target_section == ".text":
            continue                                   # the same code address
        ts, bs = target.section(r.target_section), base.section(q.target_section)
        if ts is None or bs is None:
            return f"{label} (section missing)"
        if ts.type == 8:
            continue                                   # .bss: the same offset is the same object
        owner = [x for x in target.symbols if 0 < x.shndx < len(target.sections) and x.shndx == ts.index
                 and x.size and x.value <= theirs < x.value + x.size and x.type in (1, 2)]
        stop = min((x.value + x.size for x in owner), default=theirs + 4)
        # dtk's label may run on over neighbouring data; the compiler's object has its true size
        mine = [x for x in base.symbols if 0 < x.shndx < len(base.sections) and x.shndx == bs.index
                and x.size and x.value <= ours < x.value + x.size and x.type in (1, 2) and x.name != q.target_section]
        if mine:
            stop = min(stop, theirs + min(x.value + x.size for x in mine) - ours)
        if ts.data[theirs:stop] != bs.data[ours:ours + stop - theirs]:
            return f"{label} (different bytes at {r.target_section}+0x{theirs:X})"
        # the object's own pointers (a jump table's case labels, a table of strings) must land
        # on the same offsets too: their bytes are zero in both objects
        # a pointer at a function (a vtable slot) counts by name: a weak copy this object still
        # holds (section-relative, stripped by the link) is the same function the target's slot names
        def inner(elf, sec, lo, hi):
            funcs = {x.name for x in elf.symbols if x.type == 2 and x.name}
            return {x.offset - lo: (x.symbol, x.addend) if not x.target_section or x.symbol in funcs
                    else (x.target_section, x.target_value + x.addend)
                    for x in elf.relocations(sec.index) if lo <= x.offset < hi}
        if inner(target, ts, theirs, stop) != inner(base, bs, ours, ours + stop - theirs):
            return f"{label} (its pointers differ at {r.target_section}+0x{theirs:X})"
    return None


_NAMES: dict = {}


def _names_by_address(cfg: Config) -> dict[int, str]:
    """symbols.txt address -> name, cached per file version (read only to explain a near miss)."""
    path = cfg.root / cfg.platform_options["symbols"]
    key = (path, path.stat().st_mtime_ns)
    if key not in _NAMES:
        _NAMES.clear()
        _NAMES[key] = {s.address: s.name for s in read_symbols(path) if s.type == "function"}
    return _NAMES[key]


_INDEX: dict = {}


def _placeholders_by_size(cfg: Config) -> tuple[set[str], dict[int, list[tuple[int, str]]]]:
    """(every symbols.txt name, size -> [(address, name)] of its fn_ADDR functions), cached per file version."""
    path = cfg.root / cfg.platform_options["symbols"]
    key = (path, path.stat().st_mtime_ns)
    if key not in _INDEX:
        _INDEX.clear()
        symbols = read_symbols(path)
        by_size: dict[int, list[tuple[int, str]]] = {}
        for x in symbols:
            if x.type == "function" and x.name.startswith("fn_") and _AUTO_NAME.match(x.name):
                by_size.setdefault(x.size, []).append((x.address, x.name))
        _INDEX[key] = ({x.name for x in symbols}, by_size)
    return _INDEX[key]


_LINKED: dict = {}


def _in_linked_unit(cfg: Config, address: int) -> bool:
    """Is `address` inside a linked unit's .text (whose compiled object carries the real names)?"""
    path = cfg.root / cfg.platform_options["splits"]
    key = (path, path.stat().st_mtime_ns)
    if key not in _LINKED:
        _LINKED.clear()
        done = {u["name"].split("/", 1)[-1] for u in load_objdiff_units(cfg) if u.get("metadata", {}).get("complete")}
        _LINKED[key] = [(a, b) for unit in read_units(path) if unit.name.rsplit(".", 1)[0] in done
                        for sec, a, b in unit.splits if sec == ".text"]
    return any(a <= address < b for a, b in _LINKED[key])


def weak_only(target: Elf, base: Elf, elsewhere: set[str]) -> dict[str, list[tuple[int, int, str]]]:
    """Per section, our non-weak objects that only weak copies the target lacks while another
    unit has them (`elsewhere`: names symbols.txt defines) reach, directly or through each other:
    the link discards those copies as duplicates and strips what only they use. A copy that is
    merely dead-stripped (no unit keeps one) keeps its literals."""
    want = {x.name for x in target.symbols if x.name and x.shndx}
    sized = [x for x in base.symbols if x.name and x.size and 0 < x.shndx < len(base.sections)]
    by_sec: dict[int, list[tuple[int, int, str]]] = {}
    for x in sized:
        by_sec.setdefault(x.shndx, []).append((x.value, x.value + x.size, x.name))
    at = lambda shndx, off: next((n for lo, hi, n in by_sec.get(shndx, []) if lo <= off < hi), None)
    index = {x.name: x for x in sized}
    referrers: dict[str, set[str]] = {}
    for sec in base.sections:
        if sec.type != 4 or not 0 < sec.info < len(base.sections):
            continue
        for r in base.relocations(sec.info):
            holder = at(sec.info, r.offset) or "?"
            tsec = next((t.index for t in base.sections if t.name == r.target_section), None) if r.target_section else None
            target_name = at(tsec, r.target_value + r.addend) if tsec is not None else None
            referrers.setdefault(target_name or r.symbol, set()).add(holder)
    gone = {x.name for x in sized if x.bind == STB_WEAK and x.name not in want and x.name in elsewhere}
    forced = base.force_active()                 # kept by the link whatever uses them
    closure: set[str] = set()
    while True:
        more = {n for n, x in index.items() if n not in gone and n not in closure and x.bind != STB_WEAK
                and x.type != 2 and n not in forced and referrers.get(n) and referrers[n] <= gone | closure}
        if not more:
            break
        closure |= more
    out: dict[str, list[tuple[int, int, str]]] = {}
    for n in sorted(closure):
        x = index[n]
        out.setdefault(base.sections[x.shndx].name, []).append((x.value, x.value + x.size, n))
    return out


def vtables_out_of_order(target: Elf, base: Elf) -> list[str]:
    """A vtable the target has earlier than ours, behind weak vtable copies the target lacks: the
    class's own RTTI and vtable come out where its key function (first declared non-inline
    virtual) is defined and the copies where first stored, in reverse order of first need."""
    ts, bs = target.section(".data"), base.section(".data")
    if ts is None or bs is None:
        return []
    names = {x.name for x in target.symbols if x.shndx == ts.index and x.name}
    tat = {x.name: x.value for x in target.symbols if x.shndx == ts.index and x.name.startswith("__vt__")}
    ours = sorted((x.value, x.name, x.bind) for x in base.symbols if x.shndx == bs.index and x.name.startswith("__vt__"))
    out = []
    for value, name, bind in ours:
        if name not in tat or value <= tat[name]:
            continue
        before = [n for v, n, b in ours if v < value and b == STB_WEAK and n not in names]
        if before:
            cls = demangle_class(name[6:])
            out.append(f"{name} sits after the weak copies {', '.join(before[:3])} in ours, earlier in the target: "
                       f"make another virtual than the destructor the first one {cls or 'the class'} declares (its key "
                       f"function), so its RTTI and vtable come first")
    return out


def demangle_class(mangled: str) -> str | None:
    m = re.match(r"(\d+)(\w+)", mangled)
    return m.group(2)[:int(m.group(1))] if m else None


SMALL_DATA = (".sdata", ".sdata2")


def kept_by_original(target: Elf, base: Elf, elsewhere: set[str]) -> list[str]:
    """Small-data objects of ours that only discarded weak copies use (the link strips them there;
    in .data it keeps them in place)
    while the original holds the same, non-zero bytes at the same place: the original kept them,
    so ours must too (`#pragma force_active on` over the code that emits them is the project's
    documented way for data the original kept unreferenced)."""
    out = []
    for sec_name, ranges in sorted(weak_only(target, base, elsewhere).items()):
        if sec_name not in SMALL_DATA:
            continue                             # .data keeps them in place (vtables zero-filled)
        ts, bs = target.section(sec_name), base.section(sec_name)
        if ts is None or bs is None or ts.type == 8 or bs.type == 8:
            continue
        kept = [(name, hi - lo) for lo, hi, name in ranges
                if bs.data[lo:hi].strip(b"\0") and ts.data[lo:hi] == bs.data[lo:hi]]
        if kept:
            out.append(f"the original keeps 0x{sum(n for _, n in kept):X} bytes of {sec_name} that only discarded weak copies "
                       f"use ({', '.join(name for name, _ in kept[:5])}{' …' if len(kept) > 5 else ''}): the link strips "
                       f"them; consider #pragma force_active on over the code that emits them")
    return out


def size_shifts(want: dict, have: dict, shift: dict) -> list[str] | None:
    """When every moved function is only pushed by an earlier function of another size (same order,
    each offset change equal to the size difference before it): one line per such function, which
    is its code, not the order. None when the order itself differs."""
    common = [n for n in sorted(want, key=lambda n: (want[n][0], want[n][1])) if n in have and have[n][0] == want[n][0]]
    if sorted(common, key=lambda n: (have[n][0], shift[n])) != common:
        return None
    out, prev = [], None
    for n in common:
        delta = shift[n] - want[n][1]
        if prev is not None and want[prev][0] == want[n][0]:
            grown = have[prev][2] - want[prev][2]
            before = shift[prev] - want[prev][1]
            if delta - before != grown:
                return None
            if grown:
                after = [m for m in common if want[m][0] == want[n][0] and want[m][1] > want[prev][1]]
                out.append(f"{prev}: {grown:+#x} bytes against the target, so the {len(after)} function(s) after it "
                           "sit that far off (its size, not the order)")
        elif delta:
            return None
        prev = n
    return out or None


def _reloc_sites(elf: Elf) -> dict[str, list[tuple[str, int]]]:
    """Symbol name -> [(referencing object or function, offset in it)] over every relocation."""
    owner: dict[int, list[tuple[int, int, str]]] = {}
    for x in elf.symbols:
        if x.name and x.type in (1, 2) and 0 < x.shndx < len(elf.sections):
            owner.setdefault(x.shndx, []).append((x.value, x.value + max(x.size, 1), x.name))
    out: dict[str, list[tuple[str, int]]] = {}
    for sec in elf.sections:
        if sec.type != 4 or not 0 < sec.info < len(elf.sections):
            continue
        for r in elf.relocations(sec.info):
            hit = next(((n, r.offset - lo) for lo, hi, n in owner.get(sec.info, []) if lo <= r.offset < hi), None)
            if hit:
                out.setdefault(r.symbol, []).append(hit)
    return out


def undefined_at_link(cfg: Config, target: Elf, base: Elf, exact: set[str] | None = None,
                      shifted: set[str] = frozenset()) -> list[str]:
    """Names our object needs that nothing will define at link: ones symbols.txt lacks (with the
    placeholder the original has in the same vtable slot or call, to rename), and ones the original
    defines in this unit while ours only declares them (an `extern` for the unit's own data).
    `exact`: our exact functions; a call site in another function is no evidence (offsets drift),
    nor is a slot of a vtable in `shifted` (its other slots disagree: a missing or extra virtual)."""
    names, _ = _placeholders_by_size(cfg)
    mine = {x.name for x in base.symbols if x.name and 0 < x.shndx < len(base.sections)}
    theirs = {x.name for x in target.symbols if x.name and 0 < x.shndx < len(target.sections)}
    undefined = sorted({x.name for x in base.symbols if x.name and x.shndx == 0 and x.type in (0, 1, 2)} - mine)
    if not undefined:
        return []
    ours_at, target_at = _reloc_sites(base), None
    funcs = {x.name for x in base.symbols if x.type == 2}
    data = {x.name: target.sections[x.shndx].name for x in target.symbols
            if x.type == 1 and 0 < x.shndx < len(target.sections)}
    out = []
    own: dict[str, list[str]] = {}
    for name in undefined:
        kept = [site for site in ours_at.get(name, []) if site[0] in theirs]   # used by what the link keeps
        if not kept:
            continue
        evidence = [site for site in kept if site[0] not in shifted
                    and (exact is None or site[0] not in funcs or site[0] in exact)]
        if target_at is None:
            target_at = {site: n for n, sites in _reloc_sites(target).items() for site in sites}
        if name not in theirs and all(target_at.get(site) == name for site in kept):
            continue                       # the original references it there too: its link defines it
        if name in theirs:
            if name not in data:
                continue                   # an unwritten function: its absence shows in the layout already
            sec = data[name]
            if sec not in (".sdata2", ".sbss2", ".rodata"):
                own.setdefault(sec, []).append(name)        # the unit's own variables: one line per section
                continue
            fix = ("write the literal where it is used: the compiler pools it" if sec in (".sdata2", ".sbss2") else
                   "write the literal where it is used, or define the const object")
            out.append(f"undefined at link: ours references {name}, which the original defines in this unit ({sec}), "
                       f"but ours does not define it ({fix})")
        elif name not in names:
            was = sorted({target_at[site] for site in evidence if site in target_at} - {name})
            fix = f": rename {was[0]} to {name}" if len(was) == 1 and _AUTO_NAME.match(was[0]) else \
                f" (the original has {', '.join(was[:3])} there)" if was else ""
            out.append(f"undefined at link: {name} is not in symbols.txt{fix}")
    for sec, names_ in sorted(own.items()):
        if len(names_) == 1:
            out.append(f"undefined at link: ours references {names_[0]}, which the original defines in this unit ({sec}), "
                       f"but ours does not define it (define the variable: it is one of the unit's own {sec} objects, "
                       "and an extern declaration leaves it to another unit)")
        else:
            out.append(f"undefined at link: ours declares {len(names_)} of the unit's own {sec} objects extern "
                       f"({', '.join(names_[:6])}{' …' if len(names_) > 6 else ''}): define them in this unit")
    return out


_ORIGINAL: dict = {}


def _original_dol(cfg: Config):
    from .dol import Dol
    if cfg.original not in _ORIGINAL:
        _ORIGINAL.clear()
        _ORIGINAL[cfg.original] = Dol.parse(cfg.original.read_bytes())
    return _ORIGINAL[cfg.original]


def _split_unit(cfg: Config, unit_name: str):
    """splits.txt's unit for an objdiff unit name (`main/game/x/Y` -> game/x/Y.cpp), or None."""
    path = cfg.root / cfg.platform_options.get("splits", "")
    if not path.is_file():
        return None
    stem = unit_name.split("/", 1)[-1]
    return next((u for u in read_units(path) if u.name.rsplit(".", 1)[0] in (stem, unit_name)), None)


def _after_range(cfg: Config, split_unit):
    """A reader of the original binary's bytes right after one of the unit's split ranges."""
    if split_unit is None or not getattr(cfg, "original", None) or not cfg.original.is_file():
        return None

    def read(section: str, size: int) -> bytes | None:
        end = next((hi for sec, _, hi in split_unit.splits if sec == section), None)
        try:
            return _original_dol(cfg).read(end, size) if end is not None else None
        except ValueError:
            return None
    return read


def unnamed_copies(cfg: Config, base: Elf, stripped: list[str]) -> list[str]:
    """Force-active weak copies (inline functions in a `#pragma force_active` unit) that the target
    unit lacks and symbols.txt does not name, while a placeholder (fn_ADDR) of the same size outside
    the linked units holds the same code: the original's surviving copy, still unnamed. The link
    finds no other definition of the name and keeps ours, so the linked unit grows by its size."""
    if not stripped or not getattr(cfg, "original", None) or not cfg.original.is_file():
        return []
    names, by_size = _placeholders_by_size(cfg)
    weak = {x.name for x in base.symbols if x.type == 2 and x.bind == STB_WEAK and x.name in stripped
            and x.name not in names}
    weak = sorted(weak & base.force_active())           # force-active copies the link always keeps
    if not weak:
        return []
    dol, fns, out = _original_dol(cfg), base.functions(), []
    for name in weak:
        f = fns.get(name)
        mine = _masked(f.code, f.relocs) if f is not None and f.code else None
        if mine is None:
            continue
        hits = []
        for address, placeholder in by_size.get(len(f.code), []):
            try:
                if _masked(dol.read(address, len(f.code)), f.relocs) == mine:
                    hits.append(placeholder)
            except (ValueError, IndexError):
                continue
        hits = [h for h in hits if not _in_linked_unit(cfg, int(h[3:], 16))]   # a linked unit defines the real name
        if 0 < len(hits) <= 3:
            out.append(f"rename {hits[0]} to {name}" + (f" (or {', '.join(hits[1:])})" if len(hits) > 1 else "")
                       + f": it holds the original's copy of this weak function, so while it is unnamed the link "
                         f"keeps ours (+0x{len(f.code):X} bytes)")
    return out


_AUTO_LABEL = re.compile(r"^lbl_([0-9A-Fa-f]{8})$")


def needs_split_at(target_elf: Elf, section: str, ranges: list[tuple[int, int, str]]) -> dict[str, int]:
    """name -> address for each (start, end, name) range of our section that lies inside one auto
    label (`lbl_ADDR`) of the target's same section: symbols.txt has no symbol of its own there."""
    labels = []
    for sym in target_elf.symbols:
        m = _AUTO_LABEL.match(sym.name)
        if m and sym.size and 0 < sym.shndx < len(target_elf.sections) and target_elf.sections[sym.shndx].name == section:
            labels.append((sym.value, sym.value + sym.size, int(m.group(1), 16)))
    out = {}
    for lo, hi, name in ranges:
        for a, b, address in labels:
            if a <= lo and hi <= b and (hi - lo) < (b - a):
                out[name] = address + (lo - a)
                break
    return out


def score(cfg: Config, unit_name: str, target: Path, base: Path) -> UnitScore:
    from .objcache import objdiff_json
    # data_value: a relocation only matches if the data it points at matches too (catches a wrong
    # float literal in otherwise identical code, which the lenient default scores as 100%).
    doc, err = objdiff_json(cfg, target, base)
    if doc is None:
        raise MatchError(f"objdiff failed: {err}")
    left, right = doc["left"], doc.get("right", {})
    result = UnitScore(unit_name)
    for sym in left.get("symbols", []):
        if "instructions" in sym:
            result.functions.append(FunctionScore(sym["name"], int(sym.get("size", 0)), float(sym.get("match_percent", 0.0))))
    weak, zero_fillable = _weak_extras(target, base)
    target_elf, base_elf = Elf.parse(target.read_bytes()), Elf.parse(base.read_bytes())
    # dtk labels the zero padding between functions aligned by -func_align as gap_ functions;
    # a compiled object has no symbol there, so they are padding, not missing functions
    padding = {n for n, f in target_elf.functions().items() if n.startswith("gap_") and not f.code.strip(b"\0")}
    result.functions = [f for f in result.functions if f.name not in padding]
    target_fns, base_fns = target_elf.functions(), base_elf.functions()
    name_at = lambda address: _names_by_address(cfg).get(address)
    packed = {sec: _packed_offsets(base_elf, sec, {n for _, _, n in ranges}) for sec, ranges in weak.items()}
    for f in result.functions:
        if f.percent < 100.0 and f.name in target_fns and f.name in base_fns:
            why = relocation_difference(target_elf, base_elf, target_fns[f.name], base_fns[f.name], name_at, packed)
            if why is None:
                f.percent = 100.0          # the same addresses and bytes, under other names
            elif why:
                f.note = why
    right_sections = {sec["name"]: sec for sec in right.get("sections", [])}
    for sec in left.get("sections", []):
        if sec.get("kind") in ("SECTION_DATA", "SECTION_BSS"):
            pct = float(sec.get("match_percent", 0.0))
            ranges = weak.get(sec["name"], [])
            if pct < 100.0 and ranges and _only_weak_extras(sec, right_sections.get(sec["name"], {}), ranges, zero_fillable):
                pct = 100.0
                result.weak_copies += [name for _, _, name in ranges]
            if pct < 100.0 and _only_trailing_padding(sec, right_sections.get(sec["name"], {})):
                pct = 100.0
            dropped = {name for _, _, name in ranges}
            if pct < 100.0 and _packed_section_matches(target_elf, base_elf, sec["name"], dropped):
                pct = 100.0
                result.weak_copies += sorted(dropped)
            if pct < 100.0 and _relocated_section_matches(target_elf, base_elf, sec["name"],
                                                          {k: {n for _, _, n in v} for k, v in weak.items()}):
                pct = 100.0
            if pct < 100.0 and ranges:
                kept = _kept_beside_zero_filled(base, weak, zero_fillable)
                if kept and _relocated_section_matches(target_elf, base_elf, sec["name"],
                                                       {k: {n for _, _, n in v} - kept for k, v in weak.items()}):
                    pct = 100.0
                    result.weak_copies += [name for _, _, name in ranges if name not in kept]
            if ranges and result.weak_copies:
                result.needs_split.update({n: a for n, a in needs_split_at(target_elf, sec["name"], ranges).items()
                                           if n in result.weak_copies})
            result.data[sec["name"]] = pct

    # Layout after dead-stripping: functions the target lacks are dropped by the linker when
    # unreferenced (the hash check at accept proves it), so compare packed offsets instead.
    want = {n: v for n, v in _function_offsets(target).items() if n not in padding}
    have = _function_offsets(base)
    stripped = sorted(set(have) - set(want))
    shift: dict[str, int] = {}
    for name, (sec, off, size) in sorted(have.items(), key=lambda kv: (kv[1][0], kv[1][1])):
        removed = sum(have[x][2] for x in stripped if have[x][0] == sec and have[x][1] < off)
        shift[name] = off - removed
    moved = []
    for name, (sec, off, size) in sorted(want.items(), key=lambda kv: (kv[1][0], kv[1][1])):
        got = have.get(name)
        if got is None:
            result.layout_problems.append(f"{name}: missing from compiled object")
        elif got[0] != sec or shift[name] != off:
            moved.append(f"{name}: at {got[0]}+0x{shift[name]:X} (after stripping), target {sec}+0x{off:X}")
    sizes = size_shifts(want, have, shift) if moved else None
    result.layout_problems += sizes if sizes is not None else moved

    result.stripped = stripped
    split_unit = _split_unit(cfg, unit_name)
    result.layout_problems += zero_filled_layout(target_elf, base_elf, weak, set(stripped), result.data,
                                                 _placeholders_by_size(cfg)[0], _after_range(cfg, split_unit),
                                                 split_unit.name if split_unit else "")
    result.data_problems = vtable_problems(target_elf, base_elf)
    result.link_notes += kept_by_original(target_elf, base_elf, _placeholders_by_size(cfg)[0])
    if result.data.get(".data", 100.0) < 100.0:          # an exact .data shows the link packs it anyway
        result.link_notes += vtables_out_of_order(target_elf, base_elf)
    shifted = {p.split("+", 1)[0] for p in result.data_problems}       # vtables whose slots disagree elsewhere
    result.link_notes = result.link_notes + unnamed_copies(cfg, base_elf, stripped) + undefined_at_link(
        cfg, target_elf, base_elf, {f.name for f in result.functions if f.percent == 100.0}, shifted)
    result.layout_problems += _nobits_layout_problems(
        target_elf, base_elf, {sec: {name for _, _, name in ranges} for sec, ranges in weak.items()})
    return result


def _split_short(target: Elf, base: Elf, section: str, after) -> int:
    """When ours is longer than the target's section only because the unit's range ends early:
    the number of extra bytes the original holds right after the range (`after(section, n)`:
    those bytes, or None), else 0. dtk leaves a unit's weak-copy remnants (zero blocks, base
    lists, class names) in an auto data block after it until the split is extended."""
    t, b = target.section(section), base.section(section)
    extra = b.size - t.size
    if after is None or t is None or b is None or extra <= 0:
        return 0
    tail = after(section, extra)
    if tail is None:
        return 0
    rel = {r.offset for r in base.relocations(b.index)}
    masked = lambda d, start, rels: bytes(0 if any(o <= start + i < o + 4 for o in rels) else x for i, x in enumerate(d))
    tr = {r.offset for r in target.relocations(t.index)}
    if masked(t.data, 0, tr | rel) != masked(b.data[:t.size], 0, tr | rel):
        return 0
    return extra if masked(tail, t.size, rel) == masked(b.data[t.size:], t.size, rel) else 0


def zero_filled_layout(target: Elf, base: Elf, weak: dict[str, list[tuple[int, int, str]]], stripped: set[str],
                       data: dict[str, float], elsewhere: set[str], after=None, unit: str = "") -> list[str]:
    """Data sections scored exact whose discarded weak copies the link keeps in place (a kept
    object reaches the section through its section symbol) but whose layout then differs from
    the target: the byte diff and the weak-copy allowances pass, the link does not. A copy is
    discarded when another unit defines its name (`elsewhere`: symbols.txt); a section holding a
    copy symbols.txt does not name is not judged (the link may keep ours as the only one).
    `after(section, n)`: the original's n bytes after the unit's range (a short split's hint)."""
    discarded = {n for ranges in weak.values() for _, _, n in ranges} | stripped
    reached = section_symbol_reached(base, discarded)
    weak_bound = {x.name for x in base.symbols if x.bind == STB_WEAK and x.name}
    out = []
    for sec, ranges in sorted(weak.items()):
        copies = {n for _, _, n in ranges if n in weak_bound}
        if data.get(sec) != 100.0 or not copies or sec not in reached or not copies <= elsewhere:
            continue
        why = zero_filled_problem(target, base, sec, copies)
        if why:
            short = _split_short(target, base, sec, after) if why.startswith("ours links") else 0
            if short:
                hint = (f"the original holds ours' extra 0x{short:X} bytes right after the unit's {sec} range (its weak-copy "
                        f"remnants, left in dtk's auto data): extend the split over them (./dk unit propose {unit or '<unit>'}) "
                        "before trying another compiler")
            elif why.startswith("ours links"):
                hint = "on GC/1.3 try GC/1.3.2, which reaches local data by name"
            else:
                hint = "the weak copy must come where the target has its zero block (its first user, or the class's key function)"
            out.append(f"{sec}: the link keeps the discarded weak copies in place here ({reached[sec]} reaches {sec} "
                       f"through its section symbol): {why}; {hint}")
    return out


PRE_EXISTING = "pre-existing (also at HEAD in main)"


def main_layout_problems(cfg: Config, unit: dict) -> set[str] | None:
    """The layout problems of the unit's object as the main checkout last built it; None in the main checkout
    itself or when it has no object for the unit."""
    from ...core.isolated import main_worktree
    main = main_worktree(cfg.root)
    try:
        if main.resolve() == cfg.root.resolve():
            return None
        base, target = main / unit["base_path"], main / unit["target_path"]
        if not base.is_file() or not target.is_file():
            return None
        return set(score(cfg, unit["name"], target, base).layout_problems)
    except (MatchError, OSError, KeyError):
        return None


def render(s: UnitScore, known_layout: set[str] | None = None) -> list[str]:
    """known_layout: the layout problems the main checkout's own build of the unit shows (None: not compared).
    A problem also there is labelled pre-existing: this worktree's edits did not cause it."""
    lines = [f"unit {s.unit}"]
    for f in s.functions:
        lines.append(f"  {f.percent:7.2f}%  {f.name:<50} 0x{f.size:X}")
        if f.note:
            lines.append(f"            only a relocation differs: {f.note}")
    if s.data:
        lines.append("  data: " + "  ".join(f"{k} {v:.2f}%" for k, v in sorted(s.data.items())))
    if s.stripped:
        lines.append(f"  dead-stripped (in source, not in target): {', '.join(s.stripped)}")
    for name, address in sorted(s.needs_split.items()):
        lines.append(f"  {name}: not in symbols.txt: needs a symbol split at 0x{address:08X} (dk symbol split)")
    discarded = sorted(set(s.weak_copies) - set(s.needs_split))
    if discarded:
        lines.append(f"  data the original link discarded (weak copies, used only by stripped code; ignored): {', '.join(discarded)}")
    if s.data_problems:
        lines.append("  vtables: MISMATCH (a slot points at another function: an override in the wrong slot?)")
        lines += [f"    {p}" for p in s.data_problems]
    old = [p for p in s.layout_problems if known_layout and p in known_layout]
    label = "" if not old else f" {PRE_EXISTING}" if len(old) == len(s.layout_problems) else \
        f" ({len(old)} of {len(s.layout_problems)} {PRE_EXISTING}, the others are new here)"
    lines.append("  layout: " + ("OK" if not s.layout_problems else "MISMATCH" + label))
    lines += [f"    {p}" + (f"  [{PRE_EXISTING}]" if p in old and len(old) != len(s.layout_problems) else "")
              for p in s.layout_problems]
    lines += [f"  link: {n}" for n in s.link_notes[:8]]
    if len(s.link_notes) > 8:
        lines.append(f"  link: … {len(s.link_notes) - 8} more")
    return lines


_ERROR_BLOCK = re.compile(r"^#\s+(?P<line>\d+): ?(?P<source>.*)\n#\s+(?:Error|Warning):[ \t]*\^*[ \t]*\n(?P<message>(?:#   (?!Too many errors).*\n?)*)", re.M)


def compile_errors(output: str, limit: int = 3) -> list[str]:
    """The compiler's own messages from its output, one line each: `line N: message  (the source line)`,
    with the file when the output names one per error. The output's last lines only say that it stopped
    ("Too many errors printed", "User break, cancelled"); when no error block is found they are returned."""
    out = []
    files = [(m.start(), m[1].strip().replace("\\", "/")) for m in re.finditer(r"^#\s+File: (.*)$", output, re.M)]
    for m in _ERROR_BLOCK.finditer(output):
        message = " ".join(l[1:].strip() for l in m["message"].splitlines() if l[1:].strip())
        name = next((f for at, f in reversed(files) if at < m.start()), "")
        where = f"{name.rsplit('/', 1)[-1]} line {m['line']}" if name.endswith((".h", ".hpp", ".inc")) else f"line {m['line']}"
        out.append(f"{where}: {message or 'error'}  ({m['source'].strip()})")
    if out:
        return out[:limit]
    tail_lines = [l.strip() for l in output.strip().splitlines() if l.strip()]
    return tail_lines[-limit:] or ["compile error"]


def unit_commit_paths(cfg: Config, unit: dict) -> list[str]:
    """What a unit's commit must contain: its source, the repo headers it includes (from
    ninja's recorded deps), and the shared config files (units, splits, symbols)."""
    paths = [unit["metadata"]["source_path"]]
    proc = subprocess.run(["ninja", "-t", "deps", unit["base_path"]], cwd=cfg.root, capture_output=True, text=True)
    for line in proc.stdout.splitlines()[1:]:
        dep = Path(line.strip())
        if not line.startswith(" ") or not dep.suffix:
            continue
        full = dep if dep.is_absolute() else cfg.root / dep
        try:
            rel = full.resolve().relative_to(cfg.root)
        except ValueError:
            continue
        if rel.parts and rel.parts[0] not in ("build", "orig"):
            paths.append(str(rel))
    paths += quoted_includes(cfg, cfg.root / unit["metadata"]["source_path"])
    opts = cfg.platform_options
    paths += [opts["units"], opts["splits"], opts["symbols"], cfg.rel(floor.path(cfg))]
    return sorted(set(paths))


_INCLUDE = re.compile(r'^\s*#\s*include\s+"([^"]+)"', re.M)


def quoted_includes(cfg: Config, source: Path) -> list[str]:
    """Repo headers reached through #include "..." from `source`, recursively. Ninja's recorded
    deps lag behind a header added since the unit's last full build; this does not."""
    seen: set[Path] = set()
    todo = [source]
    while todo:
        f = todo.pop()
        try:
            text = f.read_text(errors="replace")
        except OSError:
            continue
        for name in _INCLUDE.findall(text):
            for base in (f.parent, cfg.root / "include"):
                h = (base / name).resolve()
                if h.is_file() and h not in seen and h.is_relative_to(cfg.root):
                    seen.add(h)
                    todo.append(h)
                    break
    return [str(h.relative_to(cfg.root)) for h in seen]


def commit_gate(cfg: Config, unit: dict) -> list[str]:
    """Reasons a unit's commit must be refused: forbidden patterns in its own files. Empty list =
    allowed. The progress floor is judged on the clean tree in unitcommit, never here: the shared
    tree's report is stale (hash builds skip it) and holds other agents' work."""
    files = [cfg.root / p for p in unit_commit_paths(cfg, unit) if p.endswith((".c", ".cpp", ".cp", ".h", ".hpp", ".inc"))]
    problems = [f"forbidden: {h}" for h in quality.forbidden_hits(cfg, quality.judged_files(cfg, files))]
    return problems
