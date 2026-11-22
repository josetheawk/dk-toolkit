"""dk rename --class OLD NEW: rename a class everywhere in one step, proven by the build.

One transaction, restored byte for byte when anything fails:
  1. every symbol whose mangled name mentions the class (members, ctors and dtors, vtable, RTTI,
     thunks, statics, and other functions that take or return it) gets the name with NEW in it,
     length prefixes recomputed (also the enclosing template's);
  2. the class name as a whole word in the sources and headers (never on an #include line, in a
     path or before a file suffix: files and units keep their names), and the old mangled names;
  3. the same two rewrites in the project docs (tool output under the generated docs is left
     to its tool);
  4. the linked build must still match.
OLD and NEW are bare class names (no namespace): every class of that name is renamed.
"""

from __future__ import annotations

import re
from pathlib import Path

from ...core.config import Config

SOURCE_SUFFIXES = (".c", ".cpp", ".cp", ".h", ".hpp", ".inc")
_IDENT = re.compile(r"^[A-Za-z_]\w*$")
_ENCODED = re.compile(r"__(?=[0-9Q]|C?F)")       # where a mangled name's class/parameter part starts
_FILE_SUFFIX = r"\.(?:h|hpp|c|cp|cpp|inc|o)\b"


def _rewrite_encoded(text: str, old: str, new: str) -> tuple[str, int]:
    """Rename length-prefixed identifiers equal to `old` in a mangled name's encoded part, walking
    it token by token (so digits inside a name are never read as a length). Returns (text, hits)."""
    out: list[str] = []
    hits = 0
    i, n = 0, len(text)
    while i < n:
        c = text[i]
        if c == "Q" and i + 1 < n and text[i + 1].isdigit():        # Q<count>: a qualified name follows
            out.append(text[i:i + 2])
            i += 2
            continue
        if c == "A" and (m := re.match(r"A\d+_", text[i:])):         # an array dimension
            out.append(m[0])
            i += len(m[0])
            continue
        if not c.isdigit():
            out.append(c)
            i += 1
            continue
        j = i
        while j < n and text[j].isdigit():
            j += 1
        length = int(text[i:j])
        ident = text[j:j + length]
        if length == 0 or len(ident) < length or not (ident[0].isalpha() or ident[0] == "_"):
            out.append(text[i:j])                                    # a number, not a name (template value)
            i = j
            continue
        if ident == old:
            ident, hits = new, hits + 1
        elif "<" in ident and ident.endswith(">"):                   # a template: its arguments are encoded too
            head, args = ident.split("<", 1)
            inner, k = _rewrite_encoded(args[:-1], old, new)
            if head == old:
                head, k = new, k + 1
            ident, hits = f"{head}<{inner}>", hits + k
        out.append(f"{len(ident)}{ident}")
        i = j + length
    return "".join(out), hits


def rename_symbol(name: str, old: str, new: str) -> str:
    """`name` with class `old` renamed to `new` wherever its mangling mentions it (else unchanged)."""
    m = _ENCODED.search(name, 1)
    if m is None:
        return name
    head, hits = name[:m.start()], 0
    if "<" in head and head.endswith(">"):                           # a function template: its arguments are encoded
        base, args = head.split("<", 1)
        inner, hits = _rewrite_encoded(args[:-1], old, new)
        head = f"{base}<{inner}>"
    encoded, k = _rewrite_encoded(name[m.end():], old, new)
    return head + "__" + encoded if hits + k else name


def symbol_pairs(symbols_text: str, old: str, new: str) -> list[tuple[str, str]]:
    """(old name, new name) for every symbol of a symbols file that mentions the class."""
    pairs, seen = [], set()
    for line in symbols_text.splitlines():
        name, sep, _ = line.partition(" = ")
        if not sep or name in seen:
            continue
        renamed = rename_symbol(name, old, new)
        if renamed != name:
            seen.add(name)
            pairs.append((name, renamed))
    return pairs


def rewrite_text(text: str, old: str, new: str, mapping: dict[str, str]) -> str:
    """The class name as a whole word, and the old mangled names, replaced in source or doc text.
    #include lines, paths (`dir/Old`, `Old/x`) and file names (`Old.cpp`) are left alone."""
    word = re.compile(rf"(?<![\w/]){re.escape(old)}(?![\w/]|{_FILE_SUFFIX})")
    names = re.compile(r"(?<![\w$@])(" + "|".join(map(re.escape, sorted(mapping, key=len, reverse=True))) + r")(?![\w$@<])") \
        if mapping else None
    out = []
    for line in text.splitlines(keepends=True):
        if names is not None:
            line = names.sub(lambda m: mapping[m[1]], line)
        if not re.match(r"\s*#\s*include\b", line):
            line = word.sub(new, line)
        out.append(line)
    return "".join(out)


class ByteTransaction:
    """Snapshot files as bytes, write new content, and put every byte back on rollback()."""

    def __init__(self) -> None:
        self._saved: dict[Path, bytes | None] = {}

    def write(self, path: Path, data: bytes) -> None:
        if path not in self._saved:
            self._saved[path] = path.read_bytes() if path.exists() else None
        path.write_bytes(data)

    def rollback(self) -> None:
        for path, data in self._saved.items():
            if data is None:
                path.unlink(missing_ok=True)
            else:
                path.write_bytes(data)

    @property
    def paths(self) -> list[Path]:
        return sorted(self._saved)


def text_files(cfg: Config) -> list[Path]:
    """The sources and headers, then the project docs (not the generated ones)."""
    files: list[Path] = []
    for root in (cfg.root / cfg.platform_options.get("src", "src"), cfg.root / "include"):
        if root.is_dir():
            files += [f for f in sorted(root.rglob("*")) if f.suffix in SOURCE_SUFFIXES and f.is_file()]
    docs, generated = (cfg.root / cfg.docs.project), (cfg.root / cfg.docs.generated).resolve()
    if docs.is_dir():
        files += [f for f in sorted(docs.rglob("*.md")) if generated not in f.resolve().parents]
    return files


def stage(cfg: Config, tx: ByteTransaction, old: str, new: str, extra: list[Path] = ()) -> tuple[list[tuple[str, str]], list[str], list[str]]:
    """Write the whole rename into `tx`. Returns (symbol pairs, files changed, errors); on errors
    nothing was written. `extra`: other text files that carry symbol names (the build config)."""
    errors = [f"{n!r} is not a class name (a bare identifier, no namespace)" for n in (old, new) if not _IDENT.match(n)]
    if errors or old == new:
        return [], [], errors or ["OLD and NEW are the same"]
    symbols = cfg.root / cfg.platform_options["symbols"]
    text = symbols.read_bytes().decode("latin-1")
    pairs = symbol_pairs(text, old, new)
    mapping = dict(pairs)
    existing = {line.split(" = ", 1)[0] for line in text.splitlines() if " = " in line}
    clash = sorted(n for n in mapping.values() if n in existing)
    if clash:
        return [], [], [f"{len(clash)} new symbol name(s) already exist (a class {new} is there already?): {', '.join(clash[:4])}"]
    changed = []
    if pairs:
        lines = []
        for line in text.splitlines(keepends=True):
            name, sep, rest = line.partition(" = ")
            lines.append(f"{mapping[name]}{sep}{rest}" if sep and name in mapping else line)
        tx.write(symbols, "".join(lines).encode("latin-1"))
        changed.append(cfg.rel(symbols))
    for f in [*text_files(cfg), *(p for p in extra if p.is_file())]:
        before = f.read_bytes().decode("latin-1")
        after = rewrite_text(before, old, new, mapping) if f not in extra else \
            rewrite_text(before, "\0", "\0", mapping)        # config: symbol names only
        if after != before:
            tx.write(f, after.encode("latin-1"))
            changed.append(cfg.rel(f))
    return pairs, changed, []


def leftovers(cfg: Config, old: str) -> list[str]:
    """Places that still name the class after a rename (file:line), for the report."""
    word = re.compile(rf"(?<![\w/]){re.escape(old)}(?![\w/]|{_FILE_SUFFIX})")
    out = []
    for f in text_files(cfg):
        for no, line in enumerate(f.read_bytes().decode("latin-1").splitlines(), 1):
            if word.search(line) and not re.match(r"\s*#\s*include\b", line):
                out.append(f"{cfg.rel(f)}:{no}")
    return out
