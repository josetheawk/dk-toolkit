"""Who already works on what: a plain text file of names, shared by the agents of one session.

One or more names per line, separated by spaces or commas; `#` starts a comment. A name claims

- a function: its symbol, or the part before the mangled suffix (`fn_80001234` for
  `fn_80001234__3FooFv`, `vf3__3Foo` for `vf3__3FooFv`);
- a class: every member function whose mangled name is qualified by it (`Foo` for `__ct__3FooFv` and
  `Update__3FooFi`; a class that only appears as a parameter type is not claimed);
- a unit: its source file's name without the extension (`GTree` for `src/gui/GTree.cpp`).

`dk next --exclude-file F` leaves claimed functions out, `dk next --link --exclude-file F` and
`dk route --exclude-file F` mark them, so nobody has to grep the file by hand.
"""

from __future__ import annotations

import re
from pathlib import Path


def owner_classes(symbol: str) -> list[str]:
    """The classes (outermost first) that qualify a mangled member function: `Update__3FooFi` -> [Foo],
    `Step__Q22AI6SystemFv` -> [AI, System]; [] for a free function or an unmangled name."""
    i = symbol.find("__", 1)                         # a leading `__` belongs to the name (`__ct`, `__dt`)
    while i >= 0:
        rest = symbol[i + 2:]
        count, pos = 1, 0
        m = re.match(r"Q(\d)", rest)
        if m:
            count, pos = int(m[1]), 2
        names = []
        for _ in range(count):
            m = re.match(r"\d+", rest[pos:])
            if not m:
                break
            n = int(m[0])
            pos += len(m[0])
            names.append(rest[pos:pos + n])
            pos += n
        if len(names) == count and all(names) and rest[pos:pos + 1] in ("F", "C", ""):
            return names
        i = symbol.find("__", i + 2)
    return []


class Claims:
    def __init__(self, names: set[str]):
        self.names = names
        self._by_len = sorted(names, key=len, reverse=True)

    @classmethod
    def load(cls, path: str | Path | None) -> "Claims":
        if not path:
            return cls(set())
        names: set[str] = set()
        for line in Path(path).read_text().splitlines():
            names.update(line.split("#", 1)[0].replace(",", " ").split())
        return cls(names)

    def __bool__(self) -> bool:
        return bool(self.names)

    def function(self, symbol: str) -> str | None:
        """The name that claims this function symbol, or None."""
        if symbol in self.names:
            return symbol
        for n in self._by_len:
            if len(n) >= 4 and symbol.startswith(n) and (symbol[len(n):].startswith("__") or symbol[len(n):][:1] == "F"):
                return n
        return next((c for c in owner_classes(symbol) if c in self.names), None)

    def unit(self, source: str = "", unit: str = "") -> str | None:
        """The name that claims this unit (by its source file's stem, or the unit name's last part)."""
        for stem in (Path(source).stem if source else "", unit.rsplit("/", 1)[-1] if unit else ""):
            if stem and stem in self.names:
                return stem
        return None

    def of(self, symbol: str, source: str = "", unit: str = "") -> str | None:
        return self.function(symbol) or self.unit(source, unit)

    def named_in(self, text: str) -> list[str]:
        """The claimed names a line of text mentions as whole words (a blocker line names its function)."""
        words = set(re.findall(r"[A-Za-z_][\w]*", text))
        return sorted(n for n in self.names if n in words or any(self.function(w) == n for w in words))
