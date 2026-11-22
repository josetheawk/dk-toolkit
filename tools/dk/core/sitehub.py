"""dk site, part 4: publishing a copy to a server on the owner's network, and the hub page over several projects.

  ./dk site publish [--target T] [--base /x/] [--if-changed] [--dry-run]
      build a copy for its sub-path (every link is relative; --base adds Home / All-projects links) into
      [site] publish_out and rsync it to [site] publish with --delete. A remote target's host must match
      [site] publish_allow (fnmatch patterns): the site shows source, so nothing goes to a host not named there.
  ./dk site hub --config FILE [--out DIR] [--publish [T]] [--refresh] [--if-changed] [--dry-run]
      one landing page (index.html, inline CSS, no images) with a card per [[project]] in FILE: code matched %,
      linked %, units linked, functions, last commit, and a link to its published copy (`path`) once the
      project's own dk.toml has [site] publish; a project with no report yet shows as "starting".
      --refresh first runs `<root>/dk site publish --if-changed` in each such project.

Hub file (TOML):
  title = "..."  lead = "..."  eyebrow = "..."  home_url = "https://..."  publish = "host:/path/"
  publish_allow = ["*.example"]
  [[project]]  title = "..."  root = "~/x/y-decomp"  path = "y/"  platform = "..."  blurb = "..."  accent = "#hex"
"""

from __future__ import annotations

import fnmatch
import hashlib
import html
import json
import os
import subprocess
import time
import tomllib
from pathlib import Path
from typing import Any, Callable

from . import sitedata as sd
from .command import OK, USAGE
from .config import Config, load as load_config

E = html.escape
HERE = Path(__file__).parent
SSH = "ssh -o BatchMode=yes -o ConnectTimeout=10"


# ---- targets -------------------------------------------------------------------------------------------

def remote_host(target: str) -> str:
    """The host of an rsync target ("user@host:/p" -> "host"); "" for a local path."""
    if target.startswith(("/", "./", "../", "~")):
        return ""
    head, colon, _ = target.partition(":")
    if not colon or "/" in head:
        return ""
    return head.rpartition("@")[2]


def allowed(target: str, allow: list[str]) -> str | None:
    """None when `target` may receive the site, else why not."""
    if not target:
        return "no publish target: set dk.toml [site] publish (or the hub file's publish) or pass one"
    host = remote_host(target)
    if not host:
        return None
    if any(fnmatch.fnmatch(host, pat) for pat in allow or []):
        return None
    return (f"host {host!r} is not in publish_allow {list(allow or [])}: the site shows source, so it goes only to hosts "
            f"named there")


def rsync(src: str, target: str, delete: bool, dry_run: bool) -> int:
    cmd = ["rsync", "-a", "--chmod=D755,F644", "-e", SSH]
    if delete:
        cmd.append("--delete")
    cmd += [src, target]
    print(("would run: " if dry_run else "") + " ".join(cmd), flush=True)
    if dry_run:
        return OK
    if not remote_host(target):
        Path(os.path.expanduser(target)).mkdir(parents=True, exist_ok=True)
        cmd[-1] = os.path.expanduser(target)
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        print(f"error: rsync exited {proc.returncode}: {(proc.stderr or proc.stdout).strip()[-600:]}")
        return USAGE
    return OK


def _code_hash() -> str:
    """The site code itself: a toolkit change republishes."""
    h = hashlib.sha256()
    for p in sorted([*HERE.glob("site*.py"), *(HERE / "site_assets").iterdir()]):
        if p.is_file():
            h.update(p.name.encode() + p.read_bytes())
    return h.hexdigest()[:16]


def _stamp_same(stamp: Path, sig: dict) -> bool:
    try:
        return json.loads(stamp.read_text()) == sig
    except (OSError, ValueError):
        return False


# ---- dk site publish --------------------------------------------------------------------------------------

def default_base(target: str) -> str:
    last = target.rstrip("/").rpartition(":")[2].rstrip("/").rpartition("/")[2]
    return f"/{last}/" if last else "/"


def publish(cfg: Config, build: Callable, target: str, base: str, if_changed: bool, dry_run: bool, route: bool) -> int:
    opts = sd.site_options(cfg)
    target = target or str(opts.get("publish", ""))
    why = allowed(target, list(opts.get("publish_allow") or []))
    if why:
        print(f"error: {why}")
        return USAGE
    base = base or str(opts.get("publish_base", "")) or default_base(target)
    if not target.endswith("/"):
        target += "/"
    content = sd.resolve_dir(cfg, opts["content"], sd.main_root(cfg.root))
    sig = {"head": sd.head_info(cfg.root)["rev"], "report": cfg.report.stat().st_mtime if cfg.report.is_file() else 0,
           "content": max((p.stat().st_mtime for p in content.rglob("*") if p.is_file()), default=0) if content else 0,
           "target": target, "base": base, "code": _code_hash()}
    stamp = cfg.root / "build/dk/site-publish.json"
    if if_changed and _stamp_same(stamp, sig):
        print(f"unchanged since the last publish to {target} (HEAD {sig['head']}); nothing sent")
        return OK
    out, stats = build(cfg, route, cfg.root / opts["publish_out"], base)
    print(f"built {cfg.rel(out)} for {base}: {stats['pages']} pages in {stats['seconds']} s", flush=True)
    rc = rsync(f"{out}/", target, delete=True, dry_run=dry_run)
    if rc == OK and not dry_run:
        stamp.parent.mkdir(parents=True, exist_ok=True)
        stamp.write_text(json.dumps(sig) + "\n")
        print(f"published to {target}")
    return rc


# ---- the hub -----------------------------------------------------------------------------------------------

def _site_table(root: Path) -> dict:
    try:
        with (root / "dk.toml").open("rb") as f:
            return dict(tomllib.load(f).get("site", {}))
    except (OSError, ValueError):
        return {}


def card_data(p: dict, home_dir: Path) -> dict:
    """One project's numbers for its card: state "starting" until it has a report."""
    root = Path(os.path.expanduser(str(p.get("root", "")))) if p.get("root") else None
    if root and not root.is_absolute():
        root = home_dir / root
    c: dict[str, Any] = {"title": str(p.get("title", root.name if root else "?")), "platform": str(p.get("platform", "")),
                         "blurb": str(p.get("blurb", "")), "accent": str(p.get("accent", "")), "path": str(p.get("path", "")),
                         "root": str(root or ""), "state": "starting", "published": False, "configured": False, "theme": {}, "t": 0, "rev": ""}
    if not root or not (root / "dk.toml").is_file():
        c["why"] = "being set up: no project folder yet"
        return c
    table = _site_table(root)
    # a link only once this project has really published: its publish stamp exists (dk site publish writes it)
    c["published"] = bool(table.get("publish")) and (root / "build/dk/site-publish.json").is_file()
    c["configured"] = bool(table.get("publish"))
    theme = table.get("theme") if isinstance(table.get("theme"), dict) else {}
    c["theme"] = {k: str(v) for k, v in theme.items() if k in ("art", "accent", "tint_a", "tint_b", "title")}
    head = sd.head_info(root)
    c["t"], c["rev"] = head["t"], head["rev"]
    try:
        cfg = load_config(root)
        report = json.loads(cfg.report.read_text()) if cfg.report.is_file() else None
    except Exception:  # a half-written dk.toml or report: the card says so instead of failing the hub
        report = None
    m = (report or {}).get("measures") or {}
    if not sd._n(m, "total_code"):
        c["why"] = "being set up: no progress report yet"
        return c
    keys = ("total_code", "matched_code", "complete_code", "total_functions", "matched_functions", "total_units", "complete_units")
    c.update({k: sd._n(m, k) for k in keys})
    c["state"] = "active" if c["t"] and c["matched_code"] else "numbers"   # numbers: a report, nothing landed yet
    return c


def _pct(a: float, b: float) -> float:
    return 100.0 * a / b if b else 0.0


def _hexrows(seed: str, rows: int = 14) -> str:
    """A hex-dump texture for the hero, from a hash of the title (deterministic, no real bytes)."""
    out, h = [], hashlib.sha256(seed.encode()).digest()
    for r in range(rows):
        h = hashlib.sha256(h).digest()
        out.append(f"{r * 16:08X}  " + " ".join(f"{b:02X}" for b in h[:16]))
    return "\\A ".join(out)


ICON = ("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 40 40'%3E%3Crect x='2' y='2' width='36' height='36' rx='11' "
        "fill='%2315191f'/%3E%3Ccircle cx='20' cy='20' r='11' fill='none' stroke='%2338d9a9' stroke-width='4' stroke-dasharray='52 70'/%3E%3C/svg%3E")


def _date(t: int) -> str:
    return time.strftime("%Y-%m-%d %H:%M", time.localtime(t)) if t else "–"


HUB_CSS = """
.hubtop{display:flex;align-items:center;gap:10px;padding:14px 18px}
.hubtop .sp{flex:1}
.gamename{font:800 1.35rem var(--sans);letter-spacing:.01em;text-align:center}
.game .blocks{justify-self:center}
.hubnote{text-align:center;color:var(--muted);font-size:.84rem;padding:0 16px 24px}
"""

JS = """(() => {
  const root = document.documentElement;
  try { const t = localStorage.getItem('dk-theme'); root.dataset.theme = t === 'light' ? 'light' : 'dark'; } catch (e) {}
})();"""


def _blocks(p: float, n: int = 20) -> str:
    on = int(p / 100 * n + 1e-9)
    mid = p < 100 and p / 100 * n - on >= 0.5
    return ('<span class="blocks lg" role="img" aria-label="%d%%">' % int(p)
            + "".join(f'<i class="{"on" if i < on else "mid" if i == on and mid else ""}"></i>' for i in range(n)) + "</span>")


def card_html(c: dict, sel: bool = False) -> str:
    th = c.get("theme") or {}
    art = th.get("art", "none") if th.get("art", "none") in ("highway", "searchlight", "none") else "none"
    ta, tb = th.get("tint_a") or c["accent"] or "#8f7dff", th.get("tint_b") or c["accent"] or "#5b9bff"
    safe = lambda v: "".join(ch for ch in str(v) if ch not in ';{}<>"\'')
    sty = f'--tintA:{safe(ta)};--tintB:{safe(tb)};' + (f'--accent:{safe(th["accent"])};' if th.get("accent") else "")
    faces = "".join(f'<div class="face art-{art}" data-f="{i}"></div>' for i in range(4))
    cube = (f'<div class="scene"><div class="lift"><div class="cube">{faces}<div class="face cap top" style="background:linear-gradient(90deg,'
            f'color-mix(in srgb,var(--tintA) 30%,transparent),color-mix(in srgb,var(--tintB) 30%,transparent))"></div><div class="face cap bot"></div></div></div></div>')
    name = E(th.get("title") or c["title"])
    ok = c["published"] and c["path"]
    open_ = "<a" if ok else "<div"
    close = "a" if ok else "div"
    href = f' href="{E(c["path"])}"' if ok else ' aria-disabled="true" tabindex="0"'
    if c["state"] == "starting":
        why = (c.get("why") or "").capitalize()
        stat = f'0% · not started · <span class="warn">&#9680; starting</span>' + (f' · <span data-t="{c["t"]}">{_date(c["t"])}</span>' if c["t"] else "")
        stat = f'{stat}' if not why else f'{stat}<br><span class="mut">{E(why)}.</span>'
        blk = _blocks(0)
    else:
        mp = _pct(c["matched_code"], c["total_code"])
        stat = (f'{mp:.2f}% · {c["matched_functions"]:,} / {c["total_functions"]:,} functions · '
                + ('<span class="ok">&#9679; active</span>' if c["state"] == "active" else '<span class="warn">&#9680; starting</span>')
                + f' · <span data-t="{c["t"]}">{_date(c["t"])}</span>')
        blk = _blocks(mp)
    if not ok:
        stat += '<br><span class="mut">Site not published yet.</span>'
    return (f'{open_} class="game{"" if ok else " off"}{" sel" if sel else ""}"{href} style="{sty}">{cube}<span class="name">{name}</span>{blk}'
            f'<span class="stat">{stat}</span></{close}>')


def hub_html(conf: dict, cards: list[dict]) -> str:
    title = str(conf.get("title", "Decomp projects"))
    home = str(conf.get("home_url", ""))
    fns = sum(c.get("matched_functions", 0) for c in cards)
    tot = sum(c.get("total_functions", 0) for c in cards)
    css = (HERE / "site_assets" / "v2.css").read_text() + HUB_CSS
    games = "".join(card_html(c, i == 0) for i, c in enumerate(cards))
    n = len(cards)
    return f"""<!doctype html>
<html lang="en" data-theme="dark"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1,viewport-fit=cover">
<meta name="theme-color" content="#0b0820"><title>{E(title)}</title><link rel="icon" href="{ICON}">
<script>{JS}</script><style>{css}</style></head>
<body>
<div class="counter" aria-label="{n} games, {fns:,} of {tot:,} functions exact"><b>{fns:,} <small>/ {tot:,}</small></b><span>functions exact · all games</span></div>
<div class="stage" id="stage">
  <div class="stage-top">{f'<a class="btn" href="{E(home)}">&larr; Home</a>' if home else ''}<span class="sp"></span>
    <button class="btn icon themebtn" aria-label="Theme" title="Theme"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" aria-hidden="true"><circle cx="12" cy="12" r="4"/><path d="M12 2v2M12 20v2M4.9 4.9l1.4 1.4M17.7 17.7l1.4 1.4M2 12h2M20 12h2M4.9 19.1l1.4-1.4M17.7 6.3l1.4-1.4"/></svg></button></div>
  <div style="display:grid;align-content:center">
    <div style="text-align:center;padding:0 16px"><div class="eb">{E(str(conf.get("eyebrow", "DECOMP")))}</div>
      <h1 style="font:800 clamp(1.6rem,4.5vw,2.4rem)/1.1 var(--sans);margin:4px 0 0">{E(title)}</h1>
      <p class="hubnote" style="max-width:60ch;margin:8px auto 0">{E(str(conf.get("lead", "")))}</p></div>
    <div class="games" id="games">{games}</div>
  </div>
  <div><div class="hint"><kbd>&larr;</kbd> <kbd>&rarr;</kbd> choose · <kbd>Enter</kbd> start</div>
    <p class="hubnote">{E(str(conf.get("note", "Each site shows decompiled source: it is published on the home network only.")))}</p></div>
</div>
<script>{(HERE / "site_assets" / "v2.js").read_text()}</script></body></html>
"""


def load_hub(path: Path) -> dict:
    with path.open("rb") as f:
        conf = tomllib.load(f)
    if not isinstance(conf.get("project"), list):
        raise ValueError(f"{path}: no [[project]] tables")
    return conf


def hub(cfg: Config, config: str, out: str, publish_to: str, if_changed: bool, refresh: bool, dry_run: bool) -> int:
    if not config:
        print("error: name the hub file: --config FILE (TOML with [[project]] tables)")
        return USAGE
    path = Path(os.path.expanduser(config))
    try:
        conf = load_hub(path)
    except (OSError, ValueError) as e:
        print(f"error: {e}")
        return USAGE
    target = str(conf.get("publish", "")) if publish_to == "config" else publish_to
    if publish_to:
        why = allowed(target, list(conf.get("publish_allow") or []))
        if why:
            print(f"error: {why}")
            return USAGE
    rc = OK
    if refresh:
        for c in [card_data(p, path.parent) for p in conf["project"]]:
            if not c["configured"]:
                continue
            dk = Path(c["root"]) / "dk"
            cmd = [str(dk), "site", "publish", "--if-changed"] + (["--dry-run"] if dry_run else [])
            print(f"== {c['title']}: {' '.join(cmd)}", flush=True)
            try:
                proc = subprocess.run(cmd, cwd=c["root"], capture_output=True, text=True, timeout=1800)
                print((proc.stdout + proc.stderr).strip()[-1500:], flush=True)
                if proc.returncode != 0:
                    rc = USAGE
            except (OSError, subprocess.TimeoutExpired) as e:
                print(f"error: {e}")
                rc = USAGE
    cards = [card_data(p, path.parent) for p in conf["project"]]
    outdir = Path(os.path.expanduser(out)) if out else cfg.root / "build/dk/hub"
    outdir.mkdir(parents=True, exist_ok=True)
    page = hub_html(conf, cards)
    (outdir / "index.html").write_text(page)
    print(f"wrote {outdir / 'index.html'}: {len(cards)} projects ("
          + ", ".join(f"{c['title']}: {c['state']}" for c in cards) + ")")
    if not publish_to:
        return rc
    if not target.endswith("/"):
        target += "/"
    stamp = outdir / ".published.json"
    sig = {"target": target, "page": hashlib.sha256(page.encode()).hexdigest()}
    if if_changed and _stamp_same(stamp, sig):
        print(f"hub unchanged since the last publish to {target}; nothing sent")
        return rc
    r = rsync(str(outdir / "index.html"), target, delete=False, dry_run=dry_run)
    if r == OK and not dry_run:
        stamp.write_text(json.dumps(sig) + "\n")
        print(f"published the hub to {target}")
    return rc if r == OK else r
