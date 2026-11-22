"""dk site, part 5: the default layout ("console menu"): a cube front door, memory-block wall, memory-card manager,
calendar timeline, split source view. Pure functions of the gathered data (sitedata) like the classic layout in
sitepages, so a build stays deterministic. Everything is rendered on the server; assets/v2.js only adds interaction.

A game's look comes from dk.toml [site.theme] (art, accent, tint_a/tint_b, vars, light_vars, systems.<name>.icon/color);
nothing in here names a game.
"""

from __future__ import annotations

import html
import json
import re
import time
from types import SimpleNamespace

from . import sitemd
from . import sitepages as sp

E = html.escape

ICONS = {
    'progress': '<rect x="3" y="3" width="5" height="5" rx="1"/><rect x="10" y="3" width="5" height="5" rx="1"/><rect x="17" y="3" width="4" height="5" rx="1"/><rect x="3" y="10" width="5" height="5" rx="1"/><rect x="10" y="10" width="5" height="5" rx="1"/><rect x="3" y="17" width="5" height="4" rx="1" opacity=".4"/><rect x="10" y="17" width="5" height="4" rx="1" opacity=".4"/><rect x="17" y="10" width="4" height="11" rx="1" opacity=".4"/>',
    'systems': '<rect x="4" y="2.5" width="16" height="19" rx="2.5"/><path d="M8 2.5v4M11 2.5v4M14 2.5v4M17 2.5v4"/><path d="M8 13h8M8 17h5"/>',
    'timeline': '<rect x="3" y="4.5" width="18" height="16.5" rx="2.5"/><path d="M3 9.5h18M8 2.5v4M16 2.5v4"/><rect x="7" y="13" width="3" height="3" rx=".6"/><rect x="14" y="13" width="3" height="3" rx=".6" opacity=".5"/>',
    'work': '<path d="M14.5 6.5a4 4 0 0 0-5.3 5.3L3.5 17.5l3 3 5.7-5.7a4 4 0 0 0 5.3-5.3l-2.6 2.6-2.7-.4-.4-2.7z"/>',
    'source': '<path d="m8 8-4 4 4 4M16 8l4 4-4 4M13.5 5l-3 14"/>',
    'tours': '<path d="M5 20V5l7 3 7-3v15l-7 3z"/><path d="M12 8v15"/>',
    'home': '<path d="M4 11 12 4l8 7v9h-5v-6H9v6H4z"/>',
    'theme': '<circle cx="12" cy="12" r="4"/><path d="M12 2v2M12 20v2M4.9 4.9l1.4 1.4M17.7 17.7l1.4 1.4M2 12h2M20 12h2M4.9 19.1l1.4-1.4M17.7 6.3l1.4-1.4"/>',
    'x': '<path d="M6 6l12 12M18 6 6 18"/>',
    'chevl': '<path d="m15 6-6 6 6 6"/>',
    'chevr': '<path d="m9 6 6 6-6 6"/>',
    'camera': '<rect x="3" y="7" width="13" height="10" rx="2"/><path d="m16 11 5-3v8l-5-3"/>',
    'physics': '<path d="M12 3v3M12 18v3"/><path d="M8 6h8l-8 3h8l-8 3h8l-8 3h8"/>',
    'collision': '<rect x="3" y="6" width="9" height="9" rx="1.5"/><rect x="11" y="10" width="9" height="9" rx="1.5"/><path d="M11 10l1 5"/>',
    'world': '<path d="M3 20 9 4h6l6 16z"/><path d="M12 7v2M12 12v2M12 17v2"/>',
    'cars': '<path d="M4 15v-3l2-5h12l2 5v3"/><rect x="3" y="12" width="18" height="5" rx="1.5"/><circle cx="7.5" cy="18" r="1.8"/><circle cx="16.5" cy="18" r="1.8"/><path d="M9 4.5h2.5M12.5 4.5H15"/>',
    'input': '<rect x="2.5" y="7" width="19" height="11" rx="5"/><path d="M7.5 10.5v4M5.5 12.5h4"/><circle cx="15.5" cy="11" r="1"/><circle cx="18" cy="13.5" r="1"/>',
    'renderer': '<path d="M12 3 21 19H3z"/><path d="M12 3v16M7.5 11l9 0" opacity=".6"/>',
    'audio': '<path d="M9 18V5l11-2v13"/><circle cx="6.5" cy="18" r="2.5"/><circle cx="17.5" cy="16" r="2.5"/>',
    'frontend': '<rect x="3" y="4" width="18" height="16" rx="2"/><path d="M7 9h10M7 13h10M7 17h6"/>',
    'sdk': '<rect x="6" y="6" width="12" height="12" rx="1.5"/><path d="M9 2.5v3.5M12 2.5v3.5M15 2.5v3.5M9 18v3.5M12 18v3.5M15 18v3.5M2.5 9H6M2.5 12H6M2.5 15H6M18 9h3.5M18 12h3.5M18 15h3.5"/>',
    'other': '<rect x="4" y="4" width="16" height="16" rx="3"/><path d="M9.5 9.5a2.5 2.5 0 1 1 3.5 2.3c-.6.3-1 .8-1 1.5v.7M12 17h.01"/>',
}

PALETTE = ["#7cc4ff", "#ff9f5a", "#ff6b9a", "#5fe0b0", "#ff4d6a", "#c6b8ff", "#ffd166", "#4fd1e8", "#b48cff", "#e6a3c8", "#8fa3b8", "#a3d977"]
KIND_COLORS = {"giant": "#ff5d73", "near-shape": "#ffc04a", "near-register": "#5b9bff", "near-scheduling": "#a08bff", "far": "#ff8a4d",
               "unit-data": "#4fe0a0", "fresh": "#4fd1e8", "sinit": "#e08bff", "compiler-version": "#a29fd0"}
EVENT_COLORS = {"run": "#5b9bff", "link": "#4fe0a0", "tool": "#4fd1e8", "decision": "#a08bff", "setback": "#ff5d73", "lora": "#e08bff",
                "overnight": "#7a8bff", "burn": "#ff8a4d", "result": "#ffb020", "start": "#a29fd0", "auto": "#6fcf97"}
FACES = [("progress", "Progress", "progress.html"), ("systems", "Systems", "systems.html"),
         ("timeline", "Timeline", "timeline.html"), ("work", "Work", "work.html")]
SAFE = re.compile(r"[;{}<>\"'\\]")


def icon(name: str, cls: str = "") -> str:
    return (f'<svg class="{cls}" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" '
            f'stroke-linejoin="round" aria-hidden="true">{ICONS.get(name, ICONS["other"])}</svg>')


def blocks(p: float, n: int = 10, cls: str = "") -> str:
    on = int(p / 100 * n + 1e-9)
    mid = p < 100 and p / 100 * n - on >= 0.5
    cells = "".join(f'<i class="{"on" if i < on else "mid" if i == on and mid else ""}"></i>' for i in range(n))
    return f'<span class="blocks {cls}" role="img" aria-label="{int(p)}%">{cells}</span>'


def jdump(obj) -> str:
    return json.dumps(obj, separators=(",", ":")).replace("</", "<\\/")


# ---- theme (dk.toml [site.theme]) -------------------------------------------------------------------------

def theme_of(opts: dict) -> dict:
    t = opts.get("theme") or {}
    return t if isinstance(t, dict) else {}


def _vars(m) -> str:
    return "".join(f"--{re.sub(r'[^A-Za-z0-9_-]', '', str(k))}:{SAFE.sub('', str(v))};" for k, v in (m or {}).items() if isinstance(m, dict))


def theme_css(t: dict) -> str:
    dark = {}
    for key, var in (("accent", "accent"), ("tint_a", "tintA"), ("tint_b", "tintB")):
        if t.get(key):
            dark[var] = t[key]
    css = ":root{" + _vars(dark) + _vars(t.get("vars")) + "}"
    light = dict(t.get("light_vars") or {})
    if t.get("accent_light"):
        light["accent"] = t["accent_light"]
    if light:
        css += ":root[data-theme=light]{" + _vars(light) + "}"
    return css if len(css) > 8 else ""


def group_name(u) -> str:
    if u.systems:
        return u.systems[0]
    return u.category if u.category and u.category != "game" else "other"


def make_groups(d: dict, t: dict) -> tuple[list[dict], dict]:
    order = list(d["system_names"])
    seen = {}
    for u in d["units"]:
        seen.setdefault(group_name(u), []).append(u)
    names = [n for n in order if n in seen] + sorted(n for n in seen if n not in order)
    over = t.get("systems") if isinstance(t.get("systems"), dict) else {}
    out, gof = [], {}
    for i, n in enumerate(names):
        us = seen[n]
        o = over.get(n) if isinstance(over.get(n), dict) else {}
        code = sum(u.total_code for u in us)
        got = sum((u.total_code if u.complete else u.total_code * u.code_pct / 100) for u in us)
        g = {"name": n, "units": us, "color": str(o.get("color") or PALETTE[i % len(PALETTE)]),
             "icon": str(o.get("icon") or (n if n in ICONS and n not in ("x", "home", "theme") else "other")),
             "n": len(us), "linked": sum(1 for u in us if u.complete), "code": code, "pct": sp.pct(got, code) if code else 100.0,
             "open": sum(len(u.open_functions) for u in us)}
        out.append(g)
        for u in us:
            gof[u.name] = g
    return out, gof


def unit_pct(u) -> float:
    return 100.0 if u.complete else u.code_pct


# ---- the shell -----------------------------------------------------------------------------------------------

def hub_href(here: str) -> str:
    import os
    if not sp.LINKS["hub_depth"]:
        return ""
    up = os.path.relpath(".", os.path.dirname(here) or ".")
    return ("" if up == "." else up + "/") + "../" * int(sp.LINKS["hub_depth"])


def classic_href(here: str) -> str:
    target = "classic/index.html" if here in ("index.html", "progress.html", "systems.html", "work.html") else "classic/" + here
    return sp.rel(target, here)


def top_buttons(here: str, label: bool = True) -> str:
    out = ""
    hub = hub_href(here)
    if hub:
        out += f'<a class="btn" href="{E(hub)}">&larr; <span class="lab">{E(sp.LINKS["hub_label"] or "All games")}</span></a>'
    if sp.LINKS["home"]:
        out += f'<a class="btn" href="{E(sp.LINKS["home"])}">&larr; <span class="lab">Home</span></a>'
    return out


def theme_btn() -> str:
    return f'<button class="btn icon themebtn" aria-label="Theme" title="Theme">{icon("theme")}</button>'


def foot(c, here: str) -> str:
    h = c.d["head"]
    links = "".join(f'<a href="{sp.rel(p, here)}">{t}</a>' for p, t in
                    (("ideas.html", "Roadmap"), ("failures.html", "Lessons"), ("future.html", "Next"), ("library/index.html", "Library")))
    links += f'<a href="{classic_href(here)}">Classic layout</a>'
    hub = hub_href(here)
    if hub:
        links += f'<a href="{E(hub)}">&larr; {E(sp.LINKS["hub_label"] or "All games")}</a>'
    if sp.LINKS["home"]:
        links += f'<a href="{E(sp.LINKS["home"])}">&larr; Home</a>'
    return (f'<footer class="foot"><div class="links">{links}</div><div>Built from commit <code>{E(h["rev"])}</code> ({E(sp.stamp(h["t"]))}). '
            f'{E(sp.LINKS["footer"] or sp.LOCAL_FOOTER)}</div></footer>')


def shell(c, here: str, title: str, body: str, active: str = "", stage: bool = False, extra: str = "") -> str:
    d = c.d
    brand = sp.BRAND
    m = d["measures"]
    bar = ""
    if not stage:
        faces = "".join(f'<a href="{sp.rel(h, here)}"{" aria-current=page" if k == active else ""}>{icon(k)}{l}</a>' for k, l, h in FACES)
        faces += (f'<a href="{sp.rel("code/index.html", here)}"{" aria-current=page" if active == "source" else ""}>{icon("source")}Source</a>'
                  f'<a href="{sp.rel("tours/index.html", here)}"{" aria-current=page" if active == "tours" else ""}>{icon("tours")}Tours</a>')
        bar = (f'<header class="bar"><a class="home-cube" href="{sp.rel("index.html", here)}" title="Back to the cube"><span class="mini"><i><b></b><b></b><b></b><b></b></i></span>'
               f'<span class="t"><b>{E(brand)}</b><span>{E(c.tag)}</span></span></a><nav class="faces" aria-label="Sections">{faces}</nav><span class="sp"></span>'
               f'<span class="ctr">{m["matched_functions"]:,} / {m["total_functions"]:,}<span>FUNCTIONS EXACT</span></span>{top_buttons(here)}{theme_btn()}</header>')
    tab = ""
    if not stage:
        tabs = [(k, l, h, k) for k, l, h in FACES] + [("source", "Source", "code/index.html", "source")]
        tab = ('<nav class="tabbar" aria-label="Sections">' + "".join(
            f'<a href="{sp.rel(h, here)}"{" aria-current=page" if a == active or (a == "source" and active == "tours") else ""}>{icon(k)}<span>{l}</span></a>' for k, l, h, a in tabs) + "</nav>")
    return f"""<!doctype html>
<html lang="en" data-theme="dark"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1,viewport-fit=cover">
<title>{E(title + " · " + brand)}</title><meta name="color-scheme" content="dark light">
<script>(function(){{var d=document.documentElement,t=(location.search.match(/[?&]theme=(dark|light)/)||[])[1]||null;if(!t){{try{{t=localStorage.getItem("dk-theme")}}catch(e){{}}}}d.setAttribute("data-theme",t==="light"?"light":"dark");d.className+=" js"}})();</script>
<link rel="stylesheet" href="{sp.rel('assets/v2.css', here)}"><link rel="icon" href="{sp.rel('assets/icon.svg', here)}">
{f"<style>{c.theme_css}</style>" if c.theme_css else ""}{extra}</head><body>
{bar}{body}{tab}
<script src="{sp.rel('assets/v2.js', here)}"></script></body></html>
"""


def page_head(kicker: str, title: str, lead: str = "", right: str = "") -> str:
    return (f'<div class="ph1"><div><div class="eb">{E(kicker)}</div><h1>{title}</h1>{f"<p>{lead}</p>" if lead else ""}</div>'
            f'{f"<span class=sp></span>{right}" if right else ""}</div>')


def inner(c, here: str, title: str, body: str, active: str, kicker: str, h1: str, lead: str = "", right: str = "", wide: bool = False) -> str:
    notice = f'<div class="notice"><b>Numbers may be a little old.</b> {E(c.d["stale"])}. Run <code>./dk build</code>, then the site rebuilds itself.</div>' if c.d.get("stale") else ""
    return shell(c, here, title, f'<main class="page">{page_head(kicker, h1, lead, right)}{notice}{body}</main>{foot(c, here)}', active)


# ---- the cube front door ---------------------------------------------------------------------------------------

def index_page(c) -> str:
    d, here = c.d, "index.html"
    m = d["measures"]
    tc = m["total_code"]
    matched, linked = sp.pct(m["matched_code"], tc), sp.pct(m["complete_code"], tc)
    r = d.get("route") or {}
    hist = d["history"]
    month, landed = "–", "no landings yet"
    if hist:
        last = hist[-1]
        month = time.strftime("%b %Y", time.localtime(last["t"]))
        day = sp.day(last["t"])
        before = [h for h in hist if sp.day(h["t"]) < day]
        base = before[-1]["matched_functions"] if before else 0
        landed = f"+{last['matched_functions'] - base:,} functions on {day}"
    open_n = r.get("functions", m["total_functions"] - m["matched_functions"])
    open_kb = sp.kb(r["bytes"]) if r.get("bytes") else sp.kb(max(0, tc - m["matched_code"]))
    names = ", ".join(g["name"] for g in c.groups[:4]) + ("…" if len(c.groups) > 4 else "")
    blurbs = [
        f"<b>{matched:.2f}%</b> of the code is byte-identical; <b>{linked:.2f}%</b> already links into a rebuilt game. The block wall shows all {m['total_units']:,} units.",
        "Each game system is a <b>memory card</b>; each source file is a save on it. Done on the left, open on the right.",
        "The <b>calendar</b>: what landed each day, the milestones, and progress over time.",
        f"<b>{open_n:,} functions</b> still differ, sorted by why: giant, near-shape, near-register… and who works on them.",
    ]
    fv = [(f"{matched:.2f}%", f"{m['complete_units']:,} of {m['total_units']:,} units linked"), (f"{len(c.groups)} cards", names),
          (month, landed), (f"{open_n:,} open", f"{open_kb} still differs")]
    face = "".join(
        f'<a class="face{" sel" if i == 0 else " back" if i in (2, 3) else ""}" data-f="{i}" data-label="{l}" data-blurb="{E(blurbs[i])}" href="{h}"><span class="sr">{l}: </span>{icon(k, "fi")}'
        f'<span class="fl">{l}</span><span class="fv">{E(fv[i][0])}</span><span class="fs">{E(fv[i][1])}</span></a>'
        for i, (k, l, h) in enumerate(FACES))
    sub = "".join(f'<a href="{sp.rel(h, here)}">{t}</a>' for h, t in
                  (("code/index.html", "Source"), ("tours/index.html", "Tours"), ("ideas.html", "Roadmap"), ("failures.html", "Lessons"),
                   ("future.html", "Next"), ("library/index.html", "Library")))
    eyebrow = E(str(d["opts"].get("eyebrow") or f"{d['game_id']} · matching decompilation"))
    title = E(str(c.theme.get("title") or sp.BRAND))
    body = f"""<div class="counter" aria-label="{m['matched_functions']:,} of {m['total_functions']:,} functions exact"><b>{m['matched_functions']:,} <small>/ {m['total_functions']:,}</small></b><span>functions exact</span></div>
<div class="stage" id="stage">
  <div class="stage-top">{top_buttons(here)}<span class="sp"></span>{theme_btn()}</div>
  <div style="display:grid;align-content:center;gap:6px">
    <div style="text-align:center"><div class="eb">{eyebrow}</div>
      <h1 style="font:800 clamp(1.6rem,4.5vw,2.4rem)/1.1 var(--sans);margin:4px 0 0">{title}</h1></div>
    <div class="scene" id="scene" aria-roledescription="carousel" aria-label="Sections">
      <div class="bob"><div class="cube" id="cube">{face}<div class="face cap top"></div><div class="face cap bot"></div></div></div>
      <div class="shadow"></div>
    </div>
    <p class="blurb" id="blurb" aria-live="polite">{blurbs[0]}</p>
    <div class="menu" id="menu" role="tablist"></div>
    <div class="sub">{sub}</div>
  </div>
  <div class="hint"><kbd>&larr;</kbd> <kbd>&rarr;</kbd> turn · <kbd>Enter</kbd> open · swipe on a phone</div>
  {foot(c, here)}
</div>"""
    return shell(c, here, "Select a section", body, stage=True)


# ---- progress ------------------------------------------------------------------------------------------------

def progress_page(c) -> str:
    d, here = c.d, "progress.html"
    m = d["measures"]
    tc, td_ = m["total_code"], m["total_data"]
    matched, linked, data = sp.pct(m["matched_code"], tc), sp.pct(m["complete_code"], tc), sp.pct(m["matched_data"], td_)
    fnp = sp.pct(m["matched_functions"], m["total_functions"])
    big = "".join(f'<div class="big"><span class="eb">{E(a)}</span><b>{b}</b>{blocks(p, 20)}<span class="cap">{E(cap)}</span></div>' for a, b, p, cap in (
        ("Code matched", f"{matched:.2f}<small>%</small>", matched, f"{sp.kb(m['matched_code'])} of {sp.kb(tc)}"),
        ("Code linked", f"{linked:.2f}<small>%</small>", linked, "in units that build the real game"),
        ("Functions exact", f"{m['matched_functions']:,}<small>/{m['total_functions']:,}</small>", fnp, f"{fnp:.1f}% of all functions"),
        ("Data matched", f"{data:.1f}<small>%</small>", data, f"{sp.kb(m['matched_data'])} of {sp.kb(td_)}")))
    cells = []
    for u in d["units"]:
        g = c.gof[u.name]
        p = unit_pct(u)
        cls = "l" if u.complete else "m" if p >= 90 else ""
        cells.append(f'<button style="--c:{g["color"]}" class="{cls}" data-n="{E(u.short)}" data-s="{E(g["name"])}" data-p="{p:.1f}" data-l="{int(u.complete)}" '
                     f'data-f="{len(u.functions)}" data-x="{u.exact_count}" data-k="{u.total_code / 1024:.1f}" data-h="{E(sp.rel("code/" + u.slug + ".html", here))}" '
                     f'aria-label="{E(u.short)}, {"linked" if u.complete else f"{p:.0f}%"}"></button>')
    leg = "".join(f'<button class="chip" data-g="{E(g["name"])}" aria-pressed="false" style="--c:{g["color"]}"><span class="sw"></span>{E(g["name"])}<b>{g["linked"]}/{g["n"]}</b></button>' for g in c.groups)
    split = "".join(
        f'<div class="r"><span><b>{E(x["id"])}</b> <span class="mut">{E(x.get("name", ""))}</span></span>{blocks(sp.pct(x["matched_code"], x["total_code"]), 24)}'
        f'<span class="num">{sp.pct(x["matched_code"], x["total_code"]):.2f}%</span></div>' for x in d["categories"])
    hint = E(d["opts"].get("categories_hint", ""))
    near = d["one_from_link"]
    rail_near = "".join(
        f'<a class="li" href="{E(sp.rel("code/" + x["slug"] + ".html", here))}{("#L" + str(x["line"])) if x["line"] else ""}"><span style="color:{c.gof[x["unit"].name]["color"]}">{icon(c.gof[x["unit"].name]["icon"])}</span>'
        f'<span><span class="nm">{E(x["short"])}</span><div class="s">{E(x["fn"])} · {x["pct"]:.2f}%{" · " + E(x["cls"]) if x["cls"] else ""}</div></span><span class="rt">{sp.kb(x["code"])}</span></a>'
        for x in near) or '<div class="empty">No unit is exactly one function from linking.</div>'
    rail_land = "".join(
        f'<div class="li"><span class="mono mut" style="font-size:.7rem">{E(x["rev"])}</span><span><span class="nm" style="font-weight:600;font-family:var(--sans)">{E(x["subject"][:140])}</span><div class="s">{E(sp.stamp(x["t"]))}</div></span><span></span></div>' for x in d["recent"])
    r = d.get("route") or {}
    crew = ""
    for k, v in sorted((r.get("workers") or {}).items(), key=lambda kv: -kv[1]["bytes"]):
        hue = sum(map(ord, k)) * 37 % 360
        crew += (f'<div class="li"><span class="av" style="--h:{hue}">{E(k[:1].upper())}</span><span><span class="nm">{E(k)}</span><div class="s">{E(sp.WORKER_WHY.get(k, ""))}</div></span>'
                 f'<span class="rt">{v["functions"]} fn · {sp.kb(v["bytes"])}</span></div>')
    crew = crew or '<div class="empty">No route data yet.</div>'
    open_n = r.get("functions", m["total_functions"] - m["matched_functions"])
    body = f"""<div class="big4">{big}</div>
<div class="prog"><section class="pnl wallwrap"><div class="h">Memory blocks · one per unit<span class="sp"></span><span style="text-transform:none;letter-spacing:0">{m['complete_units']:,} lit · {len(d['units']):,} total</span></div>
<div class="wall" id="wall" role="group" aria-label="{len(d['units'])} units">{''.join(cells)}</div>
<div class="legend chips" id="leg" style="margin-top:10px">{leg}</div>
<div class="legend"><span><i style="background:var(--ok)"></i>linked (lit)</span><span><i style="background:color-mix(in srgb,var(--ok) 40%,transparent)"></i>90% or more, not linked yet</span><span><i style="background:var(--blk-off)"></i>open</span><span class="mut">Tap a block for its unit · tap a system to highlight it</span></div>
<div class="pop" id="pop"></div>
<div class="h" style="margin-top:18px">The game code and the system libraries</div>
<div class="split">{split}</div><p class="mut" style="font-size:.78rem;margin:6px 0 0">{hint}</p></section>
<aside class="pnl" style="display:flex;flex-direction:column;min-width:0"><div class="tabs" role="tablist" data-rail><button role="tab" aria-selected="true" data-t="near">Almost done</button><button role="tab" aria-selected="false" data-t="land">Landings</button><button role="tab" aria-selected="false" data-t="crew">Crew</button></div>
<div class="rail" data-t="near"><div class="eb" style="padding:4px 4px 6px">{len(near)} units are one function from done</div>{rail_near}</div>
<div class="rail" data-t="land" hidden>{rail_land}</div><div class="rail" data-t="crew" hidden>{crew}</div>
<a class="btn" href="work.html" style="margin-top:10px;justify-content:center">All {open_n:,} open functions &rarr;</a></aside></div>"""
    return inner(c, here, "Progress", body, "progress", "Progress · rebuilt byte for byte", f"{m['complete_units']:,} of {m['total_units']:,} units link",
                 "Every block is one source file. Lit blocks are done end to end and link into a rebuilt game identical to the original.")


# ---- systems: memory cards ---------------------------------------------------------------------------------------

def systems_page(c) -> str:
    d, here = c.d, "systems.html"
    cards = "".join(
        f'<button class="card" style="--c:{g["color"]}" data-g="{E(g["name"])}" data-units="{g["n"]}" data-linked="{g["linked"]}" data-kb="{g["code"] / 1024:.1f}" data-open="{g["open"]}" '
        f'data-tour="{E(c.tour_title.get(g["name"], ""))}" data-tourhref="{E(sp.rel(c.tour_page.get(g["name"], ""), here)) if g["name"] in c.tour_page else ""}" aria-pressed="false">'
        f'{icon(g["icon"])}<b>{E(g["name"])}</b><span>{g["linked"]}/{g["n"]} · {int(g["pct"])}%</span></button>' for g in c.groups)

    def row(u, slot):
        g = c.gof[u.name]
        p = unit_pct(u)
        return (f'<a class="save" href="{E(sp.rel("code/" + u.slug + ".html", here))}" style="--c:{g["color"]}" data-g="{E(g["name"])}" data-slot="{slot}" data-k="{E(u.short.lower())}" hidden>'
                f'<span class="ico">{icon(g["icon"])}</span><span><span class="n">{E(u.short)}</span><span class="d"><span>{u.exact_count}/{len(u.functions)} functions</span><span>{u.total_code / 1024:.1f} KB</span></span></span>'
                f'<span class="r">{blocks(p, 10)}<b>{"linked" if u.complete else f"{p:.1f}%"}</b></span></a>')
    done = "".join(row(u, "a") for u in d["units"] if u.complete)
    opn = "".join(row(u, "b") for u in sorted((u for u in d["units"] if not u.complete), key=lambda u: -unit_pct(u)))
    body = f"""<div class="cards" id="cards" role="toolbar" aria-label="Memory cards">{cards}</div>
<div class="slots"><section class="slot"><header><span class="lbl">Slot A · Done</span><span class="sp"></span><span class="free" id="fa"></span></header><div>{done}<div class="empty" id="ea" hidden>No saves here yet.</div></div></section>
<section class="slot"><header><span class="lbl">Slot B · Open</span><span class="sp"></span><span class="free" id="fb"></span></header><div>{opn}<div class="empty" id="eb" hidden>Card complete: every unit links.</div></div></section></div>"""
    right = '<div style="min-width:min(320px,100%);flex:1;max-width:420px"><input class="inp" id="q" type="search" placeholder="Find a unit on this card"></div>'
    h = page_head("Systems · memory card manager", '<span id="title">Systems</span>', '<span id="sub"></span>', right)
    return shell(c, here, "Systems", f'<main class="page">{h}{body}</main>{foot(c, here)}', "systems")


# ---- work ------------------------------------------------------------------------------------------------------

def work_page(c) -> str:
    d, here = c.d, "work.html"
    r = d.get("route") or {}
    rows_in = r.get("rows") or []
    by_unit = {u.name: u for u in d["units"]}
    fnl = {(u.name, f.name): f for u in d["units"] for f in u.functions}
    classes = sorted((r.get("classes") or {}).items(), key=lambda kv: -kv[1]["bytes"])
    kcol = {}
    for i, (k, _) in enumerate(classes):
        kcol[k] = KIND_COLORS.get(k, PALETTE[i % len(PALETTE)])
    info = {k: [kcol[k], sp.CLASS_WHY.get(k, ""), v["functions"], round(v["bytes"] / 1024, 1)] for k, v in classes}
    tot = max(1, sum(v["bytes"] for _, v in classes))
    kbar = "".join(f'<i data-v="{E(k)}" title="{E(k)}: {v["bytes"] / 1024:.1f} KB" style="--c:{kcol[k]};flex:{v["bytes"] / tot:.4f}"></i>' for k, v in classes)

    def chip(g, v, n, col=""):
        sw = '<span class="sw"></span>' if col else ""
        sty = f' style="--c:{col}"' if col else ""
        return f'<button class="chip" data-g="{g}" data-v="{E(v)}" aria-pressed="false"{sty}>{sw}{E(v)}<b>{n}</b></button>'
    kinds = "".join(chip("kind", k, v["functions"], kcol[k]) for k, v in classes)
    who = "".join(chip("who", k, v["functions"]) for k, v in sorted((r.get("workers") or {}).items(), key=lambda kv: -kv[1]["bytes"]) if v["functions"])
    gcount: dict[str, int] = {}
    items = []
    for x in rows_in:
        u = by_unit.get(x.get("unit"))
        if not u:
            continue
        g = c.gof[u.name]
        gcount[g["name"]] = gcount.get(g["name"], 0) + 1
        f = fnl.get((u.name, x.get("function")))
        name = f.demangled if f else str(x.get("function"))
        line = f.line if f else None
        kind = x.get("class") or ""
        pc = float(x.get("fuzzy") or 0)
        size = int(x.get("size") or 0)
        unlock = int(len(u.open_functions) == 1)
        href = sp.rel(f"code/{u.slug}.html", here) + (f"#L{line}" if line else "")
        items.append(
            f'<a class="save" href="{E(href)}" style="--c:{g["color"]}" data-kind="{E(kind)}" data-who="{E(x.get("worker") or "")}" data-g="{E(g["name"])}" data-b="{size}" data-p="{pc:.2f}" data-u="{unlock}">'
            f'<span class="ico">{icon(g["icon"])}</span><span><span class="n">{E(name)}</span>{" <span class=\"bdg ok\">unlocks unit</span>" if unlock else ""}'
            f'<span class="d"><span>{E(u.short)}</span><span class="bdg" style="color:{kcol.get(kind, "var(--muted)")}">{E(kind)}</span><span>{E(x.get("worker") or "")}</span></span></span>'
            f'<span class="r">{blocks(pc, 10)}<b>{pc:.1f}% · {size / 1024:.1f} KB</b></span></a>')
    sysf = "".join(chip("sys", g["name"], gcount[g["name"]], g["color"]) for g in c.groups if gcount.get(g["name"]))
    n_open, open_b = r.get("functions", 0), r.get("bytes", 0)
    top = classes[0] if classes else None
    allx = (f'The biggest pile is <b>{E(top[0])}</b> ({top[1]["bytes"] / 1024:.1f} KB). {E(sp.CLASS_WHY.get(top[0], ""))}' if top else "No route data yet: run <code>./dk route</code>.")
    fr = d.get("frozen") or {}
    rel_ = d.get("released") or {}
    frozen = ""
    if fr or rel_:
        frozen = (f'<section class="pnl" style="margin-top:14px"><div class="h">Frozen and released</div><p class="mut" style="margin:0">{sum(fr.values())} open functions are frozen as test sets for the models '
                  f'({", ".join(f"{E(k)} {v}" for k, v in sorted(fr.items(), key=lambda kv: -kv[1])) or "none"}). {len(rel_)} functions have been released from the sets so far.</p></section>')
    sort = ('<label class="mut" style="font-size:.85rem">Sort <select class="sel" id="sort"><option value="kb">Biggest first</option><option value="pct">Closest first</option>'
            '<option value="unlock">Unlocks a unit</option></select></label>')
    body = f"""<section class="pnl filters"><div class="kindbar" id="kbar" aria-hidden="true">{kbar}</div>
<div class="chips"><span class="lbl">Kind</span>{kinds}</div><div class="chips"><span class="lbl">Worker</span>{who}</div><div class="chips"><span class="lbl">System</span>{sysf}</div></section>
<div class="explain" id="explain" data-all="{E(allx)}">{allx}</div>
<script type="application/json" id="kindinfo">{jdump(info)}</script>
<section class="slot"><header><span class="lbl" id="count">{len(items)} shown</span><span class="sp"></span><span class="free">match % = blocks</span></header><div id="rows">{''.join(items) or '<div class="empty">Nothing open (or no route data).</div>'}</div></section>{frozen}"""
    return inner(c, here, "Work", body, "work", "Work · from dk route", f"{n_open:,} functions to go",
                 f"{sp.kb(open_b)} of code still differs. Pick a kind of problem, a worker or a system to narrow the list.", sort)


# ---- timeline ---------------------------------------------------------------------------------------------------

def timeline_page(c) -> str:
    d, here = c.d, "timeline.html"
    hist = d["history"]
    m = d["measures"]
    data = {"totals": {"functions": m["total_functions"], "code": m["total_code"], "units": m["total_units"]},
            "points": [[h["t"], h["rev"], h["matched_functions"], h["complete_units"], h["complete_code"]] for h in hist],
            "milestones": [{"date": e["date"], "kind": e["kind"], "title": e["title"], "detail": e.get("detail", "").replace("`", "")} for e in d["events"]],
            "commits": [[k, n] for k, n in d["per_day"]], "kinds": EVENT_COLORS}
    noscript = "".join(f'<li><b>{E(e["date"])}</b> {E(e["title"])}</li>' for e in d["events"])
    body = f"""<div class="tl"><div style="display:grid;gap:14px;align-content:start;min-width:0">
<section class="pnl"><div class="cal-h"><button class="btn icon" id="prev" aria-label="Previous month">{icon("chevl")}</button><b id="mon"></b><button class="btn icon" id="next" aria-label="Next month">{icon("chevr")}</button>
<span style="flex:1"></span><span class="mut" style="font-size:.78rem" id="calkey"></span></div><div class="cal" id="cal"></div>
<noscript><p class="mut">The calendar needs JavaScript. Milestones:</p><ul>{noscript}</ul></noscript></section>
<section class="pnl"><div class="h">Progress over time · every landing, no smoothing<span class="sp"></span><span style="text-transform:none;letter-spacing:0"><span style="color:var(--accent)">&#9473;</span> functions exact <span style="color:var(--ok)">&#9473;</span> code linked</span></div>
<div class="chart" id="c1"><svg role="img" aria-label="Functions exact and code linked over time"></svg><div class="tip"></div></div>
<div class="chips" id="range" style="margin-top:10px"><button class="chip" data-d="0" aria-pressed="true">All</button><button class="chip" data-d="14" aria-pressed="false">Last 14 days</button><button class="chip" data-d="3" aria-pressed="false">Last 3 days</button></div></section>
<section class="pnl"><div class="h">Commits per day</div><div class="chart" id="c2"><svg role="img" aria-label="Commits per day"></svg><div class="tip"></div></div></section></div>
<aside class="pnl" style="align-self:start;position:sticky;top:76px;max-height:calc(100vh - 96px);display:flex;flex-direction:column"><div class="h">Milestones<span class="sp"></span><span id="msn" style="text-transform:none;letter-spacing:0"></span></div>
<div class="chips" id="mk" style="margin-bottom:10px"></div><div class="ms" id="ms" style="overflow:auto;min-height:0"></div></aside></div>
<script type="application/json" id="history">{jdump(data)}</script>"""
    right = ('<div class="chips" id="metric"><button class="chip" data-m="fn" aria-pressed="true">Functions exact</button>'
             '<button class="chip" data-m="lk" aria-pressed="false">Code linked</button></div>')
    return inner(c, here, "Timeline", body, "timeline", "Timeline · every landing from the floor history", "The calendar", '<span id="intro"></span>', right)


# ---- source: split view and unit pages ---------------------------------------------------------------------------

STATUS_BDG = {"exact": "ok", "near": "warn", "far": "bad", "unwritten": "bad", "frozen": "mut"}
STATUS_VAR = {"exact": "var(--ok)", "near": "var(--warn)", "far": "var(--bad)", "unwritten": "var(--bad)", "frozen": "var(--hi2)"}


def code_index(c) -> str:
    d, here = c.d, "code/index.html"
    rows = []
    for u in d["units"]:
        g = c.gof[u.name]
        p = unit_pct(u)
        keys = " ".join([u.short.lower(), (u.source or "").lower(), " ".join(k.lower() for k, _ in u.classes[:6])])
        st = "linked" if u.complete else u.status
        rows.append(
            f'<a class="save" href="{E(u.slug)}.html" style="--c:{g["color"]}" data-k="{E(keys)}" data-st="{st}" data-sys="{E(" ".join(u.systems) or g["name"])}" aria-current="false" title="{E(u.short)}">'
            f'<span class="ico">{icon(g["icon"])}</span><span><span class="n">{E(u.short.rsplit("/", 1)[-1])}</span><span class="d"><span>{E(g["name"])}</span><span>{u.exact_count}/{len(u.functions)} fn</span></span></span>'
            f'<span class="r">{blocks(p, 10)}<b>{"linked" if u.complete else f"{int(p)}%"}</b></span></a>')
    opts = '<option value="">All systems</option>' + "".join(f'<option value="{E(n)}">{E(n)}</option>' for n in d["system_names"] + [g["name"] for g in c.groups if g["name"] not in d["system_names"]])
    body = f"""<main class="page"><div class="src" id="src"><div class="list"><div class="q">
<input class="inp" id="q" type="search" placeholder="Find a unit, class or function (3+ letters searches functions)" autocomplete="off">
<div style="display:flex;gap:6px"><select class="sel" id="fs" style="flex:1" aria-label="System">{opts}</select>
<select class="sel" id="ft" aria-label="State"><option value="">Any state</option><option value="open">Open</option><option value="linked">Linked</option></select></div>
<div class="eb" id="ucount">{len(d['units'])} of {len(d['units'])} units</div></div>
<div class="fnhits" id="fnhits" hidden></div><div class="units" id="units">{''.join(rows)}</div></div>
<div class="det" id="det"><div class="empty">Pick a unit on the left to see its functions, source, sections and notes.<br><span class="mut">{E(d['opts'].get('headline', ''))}</span></div></div></div></main>{foot(c, here)}"""
    return shell(c, here, "Source", body, "source")


def functions_json(d: dict) -> str:
    return sp.functions_json(d)


def unit_det(c, u, text, header, mentions, tours) -> str:
    here = f"code/{u.slug}.html"
    d = c.d
    g = c.gof[u.name]
    st = u.status
    n, ex = len(u.functions), u.exact_count
    opens = u.open_functions
    near = sum(1 for f in opens if f.status == "near")
    unwritten = sum(1 for f in opens if f.status == "unwritten")
    frozen = sum(1 for f in opens if f.status == "frozen")
    p = unit_pct(u)
    classes = u.classes
    cls_txt = ", ".join(f"<code>{E(k)}</code>" for k, _ in classes[:8])
    what = [f"<p><b>What it is.</b> One source file of the game{' (' + E(', '.join(u.systems)) + ')' if u.systems else ''}, compiled on its own into "
            f"{n} function{'s' if n != 1 else ''} and {sp.kb(u.total_code)} of code"
            + (f", mostly for the class{'es' if len(classes) > 1 else ''} {cls_txt}." if classes else ".") + "</p>"]
    if st == "linked":
        what.append("<p><b>Where it stands.</b> Linked: every function and every byte of its data match, and the file is part of the rebuilt game.</p>")
    elif st == "data":
        what.append("<p><b>Where it stands.</b> This unit holds data only (no functions).</p>")
    else:
        parts = [f"{ex} of {n} functions are exact"]
        if opens:
            bits = [f"{near} near miss{'es' if near != 1 else ''}" if near else "", f"{unwritten} not written yet" if unwritten else "",
                    f"{frozen} frozen as a model test" if frozen else ""]
            far = len(opens) - near - unwritten - frozen
            if far:
                bits.append(f"{far} under 80%")
            parts.append(f"{len(opens)} open ({', '.join(b for b in bits if b)})")
        what.append(f"<p><b>Where it stands.</b> {'; '.join(parts)}. Code matched: {u.code_pct:.2f}%.</p>")
    if text:
        from .sitedata import header_comment
        hc = header_comment(text)
        if hc:
            what.append(f'<div class="mention"><div class="s">comment at the top of the file</div><div class="b">{E(hc)}</div></div>')
    if tours:
        what.append("<p><b>Explained in:</b> " + ", ".join(f'<a href="{sp.rel(h, here)}" style="color:var(--accent)">{E(t)}</a>' for t, h in tours) + "</p>")
    frows = []
    for f in u.functions:
        r = f.route or {}
        s = f.status
        block = ""
        if r:
            block = (f'{E(r.get("class") or "")} · {E(r.get("why") or "")}{(" · " + E(r["worker"])) if r.get("worker") else ""}{(" · set " + E(r["frozen"])) if r.get("frozen") else ""}')
        where = f'<span>line {f.line}</span>' if f.line else '<span title="defined in a header, by a macro, or made by the compiler">elsewhere</span>'
        tag = f'a class="save fnrow" href="#L{f.line}" data-line="{f.line}"' if f.line else 'div class="save fnrow"'
        close = "a" if f.line else "div"
        frows.append(
            f'<{tag} style="--c:{STATUS_VAR.get(s, "var(--muted)")}"><span class="ico">{icon("source")}</span><span><span class="n">{E(f.demangled)}{f"<small>{E(f.name)}</small>" if f.demangled != f.name else ""}</span>'
            f'<span class="d"><span class="bdg {STATUS_BDG.get(s, "mut")}">{E(s)}</span><span class="mono">{f.address:08X}</span><span>{f.size:,} B</span>{where}'
            f'{f"<span class=why>{block}</span>" if block else ""}</span></span><span class="r">{blocks(f.pct, 10)}<b>{f.pct:.2f}%</b></span></{close}>')
    secs = "".join(
        f'<div><b>{E(s["name"])}</b><span class="mut mono" style="font-size:.75rem">{int(s.get("size", 0) or 0):,} B</span>{blocks(float(s.get("fuzzy_match_percent", 0) or 0), 10)}'
        f'<span class="mono" style="font-size:.75rem">{float(s.get("fuzzy_match_percent", 0) or 0):.1f}%</span></div>' for s in u.sections)
    def note(m):
        tag = "a" if m.get("href") else "div"
        href = f' href="{E(sp.rel(m["href"], here))}"' if m.get("href") else ""
        return (f'<{tag} class="note"{href}><span class="f">{E(m["doc"])}{" &rsaquo; " + E(m["heading"]) if m["heading"] else ""}</span>'
                f'<p>{m.get("html") or sitemd.inline(m["text"])}</p></{tag}>')
    notes = "".join(note(m) for m in mentions)
    tour_notes = "".join(f'<a class="note" href="{E(sp.rel(h, here))}" style="border-left-color:var(--accent)"><span class="f" style="color:var(--accent)">Guided tour &rsaquo;</span><p>{E(t)}</p></a>' for t, h in tours)
    if text is not None:
        marks = {f.line: f.status for f in u.functions if f.line}
        src = (f'<p class="srcnote">{E(u.source or "")} · {text.count(chr(10)) + 1:,} lines · the bar and pill on a function\'s first line show its status</p>'
               f'<pre class="code" data-src="1" data-marks=\'{E(json.dumps(marks))}\'>{E(text, quote=False)}</pre>')
    else:
        src = '<p class="mut">No source file for this unit yet.</p>'
    if header:
        src += f'<details class="hdr"><summary>{E(header[0])} · its header</summary><pre class="code" data-src="1">{E(header[1], quote=False)}</pre></details>'
    tabs = [("functions", f"Functions {n}", True), ("source", "Source", True), ("sections", "Sections", True),
            ("notes", f"Notes {len(mentions)}", bool(mentions)), ("tours", f"Tours {len(tours)}", bool(tours))]
    tabs_html = "".join(f'<button role="tab" data-p="{k}" aria-selected="{str(k == "functions").lower()}">{E(l)}</button>' for k, l, show in tabs if show)
    bdg = '<span class="bdg ok">linked</span>' if st == "linked" else f'<span class="bdg warn">{E({"wip": "in progress", "exact": "exact, not linked", "data": "data only"}.get(st, st))}</span>'
    panes = [("functions", "".join(what) + f'<div class="slot" style="margin-top:12px">{"".join(frows) or "<div class=empty>No functions.</div>"}</div>'),
             ("source", src), ("sections", f'<div class="secs">{secs or "<span class=mut>none</span>"}</div>')]
    if mentions:
        panes.append(("notes", notes))
    if tours:
        panes.append(("tours", tour_notes))
    pane_html = "".join(f'<div class="pane" data-p="{k}"{"" if k == "functions" else " hidden"}>{v}</div>' for k, v in panes)
    return f"""<div class="det"><div class="det-h"><a class="btn standalone" href="index.html" style="justify-self:start">&larr; Units</a>
<span class="eb" style="color:{g["color"]}">{E(g["name"])} · {u.total_code / 1024:.1f} KB code · {E(d["opts"].get("compiler", "")) or "compiled on its own"}</span>
<h1>{E(u.short)}</h1><div class="meta">{bdg}<span><b class="mono">{ex}</b> of {n} functions exact</span><span>{len(opens)} open</span><span>code matched {u.code_pct:.2f}%</span></div>
{blocks(p, 20, "lg")}<div class="dtabs" role="tablist" data-first="functions">{tabs_html}</div></div><div class="det-b">{pane_html}</div></div>"""


def unit_page(c, u, text, header, mentions, tours) -> str:
    here = f"code/{u.slug}.html"
    body = f'<main class="page"><div class="src single">{unit_det(c, u, text, header, mentions, tours)}</div></main>{foot(c, here)}'
    return shell(c, here, u.short, body, "source")


# ---- docs, tours, library ----------------------------------------------------------------------------------------

def toc_html(toc: list) -> str:
    items = "".join(f'<a href="#{E(i)}">{E(t)}</a>' for lv, i, t in toc if lv in (2, 3))
    return f'<nav class="toc" id="toc"><span class="eb" style="padding:0 10px 6px">On this page</span>{items}</nav>' if items else ""


def source_line(source: str) -> str:
    return f'<p class="mut" style="font-size:.8rem">Source: <code>{E(source)}</code></p>' if source else ""


def doc_page(c, here: str, title: str, kicker: str, md_html: str, toc: list, active: str, lead: str = "", source: str = "", pre: str = "", wide: bool = False) -> str:
    tc = toc_html(toc)
    btn = '<button class="chip tocbtn" style="margin-bottom:10px">On this page</button>' if tc else ""
    body = f'{pre}{btn}<div class="docgrid{"" if tc else " notoc"}">{tc}<article class="prose">{md_html}{source_line(source)}</article></div>'
    return inner(c, here, title, body, active, kicker, E(title), lead)


def card_page(c, here: str, title: str, kicker: str, text: str, link, active: str, source: str = "") -> str:
    parts = re.split(r"(?m)^(?=## )", text)
    intro, _ = sitemd.render(re.sub(r"(?m)^#\s+.*$", "", parts[0]).strip(), link)
    cards = "".join(f'<section class="pnl prose">{sitemd.render(p, link)[0]}</section>' for p in parts[1:])
    body = f'<div class="prose" style="max-width:90ch">{intro}</div><div class="cardsgrid">{cards}</div>{source_line(source)}'
    return inner(c, here, title, body, active, kicker, E(title))


def ranked_page(c, here: str, title: str, kicker: str, text: str, link, active: str, source: str = "") -> str:
    h, toc = sitemd.render(re.sub(r"(?m)^#\s+.*$", "", text, count=1), link)
    h = h.replace("<ol>", '<ol class="rank">', 1)
    return inner(c, here, title, f'<div class="docgrid notoc" style="justify-content:start"><article class="prose">{h}{source_line(source)}</article></div>', active, kicker, E(title))


def tours_index(c, tours: list[dict]) -> str:
    here = "tours/index.html"
    cards = "".join(f'<a class="pnl tourcard" href="{E(t["slug"])}.html"><svg viewBox="0 0 48 48" fill="none" aria-hidden="true">{sp.TOUR_ICONS.get(t["slug"], sp.TOUR_ICONS["world"])}</svg>'
                    f'<h3>{E(t["title"])}</h3><p>{sitemd.inline(t["blurb"])}</p></a>' for t in tours)
    body = f'<div class="tourcards">{cards or "<p>No tours written yet.</p>"}</div>'
    return inner(c, here, "Guided tours", body, "tours", "Guided tours", "How the game works, part by part",
                 "Plain-English walks through the systems that matter for exploring the maps on foot and for building a new engine, with links into the real source.")


def tour_page(c, here: str, t: dict, md_html: str, toc: list, mine: list[str], source: str) -> str:
    chips = "".join(f'<a class="chip" href="{E(x["slug"])}.html"{" aria-pressed=true" if x["slug"] == t["slug"] else ""}>{E(x["title"].split(":")[0][:28])}</a>' for x in c.tours)
    chips = f'<div class="chips" style="margin-bottom:14px" aria-label="Tours">{chips}<button class="chip tocbtn" style="margin-left:auto">On this page</button></div>'
    groups = [g for g in c.groups if g["name"] in mine]
    hero = ""
    side = ""
    if groups:
        us = [u for g in groups for u in g["units"]]
        code = sum(u.total_code for u in us)
        got = sum((u.total_code if u.complete else u.total_code * u.code_pct / 100) for u in us)
        pc = sp.pct(got, code) if code else 100.0
        lk = sum(1 for u in us if u.complete)
        opn = sum(len(u.open_functions) for u in us)
        hero = (f'<div class="tourhero"><span class="eb">Guided tour · {E(", ".join(g["name"] for g in groups))} · {len(us)} units</span><h1>{E(t["title"])}</h1>'
                f'<div style="display:flex;gap:16px;flex-wrap:wrap;align-items:center"><span style="font:700 2rem var(--mono);color:var(--accent)">{pc:.1f}%</span>{blocks(pc, 20, "lg")}'
                f'<span class="mut" style="font-size:.85rem">exact · {lk} of {len(us)} units linked<br>{opn} functions open · {sp.kb(code)} of code · updated on every build</span></div></div>')
        order = sorted(us, key=lambda u: (u.complete, -u.total_code))
        rows = "".join(
            f'<a class="save" href="{E(sp.rel("code/" + u.slug + ".html", here))}" style="--c:{c.gof[u.name]["color"]}"><span class="ico">{icon(c.gof[u.name]["icon"])}</span><span><span class="n">{E(u.short.rsplit("/", 1)[-1])}</span></span>'
            f'<span class="r">{blocks(unit_pct(u), 5)}<b>{"linked" if u.complete else f"{int(unit_pct(u))}%"}</b></span></a>' for u in order[:16])
        side = f'<aside class="side-units"><div class="eb" style="margin-bottom:8px">Units in this tour · live</div>{rows}</aside>'
    else:
        hero = f'<div class="tourhero"><span class="eb">Guided tour</span><h1>{E(t["title"])}</h1></div>'
    nav = toc_html(toc) or "<div></div>"
    body = (f'{chips}<div class="tour">{nav}<article class="prose">{hero}{md_html}{source_line(source)}</article>{side}</div>')
    return shell(c, here, t["title"], f'<main class="page">{body}</main>{foot(c, here)}', "tours")


def library_index(c, sections, experiments) -> str:
    here = "library/index.html"
    out = []
    for name, docs in sections:
        rows = "".join(f'<tr><td><a href="{E(x["page"].split("/", 1)[1])}" style="color:var(--hi2)">{E(x["title"])}</a></td><td class="mono mut" style="font-size:.78rem">{E(x["label"])}</td></tr>' for x in docs)
        out.append(f'<section class="pnl" style="margin-bottom:14px"><div class="h">{E(name)}</div><div class="tablewrap"><table><tbody>{rows}</tbody></table></div></section>')
    if experiments:
        rows = "".join(
            f"<tr><td class=mono><b>{E(x['id'])}</b></td><td>{E(x['title'])}</td><td>{' '.join(f'<a href={chr(34)}{E(p.split(chr(47), 1)[1])}{chr(34)} style={chr(34)}color:var(--hi2){chr(34)}>{E(k)}</a>' for k, p in x['pages'])}</td></tr>"
            for x in experiments)
        out.append(f'<section class="pnl"><div class="h">Council experiments<span class="sp"></span><span style="text-transform:none;letter-spacing:0">each test was pre-registered, then run</span></div>'
                   f'<div class="tablewrap"><table><thead><tr><th>Test</th><th>Title</th><th>Files</th></tr></thead><tbody>{rows}</tbody></table></div></section>')
    return inner(c, here, "Library", "".join(out), "library", "Library", "Every doc, note and experiment",
                 "The project's own writing, rendered. The source of truth stays in the repo and beside it.")


# ---- the whole site ------------------------------------------------------------------------------------------------

def render_site(c, write) -> None:
    """Write every default-layout page. `c` carries the gathered data and the rendered content (see site.build)."""
    d = c.d
    write("index.html", index_page(c))
    write("progress.html", progress_page(c))
    write("systems.html", systems_page(c))
    write("work.html", work_page(c))
    write("timeline.html", timeline_page(c))
    write("code/index.html", code_index(c))
    write("code/functions.json", functions_json(d))
    for u in d["units"]:
        x = c.unit_extra[u.name]
        write(f"code/{u.slug}.html", unit_page(c, u, x["text"], x["header"], x["mentions"], x["tours"]))
    write("tours/index.html", tours_index(c, c.tours))
    for t in c.tours:
        here = f"tours/{t['slug']}.html"
        h, toc = sitemd.render(re.sub(r"(?m)^#\s+.*$", "", t["text"], count=1), c.linker.for_doc(t["path"], here))
        mine = [n for n, slug in c.systems_tour.items() if slug == t["slug"]]
        write(here, tour_page(c, here, t, h, toc, mine, c.relpath(t["path"])))
    meta = {"ideas": ("Ideas and roadmap", "Where this is going", "ideas.html"),
            "failures": ("What didn't work", "Failures and lessons", "failures.html"),
            "future": ("What we could do next", "Next steps, ranked", "future.html")}
    for stem, (title, kicker, here) in meta.items():
        if stem not in c.story:
            write(here, doc_page(c, here, title, kicker, f"<p>No <code>{stem}.md</code> in the content folder yet.</p>", [], here))
            continue
        p, text = c.story[stem]
        link = c.linker.for_doc(p, here)
        heading = sitemd.first_heading(text) or title
        srcrel = c.relpath(p)
        if stem == "failures":
            write(here, card_page(c, here, heading, kicker, text, link, here, srcrel))
        elif stem == "future":
            write(here, ranked_page(c, here, heading, kicker, text, link, here, srcrel))
        else:
            h, toc = sitemd.render(re.sub(r"(?m)^#\s+.*$", "", text, count=1), link)
            write(here, doc_page(c, here, heading, kicker, h, toc, here, source=srcrel))
    write("library/index.html", library_index(c, c.lib_sections, c.experiments))
    for p, page_ in c.pages.items():
        if not page_.startswith("library/"):
            continue
        text = c.docs_text[p]
        h, toc = sitemd.render(re.sub(r"(?m)^#\s+.*$", "", text, count=1), c.linker.for_doc(p, page_))
        write(page_, doc_page(c, page_, sitemd.first_heading(text) or p.stem, "Library", h, toc, "library/index.html", source=c.label(p)))
