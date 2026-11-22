// dk site, default layout: theme, cube, block wall, memory cards, work filters, calendar timeline, source split view,
// unit tabs, C/C++ highlighting. No libraries. Pages are fully rendered on the server; this script only adds interaction,
// each part guarded by the element it drives.
(function () {
  "use strict";
  var root = document.documentElement, $ = function (s, r) { return (r || document).querySelector(s); };
  var $$ = function (s, r) { return Array.prototype.slice.call((r || document).querySelectorAll(s)); };
  function store(k, v) { try { if (v === undefined) return localStorage.getItem(k); localStorage.setItem(k, v); } catch (e) { return null; } }
  function sstore(k, v) { try { if (v === undefined) return sessionStorage.getItem(k); sessionStorage.setItem(k, v); } catch (e) { return null; } }
  function esc(s) { return String(s).replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;").replace(/"/g, "&quot;"); }
  function fmt(n) { return Number(n).toLocaleString("en-US"); }
  function jsonOf(id) { var e = document.getElementById(id); if (!e) return null; try { return JSON.parse(e.textContent); } catch (x) { return null; } }
  function blocks(pct, n, cls) {
    n = n || 10;
    var on = Math.floor(pct / 100 * n + 1e-9), mid = pct < 100 && pct / 100 * n - on >= .5, h = "";
    for (var i = 0; i < n; i++) h += '<i class="' + (i < on ? "on" : i === on && mid ? "mid" : "") + '"></i>';
    return '<span class="blocks ' + (cls || "") + '" role="img" aria-label="' + Math.floor(pct) + '%">' + h + "</span>";
  }

  // ---- theme: dark by default, light only when chosen ----
  $$(".themebtn").forEach(function (b) {
    b.addEventListener("click", function () {
      var next = root.getAttribute("data-theme") === "light" ? "dark" : "light";
      root.setAttribute("data-theme", next); store("dk-theme", next);
    });
  });

  // ---- C/C++ highlighting (a tiny tokenizer) ----
  var KW = "alignas alignof asm auto break case catch class const const_cast constexpr continue default delete do dynamic_cast else enum explicit extern false for friend goto if inline mutable namespace new nullptr operator private protected public register reinterpret_cast return sizeof static static_cast struct switch template this throw true try typedef typename union using virtual volatile while __attribute__ __declspec";
  var TY = "void bool char short int long float double signed unsigned size_t u8 u16 u32 u64 s8 s16 s32 s64 f32 f64 BOOL";
  var kw = {}, ty = {};
  KW.split(" ").forEach(function (w) { kw[w] = 1; });
  TY.split(" ").forEach(function (w) { ty[w] = 1; });
  var TOK = /(\/\*[\s\S]*?\*\/|\/\/[^\n]*)|("(?:\\.|[^"\\\n])*"|'(?:\\.|[^'\\\n])*')|(^[ \t]*#[^\n]*)|(\b0[xX][0-9a-fA-F]+[uUlL]*\b|\b\d+\.?\d*(?:[eE][-+]?\d+)?[fFuUlL]*\b)|([A-Za-z_]\w*)(?=\s*\()|([A-Za-z_]\w*)/gm;
  function highlight(text) {
    var out = [], last = 0, m;
    TOK.lastIndex = 0;
    while ((m = TOK.exec(text))) {
      out.push([null, text.slice(last, m.index)]);
      var cls = null, s = m[0];
      if (m[1]) cls = "c"; else if (m[2]) cls = "s"; else if (m[3]) cls = "pre"; else if (m[4]) cls = "n";
      else if (m[5]) cls = kw[s] ? "k" : ty[s] ? "t" : "f";
      else if (m[6]) cls = kw[s] ? "k" : (ty[s] || /^[A-Z][a-z]\w*[a-z]\w*$/.test(s) && s.length > 3) ? "t" : null;
      out.push([cls, s]);
      last = TOK.lastIndex;
    }
    out.push([null, text.slice(last)]);
    var lines = [""];
    out.forEach(function (p) {
      p[1].split("\n").forEach(function (piece, i) {
        if (i > 0) lines.push("");
        if (!piece) return;
        lines[lines.length - 1] += p[0] ? '<span class="tk-' + p[0] + '">' + esc(piece) + "</span>" : esc(piece);
      });
    });
    return lines;
  }
  function initCode(scope) {
    $$("pre.code[data-src]", scope).forEach(function (pre) {
      if (pre.getAttribute("data-done")) return;
      pre.setAttribute("data-done", "1");
      var text = pre.textContent, marks = {};
      try { marks = JSON.parse(pre.getAttribute("data-marks") || "{}"); } catch (e) {}
      var lines = highlight(text), html = [];
      for (var i = 0; i < lines.length; i++) {
        var mk = marks[i + 1];
        html.push('<div class="ln' + (mk ? " fstart st-" + mk : "") + '" id="L' + (i + 1) + '"><span>' + (i + 1) + '</span><span' + (mk ? ' data-st="' + mk + '"' : "") + ">" + (lines[i] || " ") + "</span></div>");
      }
      pre.outerHTML = '<div class="code">' + html.join("") + "</div>";
    });
  }
  function initUnit(scope) {
    var tabs = $(".dtabs", scope);
    if (!tabs || tabs.getAttribute("data-done")) return;
    tabs.setAttribute("data-done", "1");
    function show(name) {
      $$("button", tabs).forEach(function (b) { b.setAttribute("aria-selected", b.getAttribute("data-p") === name); });
      $$(".pane", scope).forEach(function (p) { p.hidden = p.getAttribute("data-p") !== name; });
      if (name === "source") initCode(scope);
    }
    tabs.addEventListener("click", function (e) { var b = e.target.closest("button"); if (b) show(b.getAttribute("data-p")); });
    function line() {
      var m = /^#L(\d+)$/.exec(location.hash);
      if (!m) return false;
      show("source");
      var el = document.getElementById("L" + m[1]);
      $$(".ln.hit").forEach(function (x) { x.classList.remove("hit"); });
      if (el) { el.classList.add("hit"); el.scrollIntoView({ block: "center" }); }
      return true;
    }
    scope.addEventListener("click", function (e) {
      var a = e.target.closest("a[data-line]");
      if (!a) return;
      e.preventDefault();
      show("source");
      var el = document.getElementById("L" + a.getAttribute("data-line"));
      $$(".ln.hit").forEach(function (x) { x.classList.remove("hit"); });
      if (el) { el.classList.add("hit"); el.scrollIntoView({ block: "center" }); }
    });
    window.addEventListener("hashchange", line);
    if (!line()) show(tabs.getAttribute("data-first") || "functions");
  }
  if ($(".det")) initUnit(document);

  // ---- the cube ----
  var cube = $("#cube");
  if (cube) {
    var faces = $$(".face[data-f]", cube), menu = $("#menu"), n = faces.length;
    var i = 0; try { i = +(sstore("dk-face") || 0) % n; } catch (e) {}
    var turns = i;
    menu.innerHTML = faces.map(function (f, j) { return '<button role="tab" data-i="' + j + '">' + esc(f.getAttribute("data-label")) + "</button>"; }).join("");
    var go = function (k, dir) {
      var target = ((k % n) + n) % n, d = target - i;
      if (dir) d = dir; else if (d > n / 2) d -= n; else if (d < -n / 2) d += n;
      turns += d; i = target;
      cube.style.setProperty("--ry", (-90 * turns) + "deg");
      faces.forEach(function (f, j) {
        f.classList.toggle("sel", j === i);
        f.classList.toggle("back", j === (i + 2) % 4 || j === (i + 3) % 4);
        f.tabIndex = j === i ? 0 : -1; f.setAttribute("aria-hidden", j !== i);
      });
      $$("button", menu).forEach(function (b, j) { b.setAttribute("aria-current", j === i); });
      $("#blurb").innerHTML = faces[i].getAttribute("data-blurb");
      sstore("dk-face", i);
    };
    go(i);
    requestAnimationFrame(function () { requestAnimationFrame(function () { $("#stage").classList.add("ready"); }); });
    menu.addEventListener("click", function (e) {
      var b = e.target.closest("button"); if (!b) return;
      +b.getAttribute("data-i") === i ? location.href = faces[i].href : go(+b.getAttribute("data-i"));
    });
    addEventListener("keydown", function (e) {
      if (e.key === "ArrowRight") go(i + 1, 1); else if (e.key === "ArrowLeft") go(i - 1, -1);
      else if (e.key === "Enter" && document.activeElement === document.body) location.href = faces[i].href;
    });
    faces.forEach(function (f, j) { f.addEventListener("click", function (e) { if (j !== i) { e.preventDefault(); go(j); } }); });
    var x0 = null, sc = $("#scene"), swiped = false;
    sc.addEventListener("pointerdown", function (e) { x0 = e.clientX; });
    sc.addEventListener("pointerup", function (e) {
      if (x0 === null) return;
      var dx = e.clientX - x0; x0 = null;
      if (Math.abs(dx) > 40) { swiped = true; setTimeout(function () { swiped = false; }, 60); go(dx < 0 ? i + 1 : i - 1, dx < 0 ? 1 : -1); }
    });
    sc.addEventListener("click", function (e) { if (swiped) e.preventDefault(); }, true);
    // boot: first visit only, under a second, skipped with reduced motion
    try {
      if (!/still/.test(location.search) && !store("dk-booted") && !matchMedia("(prefers-reduced-motion: reduce)").matches) {
        var st = $("#stage"); st.classList.add("boot"); setTimeout(function () { st.classList.remove("boot"); }, 950);
      }
      store("dk-booted", "1");
    } catch (e) {}
  }

  // ---- the hub: one cube per game ----
  var games = $$(".game");
  if (games.length && $("#games")) {
    var gi = 0;
    var sel = function (k) { gi = (k + games.length) % games.length; games.forEach(function (g, j) { g.classList.toggle("sel", j === gi); }); games[gi].focus({ preventScroll: true }); };
    games.forEach(function (g, j) { g.addEventListener("mouseenter", function () { gi = j; games.forEach(function (d, k) { d.classList.toggle("sel", k === j); }); }); });
    addEventListener("keydown", function (e) { if (e.key === "ArrowRight") sel(gi + 1); if (e.key === "ArrowLeft") sel(gi - 1); });
    var now = Date.now() / 1000;
    $$("[data-t]").forEach(function (el) {
      var t = Number(el.getAttribute("data-t")); if (!t) return;
      var s = now - t; if (!(s > 0)) return;
      el.textContent = s < 3600 ? Math.max(1, Math.round(s / 60)) + " min ago" : s < 172800 ? Math.round(s / 3600) + " h ago" : Math.round(s / 86400) + " days ago";
    });
  }

  // ---- progress: the block wall ----
  var wall = $("#wall");
  if (wall) {
    var pop = $("#pop"), panel = wall.parentElement;
    wall.addEventListener("click", function (e) {
      var b = e.target.closest("button"); if (!b) return;
      var r = b.getBoundingClientRect(), p = panel.getBoundingClientRect(), linked = b.getAttribute("data-l") === "1", pc = +b.getAttribute("data-p");
      pop.innerHTML = '<div class="eb" style="color:' + b.style.getPropertyValue("--c") + '">' + esc(b.getAttribute("data-s")) + '</div><div class="n">' + esc(b.getAttribute("data-n")) +
        '</div><div style="margin:6px 0">' + blocks(pc, 10) + ' <b class="mono">' + (linked ? "linked" : pc.toFixed(1) + "%") + '</b></div><div class="mut" style="font-size:.78rem">' +
        b.getAttribute("data-x") + " of " + b.getAttribute("data-f") + " functions exact · " + b.getAttribute("data-k") + ' KB</div><a class="btn" style="margin-top:8px" href="' + esc(b.getAttribute("data-h")) + '">Open source →</a>';
      pop.style.left = Math.max(0, Math.min(r.left - p.left, p.width - 240)) + "px";
      pop.style.top = (r.bottom - p.top + 6) + "px";
      pop.classList.add("open");
    });
    document.addEventListener("click", function (e) { if (!e.target.closest("#wall,#pop")) pop.classList.remove("open"); });
    addEventListener("keydown", function (e) { if (e.key === "Escape") pop.classList.remove("open"); });
    var hi = null, leg = $("#leg");
    if (leg) leg.addEventListener("click", function (e) {
      var b = e.target.closest(".chip"); if (!b) return;
      hi = hi === b.getAttribute("data-g") ? null : b.getAttribute("data-g");
      $$(".chip", leg).forEach(function (c) { c.setAttribute("aria-pressed", c.getAttribute("data-g") === hi); });
      wall.classList.toggle("dim", !!hi);
      $$("button", wall).forEach(function (w) { w.classList.toggle("hit", !!hi && w.getAttribute("data-s") === hi); });
    });
  }
  var tabs = $(".tabs[data-rail]");
  if (tabs) tabs.addEventListener("click", function (e) {
    var b = e.target.closest("button"); if (!b) return;
    $$("button", tabs).forEach(function (x) { x.setAttribute("aria-selected", x === b); });
    $$(".rail").forEach(function (p) { p.hidden = p.getAttribute("data-t") !== b.getAttribute("data-t"); });
  });

  // ---- systems: memory cards ----
  var cards = $("#cards");
  if (cards) {
    var cur = 0, byName = {};
    var cs = $$(".card", cards);
    cs.forEach(function (c, j) { byName[c.getAttribute("data-g")] = j; });
    var want = new URLSearchParams(location.search).get("card") || decodeURIComponent((location.hash || "").slice(1));
    if (want in byName) cur = byName[want];
    var render = function () {
      var c = cs[cur], g = c.getAttribute("data-g"), q = $("#q").value.trim().toLowerCase();
      cs.forEach(function (x) { x.setAttribute("aria-pressed", x === c); });
      $("#title").textContent = g.charAt(0).toUpperCase() + g.slice(1);
      var tour = c.getAttribute("data-tour");
      $("#sub").innerHTML = esc(c.getAttribute("data-units")) + " units · " + esc(c.getAttribute("data-kb")) + " KB of code · " + esc(c.getAttribute("data-open")) + " functions open" +
        (tour ? ' · <a href="' + esc(c.getAttribute("data-tourhref")) + '" style="color:var(--accent)">▶ Guided tour: ' + esc(tour) + "</a>" : "");
      var shown = { a: 0, b: 0 };
      $$(".save[data-g]").forEach(function (r) {
        var ok = r.getAttribute("data-g") === g && (!q || r.getAttribute("data-k").indexOf(q) >= 0);
        r.hidden = !ok; if (ok) shown[r.getAttribute("data-slot")]++;
      });
      $("#fa").innerHTML = "<b>" + c.getAttribute("data-linked") + "</b> blocks used";
      $("#fb").innerHTML = "<b>" + (c.getAttribute("data-units") - c.getAttribute("data-linked")) + "</b> blocks to fill";
      $("#ea").hidden = shown.a > 0; $("#eb").hidden = shown.b > 0;
    };
    cards.addEventListener("click", function (e) { var b = e.target.closest(".card"); if (!b) return; cur = cs.indexOf(b); render(); });
    $("#q").addEventListener("input", render);
    render();
  }

  // ---- work: filter chips, sort ----
  var rows = $("#rows");
  if (rows) {
    var st = { kind: null, who: null, sys: null }, info = jsonOf("kindinfo") || {};
    var rs = $$(".save", rows), box = $(".filters");
    var attr = { kind: "data-kind", who: "data-who", sys: "data-g" };
    var render2 = function () {
      $$(".chip", box).forEach(function (b) { b.setAttribute("aria-pressed", st[b.getAttribute("data-g")] === b.getAttribute("data-v")); });
      $$("#kbar i").forEach(function (b) { b.classList.toggle("dim", !!st.kind && b.getAttribute("data-v") !== st.kind); });
      var k = info[st.kind], ex = $("#explain");
      ex.style.setProperty("--c", k ? k[0] : "var(--hi2)");
      ex.innerHTML = k ? '<span class="k">' + esc(st.kind) + "</span><span>" + esc(k[1]) + '<br><span class="mut mono" style="font-size:.75rem">' + k[2] + " functions · " + k[3] + " KB</span></span>"
        : ex.getAttribute("data-all");
      var sort = $("#sort").value, shown = rs.filter(function (r) {
        var ok = true;
        Object.keys(st).forEach(function (g) { if (st[g] && r.getAttribute(attr[g]) !== st[g]) ok = false; });
        r.hidden = !ok; return ok;
      });
      shown.sort(function (a, b) {
        if (sort === "pct") return b.getAttribute("data-p") - a.getAttribute("data-p");
        if (sort === "unlock") return (b.getAttribute("data-u") - a.getAttribute("data-u")) || (b.getAttribute("data-b") - a.getAttribute("data-b"));
        return b.getAttribute("data-b") - a.getAttribute("data-b");
      }).forEach(function (r) { rows.appendChild(r); });
      $("#count").textContent = shown.length + " shown";
    };
    var toggle = function (g, v) { st[g] = st[g] === v ? null : v; render2(); };
    box.addEventListener("click", function (e) { var b = e.target.closest(".chip"); if (b) toggle(b.getAttribute("data-g"), b.getAttribute("data-v")); });
    $("#kbar").addEventListener("click", function (e) { var b = e.target.closest("i"); if (b) toggle("kind", b.getAttribute("data-v")); });
    $("#sort").addEventListener("change", render2);
    render2();
  }

  // ---- timeline: calendar, step chart, commits per day, milestones ----
  var H = jsonOf("history");
  if (H && $("#cal")) {
    var KC = H.kinds, T = H.totals, MS = H.milestones.slice().sort(function (a, b) { return a.date < b.date ? 1 : -1; });
    MS.forEach(function (m) { m.key = m.date.slice(0, 10); });
    var P = H.points.map(function (p) { return { t: p[0] * 1000, rev: p[1], fn: p[2], units: p[3], fp: T.functions ? p[2] / T.functions * 100 : 0, lp: T.code ? p[4] / T.code * 100 : 0 }; });
    var dkey = function (ms) { var d = new Date(ms); return d.getFullYear() + "-" + ("0" + (d.getMonth() + 1)).slice(-2) + "-" + ("0" + d.getDate()).slice(-2); };
    var metric = "fn", TODAY = dkey(Date.now());
    if (P.length) {
      var last = P[P.length - 1], lastOn = {};
      P.forEach(function (p) { lastOn[dkey(p.t)] = p; });
      var days = Object.keys(lastOn).sort(), GAIN = {};
      days.forEach(function (k, j) {
        var prev = j ? lastOn[days[j - 1]] : { fp: 0, lp: 0, fn: 0, units: 0 }, c = lastOn[k];
        GAIN[k] = { fp: c.fp - prev.fp, lp: c.lp - prev.lp, fn: c.fn - prev.fn, units: c.units - prev.units, n: P.filter(function (p) { return dkey(p.t) === k; }).length };
      });
      GAIN[days[0]].first = true;
      var ym = [new Date(last.t).getFullYear(), new Date(last.t).getMonth()], first0 = new Date(P[0].t);
      $("#intro").textContent = fmt(P.length) + " landings since " + first0.toLocaleDateString("en-US", { month: "short", day: "numeric" }) + ". Flat stretches are real: the line only moves when a landing raises the floor.";
      var cal = function () {
        var y = ym[0], m = ym[1], first = new Date(y, m, 1), nd = new Date(y, m + 1, 0).getDate(), lead = (first.getDay() + 6) % 7;
        $("#mon").textContent = first.toLocaleString("en-US", { month: "long", year: "numeric" });
        $("#calkey").textContent = metric === "fn" ? "green = functions exact gained that day" : "green = code linked gained that day";
        var max = Math.max.apply(null, Object.keys(GAIN).filter(function (k) { return !GAIN[k].first; }).map(function (k) { return metric === "fn" ? GAIN[k].fp : GAIN[k].lp; }).concat([1e-9]));
        var h = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"].map(function (d) { return '<div class="dow">' + d + "</div>"; }).join("");
        for (var k = 0; k < lead; k++) h += '<div class="day out"></div>';
        for (var d = 1; d <= nd; d++) {
          var key = y + "-" + ("0" + (m + 1)).slice(-2) + "-" + ("0" + d).slice(-2), g = GAIN[key], evs = MS.filter(function (e) { return e.key === key; });
          var v = g ? (metric === "fn" ? g.fp : g.lp) : 0, heat = g && !g.first ? Math.sqrt(Math.max(0, v) / max) : g ? 1 : 0;
          h += '<div class="day' + (key === TODAY ? " today" : "") + (evs.length || g ? " has" : "") + '" data-k="' + key + '" title="' + (g ? g.n + " landings · +" + fmt(g.fn) + " functions · +" + g.units + " units" : "no landings") + '">' +
            (g ? '<span class="heat" style="height:' + Math.round(heat * 100) + '%"></span>' : "") + '<span class="dn">' + d + "</span>" +
            (g ? '<span class="gain">' + (g.first ? "start " : "") + "+" + v.toFixed(2) + "%</span>" : "") +
            evs.slice(0, 2).map(function (e) { return '<span class="ev" style="--c:' + (KC[e.kind] || "var(--muted)") + '">' + esc(e.title) + "</span>"; }).join("") +
            (evs.length > 2 ? '<span class="ev" style="--c:var(--muted)">+' + (evs.length - 2) + " more</span>" : "") + "</div>";
        }
        $("#cal").innerHTML = h;
        $("#prev").disabled = ym[0] * 12 + ym[1] <= first0.getFullYear() * 12 + first0.getMonth();
        $("#next").disabled = ym[0] * 12 + ym[1] >= new Date(last.t).getFullYear() * 12 + new Date(last.t).getMonth();
      };
      $("#prev").addEventListener("click", function () { ym[1]--; if (ym[1] < 0) { ym[1] = 11; ym[0]--; } cal(); });
      $("#next").addEventListener("click", function () { ym[1]++; if (ym[1] > 11) { ym[1] = 0; ym[0]++; } cal(); });
      $("#cal").addEventListener("click", function (e) { var d = e.target.closest(".day.has"); if (!d) return; mk = null; ms(d.getAttribute("data-k")); });
      var range = 0;
      var steps = function () {
        var boxe = $("#c1"), svg = $("svg", boxe), tip = $(".tip", boxe), W = 760, Ht = 240, Pd = { l: 38, r: 10, t: 10, b: 22 };
        svg.setAttribute("viewBox", "0 0 " + W + " " + Ht);
        var t1 = last.t + 3600e3, t0 = range ? t1 - range * 864e5 : P[0].t - 3600e3;
        var pts = P.filter(function (p) { return p.t >= t0; }), before = P.filter(function (p) { return p.t < t0; }).pop();
        if (before) pts.unshift({ t: t0, rev: before.rev, fn: before.fn, units: before.units, fp: before.fp, lp: before.lp });
        if (!pts.length) return;
        var vals = []; pts.forEach(function (p) { vals.push(p.fp, p.lp); });
        var lo = range ? Math.floor(Math.min.apply(null, vals) / 5) * 5 : 0, hi = range ? Math.ceil(Math.max.apply(null, vals) / 5) * 5 : 100;
        if (hi <= lo) hi = lo + 5;
        var x = function (t) { return Pd.l + (W - Pd.l - Pd.r) * (t - t0) / (t1 - t0); }, y = function (v) { return Pd.t + (Ht - Pd.t - Pd.b) * (1 - (v - lo) / (hi - lo)); };
        var h = "";
        for (var g = lo; g <= hi + 1e-9; g += (hi - lo) / 4) h += '<line x1="' + Pd.l + '" x2="' + (W - Pd.r) + '" y1="' + y(g) + '" y2="' + y(g) + '" stroke="var(--line)"/><text x="' + (Pd.l - 6) + '" y="' + (y(g) + 3) + '" fill="var(--faint)" font-size="10" text-anchor="end" font-family="ui-monospace,monospace">' + Math.round(g) + "%</text>";
        // hold each value until the next landing: horizontal, then vertical (no smoothing)
        var step = function (k) { var d = "M" + x(pts[0].t).toFixed(1) + " " + y(pts[0][k]).toFixed(1); for (var j = 1; j < pts.length; j++) d += "H" + x(pts[j].t).toFixed(1) + "V" + y(pts[j][k]).toFixed(1); return d + "H" + x(t1).toFixed(1); };
        h += '<path d="' + step("fp") + "V" + y(lo) + "H" + x(pts[0].t) + 'Z" fill="var(--accent)" opacity=".1"/><path d="' + step("fp") + '" stroke="var(--accent)" stroke-width="2" fill="none"/><path d="' + step("lp") + '" stroke="var(--ok)" stroke-width="2" fill="none"/>';
        MS.forEach(function (m) { var t = new Date(m.date.length > 10 ? m.date.replace(" ", "T") : m.date + "T12:00").getTime(); if (t >= t0 && t <= t1) h += '<circle cx="' + x(t) + '" cy="' + (Ht - Pd.b + 1) + '" r="3" fill="' + (KC[m.kind] || "var(--muted)") + '"><title>' + esc(m.title) + "</title></circle>"; });
        var fd = function (t) { return new Date(t).toLocaleDateString("en-US", { month: "short", day: "numeric" }); };
        [t0, (t0 + t1) / 2, t1].forEach(function (t) { h += '<text x="' + x(t) + '" y="' + (Ht - 4) + '" fill="var(--faint)" font-size="10" text-anchor="middle" font-family="ui-monospace,monospace">' + fd(t) + "</text>"; });
        h += '<line class="cur" y1="' + Pd.t + '" y2="' + (Ht - Pd.b) + '" stroke="var(--muted)" stroke-dasharray="3 3" opacity="0"/>';
        svg.innerHTML = h;
        svg.onpointermove = function (e) {
          var r = svg.getBoundingClientRect(), t = t0 + ((e.clientX - r.left) / r.width * W - Pd.l) / (W - Pd.l - Pd.r) * (t1 - t0), p = pts[0];
          for (var j = 0; j < pts.length; j++) { if (pts[j].t <= t) p = pts[j]; else break; }
          tip.style.display = "block"; tip.style.left = (e.clientX - r.left) + "px"; tip.style.top = (y(p.fp) / Ht * r.height) + "px";
          tip.innerHTML = '<span class="mono mut">' + new Date(p.t).toLocaleString("en-US", { month: "short", day: "numeric", hour: "2-digit", minute: "2-digit" }) + " · " + esc(p.rev) + "</span><br><b style=\"color:var(--accent)\">" + p.fp.toFixed(2) + "%</b> functions (" + fmt(p.fn) + ') · <b style="color:var(--ok)">' + p.lp.toFixed(2) + "%</b> linked · " + p.units + " units";
          var c = $(".cur", svg); c.setAttribute("x1", x(Math.min(t, t1))); c.setAttribute("x2", x(Math.min(t, t1))); c.setAttribute("opacity", 1);
        };
        svg.onpointerleave = function () { tip.style.display = "none"; $(".cur", svg).setAttribute("opacity", 0); };
      };
      $("#range").addEventListener("click", function (e) { var b = e.target.closest(".chip"); if (!b) return; range = +b.getAttribute("data-d"); $$("#range .chip").forEach(function (c) { c.setAttribute("aria-pressed", c === b); }); steps(); });
      $("#metric").addEventListener("click", function (e) { var b = e.target.closest(".chip"); if (!b) return; metric = b.getAttribute("data-m"); $$("#metric .chip").forEach(function (c) { c.setAttribute("aria-pressed", c === b); }); cal(); });
      cal(); steps();
    }
    // commits per day, zero days included
    var C = H.commits;
    if (C.length) {
      var cb = $("#c2"), csvg = $("svg", cb), ctip = $(".tip", cb), W2 = 760, H2 = 130, P2 = { l: 38, r: 10, t: 10, b: 22 };
      var cm = {}; C.forEach(function (c) { cm[c[0]] = c[1]; });
      var keys = [], d0 = new Date(C[0][0] + "T12:00"), d1 = new Date(C[C.length - 1][0] + "T12:00");
      for (var dd = new Date(d0); dd <= d1; dd.setDate(dd.getDate() + 1)) keys.push(dkey(dd));
      var mx = Math.max.apply(null, C.map(function (c) { return c[1]; })), bw = (W2 - P2.l - P2.r) / keys.length;
      csvg.setAttribute("viewBox", "0 0 " + W2 + " " + H2);
      var ch = '<text x="' + (P2.l - 6) + '" y="' + (P2.t + 8) + '" fill="var(--faint)" font-size="10" text-anchor="end" font-family="ui-monospace,monospace">' + mx + "</text>";
      keys.forEach(function (k, j) { var v = cm[k] || 0, bh = (H2 - P2.t - P2.b) * v / mx; ch += '<rect x="' + (P2.l + j * bw + 1) + '" y="' + (H2 - P2.b - bh) + '" width="' + Math.max(1, bw - 2) + '" height="' + Math.max(bh, v ? 1 : 0) + '" rx="1.5" fill="var(--hi)"/>'; });
      [0, Math.floor(keys.length / 2), keys.length - 1].forEach(function (j) { ch += '<text x="' + (P2.l + j * bw + bw / 2) + '" y="' + (H2 - 4) + '" fill="var(--faint)" font-size="10" text-anchor="middle" font-family="ui-monospace,monospace">' + keys[j].slice(5) + "</text>"; });
      csvg.innerHTML = ch;
      csvg.onpointermove = function (e) {
        var r = csvg.getBoundingClientRect(), j = Math.max(0, Math.min(keys.length - 1, Math.floor(((e.clientX - r.left) / r.width * W2 - P2.l) / bw))), k = keys[j];
        ctip.style.display = "block"; ctip.style.left = ((P2.l + j * bw + bw / 2) / W2 * r.width) + "px"; ctip.style.top = "20px";
        ctip.innerHTML = '<span class="mono mut">' + k + "</span><br><b>" + (cm[k] || 0) + "</b> commits";
      };
      csvg.onpointerleave = function () { ctip.style.display = "none"; };
    }
    // milestones
    var mk = null, kinds = []; MS.forEach(function (m) { if (kinds.indexOf(m.kind) < 0) kinds.push(m.kind); });
    var mkEl = $("#mk");
    var ms = function (flash) {
      mkEl.innerHTML = kinds.map(function (k) { return '<button class="chip" data-k="' + esc(k) + '" aria-pressed="' + (mk === k) + '" style="--c:' + (KC[k] || "var(--muted)") + '"><span class="sw"></span>' + esc(k) + "<b>" + MS.filter(function (m) { return m.kind === k; }).length + "</b></button>"; }).join("");
      var r = MS.filter(function (m) { return !mk || m.kind === mk; });
      $("#msn").textContent = r.length + " events";
      $("#ms").innerHTML = r.map(function (m) {
        return '<div class="it' + (m.key === flash ? " flash" : "") + '" style="--c:' + (KC[m.kind] || "var(--muted)") + '"><span class="d">' + esc(m.date) + '</span> <span class="bdg" style="color:' + (KC[m.kind] || "var(--muted)") + '">' + esc(m.kind) + "</span><b>" + esc(m.title) + '</b><p class="clamp">' + esc(m.detail) + "</p></div>";
      }).join("");
      var f = $(".it.flash"); if (f) f.scrollIntoView({ block: "nearest", behavior: "smooth" });
    };
    $("#ms").addEventListener("click", function (e) { var it = e.target.closest(".it"), p = it && $("p", it); if (p) p.classList.toggle("clamp"); });
    mkEl.addEventListener("click", function (e) { var b = e.target.closest(".chip"); if (!b) return; mk = mk === b.getAttribute("data-k") ? null : b.getAttribute("data-k"); ms(); });
    ms();
  }

  // ---- source: split view, unit filter, function search ----
  var units = $("#units");
  if (units) {
    var src = $("#src"), ur = $$(".save", units), qi = $("#q"), fs = $("#fs"), ft = $("#ft"), count = $("#ucount"), hits = $("#fnhits"), det = $("#det");
    var params = new URLSearchParams(location.search);
    if (params.get("q")) qi.value = params.get("q");
    if (params.get("sys")) fs.value = params.get("sys");
    var fns = null, loading = false, curHref = null;
    var list = function () {
      var q = qi.value.trim().toLowerCase(), s = fs.value, t = ft.value, shown = 0;
      ur.forEach(function (r) {
        var ok = (!q || r.getAttribute("data-k").indexOf(q) >= 0) && (!s || (" " + r.getAttribute("data-sys") + " ").indexOf(" " + s + " ") >= 0) &&
          (!t || (t === "open" ? r.getAttribute("data-st") !== "linked" : r.getAttribute("data-st") === t));
        r.hidden = !ok; if (ok) shown++;
      });
      count.textContent = shown + " of " + ur.length + " units";
      fnsearch(q);
    };
    var fnsearch = function (q) {
      if (q.length < 3) { hits.hidden = true; return; }
      if (!fns) {
        if (!loading) { loading = true; fetch("functions.json").then(function (r) { return r.json(); }).then(function (d) { fns = d; list(); }).catch(function () {}); }
        return;
      }
      var h = [];
      for (var i = 0; i < fns.length && h.length < 40; i++) if ((fns[i][0] + " " + fns[i][1]).toLowerCase().indexOf(q) >= 0) h.push(fns[i]);
      if (!h.length) { hits.hidden = true; return; }
      hits.innerHTML = '<div class="eb" style="padding:8px 12px 0">Functions</div>' + h.map(function (f) {
        return '<a class="save" data-unit href="' + f[3] + ".html" + (f[6] ? "#L" + f[6] : "") + '"><span><span class="n">' + esc(f[1]) + (f[1] !== f[0] ? "<small>" + esc(f[0]) + "</small>" : "") + '</span><span class="d"><span>' + esc(f[2]) + '</span></span></span><span class="r"><span class="bdg ' + (f[5] === "exact" ? "ok" : f[5] === "near" ? "warn" : "mut") + '">' + f[5] + "</span><b>" + f[4] + " B</b></span></a>";
      }).join("");
      hits.hidden = false;
    };
    var open = function (href, push) {
      curHref = href;
      var path = href.split("#")[0];
      ur.forEach(function (r) { r.setAttribute("aria-current", r.getAttribute("href").split("#")[0] === path); });
      fetch(path).then(function (r) { if (!r.ok) throw 0; return r.text(); }).then(function (t) {
        var doc = new DOMParser().parseFromString(t, "text/html"), d = $(".det", doc);
        if (!d) throw 0;
        det.innerHTML = d.innerHTML;
        var back = document.createElement("button");
        back.className = "btn backlist"; back.textContent = "← Units";
        back.addEventListener("click", function () { src.classList.remove("show-det"); });
        det.insertBefore(back, det.firstChild);
        var sa = $(".standalone", det); if (sa) sa.remove();
        initUnit(det); src.classList.add("show-det");
        var hh = href.indexOf("#") >= 0 ? href.slice(href.indexOf("#")) : "";
        history.replaceState(null, "", location.pathname + location.search + "#" + path.replace(/\.html$/, "") + (hh ? hh : ""));
        if (hh) { location.hash = hh; }
        det.scrollTop = 0;
      }).catch(function () { location.href = href; });
    };
    document.addEventListener("click", function (e) {
      var a = e.target.closest("a[data-unit], #units a.save");
      if (!a || e.metaKey || e.ctrlKey || e.shiftKey || !window.fetch) return;
      e.preventDefault(); open(a.getAttribute("href"));
    });
    [qi, fs, ft].forEach(function (el) { el.addEventListener("input", list); });
    list();
    var h0 = decodeURIComponent((location.hash || "").slice(1)).split("#")[0];
    if (h0) {
      var m = ur.filter(function (r) { return r.getAttribute("href").replace(/\.html$/, "") === h0; })[0];
      if (m) open(m.getAttribute("href"));
    }
  }

  // ---- docs: contents highlight and phone toggle ----
  var toc = $$(".toc a");
  if (toc.length && window.IntersectionObserver) {
    var io = new IntersectionObserver(function (es) { es.forEach(function (e) { if (e.isIntersecting) toc.forEach(function (a) { a.classList.toggle("on", a.hash === "#" + e.target.id); }); }); }, { rootMargin: "0px 0px -70% 0px" });
    $$(".prose h2, .prose h3").forEach(function (h) { if (h.id) io.observe(h); });
  }
  var tb = $(".tocbtn");
  if (tb) tb.addEventListener("click", function () { $(".toc").classList.toggle("open"); });
})();
