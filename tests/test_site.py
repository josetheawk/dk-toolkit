"""dk site: markdown rendering, data gathering and a full build on a synthetic project (no game data)."""

import contextlib
import io
import json
import re
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

from tests.helpers import make_project
from tools.dk.core import site, sitedata, sitehub, sitemd

REPORT = {
    "measures": {"total_code": "300", "matched_code": "200", "complete_code": "100", "total_data": "40", "matched_data": "20",
                 "total_functions": 3, "matched_functions": 2, "total_units": 2, "complete_units": 1},
    "categories": [{"id": "game", "name": "Game", "measures": {"total_code": "300", "matched_code": "200"}}],
    "units": [
        {"name": "main/game/cam/Cam", "metadata": {"complete": True, "source_path": "src/game/cam/Cam.cpp", "progress_categories": ["game"]},
         "measures": {"total_code": "100", "matched_code_percent": 100.0}, "sections": [{"name": ".text", "size": "100", "fuzzy_match_percent": 100.0}],
         "functions": [{"name": "update__3CamFv", "size": "100", "fuzzy_match_percent": 100.0,
                        "metadata": {"demangled_name": "Cam::update()", "virtual_address": "2147483904"}}]},
        {"name": "main/game/car/Car", "metadata": {"complete": False, "source_path": "src/game/car/Car.cpp"},
         "measures": {"total_code": "200", "matched_code_percent": 50.0}, "sections": [],
         "functions": [{"name": "fn_80000200", "size": "120", "fuzzy_match_percent": 91.5, "metadata": {"virtual_address": "2147484160"}},
                       {"name": "drive__3CarFf", "size": "80", "fuzzy_match_percent": 100.0,
                        "metadata": {"demangled_name": "Car::drive(float)", "virtual_address": "2147484280"}}]},
    ],
}

SOURCES = {
    "src/game/cam/Cam.cpp": "// The demo camera.\n#include \"Cam.h\"\n\nvoid Cam::update() {\n    m0 = 1;\n}\n",
    "src/game/car/Car.cpp": "/* Car <driving> */\nextern \"C\" void fn_80000200(int a) {\n    a++;\n}\n\nvoid Car::drive(float t) {\n}\n",
    "docs/site/tours/cam.md": "# The camera\n\nThe camera follows the car. See [Cam.cpp](../../../src/game/cam/Cam.cpp).\n\n## Parts\n\n- one\n- two\n",
    "docs/site/failures.md": "# What failed\n\nIntro.\n\n## Model A matched 0 of 27\n**Lesson:** test first.\n",
    "docs/site/future.md": "# Next\n\n1. **Do X** - because.\n2. **Do Y** - later.\n",
    "docs/site/milestones.toml": "[[event]]\ndate = \"2026-01-02\"\nkind = \"start\"\ntitle = \"Started\"\ndetail = \"First commit.\"\n",
    "notes/n1.md": "# Notes\n\n## Open\n- game/car/Car: fn_80000200 needs a loop, see [more](n2.md) and [gone](missing.md).\n",
    "notes/n2.md": "# More notes\n\nText.\n",
}

SITE_TOML = """
[platform.systems]
camera = "game/cam/"
cars = "game/car/|Car"

[site]
content = "docs/site"
out = "build/site"
[site.library]
"Notes" = ["notes/*.md"]
"""


def project(tmp: Path):
    cfg = make_project(tmp, files=SOURCES)
    text = (tmp / "dk.toml").read_text().replace("[platform]\n", "[platform]\n", 1)
    # [platform.systems] must follow [platform]; append the site tables at the end
    (tmp / "dk.toml").write_text(text + SITE_TOML)
    (tmp / "build").mkdir(exist_ok=True)
    (tmp / "build/report.json").write_text(json.dumps(REPORT))
    from tools.dk.core.config import load
    return load(tmp)


class MarkdownTest(unittest.TestCase):
    def test_blocks_and_inline(self):
        h, toc = sitemd.render("# T\n\nA **b** `c<d>` [x](y.md) http://e.com/x\n\n- a\n  - b\n1. c\n\n| h | i |\n|---|---|\n| 1 | 2 |\n\n```cpp\nint a<b>;\n```",
                               link=lambda t: None)
        self.assertIn("<strong>b</strong>", h)
        self.assertIn("<code>c&lt;d&gt;</code>", h)
        self.assertIn('<span class="deadlink">x</span>', h)
        self.assertNotIn("href=\"http", h)            # local site: no outbound links
        self.assertIn("<ul><li>a<ul><li>b", h)
        self.assertIn("<table>", h)
        self.assertIn("int a&lt;b&gt;;", h)
        self.assertEqual(toc[0][:2], (1, "t"))


class DataTest(unittest.TestCase):
    def test_units_status_lines_and_mentions(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg = project(Path(tmp))
            systems = cfg.platform_options["systems"]
            units = sitedata.load_units(REPORT, systems, [{"unit": "main/game/car/Car", "function": "fn_80000200", "class": "near-shape", "frozen": "bench"}])
            cam, car = units
            self.assertEqual((cam.status, car.status), ("linked", "wip"))
            self.assertEqual(car.systems, ["cars"])
            self.assertEqual(car.functions[0].status, "frozen")
            sitedata.definition_lines(SOURCES["src/game/car/Car.cpp"], car.functions)
            self.assertEqual([f.line for f in car.functions], [2, 6])
            self.assertEqual(sitedata.header_comment(SOURCES["src/game/car/Car.cpp"]), "Car <driving>")
            m = sitedata.find_mentions(units, [("n1", Path("n1.md"), SOURCES["notes/n1.md"])])
            self.assertIn("main/game/car/Car", m)
            self.assertNotIn("main/game/cam/Cam", m)


class BuildTest(unittest.TestCase):
    def test_build_is_complete_and_deterministic(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg = project(Path(tmp))
            out, stats = site.build(cfg, route=False)
            self.assertEqual(stats["units"], 2)
            for p in ("index.html", "progress.html", "systems.html", "work.html", "timeline.html", "code/index.html", "code/game__car__Car.html",
                      "tours/cam.html", "failures.html", "future.html", "library/index.html", "assets/v2.css", "assets/v2.js", "code/functions.json",
                      "classic/index.html", "classic/timeline.html", "classic/code/index.html", "classic/code/game__car__Car.html",
                      "classic/tours/cam.html", "classic/assets/site.css", "classic/code/functions.json"):
                self.assertTrue((out / p).is_file(), p)
            car = (out / "code/game__car__Car.html").read_text()
            self.assertIn("/* Car &lt;driving&gt; */", car)                  # source escaped
            self.assertIn('data-marks=\'{&quot;2&quot;: &quot;near&quot;', car)
            self.assertIn("n1", car)                                          # note mention
            for page in (car, (out / "classic/code/game__car__Car.html").read_text()):
                self.assertRegex(page, r'href="(\.\./)?library/[^"]*n2[^"]*\.html">more')    # a relative .md link in a note -> its library page
                self.assertNotIn(".md\"", page.split("What the notes say")[-1] if "What the notes say" in page else page)   # unresolvable: no link left
                self.assertIn('<span class="deadlink">gone</span>', page)
            self.assertIn('class="face sel" data-f="0"', (out / "index.html").read_text())   # the cube starts in its final state
            tour = (out / "tours/cam.html").read_text()
            self.assertIn('href="../code/game__cam__Cam.html"', tour)        # source link -> unit page
            cam = (out / "code/game__cam__Cam.html").read_text()
            self.assertIn("The camera", cam)                                  # tour back-link
            self.assertIn("Model A matched 0 of 27", (out / "failures.html").read_text())
            self.assertIn('class="rank"', (out / "future.html").read_text())
            self.assertIn("Started", (out / "timeline.html").read_text())
            for f in out.rglob("*.html"):
                self.assertNotRegex(f.read_text(), r'(src|href)="https?://', f.name)   # nothing fetched online
            first = {p.relative_to(out): p.read_bytes() for p in out.rglob("*") if p.is_file()}
            out2, _ = site.build(cfg, route=False)
            second = {p.relative_to(out2): p.read_bytes() for p in out2.rglob("*") if p.is_file()}
            self.assertEqual(first, second)

    def test_wording_comes_from_dk_toml(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg = project(Path(tmp))
            out, _ = site.build(cfg, route=False)
            index = (out / "classic/index.html").read_text()
            self.assertIn(f"<title>Status · {cfg.name}</title>", index)      # default brand: [project] name
            self.assertIn("<h1>Rebuilt byte for byte</h1>", index)
            self.assertIn(f"<title>Select a section · {cfg.name}</title>", (out / "index.html").read_text())
            text = (Path(tmp) / "dk.toml").read_text().replace(
                "[site]\n", '[site]\nname = "Demo RE"\nheadline = "Demo, rebuilt"\ncategories_hint = "game: ours"\n', 1)
            (Path(tmp) / "dk.toml").write_text(text)
            out, _ = site.build(cfg, route=False)
            index = (out / "classic/index.html").read_text()
            self.assertIn("<title>Status · Demo RE</title>", index)
            self.assertIn('class="bt">Demo RE<small>', index)
            self.assertIn("<h1>Demo, rebuilt</h1>", index)
            self.assertIn("game: ours", index)


class LayoutTest(unittest.TestCase):
    def test_default_layout_from_real_data_and_the_theme(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg = project(Path(tmp))
            toml = Path(tmp) / "dk.toml"
            toml.write_text(toml.read_text() + '\n[site.theme]\nart = "searchlight"\naccent = "#d8c38a"\ntint_a = "#8a9a4b"\nvars = { void = "#14130a" }\n'
                            '[site.theme.systems.cars]\nicon = "cars"\ncolor = "#123456"\n[site.tours]\nsystems = { camera = "cam" }\n')
            out, _ = site.build(cfg, route=False)
            index = (out / "index.html").read_text()
            self.assertEqual(len(re.findall(r'class="face[^"]*" data-f=', index)), 4)                         # the cube's four faces
            self.assertIn("1 of 2 units linked", index)
            self.assertIn("--accent:#d8c38a;--tintA:#8a9a4b;--void:#14130a;", index)         # the game's theme from dk.toml
            wall = (out / "progress.html").read_text()
            self.assertEqual(wall.count('data-n="game/'), 2)                                    # one block per unit
            self.assertIn('data-n="game/cam/Cam" data-s="camera" data-p="100.0" data-l="1"', wall)
            cards = (out / "systems.html").read_text()
            self.assertIn('style="--c:#123456" data-g="cars"', cards)
            self.assertIn('data-tour="The camera"', cards)
            src = (out / "code/index.html").read_text()
            self.assertIn('href="game__car__Car.html"', src)
            self.assertIn('id="fnhits"', src)
            hist = (out / "timeline.html").read_text()
            self.assertIn('"title":"Started"', hist)                                           # milestones from milestones.toml
            work = (out / "work.html").read_text()
            self.assertIn("functions to go", work)
            car = (out / "code/game__car__Car.html").read_text()
            self.assertIn('data-line="2"', car)                                                 # function rows jump to the source line
            self.assertNotIn("<table", car)                                                     # no wide table on a phone
            self.assertIn(">Notes 1<", car)
            for f in ("index.html", "progress.html", "code/game__car__Car.html"):
                self.assertIn('data-theme="dark"', (out / f).read_text())                      # dark by default

    def test_theme_values_cannot_break_out_of_the_style_block(self):
        from tools.dk.core import sitev2
        css = sitev2.theme_css({"accent": "red;}</style><script>", "vars": {"a b": "x{y}"}})
        self.assertNotIn("<", css)
        self.assertNotIn("}</style", css)
        self.assertEqual(css.count("{"), 1)


class PublishTest(unittest.TestCase):
    def test_base_adds_home_and_hub_links_relative(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg = project(Path(tmp))
            text = (Path(tmp) / "dk.toml").read_text().replace(
                "[site]\n", '[site]\nhome_url = "https://home.example/"\nhub_label = "All demos"\n', 1)
            (Path(tmp) / "dk.toml").write_text(text)
            out, _ = site.build(cfg, route=False, out=Path(tmp) / "pub", base="/demo/")
            index = (out / "index.html").read_text()
            self.assertIn('href="https://home.example/">&larr; <span class="lab">Home</span>', index)     # the default layout
            self.assertIn('href="../">&larr; <span class="lab">All demos</span>', index)
            self.assertIn('href="../../">&larr; <span class="lab">All demos</span>', (out / "code/game__car__Car.html").read_text())
            classic = (out / "classic/index.html").read_text()                                          # one folder deeper
            self.assertIn('href="https://home.example/">&larr; Home', classic)
            self.assertIn('href="../../">&larr; All demos', classic)
            self.assertIn('href="../../code/game__car__Car.html">New layout', (out / "classic/code/game__car__Car.html").read_text())
            self.assertIn('href="classic/code/game__car__Car.html">Classic layout', (out / "code/game__car__Car.html").read_text().replace("../classic", "classic"))
            for f in out.rglob("*.html"):                       # only the Home button is absolute
                links = re.findall(r'(?:src|href)="([^"]+)"', f.read_text())
                self.assertEqual([x for x in links if x.startswith(("/", "http:")) or (x.startswith("https:") and x != "https://home.example/")], [], f.name)
            local, _ = site.build(cfg, route=False)                # a local build has neither
            self.assertNotIn("homebtn", (local / "classic/index.html").read_text())
            self.assertNotIn("Home</span>", (local / "index.html").read_text())
            self.assertEqual((site.base_depth("/"), site.base_depth("/a/"), site.base_depth("/a/b/")), (0, 1, 2))

    def test_targets_need_an_allowed_host(self):
        self.assertEqual(sitehub.remote_host("me@box.lan:/srv/x/"), "box.lan")
        self.assertEqual(sitehub.remote_host("/tmp/x"), "")
        self.assertIsNone(sitehub.allowed("/tmp/x", []))
        self.assertIsNone(sitehub.allowed("box.lan:/srv/", ["*.lan"]))
        self.assertIn("not in publish_allow", sitehub.allowed("evil.example:/srv/", ["*.lan"]))
        self.assertIn("no publish target", sitehub.allowed("", ["*.lan"]))
        self.assertEqual(sitehub.default_base("box.lan:/srv/www/demo/"), "/demo/")

    @unittest.skipUnless(shutil.which("rsync"), "rsync not installed")
    def test_publish_to_a_local_folder_then_unchanged(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg = project(Path(tmp))
            dest = Path(tmp) / "server/demo"
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(sitehub.publish(cfg, site.build, str(dest), "", False, False, False), 0)
            self.assertTrue((dest / "index.html").is_file())
            self.assertIn('href="../">', (dest / "index.html").read_text())   # base from the folder name
            (dest / "index.html").unlink()
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                sitehub.publish(cfg, site.build, str(dest), "", True, False, False)
            self.assertIn("unchanged", buf.getvalue())
            self.assertFalse((dest / "index.html").exists())
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(sitehub.publish(cfg, site.build, "far.example:/x/", "", False, False, False), 2)


class HubTest(unittest.TestCase):
    def test_cards_for_active_and_starting_projects(self):
        with tempfile.TemporaryDirectory() as tmp:
            t = Path(tmp)
            (t / "one").mkdir()
            project(t / "one")
            subprocess.run(["git", "init", "-q"], cwd=t / "one")
            subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-q", "--allow-empty", "-m", "x"], cwd=t / "one")
            (t / "one/build/dk").mkdir(parents=True, exist_ok=True)
            toml = t / "one/dk.toml"
            toml.write_text(toml.read_text().replace("[site]\n", '[site]\npublish = "/srv/demo/"\n', 1))
            (t / "one/build/dk/site-publish.json").write_text("{}")           # published once: the card links
            (t / "hub.toml").write_text('title = "Demos"\nhome_url = "https://home.example/"\n'
                                        '[[project]]\ntitle = "One: the demo"\nroot = "one"\npath = "one/"\n'
                                        '[[project]]\ntitle = "Two"\nroot = "two"\npath = "two/"\n')
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(sitehub.hub(None, str(t / "hub.toml"), str(t / "out"), "", False, False, False), 0)
            page = (t / "out/index.html").read_text()
            self.assertIn("One: the demo", page)
            self.assertIn("66.67", page)                         # 200 of 300 bytes matched
            self.assertIn('href="one/"', page)                   # published: linked, relative
            self.assertIn("starting", page)                      # no project folder yet
            self.assertNotIn('href="two/"', page)
            links = re.findall(r'(?:src|href)="([^"]+)"', page)
            self.assertEqual([x for x in links if x.startswith(("/", "http"))], ["https://home.example/"])
            cards = [sitehub.card_data(p, t) for p in sitehub.load_hub(t / "hub.toml")["project"]]
            self.assertEqual([c["state"] for c in cards], ["active", "starting"])
            self.assertTrue(cards[0]["published"])
            (t / "one/build/dk/site-publish.json").unlink()                     # configured but never published: no link yet
            self.assertFalse(sitehub.card_data(sitehub.load_hub(t / "hub.toml")["project"][0], t)["published"])


if __name__ == "__main__":
    unittest.main()
