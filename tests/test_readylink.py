"""The ready list (unlinked units that score MATCH), batch accept, check --link, one llm default, the solved guard,
and gen --harvest counting only drafts that survive a merge."""

import contextlib
import io
import json
import time
from types import SimpleNamespace
from unittest import mock

from tools.dk.platforms.gc_mwcc import acceptcmd, gencmd, llmagent, llmgrind, llmtry, matchcmds


def unit(name, complete=False):
    return {"name": name, "metadata": {"source_path": f"src/{name}.cpp", "complete": complete}}


def score(*percents, exact=True):
    fns = [SimpleNamespace(percent=p, size=0x10 * (i + 1)) for i, p in enumerate(percents)]
    return SimpleNamespace(functions=fns, exact=exact)


def test_ready_rows_list_only_exact_unlinked_units_most_code_first():
    units = [unit("a"), unit("b"), unit("c", complete=True), unit("d"), unit("e")]
    scores = {"a": score(100.0), "b": score(100.0, 100.0), "c": score(100.0), "d": score(100.0, 50.0, exact=False),
              "e": None}
    rows = matchcmds.ready_rows(units, scores, total=1000.0, edited=lambda s: ["wt"] if s.endswith("a.cpp") else [])
    assert [r["unit"] for r in rows] == ["b", "a"]
    assert rows[0]["points"] == 4.8 and rows[1]["edited_in"] == ["wt"]


def test_ready_cache_drops_linked_and_edited_units(tmp_path):
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "a.cpp").write_text("")
    (tmp_path / "src" / "b.cpp").write_text("")
    (tmp_path / "src" / "c.cpp").write_text("")
    cfg = SimpleNamespace(root=tmp_path)
    assert matchcmds.cached_ready(cfg) is None
    made = time.time() + 5
    (tmp_path / matchcmds.READY_CACHE).parent.mkdir(parents=True)
    (tmp_path / matchcmds.READY_CACHE).write_text(json.dumps({"made": made, "units": [
        {"unit": "a", "source": "src/a.cpp"}, {"unit": "b", "source": "src/b.cpp"}, {"unit": "c", "source": "src/c.cpp"},
        {"unit": "gone", "source": "src/gone.cpp"}]}))
    with mock.patch.object(matchcmds, "load_objdiff_units", lambda c: [unit("b", complete=True)]):
        assert [r["unit"] for r in matchcmds.cached_ready(cfg)] == ["a", "c"]
    import os
    os.utime(tmp_path / "src" / "c.cpp", (made + 9, made + 9))          # edited after the list was made
    with mock.patch.object(matchcmds, "load_objdiff_units", lambda c: []):
        assert [r["unit"] for r in matchcmds.cached_ready(cfg)] == ["a", "b"]


def test_batch_accept_stops_at_the_first_failure(tmp_path):
    cfg = SimpleNamespace(root=tmp_path)
    (tmp_path / "build").mkdir()
    calls = []

    def fake(cfg, target, no_commit, trailer, probe=False, quiet_hint=False):
        calls.append(target)
        return 1 if target == "b" else 0
    out = io.StringIO()
    with mock.patch.object(acceptcmd, "accept_one", fake), contextlib.redirect_stdout(out):
        assert acceptcmd.accept_many(cfg, ["a", "b", "c"]) == 1
    assert calls == ["a", "b"]
    assert "STOPPED at b" in out.getvalue() and "1 of 3 accepted" in out.getvalue() and "1 not tried" in out.getvalue()
    with mock.patch.object(acceptcmd, "accept_one", lambda *a, **k: 0), contextlib.redirect_stdout(io.StringIO()) as o:
        assert acceptcmd.accept_many(cfg, ["a", "b"]) == 0
    assert "accepted 2 of 2" in o.getvalue()


def test_accept_ready_takes_the_ready_list_and_skips_busy_units(tmp_path):
    (tmp_path / "build").mkdir()
    cfg = SimpleNamespace(root=tmp_path)
    rows = [{"unit": "a", "source": "src/a.cpp", "edited_in": []}, {"unit": "b", "source": "src/b.cpp", "edited_in": ["wt"]}]
    got = []
    with mock.patch.object(matchcmds, "ready_units", lambda c, refresh=False: rows), \
            mock.patch.object(acceptcmd, "accept_many", lambda c, t, nc, tr: got.append(t) or 0), \
            contextlib.redirect_stdout(io.StringIO()) as o:
        assert acceptcmd.accept_ready(cfg, SimpleNamespace(no_commit=False, trailer=[])) == 0
    assert got == [["a"]] and "skipped src/b.cpp" in o.getvalue()


def test_accept_needs_a_unit_or_ready():
    with contextlib.redirect_stdout(io.StringIO()):
        assert acceptcmd.run(None, SimpleNamespace(ready=False, target=[], no_commit=False, trailer=[])) == 2
        assert acceptcmd.run(None, SimpleNamespace(ready=True, target=["x"], no_commit=False, trailer=[])) == 2


def test_check_link_reports_a_hash_failure(tmp_path):
    from tools.dk.platforms.gc_mwcc.acceptcmd import link_probe
    (tmp_path / "build").mkdir()
    cfg = SimpleNamespace(root=tmp_path)
    seen = {}

    def fake(cfg, target, no_commit, trailer, probe=False, quiet_hint=False):
        seen.update(target=target, no_commit=no_commit, probe=probe)
        return 1
    with mock.patch.object(acceptcmd, "accept_one", fake):
        assert link_probe(cfg, "u") == 1
    assert seen == {"target": "u", "no_commit": True, "probe": True}


def test_probe_restores_units_toml_and_commits_nothing(tmp_path):
    """accept_one(probe=True) on a unit that links: units.toml is put back and the probe says LINK OK."""
    units_path = tmp_path / "units.toml"
    units_path.write_text("original")
    cfg = SimpleNamespace(root=tmp_path, platform_options={"units": "units.toml", "src": "src"})
    u = {"name": "u", "metadata": {"source_path": "src/u.cpp"}, "base_path": "b.o", "target_path": "t.o"}
    s = SimpleNamespace(exact=True, functions=[], code_percent=100.0, link_notes=[])
    built = []
    with mock.patch.object(acceptcmd, "resolve_unit", lambda c, t: u), \
            mock.patch.object(acceptcmd.fresh, "build", lambda c, a, **k: SimpleNamespace(returncode=0)), \
            mock.patch.object(acceptcmd, "score", lambda *a: s), mock.patch.object(acceptcmd, "commit_gate", lambda c, u: []), \
            mock.patch.object(acceptcmd, "load_report", lambda c: {}), \
            mock.patch.object(acceptcmd, "read_units_file", lambda p: object()), \
            mock.patch.object(acceptcmd, "set_status", lambda *a: units_path.write_text("linked")), \
            mock.patch.object(acceptcmd, "render_units_file", lambda u: "linked"), \
            mock.patch.object(acceptcmd, "_build", lambda c, own=(): built.append(own) or (True, "")), \
            mock.patch.object(acceptcmd, "commit_unit", side_effect=AssertionError("probe must not commit")), \
            contextlib.redirect_stdout(io.StringIO()) as o:
        assert acceptcmd.accept_one(cfg, "u", True, [], probe=True) == 0
    assert units_path.read_text() == "original" and "LINK OK" in o.getvalue() and len(built) == 2


def test_one_default_model_for_every_llm_command():
    assert llmtry.DEFAULT_MODEL == llmgrind.DEFAULT_MODEL == llmagent.DEFAULT_MODEL == "qwen3-coder:30b"


def test_solved_guard_warns_unless_allowed():
    with contextlib.redirect_stdout(io.StringIO()) as o:
        assert llmtry.already_solved(100.0, False, "f") is True
        assert llmtry.already_solved(100.0, True, "f") is False
        assert llmtry.already_solved(99.5, False, "f") is False
    assert "already exact" in o.getvalue() and "--allow-solved" in o.getvalue()


def test_harvest_counts_only_writable_drafts():
    rs = [gencmd.Result("a", 1, "exact"), gencmd.Result("offsetPtr<T>", 2, "exact"), gencmd.Result("c", 3, "differs")]
    good, flagged = gencmd.survivors(rs, lambda r: r.name == "a")
    assert [r.name for r in good] == ["a"] and [r.name for r in flagged] == ["offsetPtr<T>"]
