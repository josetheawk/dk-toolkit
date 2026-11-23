"""commit-tools takes a directory: it stands for the changed files under it (it crashed reading the directory)."""

import subprocess

from tools.dk.core.committools import expand_paths


def _git(root, *args):
    subprocess.run(["git", *args], cwd=root, check=True, capture_output=True)


def test_directory_expands_to_changed_files(tmp_path):
    _git(tmp_path, "init", "-q")
    _git(tmp_path, "config", "user.email", "t@t")
    _git(tmp_path, "config", "user.name", "t")
    (tmp_path / "d").mkdir()
    (tmp_path / "d" / "same.py").write_text("a\n")
    (tmp_path / "d" / "edit.py").write_text("a\n")
    (tmp_path / "other.py").write_text("a\n")
    _git(tmp_path, "add", ".")
    _git(tmp_path, "commit", "-q", "-m", "x")
    (tmp_path / "d" / "edit.py").write_text("b\n")
    (tmp_path / "d" / "new.py").write_text("n\n")
    assert expand_paths(tmp_path, ["d"]) == ["d/edit.py", "d/new.py"]
    assert expand_paths(tmp_path, [str(tmp_path / "d") + "/", "other.py"]) == ["d/edit.py", "d/new.py", "other.py"]
    assert expand_paths(tmp_path, ["gone.py"]) == ["gone.py"]          # a deletion stays a path
