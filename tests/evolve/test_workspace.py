"""The disposable copy: complete, clean, resettable, and never the user's repository."""

from __future__ import annotations

from pathlib import Path

import pytest

from tribos.evolve.firewall import CONFIG_FILE, Firewall
from tribos.evolve.workspace import Workspace, repo_root, source_state

from .conftest import git


def test_the_copy_holds_tracked_and_new_files_but_nothing_ignored(mini_repo: Path, tmp_path: Path) -> None:
    (mini_repo / "tribos/new.py").write_text("N = 1\n", encoding="utf-8")
    (mini_repo / "secret.log").write_text("key", encoding="utf-8")
    (mini_repo / "tribos/agentic/router.py").write_text("R = 2\n", encoding="utf-8")
    (mini_repo / "tribos/writer/genui.py").unlink()
    before = git(mini_repo, "status", "--porcelain"), git(mini_repo, "rev-parse", "HEAD")
    ws = Workspace.create(mini_repo, tmp_path / "ws")
    assert (ws.root / "tribos/new.py").is_file() and not (ws.root / "secret.log").exists()
    assert (ws.root / "tribos/agentic/router.py").read_text(encoding="utf-8") == "R = 2\n"
    assert not (ws.root / "tribos/writer/genui.py").exists()
    assert git(ws.root, "status", "--porcelain") == ""
    assert (git(mini_repo, "status", "--porcelain"), git(mini_repo, "rev-parse", "HEAD")) == before
    commit, dirty = source_state(mini_repo)
    assert commit == before[1].strip() and "tribos/new.py" in dirty and "tribos/agentic/router.py" in dirty


def test_reset_removes_every_trace_of_a_candidate(mini_repo: Path, tmp_path: Path) -> None:
    ws = Workspace.create(mini_repo, tmp_path / "ws")
    wall = Firewall.snapshot(ws.root)
    ws.apply({CONFIG_FILE: "x: 1\n"})
    (ws.root / "ignored").mkdir()
    (ws.root / "ignored/a.txt").write_text("x", encoding="utf-8")
    (ws.root / "tests/conftest.py").write_text("", encoding="utf-8")
    ws.reset()
    assert wall.check().changed == () and not (ws.root / "ignored").exists()


def test_reset_refuses_a_folder_without_its_own_repository(mini_repo: Path) -> None:
    """git would otherwise act on the enclosing repository: the user's."""
    inner = mini_repo / "ignored" / "workspace"
    inner.mkdir(parents=True)
    (mini_repo / "tribos/agentic/router.py").write_text("R = 3\n", encoding="utf-8")
    with pytest.raises(RuntimeError, match="not a workspace"):
        Workspace(inner).reset()
    assert (mini_repo / "tribos/agentic/router.py").read_text(encoding="utf-8") == "R = 3\n"


def test_an_existing_folder_is_never_overwritten(mini_repo: Path, tmp_path: Path) -> None:
    (tmp_path / "ws").mkdir()
    with pytest.raises(FileExistsError):
        Workspace.create(mini_repo, tmp_path / "ws")
    assert repo_root(mini_repo / "tribos") == mini_repo.resolve()
