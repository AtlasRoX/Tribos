"""Where runs are kept (tribos/continuum/store.py)."""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from tribos.continuum import store
from tribos.continuum.models import ContinuumResult


@pytest.fixture(autouse=True)
def _root(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setenv("TRIBOS_CONTINUUM_DIR", str(tmp_path / "runs"))
    return tmp_path / "runs"


def _run() -> ContinuumResult:
    run_id, directory = store.new_run()
    (directory / "logs").mkdir()
    (directory / "logs" / "a.log").write_text("hello")
    return store.save(ContinuumResult(kind="geometry", run_id=run_id, status="failed", wanted_seal="geometry_valid",
                                      report={}), directory)


def test_a_result_is_stored_with_its_files() -> None:
    result = _run()
    assert store.load(result.run_id) == result
    assert [(a.name, a.bytes) for a in result.artifacts] == [("logs/a.log", 5)]
    path = store.artifact_path(result.run_id, "logs/a.log")
    assert path is not None and path.read_text() == "hello"


def test_only_listed_unchanged_files_are_given_out() -> None:
    result = _run()
    directory = store.run_dir(result.run_id)
    assert directory is not None
    (directory / "extra").write_text("x")
    for name in ("extra", "result.json", "../x", "logs/../logs/a.log", ""):
        assert store.artifact_path(result.run_id, name) is None
    (directory / "logs" / "a.log").write_text("other")
    assert store.artifact_path(result.run_id, "logs/a.log") is None


@pytest.mark.parametrize("run_id", ["", "..", "../runs", "cnt_", "cnt_" + "g" * 20, "cnt_" + "0" * 20])
def test_an_id_names_only_a_run(run_id: str) -> None:
    assert store.run_dir(run_id) is None and store.load(run_id) is None


def test_a_damaged_result_is_not_loaded() -> None:
    result = _run()
    directory = store.run_dir(result.run_id)
    assert directory is not None
    (directory / "result.json").write_text('{"kind": "geometry"}')
    assert store.load(result.run_id) is None


def test_the_oldest_runs_are_deleted(_root: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("TRIBOS_CONTINUUM_MAX_RUNS", "2")
    runs = [_run().run_id for _ in range(4)]
    for age, run_id in enumerate(runs):
        os.utime(_root / run_id, (age, age))
    (_root / "notes").mkdir()
    assert store.prune() == 2
    assert {p.name for p in _root.iterdir()} == {*runs[2:], "notes"}
