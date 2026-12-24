"""Windows keeps the files of a killed process open for a moment: a run folder is tried again, for a bounded time."""

from __future__ import annotations

import os
from collections.abc import Callable
from pathlib import Path

import pytest

from tribos.agentic.sandbox import process

Install = Callable[[int], list[float]]


@pytest.fixture
def folder(tmp_path: Path) -> Path:
    run = tmp_path / "tribos-sbx-test"
    (run / "io").mkdir(parents=True)
    (run / "io" / "stdout.txt").write_text("out", encoding="utf-8")
    (run / "script.py").write_text("while True: pass", encoding="utf-8")
    return run


@pytest.fixture
def held(monkeypatch: pytest.MonkeyPatch) -> Install:
    """stdout.txt cannot be removed until the cleaner has waited `releases_after` times. Returns the waits."""

    def install(releases_after: int) -> list[float]:
        waits: list[float] = []
        unlink = os.unlink

        def refuse(path: str, *args: object, **kwargs: object) -> None:
            if os.path.basename(path) == "stdout.txt" and len(waits) < releases_after:
                raise PermissionError(13, "The process cannot access the file", path)
            unlink(path, *args, **kwargs)  # type: ignore[arg-type]

        monkeypatch.setattr(process.os, "unlink", refuse)
        monkeypatch.setattr(process.time, "sleep", waits.append)
        return waits

    return install


def test_a_free_folder_is_removed_without_waiting(folder: Path, held: Install) -> None:
    waits = held(0)
    process.rmtree(str(folder))
    assert not folder.exists() and waits == []


def test_a_file_that_is_released_soon_does_not_leave_the_folder_behind(folder: Path, held: Install) -> None:
    waits = held(2)
    process.rmtree(str(folder))
    assert not folder.exists() and waits == list(process.RMTREE_WAITS_S[:2])


def test_the_retry_is_bounded_and_says_what_stayed(
    folder: Path, held: Install, caplog: pytest.LogCaptureFixture
) -> None:
    waits = held(10_000)
    process.rmtree(str(folder))
    assert waits == list(process.RMTREE_WAITS_S) and sum(waits) < 2
    assert [p.name for p in folder.rglob("*")] == ["io", "stdout.txt"]  # all that could go is gone
    assert str(folder) in caplog.text


def test_a_folder_that_is_gone_is_no_reason_to_wait(tmp_path: Path, held: Install) -> None:
    waits = held(10_000)
    process.rmtree(str(tmp_path / "never-made"))
    assert waits == []


def test_the_sweep_of_old_folders_never_waits(folder: Path, held: Install, monkeypatch: pytest.MonkeyPatch) -> None:
    waits = held(10_000)
    monkeypatch.setattr(process.tempfile, "gettempdir", lambda: str(folder.parent))
    os.utime(folder, (1, 1))
    assert process.sweep_stale_runs() == [] and waits == []
