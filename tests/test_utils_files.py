"""Replacing a file while somebody reads it (tribos/utils/files.py)."""

from __future__ import annotations

import os
import threading
import time
from pathlib import Path

import pytest

from tribos.agentic.campaign import CampaignStore
from tribos.utils import files


def test_a_reader_delays_the_replacement_but_does_not_break_it(tmp_path: Path) -> None:
    target, source = tmp_path / "state.json", tmp_path / "state.tmp"
    target.write_text("old", encoding="utf-8")
    source.write_text("new", encoding="utf-8")
    opened = threading.Event()

    def read() -> None:
        with open(target, encoding="utf-8"):
            opened.set()
            time.sleep(0.2)

    reader = threading.Thread(target=read)
    reader.start()
    opened.wait(5)
    files.replace_file(source, target)
    reader.join()
    assert target.read_text(encoding="utf-8") == "new"
    assert not source.exists()


def test_a_target_that_stays_locked_raises(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    calls = []

    def refuse(source: object, target: object) -> None:
        calls.append(source)
        raise PermissionError(5, "Access is denied")

    monkeypatch.setattr(files.os, "replace", refuse)
    monkeypatch.setattr(files, "_PAUSE_S", 0)
    with pytest.raises(PermissionError):
        files.replace_file(tmp_path / "a", tmp_path / "b")
    assert len(calls) == (files._ATTEMPTS if os.name == "nt" else 1)


def test_a_project_is_saved_while_it_is_read(tmp_path: Path) -> None:
    store = CampaignStore(str(tmp_path))
    campaign = {"campaign_id": "cmp_0123456789abcdef", "user_id": "alice", "round": 0}
    store.save(campaign)
    stop = threading.Event()

    missing = []

    def poll() -> None:
        while not stop.is_set():
            if store.get("cmp_0123456789abcdef", "alice") is None:
                missing.append(True)

    readers = [threading.Thread(target=poll) for _ in range(3)]
    for reader in readers:
        reader.start()
    try:
        for i in range(60):
            store.save({**campaign, "round": i})
    finally:
        stop.set()
        for reader in readers:
            reader.join()
    assert store.get("cmp_0123456789abcdef", "alice")["round"] == 59
    assert not missing, "a reader was told that the project does not exist"
