"""The archive: lineage, the Pareto frontier, parent sampling and what the proposer may learn from it."""

from __future__ import annotations

import json
import random
from collections import Counter
from pathlib import Path

import pytest

from tribos.evolve.archive import Archive, Entry, dominates, frontier

from .test_gate import metrics


def entry(cid: str, parent: str | None = "baseline", status: str = "accepted", **kw: object) -> Entry:
    return Entry.model_validate({"id": cid, "parent_id": parent, "status": status, "fingerprint": cid, **kw})


@pytest.fixture
def archive(tmp_path: Path) -> Archive:
    a = Archive(tmp_path / "archive.json", {"run_id": "r"})
    a.add(entry("baseline", None, "baseline", combined=metrics(5)))
    a.add(entry("c1", combined=metrics(6)))
    a.add(entry("c2", "c1", combined=metrics(5, tokens=500)))
    a.add(entry("c3", "c1", "rejected", stage="regression", reasons=["rate 0.4 on t7"], combined=metrics(9)))
    return a


def test_dominance_needs_one_better_and_none_worse() -> None:
    assert dominates((1, 0, 0, 0), (0, 0, 0, 0))
    assert not dominates((1, -1, 0, 0), (0, 0, 0, 0)) and not dominates((0, 0, 0, 0), (0, 0, 0, 0))
    assert frontier({"a": (1, 0, 0, 0), "b": (0, 0, 1, 0), "c": (0, 0, 0, 0)}) == {"a", "b"}


def test_a_rejected_candidate_is_kept_but_is_neither_parent_nor_on_the_frontier(archive: Archive) -> None:
    assert [e.id for e in archive.entries.values() if e.pareto] == ["c1", "c2"]
    assert [e.id for e in archive.ranked()] == ["c1", "c2"]
    rng = random.Random(1)
    drawn = Counter(archive.sample_parent(rng).id for _ in range(3000))
    assert set(drawn) == {"baseline", "c1", "c2"}
    assert drawn["c2"] > drawn["c1"] > drawn["baseline"]  # frontier without children, with two, dominated


def test_sampling_is_reproducible_and_lineage_reaches_the_baseline(archive: Archive) -> None:
    a = [archive.sample_parent(random.Random(7)).id for _ in range(3)]
    assert a == [archive.sample_parent(random.Random(7)).id for _ in range(3)]
    assert archive.lineage("c2") == ["baseline", "c1", "c2"]


def test_the_file_holds_every_candidate_and_the_history_hides_the_scores(archive: Archive) -> None:
    saved = json.loads(archive.path.read_text(encoding="utf-8"))
    assert [c["id"] for c in saved["candidates"]] == ["baseline", "c1", "c2", "c3"]
    assert saved["candidates"][3]["parent_id"] == "c1" and saved["candidates"][1]["pareto"] is True
    history = archive.history()
    assert history[-1] == {"id": "c3", "parent": "c1", "changes": [], "result": "rejected at the regression stage"}
    assert "t7" not in json.dumps(history) and "0.4" not in json.dumps(history)


def test_ids_are_unique_and_parents_exist(archive: Archive) -> None:
    with pytest.raises(ValueError, match="already"):
        archive.add(entry("c1"))
    with pytest.raises(ValueError, match="unknown parent"):
        archive.add(entry("c9", "nobody"))
