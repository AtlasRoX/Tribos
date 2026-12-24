"""
The archive of every candidate a run evaluated: lineage, metrics, Pareto frontier and parent sampling.

Greedy search keeps only the best candidate and gets stuck. The archive keeps every accepted one and samples parents
from it with a preference for the Pareto frontier and for candidates that have few children, so an unusual but sound
harness can still lead somewhere. Rejected candidates stay on record with the stage and the reason, and are never
parents.
"""

from __future__ import annotations

import math
import random
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field

from .benchmark import Metrics
from .trace_store import write_json

Objectives = tuple[float, float, float, float]
BASELINE_ID = "baseline"


def dominates(a: Objectives, b: Objectives) -> bool:
    """Pareto dominance, every objective maximised: nowhere worse and somewhere better."""
    return all(x >= y for x, y in zip(a, b, strict=True)) and any(x > y for x, y in zip(a, b, strict=True))


def frontier(points: dict[str, Objectives]) -> set[str]:
    return {k for k, p in points.items() if not any(dominates(q, p) for j, q in points.items() if j != k)}


class Entry(BaseModel):
    id: str
    parent_id: str | None
    status: Literal["baseline", "accepted", "rejected"]
    stage: str = ""  # the gate stage that rejected it
    reasons: list[str] = Field(default_factory=list)
    fingerprint: str
    surface: str = ""
    failure_mode: str = ""
    rationale: str = ""
    expected_effect: str = ""
    changes: list[str] = Field(default_factory=list)
    evidence: list[str] = Field(default_factory=list)
    train: Metrics | None = None
    regression: Metrics | None = None
    combined: Metrics | None = None  # both splits together: what candidates are ranked by
    evidence_of_gain: dict[str, Any] | None = None  # the paired statistics against the parent (gate.Evidence)
    pareto: bool = False
    children: int = 0
    created_at: str = Field(default_factory=lambda: datetime.now(UTC).isoformat(timespec="seconds"))


class Archive:
    def __init__(self, path: Path, meta: dict[str, Any] | None = None) -> None:
        self.path = path
        self.meta = dict(meta or {})
        self.entries: dict[str, Entry] = {}

    def add(self, entry: Entry) -> None:
        if entry.id in self.entries:
            raise ValueError(f"candidate {entry.id} is already in the archive")
        if entry.parent_id is not None:
            if entry.parent_id not in self.entries:
                raise ValueError(f"unknown parent: {entry.parent_id}")
            self.entries[entry.parent_id].children += 1
        self.entries[entry.id] = entry
        front = frontier({e.id: e.combined.objectives() for e in self.eligible() if e.combined})
        for e in self.entries.values():
            e.pareto = e.id in front
        self.save()

    def eligible(self) -> list[Entry]:
        """The candidates that passed every gate, and the baseline."""
        return [e for e in self.entries.values() if e.status != "rejected"]

    def tried(self) -> set[str]:
        return {e.fingerprint for e in self.entries.values()}

    def sample_parent(self, rng: random.Random) -> Entry:
        pool = self.eligible()
        if not pool:
            raise ValueError("the archive is empty")
        weights = [(3.0 if e.pareto else 1.0) / (1 + e.children) for e in pool]
        return rng.choices(pool, weights=weights, k=1)[0]

    def ranked(self) -> list[Entry]:
        """Accepted candidates on the frontier, best first: verified rate, then defects, tokens and time."""
        front = [e for e in self.eligible() if e.pareto and e.status == "accepted" and e.combined]
        return sorted(front, key=lambda e: e.combined.objectives() if e.combined else (-math.inf,) * 4, reverse=True)

    def lineage(self, candidate: str) -> list[str]:
        out: list[str] = []
        node: str | None = candidate
        while node is not None:
            out.append(node)
            node = self.entries[node].parent_id
        return out[::-1]

    def history(self) -> list[dict[str, Any]]:
        """Earlier attempts as the proposer may see them: the change and the stage that ended it, and no score or
        reason from the hidden splits."""
        return [{"id": e.id, "parent": e.parent_id, "changes": e.changes,
                 "result": "accepted" if e.status == "accepted" else f"rejected at the {e.stage} stage"}
                for e in self.entries.values() if e.status != "baseline"]

    def save(self) -> None:
        write_json(self.path, {"meta": self.meta, "candidates": [e.model_dump() for e in self.entries.values()]})


def combine(parts: Sequence[Sequence[Any]]) -> Metrics:
    """Metrics over the results of several splits together."""
    return Metrics.of([r for part in parts for r in part])
