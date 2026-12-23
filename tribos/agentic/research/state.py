"""The state of a research project between two rounds: everything the planner and the judge are given.

A round starts from three things and nothing else: the anchor (goal, hypotheses, what would refute them, deliverables),
the CampaignState below, and `artifact://` references that can be opened on demand. No transcript and no summary written
by a model travels from one round to the next, so the prompt of round 40 is no longer than that of round 4.

The state is worked out by code (state_reducer.reduce_state) from the ledger and the charter. After each judged round it
is written to <project>_files/artifacts/state/state_r001.json, state_r002.json, ... Files are only ever added; each holds
the SHA-256 of the one before it, so a changed or missing file is noticed.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import uuid
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError

logger = logging.getLogger(__name__)

SCHEMA_VERSION = 1
_FILE_RE = re.compile(r"^state_r(\d{3,5})\.json$")
# JSON full of numbers and ids has fewer characters per token than prose (about 4, tribos.agentic.budget).
_BYTES_PER_TOKEN = 3


def count_tokens(text: str) -> int:
    """An upper estimate of the tokens of `text` (no tokeniser is bundled)."""
    return -(-len(text.encode("utf-8")) // _BYTES_PER_TOKEN)


class _Model(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class BudgetRemaining(_Model):
    """What is left of the ceilings. A research project has no token ceiling, so none is stated."""

    rounds: int = 0
    wall_clock_sec: int = 0
    solver_runs: int = 0


class HypothesisState(_Model):
    id: str
    statement: str
    falsification_criteria: str
    status: Literal["open", "supported", "refuted", "inconclusive"] = "open"
    evidence_finding_ids: list[str] = Field(default_factory=list)
    evidence_omitted: int = 0


class DeliverableState(_Model):
    id: str
    title: str
    acceptance: str
    needs: str  # the verification tier, or the seal of a solver run
    status: str = "open"
    evidence_finding_ids: list[str] = Field(default_factory=list)
    evidence_omitted: int = 0


class ParetoEntry(_Model):
    finding_id: str
    seal: str  # the seal of a solver run, else the verification tier
    params: dict[str, str] = Field(default_factory=dict)
    objectives: dict[str, float]
    artifact_ref: str


class FindingCard(_Model):
    """A finding of an earlier round that an unsettled question rests on."""

    finding_id: str
    test_id: str
    status: str
    seal: str
    text: str
    artifact_ref: str


class FailureCluster(_Model):
    """Runs that failed the same way, and where in the parameter space."""

    cluster: str
    engine: str
    count: int
    params: dict[str, str] = Field(default_factory=dict)  # the range over the cluster, in SI units
    example_finding_id: str
    example_param_hash: str
    artifact_ref: str


class RoundDelta(_Model):
    """The last round only."""

    round: int = 0
    completed_tests: list[str] = Field(default_factory=list)
    duplicates: list[str] = Field(default_factory=list)
    judge_changes: list[str] = Field(default_factory=list)
    discrepancies: list[str] = Field(default_factory=list)
    headline: str = ""


class CampaignState(_Model):
    schema_version: int = SCHEMA_VERSION
    campaign_id: str
    round: int = 0
    budget_remaining: BudgetRemaining = Field(default_factory=BudgetRemaining)
    goal: str
    hypotheses: list[HypothesisState] = Field(default_factory=list)
    deliverables: list[DeliverableState] = Field(default_factory=list)
    pareto_frontier: list[ParetoEntry] = Field(default_factory=list)
    findings_in_play: list[FindingCard] = Field(default_factory=list)
    findings_by_seal: dict[str, str] = Field(default_factory=dict)  # every finding: seal, tier or status -> "F1-F4, F9"
    last_round_delta: RoundDelta = Field(default_factory=RoundDelta)
    failure_frontier: list[FailureCluster] = Field(default_factory=list)
    open_tests: list[str] = Field(default_factory=list)
    tests_by_status: dict[str, int] = Field(default_factory=dict)
    recent_artifact_refs: list[str] = Field(default_factory=list)
    rounds_without_progress: int = 0
    hypervolume_gain: float | None = None  # of the last round; None without objectives or without a frontier
    omitted: dict[str, int] = Field(default_factory=dict)  # entries left out per list; all are in full_record_ref
    full_record_ref: str = ""
    prev_sha256: str = ""

    @property
    def anchor(self) -> list[tuple[str, str, str]]:
        """What may never change or go missing between rounds: every hypothesis with what refutes it."""
        return [(h.id, h.statement, h.falsification_criteria) for h in self.hypotheses]

    def to_json(self) -> str:
        return json.dumps(self.model_dump(mode="json"), ensure_ascii=False, separators=(",", ":"))

    def tokens(self) -> int:
        return count_tokens(self.to_json())

    def for_prompt(self) -> str:
        """The state without the texts the anchor already gives in full."""
        data = self.model_dump(mode="json", exclude={"goal", "schema_version", "prev_sha256"})
        for row in data["hypotheses"]:
            row.pop("statement"), row.pop("falsification_criteria")
        for row in data["deliverables"]:
            row.pop("title"), row.pop("acceptance")
        return json.dumps(data, ensure_ascii=False, separators=(",", ":"))


# =============================================================================
# Snapshots


def _name(round_no: int) -> str:
    return f"state_r{round_no:03d}.json"


class SnapshotStore:
    """The snapshots of one project: <artifacts>/state/."""

    def __init__(self, artifacts_root: str | os.PathLike[str]) -> None:
        self.directory = Path(artifacts_root) / "state"

    def rounds(self) -> list[int]:
        if not self.directory.is_dir():
            return []
        return sorted(int(m.group(1)) for m in (_FILE_RE.match(p.name) for p in self.directory.iterdir()) if m)

    def load(self, round_no: int) -> CampaignState | None:
        """A snapshot, or None when it is missing or cannot be read."""
        path = self.directory / _name(round_no)
        try:
            state = CampaignState.model_validate_json(path.read_text(encoding="utf-8"))
        except FileNotFoundError:
            return None
        except (OSError, ValueError, ValidationError) as exc:
            logger.warning("Research state %s cannot be read: %s", path.name, type(exc).__name__)
            return None
        return state if state.schema_version == SCHEMA_VERSION and state.round == round_no else None

    def digest(self, round_no: int) -> str:
        try:
            return hashlib.sha256((self.directory / _name(round_no)).read_bytes()).hexdigest()
        except OSError:
            return ""

    def append(self, state: CampaignState) -> CampaignState:
        """Write the snapshot of a round. An existing file is never replaced: it is the record of what happened."""
        earlier = [r for r in self.rounds() if r < state.round]
        state = state.model_copy(update={"prev_sha256": self.digest(earlier[-1]) if earlier else ""})
        self.directory.mkdir(parents=True, exist_ok=True)
        target = self.directory / _name(state.round)
        temporary = self.directory / f".{uuid.uuid4().hex}.tmp"
        try:
            with open(temporary, "w", encoding="utf-8", newline="\n") as fh:
                fh.write(state.to_json())
                fh.flush()
                os.fsync(fh.fileno())
            try:
                os.link(temporary, target)  # fails when the target exists, and never shows half a file
            except FileExistsError:
                logger.warning("Research state %s exists already and stays as it is", target.name)
            except OSError:  # a file system without hard links
                if not target.exists():
                    os.replace(temporary, target)
        finally:
            temporary.unlink(missing_ok=True)
        return state

    def broken_links(self) -> list[int]:
        """The rounds whose snapshot does not name the file before it, as when one was edited or deleted."""
        out, before = [], 0
        for r in self.rounds():
            state = self.load(r)
            if state is None or state.prev_sha256 != (self.digest(before) if before else ""):
                out.append(r)
            before = r
        return out


__all__ = ["BudgetRemaining", "CampaignState", "DeliverableState", "FailureCluster", "FindingCard", "HypothesisState",
           "ParetoEntry", "RoundDelta", "SnapshotStore", "count_tokens"]
