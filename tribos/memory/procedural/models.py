"""
The uniform record of a procedural skill.

A skill is a reusable method (how to set up a stiff ODE, how to repair a Lean tactic), never a fact and never evidence.
Every record states where it applies (`engines`, `preconditions`) and where it does not
(`validity_envelope.not_applicable_when`); a record without them does not validate.

Kinds:
- atomic_skill  one parameterised template
- workflow_dag  ordered steps with dependencies; steps may name other skills
- pitfall_card  a failure and the change that avoided it, taken from a retry that succeeded
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from typing import Annotated, Any, Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StringConstraints,
    field_validator,
    model_validator,
)

SkillKind = Literal["atomic_skill", "workflow_dag", "pitfall_card"]
SkillStatus = Literal["candidate", "verified", "quarantined", "deprecated"]
Seal = Literal["Lean-verified", "certified_exact", "replicated", "converged_simulation"]
TemplateLanguage = Literal["python", "lean"]
ReviewStatus = Literal["not_required", "pending", "approved", "rejected"]

SEALS: tuple[Seal, ...] = ("Lean-verified", "certified_exact", "replicated", "converged_simulation")
ENGINES = ("dynamis", "axiom", "calcula", "physis", "lean")
SKILL_ID_RE = re.compile(r"^[a-z][a-z0-9]*(?:\.[a-z0-9][a-z0-9_]*)+$")
MAX_TEMPLATE_CHARS = 8000

Line = Annotated[str, StringConstraints(strip_whitespace=True, min_length=3, max_length=400)]
Tag = Annotated[
    str,
    StringConstraints(
        strip_whitespace=True, to_lower=True, min_length=2, max_length=40, pattern=r"^[a-zA-Z0-9][a-zA-Z0-9_\- ]*$"
    ),
]


class _Record(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Regime(_Record):
    """A range of a dimensionless group inside which the procedure was seen to work, for example Re from 0 to 2300."""

    group: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=60)]
    low: float | None = None
    high: float | None = None

    @model_validator(mode="after")
    def _bounded(self) -> Regime:
        bounds = [b for b in (self.low, self.high) if b is not None]
        if not bounds:
            raise ValueError("a regime needs a lower or an upper bound")
        if not all(math.isfinite(b) for b in bounds):
            raise ValueError("the bounds of a regime are finite numbers")
        if self.low is not None and self.high is not None and self.low > self.high:
            raise ValueError("the lower bound of a regime is above its upper bound")
        return self


class ValidityEnvelope(_Record):
    not_applicable_when: list[Line] = Field(min_length=1, max_length=20)
    regimes: list[Regime] = Field(default_factory=list, max_length=12)
    units: dict[str, str] = Field(default_factory=dict, max_length=30)
    assumptions: list[Line] = Field(default_factory=list, max_length=20)


class ProcedureStep(_Record):
    id: Annotated[str, StringConstraints(pattern=r"^[a-z0-9_]{1,40}$")]
    action: Line
    uses_skill: str | None = None
    depends_on: list[str] = Field(default_factory=list, max_length=12)


class SourceRef(_Record):
    source_finding_id: str
    verification_seal: Seal
    run_id: str = ""
    created_at: float


class Provenance(SourceRef):
    """Where the skill came from. `merged` lists later sealed findings that yielded the same procedure."""

    seal_detail: str = ""
    merged: list[SourceRef] = Field(default_factory=list)


class SkillStats(_Record):
    retrievals: int = 0
    verified_passes: int = 0
    failed_runs: int = 0


class SkillDraft(_Record):
    """What a distiller or a person proposes. It carries no status, seal or statistics: only admission sets those."""

    skill_id: Annotated[str, StringConstraints(max_length=100)]
    kind: SkillKind
    engines: list[str] = Field(min_length=1, max_length=5)
    domain_tags: list[Tag] = Field(default_factory=list, max_length=12)
    summary: Annotated[str, StringConstraints(strip_whitespace=True, min_length=10, max_length=400)]
    preconditions: list[Line] = Field(min_length=1, max_length=20)
    validity_envelope: ValidityEnvelope
    procedure_steps: list[ProcedureStep] = Field(min_length=1, max_length=20)
    template_language: TemplateLanguage = "python"
    executable_template: Annotated[str, StringConstraints(min_length=1, max_length=MAX_TEMPLATE_CHARS)]
    smoke_test: Annotated[str, StringConstraints(min_length=1, max_length=4000)]
    failure_signature: Annotated[str, StringConstraints(strip_whitespace=True, max_length=400)] = ""

    @field_validator("skill_id")
    @classmethod
    def _id_form(cls, value: str) -> str:
        if not SKILL_ID_RE.match(value):
            raise ValueError("skill_id has the form engine.name_of_the_procedure, in lower case")
        return value

    @field_validator("engines")
    @classmethod
    def _known_engines(cls, value: list[str]) -> list[str]:
        engines = list(dict.fromkeys(str(v).strip().lower() for v in value))
        unknown = [e for e in engines if e not in ENGINES]
        if unknown:
            raise ValueError(f"unknown engine(s) {', '.join(unknown)}; known: {', '.join(ENGINES)}")
        return engines

    @field_validator("procedure_steps", mode="before")
    @classmethod
    def _plain_steps(cls, value: Any) -> Any:
        """Plain sentences are accepted as steps in the order given."""
        if not isinstance(value, list):
            return value
        return [{"id": f"s{i}", "action": v} if isinstance(v, str) else v for i, v in enumerate(value, 1)]

    @model_validator(mode="after")
    def _kind_rules(self) -> SkillDraft:
        ids = [s.id for s in self.procedure_steps]
        if len(set(ids)) != len(ids):
            raise ValueError("two procedure steps have the same id")
        for step in self.procedure_steps:
            missing = [d for d in step.depends_on if d not in ids]
            if missing:
                raise ValueError(f"step {step.id} depends on unknown step(s) {', '.join(missing)}")
        if _has_cycle({s.id: s.depends_on for s in self.procedure_steps}):
            raise ValueError("the procedure steps depend on each other in a circle")
        if self.kind == "workflow_dag" and len(self.procedure_steps) < 2:
            raise ValueError("a workflow has at least two steps")
        if self.kind == "workflow_dag" and not any(s.depends_on for s in self.procedure_steps):
            raise ValueError("a workflow states which steps depend on which")
        if self.kind == "pitfall_card" and len(self.failure_signature) < 5:
            raise ValueError("a pitfall card states the failure it avoids (failure_signature)")
        return self

    def content_hash(self) -> str:
        """Hash of the procedure itself, without its identifier, so the same procedure is recognised under any name."""
        body = self.model_dump(include=set(SkillDraft.model_fields) - {"skill_id"})
        return hashlib.sha256(json.dumps(body, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()


class Skill(SkillDraft):
    """One stored version. The content of a version never changes; its status, review and statistics do."""

    version: int = Field(ge=1)
    status: SkillStatus = "candidate"
    status_reason: str = ""
    scope: str
    review_status: ReviewStatus = "not_required"
    reviewed_by: str | None = None
    review_note: str = ""
    provenance: Provenance
    stats: SkillStats = Field(default_factory=SkillStats)

    @property
    def ref(self) -> str:
        return f"{self.skill_id}@{self.version}"

    @property
    def project_id(self) -> str | None:
        return self.scope.partition(":")[2] if self.scope.startswith("project:") else None

    def draft(self) -> SkillDraft:
        return SkillDraft(**self.model_dump(include=set(SkillDraft.model_fields)))


def _has_cycle(graph: dict[str, list[str]]) -> bool:
    remaining = {node: set(deps) for node, deps in graph.items()}
    while remaining:
        free = [node for node, deps in remaining.items() if not deps & remaining.keys()]
        if not free:
            return True
        for node in free:
            del remaining[node]
    return False


def user_scope(user_id: str) -> str:
    if not str(user_id or "").strip():
        raise ValueError("a personal skill needs a user id")
    return f"user:{str(user_id).strip()}"


def project_scope(project_id: str) -> str:
    if not str(project_id or "").strip():
        raise ValueError("a project skill needs a project id")
    return f"project:{str(project_id).strip()}"


__all__ = [
    "ENGINES",
    "SEALS",
    "Provenance",
    "ProcedureStep",
    "Regime",
    "ReviewStatus",
    "Seal",
    "Skill",
    "SkillDraft",
    "SkillKind",
    "SkillStats",
    "SkillStatus",
    "SourceRef",
    "ValidityEnvelope",
    "project_scope",
    "user_scope",
]
