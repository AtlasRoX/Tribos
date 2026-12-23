"""
Who may see and decide about stored skills. Same rules as project memory: members read, owners and editors decide,
and a non-member learns nothing, not even that the project exists.
"""

from __future__ import annotations

from typing import Any, Literal

from tribos.utils.memory.project_store import ProjectAccessError, ProjectStore

from .admission import AdmissionGate, AdmissionResult
from .models import Skill, SkillStatus, project_scope, user_scope
from .store import SkillStore, SkillStoreError


def _role(projects: ProjectStore, project_id: str, user_id: str, *allowed: str) -> str:
    role = projects.role(project_id, user_id)
    if role is None:
        raise ProjectAccessError(404, "Project not found")
    if allowed and role not in allowed:
        raise ProjectAccessError(403, f"This needs the role {' or '.join(allowed)}.")
    return role


def scope_for(projects: ProjectStore, user_id: str, project_id: str | None, *, decide: bool = False) -> str:
    """The scope to work on: the caller's own, or the project's when the caller's role allows it."""
    if project_id is None:
        return user_scope(user_id)
    _role(projects, project_id, user_id, *(("owner", "editor") if decide else ()))
    return project_scope(project_id)


def list_skills(
    store: SkillStore,
    projects: ProjectStore,
    user_id: str,
    project_id: str | None = None,
    *,
    status: SkillStatus | None = None,
    review: str | None = None,
) -> list[Skill]:
    found = store.list_skills([scope_for(projects, user_id, project_id)], [status] if status else None)
    return [s for s in found if review is None or s.review_status == review]


def history(
    store: SkillStore, projects: ProjectStore, user_id: str, skill_id: str, project_id: str | None = None
) -> dict[str, Any]:
    """Every version of a skill, oldest first, and everything that happened to it."""
    scope = scope_for(projects, user_id, project_id)
    versions = [s for s in store.list_skills([scope]) if s.skill_id == skill_id]
    if not versions:
        raise ProjectAccessError(404, "Skill not found")
    return {"versions": sorted(versions, key=lambda s: s.version), "events": store.events(scope, skill_id)}


def review_skill(
    gate: AdmissionGate,
    projects: ProjectStore,
    project_id: str,
    skill_id: str,
    version: int,
    user_id: str,
    decision: Literal["approve", "reject"],
    note: str = "",
) -> AdmissionResult:
    """An owner's or editor's decision. Approval still needs the smoke test to pass; it cannot replace a seal or a test."""
    scope = scope_for(projects, user_id, project_id, decide=True)
    skill = gate.store.get(scope, skill_id, version)
    if skill is None:
        raise ProjectAccessError(404, "Skill not found")
    key = (scope, skill_id, version)
    if decision == "reject":
        if skill.status == "deprecated":
            raise SkillStoreError(f"{skill.ref} is no longer in use.")
        gate.store.set_review(*key, "rejected", user_id, note)
        out = AdmissionResult(
            "rejected",
            note or "rejected in review",
            gate.store.set_status(*key, "deprecated", f"rejected in review{': ' + note if note else ''}", user_id),
        )
    else:
        if skill.status != "candidate":
            raise SkillStoreError(f"Only a candidate can be approved; {skill.ref} is {skill.status}.")
        out = gate.promote(gate.store.set_review(*key, "approved", user_id, note), user_id)
    projects.log_event(
        project_id,
        user_id,
        f"skill.{'rejected' if decision == 'reject' else 'approved'}",
        "skill",
        skill.ref,
        note[:300],
    )
    return out


def retire(store: SkillStore, scope: str, skill_id: str, version: int, actor: str, note: str = "") -> Skill:
    """Take a skill out of use. It stays in the store with its history."""
    if store.get(scope, skill_id, version) is None:
        raise ProjectAccessError(404, "Skill not found")
    return store.set_status(scope, skill_id, version, "deprecated", note or "retired by a person", actor)


__all__ = ["history", "list_skills", "retire", "review_skill", "scope_for"]
