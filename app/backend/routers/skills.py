"""
Stored methods (procedural memory, tribos/memory/procedural): the caller's own and those of their projects.

Skills are created only by the admission gate, from findings with a passing verification seal; there is no route that
adds or edits one. People read them, decide about project candidates, and take skills out of use.

- GET /api/skills?status=, GET /api/skills/{skill_id}/history
- POST /api/skills/{skill_id}/retire {version, note?}, POST /api/skills/{skill_id}/recheck {version}
- the same under /api/projects/{project_id}/skills (members read; owners and editors decide), and
  POST /api/projects/{project_id}/skills/{skill_id}/review {version, decision, note?}
"""

from __future__ import annotations

import asyncio
from collections.abc import Callable
from typing import Any, Literal

from fastapi import APIRouter, Depends, HTTPException, Path, Query
from pydantic import BaseModel, ConfigDict, Field

from app.backend.auth import get_current_user
from tribos.agentic.procedural_memory import feature_enabled
from tribos.memory.procedural import maintenance, review
from tribos.memory.procedural.admission import AdmissionGate, AdmissionResult
from tribos.memory.procedural.models import SkillStatus
from tribos.memory.procedural.store import SkillStoreError, get_skill_store
from tribos.utils.memory.project_store import PROJECT_ID_RE, ProjectAccessError, get_project_store

router = APIRouter(tags=["skills"])

SkillIdPath = Path(..., pattern=r"^[a-z][a-z0-9_.]{2,99}$")
ReviewState = Literal["pending", "approved", "rejected"]


class VersionRef(BaseModel):
    model_config = ConfigDict(extra="forbid")

    version: int = Field(..., ge=1)
    note: str = Field(default="", max_length=300)


class SkillReview(VersionRef):
    decision: Literal["approve", "reject"]


def _project(project_id: str = Path(..., min_length=4, max_length=64)) -> str:
    if not PROJECT_ID_RE.match(project_id):
        raise HTTPException(status_code=404, detail="Project not found")
    return project_id


async def _call(fn: Callable[..., Any], *args: Any, **kwargs: Any) -> Any:
    try:
        return await asyncio.to_thread(fn, *args, **kwargs)
    except ProjectAccessError as exc:
        raise HTTPException(status_code=exc.status, detail=str(exc)) from exc
    except SkillStoreError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc


async def _list(
    user_id: str, project_id: str | None, status: SkillStatus | None, state: ReviewState | None
) -> dict[str, Any]:
    skills = await _call(
        review.list_skills, get_skill_store(), get_project_store(), user_id, project_id, status=status, review=state
    )
    return {"skills": [s.model_dump() for s in skills], "enabled": feature_enabled()}


async def _history(user_id: str, project_id: str | None, skill_id: str) -> dict[str, Any]:
    out = await _call(review.history, get_skill_store(), get_project_store(), user_id, skill_id, project_id)
    return {"versions": [s.model_dump() for s in out["versions"]], "events": out["events"]}


def _result(out: AdmissionResult) -> dict[str, Any]:
    return {"decision": out.decision, "reason": out.reason, "skill": out.skill.model_dump() if out.skill else None}


async def _retire(user_id: str, project_id: str | None, skill_id: str, req: VersionRef) -> dict[str, Any]:
    scope = await _call(review.scope_for, get_project_store(), user_id, project_id, decide=True)
    return (await _call(review.retire, get_skill_store(), scope, skill_id, req.version, user_id, req.note)).model_dump()


async def _recheck(user_id: str, project_id: str | None, skill_id: str, req: VersionRef) -> dict[str, Any]:
    scope = await _call(review.scope_for, get_project_store(), user_id, project_id, decide=True)
    return _result(
        await _call(maintenance.recheck, AdmissionGate(get_skill_store()), scope, skill_id, req.version, user_id)
    )


# -- The caller's own skills ----------------------------------------------------------------------------------------


@router.get("/api/skills")
async def my_skills(
    status: SkillStatus | None = Query(default=None), user_id: str = Depends(get_current_user)
) -> dict[str, Any]:
    return await _list(user_id, None, status, None)


@router.get("/api/skills/{skill_id}/history")
async def my_skill_history(skill_id: str = SkillIdPath, user_id: str = Depends(get_current_user)) -> dict[str, Any]:
    return await _history(user_id, None, skill_id)


@router.post("/api/skills/{skill_id}/retire")
async def retire_my_skill(
    req: VersionRef, skill_id: str = SkillIdPath, user_id: str = Depends(get_current_user)
) -> dict[str, Any]:
    return await _retire(user_id, None, skill_id, req)


@router.post("/api/skills/{skill_id}/recheck")
async def recheck_my_skill(
    req: VersionRef, skill_id: str = SkillIdPath, user_id: str = Depends(get_current_user)
) -> dict[str, Any]:
    return await _recheck(user_id, None, skill_id, req)


# -- A project's skills ---------------------------------------------------------------------------------------------


@router.get("/api/projects/{project_id}/skills")
async def project_skills(
    project_id: str = Depends(_project),
    status: SkillStatus | None = Query(default=None),
    review_status: ReviewState | None = Query(default=None),
    user_id: str = Depends(get_current_user),
) -> dict[str, Any]:
    return await _list(user_id, project_id, status, review_status)


@router.get("/api/projects/{project_id}/skills/{skill_id}/history")
async def project_skill_history(
    project_id: str = Depends(_project), skill_id: str = SkillIdPath, user_id: str = Depends(get_current_user)
) -> dict[str, Any]:
    return await _history(user_id, project_id, skill_id)


@router.post("/api/projects/{project_id}/skills/{skill_id}/review")
async def review_project_skill(
    req: SkillReview,
    project_id: str = Depends(_project),
    skill_id: str = SkillIdPath,
    user_id: str = Depends(get_current_user),
) -> dict[str, Any]:
    return _result(
        await _call(
            review.review_skill,
            AdmissionGate(get_skill_store()),
            get_project_store(),
            project_id,
            skill_id,
            req.version,
            user_id,
            req.decision,
            req.note,
        )
    )


@router.post("/api/projects/{project_id}/skills/{skill_id}/retire")
async def retire_project_skill(
    req: VersionRef,
    project_id: str = Depends(_project),
    skill_id: str = SkillIdPath,
    user_id: str = Depends(get_current_user),
) -> dict[str, Any]:
    return await _retire(user_id, project_id, skill_id, req)


@router.post("/api/projects/{project_id}/skills/{skill_id}/recheck")
async def recheck_project_skill(
    req: VersionRef,
    project_id: str = Depends(_project),
    skill_id: str = SkillIdPath,
    user_id: str = Depends(get_current_user),
) -> dict[str, Any]:
    return await _recheck(user_id, project_id, skill_id, req)
