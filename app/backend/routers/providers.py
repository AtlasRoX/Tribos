"""
AI providers (tribos/utils/llm/providers.py): which ones exist, the ones the user adds, and the models they serve.

- GET /api/providers
- POST /api/providers {name, base_url, models?, needs_key?}: add any provider with an OpenAI-compatible API
- PATCH /api/providers/{id} {models}: the models to offer
- DELETE /api/providers/{id}: remove an added provider
- POST /api/providers/{id}/models {api_key?}: the models it serves now; also the check that a key works

Keys are never stored or returned here. Adding, changing and removing need TRIBOS_PROVIDER_SETTINGS (by default only
where the user owns the server): the server sends requests to the address given.
"""

from __future__ import annotations

import asyncio
from collections.abc import Callable
from typing import Any

from fastapi import APIRouter, Depends, HTTPException, Path
from pydantic import BaseModel, ConfigDict, Field

from app.backend.auth import get_current_user
from tribos.utils.llm import providers
from tribos.utils.llm.providers import (
    KeyRefusedError,
    Provider,
    ProviderError,
    UnknownProviderError,
    key_problem,
    usable_key,
)

router = APIRouter(prefix="/api/providers", tags=["providers"])

ProviderIdPath = Path(..., pattern=r"^[a-z][a-z0-9-]{1,30}$")


class NewProvider(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str = Field(..., min_length=1, max_length=60)
    base_url: str = Field(..., min_length=1, max_length=300)
    models: list[str] = Field(default_factory=list, max_length=60)
    needs_key: bool = True


class ModelChoice(BaseModel):
    model_config = ConfigDict(extra="forbid")

    models: list[str] = Field(..., max_length=60)


class ListRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    api_key: str | None = Field(default=None, max_length=500)


def _public(p: Provider) -> dict[str, Any]:
    return {
        "id": p.id, "name": p.name, "available": providers.available(p), "needs_key": p.needs_key, "local": p.local,
        "custom": p.custom, "base_url": p.base_url if p.custom or p.local else None, "key_env": p.key_env,
        "key_from_environment": providers.key_from_environment(p), "key_url": p.key_url, "note": p.note, "models": [{"id": m.id, "name": m.name} for m in p.models],
    }


async def _call(fn: Callable[..., Any], *args: Any) -> Any:
    try:
        return await asyncio.to_thread(fn, *args)
    except UnknownProviderError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ProviderError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except OSError as exc:
        raise HTTPException(status_code=500, detail="The provider settings could not be saved on this computer.") from exc


def _require_editable() -> None:
    if not providers.editable():
        raise HTTPException(status_code=403, detail="Whoever runs this server decides which AI providers it offers.")


@router.get("")
async def list_providers(_user: str = Depends(get_current_user)) -> dict[str, Any]:
    found = await _call(providers.all_providers)
    return {"providers": [_public(p) for p in found], "editable": providers.editable()}


@router.post("", status_code=201)
async def add_provider(body: NewProvider, _user: str = Depends(get_current_user)) -> dict[str, Any]:
    _require_editable()
    return _public(await _call(providers.add_provider, body.name, body.base_url, body.models, body.needs_key))


@router.patch("/{provider_id}")
async def choose_models(
    body: ModelChoice, provider_id: str = ProviderIdPath, _user: str = Depends(get_current_user)
) -> dict[str, Any]:
    _require_editable()
    return _public(await _call(providers.set_models, provider_id, body.models))


@router.delete("/{provider_id}")
async def remove_provider(provider_id: str = ProviderIdPath, _user: str = Depends(get_current_user)) -> dict[str, Any]:
    _require_editable()
    await _call(providers.remove_provider, provider_id)
    return {"status": "removed", "id": provider_id}


@router.post("/{provider_id}/models")
async def provider_models(
    body: ListRequest, provider_id: str = ProviderIdPath, _user: str = Depends(get_current_user)
) -> dict[str, Any]:
    from tribos.utils.llm.compat import list_models  # loads the OpenAI client library

    provider = await _call(providers.get_provider, provider_id)
    key = usable_key(body.api_key)
    if key is None:
        # Without a key of their own, only the owner of the server may make it ask (with its key, or on its network).
        _require_editable()
        key = providers.server_key(provider)
    if key is None and provider.needs_key:
        raise HTTPException(status_code=422, detail=f"Add the {provider.name} API key first.")
    if problem := key_problem(key):
        raise HTTPException(status_code=400, detail=problem)
    try:
        return {"models": await list_models(provider, key)}
    except KeyRefusedError as exc:
        # A status of its own: the page does not save a refused key, but does when the provider is only out of reach.
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except ProviderError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
