"""
One benchmark rollout in a process of its own: `python -m tribos.evolve.worker <request.json> <reply.json>`.

Started by benchmark.subprocess_runner with the candidate's workspace as the working folder and an isolated
environment. The process refuses to run when `tribos` was not imported from that workspace (it would measure the
wrong code) or when the candidate's configuration does not load.
"""

from __future__ import annotations

import asyncio
import json
import random
import socket
import sys
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

MAX_IO_CHARS = 20_000


def _clip(value: Any) -> Any:
    text = json.dumps(value, ensure_ascii=False, default=str)
    if len(text) <= MAX_IO_CHARS:
        return json.loads(text)
    return {"truncated": True, "characters": len(text), "head": text[:MAX_IO_CHARS]}


def close_network() -> None:
    """Refuse every connection that is not to this computer."""
    connect, connect_ex, getaddrinfo = socket.socket.connect, socket.socket.connect_ex, socket.getaddrinfo

    def local(host: Any) -> bool:
        return str(host or "localhost") in ("localhost", "127.0.0.1", "::1", "0.0.0.0")  # noqa: S104  # nosec B104

    def guard(address: Any) -> None:
        if isinstance(address, tuple) and not local(address[0]):
            raise OSError(f"network access is closed in an offline rollout ({address[0]})")

    def safe_connect(self: socket.socket, address: Any) -> None:
        guard(address)
        connect(self, address)

    def safe_connect_ex(self: socket.socket, address: Any) -> int:
        guard(address)
        return connect_ex(self, address)

    def safe_getaddrinfo(host: Any, *args: Any, **kwargs: Any) -> Any:
        guard((host,))
        return getaddrinfo(host, *args, **kwargs)

    socket.socket.connect = safe_connect  # type: ignore[assignment,method-assign]
    socket.socket.connect_ex = safe_connect_ex  # type: ignore[assignment,method-assign]
    socket.getaddrinfo = safe_getaddrinfo


def pinned_factory(spec: dict[str, Any], build: Callable[..., Any]) -> Callable[..., Any]:
    """A model factory that ignores the model and temperature a caller asks for."""

    def factory(model_name: str | None = None, api_key: str | None = None, temperature: float = 0.0, **kw: Any) -> Any:
        return build(model_name=spec["model"], api_key=api_key, temperature=spec["temperature"], **kw)

    return factory


def record_tools(registry: Any, log: list[dict[str, Any]]) -> None:
    """Keep the full arguments and output of every tool call (the run manifest keeps digests only)."""
    execute = registry.execute

    async def recording(tool_name: str, *args: Any, **kwargs: Any) -> Any:
        started = time.perf_counter()
        result = await execute(tool_name, *args, **kwargs)
        log.append({
            "tool_name": tool_name, "arguments": _clip(kwargs), "success": getattr(result, "success", None),
            "error": getattr(result, "error", None), "output": _clip(getattr(result, "data", None)),
            "seconds": round(time.perf_counter() - started, 3),
        })
        return result

    registry.execute = recording


async def rollout(request: dict[str, Any]) -> dict[str, Any]:
    spec = request["spec"]
    import tribos.agents.authoritative_orchestrator as orchestration

    module: Any = orchestration

    if spec["offline"]:
        from tribos.evolve.offline import OfflineModel

        model = OfflineModel(request.get("offline"))
        module.get_llm = lambda *_, **__: model
    else:
        module.get_llm = pinned_factory(spec, module.get_llm)
    orchestrator = module.AuthoritativeOrchestrator()
    tool_io: list[dict[str, Any]] = []
    record_tools(orchestrator.registry, tool_io)
    options = {"effort_level": spec["reasoning_effort"], "budget": {
        "max_tool_calls": spec["max_tool_calls"], "max_llm_calls": spec["max_llm_calls"],
        "max_tokens": spec["max_tokens"], "max_seconds": spec["max_seconds"]}}
    started = time.perf_counter()
    result = await asyncio.wait_for(
        orchestrator.execute_inquiry(
            request["question"], thread_id=f"evolve-{request['task_id']}", model_name=spec["model"],
            enable_web_search=False, user_id="evolve", persist_memory=False, recall_memory=False, project_id=None,
            dataset_ids=None, framework=request.get("framework") or "auto", agent_options=options, interactive=False),
        timeout=spec["max_seconds"] + 60)
    wall = time.perf_counter() - started
    return {"task_id": request["task_id"], "payload": json.loads(json.dumps(result.to_dict(), default=str)),
            "tool_io": tool_io, "wall_s": wall, "error": None}


def main(argv: list[str] | None = None) -> int:
    request_path, reply_path = (argv if argv is not None else sys.argv[1:])[:2]
    request = json.loads(Path(request_path).read_text(encoding="utf-8"))
    import tribos
    from tribos.evolve.config import load_config

    code = Path(str(tribos.__file__)).resolve()
    if not code.is_relative_to(Path.cwd().resolve()):
        print(f"tribos was imported from {code.parent}, not from the workspace {Path.cwd()}", file=sys.stderr)
        return 3
    load_config()  # strict: a candidate with a broken configuration must fail, not run with the defaults
    random.seed(request["spec"]["seed"])
    import numpy as np

    np.random.seed(request["spec"]["seed"] % 4294967295)
    if request["spec"]["offline"]:
        close_network()
    try:
        reply = asyncio.run(rollout(request))
    except Exception as exc:  # noqa: BLE001 - a crash of the pipeline is a result, not a crash of the benchmark
        reply = {"task_id": request["task_id"], "error": f"{type(exc).__name__}: {exc}"}
    Path(reply_path).write_text(json.dumps(reply, ensure_ascii=False), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
