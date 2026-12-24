"""
One ablation run in a process of its own: `python -m tribos.eval.ablation.worker <request.json> <reply.json>`.

Started by runner.subprocess_execute with an isolated environment that already holds the settings of the configuration.
The process takes out the phases that are switched off, counts and limits what the run spends, and reports which phases
ran. It is told the question and the configuration, never the expected answer.
"""

from __future__ import annotations

import asyncio
import json
import random
import sys
import time
from pathlib import Path
from typing import Any

from ...evolve.worker import close_network, pinned_factory
from .config import LayerToggleConfig
from .metering import Meter, MeteredModel, countable, meter_openai, meter_tools

STOP_GRACE_S = 60.0  # after the time budget, for the final verification


class BrokenToggle(RuntimeError):
    """A switch no longer reaches the pipeline. No result of this configuration would mean anything."""


def remove_phases(names: tuple[str, ...]) -> None:
    """Switch phases off for this process. A phase that is not registered means that the pipeline changed."""
    from ...agentic.runtime import snapshot_phases, unregister_phase

    missing = set(names) - set(snapshot_phases())
    if missing:
        raise BrokenToggle(f"cannot switch off {', '.join(sorted(missing))}: the pipeline has no such phase")
    for name in names:
        unregister_phase(name)


def uncounted_reason(meter: Meter) -> str:
    return (
        f"the client of this model ({meter.uncounted}) does not use the OpenAI SDK, where calls are counted: its "
        "tokens could neither be measured nor capped"
    )


async def ask(request: dict[str, Any], meter: Meter) -> dict[str, Any]:
    from ...agents import authoritative_orchestrator as module
    from ...evolve.benchmark import RunSpec

    spec = RunSpec.model_validate(request["spec"])
    config = LayerToggleConfig.model_validate(request["config"])
    pipeline: Any = module
    if spec.offline:
        from ...evolve.offline import OfflineModel

        model = MeteredModel(OfflineModel(request.get("offline")), meter)
        pipeline.get_llm = lambda *_, **__: model
    else:
        meter_openai(meter)
        build = pinned_factory(spec.model_dump(), pipeline.get_llm)

        def counted(*args: Any, **kwargs: Any) -> Any:
            model = build(*args, **kwargs)
            if not countable(model):
                meter.uncounted = type(model).__name__
                raise BrokenToggle(uncounted_reason(meter))
            return model

        pipeline.get_llm = counted
    orchestrator = pipeline.AuthoritativeOrchestrator()
    meter_tools(orchestrator.registry, meter)
    remove_phases(config.removed_phases())
    result = await asyncio.wait_for(
        orchestrator.execute_inquiry(
            request["question"],
            thread_id=f"ablation-{request['run']}",
            model_name=spec.model,
            enable_web_search=bool(request["web"]) and not spec.offline,
            user_id=request["user_id"],
            persist_memory=False,
            recall_memory=False,
            project_id=None,
            dataset_ids=None,
            framework=config.framework,
            agent_options=config.agent_options(spec),
            interactive=False,
        ),
        timeout=spec.max_seconds + STOP_GRACE_S,
    )
    payload: dict[str, Any] = json.loads(json.dumps(result.to_dict(), default=str))
    return payload


def main(argv: list[str] | None = None) -> int:
    request_path, reply_path = (argv if argv is not None else sys.argv[1:])[:2]
    request = json.loads(Path(request_path).read_text(encoding="utf-8"))
    spec = request["spec"]
    random.seed(spec["seed"])
    import numpy as np

    np.random.seed(spec["seed"] % 4294967295)
    if spec["offline"]:
        close_network()
    meter = Meter(max_tokens=spec["max_tokens"], max_calls=spec["max_llm_calls"], max_tools=spec["max_tool_calls"])
    reply: dict[str, Any] = {"payload": {}, "error": None, "broken": None}
    from ...agents import authoritative_orchestrator as _loaded  # noqa: F401 - loading is not measured

    started = meter.started = time.perf_counter()
    try:
        reply["payload"] = asyncio.run(ask(request, meter))
    except BrokenToggle as exc:
        reply["broken"] = str(exc)
    except Exception as exc:  # noqa: BLE001 - a crash of the pipeline is a result of the configuration
        reply["error"] = f"{type(exc).__name__}: {exc}"[:2000]
    if meter.uncounted:  # the pipeline may have caught the refusal and gone on without a model
        reply["broken"] = uncounted_reason(meter)
    reply.update(wall_s=round(time.perf_counter() - started, 3), usage=meter.report(), timeline=meter.timeline)
    Path(reply_path).write_text(json.dumps(reply, ensure_ascii=False), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
