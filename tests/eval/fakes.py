"""A fake executor and hand-made records for the ablation tests. Nothing here starts a process or calls a model."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

from tribos.eval.ablation.config import (
    CORE,
    LAYER_PHASES,
    STAGE_LAYERS,
    LayerToggleConfig,
    ModelTier,
    RunManifest,
    TaskSet,
    load_tasks,
)
from tribos.eval.ablation.runner import Cell, Experiment, Limits, Plan, Reply, RunRecord
from tribos.evolve.benchmark import RunSpec

TASKS: TaskSet = load_tasks()
MODEL = ModelTier(model_id="model-a")
GAPS = LayerToggleConfig.of(["gaps"])
RUN_TOKENS = 10_000


def plan(
    configs: list[LayerToggleConfig] | None = None,
    task_ids: list[str] | None = None,
    *,
    models: list[ModelTier] | None = None,
    repeats: int = 1,
    offline: bool = False,
    **limits: Any,
) -> Plan:
    return Plan(
        models=models or [MODEL],
        configs=configs or [CORE, GAPS],
        task_ids=task_ids or ["abl_a01", "abl_a02"],
        repeats=repeats,
        offline=offline,
        limits=Limits(max_tokens=RUN_TOKENS, **limits),
    )


def manifests(p: Plan, **changes: Any) -> list[RunManifest]:
    fields: dict[str, Any] = {
        "git_commit": "c0ffee0000",
        "git_dirty": False,
        "harness_sha256": "h" * 64,
        "tribos_version": "1",
        "benchmark_version": TASKS.version,
        "benchmark_sha256": TASKS.sha256,
        "temperature": 0.0,
        "seed": 1,
        "max_tokens_budget": p.limits.max_tokens,
        "max_llm_calls": 30,
        "max_tool_calls": 30,
        "max_seconds": 300.0,
        "concurrency": p.limits.concurrency,
        "lean": True,
        "offline": p.offline,
    }
    return [
        RunManifest(
            **{
                **fields,
                "model_id": t.model_id,
                "reasoning_effort": t.reasoning_effort,
                "enabled_layers": c.enabled_layers,
                "orchestration_mode": c.orchestration_mode,
                **changes,
            }
        )
        for t in p.models
        for c in p.configs
    ]


def experiment(folder: Path, p: Plan, **changes: Any) -> Experiment:
    return Experiment.open(folder, p, manifests(p, **changes))


def good_reply(
    cell: Cell,
    *,
    tokens: int = 1000,
    seconds: float = 2.0,
    status: str = "verified",
    phases: tuple[str, ...] | None = None,
    **usage: Any,
) -> Reply:
    """The right answer to a numeric task, with a report of the given status."""
    answer = cell.task.case.answer
    assert answer is not None
    ran = ("decompose", *(k for k in cell.config.enabled_layers if k in LAYER_PHASES)) if phases is None else phases
    signed = {k: "worked" for k in cell.config.enabled_layers if k in STAGE_LAYERS}
    return Reply(
        wall_s=seconds,
        usage={"prompt_tokens": tokens - 100, "completion_tokens": 100, "model_calls": 3, "tool_calls": 1, **usage},
        payload={
            "response": f"$x = \\boxed{{{answer.numeric_answer}}}$",
            "verification_report": {"status": status, "passed": True, "defects": []},
            "execution_artifacts": {
                "agent_run": {"phases": [{"phase": name} for name in ran]},
                "pipeline_layers": signed,
            },
        },
    )


class FakeExecute:
    """Answers with `make(cell)` and remembers what it was asked to run."""

    def __init__(self, make: Callable[[Cell], Reply] = good_reply) -> None:
        self.make = make
        self.cells: list[Cell] = []
        self.specs: list[RunSpec] = []

    def __call__(self, cell: Cell, spec: RunSpec, /) -> Reply:
        self.cells.append(cell)
        self.specs.append(spec)
        return self.make(cell)


def record(
    task: str,
    passed: bool = True,
    *,
    config: str = "core",
    model: str = "model-a:medium",
    repeat: int = 0,
    tokens: int = 1000,
    seconds: float = 1.0,
    **fields: Any,
) -> RunRecord:
    return RunRecord(
        **{
            **{
                "model": model,
                "config": config,
                "task_id": task,
                "bucket": "analytical",
                "repeat": repeat,
                "manifest": "m",
                "outcome": "verified_pass" if passed else "failed",
                "total_tokens": tokens,
                "prompt_tokens": tokens,
                "wall_clock_sec": seconds,
            },
            **fields,
        }
    )
