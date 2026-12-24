"""
Runs the matrix (model, configuration, task, repeat) and writes one JSON line per run.

An experiment is a folder:

    manifests.json      one RunManifest per (model, configuration), and the plan
    results.jsonl       one RunRecord per finished run
    attempts.jsonl      one line before each run: what it may spend, in case the process dies before the run ends

Rules that keep it honest and affordable:

- The caps are checked before a run starts, at the most the run may spend: the experiment ends below --max-tokens, not a
  little above it. A run that never reported back counts with its whole budget.
- A finished run is never repeated. A run cut off by the model service (`infrastructure`) is no result about the
  configuration: it stays out of the scores, keeps its cost, and runs again on resume.
- Resuming needs the same manifests. Changed code, tasks, models or limits need a new experiment.
- All configurations of a task run next to each other, in a shuffled order, so that a slow hour of the provider or a cap
  meets them alike.
- A run passes only when its outcome is `verified_pass`: the answer agrees with the reference and the deterministic
  verification of the answer says `verified` (for a formal task: the Lean kernel accepted the proof).
"""

from __future__ import annotations

import json
import os
import random
import re
import shutil
import sqlite3
import subprocess
import sys
import tempfile
from collections.abc import Callable, Mapping
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, Protocol

from pydantic import BaseModel, ConfigDict, Field

from ...evolve.benchmark import WORKER_GRACE_S, RawRollout, RunSpec, TaskResult, grade, isolated_env
from ...evolve.trace_store import read_json, write_json
from ...evolve.workspace import repo_root, source_state
from ...utils.run_notices import missing_answer
from .config import (
    SKILL_USER,
    AblationTask,
    Bucket,
    LayerToggleConfig,
    ModelTier,
    RunManifest,
    TaskSet,
    harness_sha256,
    layers_that_ran,
    package_version,
    skills_sha256,
)

MANIFESTS, RESULTS, ATTEMPTS = "manifests.json", "results.jsonl", "attempts.jsonl"
MAX_OUTAGES_IN_A_ROW = 3
ANSWERS = "answers"  # folder with one file per run
NOT_FINISHED = "the run did not finish within"
# "timeout": the time of the run was used up before it wrote an answer. A result like "failed", with its reason.
Outcome = Literal["verified_pass", "partially_verified", "failed", "timeout", "not_evaluated", "infrastructure"]
_OUTCOME: dict[str, Outcome] = {
    "verified": "verified_pass",
    "partial": "partially_verified",
    "failed": "failed",
    "not_evaluated": "not_evaluated",
}


class Limits(BaseModel):
    """What one run may spend. The same for every configuration, whatever its mode."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    temperature: float = 0.0
    seed: int = 20261223
    max_tokens: int = 120_000
    max_llm_calls: int = 30
    max_tool_calls: int = 30
    max_seconds: float = 300.0
    concurrency: int = 1

    def spec(self, tier: ModelTier, *, offline: bool) -> RunSpec:
        return RunSpec(
            model=tier.model_id, reasoning_effort=tier.reasoning_effort, offline=offline, **self.model_dump()
        )


class Caps(BaseModel):
    """What the whole experiment may spend. Not part of its identity: raise them to continue one that was stopped."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    max_runs: int = Field(ge=1)
    max_tokens: int = Field(ge=1)


@dataclass(frozen=True)
class Cell:
    tier: ModelTier
    config: LayerToggleConfig
    task: AblationTask
    repeat: int

    @property
    def key(self) -> tuple[str, str, str, int]:
        return (self.tier.name, self.config.name, self.task.id, self.repeat)


class RunRecord(BaseModel):
    """One finished run. `passed` is worked out from the outcome and is never read from a file."""

    model_config = ConfigDict(extra="ignore", protected_namespaces=())

    model: str  # model and effort, as in ModelTier.name
    config: str
    task_id: str
    bucket: Bucket
    repeat: int
    manifest: str
    outcome: Outcome
    verifier_status: str = "not_evaluated"
    agrees_with_reference: bool | None = None
    critical_defect_count: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    tokens_estimated: bool = False  # at least one reply came without the provider's usage
    model_calls: int = 0
    tool_calls: int = 0
    wall_clock_sec: float = 0.0
    layers_that_worked: list[str] = Field(default_factory=list)
    limit_reached: str = ""
    failed_checks: list[str] = Field(default_factory=list)
    reasons: list[str] = Field(default_factory=list)

    @property
    def passed(self) -> bool:
        return self.outcome == "verified_pass"

    @property
    def scored(self) -> bool:
        return self.outcome != "infrastructure"

    @property
    def key(self) -> tuple[str, str, str, int]:
        return (self.model, self.config, self.task_id, self.repeat)


class Reply(BaseModel):
    """What a worker returns."""

    payload: dict[str, Any] = Field(default_factory=dict)
    error: str | None = None
    broken: str | None = None
    wall_s: float = 0.0
    usage: dict[str, Any] = Field(default_factory=dict)
    timeline: list[dict[str, Any]] = Field(default_factory=list)  # every model and tool call: start and length


class Execute(Protocol):
    """Runs one cell. Tests inject a deterministic one."""

    def __call__(self, cell: Cell, spec: RunSpec, /) -> Reply: ...


class BrokenHarness(RuntimeError):
    """The experiment does not measure what it says; nothing after this point would be a result."""


# -- one run -----------------------------------------------------------------------------------------------------------


def copy_skills(source: Path, state: Path) -> None:
    """A private copy of a skill store, where the isolated process looks for it. The run may write to the copy
    (it counts what it recalled), and the copy is thrown away."""
    from ...memory.procedural.store import DB_NAME

    folder = state / "memory"
    folder.mkdir(parents=True, exist_ok=True)
    with (
        closing(sqlite3.connect(f"{source.resolve().as_uri()}?mode=ro", uri=True)) as a,
        closing(sqlite3.connect(folder / DB_NAME)) as b,
    ):
        a.backup(b)


def request_for(cell: Cell, spec: RunSpec, user_id: str) -> dict[str, Any]:
    """What a worker is told. The reference and the bucket are not in it."""
    return {
        "run": f"{cell.task.id}-{cell.repeat}",
        "question": cell.task.case.query,
        "web": cell.task.case.enable_web_search,
        "config": cell.config.model_dump(mode="json"),
        "spec": spec.model_dump(mode="json"),
        "user_id": user_id,
        "offline": cell.task.offline.model_dump(mode="json") if spec.offline else None,
    }


def subprocess_execute(
    root: Path, *, skills: Path | None = None, skills_user: str = SKILL_USER, base_env: Mapping[str, str] | None = None
) -> Execute:
    """One process and one empty state folder per run."""

    def execute(cell: Cell, spec: RunSpec, /) -> Reply:
        with tempfile.TemporaryDirectory(prefix="tribos-ablation-", ignore_cleanup_errors=True) as tmp:
            folder = Path(tmp)
            state = folder / "state"
            state.mkdir()
            layer = cell.config.procedural_memory
            if layer:
                if skills is None:
                    raise BrokenHarness("procedural_memory has no skill store to recall from")
                copy_skills(skills, state)
            request, reply = folder / "request.json", folder / "reply.json"
            write_json(request, request_for(cell, spec, skills_user if layer else SKILL_USER))
            env = {**isolated_env(spec, state, root, base_env), **cell.config.environment()}
            cmd = [sys.executable, "-m", "tribos.eval.ablation.worker", str(request), str(reply)]
            limit = spec.max_seconds + WORKER_GRACE_S
            unknown = {
                "prompt_tokens": spec.max_tokens,
                "estimated_calls": 1,
            }  # nobody counted: assume the whole budget
            try:
                done = subprocess.run(
                    cmd,
                    cwd=root,
                    env=env,
                    capture_output=True,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    stdin=subprocess.DEVNULL,
                    timeout=limit,
                    check=False,
                )
            except subprocess.TimeoutExpired:
                return Reply(error=f"{NOT_FINISHED} {limit:.0f} s", wall_s=limit, usage=unknown)
            if reply.exists():
                return Reply.model_validate_json(reply.read_text(encoding="utf-8"))
            return Reply(
                error=f"the worker ended with code {done.returncode}: {done.stderr.strip()[-1500:]}", usage=unknown
            )

    return execute


def _agrees(graded: TaskResult) -> bool | None:
    """Whether the answer agrees with the reference, apart from what the verifier says about it. The grader's own
    `truth` also asks that the verifier passed the answer."""
    if graded.truth is False and graded.failed_checks and not graded.reasons:
        return all(check.startswith("answer.verified:") for check in graded.failed_checks)
    return graded.truth


def _timed_out(reply: Reply, exhausted: str) -> bool:
    """Whether the run used up its time and wrote no answer. One that wrote its answer first is graded like any other."""
    if reply.error:
        return reply.error.startswith((NOT_FINISHED, "TimeoutError:"))
    notice = missing_answer(str(reply.payload.get("response") or ""))
    return bool(notice) and ("time budget" in notice or exhausted.startswith("time budget"))


def score(cell: Cell, reply: Reply, manifest: str) -> RunRecord:
    """Grade one reply with the grader of the outer loop: no model takes part."""
    if reply.broken:
        raise BrokenHarness(reply.broken)
    artifacts = reply.payload.get("execution_artifacts")
    artifacts = artifacts if isinstance(artifacts, dict) else {}
    run = artifacts.get("agent_run") or {}
    own = run.get("budget") or {}  # the run's own budget; the classic pipeline has none
    worked, touched = layers_that_ran(artifacts)
    leaked = [layer for layer in touched if layer not in cell.config.enabled_layers]
    if leaked:
        raise BrokenHarness(f"{', '.join(leaked)} ran in {cell.config.name}, where it is switched off")

    usage = reply.usage
    graded = grade(
        cell.task.bench(),
        RawRollout(task_id=cell.task.id, payload=reply.payload, error=reply.error, wall_s=reply.wall_s),
    )
    outcome = _OUTCOME[graded.outcome]
    if _timed_out(reply, str(own.get("exhausted_reason") or "")):
        outcome = "timeout"
    reasons = list(graded.reasons)
    if usage.get("outages") and (usage.get("last_call_failed") or not reply.payload.get("response")):
        outcome = "infrastructure"
        reasons.append(f"the model service failed: {', '.join(sorted(set(usage['outages'])))}")
    prompt, completion = int(usage.get("prompt_tokens") or 0), int(usage.get("completion_tokens") or 0)
    return RunRecord(
        model=cell.tier.name,
        config=cell.config.name,
        task_id=cell.task.id,
        bucket=cell.task.bucket,
        repeat=cell.repeat,
        manifest=manifest,
        outcome=outcome,
        verifier_status=graded.verifier_status,
        agrees_with_reference=_agrees(graded),
        critical_defect_count=graded.critical_defects,
        prompt_tokens=prompt,
        completion_tokens=completion,
        total_tokens=prompt + completion,
        tokens_estimated=bool(usage.get("estimated_calls")),
        model_calls=int(usage.get("model_calls") or 0),
        tool_calls=int(usage.get("tool_calls") or 0),
        wall_clock_sec=round(reply.wall_s, 3),
        layers_that_worked=[str(layer) for layer in worked],
        limit_reached="; ".join(usage.get("refused") or [str(own.get("exhausted_reason") or "")])[:300],
        failed_checks=graded.failed_checks,
        reasons=reasons,
    )


def transcript(cell: Cell, reply: Reply, record: RunRecord) -> dict[str, Any]:
    """One run in full, to find out why it was graded as it was. Nothing here is read back by the suite."""
    artifacts = reply.payload.get("execution_artifacts")
    artifacts = artifacts if isinstance(artifacts, dict) else {}
    run = artifacts.get("agent_run")
    run = run if isinstance(run, dict) else {}
    answer = cell.task.case.answer
    return {
        "record": record.model_dump(mode="json"),
        "question": cell.task.case.query,
        "reference": answer.model_dump(mode="json", exclude_defaults=True) if answer is not None else None,
        "error": reply.error,
        "response": reply.payload.get("response"),
        "verification_report": reply.payload.get("verification_report"),
        "task_status": reply.payload.get("task_status"),
        "usage": reply.usage,
        "timeline": reply.timeline,
        "phases": run.get("phases"),
        "stage_seconds": run.get("stage_seconds"),
        "budget": run.get("budget"),
    }


# -- the experiment ----------------------------------------------------------------------------------------------------


class Plan(BaseModel):
    """An experiment before it runs."""

    model_config = ConfigDict(extra="forbid", protected_namespaces=())

    models: list[ModelTier] = Field(min_length=1)
    configs: list[LayerToggleConfig] = Field(min_length=1)
    task_ids: list[str] = Field(min_length=1)
    repeats: int = Field(default=1, ge=1, le=20)
    limits: Limits = Limits()
    offline: bool = False

    @property
    def runs(self) -> int:
        return len(self.models) * len(self.configs) * len(self.task_ids) * self.repeats

    @property
    def most_tokens(self) -> int:
        return self.runs * self.limits.max_tokens

    def cells(self, tasks: TaskSet) -> list[Cell]:
        by_id = {t.id: t for t in tasks.tasks}
        rng = random.Random(self.limits.seed)  # noqa: S311  # nosec B311 - an order, not a secret
        out: list[Cell] = []
        for repeat in range(self.repeats):
            for task_id in self.task_ids:
                block = [Cell(tier, config, by_id[task_id], repeat) for tier in self.models for config in self.configs]
                rng.shuffle(block)
                out += block
        return out


def lean_available(base_env: Mapping[str, str] | None = None) -> bool:
    env = os.environ if base_env is None else base_env
    path = (
        env.get("TRIBOS_LEAN_PATH")
        or shutil.which("lean")
        or (shutil.which("lake") if env.get("TRIBOS_LEAN_PROJECT") else None)
    )
    return bool(path and os.path.isfile(path))


def build_manifests(plan: Plan, tasks: TaskSet, root: Path, *, skills: Path | None = None) -> list[RunManifest]:
    """One manifest per (model, configuration), all describing the code as it is now."""
    commit, changed = source_state(root)
    code = harness_sha256(root)
    limits = plan.limits
    return [
        RunManifest(
            git_commit=commit,
            git_dirty=any(f.startswith("tribos/") for f in changed),
            harness_sha256=code,
            tribos_version=package_version(root),
            benchmark_version=tasks.version,
            benchmark_split=tasks.split,
            benchmark_sha256=tasks.sha256,
            model_id=tier.model_id,
            reasoning_effort=tier.reasoning_effort,
            temperature=limits.temperature,
            seed=limits.seed,
            max_tokens_budget=limits.max_tokens,
            max_llm_calls=limits.max_llm_calls,
            max_tool_calls=limits.max_tool_calls,
            max_seconds=limits.max_seconds,
            concurrency=limits.concurrency,
            enabled_layers=config.enabled_layers,
            orchestration_mode=config.orchestration_mode,
            lean=lean_available(),
            offline=plan.offline,
            skills_sha256=skills_sha256(skills) if skills is not None and config.procedural_memory else "",
        )
        for tier in plan.models
        for config in plan.configs
    ]


def read_lines(path: Path) -> list[dict[str, Any]]:
    """The complete lines of a JSONL file. A last line without its end was cut off by a crash and does not count."""
    if not path.exists():
        return []
    text = path.read_text(encoding="utf-8")
    return [json.loads(line) for line in text[: text.rfind("\n") + 1].splitlines() if line.strip()]


def append_line(path: Path, value: dict[str, Any]) -> None:
    """Add one line and make sure it is on the disk. The rest of a line that a crash cut off is removed first."""
    data = path.read_bytes() if path.exists() else b""
    keep = data.rfind(b"\n") + 1
    with path.open("r+b" if data else "wb") as fh:
        fh.truncate(keep)
        fh.seek(keep)
        fh.write(json.dumps(value, ensure_ascii=False).encode("utf-8") + b"\n")
        fh.flush()
        os.fsync(fh.fileno())


class Experiment:
    """An experiment folder: its plan, its manifests and the runs made so far."""

    def __init__(
        self,
        folder: Path,
        plan: Plan,
        manifests: list[RunManifest],
        records: list[RunRecord],
        attempts: list[dict[str, Any]],
    ) -> None:
        self.folder, self.plan, self.manifests = folder, plan, manifests
        self.records, self.attempts = records, attempts

    @classmethod
    def load(cls, folder: Path) -> Experiment:
        stored = read_json(folder / MANIFESTS)
        manifests = [RunManifest.model_validate(m) for m in stored["manifests"]]
        known = {m.identity for m in manifests}
        records = [RunRecord.model_validate(line) for line in read_lines(folder / RESULTS)]
        if {r.manifest for r in records} - known:
            raise ValueError(f"{folder}: some results belong to no manifest of this experiment")
        return cls(folder, Plan.model_validate(stored["plan"]), manifests, records, read_lines(folder / ATTEMPTS))

    @classmethod
    def open(cls, folder: Path, plan: Plan, manifests: list[RunManifest]) -> Experiment:
        """Start an experiment, or continue the one in the folder when everything about it is unchanged."""
        if not (folder / MANIFESTS).exists():
            write_json(
                folder / MANIFESTS,
                {"plan": plan.model_dump(mode="json"), "manifests": [m.model_dump(mode="json") for m in manifests]},
            )
            return cls(folder, plan, manifests, [], [])
        old = cls.load(folder)
        if old.plan != plan:
            raise ValueError(
                f"{folder} holds an experiment with another plan (models, configurations, tasks, repeats or "
                "limits); use a new --run-id"
            )
        if [m.identity for m in old.manifests] != [m.identity for m in manifests]:
            fields = sorted({f for a, b in zip(old.manifests, manifests, strict=True) for f in a.changed(b)})
            raise ValueError(
                f"{folder} was made with another harness ({', '.join(fields)} changed), and its runs cannot be "
                "mixed with new ones; use a new --run-id"
            )
        return old

    def spent(self) -> int:
        """Tokens spent so far. An attempt without a result counts with everything it was allowed to spend."""
        finished: dict[tuple[str, str, str, int], int] = {}
        for r in self.records:
            finished[r.key] = finished.get(r.key, 0) + 1
        lost = 0
        for a in self.attempts:
            key = (a["model"], a["config"], a["task_id"], a["repeat"])
            if finished.get(key, 0) > 0:
                finished[key] -= 1
            else:
                lost += int(a["max_tokens"])
        return sum(r.total_tokens for r in self.records) + lost

    def done(self) -> set[tuple[str, str, str, int]]:
        return {r.key for r in self.records if r.scored}

    def add(self, record: RunRecord) -> None:
        self.records.append(record)
        append_line(self.folder / RESULTS, record.model_dump(mode="json"))

    def keep(self, cell: Cell, reply: Reply, record: RunRecord) -> None:
        """Store what the run answered, what the verifier said about it and where its time went (see `transcript`)."""
        name = "__".join((record.model, record.config, record.task_id, f"r{record.repeat}"))
        write_json(self.folder / ANSWERS / f"{re.sub(r'[^A-Za-z0-9._+@-]+', '-', name)}.json", transcript(cell, reply, record))

    def begin(self, cell: Cell) -> None:
        line = {
            "model": cell.tier.name,
            "config": cell.config.name,
            "task_id": cell.task.id,
            "repeat": cell.repeat,
            "max_tokens": self.plan.limits.max_tokens,
        }
        self.attempts.append(line)
        append_line(self.folder / ATTEMPTS, line)


@dataclass(frozen=True)
class Finish:
    made: int
    left: int
    stopped: str  # why the experiment is not complete; "" when it is


def run_experiment(
    experiment: Experiment,
    tasks: TaskSet,
    execute: Execute,
    caps: Caps,
    *,
    unchanged: Callable[[], bool] = lambda: True,
    log: Callable[[str], None] = lambda _: None,
) -> Finish:
    """Run what is not finished yet, up to the caps. `unchanged` is asked before each run whether the code is still the
    code of the manifests."""
    plan = experiment.plan
    manifest = {(m.tier.name, m.config.name): m.identity for m in experiment.manifests}
    done = experiment.done()
    todo = [c for c in plan.cells(tasks) if c.key not in done]
    per_run = plan.limits.max_tokens
    made, outages, stopped = 0, 0, ""
    running: dict[Future[Reply], Cell] = {}

    def refusal() -> str:
        if outages >= MAX_OUTAGES_IN_A_ROW:
            return f"the model service failed {outages} times in a row"
        if len(experiment.attempts) >= caps.max_runs:
            return f"--max-runs {caps.max_runs} is reached"
        # Attempts still running have no record yet, so `spent` already holds their whole budget.
        spent = experiment.spent()
        if spent + per_run > caps.max_tokens:
            return (
                f"--max-tokens {caps.max_tokens:,}: {spent:,} are spent or held, and the next run may take {per_run:,}"
            )
        if not unchanged():
            raise BrokenHarness("the code under tribos/ changed while the experiment was running")
        return ""

    with ThreadPoolExecutor(max_workers=plan.limits.concurrency) as pool:
        try:
            while todo or running:
                while todo and not stopped and len(running) < plan.limits.concurrency:
                    stopped = refusal()
                    if stopped:
                        break
                    cell = todo.pop(0)
                    experiment.begin(cell)
                    running[pool.submit(execute, cell, plan.limits.spec(cell.tier, offline=plan.offline))] = cell
                if not running:
                    break
                for future in wait(running, return_when=FIRST_COMPLETED).done:
                    cell = running.pop(future)
                    record = score(cell, future.result(), manifest[(cell.tier.name, cell.config.name)])
                    experiment.add(record)
                    if tasks.split != "sealed_test":  # reading sealed answers would be tuning on them
                        try:
                            experiment.keep(cell, future.result(), record)
                        except OSError as exc:  # the result is stored; it must not be lost with its transcript
                            log(f"the answer of {record.task_id} could not be stored: {exc}")
                    made += 1
                    outages = 0 if record.scored else outages + 1
                    log(
                        f"{record.model} {record.config} {record.task_id} #{record.repeat}: {record.outcome}, "
                        f"{record.total_tokens:,} tokens, {record.wall_clock_sec:.0f} s"
                    )
        finally:
            for future in running:
                future.cancel()
    left = plan.runs - len(experiment.done())
    return Finish(made, left, stopped or ("some runs were cut off by the model service" if left else ""))


__all__ = [
    "ANSWERS",
    "ATTEMPTS",
    "MANIFESTS",
    "RESULTS",
    "BrokenHarness",
    "Caps",
    "Cell",
    "Execute",
    "Experiment",
    "Finish",
    "Limits",
    "Plan",
    "Reply",
    "RunRecord",
    "build_manifests",
    "lean_available",
    "read_lines",
    "repo_root",
    "request_for",
    "run_experiment",
    "score",
    "subprocess_execute",
    "transcript",
]
