"""
Held-out benchmark rollouts for the outer loop: the suite, the pinned run settings, isolation and grading.

A rollout runs the real pipeline in a separate process whose code is the candidate's workspace (worker.py). The worker
receives the question and nothing else about the task; its answer is graded here, in the loop's own process, with the
untouched evaluation harness (tribos/evals) and the verification report. A candidate therefore never sees an expected
answer and never runs next to the grader.

Zero memory leakage: every rollout gets an empty state folder of its own, `persist_memory` and `recall_memory` are
False, every memory, cache and learning switch is forced off, and TRIBOS_* variables of the operator's shell are
dropped (they would also hide the candidate's configuration). The model, effort, temperature, seed and budgets are
pinned by `RunSpec`; two scorecards are only comparable when their spec and suite fingerprints agree.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import math
import os
import re
import statistics
import subprocess
import sys
import tempfile
from collections.abc import Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Literal, Protocol

from pydantic import BaseModel, ConfigDict, Field, model_validator

from ..evals.runner import Evaluator, RunConfig
from ..evals.schema import CaseResult, EvalCase
from ..utils.run_notices import missing_answer
from .trace_store import SPLITS, Split, TaskTrace, build_trace, check_id, write_json

SEED_SUITE = Path(__file__).parent / "benchmarks" / "seed"
Engine = Literal["calculator", "symbolic", "simulation", "formal", "literature", "mixed"]
Outcome = Literal["verified", "partial", "failed", "not_evaluated"]
WORKER_GRACE_S = 120.0


# -- the suite -----------------------------------------------------------------------------------------------------------

class OfflineReport(BaseModel):
    """One value the offline stand-in model reads off a tool result: never the value itself."""

    model_config = ConfigDict(extra="forbid")

    label: str
    field: str  # the name of the field in the tool's output
    unit: str = ""
    at: float | None = None  # a simulated state is read at this time (default: the end of the run)


class OfflineScript(BaseModel):
    """What the stand-in model does in a dry run: which tools it plans and which result fields it reports. The tools,
    the mathematics agent and the verifier are the real ones."""

    model_config = ConfigDict(extra="forbid")

    plan_nodes: list[dict[str, Any]] = Field(default_factory=list)
    report: list[OfflineReport] = Field(default_factory=list)
    statement: str = ""  # LaTeX of what is asked, so that the reported equation can be checked


class BenchTask(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str
    split: Split
    engine: Engine
    case: EvalCase
    lean_required: bool = False  # the ground truth is a proof the Lean kernel accepts
    offline: OfflineScript = OfflineScript()

    @model_validator(mode="after")
    def _isolated_and_graded(self) -> BenchTask:
        check_id(self.id)
        case = self.case
        if case.id != self.id:
            raise ValueError(f"{self.id}: the case id must equal the task id")
        if case.setup or case.project_id or case.dataset_ids:
            raise ValueError(f"{self.id}: a benchmark task may not use earlier turns, a project or stored datasets")
        if case.agent_options:
            raise ValueError(f"{self.id}: budgets and options are pinned by the run, not by a task")
        a = case.answer
        truth = a is not None and (a.numeric_answer is not None or a.numeric_list is not None
                                   or a.symbolic_answer is not None or a.label is not None or bool(a.facts))
        if not truth and not self.lean_required:
            raise ValueError(f"{self.id}: no ground truth to grade against")
        return self


class Suite(BaseModel):
    tasks: list[BenchTask]
    fingerprint: str

    def split(self, name: Split) -> list[BenchTask]:
        return [t for t in self.tasks if t.split == name]


def _question_key(text: str) -> str:
    return " ".join(re.findall(r"[a-z0-9.]+", text.lower()))


def load_suite(folder: Path | None = None) -> Suite:
    """Read train.jsonl, regression.jsonl and held_out.jsonl. A task or question that appears twice is an error: a
    question in two splits would leak the hidden split to the proposer."""
    folder = folder or SEED_SUITE
    tasks: list[BenchTask] = []
    digest = hashlib.sha256()
    for split in SPLITS:
        text = (folder / f"{split}.jsonl").read_text(encoding="utf-8")
        digest.update(split.encode() + b"\0" + text.encode("utf-8") + b"\0")
        rows = [json.loads(line) for line in text.splitlines() if line.strip()]
        if not rows:
            raise ValueError(f"the {split} split is empty")
        for row in rows:
            task = BenchTask.model_validate(row)
            if task.split != split:
                raise ValueError(f"{task.id} says split {task.split} but is in {split}.jsonl")
            tasks.append(task)
    ids = [t.id for t in tasks]
    questions = [_question_key(t.case.query) for t in tasks]
    dup = sorted({i for i in ids if ids.count(i) > 1} | {t.id for t, q in zip(tasks, questions, strict=True)
                                                         if questions.count(q) > 1})
    if dup:
        raise ValueError(f"duplicate tasks or questions: {', '.join(dup)}")
    return Suite(tasks=tasks, fingerprint=digest.hexdigest()[:16])


# -- pinned settings and isolation ------------------------------------------------------------------------------------------

class RunSpec(BaseModel):
    """Everything about a rollout that is not the harness. Fixed for a whole run."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    model: str
    reasoning_effort: Literal["low", "medium", "high"] = "medium"
    temperature: float = Field(default=0.0, ge=0.0, le=1.0)
    seed: int = 20261223
    max_tool_calls: int = Field(default=30, ge=1, le=80)
    max_llm_calls: int = Field(default=20, ge=6, le=60)
    max_tokens: int = Field(default=120_000, ge=10_000, le=500_000)
    max_seconds: float = Field(default=300.0, ge=10.0, le=1800.0)
    concurrency: int = Field(default=3, ge=1, le=8)  # tasks at once; pinned, because it changes the wall-clock times
    offline: bool = False

    def fingerprint(self) -> str:
        return hashlib.sha256(self.model_dump_json().encode()).hexdigest()[:16]

    def budget(self) -> dict[str, float]:
        return {"max_tool_calls": self.max_tool_calls, "max_llm_calls": self.max_llm_calls,
                "max_tokens": self.max_tokens, "max_seconds": self.max_seconds}


# Operator settings a rollout keeps: where models, Lean and the sandbox are. Everything else named TRIBOS_* is dropped.
_KEEP_PREFIXES = ("TRIBOS_LEAN_", "TRIBOS_SANDBOX", "TRIBOS_LLM_RETRY_", "TRIBOS_SAGEMATH_")
_KEEP = frozenset({"TRIBOS_ALLOWED_MODELS"})
_SECRET = re.compile(r"(?i)(key|token|secret|password|passwd|credential)")
MODEL_KEYS = ("OPENAI_API_KEY", "ANTHROPIC_API_KEY", "GEMINI_API_KEY", "META_API_KEY", "XAI_API_KEY", "DEEPSEEK_API_KEY",
              "MISTRAL_API_KEY", "OPENROUTER_API_KEY", "GROQ_API_KEY", "TOGETHER_API_KEY", "NVIDIA_API_KEY")


def isolated_env(spec: RunSpec, state_dir: Path, workspace: Path, base: Mapping[str, str] | None = None) -> dict[str, str]:
    """The environment of a rollout process. Only the model providers' keys reach it, and only in a live run."""
    source = os.environ if base is None else base
    env = {k: v for k, v in source.items()
           if not k.upper().startswith(("TRIBOS_", "PYTHON", "GIT_")) and not _SECRET.search(k)}
    env.update({k: v for k, v in source.items() if k.startswith(_KEEP_PREFIXES) or k in _KEEP})
    if not spec.offline:
        env.update({k: source[k] for k in MODEL_KEYS if source.get(k)})
    env.update({
        "PYTHONPATH": str(workspace), "PYTHONHASHSEED": str(spec.seed % 4294967295), "PYTHONUTF8": "1",
        "PYTHONDONTWRITEBYTECODE": "1", "PYTHONNOUSERSITE": "1", "OMP_NUM_THREADS": "1",
        "TRIBOS_LOAD_DOTENV": "0", "TRIBOS_LLM_MODEL": spec.model,
        # Memory, caches and learning: all off, and what is still written goes to a folder that is thrown away.
        "TRIBOS_DATA_DIR": str(state_dir), "TRIBOS_RUNS_DIR": str(state_dir / "runs"),
        "TRIBOS_MEM0_DIR": str(state_dir / "mem0"), "TRIBOS_LEMMA_LIBRARY": str(state_dir / "lemmas.json"),
        "TRIBOS_ROUTER_DIR": str(state_dir / "router"), "TRIBOS_TOOL_CACHE_DIR": str(state_dir / "tool_cache"),
        "TRIBOS_CONTINUUM_DIR": str(state_dir / "continuum"),
        "TRIBOS_MEM0_ENABLED": "0", "TRIBOS_PROCEDURAL_MEMORY_ENABLED": "0", "TRIBOS_ROUTER_LEARNING": "off", "TRIBOS_TOOL_CACHE": "off",
        "TRIBOS_FORMAL_BACKGROUND": "0",
    })
    if spec.offline:
        env.update({"TRIBOS_PLANNER": "off", "TRIBOS_ROUTER_LLM": "off", "HF_HUB_OFFLINE": "1",
                    "TRANSFORMERS_OFFLINE": "1"})
    return env


# -- rollouts ----------------------------------------------------------------------------------------------------------------

class RawRollout(BaseModel):
    """What a worker returns for one task."""

    task_id: str
    payload: dict[str, Any] = Field(default_factory=dict)
    tool_io: list[dict[str, Any]] = Field(default_factory=list)
    wall_s: float = 0.0
    error: str | None = None


class RolloutRunner(Protocol):
    """Runs tasks against the code in `workspace`. Tests inject a deterministic one."""

    def __call__(self, workspace: Path, spec: RunSpec, tasks: Sequence[BenchTask], /) -> list[RawRollout]: ...


def worker_request(spec: RunSpec, task: BenchTask, state_dir: Path) -> dict[str, Any]:
    """What a worker is told. The expected answer and the split are not in it."""
    return {
        "task_id": task.id, "question": task.case.query, "framework": task.case.framework,
        "spec": spec.model_dump(mode="json"), "state_dir": str(state_dir),
        "offline": task.offline.model_dump(mode="json") if spec.offline else None,
    }


def _run_one(workspace: Path, spec: RunSpec, task: BenchTask) -> RawRollout:
    with tempfile.TemporaryDirectory(prefix="tribos-evolve-", ignore_cleanup_errors=True) as tmp:
        folder = Path(tmp)
        state = folder / "state"
        state.mkdir()
        request, reply = folder / "request.json", folder / "reply.json"
        write_json(request, worker_request(spec, task, state))
        cmd = [sys.executable, "-m", "tribos.evolve.worker", str(request), str(reply)]
        try:
            done = subprocess.run(cmd, cwd=workspace, env=isolated_env(spec, state, workspace), capture_output=True,
                                  text=True, encoding="utf-8", errors="replace", stdin=subprocess.DEVNULL,
                                  timeout=spec.max_seconds + WORKER_GRACE_S, check=False)
            if reply.exists():
                return RawRollout.model_validate_json(reply.read_text(encoding="utf-8"))
            error = f"the worker ended with code {done.returncode}: {done.stderr.strip()[-1500:]}"
        except subprocess.TimeoutExpired:
            error = f"the rollout did not finish within {spec.max_seconds + WORKER_GRACE_S:.0f} s"
        return RawRollout(task_id=task.id, error=error, wall_s=spec.max_seconds)


def subprocess_runner(workspace: Path, spec: RunSpec, tasks: Sequence[BenchTask]) -> list[RawRollout]:
    """One process and one empty state folder per task, `spec.concurrency` tasks at a time."""
    with ThreadPoolExecutor(max_workers=spec.concurrency) as pool:
        return list(pool.map(lambda task: _run_one(workspace, spec, task), tasks))


# -- grading -----------------------------------------------------------------------------------------------------------------

class TaskResult(BaseModel):
    task_id: str
    repeat: int = 0
    engine: Engine
    outcome: Outcome
    truth: bool | None  # the deterministic ground-truth checks; None when there was nothing to compare
    verifier_status: str
    critical_defects: int = 0
    tokens: int | None = None
    wall_s: float = 0.0
    failed_checks: list[str] = Field(default_factory=list)
    defects: list[str] = Field(default_factory=list)
    reasons: list[str] = Field(default_factory=list)

    @property
    def run_id(self) -> str:
        """The name of this run among the repeats of its task; also the name of its trace folder."""
        return f"{self.task_id}-r{self.repeat + 1}" if self.repeat else self.task_id


class _StoredRun:
    """Hands a stored result to the evaluation harness, which grades it as if it had just run it. Refuses to be asked
    for a run with memory: that would mean the harness's isolation contract changed."""

    class _NoMemory:
        def clear_thread_memory(self, *_: Any, **__: Any) -> None:
            return None

    memory = _NoMemory()
    registry = None

    def __init__(self, payload: dict[str, Any]) -> None:
        self.payload = payload

    async def execute_inquiry(self, *_: Any, persist_memory: bool = True, recall_memory: bool = True,
                              **__: Any) -> dict[str, Any]:
        if persist_memory or recall_memory:
            raise RuntimeError("a benchmark task was about to run with memory")
        return self.payload


def grade_with_evals(case: EvalCase, payload: dict[str, Any]) -> CaseResult:
    """The deterministic checks of tribos.evals on a stored result; no model is asked."""
    evaluator = Evaluator(RunConfig(levels=["answer"], grade_with_model=False, judge=False, web_search=False),
                          orchestrator=_StoredRun(payload), llm_factory=lambda **_: None)
    return asyncio.run(evaluator.run_answer(case)).finalize()


def _severity(defect: Any) -> str:
    return str(defect.get("severity") if isinstance(defect, dict) else "").upper()


def grade(task: BenchTask, raw: RawRollout) -> TaskResult:
    """Outcome of one rollout. "verified" needs both a correct answer and a verifier that checked every claim:

    - failed: no answer, a wrong answer, a failed check, a failed verification or any critical defect;
    - verified: correct, and the report's status is `verified` (for a formal task: the Lean kernel accepted the proof);
    - partial: correct, but some claims could not be checked (`checked`);
    - not_evaluated: correct as far as compared, but the verifier evaluated nothing. This is never a pass."""
    base: dict[str, Any] = {"task_id": task.id, "engine": task.engine, "wall_s": round(raw.wall_s, 3)}
    if raw.error or not str(raw.payload.get("response") or "").strip():
        return TaskResult(**base, outcome="failed", truth=False, verifier_status="not_evaluated",
                          reasons=[raw.error or "the run returned no answer"])
    notice = missing_answer(str(raw.payload["response"]))
    if notice:  # its numbers are limits and error codes, never a result
        return TaskResult(**base, outcome="failed", truth=False, verifier_status="not_evaluated",
                          reasons=[f"no answer was written: {notice}"[:500]])
    report = raw.payload.get("verification_report")
    report = report if isinstance(report, dict) else {}
    status = str(report.get("status") or "not_evaluated")
    defects = report.get("defects") if isinstance(report.get("defects"), list) else []
    critical = sum(1 for d in defects or [] if _severity(d) == "CRITICAL")
    case_result = grade_with_evals(task.case, raw.payload)
    failed = [f"{c.name}: {c.detail}"[:300] for c in case_result.checks if c.required and not c.passed]
    truth: bool | None = case_result.passed if case_result.checks and case_result.skipped is None else None
    reasons: list[str] = []
    if task.lean_required:
        artifacts = raw.payload.get("execution_artifacts")
        proof = artifacts.get("formal_proof") if isinstance(artifacts, dict) else None
        lean = str((proof or {}).get("status") or "missing")
        if lean == "verified":
            truth = truth is not False
            status = "verified" if status != "failed" else status
        elif lean in ("unavailable", "disabled", "missing"):
            truth, status = None, "not_evaluated"
            reasons.append(f"Lean did not run ({lean})")
        else:
            truth = False
            reasons.append(f"Lean: {lean}")
    outcome: Outcome
    if truth is False or critical or status == "failed":
        outcome = "failed"
    elif truth is None or status == "not_evaluated":
        outcome = "not_evaluated"
    elif status == "verified":
        outcome = "verified"
    else:
        outcome = "partial"
    tokens = case_result.observed.get("tokens_est")
    return TaskResult(
        **base, outcome=outcome, truth=truth, verifier_status=str(report.get("status") or "not_evaluated"),
        critical_defects=critical, tokens=int(tokens) if isinstance(tokens, (int, float)) else None,
        failed_checks=failed, reasons=reasons,
        defects=[f"[{_severity(d)}] {d.get('category')}: {d.get('description')}"[:400] for d in defects or []
                 if isinstance(d, dict)],
    )


class Metrics(BaseModel):
    """Rates over all tasks of a split. Unevaluated tasks stay in the denominator."""

    n: int
    verified_pass_rate: float
    partial_rate: float
    failed_rate: float
    not_evaluated_rate: float
    critical_defect_rate: float
    critical_defects: int
    median_tokens: float | None  # None when a run did not report its tokens
    median_wall_clock: float

    @classmethod
    def of(cls, results: Sequence[TaskResult]) -> Metrics:
        if not results:
            raise ValueError("no results to summarise")
        n = len(results)

        def rate(outcome: Outcome) -> float:
            return round(sum(1 for r in results if r.outcome == outcome) / n, 6)

        tokens = [r.tokens for r in results if r.tokens is not None]
        return cls(
            n=n, verified_pass_rate=rate("verified"), partial_rate=rate("partial"), failed_rate=rate("failed"),
            not_evaluated_rate=rate("not_evaluated"),
            critical_defect_rate=round(sum(1 for r in results if r.critical_defects) / n, 6),
            critical_defects=sum(r.critical_defects for r in results),
            median_tokens=float(statistics.median(tokens)) if len(tokens) == n else None,
            median_wall_clock=round(statistics.median(r.wall_s for r in results), 3),
        )

    def objectives(self) -> tuple[float, float, float, float]:
        """(verified_pass_rate, -critical_defect_rate, -median_tokens, -median_wall_clock), all to be maximised."""
        tokens = self.median_tokens if self.median_tokens is not None else math.inf
        return (self.verified_pass_rate, -self.critical_defect_rate, -tokens, -self.median_wall_clock)


class Scorecard(BaseModel):
    """The results of one candidate on one split."""

    candidate: str
    split: Split
    spec_fingerprint: str
    suite_fingerprint: str
    results: list[TaskResult]
    metrics: Metrics

    def comparable(self, other: Scorecard) -> bool:
        return (self.split, self.spec_fingerprint, self.suite_fingerprint, [r.run_id for r in self.results]) == (
            other.split, other.spec_fingerprint, other.suite_fingerprint, [r.run_id for r in other.results])


def evaluate_split(candidate: str, split: Split, suite: Suite, spec: RunSpec, workspace: Path,
                   runner: RolloutRunner, repeats: int = 1) -> tuple[Scorecard, dict[str, TaskTrace]]:
    """Run and grade every task of one split `repeats` times; returns the scorecard and the raw traces by run id."""
    tasks = suite.split(split)
    results: list[TaskResult] = []
    traces: dict[str, TaskTrace] = {}
    for repeat in range(repeats):
        raw = {r.task_id: r for r in runner(workspace, spec, tasks)}
        for task in tasks:
            rollout = raw.get(task.id) or RawRollout(task_id=task.id, error="the runner returned nothing for this task")
            result = grade(task, rollout).model_copy(update={"repeat": repeat})
            results.append(result)
            traces[result.run_id] = build_trace(task.case.query, rollout.payload, tool_io=rollout.tool_io,
                                                error=rollout.error)
    card = Scorecard(candidate=candidate, split=split, spec_fingerprint=spec.fingerprint(),
                     suite_fingerprint=suite.fingerprint, results=results, metrics=Metrics.of(results))
    return card, traces
