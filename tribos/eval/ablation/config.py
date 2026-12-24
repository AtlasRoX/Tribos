"""
What an ablation compares and what it holds fixed: the toggles, the pinned tasks and the manifest of a run.

A configuration is `core` plus optional layers plus an orchestration mode. `core` is plan-execute with the tools and the
deterministic verification; the verification is always on and the memory is always off, so neither can be switched here.
Two configurations are compared as evidence about one layer only when they differ in that layer and in nothing else
(`difference`).

How each switch reaches the pipeline (`environment`, `agent_options`, `removed_phases`):

    counter_evidence    the run option `enable_counter_evidence` and TRIBOS_COUNTER_EVIDENCE
    gaps                the pipeline has no setting for it: the worker process takes the phase out of the registry
    nli                 TRIBOS_NLI: `off`, or `llm` (never `auto`, which would depend on what this computer has cached)
    procedural_memory   the run option and TRIBOS_PROCEDURAL_MEMORY_ENABLED, with a frozen copy of a skill store
    orchestration mode  the run's `framework`

Every rollout is a process of its own, so a switch cannot reach another run or the caller's environment. What really ran
is read back from the run's own record (`layers_that_ran`): a layer that ran although it was off stops the experiment.
"""

from __future__ import annotations

import hashlib
import json
import platform
import sqlite3
import tomllib
from collections.abc import Sequence
from datetime import UTC, datetime
from importlib import metadata
from pathlib import Path
from typing import Any, Literal, get_args

from pydantic import BaseModel, ConfigDict, Field, model_validator

from ...evals.schema import EvalCase
from ...evolve.benchmark import BenchTask, Engine, OfflineScript, RunSpec
from ...evolve.trace_store import check_id

Layer = Literal["counter_evidence", "gaps", "nli", "procedural_memory"]
Mode = Literal["plan-execute", "react", "supervisor", "debate", "auto"]
Effort = Literal["low", "medium", "high"]
Bucket = Literal["analytical", "numerical", "literature", "formal", "open_ended"]
LAYERS: tuple[Layer, ...] = get_args(Layer)
MODES: tuple[Mode, ...] = get_args(Mode)
BUCKETS: tuple[Bucket, ...] = get_args(Bucket)

# "react" is the classic pipeline: a fixed workflow whose name in the code is "authoritative-react-compiler".
FRAMEWORKS: dict[Mode, str] = {
    "plan-execute": "agentic-plan-execute",
    "react": "authoritative-react-compiler",
    "supervisor": "multi-agent-supervisor",
    "debate": "multi-agent-debate",
    "auto": "auto",
}
# The phases a layer consists of. The first tuple shows that the layer worked, the second that it was not switched off.
LAYER_PHASES: dict[Layer, tuple[tuple[str, ...], tuple[str, ...]]] = {
    "counter_evidence": (
        ("counter_evidence",),
        ("counter_evidence", "counter_evidence_recheck", "counter_evidence_reconcile"),
    ),
    "gaps": (("gaps",), ("gaps",)),
    "nli": (("nli_precompute",), ("nli_setup", "nli", "nli_precompute")),
    "procedural_memory": ((), ()),  # shown by its artifact, not by a phase
}
# Pinned for every configuration, so that no optional step comes and goes with the question.
FIXED_OPTIONS: dict[str, Any] = {
    "enable_hypotheses": False,
    "allow_clarification": False,
    "require_plan_approval": False,
}
SKILL_USER = "ablation"
TASKS_DIR = Path(__file__).parent / "tasks"


class LayerToggleConfig(BaseModel):
    """One configuration of the harness. Its name says exactly what is on."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    counter_evidence: bool = False
    gaps: bool = False
    nli: bool = False
    procedural_memory: bool = False
    orchestration_mode: Mode = "plan-execute"
    verify: Literal[True] = True
    memory_mode: Literal["OFF"] = "OFF"

    @model_validator(mode="after")
    def _layers_exist_in_the_mode(self) -> LayerToggleConfig:
        if self.orchestration_mode == "react" and self.enabled_layers:
            raise ValueError(
                "react is the classic pipeline, which runs no optional layer: "
                f"{', '.join(self.enabled_layers)} would change nothing"
            )
        return self

    @property
    def enabled_layers(self) -> tuple[Layer, ...]:
        return tuple(layer for layer in LAYERS if getattr(self, layer))

    @property
    def name(self) -> str:
        layers = "+".join(("core", *self.enabled_layers))
        return layers if self.orchestration_mode == "plan-execute" else f"{layers}@{self.orchestration_mode}"

    @classmethod
    def of(cls, layers: Sequence[Layer] = (), mode: Mode = "plan-execute") -> LayerToggleConfig:
        return cls.model_validate({**dict.fromkeys(layers, True), "orchestration_mode": mode})

    @classmethod
    def parse(cls, text: str) -> LayerToggleConfig:
        """`core`, `core+gaps+nli`, `core@debate`, `full` or `full-nli` (all but procedural memory, less one)."""
        head, _, mode = text.strip().partition("@")
        if head.startswith("full"):
            removed = [part for part in head[4:].split("-") if part]
            layers: list[str] = [layer for layer in LAYERS if layer != "procedural_memory" and layer not in removed]
            if head[4:5] not in ("", "-") or not set(removed) <= set(LAYERS):
                raise ValueError(f"unknown configuration {text!r}")
        else:
            base, *layers = head.split("+")
            if base != "core":
                raise ValueError(f"unknown configuration {text!r}: start with core or full")
        unknown = set(layers) - set(LAYERS)
        if unknown or len(set(layers)) != len(layers):
            raise ValueError(f"unknown or repeated layer in {text!r}; the layers are {', '.join(LAYERS)}")
        if mode and mode not in MODES:
            raise ValueError(f"unknown mode {mode!r}; the modes are {', '.join(MODES)}")
        return cls.model_validate({**dict.fromkeys(layers, True), "orchestration_mode": mode or "plan-execute"})

    # -- how it reaches the pipeline ---------------------------------------------------------------------------------

    @property
    def framework(self) -> str:
        return FRAMEWORKS[self.orchestration_mode]

    def environment(self) -> dict[str, str]:
        """Settings of the rollout process, on top of the isolated environment."""
        return {
            "TRIBOS_COUNTER_EVIDENCE": "on" if self.counter_evidence else "off",
            "TRIBOS_NLI": "llm" if self.nli else "off",
            "TRIBOS_PROCEDURAL_MEMORY_ENABLED": "1" if self.procedural_memory else "0",
            "TRIBOS_LLM_FALLBACK": "0",  # never answer with another model than the pinned one
        }

    def agent_options(self, spec: RunSpec) -> dict[str, Any]:
        return {
            **FIXED_OPTIONS,
            "effort_level": spec.reasoning_effort,
            "budget": spec.budget(),
            "enable_counter_evidence": self.counter_evidence,
            "procedural_memory": self.procedural_memory,
        }

    def removed_phases(self) -> tuple[str, ...]:
        return () if self.gaps else ("gaps",)


CORE = LayerToggleConfig()


def difference(a: LayerToggleConfig, b: LayerToggleConfig) -> list[str]:
    """The factors in which two configurations differ."""
    return [f for f in (*LAYERS, "orchestration_mode") if getattr(a, f) != getattr(b, f)]


def design(names: Sequence[str]) -> list[LayerToggleConfig]:
    """The configurations of an experiment. A name is a configuration or a set of them: `layers` (each layer added to
    core), `leave-one-out` (all layers, and all but one) or `modes`. Core always takes part: it is the baseline."""
    out = [CORE]
    for name in names:
        if name == "layers":
            out += [LayerToggleConfig.of([layer]) for layer in LAYERS if layer != "procedural_memory"]
        elif name == "leave-one-out":
            out += [LayerToggleConfig.parse(n) for n in ("full", "full-counter_evidence", "full-gaps", "full-nli")]
        elif name == "modes":
            out += [LayerToggleConfig.of(mode=mode) for mode in MODES if mode not in ("plan-execute", "auto")]
        else:
            out.append(LayerToggleConfig.parse(name))
    return list(dict.fromkeys(out))


def layers_that_ran(phases: Sequence[str], recalled: bool) -> tuple[list[Layer], list[Layer]]:
    """(the layers that did their work, the layers of which any part ran), from the run's own record."""
    seen = set(phases)
    worked: list[Layer] = [k for k, (work, _) in LAYER_PHASES.items() if seen & set(work)]
    touched: list[Layer] = [k for k, (_, parts) in LAYER_PHASES.items() if seen & set(parts)]
    if recalled:
        worked.append("procedural_memory")
        touched.append("procedural_memory")
    return worked, touched


# -- the pinned tasks --------------------------------------------------------------------------------------------------

_ENGINE: dict[Bucket, Engine] = {
    "analytical": "calculator",
    "numerical": "simulation",
    "literature": "literature",
    "formal": "formal",
    "open_ended": "mixed",
}


class AblationTask(BaseModel):
    """A question with a reference that code worked out, that a published source states, or that Lean must prove."""

    model_config = ConfigDict(extra="forbid")

    id: str
    bucket: Bucket
    smoke: bool = False
    reference_kind: Literal["computed", "published", "theorem"]
    lean_required: bool = False
    case: EvalCase
    offline: OfflineScript = OfflineScript()

    @model_validator(mode="after")
    def _gradable(self) -> AblationTask:
        self.bench()  # refuses earlier turns, projects, datasets, options of its own and a missing ground truth
        if not self.case.reference:
            raise ValueError(f"{self.id}: say where the reference comes from")
        if self.lean_required != (self.bucket == "formal") or self.lean_required != (self.reference_kind == "theorem"):
            raise ValueError(f"{self.id}: formal tasks, and only they, are settled by Lean")
        if (self.reference_kind == "published") != (self.bucket == "literature"):
            raise ValueError(f"{self.id}: literature tasks, and only they, rest on a published source")
        if self.case.framework:
            raise ValueError(f"{self.id}: the orchestration mode belongs to the configuration, not to the task")
        return self

    def bench(self) -> BenchTask:
        """The same task for the grader of the outer loop (tribos.evolve.benchmark.grade)."""
        return BenchTask(
            id=self.id,
            split="held_out",
            engine=_ENGINE[self.bucket],
            case=self.case,
            lean_required=self.lean_required,
            offline=self.offline,
        )


class TaskSet(BaseModel):
    version: str
    sha256: str
    tasks: list[AblationTask]

    def select(self, *, smoke: bool = False, ids: Sequence[str] = ()) -> list[AblationTask]:
        """The tasks of a run, the buckets taken in turn: a run that a cap ends early still covers every bucket."""
        unknown = set(ids) - {t.id for t in self.tasks}
        if unknown:
            raise ValueError(f"no such task: {', '.join(sorted(unknown))}")
        chosen = [t for t in self.tasks if (not smoke or t.smoke) and (not ids or t.id in ids)]
        columns = [[t for t in chosen if t.bucket == bucket] for bucket in BUCKETS]
        return [c[i] for i in range(max(map(len, columns), default=0)) for c in columns if i < len(c)]


def text_sha256(raw: bytes) -> str:
    """The hash of a text file, the same whether it was checked out with LF or with CRLF line ends."""
    return hashlib.sha256(raw.replace(b"\r\n", b"\n")).hexdigest()


def load_tasks(version: str = "v1", folder: Path | None = None) -> TaskSet:
    """The pinned tasks. A file that no longer has the hash of its manifest is refused: change the tasks by adding a new
    version, so that earlier results keep their meaning."""
    folder = folder or TASKS_DIR / check_id(version)
    meta = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    raw = (folder / str(meta["file"])).read_bytes()
    digest = text_sha256(raw)
    if digest != meta["sha256"]:
        raise ValueError(
            f"the tasks of {meta['version']} do not match their manifest (sha256 {digest[:12]}, expected "
            f"{str(meta['sha256'])[:12]}): add a new version instead of changing a pinned one"
        )
    tasks = [AblationTask.model_validate_json(line) for line in raw.decode("utf-8").splitlines() if line.strip()]
    ids = [t.id for t in tasks]
    if len(set(ids)) != len(ids) or len(ids) != meta["tasks"]:
        raise ValueError("the tasks are repeated or their number differs from the manifest")
    return TaskSet(version=str(meta["version"]), sha256=digest, tasks=tasks)


# -- the manifest of a run ---------------------------------------------------------------------------------------------


class ModelTier(BaseModel):
    """A model at a reasoning effort: the axis along which a layer has to transfer."""

    model_config = ConfigDict(extra="forbid", frozen=True, protected_namespaces=())

    model_id: str = Field(min_length=1)
    reasoning_effort: Effort = "medium"

    @classmethod
    def parse(cls, text: str) -> ModelTier:
        """`model` or `model:effort`. The model id is taken as it is, whatever colons it holds; only a last part that is
        an effort is split off. Write the effort as well for an id that ends in one: `vendor:high:medium`."""
        name, colon, effort = text.strip().rpartition(":")
        if colon and effort in get_args(Effort):
            return cls.model_validate({"model_id": name, "reasoning_effort": effort})
        return cls(model_id=text.strip())

    @property
    def name(self) -> str:
        return f"{self.model_id}:{self.reasoning_effort}"


class RunManifest(BaseModel):
    """All that decides the result of one (model, configuration). Only `timestamp` is not part of its identity."""

    model_config = ConfigDict(extra="forbid", frozen=True, protected_namespaces=())

    git_commit: str
    git_dirty: bool
    harness_sha256: str  # the code that ran, which the commit alone does not tell in a tree with changes
    tribos_version: str
    benchmark_version: str
    benchmark_sha256: str
    model_id: str
    reasoning_effort: Effort
    temperature: float
    seed: int
    max_tokens_budget: int
    max_llm_calls: int
    max_tool_calls: int
    max_seconds: float
    concurrency: int
    enabled_layers: tuple[Layer, ...]
    orchestration_mode: Mode
    memory_mode: Literal["OFF"] = "OFF"
    verify: Literal[True] = True
    fixed_options: dict[str, Any] = Field(default_factory=lambda: dict(FIXED_OPTIONS))
    skills_sha256: str = ""  # the frozen skill store of the procedural_memory layer
    lean: bool = False  # without Lean every formal task is "not evaluated"
    offline: bool = False
    platform: str = Field(
        default_factory=lambda: f"{platform.system()} {platform.machine()}, Python {platform.python_version()}"
    )
    timestamp: str = Field(default_factory=lambda: datetime.now(UTC).isoformat(timespec="seconds"))

    @property
    def config(self) -> LayerToggleConfig:
        return LayerToggleConfig.of(self.enabled_layers, self.orchestration_mode)

    @property
    def tier(self) -> ModelTier:
        return ModelTier(model_id=self.model_id, reasoning_effort=self.reasoning_effort)

    @property
    def identity(self) -> str:
        return hashlib.sha256(
            json.dumps(self.model_dump(mode="json", exclude={"timestamp"}), sort_keys=True).encode()
        ).hexdigest()[:16]

    def changed(self, other: RunManifest) -> list[str]:
        """The fields in which two runs differ, apart from the time they were made."""
        mine, theirs = self.model_dump(mode="json"), other.model_dump(mode="json")
        return [k for k in mine if k != "timestamp" and mine[k] != theirs[k]]


def harness_sha256(root: Path) -> str:
    """The content of the package that ran: code, tuned settings, prompts and data. What only reads finished results is
    left out, so a better report does not end an experiment."""
    digest = hashlib.sha256()
    readers = {root / "tribos/eval/ablation" / name for name in ("stats.py", "report.py", "cli.py")}
    for path in sorted((root / "tribos").rglob("*")):
        if (
            path.suffix in (".py", ".yaml", ".md", ".json", ".jsonl")
            and "__pycache__" not in path.parts
            and path not in readers
        ):
            digest.update(
                path.relative_to(root).as_posix().encode() + b"\0" + text_sha256(path.read_bytes()).encode() + b"\0"
            )
    return digest.hexdigest()


def package_version(root: Path | None = None) -> str:
    """The version of the source tree; an installed package may still carry the metadata of an earlier one."""
    project = root / "pyproject.toml" if root else None
    if project is not None and project.is_file():
        return str(tomllib.loads(project.read_text(encoding="utf-8"))["project"]["version"])
    try:
        return metadata.version("tribos")
    except metadata.PackageNotFoundError:
        return "unknown"


def skills_sha256(path: Path) -> str:
    """The identity of a skill store: its rows, not its file, whose bytes change with every reading process."""
    digest = hashlib.sha256()
    conn = sqlite3.connect(f"{path.resolve().as_uri()}?mode=ro", uri=True)
    try:
        for line in conn.iterdump():
            digest.update(line.encode() + b"\n")
    finally:
        conn.close()
    return digest.hexdigest()


__all__ = [
    "BUCKETS",
    "CORE",
    "FRAMEWORKS",
    "LAYERS",
    "MODES",
    "AblationTask",
    "Layer",
    "LayerToggleConfig",
    "ModelTier",
    "RunManifest",
    "TaskSet",
    "design",
    "difference",
    "harness_sha256",
    "layers_that_ran",
    "load_tasks",
    "package_version",
    "skills_sha256",
    "text_sha256",
]
