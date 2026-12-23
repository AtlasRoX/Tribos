"""
HarnessConfig: the bounded, versioned knobs of the Tribos harness that the outer loop may tune.

The product modules (router, context gate, run budget, mathematics agent, tool reliability) read their tunable values
from `harness()`, which loads `harness_config.yaml` once per process. The schema defaults are the hand-tuned values
the modules had before the extraction, so the baseline file reproduces the earlier behaviour exactly.

What is deliberately not here, because tuning it could trade honesty for a better score:
- the admission rule K >= 1 and the source weights of unverified (forum), outdated and false (retracted) sources;
- the rule that a safety-critical question never goes to the swarm, and the high-stakes escalation;
- the finalization reserve and the run's total budgets (a benchmark compares harnesses at equal budgets);
- every grounding rule in tribos/agents/prompts.py and everything under tribos/verify.

Bounds point in the safe direction where a knob touches evidence quality: a positive source weight can only be lowered,
conflicts can only be detected more readily, and corroboration can only be made stricter.

An environment variable that an operator sets explicitly still wins over the configured value.
"""

from __future__ import annotations

import functools
import hashlib
import json
import logging
from pathlib import Path
from typing import Annotated, Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator, model_validator

logger = logging.getLogger(__name__)

CONFIG_PATH = Path(__file__).with_name("harness_config.yaml")
SCHEMA_VERSION = 1
BASELINE_VERSION = "baseline"
MAX_CONFIG_BYTES = 32_000

Gain = Annotated[float, Field(ge=0.0, le=4.0)]
Penalty = Annotated[float, Field(ge=-4.0, le=0.0)]
Bias = Annotated[float, Field(ge=-1.0, le=2.0)]
Share = Annotated[float, Field(ge=0.05, le=1.0)]
Boost = Annotated[float, Field(ge=1.0, le=2.0)]


class ConfigError(ValueError):
    """The harness configuration is missing, malformed or out of bounds."""


class _Section(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)


# -- routing ---------------------------------------------------------------------------------------------------------

class DirectWeights(_Section):
    bias: Bias = 1.0
    explicit_parts: Penalty = -0.9
    decomposable: Penalty = -0.7
    breadth: Penalty = -0.2
    multi_domain: Penalty = -0.5
    open_ended: Penalty = -0.3
    open_ended_breadth: Penalty = -0.4
    exploratory: Penalty = -0.6


class PlanExecuteWeights(_Section):
    bias: Bias = 0.5
    explicit_parts: Gain = 0.9
    decomposable: Gain = 0.8
    computational_parallel: Gain = 0.6
    multi_domain: Gain = 0.4
    breadth_parallel: Gain = 0.3


class DebateWeights(_Section):
    bias: Bias = 0.2
    hypothesis: Gain = 2.4
    contested: Gain = 1.0
    contested_stakes: Gain = 1.4
    computational: Penalty = -0.8


class SupervisorWeights(_Section):
    bias: Bias = 0.2
    open_ended_breadth: Gain = 1.8
    multi_domain: Gain = 0.9
    target_evaluation: Gain = 0.6
    explicit_parts: Penalty = -0.9
    sequential: Penalty = -0.6
    computational: Penalty = -0.6


class SwarmWeights(_Section):
    """The high-stakes penalty of the swarm is a safety rule and stays in the router."""

    bias: Bias = -0.2
    exploratory: Gain = 2.0
    computational: Penalty = -0.8
    explicit_parts: Penalty = -0.4


class RouterConfig(_Section):
    """tribos/agentic/router.py: feature blending, confidence thresholds and the per-approach score weights."""

    softmax_temperature: float = Field(default=0.4, ge=0.1, le=2.0)
    llm_weight: float = Field(default=0.65, ge=0.0, le=1.0)
    semantic_only_weight: float = Field(default=0.45, ge=0.0, le=1.0)
    adjudicate_below: float = Field(default=0.5, ge=0.0, le=1.0)
    adjudicate_margin: float = Field(default=0.2, ge=0.0, le=1.0)
    uncertain_below: float = Field(default=0.45, ge=0.0, le=1.0)
    debate_parts_damping: float = Field(default=0.6, ge=0.0, le=1.0)
    brief_min_parts: int = Field(default=3, ge=2, le=8)
    direct: DirectWeights = DirectWeights()
    plan_execute: PlanExecuteWeights = PlanExecuteWeights()
    debate: DebateWeights = DebateWeights()
    supervisor: SupervisorWeights = SupervisorWeights()
    swarm: SwarmWeights = SwarmWeights()


# -- context gate ----------------------------------------------------------------------------------------------------

class ContextGateConfig(_Section):
    """tribos/agents/context_gate.py: how much evidence is kept, how it is ranked, and the positive source weights."""

    budget_chars: int = Field(default=6000, ge=1000, le=20_000)
    per_passage_max_sentences: int = Field(default=6, ge=1, le=20)
    min_sentence_chars: int = Field(default=25, ge=10, le=80)
    bm25_k1: float = Field(default=1.2, ge=0.5, le=3.0)
    bm25_b: float = Field(default=0.75, ge=0.0, le=1.0)
    corroboration_overlap: float = Field(default=0.7, ge=0.7, le=0.95)
    conflict_overlap: float = Field(default=0.8, ge=0.6, le=0.8)
    weight_official: int = Field(default=3, ge=1, le=3)
    weight_internal: int = Field(default=2, ge=1, le=2)
    weight_external: int = Field(default=1, ge=0, le=1)
    rank_boost_official: Boost = 1.0
    rank_boost_internal: Boost = 1.0
    rank_boost_external: Boost = 1.0

    @model_validator(mode="after")
    def _ordered(self) -> ContextGateConfig:
        if not self.weight_official >= self.weight_internal >= self.weight_external:
            raise ValueError("source weights must keep the order official >= internal >= external")
        return self


# -- stage budgets ---------------------------------------------------------------------------------------------------

# Optional stages whose token share may be capped. The draft and the revision (budget.FINAL_PHASES) and the stages
# that check claims (nli, confidence, counter-evidence, critics) are left out: starving them would weaken the answer's
# verification.
TUNABLE_STAGES = ("router", "decompose", "plan_execute", "plan_join", "math_agent", "formal_proof", "hypothesis",
                  "specialist", "analyst", "chem_agent")


class BudgetConfig(_Section):
    """tribos/agentic/budget.py: planning limits and the split between optional stages. The totals and the reserve for
    the final draft and its revision are not tunable."""

    max_plan_nodes: int = Field(default=12, ge=1, le=20)
    max_replans: int = Field(default=1, ge=0, le=3)
    stage_token_shares: dict[str, Share] = Field(default_factory=dict)

    @field_validator("stage_token_shares")
    @classmethod
    def _known_stages(cls, value: dict[str, float]) -> dict[str, float]:
        unknown = sorted(set(value) - set(TUNABLE_STAGES))
        if unknown:
            raise ValueError(f"not a tunable stage: {', '.join(unknown)} (tunable: {', '.join(TUNABLE_STAGES)})")
        return dict(sorted(value.items()))


# -- tools: retries and fallback order --------------------------------------------------------------------------------

Fallback = Literal["simplify first", "expand first", "numeric scan", "wide numeric scan", "numeric quadrature"]
FALLBACKS: tuple[Fallback, ...] = ("simplify first", "expand first", "numeric scan", "wide numeric scan",
                                   "numeric quadrature")


class ToolsConfig(_Section):
    """Retries of networked tools, the mathematics agent's repair limits and the order of its fallbacks (the exact
    method always runs first), and the time the Lean stage may take."""

    network_retries: int = Field(default=2, ge=0, le=5)
    math_max_repairs: int = Field(default=4, ge=0, le=10)
    math_max_strategies: int = Field(default=6, ge=1, le=10)
    math_max_llm_steps: int = Field(default=6, ge=0, le=12)
    math_time_budget_s: float = Field(default=90.0, ge=10.0, le=300.0)
    math_fallback_order: tuple[Fallback, ...] = FALLBACKS
    lean_budget_s: float = Field(default=150.0, ge=20.0, le=600.0)

    @field_validator("math_fallback_order")
    @classmethod
    def _permutation(cls, value: tuple[Fallback, ...]) -> tuple[Fallback, ...]:
        if sorted(value) != sorted(FALLBACKS):
            raise ValueError(f"must list each fallback exactly once: {', '.join(FALLBACKS)}")
        return value


class HarnessConfig(_Section):
    schema_version: Literal[1] = 1
    version: str = Field(default=BASELINE_VERSION, pattern=r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")
    parent: str | None = Field(default=None, pattern=r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")
    router: RouterConfig = RouterConfig()
    context_gate: ContextGateConfig = ContextGateConfig()
    budget: BudgetConfig = BudgetConfig()
    tools: ToolsConfig = ToolsConfig()

    def fingerprint(self) -> str:
        """Hash of the behaviour (version labels excluded): two configurations with one fingerprint act the same."""
        body = self.model_dump(mode="json", exclude={"version", "parent"})
        return hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest()[:16]


COMPONENTS = ("router", "context_gate", "budget", "tools")


# -- reading and writing ----------------------------------------------------------------------------------------------

class _StrictLoader(yaml.SafeLoader):
    """SafeLoader that refuses duplicate keys and aliases (a later duplicate would silently win over a reviewed one)."""

    def compose_node(self, parent: Any, index: Any) -> Any:
        if self.check_event(yaml.events.AliasEvent):
            raise ConfigError("YAML aliases are not allowed in the harness configuration")
        return super().compose_node(parent, index)

    def construct_mapping(self, node: Any, deep: bool = False) -> dict[Any, Any]:
        keys = [self.construct_object(k, deep=True) for k, _ in node.value]
        dup = sorted({str(k) for k in keys if keys.count(k) > 1})
        if dup:
            raise ConfigError(f"duplicate key in the harness configuration: {', '.join(dup)}")
        mapping: dict[Any, Any] = super().construct_mapping(node, deep=deep)
        return mapping


def parse_config(text: str) -> HarnessConfig:
    if len(text.encode("utf-8")) > MAX_CONFIG_BYTES:
        raise ConfigError(f"the harness configuration is larger than {MAX_CONFIG_BYTES} bytes")
    try:
        data = yaml.load(text, Loader=_StrictLoader)  # noqa: S506  # nosec B506 - a SafeLoader subclass
    except yaml.YAMLError as exc:
        raise ConfigError(f"the harness configuration is not valid YAML: {exc}") from exc
    if not isinstance(data, dict):
        raise ConfigError("the harness configuration must be a mapping")
    try:
        return HarnessConfig.model_validate(data)
    except ValidationError as exc:
        raise ConfigError(str(exc)) from exc


def load_config(path: Path | None = None) -> HarnessConfig:
    """Read and validate a configuration file; raises ConfigError. The outer loop always uses this strict form."""
    path = path or CONFIG_PATH
    try:
        text = path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as exc:
        raise ConfigError(f"cannot read the harness configuration {path.name}: {exc}") from exc
    return parse_config(text)


_HEADER = """\
# Tunable knobs of the Tribos harness (schema and bounds: tribos/evolve/config.py).
# Written by dump_config(); the outer loop proposes changes to this file and a person reviews them.
# An environment variable that is set explicitly (docs/configuration.md) wins over the value here.
"""


def dump_config(config: HarnessConfig) -> str:
    """The canonical YAML text, so that a one-value change is a one-line diff."""
    return _HEADER + str(yaml.safe_dump(config.model_dump(mode="json"), sort_keys=False, allow_unicode=True, width=120))


@functools.lru_cache(maxsize=1)
def harness() -> HarnessConfig:
    """The configuration this process runs with. A broken file must not take the product down: the error is logged and
    the schema defaults (the baseline) are used. Read once: a candidate is evaluated in a process of its own."""
    try:
        return load_config()
    except ConfigError as exc:
        logger.error("Using the default harness configuration: %s", exc)
        return HarnessConfig()


def get_value(config: HarnessConfig, dotted: str) -> Any:
    """The value of "router.direct.bias"; raises ConfigError for a path that names no knob."""
    node: Any = config
    for part in dotted.split("."):
        if isinstance(node, _Section) and part in type(node).model_fields:
            node = getattr(node, part)
        elif isinstance(node, dict) and part in TUNABLE_STAGES:
            node = node.get(part)
        else:
            raise ConfigError(f"unknown harness knob: {dotted}")
    return node


def with_values(config: HarnessConfig, changes: dict[str, Any], *, version: str | None = None) -> HarnessConfig:
    """A validated copy with `changes` ({"router.llm_weight": 0.5}) applied; `version` names the copy and records the
    original as its parent. Raises ConfigError when a path names no knob or a value is out of bounds."""
    data = config.model_dump(mode="json")
    for dotted, value in changes.items():
        parts = dotted.split(".")
        if parts[0] not in COMPONENTS or len(parts) < 2:
            raise ConfigError(f"not a tunable knob: {dotted}")
        if isinstance(get_value(config, dotted), _Section):
            raise ConfigError(f"{dotted} is a group of knobs; name one value")
        node = data
        for part in parts[:-1]:
            node = node[part]
        if value is None and parts[:-1] == ["budget", "stage_token_shares"]:
            node.pop(parts[-1], None)  # removes the cap
        else:
            node[parts[-1]] = value
    if version is not None:
        data["parent"], data["version"] = config.version, version
    try:
        return HarnessConfig.model_validate(data)
    except ValidationError as exc:
        raise ConfigError(str(exc)) from exc


def knobs(config: HarnessConfig | None = None) -> dict[str, Any]:
    """Every tunable value by dotted path (what a proposer may change)."""
    out: dict[str, Any] = {}

    def walk(node: Any, prefix: str) -> None:
        for name in type(node).model_fields:
            value = getattr(node, name)
            if isinstance(value, _Section):
                walk(value, f"{prefix}{name}.")
            else:
                out[f"{prefix}{name}"] = value

    cfg = config or HarnessConfig()
    for component in COMPONENTS:
        walk(getattr(cfg, component), f"{component}.")
    return out
