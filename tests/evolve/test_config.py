"""HarnessConfig: the extraction changed no behaviour, and no value can leave its safe bounds."""

from __future__ import annotations

import random

import pytest

from tribos.agentic import math_agent, router
from tribos.agentic.budget import BudgetExhausted, RunBudget
from tribos.agents import context_gate as cg
from tribos.axiom.agent import HybridPolicy, MathAgentConfig, MathState
from tribos.axiom.problem import parse_problem
from tribos.evolve import config as c

# -- the baseline is the behaviour before the extraction -----------------------------------------------------------------

def test_schema_defaults_are_the_hand_tuned_values() -> None:
    knobs = c.knobs()
    legacy = {
        "router.softmax_temperature": 0.4, "router.llm_weight": 0.65, "router.semantic_only_weight": 0.45,
        "router.adjudicate_below": 0.5, "router.adjudicate_margin": 0.2, "router.uncertain_below": 0.45,
        "router.debate_parts_damping": 0.6, "router.brief_min_parts": 3,
        "context_gate.budget_chars": 6000, "context_gate.per_passage_max_sentences": 6,
        "context_gate.min_sentence_chars": 25, "context_gate.bm25_k1": 1.2, "context_gate.bm25_b": 0.75,
        "context_gate.corroboration_overlap": 0.7, "context_gate.conflict_overlap": 0.8,
        "context_gate.weight_official": 3, "context_gate.weight_internal": 2, "context_gate.weight_external": 1,
        "budget.max_plan_nodes": 12, "budget.max_replans": 1, "budget.stage_token_shares": {},
        "tools.network_retries": 2, "tools.math_max_repairs": 4, "tools.math_max_strategies": 6,
        "tools.math_max_llm_steps": 6, "tools.math_time_budget_s": 90.0, "tools.lean_budget_s": 150.0,
    }
    assert {k: knobs[k] for k in legacy} == legacy
    assert MathAgentConfig() == MathAgentConfig(max_repairs=4, max_strategies=6, max_llm_steps=6, time_budget_s=90.0)


def test_the_shipped_file_loads_and_a_baseline_file_equals_the_defaults() -> None:
    shipped = c.load_config()
    if shipped.version == c.BASELINE_VERSION:  # a reviewed, evolved file carries its own version
        assert shipped == c.HarnessConfig()
    assert c.CONFIG_PATH.read_text(encoding="utf-8") == c.dump_config(shipped)


def _legacy_terms(f: dict[str, float]) -> dict[str, float]:
    """score_terms as it was written before the weights moved to the configuration, summed per approach."""
    stakes = max(f["high_stakes"], f["recommendation"], f["comparison"])
    hyp = 2.4 * f["hypothesis"]
    con = 1.0 * f["contested"] + 1.4 * f["contested"] * stakes
    par = max(f["decomposable"], f["explicit_parts"], f["multi_domain"])
    return {
        router.DIRECT: 1.0 - 0.9 * f["explicit_parts"] - 0.7 * f["decomposable"] - 0.2 * f["breadth"]
        - 0.5 * f["multi_domain"] - 0.3 * f["open_ended"] - 0.4 * f["open_ended"] * f["breadth"] - 0.6 * f["exploratory"],
        router.AGENTIC: 0.5 + 0.9 * f["explicit_parts"] + 0.8 * f["decomposable"] + 0.6 * f["computational"] * par
        + 0.4 * f["multi_domain"] + 0.3 * f["breadth"] * par,
        router.DEBATE: 0.2 + hyp + con - 0.6 * f["brief"] * (hyp + con) - 0.8 * f["computational"],
        router.SUPERVISOR: 0.2 + 1.8 * f["open_ended"] * f["breadth"] + 0.9 * f["multi_domain"] * (1 - f["explicit_parts"])
        + 0.6 * f["target_evaluation"] * f["open_ended"] - 0.9 * f["explicit_parts"] - 0.6 * f["sequential"]
        - 0.6 * f["computational"],
        router.SWARM: -0.2 + 2.0 * f["exploratory"] * (1 - f["high_stakes"]) - 1.0 * f["high_stakes"]
        - 0.8 * f["computational"] - 0.4 * f["explicit_parts"],
    }


def test_router_scores_are_unchanged_by_the_extraction(monkeypatch: pytest.MonkeyPatch) -> None:
    # Against the default weights, whatever configuration is active. A test may not skip itself for an evolved
    # configuration: the gate refuses a candidate with fewer passing tests than the baseline.
    monkeypatch.setattr(router, "_TUNED", c.HarnessConfig().router)
    monkeypatch.setattr(router, "DEBATE_PARTS_DAMPING", c.HarnessConfig().router.debate_parts_damping)
    rng = random.Random(7)
    for _ in range(300):
        f = {name: round(rng.random(), 3) for name in (*router.FEATURES, "brief")}
        got = {fw: sum(w for _, w in terms) for fw, terms in router.score_terms(f).items()}
        assert got == pytest.approx(_legacy_terms(f), abs=1e-12)


# -- bounds --------------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("path, value", [
    ("context_gate.weight_official", 4), ("context_gate.weight_external", 2), ("context_gate.conflict_overlap", 0.95),
    ("context_gate.corroboration_overlap", 0.5), ("context_gate.budget_chars", 500_000),
    ("router.softmax_temperature", 0.0), ("router.softmax_temperature", float("nan")), ("router.direct.breadth", 0.5),
    ("tools.network_retries", 50), ("tools.math_fallback_order", ["numeric scan"]),
    ("budget.stage_token_shares.router", 0.0),
])
def test_values_outside_the_bounds_are_refused(path: str, value: object) -> None:
    with pytest.raises(c.ConfigError):
        c.with_values(c.HarnessConfig(), {path: value})


@pytest.mark.parametrize("path", [
    "version", "schema_version", "router", "router.direct", "router.swarm.high_stakes", "context_gate.weight_unverified",
    "context_gate.weight_false", "budget.final_reserve_tokens", "budget.max_tokens", "budget.stage_token_shares.revision",
    "budget.stage_token_shares.first_draft", "budget.stage_token_shares.nli", "nope.nope", "",
])
def test_safety_values_and_groups_are_not_knobs(path: str) -> None:
    with pytest.raises(c.ConfigError):
        c.with_values(c.HarnessConfig(), {path: 1})


def test_final_and_checking_stages_can_never_be_capped() -> None:
    for stage in ("first_draft", "revision", "nli", "confidence", "counter_evidence", "debate"):
        with pytest.raises(c.ConfigError):
            c.parse_config(f"budget:\n  stage_token_shares:\n    {stage}: 0.1\n")


@pytest.mark.parametrize("text", [
    "- a\n", "router: [", "unknown: 1\n", "router:\n  llm_weight: 0.5\n  llm_weight: 0.6\n",
    "router: &a\n  llm_weight: 0.5\nbudget: *a\n", "x: !!python/object/apply:os.system ['echo hi']\n",
    "version: '../../x'\n", "#" * (c.MAX_CONFIG_BYTES + 1),
])
def test_malformed_files_are_refused(text: str) -> None:
    with pytest.raises(c.ConfigError):
        c.parse_config(text)


def test_with_values_versions_the_copy_and_keeps_the_original() -> None:
    base = c.HarnessConfig()
    child = c.with_values(base, {"router.direct.bias": 1.25, "budget.stage_token_shares.router": 0.1}, version="cand_001")
    assert (child.version, child.parent) == ("cand_001", "baseline")
    assert child.router.direct.bias == 1.25 and base.router.direct.bias == 1.0
    assert c.parse_config(c.dump_config(child)) == child
    assert child.fingerprint() != base.fingerprint()
    relabelled = base.model_copy(update={"version": "other"})
    assert relabelled.fingerprint() == base.fingerprint()
    removed = c.with_values(child, {"budget.stage_token_shares.router": None})
    assert removed.budget.stage_token_shares == {}


def test_one_change_is_a_small_diff() -> None:
    a = c.dump_config(c.HarnessConfig()).splitlines()
    b = c.dump_config(c.with_values(c.HarnessConfig(), {"context_gate.budget_chars": 5000})).splitlines()
    assert sum(x != y for x, y in zip(a, b, strict=True)) == 1


def test_a_broken_file_never_takes_the_product_down(monkeypatch: pytest.MonkeyPatch, tmp_path, caplog) -> None:
    bad = tmp_path / "bad.yaml"
    bad.write_text("router: {llm_weight: 9}", encoding="utf-8")
    monkeypatch.setattr(c, "CONFIG_PATH", bad)
    c.harness.cache_clear()
    try:
        assert c.harness() == c.HarnessConfig()
        assert "default harness configuration" in caplog.text
    finally:
        monkeypatch.undo()
        c.harness.cache_clear()


# -- the product honours the configuration ---------------------------------------------------------------------------------

@pytest.fixture
def tuned(monkeypatch: pytest.MonkeyPatch):
    def apply(changes: dict[str, object]) -> c.HarnessConfig:
        cfg = c.with_values(c.HarnessConfig(), changes)
        monkeypatch.setattr("tribos.agentic.budget.harness", lambda: cfg)
        monkeypatch.setattr("tribos.agentic.math_agent.harness", lambda: cfg)
        return cfg
    return apply


def test_an_explicit_environment_variable_wins(tuned, monkeypatch: pytest.MonkeyPatch) -> None:
    tuned({"budget.max_replans": 3, "tools.math_max_repairs": 1})
    assert RunBudget.from_env().max_replans == 3
    assert math_agent.agent_limits().max_repairs == 1
    monkeypatch.setenv("TRIBOS_AGENT_MAX_REPLANS", "0")
    monkeypatch.setenv("TRIBOS_MATH_AGENT_MAX_REPAIRS", "5")
    assert RunBudget.from_env().max_replans == 0
    assert math_agent.agent_limits().max_repairs == 5


def test_a_stage_share_stops_that_stage_only_and_leaves_the_reserve(tuned) -> None:
    tuned({"budget.stage_token_shares.plan_execute": 0.05})
    b = RunBudget.from_env()
    reserve = b.final_reserve_tokens
    limit = int(0.05 * (b.max_tokens - reserve))
    alloc = b.admit("plan_execute", 400, 1_000_000)
    assert alloc.output_cap == limit - 100
    with pytest.raises(BudgetExhausted, match="plan_execute stage"):
        b.admit("plan_execute", 400, 100)
    with pytest.raises(BudgetExhausted, match="plan_execute stage"):
        b.charge_llm("plan_execute", 400, 100)
    assert not b.optional_exhausted_reason and not b.exhausted_reason
    assert b.admit("hypothesis", 400, 1000).output_cap == 1000
    assert b.final_reserve_tokens == reserve
    assert b.admit("first_draft", 400, 5000).output_cap == 5000


def test_the_fallback_order_never_moves_the_exact_method_or_drops_a_strategy(tuned) -> None:
    spec = parse_problem("Solve cos(x) = x for x.")
    assert spec.parsed
    base = [n for n, _ in HybridPolicy(None).rules._ladder(MathState(spec=spec))]
    tuned({"tools.math_fallback_order": list(reversed(c.FALLBACKS))})
    got = [n for n, _ in math_agent.ordered_policy(HybridPolicy(None), spec).rules._ladder(MathState(spec=spec))]
    assert base == ["exact solve", "numeric scan", "wide numeric scan"]
    assert got == ["exact solve", "wide numeric scan", "numeric scan"]
    tuned({})
    same = [n for n, _ in math_agent.ordered_policy(HybridPolicy(None), spec).rules._ladder(MathState(spec=spec))]
    assert same == base


def test_no_tuning_admits_what_the_original_weights_withheld(monkeypatch: pytest.MonkeyPatch) -> None:
    """Property: over random passages, every statement admitted under any allowed weights was admitted at baseline."""
    rng = random.Random(11)
    subjects = ["yield strength of the annealed steel plate", "critical buckling load of the slender column"]

    def passages() -> list[dict[str, str]]:
        out = []
        for i in range(rng.randint(2, 6)):
            cls = rng.choice(list(cg.SOURCE_WEIGHTS))
            text = f"The measured {rng.choice(subjects)} equals {rng.choice([100, 120])} units in the reported tests."
            out.append({"passage_text": text, "title": f"s{i}", "cls": cls})
        return out

    def admitted(ps: list[dict[str, str]]) -> set[int]:
        res = cg.gate("measured yield strength buckling load units", ps, 20_000, classify=lambda p: p["cls"])
        return {f.doc for f in res.facts if f.K >= 1}

    for _ in range(300):
        ps = passages()
        monkeypatch.setattr(cg, "SOURCE_WEIGHTS", {**cg.SOURCE_WEIGHTS, "official": 3, "internal": 2, "external": 1})
        monkeypatch.setattr(cg, "CORROBORATION_OVERLAP", 0.7)
        monkeypatch.setattr(cg, "CONFLICT_OVERLAP", 0.8)
        baseline = admitted(ps)
        ext = rng.randint(0, 1)
        internal = rng.randint(max(1, ext), 2)
        official = rng.randint(internal, 3)
        monkeypatch.setattr(cg, "SOURCE_WEIGHTS", {**cg.SOURCE_WEIGHTS, "official": official, "internal": internal,
                                                    "external": ext})
        monkeypatch.setattr(cg, "CORROBORATION_OVERLAP", rng.uniform(0.7, 0.95))
        monkeypatch.setattr(cg, "CONFLICT_OVERLAP", rng.uniform(0.6, 0.8))
        assert admitted(ps) <= baseline
    assert (cg.SOURCE_WEIGHTS["unverified"], cg.SOURCE_WEIGHTS["outdated"], cg.SOURCE_WEIGHTS["false"]) == (0, -2, -3)


def test_the_product_imports_nothing_of_the_loop_but_its_configuration() -> None:
    """The loop must never run in a chat, and the desktop package ships only these files of it. The ablation suite
    (tribos/eval) is the second developer tool: it may use the loop's benchmark, and no product module imports it."""
    import re
    from pathlib import Path

    root = Path(c.__file__).parents[2]
    tools = (root / "tribos" / "evolve", root / "tribos" / "eval")
    found, ablation = set(), []
    for folder in ("tribos", "app"):
        for path in (root / folder).rglob("*.py"):
            if not any(path.is_relative_to(tool) for tool in tools):
                text = path.read_text(encoding="utf-8")
                found |= set(re.findall(r"(?:from|import)\s+((?:tribos)?\.*evolve[\w.]*)", text))
                if re.search(r"(?:from|import)\s+(?:tribos)?\.*eval\b(?!\s*\()|from\s+(?:tribos|\.+)\s+import\s[^\n]*\beval\b", text):
                    ablation.append(path.name)
    assert found and {name.partition("evolve")[2] for name in found} == {".config"}
    assert ablation == []
    shipped = (root / "desktop" / "build.ps1").read_text(encoding="utf-8")
    assert "$_ -notlike 'tribos/eval/*'" in shipped, "the desktop package must leave the ablation suite out"
