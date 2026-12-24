"""Each switch has to reach the real pipeline: the layer works when it is on, and no part of it runs when it is off."""

from __future__ import annotations

import asyncio
import json
import os
import time
from typing import Any

import pytest

from tests.agentic_fakes import ScriptedLLM
from tests.fakes import build_recording_registry
from tests.memory.procedural_fakes import draft
from tribos.agentic.runtime import restore_phases, snapshot_phases
from tribos.agents import authoritative_orchestrator as orchestrator_module
from tribos.config.settings import REGISTRY
from tribos.eval.ablation import worker
from tribos.eval.ablation.config import (
    CORE,
    FRAMEWORKS,
    LAYER_PHASES,
    LAYERS,
    SKILL_USER,
    LayerToggleConfig,
    ModelTier,
    RunManifest,
    design,
    difference,
    layers_that_ran,
)
from tribos.eval.ablation.metering import Meter
from tribos.eval.ablation.runner import Limits, copy_skills
from tribos.evolve.benchmark import isolated_env
from tribos.evolve.offline import MODEL_NAME
from tribos.memory.procedural.models import Provenance, SkillDraft, user_scope
from tribos.memory.procedural.store import DB_NAME, SkillStore, get_skill_store
from tribos.tools import registry as registry_module

# -- names, designs and what differs -----------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "name", ["core", "core+gaps", "core+counter_evidence+nli", "core@debate", "core+nli@supervisor", "core@react"]
)
def test_a_name_and_its_configuration_are_the_same_thing(name):
    assert LayerToggleConfig.parse(name).name == name


def test_full_leaves_out_what_needs_a_skill_store():
    assert LayerToggleConfig.parse("full").enabled_layers == ("counter_evidence", "gaps", "nli")
    assert LayerToggleConfig.parse("full-nli").enabled_layers == ("counter_evidence", "gaps")


@pytest.mark.parametrize(
    "name", ["", "gaps", "core+memory", "core+gaps+gaps", "core@swarm", "fuller", "full-verify", "core@react+gaps"]
)
def test_an_unknown_configuration_is_refused(name):
    with pytest.raises(ValueError):
        LayerToggleConfig.parse(name)


def test_layers_cannot_be_combined_with_the_mode_that_runs_none():
    with pytest.raises(ValueError, match="would change nothing"):
        LayerToggleConfig.parse("core+gaps@react")


@pytest.mark.parametrize("change", [{"verify": False}, {"memory_mode": "ON"}])
def test_verification_and_memory_are_not_switches(change):
    with pytest.raises(ValueError):
        LayerToggleConfig.model_validate(change)


def test_a_design_always_holds_the_baseline_and_changes_one_thing_at_a_time():
    for config in design(["layers", "modes"])[1:]:
        assert len(difference(CORE, config)) == 1
    full, *less = design(["leave-one-out"])[1:]
    assert [difference(full, c) for c in less] == [["counter_evidence"], ["gaps"], ["nli"]]
    assert design(["core", "core+gaps", "core+gaps"]) == [CORE, LayerToggleConfig.of(["gaps"])]


def test_a_manifest_is_the_same_run_whatever_the_time():
    fields: dict[str, Any] = {
        "git_commit": "c",
        "git_dirty": False,
        "harness_sha256": "h",
        "tribos_version": "1",
        "benchmark_version": "v1",
        "benchmark_sha256": "b",
        "model_id": "m",
        "reasoning_effort": "low",
        "temperature": 0.0,
        "seed": 1,
        "max_tokens_budget": 1,
        "max_llm_calls": 1,
        "max_tool_calls": 1,
        "max_seconds": 1.0,
        "concurrency": 1,
        "enabled_layers": ("gaps",),
        "orchestration_mode": "plan-execute",
    }
    a, b = RunManifest(**fields, timestamp="2026-01-01"), RunManifest(**fields, timestamp="2026-01-02")
    assert a.identity == b.identity and a.memory_mode == "OFF" and a.config.name == "core+gaps"
    c = RunManifest(**{**fields, "temperature": 0.5})
    assert a.identity != c.identity and a.changed(c) == ["temperature"]


def test_a_model_name_may_hold_a_colon():
    assert ModelTier.parse("vendor/m:free") == ModelTier(model_id="vendor/m:free")
    assert ModelTier.parse("vendor/m:free:high") == ModelTier(model_id="vendor/m:free", reasoning_effort="high")
    assert ModelTier.parse("ollama:llama3:8b") == ModelTier(model_id="ollama:llama3:8b")
    assert ModelTier.parse("provider:high:medium") == ModelTier(model_id="provider:high", reasoning_effort="medium")


# -- the environment ---------------------------------------------------------------------------------------------------


def test_every_setting_used_as_a_switch_exists():
    assert set(CORE.environment()) <= set(REGISTRY)


def test_switches_of_the_caller_do_not_reach_a_run(tmp_path):
    caller = {
        "PATH": "p",
        "TRIBOS_COUNTER_EVIDENCE": "on",
        "TRIBOS_NLI": "model",
        "TRIBOS_PROCEDURAL_MEMORY_ENABLED": "1",
        "TRIBOS_PROJECTS_DIR": "/home/me/projects",
        "TRIBOS_MEM0_ENABLED": "1",
        "TRIBOS_LLM_FALLBACK": "1",
        "TRIBOS_AGENT_MODEL": "another",
    }
    spec = Limits().spec(ModelTier(model_id="m"), offline=False)
    env = {**isolated_env(spec, tmp_path, tmp_path, caller), **CORE.environment()}
    assert (env["TRIBOS_COUNTER_EVIDENCE"], env["TRIBOS_NLI"], env["TRIBOS_PROCEDURAL_MEMORY_ENABLED"]) == (
        "off",
        "off",
        "0",
    )
    assert env["TRIBOS_MEM0_ENABLED"] == "0" and env["TRIBOS_LLM_FALLBACK"] == "0"
    assert not {"TRIBOS_PROJECTS_DIR", "TRIBOS_AGENT_MODEL"} & set(env)


# -- the real pipeline -------------------------------------------------------------------------------------------------

QUESTION = "What are the limits of the Navier-Stokes equations at high Knudsen number?"
PASSAGE = {  # a paraphrase of the textbook result; the identifier is a test fixture, not a real paper
    "arxiv_id": "0000.00001",
    "citation": "Fixture et al., 2000",
    "passage_text": "The Navier-Stokes equations with no-slip boundary conditions break down in the transition regime "
    "above a Knudsen number of about 0.1, where rarefied gas flows deviate from the continuum predictions.",
}
DRAFT = (
    "## Result\n\nThe Navier-Stokes equations with no-slip boundary conditions break down in the transition regime "
    "above a Knudsen number of about 0.1 [Fixture et al., 2000 | arXiv:0000.00001]. The evidence for the free "
    "molecular regime is unclear.\n\n## References\n\n[Fixture et al., 2000 | arXiv:0000.00001]"
)


@pytest.fixture
def pipeline(monkeypatch, tmp_path):
    """Runs one configuration through worker.ask, as a rollout does, with a scripted model and recorded tools."""
    before = snapshot_phases()
    from tribos.extensions import load_extensions

    load_extensions()
    registered = snapshot_phases()

    def literature(kwargs: dict[str, Any]) -> dict[str, Any]:
        return {"ranked_passages": [dict(PASSAGE)], "total_found": 1}

    tools = dict.fromkeys(
        ("archivon_literature_synthesis", "archivon_literature_search"),
        (registry_module.LiteratureSynthesisInput, literature),
    )

    def run(  # counted=False: a model client that bypasses the meter
        config: LayerToggleConfig,
        question: str = QUESTION,
        user_id: str = SKILL_USER,
        *,
        live: bool = True,
        counted: bool = True,
        meter: Meter | None = None,
    ) -> tuple[dict[str, Any], ScriptedLLM, Meter]:
        restore_phases(registered)
        registry, _calls = build_recording_registry(tools)
        llm = ScriptedLLM(
            {
                "gaps": json.dumps(
                    {"sub_questions": [{"id": "q0", "status": "missing"}], "queries": ["free molecular flow"]}
                )
            },
            DRAFT,
        )
        monkeypatch.setattr(orchestrator_module, "get_tool_registry", lambda: registry)
        # A "live" run asks this factory for its model; a rehearsal has to replace the factory itself.
        monkeypatch.setattr(orchestrator_module, "get_llm", (lambda **_: llm) if live else None)
        monkeypatch.setattr(worker, "meter_openai", lambda _meter: None)
        monkeypatch.setattr(worker, "countable", lambda _model: counted)
        monkeypatch.setattr("tribos.evolve.offline.OfflineModel", lambda _script: llm)
        spec = Limits().spec(ModelTier(model_id=MODEL_NAME), offline=not live)
        with monkeypatch.context() as env:
            for key in [k for k in os.environ if k.startswith("TRIBOS_")]:
                env.delenv(key)
            state = tmp_path / "state"
            for key, value in {**isolated_env(spec, state, tmp_path, {}), **config.environment()}.items():
                if key.startswith("TRIBOS_"):
                    env.setenv(key, value)
            meter = meter or Meter(spec.max_tokens, spec.max_llm_calls, spec.max_tool_calls)
            payload = asyncio.run(
                worker.ask(
                    {
                        "run": "t-0",
                        "question": question,
                        "web": True,
                        "config": config.model_dump(mode="json"),
                        "spec": spec.model_dump(mode="json"),
                        "user_id": user_id,
                        "offline": None,
                    },
                    meter,
                )
            )
        return payload, llm, meter

    try:
        yield run
    finally:
        restore_phases(before)


def _ran(payload: dict[str, Any]) -> tuple[set[str], set[str]]:
    artifacts = payload["execution_artifacts"]
    phases = [p["phase"] for p in artifacts.get("agent_run", {}).get("phases", [])]
    worked, touched = layers_that_ran(phases, bool(artifacts.get("procedural_memory")))
    return set(worked), set(touched)


def test_core_runs_no_optional_layer(pipeline):
    payload, llm, _ = pipeline(CORE)
    assert payload["framework_used"] == "agentic-plan-execute" and payload["verification_report"]
    assert _ran(payload) == (set(), set())
    assert not {"gaps", "nli", "counter_evidence"} & set(llm.phases())


@pytest.mark.parametrize("layer", ["counter_evidence", "gaps", "nli"])
def test_a_layer_works_when_it_is_on_and_alone(pipeline, layer):
    payload, llm, _ = pipeline(LayerToggleConfig.of([layer]))
    assert _ran(payload) == ({layer}, {layer})
    if layer != "counter_evidence":  # that one asks the model only about passages it found to disagree
        assert layer in llm.phases()


def test_every_phase_named_as_a_layer_exists():
    from tribos.extensions import load_extensions

    load_extensions()
    named = {p for work, parts in LAYER_PHASES.values() for p in (*work, *parts)}
    assert named <= set(snapshot_phases())


@pytest.mark.parametrize("mode", ["react", "supervisor", "debate"])
def test_a_mode_reaches_the_pipeline(pipeline, mode):
    payload, _, meter = pipeline(LayerToggleConfig.of(mode=mode), live=False)
    assert payload["framework_used"] == FRAMEWORKS[mode]
    phases = {p["phase"] for p in payload["execution_artifacts"].get("agent_run", {}).get("phases", [])}
    assert (mode in phases) == (mode != "react")
    assert _ran(payload)[1] == set() and meter.calls and meter.tokens


def test_a_run_stops_spending_at_its_limits(pipeline):
    """The classic pipeline has no budget of its own; the meter holds there too."""
    _, llm, meter = pipeline(
        LayerToggleConfig.of(mode="react"), live=False, meter=Meter(max_tokens=100_000, max_calls=1, max_tools=0)
    )
    assert len(llm.calls) == meter.calls and meter.refused


def test_a_model_that_cannot_be_counted_is_never_called(pipeline):
    """Another SDK would spend tokens past the caps. main() turns this mark into the end of the experiment."""
    meter = Meter(100_000, 10, 10)
    try:
        _, llm, _ = pipeline(CORE, counted=False, meter=meter)
        assert not llm.calls
    except worker.BrokenToggle:
        pass
    assert meter.uncounted == "ScriptedLLM"
    assert "neither be measured nor capped" in worker.uncounted_reason(meter)


def test_switching_off_a_phase_that_is_gone_is_an_error(pipeline):
    phases = snapshot_phases()
    phases.pop("gaps")
    try:
        restore_phases(phases)
        with pytest.raises(worker.BrokenToggle, match="gaps"):
            worker.remove_phases(CORE.removed_phases())
    finally:
        pass  # the fixture puts the phases back


# -- procedural memory -------------------------------------------------------------------------------------------------


@pytest.fixture
def skills(tmp_path):
    """A store with one verified skill that fits QUESTION. Recall happens where tool calls are planned and where
    analysis code is written; a question that the pipeline computes directly passes neither."""
    store = SkillStore(tmp_path / "source")
    scope = user_scope(SKILL_USER)
    skill = store.add_candidate(
        scope,
        SkillDraft(**draft(domain_tags=["navier-stokes"])),
        Provenance(source_finding_id="F1", verification_seal="replicated", created_at=time.time()),
    )
    store.set_status(scope, skill.skill_id, skill.version, "verified", "test")
    return tmp_path / "source" / DB_NAME, store, scope


def test_procedural_memory_recalls_from_a_private_copy(pipeline, skills, tmp_path):
    source, store, scope = skills
    copy_skills(source, tmp_path / "state")
    on = LayerToggleConfig.of(["procedural_memory"])
    payload, llm, _ = pipeline(on)
    assert _ran(payload) == ({"procedural_memory"}, {"procedural_memory"})
    assert any("solve_stiff" in user for _, _, user in llm.calls)
    copy = get_skill_store(str(tmp_path / "state" / "memory"))
    assert copy.list_skills([scope])[0].stats.retrievals == 1
    assert store.list_skills([scope])[0].stats.retrievals == 0  # the source is as it was

    payload, llm, _ = pipeline(CORE)  # the copy is still there, and nothing reads it
    assert _ran(payload) == (set(), set()) and not any("solve_stiff" in user for _, _, user in llm.calls)


def test_the_skills_of_another_user_are_not_recalled(pipeline, skills, tmp_path):
    copy_skills(skills[0], tmp_path / "state")
    payload, _, _ = pipeline(LayerToggleConfig.of(["procedural_memory"]), user_id="someone-else")
    assert _ran(payload) == (set(), set())


def test_layers_are_read_from_the_record_of_the_run():
    assert layers_that_ran(["decompose", "nli_setup"], False) == ([], ["nli"])  # touched, though it did not work
    assert layers_that_ran(["counter_evidence", "gaps"], True) == (
        ["counter_evidence", "gaps", "procedural_memory"],
        ["counter_evidence", "gaps", "procedural_memory"],
    )
    assert set(LAYER_PHASES) == set(LAYERS)
