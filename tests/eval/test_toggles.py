"""Each switch has to reach the real pipeline: the layer works when it is on, and no part of it runs when it is off."""

from __future__ import annotations

import asyncio
import json
import os
import time
from collections.abc import Callable
from typing import Any

import httpx
import pytest
from langchain_openai import ChatOpenAI

from tests.agentic_fakes import ScriptedLLM
from tests.fakes import build_recording_registry
from tests.memory.procedural_fakes import draft
from tribos.agentic import codeact
from tribos.agentic.runtime import restore_phases, snapshot_phases
from tribos.agents import authoritative_orchestrator as orchestrator_module
from tribos.agents import query_planner
from tribos.config.settings import REGISTRY
from tribos.eval.ablation import worker
from tribos.eval.ablation.config import (
    CORE,
    FRAMEWORKS,
    LAYER_PHASES,
    LAYERS,
    SKILL_USER,
    STAGE_LAYERS,
    LayerToggleConfig,
    ModelTier,
    RunManifest,
    design,
    difference,
    layers_that_ran,
)
from tribos.eval.ablation.metering import Meter, meter_openai
from tribos.eval.ablation.runner import Limits, copy_skills
from tribos.evolve.benchmark import isolated_env
from tribos.evolve.offline import MODEL_NAME
from tribos.memory.procedural.models import Provenance, SkillDraft, user_scope
from tribos.memory.procedural.store import DB_NAME, SkillStore, get_skill_store
from tribos.tools import registry as registry_module
from tribos.writer.editor import EDITOR_SYSTEM_PROMPT

# -- names, designs and what differs -----------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "name", ["core", "core+gaps", "core+counter_evidence+nli", "core@debate", "core+nli@supervisor", "core@react"]
)
def test_a_name_and_its_configuration_are_the_same_thing(name):
    assert LayerToggleConfig.parse(name).name == name


def test_full_leaves_out_what_needs_a_skill_store():
    full = LayerToggleConfig.parse("full")
    assert set(LAYERS) - set(full.enabled_layers) == {"procedural_memory"}
    assert difference(full, LayerToggleConfig.parse("full-nli")) == ["nli"]


@pytest.mark.parametrize(
    "name", ["", "gaps", "core+memory", "core+gaps+gaps", "core@swarm", "fuller", "full-verify", "core@react+gaps"]
)
def test_an_unknown_configuration_is_refused(name):
    with pytest.raises(ValueError):
        LayerToggleConfig.parse(name)


@pytest.mark.parametrize("layer", LAYER_PHASES)
def test_agent_phases_cannot_be_combined_with_the_classic_pipeline(layer):
    with pytest.raises(ValueError, match="would change nothing"):
        LayerToggleConfig.parse(f"core+{layer}@react")


def test_the_classic_pipeline_has_the_stage_layers():
    name = "+".join(("core", *STAGE_LAYERS)) + "@react"
    assert LayerToggleConfig.parse(name).name == name


@pytest.mark.parametrize("change", [{"verify": False}, {"memory_mode": "ON"}])
def test_verification_and_memory_are_not_switches(change):
    with pytest.raises(ValueError):
        LayerToggleConfig.model_validate(change)


def test_a_design_always_holds_the_baseline_and_changes_one_thing_at_a_time():
    for config in design(["layers", "modes"])[1:]:
        assert len(difference(CORE, config)) == 1
    full, *less = design(["leave-one-out"])[1:]
    assert [difference(full, c) for c in less] == [[k] for k in LAYERS if k != "procedural_memory"]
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

PROMPT, COMPLETION = 100, 10  # the usage the stand-in provider reports for every call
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


class StagedLLM(ScriptedLLM):
    """A scripted model that also tells apart the stages whose prompts carry no phase marker."""

    OPENINGS = {
        "planner": query_planner._PLANNER_SYSTEM,
        "codeact": codeact.SYSTEM,
        "llm_copy_edit": EDITOR_SYSTEM_PROMPT,
    }

    def respond(self, system: str, user: str) -> str:
        for stage, prompt in self.OPENINGS.items():
            if system.startswith(prompt[:60]):
                self.calls.append((stage, system, user))
                return str(self.responses.get(stage, "{}"))
        return super().respond(system, user)


def provider(llm: ScriptedLLM) -> Callable[..., Any]:
    """The scripted model behind the real OpenAI client: each reply passes the SDK, where the meter counts."""

    def handle(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        messages = body["messages"]
        text = llm.respond(str(messages[0]["content"]), str(messages[-1]["content"]))
        head = {"id": "1", "created": 1, "model": "m"}
        used = {"prompt_tokens": PROMPT, "completion_tokens": COMPLETION, "total_tokens": PROMPT + COMPLETION}
        if not body.get("stream"):
            choice = {"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": text}}
            return httpx.Response(200, json={**head, "object": "chat.completion", "choices": [choice], "usage": used})
        assert body["stream_options"]["include_usage"]
        delta = {"index": 0, "delta": {"role": "assistant", "content": text}, "finish_reason": "stop"}
        frames = [{"choices": [delta]}, {"choices": [], "usage": used}]
        lines = [f"data: {json.dumps({**head, 'object': 'chat.completion.chunk', **f})}\n\n" for f in frames]
        return httpx.Response(
            200, headers={"content-type": "text/event-stream"}, text="".join(lines) + "data: [DONE]\n\n"
        )

    def build(**kwargs: Any) -> Any:
        return ChatOpenAI(
            model="m",
            api_key="not-a-key",
            base_url="http://provider.invalid/v1",
            max_retries=0,
            max_tokens=kwargs.get("max_tokens"),
            http_async_client=httpx.AsyncClient(transport=httpx.MockTransport(handle)),
        )

    return build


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
        draft: str = DRAFT,
        replies: dict[str, Any] | None = None,
        sdk: list[Callable[[], None]] | None = None,
        live: bool = True,
        counted: bool = True,
        meter: Meter | None = None,
    ) -> tuple[dict[str, Any], ScriptedLLM, Meter]:
        restore_phases(registered)
        registry, _calls = build_recording_registry(tools)
        llm = StagedLLM(
            {
                "gaps": json.dumps(
                    {"sub_questions": [{"id": "q0", "status": "missing"}], "queries": ["free molecular flow"]}
                ),
                **(replies or {}),
            },
            draft,
        )
        monkeypatch.setattr(orchestrator_module, "get_tool_registry", lambda: registry)
        # A "live" run asks this factory for its model; a rehearsal has to replace the factory itself.
        factory = provider(llm) if sdk is not None else (lambda **_: llm)
        monkeypatch.setattr(orchestrator_module, "get_llm", factory if live else None)
        if sdk is None:
            monkeypatch.setattr(worker, "meter_openai", lambda _meter: None)
            monkeypatch.setattr(worker, "countable", lambda _model: counted)
        else:
            monkeypatch.setattr(worker, "meter_openai", lambda meter: sdk.append(meter_openai(meter)))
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
    worked, touched = layers_that_ran(artifacts)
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


# What each of the other layers needs to have something to do: a question, and a draft or replies of the model.
FALSE_SUM = (
    "## Result\n\nThe sum is $1 + 2 + 3 + 4 = 11$, so the answer is $\\boxed{11}$.\n\n## Derivation\n\n"
    "Adding the terms one after the other gives $1 + 2 = 3$ and $3 + 3 = 6$."
)
CELL = "```python\nprint(sum(k * k for k in range(1, 11)))\n```"
OCCASIONS: dict[str, dict[str, Any]] = {
    "math_agent": {"question": "Solve x^2 - 5*x + 6 = 0 for x."},
    "chem_agent": {
        "question": "Treating cyclohexanone with sodium borohydride in methanol gives which product?",
        "replies": {"chem_agent": json.dumps({"answer": "cyclohexanol", "steps": [], "target_smiles": "OC1CCCCC1"})},
    },
    "codeact": {
        "question": "Compute numerically the sum of k^2 for k from 1 to 10 and explore how it grows. Use Python.",
        "replies": {"codeact": CELL},
    },
    "best_of_n": {"question": "Why is the sum of the first four natural numbers 10?", "draft": FALSE_SUM},
    "exact_facts": {"question": "Solve y'' + 4y = 0 with y(0) = 1 and y'(0) = 0, and give y at x = 1."},
    "llm_copy_edit": {
        "question": QUESTION,
        "draft": DRAFT + "\n\nThe value is x = 0.123456789012345678 per tool_results of claim_id c1.",
    },
    "revision": {"question": QUESTION, "draft": DRAFT.replace("0000.00001", "9999.99999")},
}


@pytest.mark.parametrize("layer", OCCASIONS)
def test_the_same_question_shows_the_layer_only_when_it_is_on(pipeline, layer):
    """On: the layer is in the record of the run. Off, with everything else the same: no trace of it."""
    occasion = OCCASIONS[layer]
    on, _, _ = pipeline(LayerToggleConfig.of([layer]), **occasion)
    off, _, _ = pipeline(CORE, **occasion)
    assert _ran(on) == ({layer}, {layer})
    assert _ran(off) == (set(), set())


@pytest.mark.parametrize(
    ("occasion", "stages"),
    [
        (OCCASIONS["llm_copy_edit"], {"planner", "gaps", "nli", "synthesis", "llm_copy_edit"}),
        (OCCASIONS["revision"], {"planner", "synthesis", "correction"}),
        (OCCASIONS["codeact"], {"codeact", "synthesis"}),
        (OCCASIONS["chem_agent"], {"chem_agent", "synthesis"}),
        (OCCASIONS["best_of_n"], {"synthesis"}),
    ],
    ids=["literature", "revision", "codeact", "chemistry", "best_of_n"],
)
def test_every_call_of_every_stage_is_in_the_totals(pipeline, occasion, stages):
    """The full configuration through the real OpenAI client: what the provider answered is what the meter reports,
    the search planner's call included, although the pipeline's own budget never sees that one."""
    undo: list[Callable[[], None]] = []
    try:
        _, llm, meter = pipeline(LayerToggleConfig.parse("full"), sdk=undo, **occasion)
    finally:
        for u in undo:
            u()
    assert stages <= set(llm.phases())
    if occasion is OCCASIONS["best_of_n"]:
        assert llm.phases().count("synthesis") > 1  # the first draft and its revision or alternatives
    n = len(llm.calls)
    assert (meter.calls, meter.prompt_tokens, meter.completion_tokens) == (n, n * PROMPT, n * COMPLETION)
    assert not meter.held and not meter.estimated_calls and not meter.refused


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
    config = LayerToggleConfig.of(["revision"], mode="react")
    draft = OCCASIONS["revision"]["draft"]  # its revision is the second call
    _, llm, meter = pipeline(config, draft=draft, live=False, meter=Meter(100_000, max_calls=1, max_tools=0))
    assert len(llm.calls) == meter.calls and meter.refused


def test_a_model_that_cannot_be_counted_is_never_called(pipeline):
    """Another SDK would spend tokens past the caps. main() turns this mark into the end of the experiment."""
    meter = Meter(100_000, 10, 10)
    try:
        _, llm, _ = pipeline(CORE, counted=False, meter=meter)
        assert not llm.calls
    except worker.BrokenToggle:
        pass
    assert meter.uncounted == "StagedLLM"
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
    def record(*phases: str, **artifacts: Any) -> dict[str, Any]:
        return {"agent_run": {"phases": [{"phase": p} for p in phases]}, **artifacts}

    assert layers_that_ran(record("decompose", "nli_setup")) == ([], ["nli"])  # touched, though it did not work
    three = ["counter_evidence", "gaps", "procedural_memory"]
    assert layers_that_ran(record("counter_evidence", "gaps", procedural_memory={"recalled": ["s"]})) == (three, three)
    # A stage layer signs for itself; the classic pipeline has no agent_run at all.
    assert layers_that_ran({"pipeline_layers": {"revision": "worked", "codeact": "entered"}}) == (
        ["revision"],
        ["codeact", "revision"],
    )
    assert layers_that_ran(record("best_of_n")) == ([], ["best_of_n"])  # a timed stage ran, whatever it signed
    assert {*LAYER_PHASES, *STAGE_LAYERS} == set(LAYERS) and not set(LAYER_PHASES) & set(STAGE_LAYERS)
