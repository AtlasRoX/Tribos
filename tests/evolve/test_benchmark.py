"""The benchmark: a clean suite, isolated and pinned rollouts, and grading that cannot be flattered."""

from __future__ import annotations

import asyncio
import json
import math
import shutil
from pathlib import Path
from typing import Any

import pytest

from tribos.evolve import benchmark as b
from tribos.evolve import worker
from tribos.evolve.offline import NO_RESULT, OfflineModel
from tribos.evolve.trace_store import SPLITS

SPEC = b.RunSpec(model="offline-stand-in", offline=True)


def make_task(task_id: str = "t1", split: str = "train", *, lean: bool = False, query: str = "What is 6 times 7?",
              **answer: Any) -> b.BenchTask:
    case: dict[str, Any] = {"id": task_id, "suite": "x", "query": query}
    if not lean:
        case["answer"] = {"numeric_answer": 42.0, "verified": True, **answer}
    return b.BenchTask.model_validate({"id": task_id, "split": split, "engine": "formal" if lean else "symbolic",
                                       "case": case, "lean_required": lean})


def payload(answer: str = "\\boxed{42}", status: str = "verified", *, defects: list[dict[str, str]] | None = None,
            tokens: int | None = 1000, lean: str | None = None) -> dict[str, Any]:
    artifacts: dict[str, Any] = {"agent_run": {"budget": {"used": {"tokens_estimated": tokens, "llm_calls": 2}}}}
    if lean:
        artifacts["formal_proof"] = {"status": lean}
    return {"response": answer, "framework_used": "agentic-plan-execute", "execution_artifacts": artifacts,
            "verification_report": {"passed": status != "failed", "status": status, "defects": defects or []}}


def outcome(raw_payload: dict[str, Any], task: b.BenchTask | None = None) -> str:
    return b.grade(task or make_task(), b.RawRollout(task_id="t1", payload=raw_payload, wall_s=1.0)).outcome


# -- the seed suite --------------------------------------------------------------------------------------------------------

def test_the_seed_suite_has_ten_tasks_per_split_over_all_engines() -> None:
    suite = b.load_suite()
    assert [len(suite.split(s)) for s in SPLITS] == [10, 10, 10]
    for split in SPLITS:
        assert {t.engine for t in suite.split(split)} == {"calculator", "symbolic", "simulation", "formal"}
    assert all(t.case.enable_web_search is False for t in suite.tasks)


def test_the_offline_script_never_contains_the_expected_answer() -> None:
    for t in b.load_suite().tasks:
        script = t.offline.model_dump_json()
        a = t.case.answer
        if a is not None and a.numeric_answer is not None and not float(a.numeric_answer).is_integer():
            assert f"{a.numeric_answer:.4g}" not in script, t.id
        if a is not None and a.symbolic_answer:
            assert a.symbolic_answer not in script, t.id


def write_suite(folder: Path, rows: dict[str, list[dict[str, Any]]]) -> Path:
    for split in SPLITS:
        (folder / f"{split}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows[split]), encoding="utf-8")
    return folder


def test_a_question_in_two_splits_is_refused(tmp_path: Path) -> None:
    def row(i: str, split: str, q: str) -> dict[str, Any]:
        return make_task(i, split, query=q).model_dump(mode="json")

    ok = {"train": [row("a", "train", "One?")], "regression": [row("b", "regression", "Two?")],
          "held_out": [row("c", "held_out", "Three?")]}
    first = b.load_suite(write_suite(tmp_path, ok))
    assert len(first.tasks) == 3
    leaked = {**ok, "held_out": [row("c", "held_out", "  ONE ?")]}
    with pytest.raises(ValueError, match="duplicate"):
        b.load_suite(write_suite(tmp_path, leaked))
    with pytest.raises(ValueError, match="says split"):
        b.load_suite(write_suite(tmp_path, {**ok, "train": ok["regression"]}))
    changed = {**ok, "held_out": [row("c", "held_out", "Four?")]}
    assert b.load_suite(write_suite(tmp_path, changed)).fingerprint != first.fingerprint


@pytest.mark.parametrize("extra", [{"setup": ["earlier turn"]}, {"project_id": "p"}, {"dataset_ids": ["d"]},
                                   {"agent_options": {"budget": {"max_tokens": 9}}}])
def test_tasks_that_need_memory_or_their_own_budget_are_refused(extra: dict[str, Any]) -> None:
    row = make_task().model_dump(mode="json")
    row["case"].update(extra)
    with pytest.raises(ValueError):
        b.BenchTask.model_validate(row)


def test_a_task_without_ground_truth_is_refused() -> None:
    row = make_task().model_dump(mode="json")
    row["case"]["answer"] = {"must_mention": ["x"]}
    with pytest.raises(ValueError, match="no ground truth"):
        b.BenchTask.model_validate(row)


# -- isolation and pinning -------------------------------------------------------------------------------------------------

BASE_ENV = {
    "PATH": "/bin", "TRIBOS_CONTEXT_GATE_CHARS": "99", "TRIBOS_MEMORY_DIR": "/home/me/memory", "TRIBOS_LEAN_PATH": "/lean",
    "TRIBOS_AGENT_MAX_REPLANS": "3", "META_API_KEY": "k1", "GITHUB_TOKEN": "gh", "DB_PASSWORD": "pw", "PYTHONPATH": "/evil",
    "TRIBOS_ALLOWED_MODELS": "m", "GIT_DIR": "/x", "TRIBOS_MEM0_ENABLED": "1", "TRIBOS_PROJECTS_DIR": "/p",
}


def test_the_environment_switches_every_memory_off(tmp_path: Path) -> None:
    env = b.isolated_env(b.RunSpec(model="m"), tmp_path / "state", tmp_path / "ws", BASE_ENV)
    assert env["TRIBOS_MEM0_ENABLED"] == "0" and env["TRIBOS_ROUTER_LEARNING"] == "off" and env["TRIBOS_TOOL_CACHE"] == "off"
    for name in ("TRIBOS_DATA_DIR", "TRIBOS_RUNS_DIR", "TRIBOS_MEM0_DIR", "TRIBOS_LEMMA_LIBRARY", "TRIBOS_ROUTER_DIR",
                 "TRIBOS_TOOL_CACHE_DIR"):
        assert Path(env[name]).is_relative_to(tmp_path / "state"), name
    for name in ("TRIBOS_MEMORY_DIR", "TRIBOS_PROJECTS_DIR", "TRIBOS_CONTEXT_GATE_CHARS", "TRIBOS_AGENT_MAX_REPLANS",
                 "GITHUB_TOKEN", "DB_PASSWORD", "GIT_DIR"):
        assert name not in env, name
    assert env["PYTHONPATH"] == str(tmp_path / "ws") and env["TRIBOS_LEAN_PATH"] == "/lean" and env["META_API_KEY"] == "k1"
    assert "META_API_KEY" not in b.isolated_env(SPEC, tmp_path, tmp_path, BASE_ENV)


def test_every_memory_switch_is_a_registered_setting(tmp_path: Path) -> None:
    """A renamed setting would silently turn the isolation off."""
    from tribos.config.settings import REGISTRY

    known = set(REGISTRY)
    env = b.isolated_env(SPEC, tmp_path, tmp_path, {})
    assert {k for k in env if k.startswith("TRIBOS_")} <= known


def test_the_worker_is_not_told_the_answer_or_the_split() -> None:
    for t in b.load_suite().tasks:
        request = json.dumps(b.worker_request(SPEC, t, Path("s")))
        assert '"split"' not in request and "numeric_answer" not in request and '"reference"' not in request
        assert "symbolic_answer" not in request


def test_the_spec_fingerprint_covers_every_pinned_value() -> None:
    base = b.RunSpec(model="m").fingerprint()
    for change in ({"model": "n"}, {"reasoning_effort": "high"}, {"temperature": 0.5}, {"seed": 1}, {"max_tokens": 20_000},
                   {"max_llm_calls": 10}, {"max_tool_calls": 5}, {"max_seconds": 60}, {"concurrency": 1}, {"offline": True}):
        assert b.RunSpec(**{"model": "m", **change}).fingerprint() != base, change


def test_the_worker_pins_the_model_and_runs_without_memory(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: dict[str, Any] = {}

    class Registry:
        async def execute(self, tool: str, **_: Any) -> Any:
            return type("R", (), {"success": True, "error": None, "data": {"v": 1}})()

    class Orchestrator:
        registry = Registry()

        async def execute_inquiry(self, query: str, **kwargs: Any) -> Any:
            seen.update(kwargs, query=query)
            await self.registry.execute("axiom_solve", equations="x=1")
            seen["llm"] = module.get_llm(model_name="something-else", temperature=0.9, streaming=True)
            return type("Res", (), {"to_dict": lambda _s: {"response": "ok"}})()

    from tribos.agents import authoritative_orchestrator as module

    monkeypatch.setattr(module, "AuthoritativeOrchestrator", Orchestrator)
    monkeypatch.setattr(module, "get_llm", lambda **kw: kw)
    spec = b.RunSpec(model="pinned", temperature=0.2, max_tokens=50_000)
    reply = asyncio.run(worker.rollout(b.worker_request(spec, make_task(), Path("s"))))
    assert seen["persist_memory"] is False and seen["recall_memory"] is False
    assert seen["project_id"] is None and seen["dataset_ids"] is None and seen["enable_web_search"] is False
    assert seen["agent_options"]["budget"] == spec.budget() and seen["agent_options"]["effort_level"] == "medium"
    assert seen["llm"]["model_name"] == "pinned" and seen["llm"]["temperature"] == 0.2 and seen["llm"]["streaming"] is True
    assert reply["tool_io"][0]["output"] == {"v": 1} and reply["tool_io"][0]["arguments"] == {"equations": "x=1"}


def test_the_worker_refuses_code_from_another_folder(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys) -> None:
    request = tmp_path / "r.json"
    request.write_text("{}", encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    assert worker.main([str(request), str(tmp_path / "out.json")]) == 3
    assert "not from the workspace" in capsys.readouterr().err


# -- grading ----------------------------------------------------------------------------------------------------------------

def test_a_correct_and_checked_answer_is_the_only_pass() -> None:
    assert outcome(payload()) == "verified"
    assert outcome(payload(status="checked")) == "partial"
    assert outcome(payload(status="not_evaluated")) == "not_evaluated"
    assert outcome(payload("\\boxed{41}")) == "failed"
    assert outcome(payload(status="failed")) == "failed"
    assert outcome(payload("")) == "failed"
    assert outcome({**payload(), "verification_report": None}) != "verified"


def test_a_critical_defect_fails_a_correct_answer() -> None:
    res = b.grade(make_task(), b.RawRollout(task_id="t1", payload=payload(
        defects=[{"severity": "CRITICAL", "category": "CITATION", "description": "invented"}])))
    assert (res.outcome, res.critical_defects) == ("failed", 1)
    assert res.defects == ["[CRITICAL] CITATION: invented"]


def test_an_unknown_verifier_status_is_not_a_pass() -> None:
    assert outcome(payload(status="excellent")) == "partial"


def test_a_formal_task_needs_the_lean_kernel() -> None:
    task = make_task(lean=True)
    assert outcome(payload("done", "not_evaluated", lean="verified"), task) == "verified"
    assert outcome(payload("done", "failed", lean="verified"), task) == "failed"
    assert outcome(payload("proved!", "verified", lean="failed"), task) == "failed"
    for absent in ("unavailable", "disabled", None):
        assert outcome(payload("proved!", "verified", lean=absent), task) == "not_evaluated"


def test_the_stored_run_refuses_memory() -> None:
    with pytest.raises(RuntimeError, match="memory"):
        asyncio.run(b._StoredRun({}).execute_inquiry("q"))


def test_metrics_keep_unevaluated_tasks_in_the_denominator() -> None:
    def res(outcome_: str, tokens: int | None = 100, crit: int = 0) -> b.TaskResult:
        return b.TaskResult(task_id="t", engine="symbolic", outcome=outcome_, truth=True, verifier_status="x",  # type: ignore[arg-type]
                            tokens=tokens, wall_s=2.0, critical_defects=crit)

    m = b.Metrics.of([res("verified"), res("not_evaluated"), res("failed", 300, 2), res("partial")])
    assert (m.verified_pass_rate, m.not_evaluated_rate, m.critical_defect_rate, m.critical_defects) == (0.25, 0.25, 0.25, 2)
    assert m.objectives() == (0.25, -0.25, -100.0, -2.0)
    unknown = b.Metrics.of([res("verified"), res("verified", None)])
    assert unknown.median_tokens is None and unknown.objectives()[2] == -math.inf
    with pytest.raises(ValueError):
        b.Metrics.of([])


def test_a_split_is_run_graded_and_traced() -> None:
    suite = b.Suite(tasks=[make_task("a"), make_task("c", query="Other?"), make_task("r", "regression")], fingerprint="f")

    def runner(_ws: Path, _spec: b.RunSpec, tasks: Any) -> list[b.RawRollout]:
        assert [t.id for t in tasks] == ["a", "c"]
        return [b.RawRollout(task_id="a", payload=payload(), wall_s=1.0)]  # "c" is missing

    card, traces = b.evaluate_split("cand", "train", suite, SPEC, Path("."), runner)
    assert [r.outcome for r in card.results] == ["verified", "failed"]
    assert card.results[0].tokens == 1000 and "returned nothing" in card.results[1].reasons[0]
    assert set(traces) == {"a", "c"}
    assert not card.comparable(card.model_copy(update={"spec_fingerprint": "other"}))


# -- the offline stand-in ----------------------------------------------------------------------------------------------------

def test_the_stand_in_reports_only_what_the_evidence_holds() -> None:
    model = OfflineModel({"report": [{"label": "stress", "field": "hoop", "unit": "Pa"}, {"label": "x", "field": "x", "at": 3.0}]})
    assert model.respond("system", "<evidence></evidence>") == NO_RESULT
    evidence = ('<result name="hoop_stress" label="Hoop" value="1.5e6" unit="Pa"/><final_state at_time="6.0">{"x": 9}</final_state>'
                '<trajectory_samples columns="t, x" shown="3">[[0.0, 4.0], [3.0, 0.5], [6.0, 9]]</trajectory_samples>')
    assert model.respond("system", evidence) == "The stress is 1.5e6 Pa.\n\nThe x is 0.5.\n\n\\boxed{0.5}"
    assert model.respond("[phase:confidence] x", "") == "{}"
    assert model.respond("edit", "<draft>\nkeep &lt; this\n</draft>") == "keep < this"
    after = "<tool_status></tool_status>" + evidence
    assert model.respond("system", after) == NO_RESULT


def test_an_invalidated_result_is_not_reported() -> None:
    text = "<math_answer>x = 1</math_answer><math_invalidated>out of domain</math_invalidated>"
    assert OfflineModel({}).respond("s", text) == NO_RESULT


def test_one_real_offline_rollout_through_the_whole_pipeline() -> None:
    """The real router, mathematics agent and verifier in a separate process, with no network and no model."""
    repo = Path(__file__).resolve().parents[2]
    task = next(t for t in b.load_suite().tasks if t.id == "task_004")
    before = set((repo / "data").glob("*"))
    [raw] = b.subprocess_runner(repo, SPEC, [task])
    assert raw.error is None, raw.error
    result = b.grade(task, raw)
    assert (result.outcome, result.verifier_status) == ("verified", "verified")
    assert result.tokens and any(c["tool_name"] == "axiom_calculus" for c in raw.tool_io)
    assert set((repo / "data").glob("*")) == before


def test_a_worker_that_dies_is_a_failed_task(tmp_path: Path) -> None:
    (tmp_path / "tribos" / "evolve").mkdir(parents=True)
    for name in ("tribos/__init__.py", "tribos/evolve/__init__.py"):
        (tmp_path / name).write_text("", encoding="utf-8")
    (tmp_path / "tribos/evolve/worker.py").write_text("raise SystemExit('broken candidate')", encoding="utf-8")
    [raw] = b.subprocess_runner(tmp_path, SPEC, [make_task()])
    assert "broken candidate" in (raw.error or "")
    assert b.grade(make_task(), raw).outcome == "failed"
    shutil.rmtree(tmp_path / "tribos")
