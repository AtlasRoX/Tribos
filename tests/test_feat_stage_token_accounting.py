"""Every model call of the Python session, construct, plot and vote stages is admitted to the run budget before it is
made and settled to what it used."""

from __future__ import annotations

import asyncio
from types import SimpleNamespace
from typing import Any

import pytest

from tribos.agentic.budget import BudgetExhausted, RunBudget
from tribos.agents.orchestration import codeact_stage, construct_stage, llm_call, mc_vote, plot_stage

CHOICE = "Which is the largest?\n(A) 1\n(B) 2\n(C) 3\n(D) 0\n\nChoose the single correct option."


class Model:
    """Replies in order; every call reports 100 input and 20 output tokens."""

    def __init__(self, replies: list[Any], usage: dict[str, int] | None = None) -> None:
        self.replies, self.usage = replies, usage or {"input_tokens": 100, "output_tokens": 20}
        self.caps: list[Any] = []
        self.budget: RunBudget | None = None
        self.held: list[int] = []

    def get_llm(self, **kwargs: Any) -> Model:
        self.caps.append(kwargs.get("max_tokens"))
        return self

    async def ainvoke(self, _chat: Any) -> Any:
        if self.budget is not None:
            self.held.append(self.budget.reserved_open)
        reply = self.replies.pop(0) if len(self.replies) > 1 else self.replies[0]
        if isinstance(reply, Exception):
            raise reply
        return SimpleNamespace(content=reply, usage_metadata=self.usage)


def _run(monkeypatch: pytest.MonkeyPatch, model: Model, budget: RunBudget | None, **fields: Any) -> Any:
    async def quiet(*_a: Any, **_k: Any) -> None:
        return None

    fake = SimpleNamespace(get_llm=model.get_llm, _edit_llm_kwargs=lambda _name: {})
    monkeypatch.setattr(llm_call, "orchestrator_module", lambda: fake)
    model.budget = budget
    base: dict[str, Any] = dict(
        query="q", clean_query="q", resolved_query="q", agent_options={}, tool_results={}, execution_artifacts={},
        scope_notes=[], agent_state=SimpleNamespace(budget=budget) if budget is not None else None, emit=quiet,
        send=quiet, model_name="m", synthesis_model="m", api_key=None, system_prompt="s" * 400,
        synthesis_prompt="p" * 400, candidate_response="", streamed_draft="", llm_ok=True)
    return SimpleNamespace(**{**base, **fields})


def _budget(**limits: Any) -> RunBudget:
    return RunBudget(**{"max_tokens": 100_000, "max_llm_calls": 40, "final_reserve_tokens": 10_000,
                        "final_reserve_calls": 2, **limits})


def _assert_charged(budget: RunBudget, phase: str, calls: int) -> None:
    assert budget.by_phase[phase]["llm_calls"] == budget.llm_calls == calls
    assert budget.by_phase[phase]["tokens"] == budget.tokens == budget.tokens_provider == 120 * calls
    assert budget.reserved_open == 0 and budget.optional_exhausted_reason == ""


def test_a_call_is_held_at_its_cap_and_settled_to_its_usage(monkeypatch: pytest.MonkeyPatch) -> None:
    budget, model = _budget(), Model(["hello"])
    run = _run(monkeypatch, model, budget)
    assert asyncio.run(llm_call.ask(run, "sys", "hi", phase="codeact")) == "hello"
    assert model.caps == model.held == [8192]
    _assert_charged(budget, "codeact", 1)


def test_a_reply_without_usage_is_charged_from_its_length(monkeypatch: pytest.MonkeyPatch) -> None:
    budget, model = _budget(), Model(["r" * 400])
    model.usage = {}
    asyncio.run(llm_call.ask(_run(monkeypatch, model, budget), "s" * 200, "u" * 200, phase="plot"))
    assert budget.tokens == budget.tokens_from_estimates == 200 and budget.estimated_calls == 1


def test_a_failed_call_keeps_only_its_prompt(monkeypatch: pytest.MonkeyPatch) -> None:
    budget, model = _budget(), Model([RuntimeError("provider down")])
    with pytest.raises(RuntimeError):
        asyncio.run(llm_call.ask(_run(monkeypatch, model, budget), "s" * 200, "u" * 200, phase="plot"))
    assert (budget.llm_calls, budget.tokens, budget.reserved_open, budget.unreconciled_calls) == (1, 100, 0, 1)


def test_a_call_that_does_not_fit_is_not_made_and_stops_nothing_else(monkeypatch: pytest.MonkeyPatch) -> None:
    budget, model = _budget(max_tokens=12_000), Model(["never"])
    with pytest.raises(BudgetExhausted, match="codeact"):
        asyncio.run(llm_call.ask(_run(monkeypatch, model, budget), "s", "u" * 6000, phase="codeact"))
    assert model.caps == [] and budget.llm_calls == 0
    assert budget.optional_exhausted_reason == ""  # a shorter call of another stage still fits
    asyncio.run(llm_call.ask(_run(monkeypatch, model, budget), "s", "u", phase="plot"))
    assert budget.llm_calls == 1 and model.caps[0] < 2000  # capped to what is left before the final answer's reserve


def test_the_stages_leave_the_final_answers_calls_alone(monkeypatch: pytest.MonkeyPatch) -> None:
    run = _run(monkeypatch, Model(["x"]), _budget(max_llm_calls=8))
    assert llm_call.budget_admits(run, 6) and not llm_call.budget_admits(run, 7)
    assert llm_call.budget_admits(_run(monkeypatch, Model(["x"]), None), 99)


def _cells(monkeypatch: pytest.MonkeyPatch) -> None:
    from tribos.agentic import codeact
    from tribos.agentic.sandbox.session import PythonSession

    class Session(PythonSession):
        def run(self, code: str) -> Any:
            cell = SimpleNamespace(status="ok", stdout="4", error="", result=None, figures=[], notes=[],
                                   to_dict=lambda: {"status": "ok", "stdout": "4", "code": code})
            self.history.append(cell)
            return cell

    monkeypatch.setattr(codeact, "PythonSession", Session)
    monkeypatch.setattr(codeact_stage, "wants_codeact", lambda _run: True)
    monkeypatch.setenv("TRIBOS_CODEACT_MAX_STEPS", "4")


CELL = "Compute.\n```python\nprint(2 + 2)\n```"


def test_codeact_is_charged(monkeypatch: pytest.MonkeyPatch) -> None:
    _cells(monkeypatch)
    budget, model = _budget(), Model([CELL, CELL, "FINAL ANSWER: 4"])
    run = _run(monkeypatch, model, budget)
    asyncio.run(codeact_stage.run_codeact(run))
    assert run.execution_artifacts[codeact_stage.CODEACT]["final"] == "4"
    _assert_charged(budget, "codeact", 3)


def test_a_codeact_session_the_budget_stops_keeps_its_cells(monkeypatch: pytest.MonkeyPatch) -> None:
    _cells(monkeypatch)
    # Room for one call: the reported usage leaves too little for the second.
    budget, model = _budget(max_tokens=20_000), Model([CELL], {"input_tokens": 9_000, "output_tokens": 500})
    run = _run(monkeypatch, model, budget)
    asyncio.run(codeact_stage.run_codeact(run))
    data = run.execution_artifacts[codeact_stage.CODEACT]
    assert data["ok_cells"] == 1 and data["stopped"].startswith("run budget used")
    assert run.tool_results[codeact_stage.CODEACT].success and budget.llm_calls == 1


def _plot(monkeypatch: pytest.MonkeyPatch, reports: list[dict[str, Any]]) -> None:
    from tribos.agentic.sandbox import gateway

    monkeypatch.setattr(plot_stage, "wants_plot", lambda _run: True)
    monkeypatch.setattr(plot_stage, "_context", lambda _run: "")
    monkeypatch.setattr(gateway, "execute", lambda _code: reports.pop(0))


def test_plot_and_its_repair_are_charged(monkeypatch: pytest.MonkeyPatch) -> None:
    _plot(monkeypatch, [{"status": "error", "error": "NameError"},
                        {"status": "ok", "figures": [{"name": "f", "png_base64": "x"}], "stdout": "", "seconds": 1}])
    budget = _budget()
    run = _run(monkeypatch, Model(["```python\nimport matplotlib.pyplot as plt\nplt.plot([1])\n```"]), budget)
    asyncio.run(plot_stage.run_plot(run))
    assert run.execution_artifacts[plot_stage.ARTIFACT]["figures"]
    _assert_charged(budget, "plot", 2)


def _construct(monkeypatch: pytest.MonkeyPatch, candidates: int) -> None:
    from tribos.agentic import construct, sandbox

    monkeypatch.setattr(construct, "evaluate", lambda _p, _program: {"valid": True, "value": 17, "candidate": [0, 1, 4, 10, 12, 17]})
    monkeypatch.setattr(construct, "rescore", lambda _p, _c: {"valid": True, "value": 17})
    monkeypatch.setattr(sandbox, "sandbox_enabled", lambda: True)
    monkeypatch.setattr(sandbox, "execution_permitted_now", lambda: True)
    monkeypatch.setenv("TRIBOS_CONSTRUCT", "1")
    monkeypatch.setenv("TRIBOS_CONSTRUCT_GENERATIONS", str(candidates))


GOLOMB = "Golomb ruler with 6 marks"
PROGRAM = "```python\ndef construct():\n    return [1]\n```"


def test_construct_is_charged(monkeypatch: pytest.MonkeyPatch) -> None:
    _construct(monkeypatch, 4)
    budget = _budget()
    assert asyncio.run(construct_stage.run_construct(_run(monkeypatch, Model([PROGRAM]), budget), GOLOMB)) is not None
    _assert_charged(budget, "construct", 4)


def test_a_construct_search_the_budget_stops_reports_its_best(monkeypatch: pytest.MonkeyPatch) -> None:
    _construct(monkeypatch, 10)
    budget = _budget(max_tokens=60_000)
    model = Model([PROGRAM], {"input_tokens": 20_000, "output_tokens": 5_000})
    data = asyncio.run(construct_stage.run_construct(_run(monkeypatch, model, budget), GOLOMB))
    assert data is not None and budget.llm_calls == 2  # one generation of two programs, then no room


def _vote(monkeypatch: pytest.MonkeyPatch, votes: int, budget: RunBudget | None) -> tuple[Any, Model]:
    monkeypatch.setenv("TRIBOS_MC_VOTES", str(votes))
    model = Model(["(B) two\n\nAnswer: B"])
    run = _run(monkeypatch, model, budget, query=CHOICE, clean_query=CHOICE, candidate_response="(A) one\n\nAnswer: A")
    asyncio.run(mc_vote.mc_vote(run))
    return run, model


def test_the_vote_drafts_are_charged(monkeypatch: pytest.MonkeyPatch) -> None:
    budget = _budget()
    run, model = _vote(monkeypatch, 3, budget)
    assert run.execution_artifacts["mc_vote"]["chosen"] == "B"
    assert model.held[0] == 16_384  # both are held before the first reply: together they cannot overshoot
    _assert_charged(budget, "mc_vote", 2)


@pytest.mark.parametrize("limits", [{"max_llm_calls": 3}, {"max_tokens": 11_400}])
def test_a_vote_that_cannot_change_the_answer_is_not_paid_for(monkeypatch: pytest.MonkeyPatch, limits: dict[str, int]) -> None:
    budget = _budget(**limits)
    run, model = _vote(monkeypatch, 3, budget)
    assert model.caps == [] and budget.llm_calls == 0 and "mc_vote" not in run.execution_artifacts
    assert budget.optional_exhausted_reason == ""


def test_the_vote_works_without_a_budget(monkeypatch: pytest.MonkeyPatch) -> None:
    run, model = _vote(monkeypatch, 3, None)
    assert run.execution_artifacts["mc_vote"]["chosen"] == "B" and len(model.caps) == 2
