"""Best-of-N drafts are paid from the run budget before they start: calls and tokens."""

from __future__ import annotations

import asyncio
from types import SimpleNamespace

import pytest

from tribos.agentic.budget import RunBudget
from tribos.agents.orchestration import best_of_n as bon
from tribos.agents.orchestration import llm_call

GOOD = r"Since $2 + 2 = 4$ and $3 \cdot 3 = 9$, the claim holds."
ONE_FALSE = "Since $2 + 2 = 5$, the claim holds."
MANY_FALSE = "Since $2 + 2 = 5$, $3 + 3 = 7$ and $4 + 4 = 9$, the claim holds."


class _Model:
    """Records the budget at the moment each call starts."""

    def __init__(self, budget, reply=GOOD, usage=None):
        self.budget, self.reply, self.usage = budget, reply, usage
        self.caps: list[int | None] = []
        self.charged: list[tuple[int, int]] = []

    def get_llm(self, **kwargs):
        self.caps.append(kwargs.get("max_tokens"))
        return self

    def _edit_llm_kwargs(self, _model):
        return {"max_tokens": 99_999}

    async def ainvoke(self, _messages):
        if self.budget is not None:
            self.charged.append((self.budget.llm_calls, self.budget.tokens))
        await asyncio.sleep(0)
        if isinstance(self.reply, Exception):
            raise self.reply
        return SimpleNamespace(content=self.reply, usage_metadata=self.usage)


def _best_of_n(monkeypatch, draft, budget, effort="medium", **model):
    async def nothing(*args, **kwargs):
        return None

    fake = _Model(budget, **model)
    monkeypatch.setattr(llm_call, "orchestrator_module", lambda: fake)
    run = SimpleNamespace(candidate_response=draft, llm_ok=True, synthesis_prompt="p" * 400, system_prompt="s" * 400,
                          synthesis_model="m", model_name="m", api_key=None, tool_results={}, clean_query="2+2?",
                          resolved_query="", query="", agent_options={"effort_level": effort},
                          agent_state=SimpleNamespace(budget=budget), execution_artifacts={}, streamed_draft="",
                          send=nothing, emit=nothing)
    asyncio.run(bon.best_of_n(run))
    return run, fake


def test_parallel_drafts_are_charged_before_any_of_them_runs(monkeypatch):
    budget = RunBudget(max_tokens=100_000)
    run, model = _best_of_n(monkeypatch, MANY_FALSE, budget)
    assert run.candidate_response == GOOD and len(model.charged) == 2
    assert all(calls == 2 and tokens >= sum(model.caps) for calls, tokens in model.charged)
    assert budget.llm_calls == 2 and budget.by_phase["best_of_n"]["llm_calls"] == 2
    # Settled to what they used: two prompts of 800 characters and two short replies.
    assert budget.reserved_open == 0 and 400 <= budget.tokens < 1_000


def test_the_revision_is_charged_too_and_the_providers_count_wins(monkeypatch):
    budget = RunBudget(max_tokens=100_000)
    run, model = _best_of_n(monkeypatch, ONE_FALSE, budget, usage={"input_tokens": 700, "output_tokens": 50})
    assert run.execution_artifacts["best_of_n"]["mode"] == "revised"
    assert budget.llm_calls == 1 and budget.tokens == 750 and budget.reserved_open == 0
    assert model.caps == [8192]


def test_fewer_drafts_are_written_when_fewer_fit(monkeypatch):
    budget = RunBudget(max_tokens=2_400)  # a draft needs about 200 tokens in and at least 512 out
    _, model = _best_of_n(monkeypatch, MANY_FALSE, budget, effort="ultra")
    assert len(model.charged) == 3 and all(cap >= 512 for cap in model.caps)
    assert max(tokens for _calls, tokens in model.charged) <= 2_400
    assert not budget.exhausted_reason and not budget.optional_exhausted_reason  # later stages may still work


@pytest.mark.parametrize("budget", [
    RunBudget(max_tokens=600),
    RunBudget(max_tokens=100_000, max_llm_calls=5, llm_calls=5),
    RunBudget(max_tokens=100_000, max_llm_calls=5, llm_calls=3, final_reserve_calls=2),
    RunBudget(max_tokens=100_000, final_reserve_tokens=99_500),
], ids=["tokens", "calls", "reserved calls", "reserved tokens"])
@pytest.mark.parametrize("draft", [ONE_FALSE, MANY_FALSE])
def test_no_room_keeps_the_first_draft_and_costs_nothing(monkeypatch, budget, draft):
    calls, tokens = budget.llm_calls, budget.tokens
    run, model = _best_of_n(monkeypatch, draft, budget)
    assert run.candidate_response == draft and model.charged == []
    assert (budget.llm_calls, budget.tokens) == (calls, tokens)


def test_a_failed_draft_gives_its_allocation_back(monkeypatch):
    budget = RunBudget(max_tokens=100_000)
    run, _ = _best_of_n(monkeypatch, MANY_FALSE, budget, reply=RuntimeError("provider down"))
    assert run.candidate_response == MANY_FALSE
    assert budget.llm_calls == 2 and budget.reserved_open == 0 and budget.tokens == 2 * 200  # the prompts were sent


def test_a_run_without_a_budget_still_drafts(monkeypatch):
    run, model = _best_of_n(monkeypatch, MANY_FALSE, None)
    assert run.candidate_response == GOOD and model.caps == [99_999, 99_999]
