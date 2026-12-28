"""A model that is still thinking when the time to write runs short is stopped and asked for the answer at once."""

from __future__ import annotations

import asyncio
import time
from typing import Any

import pytest

from tests.agentic_fakes import collect_events, make_agentic_orchestrator
from tribos.agentic import config as agent_config
from tribos.agents import authoritative_orchestrator as orch_module
from tribos.agents.orchestration import draft

ANSWER = "A small base current controls a larger collector current, so the transistor amplifies."


def run_drafts(monkeypatch, tmp_path, first, *, run_seconds: float, reserve: float) -> tuple[Any, list[str], list[dict]]:
    """A run whose first draft call is `first(on_reasoning, on_text)`; every later one answers. The efforts asked for."""
    orch, _calls, _llm = make_agentic_orchestrator(monkeypatch, tmp_path)
    monkeypatch.setenv("TRIBOS_AGENT_MAX_SECONDS", str(run_seconds))
    monkeypatch.setattr(draft, "WRITING_RESERVE_S", reserve)
    monkeypatch.setattr(draft, "WRITING_RESERVE_SHARE", 1.0)
    real, plain_llm = orch_module.astream_with_reasoning, orch_module.get_llm
    asked, efforts = [""], []

    def get_llm(*args, **kwargs):
        asked[0] = str(kwargs.get("reasoning_effort") or "")
        return plain_llm(*args, **kwargs)

    async def fake(llm, messages, on_reasoning=None, on_text=None, total_timeout=None, on_finish=None, on_usage=None):
        if "[phase:" in str(getattr(messages[0], "content", ""))[:40]:
            return await real(llm, messages, on_reasoning=on_reasoning, on_text=on_text, on_finish=on_finish)
        efforts.append(asked[0])
        if len(efforts) == 1:
            return await first(on_reasoning, on_text)
        await on_text(ANSWER)
        return ANSWER, ""

    monkeypatch.setattr(orch_module, "get_llm", get_llm)
    monkeypatch.setattr(orch_module, "astream_with_reasoning", fake)
    res, events = asyncio.run(collect_events(orch, query="Explain how a transistor works", thread_id="t-think",
                                             framework=agent_config.AGENTIC))
    return res, efforts, events


def test_endless_thinking_is_stopped_in_time_to_write(monkeypatch, tmp_path):
    async def thinks(on_reasoning, on_text):
        await on_reasoning("Is it 125 or 126? ")
        await asyncio.sleep(300)

    # The reserve is all but the whole budget, so the limit is reached at once.
    res, efforts, events = run_drafts(monkeypatch, tmp_path, thinks, run_seconds=120, reserve=1000)
    assert efforts[0] not in ("low", "minimal") and efforts[1] == "minimal"
    assert "amplifies" in res.response and "Run Incomplete" not in res.response and "Run Failed" not in res.response
    assert any("time for thinking is used up" in str(e) for e in events)


def test_an_answer_that_has_started_is_not_stopped(monkeypatch, tmp_path):
    async def writes(on_reasoning, on_text):
        await on_text(ANSWER[:20])
        await asyncio.sleep(0.3)
        await on_text(ANSWER[20:])
        return ANSWER, ""

    async def started(call, limit_s, writing):
        return await draft_limited(call, 0.1, writing)

    draft_limited = draft.thinking_limited
    monkeypatch.setattr(draft, "thinking_limited", started)
    res, efforts, _events = run_drafts(monkeypatch, tmp_path, writes, run_seconds=120, reserve=1)
    assert len(efforts) == 1 and "amplifies" in res.response


@pytest.mark.parametrize("writing", [False, True])
def test_only_a_call_without_text_is_stopped(writing):
    async def call():
        await asyncio.sleep(0.3)
        return "answer", "thoughts"

    t0 = time.perf_counter()
    result = asyncio.run(draft.thinking_limited(call(), 0.05, lambda: writing))
    assert result == (("answer", "thoughts") if writing else None)
    assert writing or time.perf_counter() - t0 < 0.28


def test_an_error_of_the_call_is_passed_on():
    async def call():
        raise ConnectionError("down")

    with pytest.raises(ConnectionError):
        asyncio.run(draft.thinking_limited(call(), 5, lambda: False))
