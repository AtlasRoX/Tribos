"""The writer does not work out by hand what a tool already computed; it thinks when something is left to decide."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from tests.test_feat_always_simulated import _pipeline
from tribos.agents import authoritative_orchestrator as ao
from tribos.agents.orchestration.codeact_stage import CODEACT, nothing_left_to_work_out
from tribos.tools.registry import ToolResult


def _run(record, second_run=None, session=False):
    data = {"ok_cells": 1, "stopped": "final answer", "cells": [{"status": "ok", "stdout": "x = 77.3"}], "second_run": second_run}
    return SimpleNamespace(execution_artifacts={"engineering_loop": record} if record is not None else {}, agent_state=None,
                           tool_results={CODEACT: ToolResult(success=True, tool_name=CODEACT, data=data)} if session else {})


DONE = {"simulation": True, "answered": True, "flags": [], "stopped": "", "not_done": []}
OPEN = {"simulation": True, "answered": False}


@pytest.mark.parametrize("run, nothing_left", [
    (_run(DONE), True),
    (_run({**DONE, "simulation": False}), True),  # a design question that the calculators settled
    (_run({**DONE, "flags": ["a second run gave another value"]}), False),
    (_run({**DONE, "not_done": [{"part": "2"}]}), False),
    (_run({**DONE, "stopped": "the limit of 8 turns was reached"}), False),
    (_run(OPEN), True),  # nothing computed it: the answer gives no value
    (_run(OPEN, {"agrees": True}, session=True), True),
    (_run(OPEN, {"agrees": False}, session=True), False),
    (_run({"simulation": False, "answered": False}), False),
    (_run(None), False),
])
def test_when_the_writer_only_presents(run, nothing_left):
    assert nothing_left_to_work_out(run) is nothing_left


@pytest.mark.parametrize("effort, expected", [("medium", "low"), ("high", "high")])
def test_the_draft_of_a_computed_throw_does_not_think(monkeypatch, tmp_path, effort, expected):
    from tribos.agentic import config

    efforts: list[str] = []
    monkeypatch.setitem(config.EFFORT_PROFILES["medium"], "reasoning_effort", effort)

    class Orchestrator:
        """Notes the effort of the streamed draft, which is the call that reasons."""

        def __getattr__(self, name):
            return getattr(ao, name)

        @staticmethod
        def get_llm(*args, **kw):
            if kw.get("streaming") and "reasoning_effort" in kw:
                efforts.append(kw["reasoning_effort"])
            return ao.get_llm(*args, **kw)

    monkeypatch.setattr("tribos.agents.orchestration.draft.orchestrator_module", Orchestrator)
    res, _prompts, _llm = _pipeline(monkeypatch, tmp_path, python=True)
    assert efforts[0] == expected and "77.29" in res.response
