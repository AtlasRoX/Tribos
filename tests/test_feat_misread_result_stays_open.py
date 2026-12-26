"""The live plate run of 2026-12-26: the loop noticed that 0.02 is half of the 40 mm, a second program found 159.59 °C, and the
answer still presented 82.16 °C as final, under a false warning about its time step."""

from __future__ import annotations

import asyncio
from types import SimpleNamespace

import pytest

from tribos.agents.orchestration import second_solve
from tribos.agents.orchestration.codeact_stage import halved_lengths
from tribos.tools.registry import ToolResult
from tribos.verify.answer_match import boxed, unboxed
from tribos.verify.units_audit import audit_units
from tribos.verify.verifier import VerificationReport

PLATE = ("A large plate 40 mm thick on each side of its mid-plane is at 240 °C throughout. From t = 0 both faces are cooled by a fluid at "
         "35 °C with h = 450 W/(m²·K). The conductivity is 12 W/(m·K) and the thermal diffusivity 3.5×10^-6 m²/s. What is the temperature "
         "in °C at the mid-plane after 5 minutes?")
ANSWER = r"""The mid-plane temperature after 5 minutes is \(\boxed{82.16\ ^\circ\text{C}}\).

Model half the plate, \(L=0.02\ \text{m}\), with \(t=5\ \text{min}=300\ \text{s}\), solved with \(\Delta t=0.0571429\ \text{s}\):

\[ T(0,300\ \text{s})=82.16024\ ^\circ\text{C}\approx \boxed{82.16\ ^\circ\text{C}} . \]"""
HALVED = ["0.02, half of the 40 mm"]
AS_GIVEN = "L, h, k, a, Ti, Tf, t = 0.040, 450.0, 12.0, 3.5e-6, 240.0, 35.0, 300.0"
OTHER = "\\boxed{159.59291522735685 °C}"


def _finish(second, halved=HALVED, strict=False, session=False):
    rows = [{"quantity": "mid-plane temperature", "value": 82.16024, "unit": "°C", "from": "n1"}]
    tools = {"n1": ToolResult(success=True, tool_name="dynamis_solve_pde", data={"probes": [{"values": [240.0, 82.16024]}]}),
             "s": ToolResult(success=True, tool_name="engineering_loop", data={"confirmed_results": rows})}
    loop = {"simulation": True, "answered": True, "halved": halved}
    if session:
        cells = [{"code": "L = 0.02", "status": "ok", "stdout": "T = 82.16024"}]
        tools = {"codeact": ToolResult(success=True, tool_name="codeact", data={"cells": cells, "ok_cells": 1, "stopped": "final answer",
                                                                                "final": "82.16 °C", "halved": halved})}
        loop = {"simulation": True, "answered": False}
    sent: list[dict] = []

    async def emit(*_a, **_k):
        return None

    async def send(event):
        sent.append(event)

    run = SimpleNamespace(
        query=PLATE, clean_query=PLATE, resolved_query=PLATE, agent_options={}, llm_ok=True, agent_state=None, emit=emit, send=send,
        ctx=SimpleNamespace(evidence_need=SimpleNamespace(kind="self_contained"), scope="research"), tool_results=tools,
        execution_artifacts={"engineering_loop": loop}, candidate_response=ANSWER, streamed_draft=ANSWER,
        output_contract=SimpleNamespace(strict_form=strict), verification_report=VerificationReport(passed=True, verification_score=1.0))

    async def go():
        async def solved():
            return second
        await second_solve.finish(run, asyncio.create_task(solved()))

    asyncio.run(go())
    return run, sent


@pytest.mark.parametrize("session", [False, True])
def test_a_misread_result_is_not_final(session):
    run, sent = _finish(second_solve.Second(OTHER, AS_GIVEN), session=session)
    text = run.candidate_response
    lead = text.split("The mid-plane temperature after 5 minutes")[0]
    assert text.startswith("**The result is open") and "half of the 40 mm" in lead
    assert "82.16" in lead and "159.593 °C" in lead and "159.5929152" not in text
    assert "\\boxed" not in text and "\\Delta t=0.0571429" in text  # the working stays, without a final value
    assert [e["type"] for e in sent] == ["content_reset", "content_delta"] and sent[1]["delta"] == text == run.streamed_draft
    record = run.verification_report.final_answer
    assert record["state"] == "differs" and "misread" in record["detail"] and "159.593" in record["detail"]


@pytest.mark.parametrize("second, halved, strict", [
    (second_solve.Second(OTHER, AS_GIVEN), [], False),  # nothing speaks for a misreading
    (second_solve.Second(OTHER, AS_GIVEN.replace("0.040", "0.020")), HALVED, False),  # the program does not use the 40 mm either
    (second_solve.Second(OTHER, AS_GIVEN), HALVED, True),  # the exact form of the answer was fixed by the reader
])
def test_the_answer_is_left_alone_otherwise(second, halved, strict):
    run, sent = _finish(second, halved, strict)
    assert run.candidate_response == ANSWER and not sent
    assert run.verification_report.final_answer["state"] == "differs"


@pytest.mark.parametrize("second", [second_solve.Second("\\boxed{82.16 °C}", "L = 0.020"), second_solve.Second("")])
def test_the_half_is_named_when_nothing_disagrees(second):
    run, sent = _finish(second)
    assert "half of the 40 mm" in run.verification_report.final_answer["detail"] and not sent
    assert "half of" not in _finish(second, halved=[])[0].verification_report.final_answer["detail"]


def test_only_a_simulation_question_has_halved_lengths():
    run = SimpleNamespace(execution_artifacts={"engineering_loop": {"answered": True, "halved": HALVED}}, agent_state=None, tool_results={})
    assert halved_lengths(run) == []


def test_boxes_are_opened():
    assert unboxed(ANSWER).count("82.16\\ ^\\circ\\text{C}") == 2 and boxed(unboxed(ANSWER)) == ""
    assert unboxed("a \\boxed{ \\frac{1}{2} } b") == "a \\frac{1}{2} b" and unboxed("\\boxed{x") == "\\boxed{x" and unboxed("") == ""


@pytest.mark.parametrize("text, wrong", [
    (ANSWER, []),
    (r"With $t = 300\ \text{s}$ and the time step $\Delta t = 0.05\ \text{s}$.", []),
    ("Here t = 300 s, and the step Δt = 0.05 s, or Δ t = 0.02 s.", []),
    (r"$T = 300\ \text{K}$, $\Delta T = 45\ \text{K}$, then $\Delta T = 30\ \text{K}$", []),
    (r"$t = 300\ \text{s}$, later $t = 20\ \text{s}$", ["t = 20 s"]),
])
def test_a_time_step_is_not_the_time(text, wrong):
    assert [i["statement"] for i in audit_units(text, PLATE)["inconsistent"]] == wrong
