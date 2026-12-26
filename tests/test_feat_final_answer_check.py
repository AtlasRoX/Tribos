"""The final result of an answer is checked itself: a calculator gave it, or a second solution reaches it too."""

from __future__ import annotations

import asyncio
from types import SimpleNamespace

import pytest

from tests.agentic_fakes import collect_events, make_agentic_orchestrator
from tribos.agents.authoritative_orchestrator import AuthoritativeOrchestrator
from tribos.agents.orchestration import llm_call, second_solve
from tribos.tools.registry import ToolResult
from tribos.verify.answer_match import same_answer
from tribos.verify.verifier import ClaimRecord, VerificationReport

NUMBER = "What is the molar mass in g/mol when 19.0 g lowers the vapour pressure from 53.3 to 51.5 kPa?"
CHOICE = "Which is it?\n\nAnswer choices:\n(A) one\n(B) two\n(C) three\n\nChoose the single correct option and end with 'Answer: <letter>'."


@pytest.mark.parametrize("first, second, letters, expected", [
    (r"\boxed{M \approx 87.83\ \mathrm{g\,mol^{-1}}}", r"\boxed{84.9\ \mathrm{g\ mol^{-1}}}", "", False),
    (r"\boxed{48.34\ ^\circ\text{C}}", r"\boxed{T \approx 48.3^\circ\text{C}}", "", True),
    (r"\boxed{AD=\frac{15}{2}=7.5}", r"\boxed{7.5}", "", True),
    (r"\boxed{0.45\ \text{km}}", r"\boxed{450\ \text{m}}", "", True),
    (r"\boxed{2.67}", r"\boxed{2.7\times10^6\ \mathrm{m/s}}", "", None),  # the first one is "in units of 10^6 m/s"
    (r"\boxed{\text{Yes}}", r"\boxed{\text{No, it is not}}", "", False),
    ("... Answer: D", "... Answer: A", "ABCD", False),
    ("... Answer: C", "**Answer: (C)**", "ABCD", True),
    ("I cannot tell.", "Answer: A", "ABCD", None),
    # An answer that opens with its result and has no box.
    ("The tip moves about 28.1 mm.\n\nWith E = 200 GPa and L = 3 m ...", r"\boxed{28.125\ \text{mm}}", "", True),
    ("The tip moves about 31 mm.\n\nWith E = 200 GPa and L = 3 m ...", r"\boxed{28.125\ \text{mm}}", "", False),
    ("It depends on the load.", r"\boxed{28.125\ \text{mm}}", "", None),
    (r"\boxed{n=41 \text{ (trapezoidal)},\qquad n=29 \text{ (midpoint)}}", r"\boxed{n=41 \text{ and } n=29}", "", True),
])
def test_two_solutions_are_compared(first, second, letters, expected):
    assert same_answer(first, second, letters) is expected


# The step in a run ----------------------------------------------------------------------------------------------------

def _run(monkeypatch, reply, question=NUMBER, answer=r"\boxed{87.8\ \text{g/mol}}", tools=None, claims=(), kind="self_contained"):
    monkeypatch.setenv("TRIBOS_SECOND_SOLVE", "1")
    asked = []

    async def ask(run, system, messages, **_kw):
        asked.append(messages)
        if isinstance(reply, Exception):
            raise reply
        return reply

    async def emit(*_a, **_k):
        return None

    monkeypatch.setattr(llm_call, "ask", ask)
    run = SimpleNamespace(
        query=question, clean_query=question, resolved_query=question, agent_options={}, llm_ok=True, agent_state=None, execution_artifacts={},
        ctx=SimpleNamespace(evidence_need=SimpleNamespace(kind=kind), scope="research"), tool_results=tools or {},
        synthesis_model="m", candidate_response=answer, emit=emit,
        verification_report=VerificationReport(passed=True, verification_score=1.0, claims=list(claims)))

    async def go():
        with second_solve.alongside(run) as task:
            await second_solve.finish(run, task)

    asyncio.run(go())
    return run.verification_report.final_answer, asked


def test_a_disagreement_is_reported_and_the_answer_is_not_in_the_question(monkeypatch):
    final, asked = _run(monkeypatch, r"\boxed{84.9\ \text{g/mol}}")
    assert final["state"] == "differs" and "84.9" in final["detail"]
    assert len(asked) == 1 and "87.8" not in str(asked)


def test_agreement_and_failure(monkeypatch):
    assert _run(monkeypatch, r"\boxed{87.9\ \text{g/mol}}")[0]["state"] == "agrees"
    assert _run(monkeypatch, RuntimeError("connection error"))[0]["state"] == "not_confirmed"
    assert _run(monkeypatch, "Answer: A", CHOICE, "Answer: B")[0]["state"] == "differs"


def test_a_calculated_result_needs_no_second_solution(monkeypatch):
    tools = {"n1": ToolResult(success=True, tool_name="physis_engineering_calc", data={"results": []})}
    claim = ClaimRecord(claim_id="calc:1", claim_type="computational", claim_text="M: 87.8 g/mol", status="supported")
    final, asked = _run(monkeypatch, "unused", tools=tools, claims=[claim])
    assert final["state"] == "calculated" and asked == []


@pytest.mark.parametrize("question, kind", [
    ("What did the ATLAS paper of July 2012 report as the mass in GeV?", "literature"),
    ("Prove that the sum of 2 even numbers is even.", "self_contained"),
    ("Explain how a heat pump works.", "established_knowledge"),
])
def test_questions_without_one_computed_result_are_left_alone(monkeypatch, question, kind):
    assert _run(monkeypatch, "unused", question, kind=kind) == (None, [])


def test_correct_steps_do_not_make_an_unconfirmed_result_supported():
    ctx = SimpleNamespace(evidence_need=None)
    claims = [ClaimRecord(claim_id="m:1", claim_type="mathematical", claim_text="a", status="supported"),
              ClaimRecord(claim_id="m:2", claim_type="mathematical", claim_text="b", status="inconclusive")]

    def grounding(state):
        report = VerificationReport(passed=True, verification_score=1.0, claims=claims, coverage={"extracted": 2, "evaluated": 1},
                                    final_answer={"state": state} if state else None)
        return AuthoritativeOrchestrator._task_outcome(ctx, None, {}, report, True).grounding_status

    assert grounding("") == grounding("agrees") == grounding("calculated") == "supported"
    assert grounding("differs") == grounding("not_confirmed") == "partial"


@pytest.mark.parametrize("second, state, grounding", [
    ("Answer: B", "agrees", None),
    ("Answer: A", "differs", "partial"),
])
def test_a_whole_run_reports_the_second_solution_and_keeps_its_answer(monkeypatch, tmp_path, second, state, grounding):
    monkeypatch.setenv("TRIBOS_SECOND_SOLVE", "1")
    orch, _, _ = make_agentic_orchestrator(monkeypatch, tmp_path, default_synthesis="Two fits the data best.\n\nAnswer: B")
    real = llm_call.ask

    async def ask(run, system, messages, **kw):
        return second if system in (second_solve.SYSTEM, second_solve.PROGRAM_SYSTEM) else await real(run, system, messages, **kw)

    monkeypatch.setattr(llm_call, "ask", ask)
    res, _ = asyncio.run(collect_events(orch, query=CHOICE, thread_id="second", framework="auto"))
    assert res.verification_report["final_answer"]["state"] == state
    assert res.response.strip().endswith("Answer: B")
    if grounding:
        assert res.task_status["grounding_status"] in (grounding, "not_checked")
