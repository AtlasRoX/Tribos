"""The live plate runs of 2026-12-26 on the merged code took half of "40 mm thick on each side of its mid-plane" twice. Once the
second program gave no result, and 82.16 °C went out as final. The loop now runs the same calculation with the 40 mm itself,
but only where the question's words rule out the half: "40 mm thick, cooled on both faces" is rightly halved."""

from __future__ import annotations

import asyncio
import json
from types import SimpleNamespace

import pytest

from tests.agentic_fakes import ScriptedLLM
from tests.test_agentic_planning import _ctx, make_state
from tests.test_feat_simulation_checked_twice import PLATE, _handed, _run
from tribos.agentic import engineering_loop as loop
from tribos.agents.orchestration import codeact_stage, second_solve
from tribos.dynamis.pde import solve_pde
from tribos.harness.engineering_gates import misread_lengths, with_number
from tribos.tools.registry import get_tool_registry
from tribos.verify.run_claims import doubts, states_value_as_given, value_as_given
from tribos.verify.verifier import TribosVerifier, VerificationReport

BOTH_FACES = PLATE.replace("40 mm thick on each side of its mid-plane is", "40 mm thick is")
# The arguments of the live call.
HALF = {"equation": "heat", "domain": [[0.0, 0.02]], "parameters": {"alpha": 3.5e-06}, "initial_condition": "240",
        "boundary": {"x0": "neumann", "x1": "robin"}, "boundary_values": {"x0": 0.0, "x1": {"h": 450, "k": 12, "u_inf": 35}},
        "t_span": [0.0, 300.0], "num_points": 101, "num_times": 11, "probe_at": [0.0]}
CALL = {"calls": [{"id": "n1", "tool": "dynamis_solve_pde", "args": HALF, "purpose": "the mid-plane temperature"}]}


def _finish(value, step):
    return {"finish": {"results": [{"quantity": "mid-plane temperature", "value": value, "unit": "°C", "from": step}], "check": ""}}


@pytest.mark.parametrize("question, used, words", [
    ("It is 40 mm thick on each side of its mid-plane.", 0.02, "40 mm thick on each side of its mid-plane"),
    ("A wall reaches 40 mm on either side of the centre.", 0.02, "40 mm on either side of the centre"),
    ("A plate with a half-thickness of 40 mm cools.", 0.02, "half-thickness of 40 mm"),
    ("A rod with a radius of 40 mm cools.", 0.02, "radius of 40 mm"),
    ("A rod with a diameter of 40 mm cools.", 0.08, "diameter of 40 mm"),
    ("A slab 40 mm thick in total cools.", 0.08, "40 mm thick in total"),
    ("A plate 40 mm thick is cooled on both faces.", 0.02, ""),
    ("A plate 40 mm thick is cooled on each side by a fluid.", 0.02, ""),
    ("A rod with a diameter of 40 mm cools.", 0.02, ""),
    ("A rod with a radius of 40 mm cools.", 0.08, ""),
    ("It is 40 mm thick on each side of its mid-plane.", 0.04, ""),
])
def test_only_the_questions_own_words_rule_out_a_half(question, used, words):
    assert [m[0] for m in misread_lengths(question, [{"L": used}])] == ([words] if words else [])


def test_one_number_is_put_in_the_place_of_another():
    args = {"domain": [[-0.02, 0.02]], "code": "L = 0.020; x0 = 1.02; h=2e-2", "dt": 0.02, "n": 20, "flag": True, "s": None}
    assert with_number(args, 0.02, 0.04) == {"domain": [[-0.04, 0.04]], "code": "L = 0.04; x0 = 1.02; h=0.04", "dt": 0.02, "n": 20,
                                             "flag": True, "s": None}


def _real_run(replies, question=PLATE):
    """The loop with the real tools: nothing is computed by the test."""
    seen: list[str] = []

    def model(_system, user):
        seen.append(user)
        return json.dumps(replies[min(len(seen), len(replies)) - 1])

    state, _steps, _ = make_state(get_tool_registry(), ctx=_ctx(question), llm=ScriptedLLM({"engineering_loop": model}))
    asyncio.run(loop.EngineeringLoopPhase().run(state))
    return state, seen


def test_the_model_sees_the_value_for_the_length_as_given():
    state, seen = _real_run([CALL, _finish(159.58, "n2")])
    assert "159.58" in seen[1] and "n2 is the same calculation, run for you with 0.04 m" in seen[1]
    assert '"40 mm thick on each side of its mid-plane"' in seen[1] and len(seen) == 2
    handed = _handed(state)
    assert handed["confirmed_results"][0]["value"] == 159.58 and "doubts" not in handed and "with_the_length_as_given" not in handed


def test_a_misreading_that_stays_hands_over_both_values():
    state, seen = _real_run([CALL, _finish(82.16024, "n1")])
    assert "n2 used the number itself and gave another value" in seen[2]
    given = value_as_given(state.tool_results)
    assert given["value"] == pytest.approx(159.582, abs=0.01) and given["step"] == "n2" and doubts(state.tool_results)
    run = SimpleNamespace(execution_artifacts=state.artifacts, agent_state=None, tool_results=state.tool_results)
    [note] = codeact_stage.simulation_note(run)
    assert note.startswith("COMPUTED WITH TWO READINGS") and "159.58" in note and "on each side of its mid-plane" in note


def test_a_rightly_halved_plate_is_not_run_again(monkeypatch):
    calls = []
    data = solve_pde(**HALF)
    state, seen, _calls, _ = _run(monkeypatch, [{"calls": [{**CALL["calls"][0], "data": data}]}, _finish(82.16024, "n1")],
                                  question=BOTH_FACES, rerun=lambda call: calls.append(call))
    assert not calls and "doubts" not in _handed(state) and not value_as_given(state.tool_results)


# The answer ------------------------------------------------------------------------------------------------------------
WRONG = "The mid-plane is at 82.16 °C, with $L = 0.02$ m.\n\n$$\\boxed{82.16\\ ^\\circ\\text{C}}$$"
RIGHT = "The mid-plane is at 159.6 °C, with $L = 0.04$ m.\n\n$$\\boxed{159.6\\ ^\\circ\\text{C}}$$"


@pytest.fixture(scope="module")
def misread():
    return _real_run([CALL, _finish(82.16024, "n1")])[0]


def _checked(state, answer, second=None):
    async def emit(*_a, **_k):
        return None

    run = SimpleNamespace(query=PLATE, clean_query=PLATE, resolved_query=PLATE, agent_options={}, candidate_response=answer, emit=emit,
                          send=emit, ctx=SimpleNamespace(evidence_need=None, scope="research"), tool_results=state.tool_results,
                          agent_state=None, execution_artifacts=state.artifacts,
                          verification_report=VerificationReport(passed=True, verification_score=1.0))

    async def go():
        async def solved():
            if isinstance(second, Exception):
                raise second
            return second
        await second_solve.finish(run, asyncio.create_task(solved()) if second is not None else None)

    asyncio.run(go())
    return run.candidate_response, run.verification_report.final_answer


@pytest.mark.parametrize("second, says", [
    (None, ""),
    (second_solve.Second("", problem="the program failed twice: ZeroDivisionError"), "ZeroDivisionError"),
    (TimeoutError(), "did not finish (TimeoutError)"),
])
def test_a_misread_result_stays_open_without_a_second_program(misread, second, says):
    text, record = _checked(misread, WRONG, second)
    lead = text.split("The mid-plane is at 82.16")[0]
    assert text.startswith("**The result is open") and "159.582 °C" in lead and "82.1602" in lead and "\\boxed" not in text
    assert "on each side of its mid-plane" in lead and "speaks for the second value" in lead
    assert record["state"] == "differs" and "159.582" in record["detail"] and says in record["detail"]
    assert says in record.get("second_problem", "")


def test_both_other_values_are_shown(misread):
    text, _ = _checked(misread, WRONG, second_solve.Second("\\boxed{159.5929 °C}", "L = 0.040"))
    assert "159.582 °C" in text and "written from the question alone, finds 159.593 °C" in text


def test_an_answer_that_reads_the_length_as_given_is_left_alone(misread):
    assert states_value_as_given(RIGHT, misread.tool_results) and not states_value_as_given(WRONG, misread.tool_results)
    text, record = _checked(misread, RIGHT)
    assert text == RIGHT and record["state"] == "calculated" and "half of" not in record["detail"]
    reports = [TribosVerifier().verify_response(PLATE, a, misread.tool_results) for a in (RIGHT, WRONG)]
    assert [any("misread" in d.description for d in r.defects) for r in reports] == [False, True]
    assert not any("not the computed one" in d.description for d in reports[0].defects)
