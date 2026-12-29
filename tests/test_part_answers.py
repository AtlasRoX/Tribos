"""How a question is read and how its answer is checked: every given value with its sign and unit, lettered tasks told apart
from answer options, right statements that are not marked as wrong, and the status of a run whose tools failed."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from tribos.agents.authoritative_orchestrator import AuthoritativeOrchestrator
from tribos.agents.entity_lexicon import find_offline_quantities
from tribos.agents.evidence_need import _numeric_multiple_choice
from tribos.agents.orchestration.codeact_stage import failed_calculations_note
from tribos.agents.orchestration.draft import open_task_notes
from tribos.agents.query_context import SimulationPlan
from tribos.agents.query_planner import build_simulation_plan, parse_duration
from tribos.agents.question_text import has_answer_options, is_choice_question, is_lettered_tasks
from tribos.tools.registry import ToolResult
from tribos.verify.given_values import stated_values
from tribos.verify.math_claims import audit_answer
from tribos.writer.lint import clean_presentation
from tribos.writer.outline import task_outline

# --- the values a question gives ------------------------------------------------------------------------------------


@pytest.mark.parametrize("text, wanted", [
    ("It cools to −20 °C in 15 min.", [(-20.0, "°C"), (15.0, "min")]),
    ("A block slides at −3.5 m/s", [(-3.5, "m/s")]),
    ("a mass of 2,500 kg", [(2500.0, "kg")]),
    ("with ν = 1.6e−5 m²/s", [(1.6e-5, "m²/s")]),
    ("R = 10 kΩ and C = 4.7 µF", [(10.0, "kΩ"), (4.7, "µF")]),
    ("mu = 0.001 Pa s", [(0.001, "Pa s")]),  # not a pressure of 0.001 Pa
    ("k = 0.8 W/(m·K), h = 25 W/m²·K, 4.18 kJ/(kg·K)", [(0.8, "W/(m·K)"), (25.0, "W/m²·K"), (4.18, "kJ/(kg·K)")]),
    ("k = 0.2 min^-1 and 0.2 kg·m² of inertia", [(0.2, "min^-1"), (0.2, "kg·m²")]),
    ("fired at 30° from a 1.5-m-high platform", [(30.0, "°"), (1.5, "m")]),
    (r"$k = 200\,\mathrm{N/m}$, $m = 2\ \text{kg}$, $T = 25\,^\circ\mathrm{C}$", [(200.0, "N/m"), (2.0, "kg"), (25.0, "°C")]),
    ("from 10−20 °C", [(20.0, "°C")]),  # a range, no temperature below zero
])
def test_a_given_value_is_read_with_its_sign_and_whole_unit(text, wanted):
    assert [(pytest.approx(h["value"]), h["units"]) for h in find_offline_quantities(text)] == wanted


@pytest.mark.parametrize("text", ["Solve $4m + 3 = 7m$ for m.", "Solve 3 min(x, 2) = 4.", "f(x) = 2 h(x) + 3 s"])
def test_algebra_is_still_no_quantity(text):
    assert find_offline_quantities(text) == []


def test_a_position_stays_that_of_the_question():
    text = r"a spring of $k = 200\,\mathrm{N/m}$ and 3 kg"
    start, end = find_offline_quantities(text)[0]["span"]
    assert text[start:end].startswith("k = 200") and "N/m" in text[start:end]


def test_a_flow_rate_is_no_stiffness():
    assert find_offline_quantities("a flow of 10 L/min")[0]["physical_type"] == "flow rate"


@pytest.mark.parametrize("text, value, dims", [
    ("I = 8e-6 m^4", 8e-6, "m^4"), ("ν = 1.6e−5 m²/s", 1.6e-5, "m^2/s"), ("T_o = -10 °C", 263.15, "K"), ("5-10 °C", 283.15, "K"),
    ("h = 10 W/m²K", 10.0, "W/(m^2*K)"),
])
def test_the_checker_knows_the_value_the_question_states(text, value, dims):
    from tribos.verify.given_values import _dims

    found = stated_values(text)[-1]
    assert found.value == pytest.approx(value) and found.dims == _dims(dims)


# --- tasks and options ----------------------------------------------------------------------------------------------
BEAM = "A cantilever, L = 3 m, P = 5 kN. (a) Find the deflection. (b) Find the maximum moment. (c) Plot the moment."


@pytest.mark.parametrize("question", [
    BEAM,
    "A shaft carries 15 kW. Determine: (a) the shear stress, (b) the angle of twist, (c) the power at 2000 rpm.",
    "Find the velocity at (a) 1 s, (b) 2 s, (c) 5 s.",
    "The car brakes from 30 m/s. (a) How far does it go? (b) How long does it take? (c) What force acts?",
    "Select a bearing. (a) Compute the equivalent load. (b) Find the life. (c) Give the bearing number.",
])
def test_lettered_tasks_are_no_answer_options(question):
    assert is_lettered_tasks(question)
    assert not has_answer_options(question) and not is_choice_question(question) and not _numeric_multiple_choice(question)
    assert [label for label, _ in task_outline(question)] == ["a", "b", "c"]


@pytest.mark.parametrize("question", [
    "The distance travelled is (a) 60 m (b) 55 m (c) 25 m (d) 30 m",
    "Which step comes first? (A) Compute the load (B) Find the stress (C) Draw the free body",
    "Which of the following should be done?\n(A) Compute the load\n(B) Find the stress\n(C) Draw the free body",
    "Identify compound D.\n(A) ethanol\n(B) ethene\n(C) ethyne",
])
def test_answer_options_are_no_tasks(question):
    assert has_answer_options(question) and task_outline(question) == []


@pytest.mark.parametrize("question, wanted", [
    ("a. Compute Re\nb. Compute the friction factor\nD = 0.1 m, V = 2 m/s", [("a", "Compute Re"), ("b", "Compute the friction factor")]),
    ("Part (a): Find the reactions. Part (b): Draw the shear diagram.", [("a", "Find the reactions."), ("b", "Draw the shear diagram.")]),
    ("A) Find x(t). B) Find v(t).", [("A", "Find x(t)."), ("B", "Find v(t).")]),
    ("Blocks (A) and (B) are tied by a rope. Find the tension.", []),
])
def test_the_users_own_list_is_read(question, wanted):
    assert task_outline(question) == wanted


@pytest.mark.asyncio
async def test_the_writer_of_a_task_list_is_not_told_to_pick_an_option():
    async def emit(*_a, **_k):
        return None

    def run_for(question):
        return SimpleNamespace(ctx=SimpleNamespace(scope="research"), clean_query=question, query=question, gather_notes=[], emit=emit,
                               agent_options={}, task_plan=[])

    tasks, options = run_for(BEAM), run_for("The distance is (a) 60 m (b) 55 m (c) 25 m")
    for run in (tasks, options):
        await AuthoritativeOrchestrator()._plan_tasks(run)
    assert not any("MULTIPLE CHOICE" in n for n in tasks.gather_notes)
    assert any("MULTIPLE CHOICE" in n for n in options.gather_notes)


# --- the simulation that is asked for -------------------------------------------------------------------------------

def test_latex_braces_are_no_parameter_overrides():
    plan = build_simulation_plan(r"Simulate $\frac{dx}{dt} = -0.5x + e^{-t}$ from x(0)=1 for 10 s.", biomodel_id=None, wants_steady_state=False)
    assert plan.validation_errors == [] and plan.duration_seconds == 10.0
    given = build_simulation_plan("Simulate it with {'V1': 0.5} for 10 s", biomodel_id=None, wants_steady_state=False)
    assert given.parameter_overrides == {"V1": 0.5}
    wrong = build_simulation_plan("Simulate it with {'V1': 'fast'} for 10 s", biomodel_id=None, wants_steady_state=False)
    assert [e["code"] for e in wrong.validation_errors] == ["OVERRIDES_INVALID"]


@pytest.mark.parametrize("question, seconds", [
    ("Simulate the Lorenz system for 40 time units.", 40.0),
    ("Simulate the pendulum for 1,000 s.", 1000.0),
    ("Simulate the pendulum over [0, 10] s.", 10.0),
    ("Simulate the pendulum for two minutes.", 120.0),
])
def test_the_length_of_the_run_is_read(question, seconds):
    parsed = parse_duration(question)
    assert (parsed.seconds, parsed.explicit, parsed.error_code) == (seconds, True, None)


# --- the status of the run ------------------------------------------------------------------------------------------
PLAN = SimulationPlan(action="time_course", duration_seconds=10)
CTX = SimpleNamespace(should_run=lambda name: name == "dynamis", evidence_need=SimpleNamespace(kind="self_contained"), has_single_cell_intent=False)
SESSION = {"ok_cells": 1, "stopped": "final answer", "cells": [{"status": "ok", "stdout": "RESULT: 1.2"}]}


@pytest.mark.parametrize("results, status", [
    ({"agent.engineering_loop.1.dynamis": ToolResult(success=True, tool_name="dynamis_simulate_ode", data={"summary": {}})}, "completed"),
    ({"codeact": ToolResult(success=True, tool_name="codeact", data=SESSION)}, "completed"),
    ({"codeact": ToolResult(success=True, tool_name="codeact", data={**SESSION, "stopped": "step limit"})}, "failed"),
    ({"agent.engineering_loop.1.dynamis": ToolResult(success=False, tool_name="dynamis_simulate_ode", error="refused")}, "failed"),
])
def test_a_simulation_made_by_a_later_step_is_not_reported_as_failed(results, status):
    assert AuthoritativeOrchestrator._task_outcome(CTX, PLAN, results, None, True).task_status == status
    note = "TASK STATUS (FAILED): the researcher requested a time course."
    run = SimpleNamespace(requested_plan=PLAN, orch=AuthoritativeOrchestrator, ctx=CTX, tool_results=results, scope_notes=[note, "other"])
    assert open_task_notes(run) == (["other"] if status == "completed" else [note, "other"])


def test_the_writer_is_told_when_every_calculation_failed():
    failed = ToolResult(success=False, tool_name="calcula_run_python", error="timeout")
    lookup = ToolResult(success=True, tool_name="physis_constants", data={"g": 9.81})
    worked = ToolResult(success=True, tool_name="axiom_solve", data={"x": 2})
    assert "NO CALCULATION SUCCEEDED" in failed_calculations_note(SimpleNamespace(tool_results={"a": failed, "b": lookup}))[0]
    assert failed_calculations_note(SimpleNamespace(tool_results={"a": failed, "b": worked})) == []
    assert failed_calculations_note(SimpleNamespace(tool_results={"b": lookup})) == []


# --- the check of the answer ----------------------------------------------------------------------------------------

def _statuses(answer, question=""):
    return [c.status for c in audit_answer(answer, question).claims]


@pytest.mark.parametrize("answer", [
    r"$R = 43.3(5.16) = 223$ m.",
    r"$$P_{cr} = \frac{\pi^2 (200\times10^9)(2\times10^{-6})}{3^2} = 439\ \text{kN}$$",
    r"$p = 1025(9.81)(30) = 302$ kPa.",
])
def test_a_result_rounded_to_a_whole_number_holds(answer):
    assert _statuses(answer) == ["passed"]


def test_a_result_rounded_to_two_digits_is_no_contradiction():
    assert _statuses(r"$$P = (21.34)(4030) = 86\ \text{kN}$$") == ["inconclusive"]


@pytest.mark.parametrize("answer", [
    r"$R = 43.3(5.16) = 224$ m.", r"$p = 1025(9.81)(30) = 312$ kPa.", r"$7\times 143 = 1002$.", r"$\sqrt{10001} = 100$.",
    r"$$P = (21.34)(4030) = 87\ \text{kN}$$", r"$f = 20/2\pi = 4.18$ Hz",
])
def test_a_wrong_whole_number_is_still_found(answer):
    assert _statuses(answer) == ["failed"]


def test_omega_over_two_pi_is_no_contradiction():
    assert "failed" not in _statuses(r"With $\omega_n = 20$, $f = \omega_n/2\pi = 3.18$ Hz and $T = 1/f = 0.314$ s.")
    assert "failed" not in _statuses(r"$\zeta = 6/2\sqrt{(2)(50)} = 0.3$")


# --- the text the reader gets ---------------------------------------------------------------------------------------

def test_the_names_of_a_circuit_and_a_heat_stay():
    assert clean_presentation("The transistor (Q1) saturates.") == "The transistor (Q1) saturates."
    assert clean_presentation("The flux (q1) is 40 W.", "Find q1 and q2.") == "The flux (q1) is 40 W."
    assert clean_presentation("The load is 5 kN (q1), see below (see Q3).") == "The load is 5 kN, see below."
