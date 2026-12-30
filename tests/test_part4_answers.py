"""A corrected value may change what rests on it, a run's settings are no results, and nested tasks keep their case."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest

from tribos.agentic.engineering_loop import open_parts
from tribos.agents.orchestration.whole_answer import lost_from
from tribos.agents.question_text import has_answer_options
from tribos.harness import engineering_gates
from tribos.verify.run_claims import value_without_a_run
from tribos.writer.outline import task_outline

# ------------------------------------------------------------------------------------------------- a revision is whole


def wrong(sentence: str) -> list[Any]:
    return [SimpleNamespace(sentence=sentence, claim=None, description="")]


def beam(moment: str, stress: str, safety: str, summary: bool = False) -> str:
    text = (f"The largest bending moment is at midspan: $M = wL^2/8 = {moment}$ kN m.\n\n"
            f"The bending stress at the outer fibre is $\\sigma = Mc/I = {stress}$ MPa.\n\n"
            f"The safety factor against yielding is $n = 250/\\sigma = {safety}$, so the beam is safe.\n")
    return text + (f"\n## Summary\n\n- Bending moment: {moment} kN m\n- Bending stress: {stress} MPa\n- Safety factor: {safety}\n"
                   if summary else "")


@pytest.mark.parametrize("summary", [False, True])
def test_what_rests_on_a_corrected_value_may_change_with_it(summary):
    draft = beam("192", "200", "1.25", summary)
    assert lost_from(draft, beam("96", "100", "2.5", summary), wrong(draft.split("\n\n")[0])) is None


def test_a_corrected_friction_factor_changes_the_pressure_drop():
    def pipe(f: str, drop: str, power: str) -> str:
        return (f"**(b)** The friction factor from the Swamee-Jain formula is $f = {f}$.\n\n"
                f"**(c)** The pressure drop over the pipe is therefore {drop} kPa.\n\n"
                f"**(d)** The hydraulic power is {power} W at this flow.\n")

    draft = pipe("0.0255", "91.6", "1440")
    assert lost_from(draft, pipe("0.0170", "61.2", "960"), wrong(draft.split("\n\n")[0])) is None


def test_a_small_count_does_not_stand_for_a_lost_result():
    lost = "The heat loss through the wall is $Q = kA\\Delta T/L = 115$ W.\n\n"
    rest = "The time constant is $\\tau = {}$ h.\n\nWith 2 rooms the yearly cost is 412 euro for the whole house.\n"
    found = lost_from(lost + rest.format("16"), "First we look at the wall, where the heat is lost by conduction.\n\n" + rest.format("23"),
                      wrong("The time constant is $\\tau = 16$ h."))
    assert (found or "").split() == ["115", "W", "is", "missing"]


def test_a_result_in_another_unit_or_a_table_is_still_there():
    draft = "The time constant is 16 h.\n\nThe largest force in the bar is 5 kN, and it acts for 2 h.\n"
    for said in ("The largest force in the bar is 5000 N, and it acts for 120 min.", "| force in kN | 5 |\n| time in h | 2 |"):
        assert lost_from(draft, f"The time constant is 23 h.\n\n{said}\n", wrong("The time constant is 16 h.")) is None


# ------------------------------------------------------------------------------------------------- a run and its settings


def test_the_time_limit_of_a_run_is_no_result():
    report = {"status": "ok", "stdout": "done\n", "policy": {"backend": "appcontainer", "network": "blocked", "timeout_s": 60}}
    run = {"calcula_run_python": SimpleNamespace(success=True, tool_name="calcula_run_python", data=report)}
    question = "A heater of 2 kW warms a room with a loss of 35 W/K at 3 degrees outside. What is the final room temperature?"
    assert value_without_a_run("The final temperature is $\\boxed{60\\,^\\circ C}$.", question, run)
    results = {k: v for k, v in report.items() if k not in engineering_gates._INPUT_KEYS}
    assert engineering_gates.trace(60.0, "degC", results)


# ------------------------------------------------------------------------------------------------- the user's task list

BEAMS = ("1. A steel beam of 3 m carries 8 kN at midspan. (a) Find the largest moment. (b) Find the largest stress. "
         "2. A copper beam of 2 m carries 5 kN at midspan. (a) Find the largest moment. (b) Find the largest stress.")


def test_a_task_in_a_group_names_its_case():
    outline = dict(task_outline(BEAMS))
    assert list(outline) == ["1a", "1b", "2a", "2b"] and len(set(outline.values())) == 4
    assert outline["2a"] == "A copper beam of 2 m carries 5 kN at midspan. Find the largest moment."
    assert dict(task_outline("1. Beam A\n a) Find M\n b) Find V\n2. For the rod find (a) the load (b) the strain")) == {
        "1a": "Beam A: Find M", "1b": "Beam A: Find V", "2a": "For the rod find the load", "2b": "For the rod find the strain"}


def test_a_sketch_in_the_case_does_not_make_its_parts_ones_in_words():
    question = BEAMS.replace("A copper beam of", "The plot shows a copper beam of")
    done = {"results": [{"part": p, "value": 1} for p in ("1a", "1b", "2a")]}
    assert [p["part"] for p in open_parts(question, done)] == ["2b"]


@pytest.mark.parametrize("question, labels", [
    ("A pump: (i) flow 20 L/s, (ii) head 30 m, (iii) efficiency 70 %. (a) Calculate the hydraulic power. (b) Calculate the "
     "shaft power.", "a b"),
    ("Data:\n(i) flow 20 L/s\n(ii) head 30 m\n\nTasks:\n(a) Find the power.\n(b) Find the torque.", "a b"),
    ("Assume 1) steady state, 2) no friction. Then a) derive the pressure drop, b) compute the power.", "a b"),
    ("Given:\n1. L = 2 m\n2. E = 200 GPa\n\nFind:\n(a) the stress\n(b) the strain", "a b"),
    # The outer list asks for something itself.
    ("1. A steel beam of 3 m carries 8 kN; find the moment. 2. A copper beam of 2 m. (a) Find the moment. (b) Find the stress.", "1 2a 2b"),
    ("Determine: 1. the load 2. the moment of a beam. (a) Find it for steel. (b) Find it for copper.", "1 2a 2b"),
    ("1. Find the stress in rod 1. 2. Find the stress in rod 2. 3. Find the load.", "1 2 3"),
])
def test_given_data_and_numbers_in_a_task_are_no_marks_of_tasks(question, labels):
    assert " ".join(label for label, _text in task_outline(question)) == labels


@pytest.mark.parametrize("question", [
    "(a) Find the bending moment. (b) Using the result of part (a), find the stress. (c) Using the results of (a) and (b), find the safety factor.",
    "A beam of 6 m carries 12 kN/m. (a) Find the largest moment. (b) If the load is doubled, find the deflection. (c) For aluminium, find the stress.",
    "A beam of 6 m carries 12 kN/m.\n(a) Find the largest moment.\n(b) If the load is doubled, find the deflection.\n(c) For aluminium, find the stress.",
    "A beam. (a) What is the moment? (b) Hence find the deflection. (c) Hence find the stress.",
])
def test_exam_parts_that_begin_with_a_condition_are_tasks(question):
    assert not has_answer_options(question)
    assert [label for label, _text in task_outline(question)] == ["a", "b", "c"]


@pytest.mark.parametrize("question", [
    "The main factors are (A) load, design and cost (B) load, design, weight (C) speed, report and cost",
    "Which of the following is best? (A) Stop the pump, then check the valve (B) Open it, then check the seal (C) Call for help, then find the leak",
    "When the load is doubled the deflection (a) doubles (b) halves (c) stays the same. Hence find the right one.",
])
def test_options_stay_options(question):
    assert has_answer_options(question) and task_outline(question) == []
