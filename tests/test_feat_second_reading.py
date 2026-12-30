"""Two readings of a mathematical question: the pattern reader's and the model's. Only when both describe one task is its
checked answer called verified."""

from __future__ import annotations

import asyncio
import json

import pytest

from tests.agentic_fakes import collect_events, make_agentic_orchestrator
from tests.test_math_agent import _real_axiom_tools
from tribos.axiom.problem import parse_problem
from tribos.axiom.second_reading import Reading, as_problem, compare, read_question, same_formula, worth_a_second_reading


def _reading(operation, expression="", **fields):
    return Reading(operation=operation, expression=expression, **fields)


@pytest.mark.parametrize(("question", "reading"), [
    ("Differentiate x^3 + 2x", _reading("differentiate", "x^3 + 2*x", variable="x")),
    ("Solve x^2 - 5x + 6 = 0 for x > 2", _reading("solve", "x^2 - 5*x + 6 = 0", variable="x", conditions=["x > 2"])),
    ("Solve x^2 = 4", _reading("solve", "x^2 - 4 = 0", variable="x")),
    ("Solve |x - 1| < 2", _reading("inequality", "abs(x - 1) < 2", variable="x")),
    ("Solve 5 - 2x >= 1", _reading("inequality", "2*x - 5 <= -1", variable="x")),
    ("Find the determinant of [[1, 2], [3, 4]]", _reading("determinant", matrix=[[1, 2], [3, 4]])),
    ("Integrate sin^2 x from 0 to pi", _reading("integrate", "sin(x)^2", variable="x", lower=0, upper="pi")),
    ("Solve y'' + 4y = 0, y(0) = 1, y'(0) = 0",
     _reading("ode", "y'' + 4*y = 0", variable="x", unknowns=["y(x)"], conditions=["y(0) = 1", "y'(0) = 0"])),
    ("Solve dT/dt = -k(T - 20), T(0) = 100", _reading("ode", "T' = -k*(T - 20)", variable="t", unknowns=["T"], conditions=["T(0) = 100"])),
    ("Solve y'' + 2y' + y = e^{-x}", _reading("ode", "y'' + 2*y' + y = exp(-x)", variable="x", unknowns=["y"])),
    ("Solve the system 2x + 3y = 8 and x - y = -1", _reading("solve", "x - y = -1; 2*x + 3*y = 8", unknowns=["x", "y"])),
    ("X ~ N(100, 15^2). Find P(X > 130)", _reading("probability", "P(X > 130)", conditions=["X ~ N(100, 15^2)"])),
    ("Find the maximum of x^3 - 3x on [0, 3]", _reading("maximum", "x^3 - 3*x", variable="x", conditions=["0 <= x <= 3"])),
    ("Find the slope of y = x^2 at x = 3", _reading("differentiate", "x^2", variable="x", point="3")),
    ("Find the Laplace transform of t^2", _reading("transform", "t^2", variable="t")),
])
def test_one_task_in_two_notations_agrees(question, reading):
    assert compare(parse_problem(question), reading).same is True


@pytest.mark.parametrize(("question", "reading", "why"), [
    ("Find the gradient of f(x,y) = x^2 y at (1, 2)", _reading("gradient", "x^2*y", point="(1, 2)"), "asked for at (1, 2)"),
    ("Differentiate e^2x", _reading("differentiate", "exp(2*x)", variable="x"), "the formula is e^2x"),
    ("Integrate sin(x)", _reading("integrate", "sin(x)", variable="x", lower="0", upper="pi"), "lower limit"),
    ("Differentiate x^2 y", _reading("differentiate", "x^2*y", variable="y"), "the variable is x"),
    ("Solve x^2 - 5x + 6 = 0", _reading("solve", "x^2 - 5*x + 6 = 0", variable="x", conditions=["x > 2"]), "condition x > 2"),
    ("Find the maximum of x^3 - 3x", _reading("maximum", "x^3 - 3*x", variable="x", conditions=["0 <= x <= 3"]), "condition"),
    ("Solve dy/dx = y", _reading("ode", "y' = y", variable="x", unknowns=["y"], conditions=["y(0) = 1"]), "initial condition"),
    ("Solve dy/dx = y", _reading("ode", "y' = -y", variable="x", unknowns=["y"]), "the equation is"),
    ("Expand (a+b)^2", _reading("factor", "(a+b)^2"), "in the form 'factor'"),
    ("Find the determinant of [[1, 2], [3, 4]]", _reading("determinant", matrix=[["1", "2"], ["3", "5"]]), "matrix is different"),
    ("Find the derivative of x^2", _reading("integrate", "x^2", variable="x"), "integrate in the other"),
    ("Find the derivative of x^2", _reading("differentiate", "x^2", variable="x", order=2), "the order is 1"),
])
def test_another_task_is_named(question, reading, why):
    found = compare(parse_problem(question), reading)
    assert found.same is False and why in found.why


@pytest.mark.parametrize("question", ["What is σ_{max} for a beam with M = 10 and I = 5?", "Σ_i F_i = 0"])
def test_no_known_task_is_no_agreement(question):
    assert compare(parse_problem(question), _reading("other")).same is None


def test_formulas_compare_by_value():
    assert same_formula("sin(x)^2", r"\sin^2 x") and same_formula("x^2 = 4", "2*x^2 - 8 = 0") and same_formula("x < 2", "-x > -2")
    assert same_formula("x < 2", "x > 2") is False and same_formula("x^2 = 4", "x = 2") is False and same_formula("x", "x = 0") is False
    assert same_formula("x +* 2", "x + 2") is None  # what cannot be read is neither the same nor another


def test_the_models_reading_becomes_a_problem_for_the_engine():
    ode = as_problem(_reading("ode", "T' = -k*(T - 20)", variable="t", unknowns=["T(t)"], conditions=["T(0) = 100"]), "q")
    assert (ode.kind, ode.func, ode.ics) == ("ode", "T(t)", {"T(0)": "100"})
    # A condition or a point that the engine is not told keeps the result from being verified.
    assert as_problem(_reading("solve", "x^2 = 4", variable="x", conditions=["x > 0"]), "q").unaccounted == ["x > 0"]
    assert as_problem(_reading("differentiate", "x^2", variable="x", point="3"), "q").unaccounted == ["at 3"]
    # Only what the strict parser reads gets there.
    assert as_problem(_reading("simplify", "__import__('os').getcwd()"), "q") is None
    assert as_problem(_reading("gradient", "x^2*y"), "q") is None and as_problem(_reading("other"), "q") is None


def test_arithmetic_is_read_once():
    assert not worth_a_second_reading(parse_problem("Evaluate 3/4 + 5/6"))
    assert worth_a_second_reading(parse_problem("Differentiate x^2"))


def test_an_unusable_reply_is_no_reading():
    class Model:
        def __init__(self, reply):
            self.reply = reply

        async def json(self, _system, _user, *, schema, phase):
            if isinstance(self.reply, Exception):
                raise self.reply
            return schema.model_validate(self.reply)

    for reply in ({}, {"operation": "think"}, ValueError("no JSON")):
        assert asyncio.run(read_question(Model(reply), "Differentiate x^2")) is None
    assert asyncio.run(read_question(Model({"operation": "differentiate", "expression": "x^2", "order": None}), "q")).order == 1


# Whole runs -----------------------------------------------------------------------------------------------------------
def _ask(monkeypatch, tmp_path, question, reading=None, *, setting="1"):
    monkeypatch.setenv("TRIBOS_MATH_SECOND_READING", setting)
    replies = {"math_reading": json.dumps(reading)} if reading else {}
    orch, _, llm = make_agentic_orchestrator(monkeypatch, tmp_path, replies, extra_tools=_real_axiom_tools(), default_synthesis="The usual writer's answer.")
    result, _ = asyncio.run(collect_events(orch, query=question, thread_id="reading", model_name="test-model",
                                           framework="agentic-plan-execute", enable_web_search=False))
    return result.execution_artifacts["math_agent"], llm


def test_both_readings_agree_and_the_answer_is_verified(monkeypatch, tmp_path):
    art, llm = _ask(monkeypatch, tmp_path, "Differentiate x^3 + 2x", {"operation": "differentiate", "expression": "x^3 + 2*x", "variable": "x"})
    assert art["status"] == "verified" and art["second_reading"]["agrees"]
    assert llm.phases().count("math_reading") == 1


def test_another_reading_takes_the_verdict_back_and_shows_both_results(monkeypatch, tmp_path):
    art, llm = _ask(monkeypatch, tmp_path, "Differentiate e^2x", {"operation": "differentiate", "expression": "exp(2*x)", "variable": "x"})
    assert art["status"] == "unverified" and art["verification"]["status"] == "unverified" and not art["confidence"]
    assert "read in two ways" in art["uncertainty"][0]
    assert art["second_reading"]["answer"] == "2*exp(2*x)"
    writer = next(user for phase, _system, user in llm.calls if phase == "synthesis")
    assert "2*exp(2*x)" in writer and "can be read in two ways" in writer


def test_another_reading_with_the_same_result_changes_nothing(monkeypatch, tmp_path):
    art, _ = _ask(monkeypatch, tmp_path, "Solve x^2 = 4", {"operation": "solve", "expression": "x^4 - 16 = 0; ", "variable": "x", "conditions": []})
    assert art["status"] == "unverified"
    art, _ = _ask(monkeypatch, tmp_path, "Differentiate x^2 + 1", {"operation": "differentiate", "expression": "x^2 + 5", "variable": "x"})
    assert art["status"] == "verified" and "same result" in art["second_reading"]["why"]


@pytest.mark.parametrize(("reading", "setting"), [(None, "1"), ({"operation": "other"}, "0")])
def test_without_the_models_reading_everything_is_as_before(monkeypatch, tmp_path, reading, setting):
    art, llm = _ask(monkeypatch, tmp_path, "Differentiate x^3 + 2x", reading, setting=setting)
    assert art["status"] == "verified"
    if setting == "1":  # asked, and nothing usable came back: the record says so
        assert art["second_reading"]["agrees"] is None and "no reading" in art["second_reading"]["why"]
    else:
        assert "second_reading" not in art
    assert ("math_reading" in llm.phases()) == (setting == "1")


@pytest.mark.parametrize("matrix", [[[2, 1], [1, 2]], ["2, 1", "1, 2"], "[[2, 1], [1, 2]]", "2 1; 1 2"])
def test_a_matrix_is_read_in_every_form_that_models_write(matrix):
    spec = parse_problem("Find the eigenvalues of [[2, 1], [1, 2]].")
    assert compare(spec, Reading.model_validate({"operation": "eigenvalues", "matrix": matrix})).same is True


def test_another_matrix_is_still_another_question():
    spec = parse_problem("Find the eigenvalues of [[2, 1], [1, 2]].")
    assert compare(spec, Reading.model_validate({"operation": "eigenvalues", "expression": "[[2, 1], [1, 3]]"})).same is False


@pytest.mark.parametrize("point, same", [("0", True), ("1", False)])
def test_a_point_that_the_first_reader_names_as_left_over_is_no_difference(point, same):
    spec = parse_problem("Find the second derivative of exp(2x) at x = 0.")
    reading = {"operation": "differentiate", "expression": "exp(2*x)", "variable": "x", "order": 2, "point": point}
    assert compare(spec, Reading.model_validate(reading)).same is same
