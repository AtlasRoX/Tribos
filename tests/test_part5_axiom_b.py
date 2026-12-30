"""Reading of questions (tribos/axiom/problem.py): no function, limit, condition or operation of a question may be lost
on the way to a result that is marked as verified."""

import asyncio

import pytest
import sympy as sp

from tribos.axiom.agent import HybridPolicy, MathAgentConfig, solve_math_problem
from tribos.axiom.engine import safe_parse_expr
from tribos.axiom.problem import parse_problem


def solve(question: str):
    config = MathAgentConfig()
    return asyncio.run(solve_math_problem(question, policy=HybridPolicy(None, config), config=config))


def same(a: str, b: str) -> bool:
    return sp.simplify(safe_parse_expr(a) - safe_parse_expr(b)) == 0


def not_verified(question: str) -> bool:
    spec = parse_problem(question)
    return not spec.parsed or bool(spec.unaccounted)


@pytest.mark.parametrize(("question", "answer"), [
    # E-axiom-3: "y =" is not what is differentiated
    ("Differentiate y = sin(x)", "cos(x)"),
    ("Find the derivative of the function y = cos(x)", "-sin(x)"),
    ("Differentiate y = ln(x) with respect to x", "1/x"),
    ("Integrate y = x^2", "x**3/3"),
    # E-axiom-4: limits of an integral as Unicode indices or in nested braces
    ("∫₀¹ x² dx", "1/3"),
    ("∫₀^π sin(x) dx", "2"),
    ("∫₁² x dx", "3/2"),
    ("∫₋₁¹ x² dx", "2/3"),
    ("Compute ∫₀^{π/2} cos x dx", "1"),
    (r"\int_0^{\frac{\pi}{2}} \cos x dx", "1"),
    (r"\int\limits_0^1 x dx", "1/2"),
    # E-axiom-5: functions without brackets
    (r"\int \sin^2 x \, dx", "x/2 - sin(x)*cos(x)/2"),
    ("Differentiate θ^2 sin θ", "2*theta*sin(theta) + theta**2*cos(theta)"),
    (r"Differentiate \log_{2} x", "1/(x*log(2))"),
    (r"Differentiate \sin \omega t with respect to t", "omega*cos(omega*t)"),
    (r"Differentiate \sin x^{2}", "2*x*cos(x**2)"),
    ("Find the limit of sin^2 x / x^2 as x -> 0", "1"),
    ("Find the third degree Taylor polynomial of ln(1+x) at 0", "x**3/3 - x**2/2 + x"),
    ("Find the Taylor polynomial of degree 3 of sqrt(1+x) about 0", "x**3/16 - x**2/8 + x/2 + 1"),
    # E-axiom-9
    ("What is the average value of x^2 on [0, 3]?", "3"),
    ("Find the average value of f(x) = x^2 on the interval [0, 3]", "3"),
])
def test_the_whole_expression_is_solved(question, answer):
    result = solve(question)
    assert result.status == "verified"
    assert same(result.answer["text"], answer)


@pytest.mark.parametrize(("question", "answer"), [
    ("Solve the recurrence a_n = 5a_{n-1} - 6a_{n-2}, a_0 = 1, a_1 = 4", "a(n) = -2**n + 2*3**n"),  # E-axiom-6
    ("Solve the recurrence relation a_{n+1} = 3a_n, a_0 = 2", "a(n) = 2*3**n"),
    (r"Solve \begin{cases} x + y = 3 \\ x - y = 1 \end{cases}", "x = 2, y = 1"),  # E-axiom-7
    (r"Solve \begin{aligned} 2x + y &= 5 \\ x - y &= 1 \end{aligned}", "x = 2, y = 1"),
    ("Solve x^2 = 16 where x is negative", "x = -4"),  # E-axiom-11
    ("Solve x^2 = 16 where x is non-negative", "x = 4"),
    ("Show that e^{iπ} + 1 = 0", "e^(I*pi) + 1 = 0 is an identity"),
])
def test_recurrences_systems_and_conditions(question, answer):
    result = solve(question)
    assert (result.status, result.answer["text"]) == ("verified", answer)


def test_parameter_of_an_integral_is_no_inequality():
    result = solve(r"\int_0^{\infty} e^{-ax} dx for a > 0")
    assert same(result.answer["text"], "1/a")
    assert " is an identity" in solve("Verify that |x|^2 = x^2").answer["text"]


@pytest.mark.parametrize("question", [
    "∫₀⁽ x² dx",
    r"Differentiate \sin k x",  # sin(k*x) or sin(k)*x
    r"Differentiate \sin^{-1} x",
    r"Differentiate \log_{3} x",
    "Differentiate x^2 xy with respect to x",
    "Differentiate x^2 (ab + x) with respect to x",
    "Let y = e^x. Differentiate y",
    "Solve the recurrence a_{n+2} - 3a_{n+1} = -2a_n, a_0 = 1, a_1 = 3",
    r"Find the derivative of f(x) = \begin{cases} x^2 & x<0 \\ x & x \ge 0 \end{cases}",
    "Find the trace of [[1, 2], [3, 4]]",  # E-axiom-10
    "Find the transpose of [[1, 2], [3, 4]]",
    "Multiply [[1, 2], [3, 4]] by [[0, 1], [1, 0]]",
    "Find the trace of the inverse of [[1, 2], [3, 4]]",
    "Find the determinant of the product of [[1, 2], [3, 4]] and [[0, 1], [1, 0]]",
    "Find the magnitude of the vector (3, 4)",
    "Solve x^2 = 16, x is a negative integer",
    "Find ∂f/∂x for f = x^2 y^3",
    "Differentiate x^2 + y^2 = 25 with respect to x",
    "Does the series sum of 1/n from n=1 to infinity converge?",
    "X ~ N(5, 4). Find the variance of X",
])
def test_what_is_not_read_is_not_verified(question):
    assert not_verified(question)


@pytest.mark.parametrize("question", [
    "Find the derivative of x² (a quadratic function)",
    "Find the mean of [1, 2, 3]",
    "Find the average of [1, 3]",
    "Find the determinant of [[1, 2], [3, 4]]",
    "X ~ N(100, 15^2). Find P(X > 130)",
    "X ~ N(5, 4). Find the mean of X",
    "Show that the sum of 1/n^2 from n=1 to infinity converges and find its sum",
    "Solve cos²x + sin x = 1 on [0, 2π]",
    "Integrate sin x e^x",
    r"Solve \frac{dy}{dx} = \sin x",
])
def test_ordinary_questions_are_still_read(question):
    assert not not_verified(question)


def test_average_value_and_standard_deviation():
    assert parse_problem("X ~ N(100, 15^2). Find P(X > 130)").params["parameters"] == ["100", "15"]
    assert parse_problem("4th order Taylor expansion of e^x about 0").order == 5


@pytest.mark.parametrize(("question", "answer"), [
    ("Solve x^2 = 9 with x positive", "x = 3"),
    ("Solve x^2 = 9 where x must be negative", "x = -3"),
    ("Find a positive number x such that x^2 = 9", "x = 3"),
    ("Solve x^2 = b with b positive for x", "x = -sqrt(b); x = sqrt(b)"),
    ("Find the sum of the series 1/n^2 from n=1 to infinity", "pi**2/6"),
    ("∫₀^2π sin²x dx", "pi"),
])
def test_further_wordings(question, answer):
    result = solve(question)
    assert (result.status, result.answer["text"]) == ("verified", answer)


@pytest.mark.parametrize("question", [
    r"\int_0^1 \int_0^x y \, dy \, dx",
    "Find the determinant of 2 [[1, 2], [3, 4]]",
    "Find the minimum of x^2 + x where x is positive",
])
def test_a_second_integral_a_factor_and_a_sign_are_not_lost(question):
    assert not_verified(question)
