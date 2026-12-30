"""Findings of the last review of the axiom engine: E-axiom-1, 2, 8 and 12."""

from __future__ import annotations

import asyncio

import pytest
import sympy as sp

from tribos.axiom.agent import HybridPolicy, MathAgentConfig, solve_math_problem
from tribos.axiom.engine import axiom_calculus, axiom_dsolve, axiom_solve, leibniz_to_primes, safe_parse_expr
from tribos.axiom.problem import parse_problem
from tribos.axiom.safe_expr import refuse_glued_variable, separate_greek, separate_unknown


def solved(question: str) -> tuple[str, str]:
    config = MathAgentConfig()
    result = asyncio.run(solve_math_problem(question, policy=HybridPolicy(None, config), config=config))
    return str(result.status), str((result.answer or {}).get("text"))


# E-axiom-1: a Greek letter with an index in braces

@pytest.mark.parametrize("text, name", [
    ("σ_{max}/2", "sigma_max"), (r"\sigma_{max}/2", "sigma_max"), ("θ_{1} + 1", "theta_1"), ("μ_{0}*3", "mu_0"), ("δ_{ij}", "delta_ij"),
    ("σ_θ", "sigma_theta"), (r"\sigma_\theta/2", "sigma_theta"), ("v_θ + 1", "v_theta"), ("ε_{θθ}", "epsilon_thetatheta"), ("τ_rθ", "tau_rtheta"),
    ("τ_{rθ}", "tau_rtheta"), ("v_{θ}", "v_theta")])
def test_greek_letter_with_an_index_in_braces(text, name):
    assert {s.name for s in safe_parse_expr(text).free_symbols} == {name}


def test_a_greek_name_never_ends_in_an_underscore():
    assert separate_greek("Σ_{n=1}^∞ 1/n") == "Σ_{n=1}^∞ 1/n"
    assert separate_greek("σ_{max}") == "σ_max"


@pytest.mark.parametrize("question", [
    r"What is the maximum bending stress \sigma_{max} in a simply supported beam under a central load P?",
    r"Explain what \mu_{0} means in electromagnetism", "Explain the sum Σ_{n=1}^∞ 1/n²", "Σ_x", "π_", "The tensor δ_{ij} σ_{kl}"])
def test_questions_with_an_indexed_greek_letter_are_read(question):
    parse_problem(question)


def test_the_answer_check_does_not_crash_on_an_indexed_greek_letter():
    from tribos.verify.verifier import TribosVerifier

    TribosVerifier().verify_response(r"What is the maximum bending stress \sigma_{max} in a beam?", "The maximum stress is at midspan.", {})


# E-axiom-2: products of two letters that hold the unknown

@pytest.mark.parametrize("question, right", [
    ("Solve dy/dx = xy", "C1*exp(x**2/2)"), ("Solve dy/dx = ky", "C1*exp(k*x)"), ("Solve dN/dt = -kN", "C1*exp(-k*t)"),
    ("Solve dv/dt = g - kv", "C1*exp(-k*t) + g/k"), ("Solve L dI/dt + RI = V, I(0) = 0", "V/R - V*exp(-R*t/L)/R"),
    ("Solve ax^2 + bx + c = 0 for x", "x = (-b - sqrt(-4*a*c + b**2))/(2*a)"), ("Solve x^2 + kx = 0 for x", "x = 0; x = -k"),
    ("Solve dT/dt = -k(T - Ta)", "C1*exp(-k*t) + Ta"), ("Solve x'' + x = cos(wt)", "cos(t*w)/(w**2 - 1)"),
    ("Solve y'' + y = sin(wt)", "sin(t*w)/(w**2 - 1)"), ("Differentiate ax^2 + bx + c", "2*a*x + b"),
    ("Differentiate x sin(kx) with respect to x", "k*x*cos(k*x) + sin(k*x)"), ("Integrate 1/(ax + b)", "log(a*x + b)/a"),
    ("Find the limit of (e^{ax} - 1)/x as x -> 0", "a")])
def test_glued_products_of_a_question(question, right):
    status, text = solved(question)
    assert status == "verified" and right in text


def test_logistic_equation():
    status, text = solved("Solve dP/dt = rP(1 - P/K)")
    assert status == "verified"
    t, r, k, c = sp.symbols("t r K C1")
    p = safe_parse_expr(text.split("=", 1)[1])
    assert sp.simplify(sp.diff(p, t) - r * p * (1 - p / k)) == 0 and c in p.free_symbols


@pytest.mark.parametrize("call", [
    lambda: axiom_dsolve("dy/dx = xy"), lambda: axiom_dsolve("dy/dx = ky"), lambda: axiom_dsolve("N' = -kN", "N(t)"),
    lambda: axiom_dsolve("I' = V - RI", "I(t)"), lambda: axiom_dsolve("y'' + y = sin(wt)", "y(t)"),
    lambda: axiom_solve("ax^2 + bx + c = 0", "x"), lambda: axiom_solve("x^2 + kx = 0", "x"), lambda: axiom_solve(["x + y = 3", "xy = 2"]),
    lambda: axiom_calculus("x*exp(-ax)", "integrate", "x"), lambda: axiom_calculus("x*exp(-ax)", "diff", "x"),
    lambda: axiom_calculus("x + sin(kx)", "limit", "x", point="0")])
def test_the_tools_refuse_a_glued_unknown(call):
    with pytest.raises(ValueError, match="was read as one name"):
        call()


@pytest.mark.parametrize("equation, unknown, right", [
    ("T = Tc + dT", "T", "Tc + dT"), ("Q = m*c*(T - Tc)", "T", "Q/(c*m) + Tc"), ("E = KE + PE", "E", "KE + PE"), ("V = Vin + Vs", "V", "Vin + Vs"),
    ("m*g = kx*x", "x", "g*m/kx")])
def test_an_index_behind_the_unknown_is_a_quantity_and_named_in_the_result(equation, unknown, right):
    result = axiom_solve(equation, unknown)
    assert result["verified"] and sp.simplify(safe_parse_expr(result["solutions"][0][unknown]) - safe_parse_expr(right)) == 0
    assert "one quantity each" in result["note"]


@pytest.mark.parametrize("text, unknowns, out", [
    ("ax^2 + bx + c", "x", "a*x^2 + b*x + c"), ("rP(1 - P/K)", "P", "r*P*(1 - P/K)"), ("-3rN", "N", "-3*r*N"), ("5 kN + 2kN - kN", "N", "5 kN + 2kN - k*N"),
    ("m x'' + cx' + kx", "x", "m x'' + c*x' + k*x"), ("kx*x", "x", "kx*x"), ("1/kx", "x", "1/kx"), ("e^kx", "x", "e^kx"), ("sin kx", "x", "sin kx"),
    ("T - Tc", "T", "T - Tc"), ("KE + E", "E", "KE + E"), ("f if f", "f", "f if f"), ("ln(x) + pi", "x", "ln(x) + pi"), ("xy + y", "x", "x*y + y"),
    ("x + xy", "x", "x + xy")])
def test_which_names_are_products(text, unknowns, out):
    assert separate_unknown(text, set(unknowns)) == out


def test_an_index_that_is_a_symbol_of_the_text_is_not_guessed():
    assert refuse_glued_variable({"T", "Tc", "Q"}, "T", "Q - T + Tc") == ["Tc"]
    with pytest.raises(ValueError):
        refuse_glued_variable({"T", "Tc", "c"}, "T", "c + T + Tc")


# E-axiom-8: d/dx of a formula is no differential equation

def test_derivative_operator_in_front_of_a_formula():
    for text in ("d/dx sin(x) = cos(x)", "d/dx x^3 = 3x^2", "d/dx ln(x)", "d/dx e^x"):
        assert leibniz_to_primes(text) == text
    assert leibniz_to_primes("d/dx y = 3y") == "y' = 3y" and leibniz_to_primes("d/dt gamma = 3") == "gamma' = 3"


@pytest.mark.parametrize("question, holds", [
    ("Show that d/dx sin(x) = cos(x)", True), ("Show that d/dx tan(x) = sec^2(x)", True), ("Verify that d/dx x^3 = 3x^2", True),
    ("Show that d^2/dx^2 sin(x) = -sin(x)", True), ("Verify that d/dx x^3 = 4x^2", False)])
def test_a_stated_derivative_is_checked(question, holds):
    status, text = solved(question)
    assert status == "verified" and ("NOT an identity" in text) is not holds


# E-axiom-12: a rearranged formula with a root

@pytest.mark.parametrize("question, right", [
    ("Solve T = 2π sqrt(L/g) for L", "L = T**2*g/(4*pi**2)"), ("Solve omega = sqrt(k/m) for m", "m = k/omega**2")])
def test_a_formula_with_a_root_holds_for_positive_quantities(question, right):
    assert solved(question) == ("partially_verified", right)


def test_a_root_of_the_wrong_sign_is_not_accepted():
    status, text = solved("Solve p = -2*sqrt(q) for q")
    assert "q = " not in text
