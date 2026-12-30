"""Symbolic mathematics: products written without a sign, conditions on the unknown, sums and distributions with many terms,
LaTeX and Leibniz notation, impulses and curved coordinates."""

from __future__ import annotations

import asyncio
import json
import math

import mpmath
import pytest
import sympy as sp
from scipy import stats

from tribos.axiom.agent import HybridPolicy, MathAgentConfig, solve_math_problem
from tribos.axiom.analysis import axiom_nintegrate, axiom_transform, axiom_vector_calculus
from tribos.axiom.discrete import axiom_number_theory, axiom_probability, calcula_statistics
from tribos.axiom.engine import axiom_calculus, axiom_dsolve, axiom_latex, axiom_solve, safe_parse_expr
from tribos.axiom.problem import normalize_math_text, parse_problem


def _solved(question: str):
    cfg = MathAgentConfig()
    run = asyncio.run(solve_math_problem(question, policy=HybridPolicy(None, cfg), config=cfg))
    return run.status, (run.answer or {}).get("text") or ""


def _same(text: str, other: str) -> bool:
    return sp.simplify(safe_parse_expr(text) - safe_parse_expr(other)) == 0


# --- the asked variable is no factor of the inequality ----------------------------------------------------------------

ASKED = ["Find all {v} such that {q}", "Find all real {v} such that {q}", "Which {v} satisfy {q}?", "Determine {v} such that {q}",
         "Find all {v} so that {q}", "Which real numbers {v} satisfy {q}?", "Find {v}, {q}", "Find the {v} for which {q}", "Find all {v} with {q}",
         "Find {v} if {q}", "Find {v} where {q}", "Determine all real numbers {v} satisfying {q}", "For which {v} is {q}?", "Solve {q}"]


@pytest.mark.parametrize("wording", ASKED)
@pytest.mark.parametrize("var", ["x", "t"])
def test_the_asked_variable_is_not_multiplied_into_an_inequality(wording, var):
    spec = parse_problem(wording.format(v=var, q=f"{var}^2 < 9"))
    assert (spec.kind, spec.expression, spec.variable) == ("inequality", f"{var}^2 < 9", var)


@pytest.mark.parametrize(("question", "answer"), [
    ("Find all x such that x^2 < 9", "(-3, 3)"), ("Find x such that 2x + 1 > 5", "(2, oo)"), ("Find t such that t^2 > 4", "(-oo, -2) ∪ (2, oo)"),
    ("Find x such that x (x-1) > 0", "(-oo, 0) ∪ (1, oo)"),  # a factor that belongs to the inequality stays
])
def test_the_set_of_an_inequality(question, answer):
    assert _solved(question) == ("verified", answer)


@pytest.mark.parametrize("question", ["Find all integers x such that x^2 < 9", "Find all positive x such that x^2 < 9"])
def test_a_smaller_set_than_the_real_numbers_is_not_passed_over(question):
    status, _ = _solved(question)
    assert status == "unverified"


# --- products next to a Greek letter ----------------------------------------------------------------------------------


@pytest.mark.parametrize(("text", "plain"), [
    ("πr²", "pi*r^2"), ("2πr", "2*pi*r"), ("4πr³/3", "4*pi*r^3/3"), ("2πft", "2*pi*f*t"), ("αx²", "alpha*x^2"), ("ω0t", "omega0*t"),
    ("πd²/4", "pi*d^2/4"), ("mω²", "m*omega^2"), ("ρgh", "rho*g*h"), ("α₁x", "alpha1*x"), ("σₓt", "sigma_x*t"), ("sinωt", "sin(omega*t)"),
    ("sin2θ", "sin(2*theta)"), ("sinθcosθ", "sin(theta)*cos(theta)"), ("2πsin(x)", "2*pi*sin(x)"), ("Q/(4πε₀r²)", "Q/(4*pi*epsilon0*r^2)"),
    ("ΔT*c", "DeltaT*c"), ("σmax*A", "sigmamax*A"), ("τxy*2", "2*tauxy"), ("μ0", "mu0"), ("π(r+1)", "pi*(r+1)"), ("γx", "gamma*x"),
    ("n₁sinθ₁", "n1*sin(theta1)"), ("n₁sin(θ₁)", "n1*sin(theta1)"), ("n1sinθ", "n1*sin(theta)"), ("μ₀I/(2πr)", "mu0*I/(2*pi*r)"), ("x₁x₂", "x1*x2"),
    ("P₁V₁", "P1*V1"), ("log₂x", "log2(x)"), ("½ρv²", "rho*v^2/2"), ("2½x", "5*x/2"), ("2ζω", "2*zeta*omega"),
])
def test_a_product_next_to_a_greek_letter(text, plain):
    names = {"gamma": sp.Symbol("gamma"), "zeta": sp.Symbol("zeta")}
    assert safe_parse_expr(text) == safe_parse_expr(plain, local_dict=names)


@pytest.mark.parametrize("text", ["1/2πf", "ω/2π", "e^iωt", "x^2π"])
def test_a_product_after_a_slash_or_a_power_is_not_guessed(text):
    with pytest.raises(ValueError, match="brackets"):
        safe_parse_expr(text)
    assert parse_problem(f"Solve f = {text} for f").kind == "unknown"


def test_a_name_that_is_defined_stays_whole():
    assert safe_parse_expr("σy*2", local_dict={"sigmay": sp.Symbol("sigmay")}) == 2 * sp.Symbol("sigmay")


def test_derivatives_and_integrals_with_greek_letters():
    assert axiom_calculus("πr²", "diff", variable="r")["result"] == "2*pi*r"
    assert axiom_calculus("πr²", "integrate", variable="r", lower="0", upper="1")["result"] == "pi/3"
    assert _same(axiom_calculus("sin(2πft)", "diff", variable="t")["result"], "2*pi*f*cos(2*pi*f*t)")
    for question, answer in {"Differentiate πr² with respect to r": "2*pi*r", "Integrate 2πr from 0 to R": "pi*R**2",
                             "Integrate 2πrdr from 0 to 3": "9*pi", "Differentiate ω²t with respect to t": "omega**2"}.items():
        status, text = _solved(question)
        assert status == "verified" and _same(text, answer), question
    assert _solved("Solve P = ρgh for h") == ("verified", "h = P/(g*rho)")
    assert _solved("Solve πr² = 10")[1].startswith("r = ")
    assert _solved("Differentiate μ₀I/(2πr) with respect to r") == ("verified", "-I*mu0/(2*pi*r**2)")
    assert _solved("Differentiate e^(-ζω₀t) with respect to t") == ("verified", "-omega0*zeta*exp(-omega0*t*zeta)")


def test_the_quantity_that_is_asked_for_is_the_one_solved_for():
    assert _solved("Solve P₁V₁ = P₂V₂ for V₂") == ("verified", "V2 = P1*V1/P2")
    assert parse_problem("Solve P1V1 = P2V2 for V2").kind == "unknown"  # it was solved for the name P1V1


@pytest.mark.parametrize(("text", "variable"), [("exp(-rt)", "t"), ("sin(omegat)", "t"), ("omega0t", "t"), ("xy", "x")])
def test_a_variable_inside_a_name_is_said(text, variable):
    with pytest.raises(ValueError, match="one name"):
        axiom_calculus(text, "diff", variable=variable)
    with pytest.raises(ValueError, match="one name"):
        axiom_solve(f"P = {text}", variable)


def test_a_name_that_only_holds_the_letter_is_a_constant():
    for text in ("theta", "tau", "total", "R_t", "eta*k"):
        assert axiom_calculus(text, "diff", variable="t")["result"] == "0", text


# --- names of functions -----------------------------------------------------------------------------------------------


@pytest.mark.parametrize(("text", "derivative"), [
    ("Ei(x)", "exp(x)/x"), ("Si(x)", "sin(x)/x"), ("Ci(x)", "cos(x)/x"), ("Gamma(x)", "gamma(x)*polygamma(0,x)"), ("Γ(x)", "gamma(x)*polygamma(0,x)"),
])
def test_the_special_functions_are_functions(text, derivative):
    found = axiom_calculus(text, "diff", variable="x")
    assert found["verified"] and sp.N((safe_parse_expr(found["result"]) - safe_parse_expr(derivative)).subs(sp.Symbol("x"), sp.Rational(7, 5))) == pytest.approx(0, abs=1e-12)


@pytest.mark.parametrize("text", ["u(t)", "u(t-2)", "H(x)", "H(x-1)", "W(x)", "f(x)", "φ(x)", "E(x)", "I(t)"])
def test_a_name_in_front_of_a_variable_alone_is_not_a_factor(text):
    with pytest.raises(ValueError, match="function of"):
        safe_parse_expr(text)


@pytest.mark.parametrize("text", ["W*(1+a)", "H*(T-Ts)", "omega*(t-1)", "a*(x-1)", "x*(x+1)", "Ci*x", "Gamma*2", "beta*x"])
def test_other_products_with_a_bracket_stay(text):
    x, a, T, Ts, t = sp.symbols("x a T Ts t")
    first = sp.Symbol(text.split("*")[0])
    rest = {"(1+a)": 1 + a, "(T-Ts)": T - Ts, "(t-1)": t - 1, "(x-1)": x - 1, "(x+1)": x + 1, "x": x, "2": 2}[text.split("*")[1]]
    assert safe_parse_expr(text.replace("*(", "(")) == first * rest


def test_a_defined_function_is_its_formula():
    from tribos.axiom.verifier import verify

    spec = parse_problem("Let f(x) = x^2 + 1. Prove that f(x) - x^2 = 1.")
    assert verify(spec, "axiom_verify_identity", {"lhs": "f(x) - x^2", "rhs": "1"}, {"equivalent": True}).status == "verified"
    assert verify(spec, "axiom_verify_identity", {"lhs": "x^2 + 2 - x^2", "rhs": "1"}, {"equivalent": True}).status != "verified"
    assert _solved("Find the zeros of f(x) = x^2 - 4") == ("verified", "x = -2; x = 2")


@pytest.mark.parametrize("question", ["Solve T(n) = 5", "Solve foo(x) = 5", "Solve 5 = foo(x)", "Find x if g(x) = 2"])
def test_one_side_of_an_equation_is_not_solved(question):
    assert parse_problem(question).kind == "unknown"


def test_the_unit_step_of_a_laplace_transform():
    found = axiom_transform("u(t)", "laplace")
    assert (found["result"], found["verified"]) == ("1/s", True) and "unit step" in found["verification"]
    assert axiom_transform("(t-1)*u(t-1)", "laplace")["result"] == "exp(-s)/s**2"
    assert _solved("Laplace transform of u(t-2)") == ("verified", "exp(-2*s)/s")


# --- one-sided conditions on the unknown ------------------------------------------------------------------------------


@pytest.mark.parametrize(("condition", "answer"), [
    (" for x > 2", "x = 3"), (" for x >= 2", "x = 2; x = 3"), (" with x < 3", "x = 2"), (" if x <= 2.5", "x = 2"), (", x > 2", "x = 3"),
    (" where x > 5/2", "x = 3"), (" for 2 < x", "x = 3"), (" where x is greater than 2", "x = 3"), (" with x at most 2", "x = 2"), (" for x > 4", "no solutions"),
    (" and x < 3", "x = 2"), (" on x > 2", "x = 3"), (" assuming x > 2", "x = 3"), (", x ≠ 7", "x = 2; x = 3"), (" for x > 0 and x < 3", "x = 2"),
])
def test_a_one_sided_condition_is_kept(condition, answer):
    assert _solved(f"Solve x^2 - 5x + 6 = 0{condition}") == ("verified", answer)


@pytest.mark.parametrize(("question", "answer"), [
    ("Solve x^2 = 4 where x > 1", "x = 2"), ("Solve x^2 = 4, x < 0", "x = -2"), ("Solve x^2 = 2 for x > 0", "x = sqrt(2)"),
    ("Find the positive root of x^2 = 4", "x = 2"), ("Find the negative solution of t^2 = 9", "t = -3"), ("Find all x > 1 such that x^2 = 4", "x = 2"),
    ("Given that x > 1, solve x^2 = 4", "x = 2"), ("Solve |x - 3| = 5 for x < 0", "x = -2"),
])
def test_solutions_outside_the_condition_are_left_out(question, answer):
    assert _solved(question) == ("verified", answer)


@pytest.mark.parametrize("question", [
    "Solve x^2 - x = 0 for x > a", "Solve a*x = 4 for x > 2", "Solve x + y = 3, x*y = 2 for x > 1", "Solve x^2 = 4, x != 2",
    "Solve x^2 = 9 with positive integer x > 4", "Solve A = πr² for r > 0",
])
def test_a_condition_that_cannot_be_used_is_not_passed_over(question):
    assert _solved(question)[0] != "verified"


def test_a_condition_with_a_constant_does_not_change_the_equation():
    assert parse_problem("Solve sin(x) = 1 for x > pi/2").expression == "sin(x) = 1"
    status, text = _solved("Solve cos(x) = x for x > 0.5")
    assert status == "partially_verified" and text.startswith("x = 0.739085")


# --- absolute values --------------------------------------------------------------------------------------------------


@pytest.mark.parametrize(("question", "answer"), [
    ("Find the derivative of x|x| at x = 0", "0"), ("Find the slope of y = x|x-1| at x = 2", "3"), ("Find the slope of y = 2|x| at x = 1", "2"),
    ("Find the slope of y = |x||x-1| at x = 2", "3"),
])
def test_a_factor_in_front_of_an_absolute_value(question, answer):
    assert _solved(question) == ("verified", answer)


def test_the_derivative_of_an_absolute_value():
    assert _solved("Differentiate |x| with respect to x") == ("verified", "sign(x)")
    assert _solved("Find the derivative of x|x|") == ("verified", "x*sign(x) + Abs(x)")


def test_a_formula_that_cannot_be_read_is_not_replaced_by_its_point():
    assert _solved("Find the derivative of foo(x) at x = 0")[0] == "failed"
    assert _solved("Find the slope of y = foo(x) at x = 2")[0] == "failed"


# --- distributions with many values -----------------------------------------------------------------------------------


@pytest.mark.parametrize("n", [10, 100, 1000])
def test_the_cdf_of_a_binomial(n):
    found = axiom_probability("binomial", [n, 0.5], "cdf", value=int(0.45 * n))
    assert found["verified"] and found["numeric_value"] == pytest.approx(stats.binom.cdf(int(0.45 * n), n, 0.5), rel=1e-9)


def test_other_discrete_distributions():
    assert axiom_probability("binomial", [10, "1/2"], "cdf", value=3)["result"] == "11/64"
    assert axiom_probability("binomial", [10, "1/2"], "cdf", value=-1)["result"] == "0"
    assert [axiom_probability("bernoulli", ["1/3"], "cdf", value=v)["result"] for v in (0, 1)] == ["2/3", "1"]
    found = axiom_probability("binomial", [10000, 0.5], "probability", lower=4900, upper=5100)
    assert found["verified"] and found["numeric_value"] == pytest.approx(stats.binom.cdf(5100, 10000, 0.5) - stats.binom.cdf(4899, 10000, 0.5), rel=1e-9)
    open_ends = axiom_probability("binomial", [10000, 0.5], "probability", lower=4900, upper=5100, lower_inclusive=False, upper_inclusive=False)
    assert open_ends["numeric_value"] == pytest.approx(stats.binom.cdf(5099, 10000, 0.5) - stats.binom.cdf(4900, 10000, 0.5), rel=1e-9)
    tail = axiom_probability("poisson", [1000], "probability", lower=1010)
    assert tail["verified"] and tail["numeric_value"] == pytest.approx(stats.poisson.sf(1009, 1000), rel=1e-9)
    with pytest.raises(ValueError, match="from 0 to 1"):
        axiom_probability("binomial", [10, 1.5], "mean")


# --- Leibniz notation and LaTeX ---------------------------------------------------------------------------------------


@pytest.mark.parametrize(("equation", "func", "solution"), [
    ("dy/dx = -2*y", "y(x)", "C1*exp(-2*x)"), ("d^2y/dx^2 + y = 0", "y(x)", "C1*sin(x) + C2*cos(x)"), ("d²y/dx² + y = 0", "y(x)", "C1*sin(x) + C2*cos(x)"),
    (r"\frac{dy}{dx} = -2y", "y(x)", "C1*exp(-2*x)"), (r"\frac{d^2y}{dx^2} = -4y", "y(x)", "C1*sin(2*x) + C2*cos(2*x)"), ("d/dx(y) = x", "y(x)", "C1 + x**2/2"),
    ("dT/dt = -k*(T-T_a)", "T(t)", "C1*exp(-k*t) + T_a"), ("dθ/dt = -θ", "θ(t)", "C1*exp(-t)"), ("2dy/dx = x*y", "y(x)", "C1*exp(x**2/4)"),
])
def test_leibniz_notation(equation, func, solution):
    found = axiom_dsolve(equation, func)
    assert found["verified"] and _same(found["rhs"], solution)


@pytest.mark.parametrize(("equation", "said"), [("dz/dx = y", "derivative of z"), ("dy/dt = y", "variable t"), ("d^2y/dx = y", "orders")])
def test_a_derivative_of_something_else_is_said(equation, said):
    with pytest.raises(ValueError, match=said):
        axiom_dsolve(equation)


def test_leibniz_notation_in_a_question():
    assert _solved(r"Solve \frac{dy}{dx} = x y, y(0) = 1") == ("verified", "y(x) = exp(x**2/2)")
    assert _solved("Solve dT/dt = -2(T - 20), T(0) = 90") == ("verified", "T(t) = 20 + 70*exp(-2*t)")
    assert _solved("Solve d^2x/dt^2 + 4x = 0, x(0) = 1, x'(0) = 0") == ("verified", "x(t) = cos(2*t)")


@pytest.mark.parametrize(("latex", "plain"), [
    (r"\frac{x^2}{2}", "x**2/2"), (r"\frac12", "1/2"), (r"\sqrt{x+1}", "sqrt(x + 1)"), (r"\sqrt2\cdot\pi", "sqrt(2)*pi"), (r"\sin\theta", "sin(theta)"),
    (r"\frac{\sin(2x)}{\cos x}", "sin(2*x)/cos(x)"), (r"\rho g h", "g*h*rho"), (r"\left(x+1\right)^{2}", "(x + 1)**2"), ("e^{-x}", "exp(-x)"), ("x_{1}+x_{max}", "x_1 + x_max"),
])
def test_latex_in_the_tools(latex, plain):
    assert axiom_latex(latex)["sympy"] == plain


def test_latex_in_the_solver_and_in_calculus():
    assert axiom_solve(r"\frac{x^2}{2} = 8", "x")["solutions"] == [{"x": "-4"}, {"x": "4"}]
    assert axiom_solve(r"\theta^2 = 4", r"\theta")["solutions"] == [{"theta": "-2"}, {"theta": "2"}]
    assert axiom_calculus(r"\sqrt{x}\cdot\pi", "integrate", variable="x", lower="0", upper="1")["result"] == "2*pi/3"
    with pytest.raises(ValueError, match="LaTeX command"):
        axiom_latex(r"\foo x")


def test_squares_of_greek_letters_stay_whole():
    assert normalize_math_text("μ² + 2ν") == "mu^2 + 2ν".replace("ν", "ν") and safe_parse_expr(normalize_math_text("ρ²")) == sp.Symbol("rho") ** 2


# --- long sums and values without a closed form -----------------------------------------------------------------------


@pytest.mark.parametrize(("term", "upper", "value"), [
    ("1/n^2", 5000, math.pi**2 / 6 - float(mpmath.zeta(2, 5001))), ("1/n", 20000, float(mpmath.harmonic(20000))), ("1/n", 100000, float(mpmath.harmonic(100000))),
    ("(-1)^n/n", 1000, sum((-1) ** n / n for n in range(1, 1001))),
])
def test_a_long_sum_has_a_decimal_value(term, upper, value):
    found = axiom_calculus(term, "sum", variable="n", lower="1", upper=str(upper))
    assert found["verified"] and found["numeric_value"] == pytest.approx(value, rel=1e-12) and len(found["result"]) < 25


def test_a_long_sum_in_a_question():
    status, text = _solved("Sum 1/n for n from 1 to 20000")
    assert status == "verified" and float(text) == pytest.approx(float(mpmath.harmonic(20000)), rel=1e-12)


def test_a_long_sum_with_a_formula_stays_exact():
    assert axiom_calculus("n^2", "sum", variable="n", lower="1", upper="5000")["result"] == "41679167500"
    assert axiom_calculus("2^n", "sum", variable="n", lower="1", upper="300")["result"] == str(2**301 - 2)


@pytest.mark.parametrize("term", ["log(1+1/n)", "sin(n)/n", "1/(n*log(n+1))", "(-1)^n"])
def test_a_sum_that_may_not_converge_has_no_value(term):
    found = axiom_calculus(term, "sum", variable="n", lower="1", upper="oo")
    assert found["numeric_value"] is None and not found["verified"] and "no value" in found["verification"]


def test_a_sum_without_a_closed_form_has_a_value_when_two_methods_agree():
    found = axiom_calculus("1/(n^3+n+1)", "sum", variable="n", lower="1", upper="oo")
    assert found["numeric_value"] == pytest.approx(math.fsum(1 / (n**3 + n + 1) for n in range(1, 300000)), abs=1e-10) and not found["verified"]


@pytest.mark.parametrize(("integrand", "lower", "upper", "value"), [
    ("floor(x)", "0", "2.5", 2.0), ("ceiling(x)", "0", "2.5", 4.5), ("Mod(x,1)", "0", "5", 2.5), ("floor(x^2)", "0", "2", 5 - math.sqrt(2) - math.sqrt(3)),
])
def test_an_integral_over_jumps(integrand, lower, upper, value):
    found = axiom_calculus(integrand, "integrate", variable="x", lower=lower, upper=upper)
    assert found["numeric_value"] == pytest.approx(value, rel=1e-12)


def test_an_integral_without_a_value_has_none():
    found = axiom_calculus("exp(sin(x))/x", "integrate", variable="x", lower="0", upper="1")
    assert found["numeric_value"] is None and "does not converge" in found["verification"]


@pytest.mark.parametrize("width", [1e-5, 1e-7])
def test_a_narrow_peak(width):
    found = axiom_nintegrate(f"1/((x-0.5)^2+{width**2:.1e})", "0", "1")
    assert found["verified"] and found["value"] == pytest.approx(2 * math.atan(0.5 / width) / width, rel=1e-9)


# --- transforms, modular powers, coordinates, JSON ----------------------------------------------------------------------


@pytest.mark.parametrize(("transform", "text", "result"), [
    ("inverse_laplace", "s/(s+1)", "DiracDelta(t) - exp(-t)"), ("inverse_laplace", "1", "DiracDelta(t)"), ("inverse_laplace", "1/(s^2+4)", "sin(2*t)/2"),
    ("inverse_laplace", "(s^2+1)/(s+1)", "-DiracDelta(t) + DiracDelta(t, 1) + 2*exp(-t)"), ("inverse_laplace", "exp(-2*s)/s", "Heaviside(t - 2)"),
    ("laplace", "DiracDelta(t)", "1"), ("laplace", "sin(w*t)", "w/(s**2 + w**2)"),
])
def test_impulses_in_a_transform(transform, text, result):
    found = axiom_transform(text, transform)
    assert (found["result"], found["verified"]) == (result, True)


def test_a_wrong_transform_is_not_confirmed():
    from tribos.axiom.analysis import check_laplace

    t, s = sp.Symbol("t", real=True), sp.Symbol("s")
    assert check_laplace(sp.DiracDelta(t) - sp.exp(-t), t, s / (s + 1), s, None)
    assert not check_laplace(-sp.exp(-t), t, s / (s + 1), s, None)
    assert not check_laplace(sp.Heaviside(t - 2), t, 1 / s, s, None)


def test_a_negative_modular_power():
    found = axiom_number_theory("mod_pow", [3, -1], 7)
    assert (found["result"], found["verified"]) == (5, True)
    assert axiom_number_theory("mod_pow", [3, -4], 7)["result"] == pow(pow(3, 4, 7), -1, 7)
    with pytest.raises(ValueError, match="no inverse"):
        axiom_number_theory("mod_pow", [2, -1], 4)


@pytest.mark.parametrize(("operation", "field", "names", "result"), [
    ("laplacian", "r^2", ["r", "theta", "z"], "4"), ("laplacian", "r^2", ["r", "theta", "phi"], "6"), ("laplacian", "1/r", ["r", "theta", "phi"], "0"),
    ("laplacian", "log(r)", ["r", "theta"], "0"), ("gradient", "r*theta", ["r", "theta", "z"], ["theta", "1", "0"]),
    ("divergence", ["r", "0", "z"], ["r", "theta", "z"], "3"), ("divergence", ["r", "0", "0"], ["r", "θ", "φ"], "3"),
    ("curl", ["0", "r", "0"], ["r", "theta", "z"], ["0", "0", "2"]), ("laplacian", "x^2*y", ["x", "y"], "2*y"),
])
def test_vector_calculus_in_curved_coordinates(operation, field, names, result):
    scalar = isinstance(field, str)
    found = axiom_vector_calculus(operation, field if scalar else None, None if scalar else field, names)
    assert (found["result"], found["verified"]) == (result, True)


def test_a_wrong_formula_in_curved_coordinates_is_not_confirmed():
    from tribos.axiom.analysis import check_vector_calculus

    r, theta, z = syms = list(sp.symbols("r theta z"))
    assert not check_vector_calculus("laplacian", r**2, syms, sp.Integer(2))
    assert not check_vector_calculus("divergence", [r, sp.S.Zero, z], syms, sp.Integer(2))


@pytest.mark.parametrize("names", [["r"], ["r", "z"], ["rho", "theta", "phi"], ["theta", "r"]])
def test_coordinates_that_leave_it_open(names):
    with pytest.raises(ValueError, match="not clear"):
        axiom_vector_calculus("laplacian", "r^2", None, names)


def test_curved_coordinates_in_a_question():
    assert _solved("Find the laplacian of r^2 in spherical coordinates") == ("verified", "6")
    assert _solved("Find the laplacian of r^2*sin(theta)") == ("verified", "3*sin(theta)")
    assert _solved("Find the laplacian of r^2")[0] != "verified"


@pytest.mark.parametrize("operation", ["describe", "ttest_1samp", "ttest_ind", "ttest_rel", "linregress", "pearson", "confidence_interval"])
def test_statistics_can_be_written_as_json(operation):
    found = calcula_statistics(operation, [1, 2, 3.5, 4], [2, 1, 3, 5])
    assert json.loads(json.dumps(found))["verified"] is True
