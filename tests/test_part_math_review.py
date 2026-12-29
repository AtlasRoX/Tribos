"""Questions the second review of the solvers asked and got a wrong answer, no answer or a false alarm for."""
from __future__ import annotations

import asyncio
import time
from types import SimpleNamespace

import numpy as np
import pytest
import sympy as sp

from tribos.agentic.engineering_loop import calculator_guide
from tribos.agents.entity_lexicon import find_offline_quantities
from tribos.axiom.agent import solve_math_problem
from tribos.axiom.analysis import axiom_nintegrate
from tribos.axiom.engine import axiom_linalg, axiom_solve
from tribos.axiom.problem import parse_problem
from tribos.axiom.safe_expr import quantity_letters
from tribos.axiom.verifier import _verify_linalg
from tribos.dynamis import stepping
from tribos.dynamis.engine import dynamis_root_find, dynamis_simulate_ode
from tribos.engcalc.core import _choice_word, support_kind
from tribos.physis.units import check_dimensional_homogeneity
from tribos.verify.math_claims import audit_answer
from tribos.verify.verifier import TribosVerifier


def _solve(question: str) -> SimpleNamespace:
    run = asyncio.run(solve_math_problem(question))
    return SimpleNamespace(status=run.status, text=str(run.answer.get("text")))


# -- Matrices ------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize(("question", "part"), [
    ("Find the eigenvalues of [[1,2,3],[4,5,6],[7,8,10]]", "16.7074933161"),
    ("Find the inverse of [[1.5,2],[3,4.1]]", "27.3333333333333"),
    ("Solve [[1.5,2],[3,4.1]] x = [1, 2.2]", "-2.0000"),
    ("Find the null space of [[0.1,0.2],[0.2,0.4]]", "-2.0000"),
    ("characteristic polynomial of [[1.5,2],[3,4.1]]", "0.15"),
])
def test_a_matrix_with_rounded_results_passes_its_own_check(question: str, part: str) -> None:
    run = _solve(question)
    assert run.status == "verified" and part in run.text


def test_eigenvalues_of_a_stiff_matrix_stay_apart() -> None:
    run = axiom_linalg([["1e10", 1, 0], [1, 2, 1], [0, 1, 3]], "eigen")
    values = [float(e["eigenvalue"]) for e in run["result"]]
    assert values == pytest.approx([1.38196601118, 3.61803398872, 1e10]) and run["verified"]
    assert [e["multiplicity"] for e in run["result"]] == [1, 1, 1]


def test_a_repeated_eigenvalue_without_a_short_form_counts_twice() -> None:
    block = [[0, 1, 0], [0, 0, 1], [1, 1, 0]]
    matrix = [[*row, 0, 0, 0] for row in block] + [[0, 0, 0, *row] for row in block]
    run = axiom_linalg(matrix, "eigen")
    assert run["verified"] and [(e["multiplicity"], len(e["eigenvectors"])) for e in run["result"]] == [(2, 2)] * 3


def test_a_wrong_small_eigenvalue_of_a_stiff_matrix_is_refuted() -> None:
    question = "Find the eigenvalues of [[10000000000,1,0],[1,2,1],[0,1,3]]"
    spec, args = parse_problem(question), {"matrix": [[10000000000, 1, 0], [1, 2, 1], [0, 1, 3]], "operation": "eigen"}
    data = axiom_linalg(**args)
    assert _verify_linalg(spec, args, data).status == "verified"
    data["result"][0]["eigenvalue"] = "1.5"
    assert _verify_linalg(spec, args, data).status == "refuted"


# -- Equations -----------------------------------------------------------------------------------------------------


def test_a_quartic_without_a_short_form_is_solved_quickly() -> None:
    begun = time.monotonic()
    run = _solve("Solve x^4 + x + 1 = 0")
    assert run.status == "verified" and "0.727136" in run.text and time.monotonic() - begun < 45
    assert axiom_solve("x^4 - 10*x^2 + 1 = 0", "x")["solutions"][0]["x"].count("sqrt")  # one with a short form keeps it


def test_an_absolute_value_equation_is_fully_checked() -> None:
    run = _solve("Solve |x-3| = 5 for x")
    assert run.status == "verified" and run.text == "x = -2; x = 8"


@pytest.mark.parametrize("question", ["Solve PV = nRT for T", "Solve Q = mcT for T"])
def test_an_unknown_inside_a_run_of_letters_is_not_answered_with_no_solutions(question: str) -> None:
    assert parse_problem(question).kind != "solve"
    assert parse_problem("Solve P*V = n*R*T for T").variable == "T"


@pytest.mark.parametrize(("equation", "letters"), [
    ("z*I = 3 + 4*I", set()), ("z*I = 5", set()), ("2*I*z = 6 - 2*I", set()),
    ("V*I = 100", {"I"}), ("P = V*I", {"I"}), ("V = I*(R + r)", {"I"}), ("I*R = 12", {"I"}),
])
def test_the_imaginary_unit_and_a_current_are_told_apart(equation: str, letters: set[str]) -> None:
    assert set(quantity_letters(equation)) == letters


# -- Integrals -----------------------------------------------------------------------------------------------------


@pytest.mark.parametrize(("integrand", "low", "up", "value"), [
    ("x**(-0.98)", "0", "1", 50.0), ("(x-2)**(-0.9)", "2", "3", 10.0), ("x**(-0.9)*exp(-x)", "0", "oo", float(sp.gamma(0.1))),
])
def test_a_steep_end_with_a_finite_area(integrand: str, low: str, up: str, value: float) -> None:
    run = axiom_nintegrate(integrand, low, up)
    assert run["value"] == pytest.approx(value, rel=1e-9) and run["verified"]


@pytest.mark.parametrize(("integrand", "up"), [("1/x", "1"), ("1/(x*log(x))", "1/2"), ("x**(-1.02)", "1")])
def test_a_steep_end_without_a_finite_area(integrand: str, up: str) -> None:
    with pytest.raises(ValueError, match="does not converge"):
        axiom_nintegrate(integrand, "0", up)


# -- Beams, units and quantities -----------------------------------------------------------------------------------


@pytest.mark.parametrize(("words", "kind"), [
    ("cantilever, fixed (built-in) at the wall", "cantilever"), ("cantilever beam clamped at x=0 (fixed support)", "cantilever"),
    ("fixed (built-in)", "cantilever"), ("fixed-free ends", "cantilever"), ("fixed-fixed", "fixed_fixed"),
    ("both ends clamped", "fixed_fixed"), ("fixed at each end", "fixed_fixed"), ("propped cantilever", "propped_cantilever"),
    ("fixed-pinned", "propped_cantilever"),
])
def test_two_words_for_one_support_are_not_two_ends(words: str, kind: str) -> None:
    assert support_kind(_choice_word(words)) == kind


def test_the_guide_names_every_beam_support() -> None:
    line = next(row for row in calculator_guide().splitlines() if row.startswith("beam:"))
    assert "fixed_fixed" in line and "propped_cantilever" in line


@pytest.mark.parametrize("equation", ["F = m2*g", "m2*g = T", "m2 = 5 kg"])
def test_the_second_mass_is_no_square_metre(equation: str) -> None:
    with pytest.raises(ValueError, match="variables"):
        check_dimensional_homogeneity(equation)


@pytest.mark.parametrize("equation", ["Pa = N/m2", "J = kg*m2/s2", "m3/s = L/min", "kg/m3 = g/cm3"])
def test_powers_written_without_a_sign_stay_units(equation: str) -> None:
    assert check_dimensional_homogeneity(equation)["compatible"]


@pytest.mark.parametrize(("text", "unit"), [
    ("c = 4180 J/kg K", "J/kg K"), ("R = 8.314 J/mol K", "J/mol K"), ("k = 45 W/m-K", "W/m-K"), ("h = 25 W/m2-K", "W/m2-K"),
    ("h = 25 W/m^2.K", "W/m^2.K"), (r"T = $20^\circ$C", "°C"), (r"a $90^\circ$ bend", "°"), ("q = 5 W/m2. Keep it", "W/m2"),
])
def test_a_unit_is_read_to_its_end(text: str, unit: str) -> None:
    assert [q["units"] for q in find_offline_quantities(text)] == [unit]


# -- The repeat with a tolerance that fits small states ------------------------------------------------------------


def test_the_repeat_for_small_states_is_bounded_in_time(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(stepping, "_FREE_SECONDS", 0.2)

    def run(atol: object, counted: object) -> tuple[str, np.ndarray]:
        step = counted(lambda t, y: time.sleep(0.001))  # type: ignore[operator]
        fitted = np.ndim(atol) > 0
        for _ in range(3000 if fitted else 64):
            step(0.0, None)
        return "fitted" if fitted else "first", np.array([1.0, 1e-9])

    begun = time.monotonic()
    assert stepping.sized_tolerances(run)[0] == "first"
    assert time.monotonic() - begun < 2.5


def test_a_state_that_is_only_rounding_error_needs_no_repeat() -> None:
    runs: list[object] = []

    def run(atol: object, counted: object) -> tuple[str, np.ndarray]:
        runs.append(atol)
        return "done", np.array([300.0, 1e-14])

    stepping.sized_tolerances(run)
    assert len(runs) == 1


def test_a_quantity_without_a_value_is_named_by_the_root_finder() -> None:
    with pytest.raises(ValueError, match="K has no value"):
        dynamis_root_find(["48 - R*2 - K*w", "R - 0.5"], {"w": 300.0, "R": 0.7}, {})


# -- The check of a written answer: a motor that starts, warms up and stops -----------------------------------------

_MOTOR = ("A DC motor on V = 48 V turns a load of 1.2 N*m. Its winding resistance is R(T) = 0.50 ohm*(1 + 0.00393*(T - 20)). Find the "
          "electrical energy taken in 600 s, the final speed and the efficiency.")


@pytest.mark.parametrize("statement", [
    r"$$L\frac{di}{dt}=V-Ri,\quad i(0)=0$$ Integrating from $i=0$ with $V=48$ gives $$E=\int_0^{600} V i\,dt\approx 3.049\times10^5\ \text{J}.$$",
    r"$\omega\approx 333.2\ \text{rad/s}$ at the end. $$J\frac{d\omega}{dt}=-T_L-b\omega,\quad \omega(0)\approx 335.4\ \text{rad/s}.$$",
    r"$$\frac{dT}{dt}=\frac{R(T)i^2}{C}$$ While cold, $R=0.5098\ \Omega$. In the warm steady state $R\approx 0.757\ \Omega$.",
    r"$$\eta\approx\frac{1.2\times 333.2}{48\times 10.56}\approx 0.7892$$",
])
def test_right_statements_about_changing_quantities_are_no_contradiction(statement: str) -> None:
    assert [c.text for c in audit_answer(statement, _MOTOR, {}).claims if c.status == "failed"] == []


@pytest.mark.parametrize("statement", [r"$$\eta\approx\frac{1.2\times 333.2}{48\times 10.56}\approx 0.812$$", r"$R = 48/10 = 5.8\ \Omega$"])
def test_wrong_statements_are_still_found(statement: str) -> None:
    assert [c.text for c in audit_answer(statement, _MOTOR, {}).claims if c.status == "failed"]


# -- State values of an answer against the run ---------------------------------------------------------------------


def _speed_check(sentence: str, roots: dict[str, float] | None = None) -> tuple[int, int]:
    run = dynamis_simulate_ode({"omega": "(48 - 0.14*omega)/0.05"}, {"omega": 330.0}, (0, 2), units={"omega": "rad/s", "t": "s"})
    results = {"run": SimpleNamespace(success=True, tool_name="dynamis_simulate_ode", data=run)}
    if roots:
        results["root"] = SimpleNamespace(success=True, tool_name="dynamis_root_find", data={"roots": roots})
    return TribosVerifier()._check_simulation_values(sentence, results, [], [], [], "Which voltage gives exactly 3000 rpm in the steady state?")


def test_the_speed_the_question_gives_in_rpm_is_no_wrong_result() -> None:
    assert _speed_check(r"For $\omega = 314.16$ rad/s the voltage is 45.66 V.")[1] == 0
    assert _speed_check(r"The speed reaches $\omega = 290.00$ rad/s.")[1] == 1


def test_a_value_that_a_root_search_found_is_no_wrong_result() -> None:
    assert _speed_check(r"With 44 V, $\omega = 290.00$ rad/s.", {"omega": 290.0013})[1] == 0
