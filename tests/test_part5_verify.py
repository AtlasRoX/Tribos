"""The last findings of the review of the answer checks. Each right statement stands next to a wrong one that is still caught."""

from __future__ import annotations

import pytest

from tribos.verify.math_claims import audit_answer
from tribos.verify.second_values import MAYBE_CASE, case_marks, in_a_label
from tribos.verify.units_audit import audit_units
from tribos.writer.facts import parse_ode_problem

ROPE = "A 3 kg block hangs on a rope. Find the rope force."
LOAD = "A load of 5 N acts. Find the values."


def _statuses(answer: str, question: str = LOAD) -> list[str]:
    return [claim.status for claim in audit_answer(answer, question).claims]


def _passes(answer: str, question: str = LOAD) -> None:
    """Something is confirmed and nothing is called wrong."""
    statuses = _statuses(answer, question)
    assert "failed" not in statuses and "passed" in statuses, (answer, statuses)


def _open(answer: str, question: str = LOAD) -> None:
    statuses = _statuses(answer, question)
    assert "failed" not in statuses and "inconclusive" in statuses, (answer, statuses)


def _fails(answer: str, question: str = LOAD) -> None:
    assert "failed" in _statuses(answer, question), f"nothing was found wrong in {answer!r}"


# ------------------------------------------------------------------------------------- "For ..." and a second value
@pytest.mark.parametrize("words", [
    "For equilibrium,", "For the block, the rope force is", "When the block is at rest,", "For static equilibrium:", "For the 3 kg block,",
    "For a mass of 3 kg, the force is", "For $m = 3$ kg,", r"For $m = 3\ \text{kg}$ the rope force is", "When the rope is taut,",
    "\n\nFor design purposes,",
])
def test_for_does_not_hide_a_second_result(words: str) -> None:
    first = r"$F = 3 \times 9.81 = 29.4\ \text{N}$. "
    _fails(first + words + r" $F = 24.9\ \text{N}$.", ROPE)
    _passes(first + words + r" $F = 29.4\ \text{N}$.", ROPE)


def test_for_goes_on_to_another_case() -> None:
    n = r"\ \text{N}$"
    _passes(rf"$F = 3 \times 9.81 = 29.4{n}. For $m = 5$ kg, $F = 49.1{n}.", ROPE)
    _passes(rf"$F = 3 \times 9.81 = 29.4{n}. For a 5 kg block, $F = 5 \times 9.81 = 49.1{n}.", ROPE)
    for text in (rf"For steel, $F = 10{n}. For aluminium, $F = 20{n}.", rf"For steel, $F = 10{n} and for aluminium, $F = 20{n}."):
        assert audit_units(text)["inconsistent"] == []


def test_a_second_result_with_its_unit_behind_the_formula_is_not_silent() -> None:
    _open(r"$F = 3 \times 9.81 = 29.4$ N. For equilibrium, $F = 24.9$ N.", ROPE)


# ------------------------------------------------------------------------------------------------------------ tables
@pytest.mark.parametrize("table", [
    "| Mass (kg) | Force (N) |\n|---|---|\n| 5 | $5 \\times 9.81 = @$ |",
    "| Item | Force |\n|---|---|\n| 1 | $5 \\times 9.81 = @$ N |",
    "| Span | Force |\n|---|---|\n| 4 m | $5 \\times 9.81 = @$ N |",
])
def test_the_first_column_is_no_result(table: str) -> None:
    _passes(table.replace("@", "49.1"))
    _fails(table.replace("@", "41.9"))


def test_a_result_behind_the_formula_is_compared() -> None:
    table = "| Part | Formula | Force |\n|---|---|---|\n| Rope | $5 \\times 9.81 = 49.05$ | @ |"
    _passes(table.replace("@", "49.05"))
    _fails(table.replace("@", "94.05"))


# ------------------------------------------------------------------------------------------- units that are not SI
@pytest.mark.parametrize(("text", "right", "wrong"), [
    (r"$m = 1200\ \text{kg}$, $v = 72\ \text{km/h}$, $E = \frac{1}{2} m v^2 = @\ \text{kJ}$", "240", "420"),
    ("$m = 1200$ kg, $v = 72$ km/h, $E = \\frac{1}{2} m v^2 = @$ kJ", "240", "420"),
    ("$Q = 30$ L/min, $p = 100$ bar, $P = p Q = @$ kW", "5", "9"),
    ("$Q = 3$ m³/h, $A = 5$ cm², $v = Q/A = @$ m/s", "1.67", "1.76"),
    ("$Q = 36$ m³/h, $D = 100$ mm, $v = \\frac{4Q}{\\pi D^2} = @$ m/s", "1.27", "1.72"),
    ("$F = 100$ N, $\\theta = 30$ °, $F_x = F\\cos\\theta = @$ N", "86.6", "68.6"),
    ("$E = 2$ kWh, $P = 500$ W, $E_2 = E/2 = @$ kWh", "1", "3"),
    ("$P = 1.5$ kW, $T = 8$ h, $E = P T = @$ kWh", "12", "21"),
    ("$E = 2$ eV, $\\lambda = \\frac{1240}{E} = @$ nm", "620", "260"),
])
def test_values_in_other_units_are_put_in_with_their_units(text: str, right: str, wrong: str) -> None:
    _passes(text.replace("@", right))
    _fails(text.replace("@", wrong))


def test_a_number_put_in_without_its_conversion_is_not_confirmed() -> None:
    _open("$v = 72$ km/h, $m = 1200$ kg, $E = \\frac{1}{2} m v^2 = 3110$ kJ")
    _passes("$F = 100$ lbf, $A = 2$ in², $\\sigma = F/A = 50$ psi")


@pytest.mark.parametrize(("text", "right", "wrong"), [
    (r"$n = 3000\ \text{rpm}$, so $\omega = \frac{2\pi n}{60} = @\ \text{rad/s}$", "314", "341"),
    (r"With $T = 50\ \text{N·m}$ and $n = 3000\ \text{rpm}$ the power is $P = \frac{2\pi n T}{60} = @\ \text{kW}$.", "15.7", "17.5"),
    (r"$P = 7.5$ kW, $n = 1450$ rpm, $T = \frac{9550 P}{n} = @$ N·m", "49.4", "94.4"),
    (r"$P = 7.5$ kW, $n = 1450$ rpm, $T = \frac{9550 P}{n} = @$ N·m", "49.4", "5"),
    (r"$T = 50\ \text{N·m}$, $n = 3000\ \text{rpm}$, $P = \frac{T n}{9550} = @\ \text{kW}$", "15.7", "25.7"),
])
def test_a_formula_with_its_own_conversion(text: str, right: str, wrong: str) -> None:
    _passes(text.replace("@", right))
    _fails(text.replace("@", wrong))


# -------------------------------------------------------------------------------------------------------- rounding
@pytest.mark.parametrize(("text", "right", "wrong"), [
    (r"$v = \sqrt{2 \times 9.81 \times 15} = 17.2\ \text{m/s} = @\ \text{km/h}$", "61.8", "68.1"),
    (r"$v = \sqrt{2 \times 9.81 \times 15} = 17\ \text{m/s} = @\ \text{km/h}$", "61.8", "60.0"),
    (r"$I = \frac{10}{3} = 3.33\ \text{A} = @\ \text{mA}$", "3333", "3933"),
    (r"$F = 2500 \times 9.81 = 24.5\ \text{kN} = @\ \text{N}$", "24525", "25425"),
    (r"$Q = 3 \times 4186 \times 55 = 6.9\times10^5\ \text{J} = @\ \text{kJ}$", "691", "619"),
    (r"$T = \frac{1}{3} = 0.33\ \text{s} = @\ \text{ms}$", "333", "338"),
])
def test_a_rounded_value_in_the_middle_of_a_chain(text: str, right: str, wrong: str) -> None:
    _passes(text.replace("@", right))
    _fails(text.replace("@", wrong))


def test_a_plain_conversion_stays_strict() -> None:
    _fails(r"$V = 5.0E3\ \text{V} = 6\ \text{kV}$")  # the name V is a unit too
    _fails(r"$L = 12.5\ \text{in} = 318.5\ \text{mm}$")
    _fails(r"$v = 17.2\ \text{m/s} = 62.5\ \text{km/h}$")


@pytest.mark.parametrize(("text", "right", "wrong"), [
    ("$B = 50$ mT, $L = 20$ cm, $I = 10$ A, $F = BIL = @$ N", "0.1", "0.2"),
    (r"$I = 20\ \text{mA}$, $R = 100\ \Omega$, $P = I^2 R = @\ \text{W}$", "0.04", "0.05"),
    ("$L = 10$ mH, $I = 2$ A, $E = \\frac{1}{2} L I^2 = @$ J", "0.02", "0.03"),
    ("$U = 0.3$ V, $R = 2$ Ω, $I = U/R = @$ A", "0.2", "0.3"),
])
def test_a_result_of_one_digit(text: str, right: str, wrong: str) -> None:
    _passes(text.replace("@", right))
    _fails(text.replace("@", wrong))


def test_a_whole_number_is_the_rounding_of_its_result() -> None:
    _passes(r"$R = 43.3(5.16) = 223$ m.")
    _fails(r"$R = 43.3(5.16) = 224$ m.")


def test_a_result_in_millimetres_from_values_in_millimetres() -> None:
    beam = r"$\delta = \frac{5000 \times 3000^3}{48 \times 210000 \times 8.0 \times 10^6} = @\ \text{mm}$"
    _open(beam.replace("@", "1.67"))
    _fails(beam.replace("@", "1.76"))


def test_a_bound_that_repeats_the_printed_value() -> None:
    shaft = r"$d = \sqrt[3]{\frac{16 \times 400}{\pi \times 40\times10^6}} = 37.1\ \text{mm}$. The shaft must have $d \geq @\ \text{mm}$."
    _passes(shaft.replace("@", "37.1"))
    _fails(shaft.replace("@", "40"))


# --------------------------------------------------------------------------------------------- two cases in one text
@pytest.mark.parametrize(("text", "right", "wrong"), [
    ("**Copper ($\\rho = 8960$ kg/m³):** $m = 8960 \\times 0.01 = 89.6$ kg\n\n**Steel ($\\rho = 7850$ kg/m³):** $m = 7850 \\times 0.01 = @$ kg", "78.5", "87.5"),
    ("**Motor A** ($P = 2$ kW): $I = 2000/230 = 8.70$ A\n\n**Motor B** ($P = 3$ kW): $I = 3000/230 = @$ A", "13.0", "31.0"),
    ("Minimum: $V = 0.95 \\times 230 = 218.5$ V. Maximum: $V = 1.05 \\times 230 = @$ V.", "241.5", "251.4"),
    ("The initial mass is $m = 100 \\times 2 = 200$ kg and the final mass is $m = 100 \\times 3 = @$ kg.", "300", "330"),
    ("Phase A: $I = 230/10 = 23$ A; phase B: $I = 230/23 = @$ A.", "10", "11"),
])
def test_two_cases(text: str, right: str, wrong: str) -> None:
    _passes(text.replace("@", right))
    _fails(text.replace("@", wrong))


def test_a_second_value_without_a_calculation_is_no_case() -> None:
    first = r"The initial force is $F = 3 \times 9.81 = 29.4\ \text{N}$, "
    _fails(first + r"so the final force is $F = 24.9\ \text{N}$.")
    _fails("**Rope:** $F = 3 \\times 9.81 = 29.4\\ \\text{N}$\n\nThe force ($F = 24.9\\ \\text{N}$) follows.")
    _fails("**Rope:** $F = 3 \\times 9.81 = 29.4$ N\n\n**Rope force ($F = 24.9$ N):** done.")


def test_marks_of_pairs_and_labels() -> None:
    text = "In the first bar $s = 1$ and in the second bar $s = 2$."
    assert case_marks(text) == [(text.index("second"), MAYBE_CASE)]
    assert case_marks("The first law gives $s = 1$, the second law gives $s = 2$.") == []
    assert in_a_label("\n**Steel ($", "$ GPa):** ") and not in_a_label("The force is large ($", "$ N) here.")


# ----------------------------------------------------------------------------- what a question on an equation asks for
@pytest.mark.parametrize(("question", "unread"), [
    ("Solve dv/dt = 9.81 - 0.2 v with v(0) = 0. Find the terminal velocity and the time to reach 40 m/s.", True),
    ("Solve dV/dt = -0.2 V with V(0) = 12. Determine the time to fall to 3 V.", True),
    ("Solve dV/dt = -0.2 V with V(0) = 12. Find the time for V to fall to 3.", False),
    ("Solve x'' + 100 x = 0 with x(0) = 0.02 m and x'(0) = 0. Find the velocity at t = 0.1 s.", True),
    ("Solve x'' + 100 x = 0 with x(0) = 0.02 m and x'(0) = 0. Find the position at t = 0.1 s.", False),
    ("Solve x'' + 4 x' + 25 x = 0 with x(0) = 0.05 m and initial velocity 0. Find the damping ratio and x(t).", False),
    ("Solve y'' - 3y' + 2y = 0, y(0)=1, y'(0)=0 and compute y(ln 2).", True),
    ("Solve dN/dt = -0.1 N with N(0) = 1e6. Find N(24) and the half-life.", True),
    ("Solve dN/dt = -0.1 N with N(0) = 1e6. Find N(24).", False),
])
def test_what_is_asked_and_not_read(question: str, unread: bool) -> None:
    problem = parse_ode_problem(question)
    assert problem is not None and problem.unread is unread
