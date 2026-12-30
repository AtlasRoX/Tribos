"""The answer checks and the computed initial-value problems: each right statement stands next to a wrong one that is still caught."""

from __future__ import annotations

import pytest

from tribos.agents.orchestration.presentation import facts_cover_question
from tribos.agents.result_keys import COMPUTED_RESULTS
from tribos.tools.registry import ToolResult
from tribos.verify.math_claims import audit_answer
from tribos.verify.second_values import DOWN, LARGER, MAYBE_CASE, OPEN, UP, YES, case_marks, choice, is_choice, part_labels
from tribos.verify.stated_units import unit_behind
from tribos.verify.units_audit import audit_units
from tribos.writer.facts import compute_ode_facts

SHAFT = "Find the shaft diameter for a torque of 398 N·m with an allowable shear stress of 40 MPa."
CALCULATED = r"$d = \left(\frac{16 \times 398}{\pi \times 40\times10^6}\right)^{1/3} = 37.0\ \text{mm}$. "
LOAD = "A load of 5 N acts. Find the values."


def _statuses(answer: str, question: str = LOAD) -> list[str]:
    return [claim.status for claim in audit_answer(answer, question).claims]


def _failed(answer: str, question: str = LOAD) -> list[str]:
    return [f"{claim.text}: {claim.detail}" for claim in audit_answer(answer, question).claims if claim.status == "failed"]


def _passes(answer: str, question: str = LOAD) -> None:
    assert _failed(answer, question) == []


def _fails(answer: str, question: str = LOAD) -> None:
    assert _failed(answer, question), f"nothing was found wrong in {answer!r}"


def _open(answer: str, question: str = LOAD) -> None:
    """Neither wrong nor silently right: the last value is counted as not checked."""
    statuses = _statuses(answer, question)
    assert "failed" not in statuses and "inconclusive" in statuses, statuses


# ------------------------------------------------------------------------------------------- what a sentence chooses
@pytest.mark.parametrize("answer", [
    r"$F = 3 \times 9.81 = 29.4\ \text{N}$. Using Newton's second law, $F = 35\ \text{N}$.",
    r"$v = 3 \times 4.1 = 12.3\ \text{m/s}$. Using energy conservation, $v = 14\ \text{m/s}$.",
    r"$I = \frac{12}{4.7} = 2.55\ \text{A}$. Using Kirchhoff's law, the current is $I = 3\ \text{A}$.",
    r"$P = 230 \times 5 = 1150$ W. To summarise, the motor needs $P = 1300$ W.",
    r"$P = 230 \times 5 = 1150\ \text{W}$. At least $P = 1200\ \text{W}$ is drawn.",
    r"$T = 2\pi\sqrt{1/9.81} = 2.01\ \text{s}$. Making use of the small-angle formula, $T = 2.2\ \text{s}$.",
])
def test_an_everyday_word_does_not_choose_a_calculated_value(answer: str) -> None:
    _fails(answer)


@pytest.mark.parametrize("sentence", [
    r"Using the formula above, $d = 42\ \text{mm}$.",
    r"The shaft needs a diameter of $d = 42\ \text{mm}$.",
    r"In order to carry the torque, $d = 35\ \text{mm}$.",
    r"The selected method provides $d = 42\ \text{mm}$.",
    r"This is sufficient to conclude $d = 42\ \text{mm}$.",
    r"Rounded to two digits, $d = 35\ \text{mm}$.",
    r"Rounded up, $d = 35\ \text{mm}$.",
    r"Round up to $d = 30\ \text{mm}$.",
    r"The next larger standard size is $d = 35\ \text{mm}$.",
    r"Choose $d = 20\ \text{mm}$.",
])
def test_a_size_that_was_not_chosen_or_rounded_the_wrong_way(sentence: str) -> None:
    _fails(CALCULATED + sentence, SHAFT)


@pytest.mark.parametrize("sentence", [
    r"Using a shaft of $d = 40\ \text{mm}$, the stress is lower.",
    r"The next larger standard size is $d = 40\ \text{mm}$.",
    r"Rounded to two digits, $d = 37\ \text{mm}$.",
    r"Rounded up, $d = 40\ \text{mm}$.",
])
def test_a_size_that_was_chosen(sentence: str) -> None:
    _passes(CALCULATED + sentence, SHAFT)


def test_the_words_and_the_direction_of_a_choice() -> None:
    assert choice("Round up to ", ".") == UP and choice("Rounded down, ", ".") == DOWN
    assert choice("The next larger size is ", ".") == LARGER
    assert not choice("Using Newton's second law, ", ".") and not choice("The motor needs ", ".")
    metre = {"meter": 1.0}
    assert is_choice(UP, 37.0, 40.0, "37.0", "40", "d", metre) == YES
    assert not is_choice(UP, 37.0, 30.0, "37.0", "30", "d", metre)
    assert not is_choice(LARGER, 37.0, 35.0, "37.0", "35", "d", metre)
    # Below the calculated size: right for the largest allowed one, so it is left open and not called right.
    assert is_choice("chosen", 37.0, 35.0, "37.0", "35", "d", metre) == OPEN


def test_a_choice_that_cannot_be_judged_is_counted_as_not_checked() -> None:
    _open(CALCULATED + r"Choose $d = 35\ \text{mm}$.", SHAFT)


# ------------------------------------------------------------------------------------------- labels that name a case
@pytest.mark.parametrize("answer", [
    "$R = 12/2 = 6\\ \\Omega$\n\n**Ohm's law:** $R = 24/2 = 12\\ \\Omega$",
    "$R = 12/2 = 6\\ \\Omega$\n\n**Key point:** $R = 24/2 = 12\\ \\Omega$",
    "**Energy conservation:** $v = \\sqrt{2 \\times 9.81 \\times 2} = 6.26\\ \\text{m/s}$\n\n**Kinematics:** $v = 9.81 \\times 0.7 = 6.87\\ \\text{m/s}$",
    "$v = \\sqrt{2 \\times 9.81 \\times 2} = 6.26\\ \\text{m/s}$.\n\n- Kinematics: $v = 9.81 \\times 0.7 = 6.87\\ \\text{m/s}$",
    "**Equilibrium:** $M = 5 \\times 3 = 15\\ \\text{N·m}$\n\n**Virtual work:** $M = 5 \\times 4 = 20\\ \\text{N·m}$",
])
def test_a_law_or_a_method_is_no_other_case(answer: str) -> None:
    _fails(answer)


def test_a_series_of_labels_names_cases() -> None:
    answer = "**Reaction at A:** $R = 10 \\times 0.4 = 4\\ \\text{N}$\n\n**Reaction at B:** $R = 10 \\times 0.6 = 6\\ \\text{N}$"
    _passes(answer)
    _fails(answer.replace("= 6\\", "= 7\\"))


def test_an_unknown_label_leaves_the_second_value_unchecked() -> None:
    answer = "Kinetic energy: $E = 0.5 \\times 2 \\times 9 = 9\\ \\text{J}$\n\nTotal: $E = 0.5 \\times 2 \\times 16 = 16\\ \\text{J}$"
    _open(answer)
    assert MAYBE_CASE in {sign for _at, sign in case_marks("x\n\n**The crane:** y")}
    _fails(answer.replace("= 16\\", "= 17\\"))


def test_a_summary_goes_back_to_its_parts() -> None:
    parts = "(a) $F = 2 \\times 3 = 6\\ \\text{N}$\n\n(b) $F = 2 \\times 5 = 10\\ \\text{N}$\n\n"
    _passes(parts + "**Summary:** (a) $F = 6\\ \\text{N}$, (b) $F = 10\\ \\text{N}$")
    _fails(parts + "**Summary:** (a) $F = 10\\ \\text{N}$, (b) $F = 6\\ \\text{N}$")
    _fails(parts + "### Final answer\n- (a) $F = 6\\ \\text{N}$\n- (b) $F = 12\\ \\text{N}$")
    assert [label for _at, label in part_labels(parts)] == ["a", "b"]


@pytest.mark.parametrize(("right", "wrong"), [
    (r"At $t = 2$ s: $v = 9.81 \times 2 = 19.6$ m/s. At $t = 3$ s: $v = 9.81 \times 3 = 29.4$ m/s.",
     r"At $t = 2$ s: $v = 9.81 \times 2 = 19.6$ m/s. At $t = 2$ s: $v = 9.81 \times 3 = 29.4$ m/s."),
    (r"With $r = 1$ m, $A = \pi r^2 = 3.14$ m². With $r = 2$ m, $A = \pi r^2 = 12.6$ m².",
     r"With $r = 1$ m, $A = \pi r^2 = 3.14$ m². With $r = 2$ m, $A = \pi r^2 = 3.14$ m²."),
    (r"With $m = 5$ kg, $F = 5 \times 2 = 10$ N.", r"$m = 5$ kg. With $m = 6$ kg, $F = 6 \times 2 = 12$ N."),
])
def test_a_value_worked_out_for_the_next_of_a_series(right: str, wrong: str) -> None:
    _passes(right)
    _fails(wrong)


# ------------------------------------------------------------------------------------------- the unit behind a formula
@pytest.mark.parametrize(("right", "wrong"), [
    (r"$F = 10$ kN, $A = 200$ mm², $\sigma = F/A = 50$ MPa", r"$F = 10$ kN, $A = 200$ mm², $\sigma = F/A = 60$ MPa"),
    (r"$m = 200$ g, $a = 5$ m/s², $F = ma = 1$ N", r"$m = 200$ g, $a = 5$ m/s², $F = ma = 2$ N"),
    (r"$R = 10$ kΩ, $C = 100$ nF, so $\tau = RC = 1$ ms", r"$R = 10$ kΩ, $C = 100$ nF, so $\tau = RC = 3$ ms"),
    (r"$C = 47$ µF, $V = 10$ V, $E = \frac{1}{2}CV^2 = 2.35$ mJ", r"$C = 47$ µF, $V = 10$ V, $E = \frac{1}{2}CV^2 = 3.35$ mJ"),
    (r"$E = 210$ GPa, $\epsilon = 0.001$, $\sigma = E\epsilon = 210$ MPa", r"$E = 210$ GPa, $\epsilon = 0.001$, $\sigma = E\epsilon = 120$ MPa"),
    (r"$P = 5$ kW, $n = 1500$ rpm, $T = \frac{P}{2\pi n/60} = 31.8$ N·m", r"$P = 5$ kW, $n = 1500$ rpm, $T = \frac{P}{2\pi n/60} = 38.1$ N·m"),
    (r"$V_{out} = 10 \times \frac{2\ \text{k}\Omega}{5\ \text{k}\Omega} = 4\ \text{V}$",
     r"$V_{out} = 10 \times \frac{2\ \text{k}\Omega}{5\ \text{k}\Omega} = 5\ \text{V}$"),
])
def test_a_unit_behind_the_dollar_sign_belongs_to_the_value(right: str, wrong: str) -> None:
    _passes(right)
    _fails(wrong)


def test_a_ratio_with_a_unit_of_its_own_is_still_wrong() -> None:
    assert audit_units(r"$x = \frac{2\ \text{m}}{4\ \text{m}} = 0.5\ \text{m}$", LOAD)["inconsistent"]
    _fails(r"$V_{out} = 10\ \text{V} \times \frac{2\ \text{k}\Omega}{5\ \text{k}\Omega} = 4\ \text{A}$")


@pytest.mark.parametrize(("text", "unit"), [
    (" kN, and", "kN"), (" N·m.", "N·m"), (" m²", "m^2"), ("%", "%"), (" W/(m·K)", "W/(m·K)"),
    (" and x", ""), (" in the wall", ""), (" as shown", ""), (" W per m²", ""), (". Find", ""),
])
def test_the_word_behind_a_number_is_a_unit_or_not(text: str, unit: str) -> None:
    assert unit_behind(text)[0] == unit


# ------------------------------------------------------------------------------------------- whole numbers that are rounded
@pytest.mark.parametrize(("chain", "right", "wrong"), [
    (r"R = \frac{12}{0.35}", r"34\ \Omega", r"35\ \Omega"),
    (r"V = 4.52 \times 3.3", r"15\ \text{V}", r"14\ \text{V}"),
    (r"F = 3.7 \times 9.81", r"36\ \text{N}", r"37\ \text{N}"),
    (r"G = 20\log_{10}(7)", r"17\ \text{dB}", r"19\ \text{dB}"),
    (r"I = \frac{230}{47}", r"5\ \text{A}", r"6\ \text{A}"),
    (r"Q = 400 \times 37.2", r"14900\ \text{J}", r"15900\ \text{J}"),
    (r"Q = 2 \times 4186 \times 47 = 393{,}484\ \text{J}", r"393\ \text{kJ}", r"339\ \text{kJ}"),
    (r"N = 3 \times 333", "999", "1000"),
    # One unit of a single digit is up to the whole value, so it has to be the rounding.
    (r"E = 0.5 \times 80 \times 0.05^2", r"0.1\ \text{J}", r"0.2\ \text{J}"),
    (r"p = 1.5\times10^5 \times 2", r"3\times10^5\ \text{Pa}", r"4\times10^5\ \text{Pa}"),
])
def test_a_whole_number_is_the_rounding_of_the_result(chain: str, right: str, wrong: str) -> None:
    _passes(f"${chain} = {right}$")
    _fails(f"${chain} = {wrong}$")


def test_a_coarse_rounding_is_not_wrong() -> None:
    _passes(r"$Q = 400 \times 37.2 \approx 15000\ \text{J}$")
    _passes(r"$W = 9.81 \times 5 \approx 50$ N")
    _fails(r"$W = 9.81 \times 5 \approx 60$ N")


# ------------------------------------------------------------------------------------------- calculations in plain text
@pytest.mark.parametrize(("right", "wrong"), [
    ("S = √3 × 400 × 25 = 17320.5 VA", "S = √3 × 400 × 25 = 18320.5 VA"),
    ("S = sqrt3 x 400 x 25 = 17320.5 VA", "S = sqrt3 x 400 x 25 = 18320.5 VA"),
    ("S = sqrt(3) x 400 x 25 = 17320.5 VA", "S = sqrt(3) x 400 x 25 = 18320.5 VA"),
    ("The reactance is X = 2π × 60 × 0.05 = 18.85 Ω.", "The reactance is X = 2π × 60 × 0.05 = 19.85 Ω."),
    ("omega = 2 pi x 60 = 377 rad/s", "omega = 2 pi x 60 = 397 rad/s"),
    ("omega = 2pi x 60 = 377 rad/s", "omega = 2pi x 60 = 397 rad/s"),
    ("I = 5 / 220 = 22.7 mA", "I = 5 / 220 = 32.7 mA"),
    ("1,200 × 3 = 3,600 N", "1,200 × 3 = 3,700 N"),
    ("3 000 × 2 = 6 000 N", "3 000 × 2 = 7 000 N"),
    ("q = 5.67 × 10⁻⁸ × 600⁴ = 7348 W/m²", "q = 5.67 × 10⁻⁸ × 600⁴ = 8348 W/m²"),
    ("½ × 2 × 3² = 9 J", "½ × 2 × 3² = 8 J"),
    ("v = √(2 × 9.81 × 5) = 9.90 m/s", "v = √(2 × 9.81 × 5) = 8.90 m/s"),
    ("E = 0.5 * 470e-6 * 48^2 = 0.541 J", "E = 0.5 * 470e-6 * 48^2 = 0.641 J"),
    ("3 x 4 = 12, 3 x 5 = 15", "3 x 4 = 12, 3 x 5 = 16"),
])
def test_a_calculation_in_plain_text_is_read_whole(right: str, wrong: str) -> None:
    assert _statuses(right) and set(_statuses(right)) == {"passed"}
    _fails(wrong)


@pytest.mark.parametrize("answer", [
    "P = V I cos(0.5) = 5", "I = 5 V / 220 Ω = 22.7 mA", "The kinetic energy is 3 m v^2 = 27", "T = 20 °C + 30 = 50", "y = 2 x + 3 = 7",
])
def test_a_piece_of_a_formula_is_not_checked(answer: str) -> None:
    _passes(answer)


# ------------------------------------------------------------------------------------------- a letter that is a name or a unit
@pytest.mark.parametrize(("right", "wrong"), [
    (r"$W = 9.81 m = 49.05$ N with $m = 5$ kg", r"$W = 9.81 m = 59.05$ N with $m = 5$ kg"),
    (r"$m = 5$ kg. $W = 9.81\,m = 49.05\ \text{N}$", r"$m = 5$ kg. $W = 9.81\,m = 59.05\ \text{N}$"),
    (r"$m = 5$ kg. $W = 9.81 m$. So $W = 49.05$ N.", r"$m = 5$ kg. $W = 9.81 m$. So $W = 59.05$ N."),
    (r"$m = 5$ kg, $g = 9.81$ m/s². $N = 2 mg = 98.1$ N", r"$m = 5$ kg, $g = 9.81$ m/s². $N = 2 mg = 88.1$ N"),
    # And it stays the metre where it is one.
    (r"$m = 5$ kg. $L = 3 m = 300$ cm.", r"$m = 5$ kg. $L = 3 m = 15$ m."),
    (r"$m = 5$ kg. $L = 3 m$, $F = 10$ N, $M = F L = 30$ N·m.", r"$m = 5$ kg. $L = 3 m$, $F = 10$ N, $M = F L = 35$ N·m."),
])
def test_the_mass_and_the_metre(right: str, wrong: str) -> None:
    _passes(right)
    _fails(wrong)


def test_an_upright_letter_or_one_without_a_value_is_a_unit() -> None:
    _fails(r"$W = 9.81\,\text{m} = 49.05\ \text{N}$ with $m = 5\ \text{kg}$")
    _fails(r"$W = 9.81 m = 49.05$ N")


def test_a_mass_that_only_the_question_states_leaves_it_open() -> None:
    question = "A mass of 5 kg hangs on a rope. What is the weight in N?"
    _open(r"$W = 9.81 m = 49.05$ N", question)
    _fails(r"$W = 9.81 m = 59.05$ N", question)
    _open(r"$W = 9.81\,m = 49.05\ \text{N}$", question)
    _fails(r"$W = 9.81\,\text{m} = 49.05\ \text{N}$", question)


# ------------------------------------------------------------------------------------------- initial-value problems
def _covers(facts: dict) -> bool:
    return facts_cover_question({COMPUTED_RESULTS: ToolResult(success=True, tool_name=COMPUTED_RESULTS, data=facts)})


def _values(facts: dict) -> dict[str, float]:
    return {row[facts["independent"]]: float(row[facts["dependent"]]) for row in facts.get("table") or []}


def _time(facts: dict) -> list[float]:
    return [float(p["value"]) for p in facts.get("parameters") or [] if p["name"].startswith("time when")]


def test_a_value_and_a_time_asked_for_a_cooling_body() -> None:
    facts = compute_ode_facts("Solve dT/dt = -0.05 (T - 20) with T(0) = 90. Find T(30) and the time when T reaches 40.")
    assert facts is not None and facts["units"] == {"time": "", "solution": ""}
    assert _values(facts) == {"30": pytest.approx(35.6191, abs=1e-4)}  # 20 + 70 exp(-1.5)
    assert _time(facts) == [pytest.approx(25.0553, abs=1e-4)]  # 20 ln 3.5
    assert facts["curve"]["t"][-1] == 30 and _covers(facts)


def test_two_values_asked_for_an_oscillator() -> None:
    facts = compute_ode_facts("Solve 2x'' + 3x' + 50x = 10 cos(4t) with x(0) = 0.1 and x'(0) = 0. Give x(1) and x(2).")
    assert facts is not None and facts["units"]["solution"] == ""
    amplitude = next(p for p in facts["parameters"] if p["name"] == "steady-state amplitude")
    assert amplitude["unit"] == "" and list(_values(facts)) == ["1", "2"] and _covers(facts)


@pytest.mark.parametrize(("start", "unit"), [
    ("12 volts. Find V(5).", "volts"), ("12 V. Find V(5).", "V"), ("12. Find V(5).", ""), ("12 and find V(5).", ""), ("12, find V(5).", ""),
])
def test_the_unit_of_the_initial_value(start: str, unit: str) -> None:
    facts = compute_ode_facts(f"Solve dV/dt = -0.2 V with V(0) = {start}")
    assert facts is not None and facts["units"]["solution"] == unit
    assert _values(facts) == {"5": pytest.approx(4.41455, abs=1e-5)}  # 12 / e


@pytest.mark.parametrize(("asked", "points"), [
    ("Find V at t = 20 ms.", ["0.02"]),
    ("Evaluate at t = 5 and t = 10 s.", ["5", "10"]),
    ("Evaluate it at t = 5, 10 and 20 ms.", ["0.005", "0.01", "0.02"]),
    ("Evaluate it at t = 0.5, 1, 2 and 6 s.", ["0.5", "1", "2", "6"]),
    ("Give V after 3 s.", ["3"]),
    ("Plot it for t = 0 to 5.", []),
    ("Plot the solution.", []),
])
def test_the_moments_a_question_names(asked: str, points: list[str]) -> None:
    facts = compute_ode_facts(f"Solve dV/dt = -0.2 V, V(0) = 12 V. {asked}")
    assert facts is not None and list(_values(facts)) == points
    assert facts["requested"]["points"] is bool(points) and _covers(facts)


@pytest.mark.parametrize("asked", [
    "When does V reach 300 mV?", "When does V reach 20 V?", "How long does the discharge take?", "Find V(1) and V'(1).",
    "What is V after 30 minutes?", "What is V after 3 time constants?",
])
def test_what_is_asked_and_not_computed_is_not_covered(asked: str) -> None:
    facts = compute_ode_facts(f"Solve dV/dt = -0.2 V, V(0) = 12 V. {asked}")
    assert facts is not None and facts["requested"]["unread"] and not _covers(facts)
    assert not _time(facts)


def test_minutes_are_read_where_the_question_counts_them() -> None:
    facts = compute_ode_facts("Solve dT/dt = -0.05 (T - 20), T(0) = 90 °C, t in minutes. What is the temperature after 1 hour?")
    assert facts is not None and facts["units"]["time"] == "min"
    assert _values(facts) == {"60": pytest.approx(23.48509, abs=1e-5)}  # 20 + 70 exp(-3)


def test_the_first_of_many_crossings() -> None:
    facts = compute_ode_facts("Solve x'' + 4x = 0 with x(0) = 1, x'(0) = 0. Find the first time when x(t) = 0.5.")
    assert facts is not None and _time(facts) == [pytest.approx(0.523599, abs=1e-6)]  # arccos(0.5) / 2
