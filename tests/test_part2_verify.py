"""The answer checks on right physics answers: each right statement stands next to a wrong one that is still caught."""

from __future__ import annotations

import pytest

from tribos.verify.latex_math import is_unit_word
from tribos.verify.math_claims import audit_answer
from tribos.verify.second_values import LOOSE, UP, case_marks, choice
from tribos.verify.units_audit import _quantity, audit_units

SHAFT = "Find the shaft diameter for a torque of 398 N·m with an allowable shear stress of 40 MPa."
CALCULATED = r"$d = \left(\frac{16 \times 398}{\pi \times 40\times10^6}\right)^{1/3} = 37.0\ \text{mm}$. "
LOAD = "A load of 5 N acts. Find the values."


def _failed(answer: str, question: str = LOAD) -> list[str]:
    return [f"{claim.text}: {claim.detail}" for claim in audit_answer(answer, question).claims if claim.status == "failed"]


def _passes(answer: str, question: str = LOAD) -> None:
    assert _failed(answer, question) == []


def _fails(answer: str, question: str = LOAD) -> None:
    assert _failed(answer, question), f"nothing was found wrong in {answer!r}"



# --------------------------------------------------------------------------------- a standard size after the calculation
@pytest.mark.parametrize("sentence", [
    r"Round up to $d = 40\ \text{mm}$.",
    r"Choose the standard size $d = 40\ \text{mm}$.",
    r"Use $d = 40\ \text{mm}$.",
    r"Select $d = 40$ mm, the next standard size.",
    r"A standard shaft of $d = 40\ \text{mm}$ is adequate.",
    r"Take $d = 40\ \text{mm}$.",
    r"So we adopt $d \approx 40\ \text{mm}$.",
    r"**Selected diameter:** $d = 40\ \text{mm}$",
    r"Therefore $d = 40\ \text{mm}$ is adopted.",
    r"Choose $d = 40\ \text{mm} > 37.0\ \text{mm}$.",
    "Choose the next standard size:\n\n$$d = 40\\ \\text{mm}$$",
])
def test_a_standard_size_may_differ_from_the_calculated_one(sentence: str) -> None:
    _passes(CALCULATED + sentence, SHAFT)


@pytest.mark.parametrize("sentence", [
    r"Hence $d = 40\ \text{mm}$.",
    r"so $d = 40\ \text{mm}$.",
    r"This means $d = 40\ \text{mm}$.",
    r"We obtain $d = 40\ \text{mm}$.",
    r"The equation provides $d = 40\ \text{mm}$.",
    r"Choose $d = 400\ \text{mm}$.",
    r"Round up to $d = 80\ \text{mm}$.",
    r"The shaft uses $d = 47.3\ \text{mm}$.",
])
def test_another_value_without_a_choice_or_far_away_is_an_error(sentence: str) -> None:
    _fails(CALCULATED + sentence, SHAFT)


def test_the_chosen_size_is_used_in_the_later_formulas() -> None:
    chosen = CALCULATED + r"Choose $d = 40\ \text{mm}$. Then $\tau = \frac{16 \times 398}{\pi d^3} = "
    _passes(chosen + r"31.7\ \text{MPa}$.", SHAFT)
    _fails(chosen + r"41.7\ \text{MPa}$.", SHAFT)
    own = r"Then $\tau = \frac{16 \times 398}{\pi \times 0.040^3} = "
    _passes(CALCULATED + r"Choose $d = 40\ \text{mm}$. " + own + r"31.7\ \text{MPa}$.", SHAFT)
    _fails(CALCULATED + r"Choose $d = 40\ \text{mm}$. " + own + r"41.7\ \text{MPa}$.", SHAFT)


def test_a_choice_is_not_called_a_verified_value() -> None:
    audit = audit_answer(CALCULATED + r"Choose $d = 40\ \text{mm}$.", SHAFT)
    assert [claim.status for claim in audit.claims] == ["passed"]  # the calculation
    assert "37.0" in audit.claims[0].text
    # A later formula that still holds only for the calculated diameter is not called checked.
    old = audit_units("d = 37.0 mm. Choose d = 40 mm. Then L = 2 * d = 74 mm.")
    assert old["inconsistent"] == [] and old["not_evaluated"]


@pytest.mark.parametrize(("right", "wrong"), [
    (r"$R = \frac{9-2}{0.015} = 467\ \Omega$. Use the standard value $R = 470\ \Omega$.",
     r"$R = \frac{9-2}{0.015} = 467\ \Omega$. Hence $R = 570\ \Omega$."),
    (r"$R = 12/0.06 = 200\ \Omega$. Use $R = 220\ \Omega$.", r"$R = 12/0.06 = 200\ \Omega$. Use $R = 230\ \Omega$."),
    (r"$Z = \frac{368}{7} = 52.6$, so use $Z = 53$ teeth.", r"$Z = \frac{368}{7} = 52.6$, so $Z = 63$ teeth."),
    (r"$N_2 = 1500 \times \frac{12}{230} = 78.3$, so take $N_2 = 79$ turns.",
     r"$N_2 = 1500 \times \frac{12}{230} = 78.3$, so $N_2 = 89$ turns."),
    ("The minimum is d = 37.0 mm. Choose d = 40 mm.", "The minimum is d = 37.0 mm. This gives d = 40 mm."),
])
def test_standard_parts_and_whole_counts_may_be_chosen(right: str, wrong: str) -> None:
    _passes(right)
    _fails(wrong)


@pytest.mark.parametrize("answer", [
    r"$F = 2 \times 3 = 6.0\ \text{N}$. Using $F = 9.0\ \text{N}$, the work is 9 J.",
    r"$F = 2 \times 3 = 6.0\ \text{N}$. Use $F = 8\ \text{N}$ in the next step.",
    r"$F = 2 \times 3 = 6.0\ \text{N}$. We choose steel, so $F = 9\ \text{N}$.",
    r"$\tau_{max} = 300/2 = 150\ \text{MPa}$. In the selected shaft $\tau_{max} = 170\ \text{MPa}$.",
])
def test_a_calculated_force_or_stress_is_not_chosen(answer: str) -> None:
    _fails(answer)


def test_a_given_value_is_not_replaced_by_a_choice() -> None:
    _fails(r"Take $d = 40\ \text{mm}$. The stress is high.", "Shaft data: d = 50 mm, T = 100 N·m, 5 N load. What is the stress in the shaft?")


def test_words_of_a_choice() -> None:
    assert choice("Round up to ", ".") == UP
    assert choice("Use ", ".") == LOOSE
    assert not choice("Hence ", ".")


# ------------------------------------------------------------------------------------- one formula worked out for two cases
STEEL = r"\delta = \frac{5000 \times 3^3}{3 \times 200\times10^9 \times 8\times10^{-6}} = 28.1\ \text{mm}"
ALUMINIUM = r"\delta = \frac{5000 \times 3^3}{3 \times 70\times10^9 \times 8\times10^{-6}} = 80.4\ \text{mm}"
HEAVY = r"\delta = \frac{8000 \times 3^3}{3 \times 200\times10^9 \times 8\times10^{-6}} = 45.0\ \text{mm}"
CANTILEVER = "A cantilever of 3 m, I = 8e-6 m^4, E = 200 GPa. Find the tip deflection for (a) 5 kN and (b) 8 kN."
MATERIALS = "Compare the tip deflection of a 3 m cantilever with 5 kN and I = 8e-6 m^4 in steel (E = 200 GPa) and aluminium (E = 70 GPa)."


@pytest.mark.parametrize(("question", "layout", "second"), [
    (CANTILEVER, "**(a)** ${0}$\n\n**(b)** ${1}$", HEAVY),
    (CANTILEVER, "(a) ${0}$\n\n(b) ${1}$", HEAVY),
    (CANTILEVER, "(a)\n\n$${0}$$\n\n(b)\n\n$${1}$$", HEAVY),
    (CANTILEVER, "### Part (a)\n${0}$\n\n### Part (b)\n${1}$", HEAVY),
    (MATERIALS, "### Steel\n${0}$\n\n### Aluminium\n${1}$", ALUMINIUM),
    (MATERIALS, "**Steel.** ${0}$\n\n**Aluminium.** ${1}$", ALUMINIUM),
    (MATERIALS, "- Steel: ${0}$\n- Aluminium: ${1}$", ALUMINIUM),
    (MATERIALS, "For steel, ${0}$. For aluminium, ${1}$.", ALUMINIUM),
])
def test_each_case_has_its_own_value(question: str, layout: str, second: str) -> None:
    _passes(layout.format(STEEL, second), question)
    # The second case is still worked out on its own.
    wrong = second.replace("45.0", "54.0").replace("80.4", "90.4")
    _fails(layout.format(STEEL, wrong), question)


def test_a_wrong_case_is_named_wrong_once_in_its_own_chain() -> None:
    wrong = HEAVY.replace("45.0", "54.0")
    failed = _failed(f"**(a)** ${STEEL}$\n\n**(b)** ${wrong}$", CANTILEVER)
    assert all("28.1" not in text for text in failed)


@pytest.mark.parametrize("answer", [
    f"**Step 1:** ${STEEL}$\n\n**Step 2:** ${ALUMINIUM}$",
    f"### Calculation\n${STEEL}$\n\n### Check\n${ALUMINIUM}$",
    f"### Steel\n${STEEL}$. So $\\delta = 80.4\\ \\text{{mm}}$.",
    f"### Steel\n${STEEL}$\n\n### Result\n$\\delta = 38.1\\ \\text{{mm}}$",
])
def test_steps_checks_and_results_are_the_same_case(answer: str) -> None:
    _fails(answer, MATERIALS)


def test_two_methods_must_agree() -> None:
    _fails("### Method 1\n$F = 2 \\times 3 = 6\\ \\text{N}$\n\n### Method 2\n$F = 2 \\times 4 = 8\\ \\text{N}$", "Find the force on 2 kg at 3 m/s^2.")


def test_a_case_is_named_by_the_value_it_is_for() -> None:
    question = "A cantilever of 3 m is loaded with 5 kN and then with 8 kN. Find the bending moment at the wall for each load."
    answer = ("For $P = 5\\ \\text{kN}$: $M = 5 \\times 3 = 15\\ \\text{kN·m}$.\n\n"
              "For $P = 8\\ \\text{kN}$: $M = 8 \\times 3 = 24\\ \\text{kN·m}$.")
    _passes(answer, question)
    _fails(answer.replace("24", "34"), question)
    _passes("For P = 5 kN: M = 15 kN m. For P = 8 kN: M = 24 kN m.", question)


def test_a_value_of_the_first_case_holds_in_the_second() -> None:
    answer = ("### Beam 1\n$F = 2 \\times 3 = 6\\ \\text{N}$, $a = 2 \\ \\text{m}$, $M = F a = 12\\ \\text{N·m}$\n\n"
              "### Beam 2\n$F = 2 \\times 5 = 10\\ \\text{N}$, $M = F a = 20\\ \\text{N·m}$")
    _passes(answer)
    _fails(answer.replace("= 20", "= 25"))


def test_the_power_of_one_phase() -> None:
    question = "A three-phase 400 V load draws 25 A at power factor 0.8 lagging. Find the active power and the power per phase."
    total = r"$P = \sqrt{3} \times 400 \times 25 \times 0.8 = 13\,856\ \text{W} = 13.9\ \text{kW}$. "
    _passes(total + r"Per phase, $P = 4.62\ \text{kW}$.", question)
    _fails(total + r"Per phase, $P = 5.62\ \text{kW}$.", question)
    _fails(total + r"Hence $P = 4.62\ \text{kW}$.", question)


def test_where_a_case_begins() -> None:
    marks = case_marks("### Steel\nx\n\n### Aluminium\ny")
    assert len(marks) >= 2
    assert not case_marks("The force is 5 N. The mass is 2 kg.")


# ------------------------------------------------------------------------------------------------- units with a prefix
@pytest.mark.parametrize(("chain", "right", "wrong"), [
    (r"S = \sqrt{3} \times 400 \times 25", r"17.3\ \text{kVA}", r"18.3\ \text{kVA}"),
    (r"S = 230 \times 40", r"9.2\ \text{kVA}", r"8.2\ \text{kVA}"),
    (r"S = 230 \times 40", r"9.2\ \text{kW}", r"7.36\ \text{kW}"),
    (r"S = \sqrt{3} \times 11000 \times 600", r"11.4\ \text{MVA}", r"12.4\ \text{MVA}"),
    (r"S = \sqrt{3} \times 400 \times 25 = 17\,320\ \text{VA}", r"17.32\ \text{kVA}", r"1.732\ \text{kVA}"),
    (r"Q = \sqrt{3} \times 400 \times 25 \times 0.6", r"10.4\ \text{kvar}", r"11.4\ \text{kvar}"),
    (r"C = 3000 \log_2(1001)", r"29.9\ \text{kbit/s}", r"39.9\ \text{kbit/s}"),
    (r"R = 2\times10^6 \times 8", r"16\ \text{Mbps}", r"18\ \text{Mbps}"),
    (r"p = 1000 \times 9.81 \times 100", r"9.81\ \text{bar}", r"98.1\ \text{bar}"),
    (r"L = \frac{2}{100}", r"20\ \text{mH}", r"30\ \text{mH}"),
    (r"B = \frac{4\pi\times10^{-7} \times 1000}{2\pi \times 0.1}", r"2.0\ \text{mT}", r"4.0\ \text{mT}"),
    (r"B = 0.1 \times 5", r"0.5\ \text{T}", r"0.8\ \text{T}"),
    (r"C = \frac{20\times10^{-6}}{1000}", r"20\ \text{nF}", r"25\ \text{nF}"),
    (r"C = \frac{0.02}{1000}", r"20\ \mu\text{F}", r"30\ \mu\text{F}"),
    (r"f = \frac{3\times10^8}{500\times10^{-9}}", r"600\ \text{THz}", r"700\ \text{THz}"),
    (r"\Phi = 0.5 \times 4\times10^{-4}", r"0.2\ \text{mWb}", r"0.5\ \text{mWb}"),
    (r"P = 100 \times 74.57", r"10\ \text{hp}", r"12\ \text{hp}"),
    (r"E = 2 \times 24", r"48\ \text{kWh}", r"58\ \text{kWh}"),
    (r"\sigma = \frac{1}{1.72\times10^{-8}}", r"58.1\ \text{MS/m}", r"68.1\ \text{MS/m}"),
    (r"x = 200 \times 10", r"2\ \text{kfoo}", r"3\ \text{kfoo}"),
])
def test_a_prefix_of_the_unit_is_read(chain: str, right: str, wrong: str) -> None:
    _passes(f"${chain} = {right}$")
    _fails(f"${chain} = {wrong}$")


@pytest.mark.parametrize(("right", "wrong"), [
    (r"$R = 10\ \text{k}\Omega$, $C = 100\ \text{nF}$, so $\tau = RC = 1\ \text{ms}$",
     r"$R = 10\ \text{k}\Omega$, $C = 100\ \text{nF}$, so $\tau = RC = 5\ \text{ms}$"),
    (r"$R = 10\ \text{kΩ}$, $C = 100\ \text{nF}$, so $\tau = RC = 1\ \text{ms}$",
     r"$R = 10\ \text{kΩ}$, $C = 100\ \text{nF}$, so $\tau = RC = 5\ \text{ms}$"),
    (r"$L = 10\ \text{mH}$, $C = 100\ \text{nF}$, $f = \frac{1}{2\pi\sqrt{LC}} = 5.03\ \text{kHz}$",
     r"$L = 10\ \text{mH}$, $C = 100\ \text{nF}$, $f = \frac{1}{2\pi\sqrt{LC}} = 6.03\ \text{kHz}$"),
    (r"$S = 17.3\ \text{kVA}$, $P = 13.9\ \text{kW}$, $Q = \sqrt{S^2 - P^2} = 10.3\ \text{kvar}$",
     r"$S = 17.3\ \text{kVA}$, $P = 13.9\ \text{kW}$, $Q = \sqrt{S^2 - P^2} = 12.3\ \text{kvar}$"),
    (r"$C_1 = 10\ \text{nF}$, $C_2 = 20\ \text{nF}$, $C = C_1 + C_2 = 30\ \text{nF}$",
     r"$C_1 = 10\ \text{nF}$, $C_2 = 20\ \text{nF}$, $C = C_1 + C_2 = 40\ \text{nF}$"),
])
def test_values_with_a_prefix_are_put_into_formulas(right: str, wrong: str) -> None:
    _passes(right)
    _fails(wrong)


def test_a_letter_that_is_a_unit_may_be_a_variable() -> None:
    _passes(r"$F = 2T$ and $T = 3$, so $F = 6$")
    _fails(r"$T = 3$, $F = 2T = 7$")
    _passes(r"$TJ = 25 + 2 \times 50 = 125\ °\text{C}$ and $TJ = 125\ °\text{C}$")
    assert is_unit_word("kVA") and is_unit_word("nF") and is_unit_word("THz")
    assert not is_unit_word("foo")


# ------------------------------------------------------------------------------------- rounded percentages and numbers
@pytest.mark.parametrize(("chain", "right", "wrong"), [
    (r"\eta = 1 - \frac{300}{850} = 0.647", [r"\approx 65\%", r"= 65\%"], [r"\approx 67\%", r"\approx 66\%", r"\approx 64\%"]),
    (r"x = \frac{400}{1200}", [r"= 33\%"], [r"= 34\%"]),
    (r"x = \frac{1}{2}", [r"= 50\%"], [r"= 51\%"]),
    (r"0.647", [r"\approx 65\%"], [r"\approx 69\%"]),
    (r"N_s = \frac{12000}{7}", ["= 1714"], ["= 1716", "= 1715"]),
    (r"G = 10^{33/10}", ["= 1995"], ["= 1998"]),
    (r"V = 400\sqrt{2}", ["= 566"], ["= 567"]),
    (r"N = 123 \times 45", ["= 5535"], ["= 5536"]),
    (r"N = 2^{10}", ["= 1024"], ["= 1025"]),
    (r"3 \times 333", ["= 999"], ["= 1000"]),
    (r"M = 100\,e^{-1.371}", [r"= 25.4\%"], [r"= 27.4\%"]),
    (r"M = 100\exp(-1.371)", [r"= 25.4\%"], [r"= 24.4\%"]),
    (r"e = 100\sqrt{0.03^2+0.04^2}", [r"= 5\%"], [r"= 6\%"]),
    (r"e = 100\left|\frac{9.5-10}{10}\right|", [r"= 5\%"], [r"= 7\%"]),
    (r"e = \frac{0.5}{10}(100)", [r"= 5\%"], [r"= 8\%"]),
    (r"p = 14.7\ \text{psi}", [r"= 1.013\ \text{bar}"], [r"= 1.031\ \text{bar}"]),
    (r"h = 50\ \text{ft}", [r"= 15.24\ \text{m}"], [r"= 15.34\ \text{m}"]),
    (r"L = 2.5\ \text{in}", [r"= 63.5\ \text{mm}"], [r"= 63.8\ \text{mm}"]),
])
def test_a_correctly_rounded_end_of_a_chain(chain: str, right: list[str], wrong: list[str]) -> None:
    for end in right:
        _passes(f"${chain} {end}$")
    for end in wrong:
        _fails(f"${chain} {end}$")


def test_the_overshoot_with_a_percent_sign_in_its_name() -> None:
    _passes(r"$$\%OS = 100\,e^{-1.371} = 25.4\%$$")
    _fails(r"$$\%OS = 100\,e^{-1.371} = 27.4\%$$")


def test_a_rounded_percentage_does_not_replace_the_exact_value() -> None:
    start = r"$\eta = 1 - \frac{300}{850} = 0.647 \approx 65\%$. $W = \eta \times 1000 = "
    _passes(start + "647$ kJ.")
    _passes(start + r"0.65 \times 1000 = 650$ kJ.")
    _fails(start + "690$ kJ.")


# ------------------------------------------------------------------------------------- electronvolts and other notations
def test_an_electronvolt_is_a_unit_and_not_e_times_a_volt() -> None:
    energy = _quantity("2.48 eV")
    assert energy.magnitude == pytest.approx(2.48)
    assert str(energy.units) == "electron_volt"
    volts = _quantity("5.0E3 V")
    assert volts.magnitude == pytest.approx(5000)
    assert str(volts.units) == "volt"


@pytest.mark.parametrize(("right", "wrong"), [
    (r"$E = 3.98\times10^{-19}\ \text{J} = 2.48\ \text{eV}$", r"$E = 3.98\times10^{-19}\ \text{J} = 3.48\ \text{eV}$"),
    (r"$E = 3.98\times10^{-19}\ \text{J}$. In electronvolts, $E = 2.48\ \text{eV}$.",
     r"$E = 3.98\times10^{-19}\ \text{J}$. In electronvolts, $E = 3.48\ \text{eV}$."),
    (r"$E = 2.48\ \text{eV} = 3.97\times10^{-19}\ \text{J}$", r"$E = 2.48\ \text{eV} = 5.0\times10^{-19}\ \text{J}$"),
    ("E = 3.98e-19 J = 2.48 eV", "E = 3.98e-19 J = 2.98 eV"),
    (r"$V = 5.0E3\ \text{V} = 5\ \text{kV}$", r"$V = 5.0E3\ \text{V} = 6\ \text{kV}$"),
])
def test_joules_and_electronvolts(right: str, wrong: str) -> None:
    question = "What is the energy of a photon of wavelength 500 nm in joules and eV?"
    _passes(right, question)
    _fails(wrong, question)


@pytest.mark.parametrize(("right", "wrong"), [
    # A difference of temperatures has the same number in both units; a temperature has not.
    (r"$\Delta T = 70 - 20 = 50\ °\text{C} = 50\ \text{K}$", r"$\Delta T = 70 - 20 = 50\ °\text{C} = 60\ \text{K}$"),
    (r"$\Delta T = 70 - 20 = 50\ °\text{C} = 50\ \text{K}$", r"$\Delta T = 70 - 20 = 50\ °\text{C} = 323.15\ \text{K}$"),
    (r"$T = 50\ °\text{C} = 323.15\ \text{K}$", r"$T = 50\ °\text{C} = 50\ \text{K}$"),
    (r"$T_2 = 100 - 30 = 70\ °\text{C} = 343\ \text{K}$", r"$T_2 = 100 - 30 = 70\ °\text{C} = 353\ \text{K}$"),
    (r"$T = 25\ °\text{C} = 77\ °\text{F}$", r"$T = 25\ °\text{C} = 87\ °\text{F}$"),
    # A pound is a force in a torque and in a pressure, and a mass next to kilograms.
    (r"$T = 50\ \text{ft·lb} = 67.8\ \text{N·m}$", r"$T = 50\ \text{ft·lb} = 78\ \text{N·m}$"),
    (r"$T = 50\ \text{ft-lb} = 67.8\ \text{N·m}$", r"$T = 50\ \text{ft-lb} = 78\ \text{N·m}$"),
    (r"$p = 30\ \text{lb/in}^2 = 207\ \text{kPa}$", r"$p = 30\ \text{lb/in}^2 = 217\ \text{kPa}$"),
    (r"$W = 100\ \text{lb} = 445\ \text{N}$", r"$W = 100\ \text{lb} = 545\ \text{N}$"),
    (r"$m = 100\ \text{lb} = 45.4\ \text{kg}$", r"$m = 100\ \text{lb} = 55.4\ \text{kg}$"),
    # G is the gauss, g the gram or the acceleration of gravity.
    (r"$B = 0.5\ \text{T} = 5000\ \text{G}$", r"$B = 0.5\ \text{T} = 500\ \text{G}$"),
    (r"$a = 49.0\ \text{m/s}^2 = 5.0\ \text{g}$", r"$a = 49.0\ \text{m/s}^2 = 6.0\ \text{g}$"),
    (r"$m = 5.0\ \text{g} = 0.005\ \text{kg}$", r"$m = 5.0\ \text{g} = 0.05\ \text{kg}$"),
    # One turn is 2π radians.
    (r"$\omega = 10\ \text{rad/s} = 1.59\ \text{Hz}$", r"$\omega = 10\ \text{rad/s} = 2.6\ \text{Hz}$"),
    (r"$\omega = 10\ \text{rad/s} = 1.59\ \text{Hz}$", r"$\omega = 10\ \text{rad/s} = 10\ \text{Hz}$"),
    (r"$f = 25\ \text{Hz} = 1500\ \text{rpm}$", r"$f = 25\ \text{Hz} = 1600\ \text{rpm}$"),
    (r"$n = 1500\ \text{rpm} = 157\ \text{rad/s}$", r"$n = 1500\ \text{rpm} = 167\ \text{rad/s}$"),
    (r"$f = 50\ \text{Hz}$, $\omega = 2\pi f = 314\ \text{rad/s}$", r"$f = 50\ \text{Hz}$, $\omega = 2\pi f = 344\ \text{rad/s}$"),
])
def test_one_value_in_two_units(right: str, wrong: str) -> None:
    question = "A machine problem: 2 kg on a 50 N/m spring, find the values."
    _passes(right, question)
    _fails(wrong, question)


def test_the_angular_frequency_stays_in_radians_per_second() -> None:
    start = r"$\omega_n = \sqrt{50/2} = 5\ \text{rad/s} = 0.796\ \text{Hz}$, $T = \frac{2\pi}{\omega_n} = "
    question = "Find the natural frequency and the period of 2 kg on a 50 N/m spring."
    _passes(start + r"1.257\ \text{s}$", question)
    _fails(start + r"1.357\ \text{s}$", question)


# --------------------------------------------------------------------------------------- the quantity named by a word
@pytest.mark.parametrize("sentence", [
    "The motor speed is 1500 rpm.",
    "The angular speed is 151.8 rad/s.",
    "The angular acceleration is 20 rad/s^2.",
    "The stored energy is 5 J/m^3.",
    "The stored energy is 5 J per m^3.",
    "The specific energy is 250 Wh/kg.",
    "The bond energy is 436 kJ/mol.",
    "The photon energy is 2.48 eV.",
    "The force is 100 lb.",
    "The pressure is 30 lb/in^2.",
    "The mass is 0.511 MeV.",
    "The word length is 16 bits.",
    "The sound pressure is 94 dB.",
])
def test_the_usual_units_of_a_named_quantity(sentence: str) -> None:
    assert audit_units(sentence)["inconsistent"] == []
    _passes(sentence)


@pytest.mark.parametrize("sentence", [
    "The force is 5 kg/s.",
    "The force is 5 kPa.",
    "The force is 5 N/m^2.",
    "The speed is 5 kg.",
    "The speed is 5 m/s^2.",
    "The acceleration is 5 m/s.",
    "The acceleration is 20 rad/s.",
    "The energy is 5 W.",
    "The energy is 5 N.",
    "The pressure is 5 N.",
    "The pressure is 5 kg.",
    "The power is 5 J.",
    "The power is 5 kWh.",
    "The mass is 5 J.",
])
def test_a_unit_of_another_quantity_is_found(sentence: str) -> None:
    assert audit_units(sentence)["inconsistent"]
    _fails(sentence)


def test_a_product_of_pure_numbers_is_not_a_quantity_without_unit() -> None:
    assert audit_units("q = 5.67e-8 × 500⁴ = 3544 W/m²")["inconsistent"] == []
    assert audit_units("L = 2.5e3 m = 2.6 km")["inconsistent"]


def test_a_value_put_in_without_its_unit_leaves_the_units_open() -> None:
    _passes(r"$m = 5\ \text{kg}$, $W = m \times 9.81 = 49.05\ \text{N}$")
    _fails(r"$m = 5\ \text{kg}$, $W = m \times 9.81 = 59.05\ \text{N}$")
    # A factor of the formula is no such value: the exponent of v is missing here.
    assert audit_units("m = 5 kg; v = 2 m/s; E = 0.5 * m * v = 5 J")["inconsistent"]
    assert audit_units("d = 40 mm; T = 398 N*m; tau = 16 * T / (pi * d^2) = 5 MPa")["inconsistent"]
