"""Equations whose symbols only the question gives a value, and the rounding a printed number allows."""

from __future__ import annotations

import pytest

from tribos.verify.given_values import printed_numbers, stated_values
from tribos.verify.latex_math import tokenize
from tribos.verify.math_claims import audit_answer

PIPE = (
    "Water (density 998 kg/m³, viscosity 1.002 mPa·s) is pumped at 18 L/s through 120 m of pipe with an inside diameter "
    "of 90 mm and a roughness of 0.26 mm. The outlet lies 7 m above the inlet and the efficiency is 62%."
)


def statuses(*lines: str, question: str = "") -> list[str]:
    return [c.status for c in audit_answer("\n\n".join(f"$${line}$$" for line in lines), question).claims]


# -- rounding ----------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("formula", "right", "wrong"),
    [
        (r"\frac{\pi(0.090)^{2}}{4}", r"6.3617\times10^{-3}", r"6.9617\times10^{-3}"),
        (r"\frac{0.00026}{0.090}", r"2.889\times10^{-3}", r"3.178\times10^{-3}"),
        (r"2(0.090)", "0.180", "0.198"),
        (r"(1.602\times10^{-19})(2.500)", r"4.005\times10^{-19}", r"4.405\times10^{-19}"),
        (r"\frac{6.626\times10^{-34}}{2}", r"3.313\times10^{-34}", r"3.013\times10^{-34}"),
        (r"\sqrt{0.00400}", "0.0632", "0.0695"),
    ],
)
def test_the_tolerance_is_as_small_as_the_numbers(formula, right, wrong):
    assert statuses(f"x = {formula} = {right}") == ["passed"]
    assert statuses(f"x = {formula} = {wrong}") == ["failed"]


def test_rounding_of_the_inputs_is_allowed():
    # 0.333 stands for 1/3: the result may carry the last place of the input.
    assert statuses(r"x = 3(0.333) = 1.000") == ["passed"]
    assert statuses(r"x = 1.000 - 0.999 = 0.0012") == ["passed"]
    assert statuses(r"x = 3(0.333) = 1.050") == ["failed"]


def test_a_result_of_zero():
    assert statuses(r"x = \sin(\pi) = 0") == ["passed"]
    assert statuses(r"x = 0.1 + 0.2 - 0.3 = 0") == ["passed"]


def test_a_value_carried_on_keeps_its_own_rounding():
    lines = (r"A = \frac{\pi(0.090)^{2}}{4} = 6.3617\times10^{-3}",)
    assert statuses(*lines, r"V = \frac{0.018}{A} = 2.829") == ["passed", "passed"]
    assert statuses(*lines, r"V = \frac{0.018}{A} = 3.112") == ["passed", "failed"]


# -- values from the question ------------------------------------------------------------------------------------------


def test_the_numbers_of_a_question():
    def numbers(question: str) -> list[float]:
        return [q.value for q in stated_values(question)]

    values = numbers(PIPE)
    for expected in (998, 1.002e-3, 0.018, 120, 0.09, 0.00026, 7, 0.62):
        assert any(v == pytest.approx(expected, rel=1e-9) for v in values), expected
    assert 7.5708236e-3 == pytest.approx(numbers("120 US gallons per minute")[0], rel=1e-6)
    assert 378.15 in numbers("enters at 105 °C")
    assert 1.2e-3 in numbers(r"$\mu = 1.2 \times 10^{-3}\,\mathrm{Pa\cdot s}$")
    assert 12500 in numbers("a load of 12,500 N")
    assert stated_values("") == ()


def test_the_numbers_of_a_term():
    numbers = printed_numbers(tokenize(r"\frac{(2.829)^{2}(5.86\times10^{-5})}{2(9.80665)}"))
    assert [n.value for n in numbers] == pytest.approx([2.829, 5.86e-5, 2, 9.80665])
    assert printed_numbers(tokenize(r"24\ \text{h}"))[0].value == 86400


def test_symbols_only_the_question_gives_a_value():
    right = (
        r"A = \frac{\pi D^{2}}{4} = \frac{\pi(0.090)^{2}}{4} = 6.3617\times10^{-3}\ \text{m}^{2}",
        r"V = \frac{Q}{A} = \frac{0.018}{6.3617\times10^{-3}} = 2.829\ \text{m/s}",
        r"Re = \frac{\rho V D}{\mu} = \frac{(998)(2.829)(0.090)}{1.002\times10^{-3}} = 2.536\times10^{5}",
        r"\frac{\varepsilon}{D} = \frac{0.00026}{0.090} = 2.889\times10^{-3}",
        r"\frac{V^{2}}{2g} = \frac{(2.829)^{2}}{2(9.80665)} = 0.4080\ \text{m}",
        r"H = \Delta z + 18.88 = 7 + 18.88 = 25.88\ \text{m}",
    )
    assert statuses(*right, question=PIPE) == ["passed"] * 6
    # Without the question nothing says what the symbols are.
    assert "failed" not in statuses(*right)
    assert statuses(*right).count("passed") < 6


@pytest.mark.parametrize(
    "line",
    [
        r"A = \frac{\pi D^{2}}{4} = \frac{\pi(0.090)}{4} = 0.070686",  # the square is missing
        r"A = \pi D^{2} = \frac{\pi(0.090)^{2}}{4} = 6.3617\times10^{-3}",  # another formula
        r"A = \frac{\pi D^{2}}{4} = \frac{\pi(0.080)^{2}}{4} = 5.0265\times10^{-3}",  # no diameter of the question
    ],
)
def test_a_wrong_substitution_is_not_confirmed(line):
    assert statuses(line, question=PIPE) == ["inconclusive"]


def test_a_symbol_keeps_the_value_it_was_given():
    first = r"A = \frac{\pi D^{2}}{4} = \frac{\pi(0.090)^{2}}{4} = 6.3617\times10^{-3}"
    assert statuses(first, r"x = \frac{L}{D} = \frac{120}{0.090} = 1333.3", question=PIPE) == ["passed", "passed"]
    # D cannot be 90 mm in one line and 7 m in the next.
    assert statuses(first, r"x = \frac{L}{D} = \frac{120}{7} = 17.143", question=PIPE) == ["passed", "inconclusive"]


def test_a_wrong_result_still_fails():
    line = r"A = \frac{\pi D^{2}}{4} = \frac{\pi(0.090)^{2}}{4} = 6.9617\times10^{-3}"
    assert statuses(line, question=PIPE) == ["failed"]


def test_rates_and_the_time_variable():
    question = "Oil with a specific heat of 1900 J/(kg·K) flows at 2.8 kg/s for 24 hours past a heater of 6.1718 kW."
    heat = r"C = \dot m c_p = (2.8\ \text{kg/s})(1900\ \text{J/(kg·K)}) = 5320\ \text{W/K}"
    energy = r"E = P t = 6.1718\ \text{kW} \times 24\ \text{h} = 148.12\ \text{kWh}"
    assert statuses(heat, energy, question=question) == ["passed", "passed"]


def test_a_unit_with_the_letter_of_a_variable():
    lines = (r"h(K) = 2K", r"C = (2.8\ \text{kg/s})(1900\ \text{J/(kg·K)}) = 5320\ \text{W/K}")
    assert statuses(*lines)[-1] == "passed"


def test_delta_is_a_product_in_mathematics():
    assert "failed" not in statuses(r"\Delta = b^{2} - 4ac", r"b = 5", question="Solve x^2 + 5x + 6 = 0.")


# -- cases a review of these checks found --------------------------------------------------------------------------------

PHYSICAL = "Compute the requested physical quantity in SI units: energy, force, pressure."


def statuses_in(answer: str, question: str = PHYSICAL) -> list[str]:
    return [c.status for c in audit_answer(answer, question).claims]


def test_a_number_too_large_for_a_float():
    assert statuses_in("$1 + 1 = 2$", "A star has mass 2 x 10^400 kg. Find the energy.") == ["passed"]
    assert "failed" not in statuses_in(r"$x = \frac{m}{2} = \frac{2 \times 10^{400}}{2}$", "A star has a mass of 3 kg.")


@pytest.mark.parametrize(
    "answer",
    [
        r"$F = \frac{(6.674 \times 10^{-11})(70)(60)}{4} = \frac{2.80 \times 10^{-7}}{4} = 7.0 \times 10^{-8}\,\mathrm{N}$",
        r"$F = \frac{(8.99 \times 10^9)(1.6 \times 10^{-19})^2}{(5.3 \times 10^{-11})^2} "
        r"= \frac{2.30 \times 10^{-28}}{2.81 \times 10^{-21}} = 8.2 \times 10^{-8}\,\mathrm{N}$",
        r"$Q = 0.852 \times 12.125 \times 45.125 = 466\,\mathrm{kW}$",
        r"$\Delta P = 0.998 \times 9.81 \times 25 = 245\,\mathrm{kPa}$",
        r"$p = 0.998 \times 9.81 \times 25 = 245$",
        r"For the hot end $\Delta T = 60 - 15 = 45$. The cold end has $\Delta T = 40 - 10 = 30$.",
        r"The first step has $\Delta U = 0$. The second has $\Delta U = 2 (12.47)(100) = 2494\,\mathrm{J}$.",
    ],
)
def test_right_answers_with_normal_rounding(answer):
    assert "failed" not in statuses_in(answer)


def test_a_difference_with_two_values_has_none():
    answer = r"$\Delta T = 60 - 15 = 45$ and $\Delta T = 40 - 10 = 30$, so $q = 2\Delta T = 90$."
    assert "failed" not in statuses_in(answer)
    assert "failed" in statuses_in(r"$\Delta T = 60 - 15 = 45$, so $q = 2\Delta T = 99$.")


@pytest.mark.parametrize(
    ("question", "answer"),
    [
        (
            "A Carnot engine works between a hot reservoir at 600 K and a cold reservoir at 300 K and takes in 500 J.",
            r"$\eta = 1 - \frac{T_H}{T_C} = 1 - \frac{300}{600} = 0.5$",
        ),
        (
            "A pump moves 0.0127 m^3/s through a pipe with an area of 0.00636 m^2. Find the velocity.",
            r"$v = \frac{A}{Q} = \frac{0.0127}{0.00636} = 2.0\,\mathrm{m/s}$",
        ),
        (
            "Water flows in a pipe with an inside diameter of 90 mm, an outside diameter of 100 mm and a length of 120 m.",
            r"$A_i = \frac{\pi D_i^2}{4} = \frac{\pi (0.100)^2}{4} = 7.854 \times 10^{-3}\,\mathrm{m^2}$",
        ),
        (
            "Water with a density of 1000 kg/m^3 flows at 2 m/s. Find the dynamic pressure.",
            r"$q = \frac{\rho v^2}{2} = \frac{2 (1000)^2}{2} = 10^6\,\mathrm{Pa}$",
        ),
        (
            "The pump has an efficiency of 79% and its motor one of 91%.",
            r"$x = \frac{\eta_{\text{pump}}}{\eta_{\text{motor}}} = \frac{0.91}{0.79} = 1.1519$",
        ),
    ],
)
def test_the_right_numbers_in_the_wrong_places_are_not_confirmed(question, answer):
    assert statuses_in(answer, question) == ["inconclusive"]


@pytest.mark.parametrize(
    ("question", "answer"),
    [
        (
            "A Carnot engine works between a hot reservoir at 600 K and a cold reservoir at 300 K and takes in 500 J.",
            r"$\eta = 1 - \frac{T_C}{T_H} = 1 - \frac{300}{600} = 0.5$",
        ),
        (
            "A pump moves 0.0127 m^3/s through a pipe with an area of 0.00636 m^2. Find the velocity.",
            r"$v = \frac{Q}{A} = \frac{0.0127}{0.00636} = 2.0\,\mathrm{m/s}$",
        ),
        (
            "Water flows in a pipe with an inside diameter of 90 mm, an outside diameter of 100 mm and a length of 120 m.",
            r"$A_i = \frac{\pi D_i^2}{4} = \frac{\pi (0.090)^2}{4} = 6.362 \times 10^{-3}\,\mathrm{m^2}$",
        ),
    ],
)
def test_the_right_numbers_in_the_right_places_are_confirmed(question, answer):
    assert statuses_in(answer, question) == ["passed"]


def test_a_symbol_that_fits_two_quantities_is_left_open():
    question = "Water flows in a pipe with an inside diameter of 90 mm and an outside diameter of 100 mm."
    for number, area in (("0.090", "6.362"), ("0.100", "7.854")):
        answer = rf"$A = \frac{{\pi D^2}}{{4}} = \frac{{\pi ({number})^2}}{{4}} = {area} \times 10^{{-3}}\,\mathrm{{m^2}}$"
        assert statuses_in(answer, question) == ["inconclusive"]


def test_the_words_of_the_question_choose_between_two_values():
    question = "The fittings have a loss coefficient of 11. The pump has an efficiency of 79% and its motor one of 91%."
    answer = r"$x = \frac{1}{\eta_{\text{pump}}\eta_{\text{motor}}} = \frac{1}{0.79 \times 0.91} = 1.3910$"
    assert statuses_in(answer, question) == ["passed"]


def test_a_value_carried_on_unrounded():
    assert statuses_in(r"$x = \frac{0.667}{2}$, $y = 3x = 1$, $z = 3000 x \approx 1000$") == ["passed", "passed"]


def test_a_short_decimal_worked_out_in_a_step_is_rounded():
    # The false alarm of a live run: 0.6093 x 93 is 56.665.
    assert statuses(r"T = 105-(0.6093)(105-12) = 105-56.66", question=PHYSICAL) == ["passed"]
    assert statuses(r"T = 105-(0.6093)(105-12) = 105-56.26", question=PHYSICAL) == ["failed"]
    assert statuses(r"T = 105-(0.6093)(105-12) = 105-62.33", question=PHYSICAL) == ["failed"]
    # A short decimal that was there before is exact.
    assert statuses(r"x = 1.25(4)(3) = 1.25(12) = 15.06", question=PHYSICAL) == ["failed"]


def test_the_smaller_one_is_the_minimum():
    values = (r"C_a = 5320", r"C_b = 7106")
    assert statuses(*values, r"r = \frac{C_{\min}}{C_{\max}} = \frac{5320}{7106} = 0.7487", question=PHYSICAL) == ["passed"]
    assert statuses(*values, r"r = \frac{C_{\min}}{C_{\max}} = \frac{7106}{5320} = 1.3357", question=PHYSICAL) == [
        "inconclusive"
    ]


def test_an_error_of_ten_percent_behind_a_power():
    assert statuses_in(r"$\sigma = \frac{32 (500)}{\pi (0.025)^3} = 2.95 \times 10^8\,\mathrm{Pa}$") == ["failed"]
    assert statuses_in(r"$\sigma = \frac{32 (500)}{\pi (0.025)^3} = 3.26 \times 10^8\,\mathrm{Pa}$") == ["passed"]


def test_a_decimal_of_one_digit_confirms_nothing():
    assert statuses_in(r"$x = \frac{1000 \times 2 \times 0.09}{0.001} = 250000$") == ["inconclusive"]
    assert statuses_in(r"$x = \frac{1000 \times 2 \times 0.09}{0.001} = 180000$") == ["passed"]


def test_a_whole_number_is_rounded_in_its_own_unit():
    assert statuses_in(r"$\frac{0.012}{3} \approx 9\,\mathrm{mm}$") == ["failed"]
    assert statuses_in(r"$\frac{0.0121}{3} \approx 4\,\mathrm{mm}$") == ["passed"]
