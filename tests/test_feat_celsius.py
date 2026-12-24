"""Temperatures in degrees Celsius in the equations of an answer."""

from __future__ import annotations

import pytest

from tribos.verify.latex_math import tokenize
from tribos.verify.math_claims import audit_answer
from tribos.verify.stated_units import celsius_tokens

EXCHANGER = (
    "A counterflow heat exchanger: oil with a specific heat of 1900 J/(kg·K) enters at 105 °C with 2.8 kg/s; water with "
    "a specific heat of 4180 J/(kg·K) enters at 12 °C with 1.7 kg/s. At what temperature in °C does the oil leave?"
)


def statuses(*lines: str, question: str = EXCHANGER) -> list[str]:
    return [c.status for c in audit_answer("\n\n".join(f"$${line}$$" for line in lines), question).claims]


@pytest.mark.parametrize(
    "written",
    [r"^\circ\text{C}", r"^{\circ}\mathrm{C}", r"\ \text{°C}", "°C", r"~^\circ C", r"\,\mathrm{^\circ C}", "℃"],
)
def test_every_way_to_write_it(written):
    assert [t.value for t in celsius_tokens(tokenize(f"48.34{written}"))] == ["48.34", "°C"]
    assert statuses(f"T = 105 - 56.66 = 48.34{written}") == ["passed"]
    assert statuses(f"T = 105 - 56.66 = 58.34{written}") == ["failed"]


def test_an_angle_times_c_stays_an_angle():
    assert [t.value for t in celsius_tokens(tokenize(r"60^\circ C"), letter=False)] == ["60", "^", "circ", "C"]
    assert [t.value for t in celsius_tokens(tokenize(r"\sin(30^\circ)"))][-3:] == ["^", "circ", ")"]


def test_a_difference_times_a_heat_capacity_rate():
    line = r"q = (5320\ \text{W/K})(105-12)\ ^\circ\text{C} = 4.9476\times10^{5}\ \text{W}"
    assert statuses(line) == ["passed"]
    assert statuses(line.replace("4.9476", "5.4424")) == ["failed"]
    assert statuses(line.replace("4.9476", "3.9581")) == ["failed"]
    assert statuses(r"Q = (2\ \text{kg})(4180\ \text{J/(kg·°C)})(10\ \text{°C}) = 83600\ \text{J}") == ["passed"]


def test_a_temperature_less_a_difference():
    line = r"T = 105\ ^\circ\text{C} - \frac{3.015\times10^{5}\ \text{W}}{5320\ \text{W/K}} = 105 - 56.67"
    assert statuses(line, r"T \approx 48.33\ ^\circ\text{C}") == ["passed", "passed"]
    assert statuses(line, r"T \approx 58.34\ ^\circ\text{C}") == ["passed", "failed"]
    assert statuses(line.replace("56.67", "66.67")) == ["failed"]


def test_a_carried_rounding_is_no_error():
    # 56.66 comes from the unrounded 301431 W; the printed numbers give 56.67, within the rounding of 3.015e5.
    line = r"T = 105\ ^\circ\text{C} - \frac{3.015\times10^{5}\ \text{W}}{5320\ \text{W/K}} = 105 - 56.66"
    assert statuses(line) == ["passed"]


def test_the_same_temperature_in_kelvin():
    assert statuses(r"T = 25\ ^\circ\text{C} = 298.15\ \text{K}") == ["passed"]
    assert statuses(r"T = 25\ ^\circ\text{C} = 298\ \text{K}") == ["passed"]
    assert statuses(r"T = 25 + 273.15 = 298.15\ \text{K}") == ["passed"]
    assert statuses(r"T = 25\ ^\circ\text{C} = 318\ \text{K}") == ["failed"]
    assert "failed" not in statuses(r"T = 25\ ^\circ\text{C}", r"T = 298.15\ \text{K}")


def test_an_absolute_temperature_in_a_product_is_no_error():
    gas = r"p = \frac{(1)(8.314)(25\ ^\circ\text{C})}{0.5} = 4957.6"
    assert "failed" not in statuses(gas)
    assert "failed" not in statuses(r"T = 25\ ^\circ\text{C}", r"p = \frac{8.314 T}{0.5} = \frac{8.314(298.15)}{0.5} = 4957.6")


def test_inequalities_between_the_scales():
    assert "failed" not in statuses(r"105\ ^\circ\text{C} > 373.15\ \text{K}")
    assert statuses(r"48.34\ ^\circ\text{C} < 105\ ^\circ\text{C}") == ["passed"]
    assert statuses(r"148.34\ ^\circ\text{C} < 105\ ^\circ\text{C}") == ["failed"]


def test_the_temperatures_of_the_question():
    capacity = r"C = (2.8\ \text{kg/s})(1900\ \text{J/(kg·K)}) = 5320\ \text{W/K}"
    right = r"x = C(T_{h,\text{in}}-T_{c,\text{in}}) = (5320\ \text{W/K})(105-12)\ ^\circ\text{C} = 4.9476\times10^{5}\ \text{W}"
    wrong = right.replace("105-12", "12-105").replace("= 4.9476", "= -4.9476")
    assert statuses(capacity, right) == ["passed", "passed"]
    assert statuses(capacity, wrong) == ["passed", "inconclusive"]
