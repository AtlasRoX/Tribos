"""Rounded values in the unit check, and the number the grader reads from a boxed answer that names its quantity."""

from __future__ import annotations

import pytest

from tribos.evals.scoring import extract_numeric_answer
from tribos.verify.units_audit import audit_units


def failed(*lines: str) -> list[str]:
    return [i["statement"] for i in audit_units("\n\n".join(f"$${line}$$" for line in lines))["inconsistent"]]


DIAMETER = r"D = 4.026\ \text{in} = 0.1022604\ \text{m}"
AREA = r"A=\frac{\pi D^{2}}{4}"


@pytest.mark.parametrize(("value", "holds"), [
    (r"8.213057\times10^{-3}", True),
    (r"8.21\times10^{-3}", True),
    (r"8.25\times10^{-3}", False),
    (r"9.5\times10^{-3}", False),
])
def test_a_formula_is_compared_with_the_rounded_value_of_its_name(value, holds):
    lines = (DIAMETER, AREA, rf"A=\frac{{\pi(0.1022604\ \text{{m}})^{{2}}}}{{4}}={value}\ \text{{m}}^{{2}}")
    assert (failed(*lines) == []) is holds


@pytest.mark.parametrize(("energy", "holds"), [("16.02", True), ("16.4", False)])
def test_rounded_values_inside_a_formula_count(energy, holds):
    # The speed is 2.8304 m/s, printed as 2.83; 4 kg is given and exact.
    lines = (r"M = 4\ \text{kg}", r"v = \frac{8.4912\ \text{m}}{3\ \text{s}} = 2.83\ \text{m/s}",
             rf"\frac{{M v^2}}{{2}} = {energy}\ \text{{J}}")
    assert (failed(*lines) == []) is holds


def test_given_values_stay_exact():
    lines = (r"M = 2\ \text{kg}", r"a = 3\ \text{m/s^2}")
    assert failed(*lines, r"M a = 6.0\ \text{N}") == []
    assert failed(*lines, r"M a = 6.9\ \text{N}")


@pytest.mark.parametrize(("boxed", "value"), [
    (r"\theta(7\ \text{s})\approx -0.868342\ \text{rad}", -0.868342),
    (r"\theta(t=7\ \text{s}) = 0.4\ \text{rad}", 0.4),
    (r"\theta_{t=7}=0.4\ \text{rad}", 0.4),
    (r"P(2\ \text{h}) = 1.5\times 10^{3}\ \text{W}", 1500.0),
    (r"0.4\ \text{rad at } t = 7\ \text{s}", 0.4),
    (r"\text{0.4 rad at } t = 7\ \text{s}", 0.4),
    (r"T = 300\ \text{K} = 26.85\ \text{C}", 300.0),
    (r"x = 42.5\ \text{m}", 42.5),
])
def test_the_number_after_the_name_is_the_answer(boxed, value):
    assert extract_numeric_answer(rf"So $$\boxed{{{boxed}}}$$") == pytest.approx(value)
