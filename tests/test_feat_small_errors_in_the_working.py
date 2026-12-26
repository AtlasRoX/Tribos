"""The sphere's first live answer in one call was right, but its working gave k = 2.421e-3 for 2.4245e-3 and scored 1.0, and
the run was called "partial" for a missing \boxed{} that was there (57 of 126 saved answers had this)."""

from __future__ import annotations

import pytest

from tribos.agents.deliverables import assess
from tribos.verify.math_claims import audit_answer
from tribos.verify.verifier import TribosVerifier

Q = "How far away in m does the sphere land?"


def _status(tex: str, query: str = Q) -> list[str]:
    return [c.status for c in audit_answer(f"$${tex}$$", query).claims]


@pytest.mark.parametrize("tex", [
    r"k=\frac12(1.225\ \text{kg/m}^3)(0.35)(0.011310\ \text{m}^2)=2.421\times10^{-3}\ \text{kg/m}",
    r"k=\frac12(1.225\ \text{kg/m}^{3})(0.35)(1.1310\times10^{-2}\ \text{m}^{2})=2.4211\times10^{-3}\ \text{kg/m}",
    r"F=(1.200\ \text{kg})(9.810\ \text{m/s}^2)=11.81\ \text{N}",
    r"Q=(2.500\ \text{kg})(4180\ \text{J/kg})=10.49\ \text{kJ}",
    r"v=32\sin(28^\circ)=15.0242\ \text{m/s}",
    r"v=32\cos 28^\circ=28.354\ \text{m/s}",
    r"v=32\cos(28°)=28.354",
])
def test_an_error_below_half_a_percent_is_reported(tex):
    assert "failed" in _status(tex)


@pytest.mark.parametrize("tex", [
    r"k=\frac12(1.225\ \text{kg/m}^3)(0.35)(0.011310\ \text{m}^2)=2.4245\times10^{-3}\ \text{kg/m}",
    r"k=\frac12(1.225\ \text{kg/m}^3)(0.35)(0.0113\ \text{m}^2)=2.4245\times10^{-3}\ \text{kg/m}",  # the area is rounded
    r"F=(1.200\ \text{kg})(9.810\ \text{m/s}^2)=11.77\ \text{N}",
    r"Q=(2.500\ \text{kg})(4180\ \text{J/kg})=10.45\ \text{kJ}",
    r"v=32\sin(28^\circ)=15.023\ \text{m/s}",
    r"v=32\cos 28^{\circ}=28.254\ \text{m/s}",
    r"v=32\cos(28°)=28.254",
    r"\theta=\arctan(0.5)=26.565^\circ",
    r"a=\frac{12.00\ \text{N}}{3.000\ \text{kg}}=4.000\ \text{m/s}^2",
    r"E=\frac12(2.000\ \text{kg})(3.000\ \text{m/s})^2=9.000\ \text{J}",
])
def test_a_correct_line_passes(tex):
    assert "failed" not in _status(tex) and "passed" in _status(tex)


@pytest.mark.parametrize("tex", [
    r"L=251.267\ \text{fm}\approx 251.271\ \text{fm}",  # two printed values, nothing worked out
    r"E=(3.000\ \text{cal})=12.56\ \text{J}",  # another calorie
    r"V=\frac{(1\ \text{mol})(8.314\ \text{J/(mol K)})(273\ \text{K})}{101325\ \text{Pa}}=0.02241\ \text{m}^3",
])
def test_what_a_unit_or_a_restatement_explains_is_no_error(tex):
    assert "failed" not in _status(tex)


def test_the_rounding_of_a_coefficient_has_the_size_of_its_power_of_ten():
    assert "failed" in _status(r"0.0024246\,x^2+x=2.018\times10^{-3}x^2+x\quad\text{for all real }x")
    assert "failed" not in _status(r"0.0020183\,x^2+x=2.018\times10^{-3}x^2+x\quad\text{for all real }x")


def _defects(tex: str) -> list[str]:
    report = TribosVerifier().verify_response(Q, f"$${tex}$$", {})
    return [str(d.severity.value) for d in report.defects if d.category == "MATH_CONSISTENCY"]


def test_a_slip_in_one_line_weighs_less_than_a_wrong_value():
    line = r"k=\frac12(1.225\ \text{kg/m}^3)(0.35)(0.011310\ \text{m}^2)="
    assert _defects(line + r"2.421\times10^{-3}\ \text{kg/m}") == ["MAJOR"]
    assert _defects(line + r"2.721\times10^{-3}\ \text{kg/m}") == ["CRITICAL"]
    assert _defects(r"F=(1.200\ \text{kg})(9.810\ \text{m/s}^2)=\boxed{11.81\ \text{N}}") == ["CRITICAL"]
    assert _defects(r"F=(1.200\ \text{kg})(9.810\ \text{m/s}^2)=11.81\ \text{N}$$ so $$\boxed{11.81\ \text{N}}") == ["CRITICAL"]
    assert _defects(r"x=(1.200)(9.810)=11.81") == ["CRITICAL"]


BOXED = "How far does it land? Write the equations, and state the final value in \\boxed{}."


def _item(question: str, answer: str) -> dict:
    return next(i for i in assess(question, answer) if "missing" in i["status"] or i["quantity"])


def test_a_box_that_is_there_is_not_missing():
    found = _item(BOXED, r"The sphere lands at $$\boxed{77.293\ \text{m}}.$$")
    assert found["status"] == "addressed" and "77.293" in found["where"]


@pytest.mark.parametrize("answer", ["The sphere lands 77.293 m away.", r"It lands at $\boxed{}$."])
def test_a_box_that_is_not_there_or_is_empty_is_missing(answer):
    assert _item(BOXED, answer)["status"] == "missing"


def test_one_value_in_the_box_answers_the_one_that_is_asked_for():
    assert _item("Find the profit-maximizing price.", r"With $MR=MC$, $$\boxed{45}$$")["status"] == "addressed"
    two = assess("Calculate the damping ratio. Calculate the settling time.", r"$$\boxed{45}$$")
    assert [i["status"] for i in two] == ["missing", "missing"]  # one box does not say which of them it holds
