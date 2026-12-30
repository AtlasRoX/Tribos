r"""Right answers of the live questions that a check had called wrong, each with a wrong neighbour: a function at a number without
its unit, a range for a name, a place that the question names, and the value at infinity."""

from __future__ import annotations

import pytest

from tribos.dynamis.engine import dynamis_simulate_ode
from tribos.tools.registry import ToolResult
from tribos.verify.math_claims import audit_answer
from tribos.verify.result_record import given_values
from tribos.verify.verifier import TribosVerifier

TANK = ("The reactions A -> B -> C (k1 = 0.5 1/min, k2 = 0.2 1/min) run in one stirred tank with a feed of 2 mol/L of A. Find the "
        "concentration of B in mol/L at a residence time of 3 min.")
TANK_ANSWER = r"""With $C_{A0}=2\ \text{mol/L}$,

$$C_B(\tau) = \frac{k_1\tau C_{A0}}{(1+k_1\tau)(1+k_2\tau)}.$$

With $k_1=0.5\ \text{min}^{-1}$, $k_2=0.2\ \text{min}^{-1}$ and $\tau=3\ \text{min}$,

$$C_B(3) = %s\ \text{mol/L}.$$
"""
BEAM = "A beam carries P = 10 kN at x = 8 m and rests on supports at x = 0 and x = 6 m. E = 200 GPa. Find the deflection in mm."


def _failed(text, question):
    return [c.text for c in audit_answer(text, query=question).failed]


@pytest.mark.parametrize("working", ["", r"\frac{(0.5)(3)(2)}{(1+1.5)(1+0.6)} = "])
def test_a_function_at_a_number_of_minutes(working):
    assert not _failed(TANK_ANSWER % (working + "0.75"), TANK)
    assert _failed(TANK_ANSWER % (working + "0.85"), TANK)
    assert _failed(TANK_ANSWER % (working + "7.5"), TANK)


def test_a_range_is_no_statement_about_a_value():
    assert not _failed(r"The load is at $x=3\,$m. On the overhang let $u=x-6$, $0\le u\le 2\,$m.", BEAM)
    assert _failed(r"The load is at $x=3\,$m. Let $u=x-6$. Then $u=2$.", BEAM)
    assert _failed(r"With $D=1.4$ the condition $0\le D\le 1$ holds.", BEAM)


def test_a_place_gives_the_coordinate_no_value():
    question = "A beam carries P = 10 kN at x = 8 m. Find the deflection in mm."
    assert "x" not in given_values(question) and given_values(question)["P"]["value"] == 10
    assert not _failed(r"The total load acts at $x=3\,$m.", question)


STEP = {"d": ToolResult(success=True, tool_name="dynamis_simulate_ode", data=dynamis_simulate_ode({"y": "v", "v": "1 - v"}, {"y": 0.0, "v": 0.0}, (0, 10)))}


def test_no_run_reaches_infinity():
    def failed(text):
        return TribosVerifier()._check_simulation_values(text, STEP, [], [], [], "Find the largest value.")[1]
    assert failed(r"By the final-value theorem $y(\infty)=1$.") == 0
    assert failed("The final value is y = 1.") == 1
