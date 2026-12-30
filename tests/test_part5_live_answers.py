"""Right answers of a live test with twelve engineering questions that a check had called wrong, each with a wrong neighbour."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from tribos.dynamis.engine import dynamis_simulate_ode
from tribos.verify.math_claims import audit_answer
from tribos.verify.units_audit import audit_units
from tribos.verify.verifier import _GOES_ON, TribosVerifier

SHAFT = ("A solid round shaft carries a bending moment of 900 N m and a torque of 1400 N m. The yield strength is 350 MPa. Find the "
         "smallest diameter for a safety factor of 2.5 (a) by the von Mises criterion and (b) by the Tresca criterion.")
SHAFT_ANSWER = r"""$\sigma = 32M/(\pi d^3)$ and $\tau = 16T/(\pi d^3)$, with $M=900\ \text{N m}$, $T=1400\ \text{N m}$ and
$\sigma_{allow}=350/2.5 = 140\ \text{MPa}$.

### a. by the von Mises criterion

$$d = \left[\frac{\sqrt{(32\times 900)^2+3(16\times 1400)^2}}{\pi(140\times 10^6)}\right]^{1/3} \approx 0.04789\ \text{m}$$

### b. by the Tresca criterion

$$\sqrt{\sigma^2+4\tau^2} = \sigma_{allow}$$

"""
SECOND_D = r"$$d = \left[\frac{\sqrt{(32\times 900)^2+4(16\times 1400)^2}}{\pi(140\times 10^6)}\right]^{1/3} \approx %s\ \text{m}$$"


def _failed(text, question):
    audit = audit_answer(text, query=question)
    return [c.text for c in audit.failed]


def test_a_part_that_works_out_its_own_diameter_is_not_checked_with_the_one_before():
    assert not _failed(SHAFT_ANSWER + SECOND_D % "0.04947", SHAFT)
    assert _failed(SHAFT_ANSWER + SECOND_D % "0.05947", SHAFT)
    assert _failed(SHAFT_ANSWER + "So the same diameter is enough.", SHAFT)  # no new d: the equation is about the first one


REACTOR = "A batch reactor starts at 350 K. Find the time to reach 90 % conversion in minutes."


def test_the_start_of_an_integration_is_no_other_result_for_the_time():
    text = r"Integration from $X=0$ at $t=0$ to $X=0.9$ gives $t \approx 1.389\ \text{min}$."
    assert not _failed(text, REACTOR)


SLOPE = "Fit a line to the readings. Find (a) the slope in mV/N and (b) the standard error of the slope in mV/N."


@pytest.mark.parametrize("label", ["(b) = %s", "- (b) = %s", "**(b)** = %s", "$(b) = %s$"])
def test_the_label_of_a_part_is_no_quantity(label):
    text = "$$ b = \\frac{1302}{1750} = 0.744\\ \\mathrm{mV/N}. $$\n\n(a) = 0.744 mV/N\n" + label % "0.01437 mV/N"
    assert not _failed(text, SLOPE)


def test_the_quantity_itself_is_still_compared():
    text = "$$ b = \\frac{1302}{1750} = 0.744\\ \\mathrm{mV/N}. $$\n\nSo $b = 0.844\\ \\mathrm{mV/N}$."
    assert _failed(text, SLOPE)


@pytest.mark.parametrize("behind,goes_on", [(r"\,e^{-1000t}\sin 3000t", True), (r" \mathrm{e}^{-t}", True), (r"e^{-t}", True),
                                            (r"\ \text{A}", False), (r"\,\mathrm{eV}", False), (" at the end", False)])
def test_the_factor_before_an_exponential_is_no_value_of_the_current(behind, goes_on):
    assert bool(_GOES_ON.match(behind)) is goes_on


@pytest.mark.parametrize("question", ["A mass m = 1 kg on a spring k = 16 N/m.", "A mass m = 1 kg on a spring with k = 16 N/m and c = 2 N s/m."])
def test_two_given_values_without_a_comma_stay_two_values(question):
    assert not _failed(r"With $m=1\,\mathrm{kg}$ and $k=16\ \mathrm{N/m}$.", question)
    assert len(_failed(r"With $m=2\,\mathrm{kg}$ the mass is heavy.", question)) == 1


CONVERSION = {"d": SimpleNamespace(success=True, tool_name="dynamis_simulate_ode", data=dynamis_simulate_ode(
    {"X": "1.65*(1 - X)"}, {"X": 0.0}, (0, 1.3895), units={"t": "min"}))}


def _state(text):
    return TribosVerifier()._check_simulation_values(text, CONVERSION, [], [], [], REACTOR)


@pytest.mark.parametrize("minutes", ["1.39 min", r"1.39$ min", r"1.39\ \text{min}$", r"1.39\,\mathrm{min}$", "1.39 min with k in 1/min"])
def test_minutes_are_no_minimum(minutes):
    assert _state(f"Integration from X = 0 to X = 0.9 gives t = {minutes}.") == (2, 0)


@pytest.mark.parametrize("words", ["The minimum of X is", "The min value is X =", "After 5 min the minimum is X ="])
def test_a_wrong_minimum_is_still_found(words):
    assert _state(f"{words} 0.9.") == (0, 1)


BEAM = ("A steel beam rests on a pin at A (x = 0) and a roller at B (x = 6 m). It carries a uniform load of 8 kN/m between A and B. "
        "Find (a) the reaction at A in kN and (b) the largest sagging moment in kN m.")
MOMENT = ("$$R_A = 20.67\\ \\text{kN}.$$\n\nWith $x$ in metres, $M(x)=R_A x-4x^2$. Zero shear occurs at $$x_0 = R_A/8 = 2.5833\\ \\text{m}.$$\n\n"
          "$$M_{\\max}=R_A x_0-4x_0^2 = R_A^2/16 = %s\\ \\text{kN}\\,\\text{m}.$$")


def test_a_bare_number_of_the_question_is_a_value_put_in():
    assert not _failed(MOMENT % "26.7", BEAM)
    assert audit_units(MOMENT % "26.7", BEAM)["inconsistent"] == []


def test_a_factor_that_the_question_does_not_give_is_none():
    text = "$$R_A = 20.67\\ \\text{kN}.$$\n\n$$x_0 = R_A/5 = 2.5833\\ \\text{m}.$$"
    assert audit_units(text, BEAM)["inconsistent"]
