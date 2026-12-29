r"""A value that changes with time is stated at several instants of one answer; that is no contradiction.

Seen in the desktop application: "stopping at $y=0$ ... the height is $y = 25.218$ m" was reported as contradicted,
because the ground's "y = 0" was taken as the value of y everywhere. The same question showed the air density as a mass
and the gravitational acceleration as a length."""

import pytest

from tribos.agents.entity_lexicon import find_offline_quantities
from tribos.verify.math_claims import FAILED, audit_answer
from tribos.verify.moments import changing_names, event_times, instant, places

QUESTION = """A baseball (mass 0.145 kg, diameter 0.074 m, constant drag coefficient 0.35) is hit at 45 m/s, 35° above the \
horizontal, from a height of 1.0 m. Air density is 1.225 kg/m³, g = 9.81 m/s². There is quadratic air drag, no wind and \
no spin. The ground is at y = 0.
"""
PARTS = """
1. Derive the equations of motion and the terminal speed.
2. Find the maximum height above the ground and the time it is reached.
3. Find the flight time and the horizontal range.
4. Find the impact speed and the impact angle below the horizontal.
5. Find the fraction of the initial mechanical energy (potential energy measured from the ground) lost to drag.
6. Find the range without drag and the percentage by which drag reduces it.

Check the numerical results with a second method.
"""
ANSWER = r"""With quadratic drag, the ball's terminal speed is 39.28 m/s; it peaks at 25.218 m after 2.068 s, lands after 4.470 s at 109.635 m with impact speed 25.93 m/s at 49.5° below horizontal, loses 67.1% of its initial mechanical energy to drag, and would carry 195.391 m without drag (a 43.9% reduction).

### 1. Equations of motion and terminal speed

The drag force is $F_d = \tfrac12\rho C_d A |\mathbf v|^2$ directed opposite the velocity, with $A = \pi d^2/4 = \pi(0.074\ \text{m})^2/4 = 4.30084\times10^{-3}\ \text{m}^2$. Defining $k = \tfrac12\rho C_d A/m$ gives $k = (0.5)(1.225)(0.35)(4.30084\times10^{-3})/(0.145) = 6.35857\times10^{-3}\ \text{m}^{-1}$. The launch components are $v_x(0) = 45\cos35^\circ = 36.8618\ \text{m/s}$ and $v_y(0) = 45\sin35^\circ = 25.8109\ \text{m/s}$. With $x(0)=0$, $y(0)=1.0\ \text{m}$, and $g=9.81\ \text{m/s}^2$,

$$\dot x = v_x,\qquad \dot y = v_y,$$
$$\dot v_x = -k\sqrt{v_x^2+v_y^2}\,v_x,\qquad \dot v_y = -g - k\sqrt{v_x^2+v_y^2}\,v_y.$$

At terminal fall the drag balances weight, $\tfrac12\rho C_d A v_t^2 = mg$, so

$$v_t = \sqrt{\frac{g}{k}} = \sqrt{\frac{9.81}{0.00635857}} = 39.28\ \text{m/s}.$$

### 2. Maximum height and time

Integrating the system with DOP853 and stopping at $y=0$, the vertical velocity passes through zero at $t = 2.068\ \text{s}$, where the height is $y = 25.218\ \text{m}$ above the ground.

### 3. Flight time and horizontal range

The integration reaches $y=0$ at $t = 4.470\ \text{s}$, at which point $x = 109.635\ \text{m}$, so the flight time is 4.470 s and the horizontal range is 109.635 m. An independent LSODA integration gives the same stopping time and range, confirming the result.

### 4. Impact speed and angle

At impact the velocity components are $v_x = 16.8328\ \text{m/s}$ and $v_y = -19.7191\ \text{m/s}$, so the impact speed is $\sqrt{16.8328^2 + 19.7191^2} = 25.93\ \text{m/s}$ and the angle below the horizontal is $\tan^{-1}(19.7191/16.8328) = 49.5^\circ$.

### 5. Fraction of initial mechanical energy lost to drag

The initial mechanical energy (potential energy measured from the ground) is $E_i = \tfrac12 m v_0^2 + mgy_0 = \tfrac12(0.145)(45)^2 + (0.145)(9.81)(1.0) = 148.23\ \text{J}$, and the energy at impact is $E_f = \tfrac12 m v^2 = \tfrac12(0.145)(25.93)^2 = 48.73\ \text{J}$. The fraction lost to drag is $(E_i - E_f)/E_i = (148.23 - 48.73)/148.23 = 0.671$, i.e. 67.1%.

### 6. Range without drag and percentage reduction

Without drag, the flight time solves $y_0 + v_{0y}t - \tfrac12gt^2 = 0$, giving $t = [v_{0y} + \sqrt{v_{0y}^2 + 2gy_0}]/g = [25.8109 + \sqrt{25.8109^2 + 2(9.81)(1.0)}]/9.81 = 5.3006\ \text{s}$, and the range is $v_x t = (36.8618)(5.3006) = 195.391\ \text{m}$, agreeing with the closed-form analytic expression and the drag-free integration. Drag reduces the range by $(195.391 - 109.635)/195.391 = 0.439$, i.e. 43.9%.
"""


def failed(answer: str, question: str = "") -> list[str]:
    return [f"{c.text}: {c.detail}" for c in audit_answer(answer, question).claims if c.status == FAILED]


@pytest.mark.parametrize("question", [QUESTION + PARTS, QUESTION, ""], ids=["parts", "one piece", "no question"])
def test_the_correct_answer_seen_in_the_application_is_not_contradicted(question):
    assert failed(ANSWER, question) == []


def test_a_wrong_number_in_that_answer_is_still_found():
    wrong = ANSWER.replace("= 39.28\\ \\text{m/s}", "= 49.28\\ \\text{m/s}")
    assert wrong != ANSWER
    assert failed(wrong, QUESTION + PARTS)


@pytest.mark.parametrize("answer", [
    r"With $\dot y = v$, at $t = 2$ s the height is $y = 5$ m. At $t = 2$ s the height is $y = 7$ m.",
    r"The mass is $m = 2$ kg. The mass is $m = 3$ kg.",
    r"With $\dot m = 0.5$ kg/s, the mass is $m = 2$ kg. The mass is $m = 3$ kg.",
], ids=["same instant", "constant", "flow rate"])
def test_a_real_contradiction_is_still_reported(answer):
    assert failed(answer, "")


def test_two_instants_of_a_changing_name_are_two_values():
    assert failed(r"With $\dot y = v$, at $t = 2$ s the height is $y = 5$ m. At $t = 3$ s the height is $y = 7$ m.") == []


def test_names_that_change_with_time():
    assert changing_names(r"$\dot{v}_x$, $\ddot y$, $\frac{dT}{dt}$, $z(t)$, $\dot{Q}$, $k(2+x)$") == {"v_x", "y", "T", "z"}


def test_a_place_is_no_value_but_an_evaluation_point_is():
    assert places("The ground is at y = 0.") == {"y"}
    assert places("Find the slope at x = 2.") == set()


def test_only_a_time_at_which_something_happens_is_an_instant():
    assert event_times(r"It peaks at $t = 2.068\ \text{s}$ and lands when t = 4.47 s; $t = 300$ s of cooling") == {2.068, 4.47}


def test_the_time_a_sentence_gives():
    assert instant("It started at $t = 1$ s. At $t = 2.5$ s, ", "") == 2.5
    assert instant("The ball reaches ", "$ at $t = 4.47$ s") == 4.47
    assert instant("It started at $t = 1$ s. Then ", ", later at t = 3") is None


@pytest.mark.parametrize(("text", "units", "kind"), [
    ("Air density is 1.225 kg/m³", "kg/m³", "density"),
    ("Water has 1000 kg/m^3", "kg/m^3", "density"),
    ("Gravity is g = 9.81 m/s²", "m/s²", "acceleration"),
    ("The plate has an area of 4 m²", "m²", "area"),
    ("The mass is 0.145 kg.", "kg", "mass"),
    ("The spring has k = 5 N/m", "N/m", "stiffness"),
])
def test_a_quantity_keeps_its_whole_unit(text, units, kind):
    assert [(h["units"], h["physical_type"]) for h in find_offline_quantities(text)] == [(units, kind)]


def test_a_longer_unit_is_not_read_as_its_first_part():
    assert [q["units"] for q in find_offline_quantities("Water has a specific heat of 4180 J/(kg K)")] == ["J/(kg K)"]


def test_a_rate_is_not_read_as_the_quantity_itself():
    from tribos.verify.units_audit import audit_units

    launch = r"The ball starts at $x = 2\ \text{m}$ with $v = 3\ \text{m/s}$"
    assert audit_units(launch + r", and $\dot x = v$.")["inconsistent"] == []
    assert audit_units(launch + r", and $x = v$.")["inconsistent"]
