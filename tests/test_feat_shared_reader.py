r"""The readings that math_claims, units_audit and the verifier share (tribos/verify/statements.py), and the check of the list of
results at the end of an answer that is built on them."""

import pytest

from tribos.verify.conclusions import list_conflicts
from tribos.verify.math_claims import audit_answer
from tribos.verify.second_values import part_labels
from tribos.verify.statements import as_read, listed_results, role_of_value
from tribos.verify.units_audit import audit_units

ANSWER = r"""The reaction at A follows from the moments:

$$R_A = \frac{10 \cdot 4}{6} = 6.667\ \text{kN}$$

and the deflection is $\delta = 12.4\ \text{mm}$ with an angle of $31.5^\circ$.

**Results**

- (a) = 6.67 kN
- (b) = 12.4 mm
- (c) = 31.5°
"""


def test_a_label_is_no_quantity_and_positions_stay():
    text = "- (b) = 0.0144 mV/N\n4 degrees of freedom, turned by 4 degrees"
    read = as_read(text)
    assert len(read) == len(text)
    assert "(b)" not in read and read.index("0.0144") == text.index("0.0144")
    assert "of freedom" not in read and read.endswith("turned by 4 degrees")
    assert as_read("f(a) = 3") == "f(a) = 3"


def test_the_list_at_the_end_is_read_with_part_value_and_unit():
    listed = listed_results(ANSWER)
    assert [(item.part, item.number) for item in listed] == [("a", "6.67"), ("b", "12.4"), ("c", "31.5")]
    assert listed[0].text == "6.67 kN"
    assert ANSWER[listed[0].position:].startswith("- (a)")
    assert listed_results("One value only:\n(a) = 3 kN") == []
    assert listed_results("(a) = 3 kN\n(a) = 4 kN") == []  # the same part twice is no list of results


def test_a_right_list_has_no_conflict():
    assert list_conflicts(ANSWER) == []


@pytest.mark.parametrize("right, wrong", [("6.67 kN", "7.67 kN"), ("12.4 mm", "14.2 mm"), ("(c) = 31.5", "(c) = 35.1")])
def test_a_changed_value_in_the_list_is_found(right, wrong):
    changed = ANSWER.replace("- (c) = 31.5", "- " + wrong) if "(c)" in right else ANSWER.replace(right, wrong)
    assert changed != ANSWER
    (conflict,) = list_conflicts(changed)
    assert conflict["status"] == "failed"
    assert any(c.kind == "conclusion" and c.status == "failed" for c in audit_answer(changed).claims)


def test_a_value_in_another_unit_or_rounded_is_the_same():
    text = "$d = 0.04947$ m and $\\eta = 0.3517$.\n\n(a) d = 49.5 mm\n(b) efficiency: 35.17 %\n"
    assert list_conflicts(text) == []


def test_a_value_the_working_does_not_have_is_open_and_not_false():
    text = "The force is $F = 3.2$ kN.\n\n(a) = 3.2 kN\n(b) = 81.7 K\n"
    (conflict,) = list_conflicts(text)
    assert conflict["status"] == "inconclusive"


@pytest.mark.parametrize("before, after, role", [
    ("the pressure starts at ", " bar", "initial"),
    ("the maximum speed is ", " m/s", "max"),
    ("x reached ", " at the end", "final"),
    ("the speed is ", " m/s", "range"),
    ("after 1.389 min the level is ", " m", "range"),
    ("the largest value is 9 bar and the mean is ", " bar", "mean"),  # "largest" belongs to the 9
    ("the mean is ", " bar and the largest value is 9 bar", "mean"),
])
def test_the_role_of_a_value_comes_from_the_nearest_words(before, after, role):
    assert role_of_value(before, after) == role


def test_parts_are_headed_with_a_letter_and_a_point_too():
    assert [label for _at, label in part_labels("### a. The slope\ntext\n\n### (b) The force\ntext")] == ["a", "b"]


def test_degrees_of_freedom_and_a_fitted_line_are_no_unit_errors():
    assert audit_units("With $n - 1 = 4$ degrees of freedom the line is $y = 4.4933 + 0.744 x$ for $x = 3$ m.")["inconsistent"] == []
