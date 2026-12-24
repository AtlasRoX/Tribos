"""A value converted to another unit is one quantity; a wrong conversion is still wrong (tribos/verify/stated_units.py)."""

from __future__ import annotations

import pytest

from tribos.verify.latex_math import tokenize
from tribos.verify.math_claims import audit_answer
from tribos.verify.stated_units import Quantity, factor, off_by_conversion, read_unit, same_quantity

HP = r"$$P_m = \frac{7.5316}{0.91} = 8.2765\ \text{hp}$$"


def failures(*lines: str) -> list[str]:
    return [c.detail for c in audit_answer("\n\n".join(lines)).failed]


@pytest.mark.parametrize(
    "lines",
    [
        (HP, r"$$P_m = 8.2765 \times 0.74570 = 6.1718\ \text{kW}$$"),  # the live false alarm of v2_dev_uni02
        (HP, r"$$P_m = 8.2765 \times 0.746 = 6.174\ \text{kW}$$"),  # a factor printed with three digits
        (r"$$L = 12.5\ \text{ft}$$", r"$$L = 12.5 \times 0.3048 = 3.81\ \text{m}$$"),
        (r"$$L = 2.5\ \text{in}$$", r"$$L = 2.5 \times 25.4 = 63.5\ \text{mm}$$"),
        (r"$$Q = 140\ \text{gal/min}$$", r"$$Q = 140 \times 0.002228 = 0.31192\ \text{ft}^3/\text{s}$$"),
        (r"$$p = 85\ \text{psi}$$", r"$$p = 85 \times 6.894757 = 586.05\ \text{kPa}$$"),
    ],
)
def test_a_conversion_is_no_contradiction(lines):
    assert failures(*lines) == []
    restated = audit_answer("\n\n".join(lines)).claims[-1]
    assert restated.links[0].status == "passed"


def test_after_a_conversion_the_symbol_stands_for_the_new_number():
    kw = r"$$P_m = 8.2765 \times 0.74570 = 6.1718\ \text{kW}$$"
    assert failures(HP, kw, r"$$E = P_m \times 24 = 6.1718 \times 24 = 148.12\ \text{kWh}$$") == []
    assert failures(HP, kw, r"$$E = P_m \times 24 = 7.1 \times 24 = 170.4\ \text{kWh}$$")


@pytest.mark.parametrize(
    "second",
    [
        r"$$P_m = 8.2765 \times 0.9 = 7.449\ \text{kW}$$",  # wrong factor
        r"$$P_m = 8.2765 \times 0.7355 = 6.0874\ \text{kW}$$",  # metric horsepower, 1.4% off
        r"$$P_m = 8.2765 \times 0.74570 = 6.9\ \text{kW}$$",  # wrong product
        r"$$P_m = 8.2765 \times 0.74570 = 6.1718\ \text{hp}$$",  # one unit, two numbers
        r"$$P_m = 8.2765 \times 0.74570 = 6.1718\ \text{m}$$",  # another dimension
    ],
)
def test_a_wrong_conversion_still_fails(second):
    assert failures(HP, second)


def test_a_conversion_that_is_not_written_out_is_undecided_not_passed():
    claims = audit_answer(HP + "\n\n" + r"$$P_m = 8.2765 \times 0.74570 = 6.1718$$").claims
    assert claims[-1].status == "inconclusive" and "hp" in claims[-1].detail
    inline = (
        r"$$P_m = 8.2765\ \text{hp} \times 0.74570\ \text{kW/hp} = 6.1718\ \text{kW}$$",
        r"$$E = P_m \times 24 = 6.1718 \times 24 = 148.12\ \text{kWh}$$",
    )
    claim = audit_answer("\n\n".join(inline)).claims[-1]
    assert [link.status for link in claim.links] == ["inconclusive", "passed"]


def test_a_changed_value_without_units_is_compared_as_before():
    assert failures(r"$$n = 12.5$$", r"$$n = 13.1$$")
    assert failures(r"$$n = 12.5\ \text{items}$$", r"$$n = 9.32\ \text{things}$$")
    assert failures(r"$$L = 12.5\ \text{ft}$$", r"$$L = 13.1\ \text{ft}$$")


def test_reading_a_unit():
    assert read_unit(tokenize(r"\text{ft}^3/\text{s}"), 0) == "ft^3/s"
    assert read_unit(tokenize(r"\text{hp}"), 0) == "hp"
    for text in (r"\text{where the flow is}", r"\text{items}", r"\text{rad}", r"\text{__import__('os')}", "x"):
        assert read_unit(tokenize(text), 0) == ""


def test_the_rules_for_two_quantities():
    assert factor("hp") == pytest.approx(745.69987)
    assert factor("degF") is None  # an offset, not a factor
    assert same_quantity(Quantity(745.7, "hp"), Quantity(745.7, "kW"))
    assert not same_quantity(Quantity(5.0, "J"), Quantity(5.0, "W"))
    assert off_by_conversion(8.2765, 6.1718, "hp") and not off_by_conversion(8.2765, 7.449, "hp")
    assert not off_by_conversion(5000.0, 5.0, "m")  # an SI unit explains no factor of 1000
