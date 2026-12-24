"""Names of several letters and units inside a term, as answers to engineering questions write them."""

from __future__ import annotations

import pytest

from tribos.verify.math_claims import audit_answer
from tribos.verify.quantity_names import mark_names, quantity_names


def statuses(*lines: str) -> list[str]:
    return [c.status for c in audit_answer("\n\n".join(f"$${line}$$" for line in lines)).claims]


# -- names -------------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("name", ["NTU", r"\mathrm{NTU}", r"\text{NTU}", "Re", r"\mathrm{Re}", "LMTD", "Nu", "Pr"])
def test_a_named_quantity_before_a_bracket_is_a_factor(name):
    stated = (f"{name} = 1.3158", "C = 0.7487")
    assert statuses(*stated, f"{name}(1-C) = 1.3158(1-0.7487) = 0.3307") == ["passed"]
    assert statuses(*stated, f"{name}(1-C) = 1.3158(1-0.7487) = 0.4307") == ["failed"]
    assert statuses(*stated, f"x = 2{name} = 2.6316") == ["passed"]


def test_the_live_false_alarm_of_the_heat_exchanger():
    assert "failed" not in statuses(
        r"C_r = \frac{5320}{7106} = 0.7487",
        r"NTU = \frac{UA}{C_{\min}} = \frac{(280\ \text{W/(m²·K)})(25\ \text{m²})}{5320\ \text{W/K}} = 1.3158",
        r"NTU(1-C_r) = 1.3158(1-0.7487) = 0.3307",
    )


def test_an_undefined_name_before_a_bracket_is_not_left_out():
    for line in ("Vc(0) = 5", "gcd(12, 18) = 6", r"\text{VaR}(3) = 7"):
        assert "failed" not in statuses(line)


def test_functions_stay_functions():
    assert statuses(r"y = \sin(0.5) = 0.479426") == ["passed"]
    assert statuses(r"y = ln(2) + exp(1) = 3.411429") == ["passed"]
    assert statuses(r"y = \ln(2)(3) = 2.5") == ["failed"]


def test_a_product_of_symbols_is_no_name():
    assert quantity_names(["U = 280", "A = 25", "UA = 7000"]) == frozenset()
    assert statuses("U = 280", "A = 25", "UA = 7000") == ["passed"]
    assert statuses("U = 280", "A = 25", "UA = 7500") == ["failed"]


def test_which_names_are_found():
    assert quantity_names([r"\mathrm{NTU} = 2", r"x = Re = 5", "3AB = 4", r"\mathrm{kW} = 3", "f = 2"]) == {"NTU", "Re"}
    assert mark_names(r"\frac{NTU}{2} + \text{the NTU value}", frozenset({"NTU"})) == (
        r"\frac{\mathrm{NTU}}{2} + \text{the NTU value}"
    )


# -- units inside a term -----------------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "line,printed,wrong",
    [
        (r"q = (0.6093)(4.9476\times10^{5}\ \text{W}) = 3.015\times10^{5}\ \text{W}", "3.015", "3.115"),
        (r"C = (2.8\ \text{kg/s})(1900\ \text{J/(kg·K)}) = 5320\ \text{W/K}", "5320", "5820"),
        (r"N = \frac{(280\ \text{W/(m²·K)})(25\ \text{m²})}{5320\ \text{W/K}} = 1.3158", "1.3158", "1.4158"),
        (
            r"v = \frac{0.0088326\ \mathrm{m^{3}/s}}{8.2131\times10^{-3}\ \mathrm{m^{2}}} = 1.0754\ \mathrm{m/s}",
            "1.0754",
            "1.1754",
        ),
        (r"E = 6.1718\ \text{kW}\times 24\ \text{h} = 148.12\ \text{kWh}", "148.12", "158.12"),
        (
            r"Q = 120\frac{\text{gal}}{\text{min}}\times\frac{3.785412\times10^{-3}\ \text{m}^3}{\text{gal}}"
            r"\times\frac{1\ \text{min}}{60\ \text{s}} = 7.5708\times10^{-3}\ \text{m}^3/\text{s}",
            "7.5708",
            "7.9708",
        ),
        (r"P = 8.2765\ \text{hp} \times 0.74570\ \text{kW/hp} = 6.1718\ \text{kW}", "6.1718", "6.8718"),
        (r"A = \frac{\pi(0.09)^{2}}{4} = 6.3617\times10^{-3}\ \text{m}^{2}", "6.3617", "6.9617"),
    ],
)
def test_quantities_are_calculated_with_their_units(line, printed, wrong):
    assert statuses(line) == ["passed"]
    assert statuses(line.replace(printed, wrong)) == ["failed"]


def test_a_unit_left_out_on_one_side_is_undecided():
    assert statuses(r"A = (2\ \text{ft})(3\ \text{ft}) = 6") == ["inconclusive"]
    assert statuses(r"A = (12.5\ \text{ft})^{2} = 156.25\ \text{ft}^2") == ["passed"]


def test_values_of_different_kinds_are_not_called_equal():
    assert statuses(r"F = (2\ \text{kg})(3\ \text{m/s}) = 6\ \text{N}") != ["passed"]
    assert statuses(r"L = (1\ \text{mm})(1) = 1\ \text{m}") == ["failed"]


def test_a_restatement_in_brackets_is_still_no_factor():
    assert statuses(r"a = 0.588003\ \text{rad}\ (33.690^\circ) = 0.588003") == ["passed"]
