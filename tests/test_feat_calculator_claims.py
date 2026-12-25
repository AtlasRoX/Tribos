"""An answer that states what the run's calculator computed is reported as checked against that computation, not scored
by the source documents it never needed."""

from __future__ import annotations

import pytest

from tribos.engcalc import run_calculator
from tribos.tools.registry import ToolResult
from tribos.verify.calculator_claims import calculator_claims

BEAM = {"support": "cantilever", "length": "3 m", "point_load": "5 kN", "second_moment_of_area": "8e-6 m^4"}


def _results(**inputs):
    data = run_calculator("beam", {**BEAM, **inputs}, "steel")
    return {"agent.engineering_loop.1.physis": ToolResult(success=True, tool_name="physis_engineering_calc", data=data)}


@pytest.mark.parametrize("answer", [
    "The tip deflects about **28 mm**.",
    "The tip deflects 0.0281 m.",
    "$$\\delta = \\frac{PL^3}{3EI} = 2.81\\times10^{-2}\\ \\text{m}$$",
    "It moves 2.8 cm down.",
    "$\\delta = 28.1\\,\\mathrm{mm}$",
    "δ ≈ 2.8×10⁻² m",
    "about $28$ mm",
])
def test_a_stated_result_is_matched_in_any_form(answer):
    claims = calculator_claims(answer, _results())
    assert [c["name"] for c in claims] == ["Maximum deflection"]
    assert "equals the computed value 28.125 mm (Beam deflection" in claims[0]["reason"]


@pytest.mark.parametrize("answer", [
    "The tip deflects 31 mm.",
    "The tip deflects 28 m.",  # the wrong unit
    "The load is 5 kN on a 3 m beam with I = 8e-6 m^4 and E = 200 GPa.",  # only what was given or assumed
    "There are 28 bolts.",
    "It bends.",
    "```\nd = 28 mm\n```",
])
def test_other_numbers_confirm_nothing(answer):
    assert calculator_claims(answer, _results()) == []


def test_each_result_counts_once():
    answer = "It deflects 28 mm (0.0281 m), so 28.1 mm, with a moment of 15 kN·m at the support."
    results = _results()
    results["agent.engineering_loop.2.engineering"] = ToolResult(success=True, tool_name="engineering_loop", data={
        "confirmed_results": [{"quantity": "tip deflection", "value": 28.1, "unit": "mm", "from": "n1"}]})
    assert {c["name"] for c in calculator_claims(answer, results)} == {"Maximum deflection", "Maximum bending moment"}


def test_a_confirmed_result_of_another_tool_counts():
    results = {"k": ToolResult(success=True, tool_name="engineering_loop", data={
        "confirmed_results": [{"quantity": "pump power", "value": 1250, "unit": "W", "from": "n2"},
                              {"quantity": "regime", "value": "turbulent", "from": "n1"}]})}
    assert [c["name"] for c in calculator_claims("The pump needs 1.25 kW.", results)] == ["pump power"]


def test_a_failed_or_missing_calculation_confirms_nothing():
    failed = {"k": ToolResult(success=False, tool_name="physis_engineering_calc", error="no")}
    assert calculator_claims("28 mm", failed) == [] and calculator_claims("28 mm", None) == []
