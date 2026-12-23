"""Specs: units, formulas, and what is refused (tribos/continuum/models.py, units.py)."""

from __future__ import annotations

import math
from typing import Any

import pytest
from pydantic import ValidationError

from tests.continuum.fakes import plate_spec
from tribos.continuum.models import FeaSpec, GeometrySpec, Material, resolve
from tribos.continuum.units import evaluate_dimension, parse_dimension, to_si


@pytest.mark.parametrize(
    ("value", "unit", "expected"),
    [("12 mm", "m", 0.012), ("1 in", "m", 0.0254), ("250 MPa", "Pa", 250e6), ({"value": 5, "unit": "kN"}, "N", 5000.0),
     ("20 degC", "K", 293.15), ("9.81 m/s^2", "m/s**2", 9.81), ("1.5e-5 m**2/s", "m**2/s", 1.5e-5)],
)
def test_quantities_become_si(value: Any, unit: str, expected: float) -> None:
    assert to_si(value, unit) == pytest.approx(expected, rel=1e-12)


@pytest.mark.parametrize("value", ["12", 12, 12.0, "12 s", "mm", "12 parsecs of nonsense", {"value": True, "unit": "mm"},
                                   "1e999 m", None, "12 mm; import os", {"value": 1}])
def test_a_length_without_a_proper_unit_is_refused(value: Any) -> None:
    with pytest.raises(ValueError):
        to_si(value, "m")


def test_a_stored_spec_reads_back_the_same() -> None:
    spec = GeometrySpec.model_validate(plate_spec())
    dumped = spec.model_dump(mode="json")
    assert dumped["parameters"]["width"] == "0.05 m"
    assert GeometrySpec.model_validate(dumped) == spec


def test_formulas_follow_the_dimensions() -> None:
    values = {"a": 0.1, "b": 0.02}
    assert evaluate_dimension(parse_dimension("a/2 - b"), values) == pytest.approx(0.03)
    assert evaluate_dimension(parse_dimension("a*b/b"), values) == pytest.approx(0.1)
    for wrong in ("a*b", "a + 1", "a/b", "a/(b - b)"):
        with pytest.raises(ValueError):
            evaluate_dimension(parse_dimension(wrong), values)


@pytest.mark.parametrize("text", ["__import__('os').system('x')", "a**9**9", "a if a else b", "(lambda: a)()", "a.real",
                                  "[a][0]", "'x'", "a" * 300, ""])
def test_a_formula_is_only_arithmetic(text: str) -> None:
    with pytest.raises(ValueError):
        parse_dimension(text)


def _hole(**changes: Any) -> dict[str, Any]:
    return {"kind": "hole", "name": "h", "diameter": "5 mm", "at": ["10 mm", "10 mm", "0"], **changes}


def _with(feature: dict[str, Any]) -> dict[str, Any]:
    spec = plate_spec()
    spec["parts"][0]["features"].append(feature)
    return spec


@pytest.mark.parametrize(
    ("spec", "reason"),
    [
        (plate_spec(parameters={}), "at least 1"),
        (plate_spec(parameters={"width": "50 mm", "spare": "1 mm"}), "no dimension refers"),
        (plate_spec(parameters={"width": "-5 mm"}), "positive"),
        (plate_spec(parameters={"size": "5 mm"}), "undefined parameters"),
        (plate_spec(colour="red"), "Extra inputs"),
        (plate_spec(parts=plate_spec()["parts"] * 2), "same name"),
        (plate_spec(clearances=[{"parts": ["plate", "lid"], "minimum": "1 mm"}]), "two different parts"),
        (_with(_hole(depth="3 mm")), "through hole has none"),
        (_with(_hole(through=False)), "needs a depth"),
        (_with({"kind": "box", "size": ["1 mm", "width - width", "1 mm"]}), "not positive"),
        (_with({"kind": "fillet", "radius": "1 mm", "edges": "|Z or True"}), "Input should be"),
    ],
)
def test_a_wrong_spec_is_refused_with_the_reason(spec: dict[str, Any], reason: str) -> None:
    with pytest.raises(ValidationError, match=reason):
        GeometrySpec.model_validate(spec)


def test_patterns_expand_to_single_holes() -> None:
    circle = _hole(at=["25 mm", "20 mm", "0"], pattern={"kind": "bolt_circle", "diameter": "20 mm", "count": 4})
    holes = resolve(GeometrySpec.model_validate(_with(circle)))["parts"][0]["features"][1:]
    assert [h["name"] for h in holes] == ["h_1", "h_2", "h_3", "h_4"]
    assert {h["group"] for h in holes} == {"h"}
    for hole in holes:
        assert math.dist(hole["at"][:2], (0.025, 0.020)) == pytest.approx(0.010)
    grid = _hole(axis="x", pattern={"kind": "grid", "count": [2, 3], "spacing": ["5 mm", "7 mm"]})
    holes = resolve(GeometrySpec.model_validate(_with(grid)))["parts"][0]["features"][1:]
    assert len(holes) == 6
    assert holes[-1]["at"] == pytest.approx([0.010, 0.015, 0.014])  # along y and z, across a hole along x


def test_a_material_shows_the_values_it_was_given() -> None:
    steel = Material.model_validate({"id": "S355"})
    assert (steel.id, steel.density, steel.youngs_modulus) == ("s355", 7850.0, 210e9)
    assert Material.model_validate({"id": "s355", "density": "7800 kg/m^3"}).density == 7800.0
    with pytest.raises(ValidationError, match="Unknown material"):
        Material.model_validate({"id": "unobtainium"})
    with pytest.raises(ValidationError, match="at least its density"):
        Material.model_validate({"youngs_modulus": "70 GPa"})


def fea_spec(**changes: Any) -> dict[str, Any]:
    return {
        "geometry": plate_spec(),
        "mesh": {
            "element_size": "5 mm",
            "patches": [{"name": "left", "where": {"kind": "extreme", "side": "<X"}},
                        {"name": "right", "where": {"kind": "extreme", "side": ">X"}}],
        },
        "conditions": [{"kind": "fixed", "patch": "left"}, {"kind": "force", "patch": "right", "force": ["0 N", "0 N", "-100 N"]}],
        **changes,
    }


@pytest.mark.parametrize(
    ("conditions", "reason"),
    [
        ([{"kind": "fixed", "patch": "left"}, {"kind": "fixed", "patch": "right"}], "no load"),
        ([{"kind": "fixed", "patch": "left", "directions": ["x"]},
          {"kind": "force", "patch": "right", "force": ["1 N", "0 N", "0 N"]}], "moves freely"),
        ([{"kind": "fixed", "patch": "left"}, {"kind": "force", "patch": "top", "force": ["1 N", "0 N", "0 N"]}],
         "undefined patches"),
        ([{"kind": "fixed", "patch": "left"}, {"kind": "gravity"}], "no condition acts"),
        ([{"kind": "fixed", "patch": "left"}, {"kind": "force", "patch": "right", "force": [1, 0, 0]}], "write the unit"),
    ],
)
def test_an_incomplete_load_case_is_refused(conditions: list[dict[str, Any]], reason: str) -> None:
    FeaSpec.model_validate(fea_spec())
    with pytest.raises(ValidationError, match=reason):
        FeaSpec.model_validate(fea_spec(conditions=conditions))


def test_a_mesh_limit_cannot_be_switched_off() -> None:
    mesh = {**fea_spec()["mesh"], "limits": {"min_scaled_jacobian": 0}}
    with pytest.raises(ValidationError):
        FeaSpec.model_validate(fea_spec(mesh=mesh))
