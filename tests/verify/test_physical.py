"""The physical gates (tribos/verify/physical.py): what earns a seal, and every way to lose one."""

from __future__ import annotations

import copy
import math
from collections.abc import Callable
from typing import Any

import pytest
from pydantic import ValidationError

from tests.continuum.fakes import solid_facts
from tribos.verify.physical import (
    REQUIRED,
    RULES,
    SEALS,
    Check,
    Level,
    PhysicalReport,
    grid_convergence,
    meets_seal,
    read_report,
    unavailable,
    verify_assembly,
    verify_geometry,
    verify_independence,
    verify_mesh,
    verify_structural,
    with_visual_review,
)

LABELS = ["w -5%", "w +5%"]


def _cad() -> dict[str, Any]:
    parts = [solid_facts("base", (0.05, 0.04, 0.006)), solid_facts("lid", (0.05, 0.04, 0.002), (0, 0, 0.008))]
    return {"parts": parts, "pairs": [{"parts": ["base", "lid"], "overlap_m3": 0.0, "distance_m": 0.002}],
            "rebuilds": [{"label": label, "parts": copy.deepcopy(parts)} for label in LABELS]}


def _surfaces() -> dict[str, dict[str, Any]]:
    return {"base": {"open_edges": 0, "volume_m3": 1.2e-5, "min_wall_m": 0.006},
            "lid": {"open_edges": 0, "volume_m3": 4e-6, "min_wall_m": 0.002}}


def _geometry(cad: dict[str, Any], surfaces: dict[str, dict[str, Any]], **changes: Any) -> list[Check]:
    rules: dict[str, Any] = {"clearances": [("base", "lid", 0.001)], "interference_tolerance_m3": 1e-12,
                             "rebuilds": LABELS, "through_holes": {"base.h": True}, "min_wall_m": 5e-4}
    exit_code = changes.pop("exit_code", 0)
    return [*verify_geometry(cad, surfaces, parts=["base", "lid"], exit_code=exit_code),
            *verify_assembly(cad, surfaces, parts=["base", "lid"], **{**rules, **changes})]


MESH = {"elements": 4000, "nodes": 7000, "inverted": 0, "min_scaled_jacobian": 0.3, "max_skewness": 0.7,
        "max_non_orthogonality_deg": 55.0, "patches": {"left": 40, "right": 38}, "volume_m3": 1.2e-5}


def _mesh(**changes: Any) -> list[Check]:
    exit_code = changes.pop("exit_code", 0)
    return verify_mesh({**MESH, **changes}, exit_code=exit_code, patches=["left", "right"], solid_volume_m3=1.2e-5,
                       min_scaled_jacobian=0.1, max_skewness=0.95)


def _solve(**changes: Any) -> list[Check]:
    return verify_structural(**{"exit_code": 0, "values": [1.0, 2.0], "residuals": {"force": 1e-7}, "force_error": 1e-6,
                                "moment_error": 1e-6, "residual_tolerance": 1e-5, "balance_tolerance": 1e-3, **changes})


def _study(values: tuple[float, ...] = (1.0, 1.01, 1.03), levels: list[list[Check]] | None = None) -> list[Check]:
    return verify_independence("solid", [[*_mesh(), *_solve()]] * 3 if levels is None else levels, [1.0, 1.5, 2.25],
                               {"max_displacement": values}, formal_order={"max_displacement": 3.0}, tolerance_pct=5)


def _report(*groups: list[Check]) -> PhysicalReport:
    return PhysicalReport(domain="solid", checks=[c for group in groups for c in group])


GOOD = _geometry(_cad(), _surfaces())


def test_seals_are_earned_in_order() -> None:
    assert _report(GOOD).seals == ["geometry_valid"]
    assert _report(GOOD, _mesh()).seals == ["geometry_valid", "mesh_verified"]
    assert _report(GOOD, _mesh(), _solve()).seals == ["geometry_valid", "mesh_verified", "solver_converged"]
    assert _report(GOOD, _mesh(), _solve(), _study()).seals == list(SEALS)


def test_a_failed_level_takes_every_later_seal() -> None:
    leaking = _surfaces()
    leaking["lid"]["open_edges"] = 4
    report = _report(_geometry(_cad(), leaking), _mesh(), _solve(), _study())
    assert report.seals == []
    assert "watertight_surface" in report.why_not("mesh_independent") and "lid" in report.why_not("mesh_independent")
    assert _report(GOOD, _mesh(inverted=1), _solve(), _study()).seals == ["geometry_valid"]


@pytest.mark.parametrize("level", ["L0", "L1", "L2", "L3", "refinement"])
def test_leaving_out_any_required_check_fails_its_level(level: Level) -> None:
    checks = [*GOOD, *_mesh(), *_solve(), *_study()]
    for name in REQUIRED["solid"][level]:
        rest = [c for c in checks if c.name.partition(":")[0] != name]
        assert "mesh_independent" not in PhysicalReport(domain="solid", checks=rest).seals, name


Change = Callable[[dict[str, Any], dict[str, dict[str, Any]]], Any]


@pytest.mark.parametrize(
    ("name", "change"),
    [
        ("one_solid", lambda c, s: c["parts"][0].update(solids=2)),
        ("one_solid", lambda c, s: c["parts"].pop()),
        ("valid_brep", lambda c, s: c["parts"][0].update(valid=False)),
        ("valid_brep", lambda c, s: c["parts"][0].update(valid="yes")),
        ("closed_shell", lambda c, s: c["parts"][1].update(closed=False)),
        ("watertight_surface", lambda c, s: s["base"].update(open_edges=2)),
        ("watertight_surface", lambda c, s: s.pop("base")),
        ("positive_volume", lambda c, s: c["parts"][0].update(volume_m3=-1e-5)),
        ("positive_volume", lambda c, s: c["parts"][0].update(volume_m3=math.nan)),
        ("finite_bbox", lambda c, s: c["parts"][0].update(bbox_m=[[0, 0, 0], [math.inf, 1, 1]])),
        ("finite_bbox", lambda c, s: c["parts"][0].update(bbox_m=None)),
        ("surface_volume", lambda c, s: s["base"].update(volume_m3=1.3e-5)),
        ("step_drift", lambda c, s: c["parts"][0]["step"].update(volume_m3=1.2e-5 * (1 + 2e-4))),
        ("step_drift", lambda c, s: c["parts"][0]["step"].update(solids=0, volume_m3=0)),
        ("step_drift", lambda c, s: c["parts"][0]["step"].update(valid=False)),
        ("step_drift", lambda c, s: c["parts"][0].pop("step")),
        ("collisions", lambda c, s: c["pairs"][0].update(overlap_m3=2e-9)),
        ("collisions", lambda c, s: c["pairs"].clear()),
        ("collisions", lambda c, s: c["pairs"][0].update(overlap_m3=math.nan)),
        ("clearances", lambda c, s: c["pairs"][0].update(distance_m=0.0005)),
        ("clearances", lambda c, s: c["pairs"][0].update(distance_m=None)),
        ("rebuilds", lambda c, s: c["rebuilds"].pop()),
        ("rebuilds", lambda c, s: c["rebuilds"][0].update(error="StdFail_NotDone")),
        ("rebuilds", lambda c, s: c["rebuilds"][1]["parts"][0].update(closed=False)),
        ("rebuilds", lambda c, s: c["rebuilds"][1]["parts"].pop()),
        ("min_wall", lambda c, s: s["lid"].update(min_wall_m=2e-4)),
        ("min_wall", lambda c, s: s["lid"].update(min_wall_m=None)),
    ],
)
def test_each_geometry_fault_fails_its_own_check(name: str, change: Change) -> None:
    cad, surfaces = _cad(), _surfaces()
    change(cad, surfaces)
    checks = {c.name: c for c in _geometry(cad, surfaces)}
    assert not checks[name].passed
    assert _report(list(checks.values())).seals == []


def test_the_limit_of_the_step_drift_is_strict_enough() -> None:
    cad = _cad()
    cad["parts"][0]["step"]["volume_m3"] = 1.2e-5 * (1 + 0.9e-4)
    assert _report(_geometry(cad, _surfaces())).seals == ["geometry_valid"]


@pytest.mark.parametrize(
    ("name", "changes"),
    [
        ("cad_exit", {"exit_code": 1}), ("cad_exit", {"exit_code": None}),
        ("through_holes", {"through_holes": {"base.h": False}}), ("through_holes", {"through_holes": {"base.h": None}}),
        ("rebuilds", {"rebuilds": []}), ("hole_diameter", {"min_hole_diameter": (0.0005, 0.001)}),
        ("hole_depth_ratio", {"max_hole_depth_ratio": (12.0, 10.0)}), ("size", {"max_size": (math.nan, 0.3)}),
    ],
)
def test_the_rules_of_an_assembly(name: str, changes: dict[str, Any]) -> None:
    failed = [c.name for c in _geometry(_cad(), _surfaces(), **changes) if not c.passed]
    assert failed == [name]


@pytest.mark.parametrize(
    ("name", "changes"),
    [
        ("mesher_exit", {"exit_code": 1}), ("inverted_elements", {"inverted": 3}), ("inverted_elements", {"elements": 0}),
        ("scaled_jacobian", {"min_scaled_jacobian": 0.05}), ("scaled_jacobian", {"min_scaled_jacobian": math.nan}),
        ("skewness", {"max_skewness": 0.99}), ("missing_patches", {"patches": {"left": 40}}),
        ("missing_patches", {"patches": {"left": 40, "right": 0}}), ("mesh_volume", {"volume_m3": 0.6e-5}),
    ],
)
def test_each_mesh_fault_fails_its_own_check(name: str, changes: dict[str, Any]) -> None:
    checks = _mesh(**changes)
    assert [c.name for c in checks if not c.passed] == [name]
    assert _report(GOOD, checks, _solve()).seals == ["geometry_valid"]


@pytest.mark.parametrize(
    ("name", "changes"),
    [
        ("solver_exit", {"exit_code": 201}), ("bad_values", {"values": [1.0, math.nan]}),
        ("bad_values", {"values": [math.inf]}), ("bad_values", {"values": []}),
        ("residuals", {"residuals": {"force": 1e-7, "displacement": 1e-2}}),
        ("residuals", {"residuals": {"force": math.nan}}), ("residuals", {"residuals": {}}),
        ("force_balance", {"force_error": 0.02}), ("force_balance", {"force_error": None}),
        ("moment_balance", {"moment_error": 0.5}),
    ],
)
def test_each_solver_fault_fails_its_own_check(name: str, changes: dict[str, Any]) -> None:
    checks = _solve(**changes)
    assert [c.name for c in checks if not c.passed] == [name]
    assert _report(GOOD, _mesh(), checks, _study()).seals == ["geometry_valid", "mesh_verified"]


# =============================================================================
# Mesh independence


@pytest.mark.parametrize("order", [1.0, 2.0, 3.0])
def test_the_order_of_a_known_sequence_is_found(order: float) -> None:
    sizes = [1.0, 1.5, 2.4]
    gci, observed, _ = grid_convergence(sizes, [5 + 0.02 * s**order for s in sizes], formal_order=order)
    assert observed == pytest.approx(order, abs=1e-6)
    # The estimated error is the true one, 0.02 on the finest mesh, times the safety factor.
    assert gci == pytest.approx(1.25 * 100 * 0.02 / 5.02, rel=1e-6)


@pytest.mark.parametrize(
    ("sizes", "values", "note"),
    [
        ((1, 1.05, 1.1), (1.0, 1.0, 1.0), "too similar"),
        ((1, 1.5), (1.0, math.nan), "not a number"),
        ((1,), (1.0,), "two or three"),
        ((1, 1.5), (0.0, 1.0), "zero"),
    ],
)
def test_a_study_that_shows_nothing_has_no_index(sizes: tuple[float, ...], values: tuple[float, ...], note: str) -> None:
    gci, _, why = grid_convergence(sizes, values, formal_order=2)
    assert gci is None and note in why


def test_changes_that_do_not_shrink_get_an_index_far_above_the_last_change() -> None:
    gci, order, note = grid_convergence((1, 1.5, 2.25), (3.0, 2.0, 1.5), formal_order=2)
    assert gci is not None and gci > 400 and order is not None and order < 0 and "do not shrink" in note
    gci, _, _ = grid_convergence((1, 1.5, 2.25), (1.0, 0.0, -1e-9), formal_order=2)
    assert gci is not None and gci > 1000
    # A last change of 0.1% that does not shrink still means an uncertainty of about 1.3%.
    gci, _, _ = grid_convergence((1, 1.5, 2.25), (1.002, 1.001, 1.0), formal_order=2)
    assert gci == pytest.approx(300 * 0.001 / 1.002 / (1.5**0.5 - 1), rel=1e-6)


def test_values_that_go_up_and_down_get_a_cautious_index() -> None:
    gci, order, _ = grid_convergence((1, 1.5, 2.25), (1.0, 1.01, 0.99), formal_order=2)
    assert gci == pytest.approx(6.0) and order is None


def test_a_mesh_study_needs_good_levels_and_a_small_index() -> None:
    assert all(c.passed for c in _study())
    assert [c.name for c in _study((3.0, 2.0, 1.5)) if not c.passed] == ["gci:max_displacement"]
    assert [c.name for c in _study((1.0, 1.2, 1.5)) if not c.passed] == ["gci:max_displacement"]
    fine, bad = [*_mesh(), *_solve()], [*_mesh(inverted=2), *_solve()]
    assert "levels_passed" in [c.name for c in _study(levels=[fine, bad, fine]) if not c.passed]
    assert "levels_passed" in [c.name for c in _study(levels=[fine, _mesh(), fine]) if not c.passed]  # never solved
    assert "levels" in [c.name for c in _study(levels=[fine]) if not c.passed]


# =============================================================================
# Reports cannot be talked into a seal


def test_a_missing_solver_gives_no_seal_and_no_checks() -> None:
    report = unavailable("solid", "CalculiX is not installed")
    assert report.seals == [] and report.checks == []
    assert meets_seal(report, "solver_converged") == (False, "CalculiX is not installed")
    # Not even when checks are added to it.
    assert report.model_copy(update={"checks": GOOD}).seals == []


def test_a_stored_verdict_is_ignored() -> None:
    stored = _report(GOOD, _mesh(inverted=5)).model_dump(mode="json")
    stored["seals"] = list(SEALS)
    for check in stored["checks"]:
        check["passed"] = True
    again = read_report(stored)
    assert again is not None and again.seals == ["geometry_valid"]
    assert meets_seal(stored, "geometry_valid") == (True, "")
    assert not meets_seal(stored, "mesh_verified")[0]


@pytest.mark.parametrize("name", sorted(RULES))
def test_a_limit_can_not_be_loosened_past_its_bound(name: str) -> None:
    relation, bound = RULES[name]
    looser = bound - 1e-7 if relation in (">=", ">") else bound * 1.01
    Check(name=name, level="L2", value=0, relation=relation, limit=bound)
    for spelled in (name, f"{name}:x"):
        with pytest.raises(ValidationError, match="looser"):
            Check(name=spelled, level="L2", value=0, relation=relation, limit=looser)


def test_a_required_check_cannot_be_turned_round() -> None:
    """A stored report states its own relation, so ">= 0" instead of "== 0" must not pass for the same check."""
    stored = _report(GOOD, _mesh(inverted=5)).model_dump(mode="json")
    for check in stored["checks"]:
        if check["name"] == "inverted_elements":
            check["relation"] = ">="
    assert not meets_seal(stored, "mesh_verified")[0]
    for check in stored["checks"]:
        if check["name"] == "inverted_elements":
            check.update(relation="==", limit=5)
    assert not meets_seal(stored, "mesh_verified")[0]


@pytest.mark.parametrize("record", [None, {}, "verified", {"domain": "solid", "checks": "all"}, {"seals": list(SEALS)}])
def test_what_is_not_a_report_has_no_seal(record: Any) -> None:
    assert not meets_seal(record, "geometry_valid")[0]


def test_an_unknown_seal_is_never_met() -> None:
    assert meets_seal(_report(GOOD), "looks_good") == (False, "'looks_good' is not a seal")


def test_looking_at_a_picture_only_takes_seals_away() -> None:
    report, failed = _report(GOOD), _report(_mesh())
    assert with_visual_review(report, acceptable=True).seals == ["geometry_valid"]
    assert with_visual_review(failed, acceptable=True).seals == []
    objected = with_visual_review(report, acceptable=False, note="the bracket floats beside the plate")
    assert objected.seals == [] and "floats" in objected.why_not("geometry_valid")
    assert with_visual_review(objected, acceptable=True).seals == []
    assert read_report(objected.model_dump(mode="json")).seals == []  # type: ignore[union-attr]


def test_a_circuit_has_one_seal() -> None:
    report = PhysicalReport(domain="circuit", checks=[])
    assert "does not apply" in report.why_not("mesh_independent")
    assert report.why_not("solver_converged").startswith("L3")
