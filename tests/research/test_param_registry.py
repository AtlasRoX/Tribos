"""The run registry: SI normalisation, the hash, neighbours of failed runs, and what lets a run through."""

from __future__ import annotations

from typing import Any

import pytest

from tests.research.fakes import campaign, charter, design, failure
from tribos.agentic.research import param_registry as pr
from tribos.agentic.research.charter import normalise_test

BOUNDS = pr.bounds_of(charter())


def _run(value: Any = "4.2 mm", *, solver: str = "correlation", mesh: str = "", name: str = "spacing", **conditions: Any) -> pr.CanonicalRun:
    return pr.canonical("python", solver, {name: value}, conditions, mesh, BOUNDS)


def _test(n: int = 9, value: Any = "4.2 mm", **changes: Any) -> dict[str, Any]:
    run = {"solver": changes.pop("solver", "correlation"), "params": {"spacing": value}, "mesh_level": changes.pop("mesh", ""),
           "method_changed": changes.pop("method_changed", False)}
    return normalise_test({"title": f"t{n}", "objective": f"point {n}", "run": run, "serves": ["D1"], "tier": "replicated",
                           "quantities": ["heat_rejection_w"], **changes}, f"T{n}", d_ids={"D1"}, h_ids=set(), round_added=2)


def _known(finding: dict[str, Any], value: Any = "4.2 mm", **changes: Any) -> tuple[pr.ParamRegistry, dict[str, Any]]:
    """A registry that knows one finished test T1 at a spacing."""
    c = campaign([])
    c["charter"]["tests"] = [{**_test(1, value, **changes), "finding_ids": [finding["id"]],
                              "status": "blocked" if finding["status"] == "failed" else "passed"}]
    c["ledger"] = [finding]
    return pr.ParamRegistry.from_campaign(c), c


def _check(registry: pr.ParamRegistry, test: dict[str, Any]) -> pr.Duplicate | None:
    return registry.check(pr.run_of_test(test, charter()), test, method_changed=bool(test["run"].get("method_changed")))


# =============================================================================
# One value, one hash


@pytest.mark.parametrize(("value", "name"), [
    ("0.0042 m", "spacing"), ("4200 um", "spacing"), ("0.42cm", "spacing"), ({"value": 4.2, "unit": "mm"}, "spacing"),
    (4.2, "spacing"), (4.2, "spacing_mm"), (4.2, "Spacing [mm]"), ("4.2000001 mm", "spacing"), ("4.2e-3 m", " SPACING ")])
def test_equal_quantities_have_one_hash(value: Any, name: str) -> None:
    assert _run(value, name=name).key == _run().key and _run().key.startswith("sha256:")


@pytest.mark.parametrize("other", [
    _run("4.3 mm"), _run("4.2 kg"), _run(solver="k-epsilon"), _run(mesh="fine"), _run(inlet="3 m/s"), _run(name="height")])
def test_anything_that_matters_changes_the_hash(other: pr.CanonicalRun) -> None:
    assert other.key != _run().key


def test_names_words_and_order_are_normalised() -> None:
    a = pr.canonical("python", "k-Omega  SST", {"Fin Type": "PIN", "n": 12}, {"inlet": {"velocity": "3 m/s", "T": "25 degC"}}, "Fine")
    b = pr.canonical("python", "k omega sst", {"n": "12", "fin_type": "pin"}, {"inlet": {"T": "298.15 K", "velocity": "300 cm/s"}}, "fine")
    assert a.key == b.key and a.payload["boundary_conditions_si_quantized"]["inlet.velocity"] == "3.0000e+00 m/s"
    assert pr.CanonicalRun.from_json(a.to_json()) == a and pr.CanonicalRun.from_json({"engine": 1}) is None


def test_grades_counts_and_look_alikes() -> None:
    run = pr.canonical("python", "", {"steel": "316L", "alloy": "6061-T6", "n": 837799, "T_s": 300, "T_m": 320, "p_mpa": 3}, {}, "")
    assert run.shown() == {"alloy": "6061-t6", "n": "837799", "p": "3e+06 kg/m/s^2", "steel": "316l", "t_m": "320", "t_s": "300"}
    one, two = (pr.canonical("python", "", {"n": n}, {}, "") for n in (837799, 837800))
    assert one.key != two.key and pr.distance(one, two, {}) == float("inf")  # neighbours in value, two problems in number theory


# =============================================================================
# Duplicates


def test_an_equal_configuration_in_other_units_is_not_run_again() -> None:
    registry, _ = _known(design(1, heat=94, drop=138))
    hit = _check(registry, _test(value="0.0042 m"))
    assert hit is not None and hit.exact and hit.record.finding_id == "F1" and "which passed" in hit.message
    assert _check(registry, _test(value="4.2 mm", method_changed=True)) is not None  # nothing did change


@pytest.mark.parametrize(("value", "blocked"), [("4.25 mm", True), ("4.299 mm", True), ("4.31 mm", False), ("3.9 mm", False)])
def test_the_neighbourhood_of_a_diverged_run_is_closed(value: str, blocked: bool) -> None:
    # The charter's range is 1 to 11 mm, so 0.01 of it is 0.1 mm; the relative difference counts as well.
    registry, _ = _known(failure(1, "residual 0.3 above 1e-5"))
    registry.epsilon = 0.0236  # 0.1 mm of 4.2 mm
    hit = _check(registry, _test(value=value))
    assert (hit is not None) is blocked
    if hit is not None:
        assert not hit.exact and hit.record.outcome == "failed" and "residual 0.3" in hit.message


@pytest.mark.parametrize(("changes", "allowed"), [
    ({"method_changed": True}, False),  # claimed, and nothing differs
    ({"solver": "finite volumes"}, False),  # differs, and is not claimed
    ({"mesh": "fine", "method_changed": True}, True), ({"solver": "finite volumes", "method_changed": True}, True)])
def test_only_a_method_that_really_changed_gets_through(changes: dict[str, Any], allowed: bool) -> None:
    registry, _ = _known(failure(1, "diverged"))
    for value in ("4.2 mm", "4.21 mm"):
        assert (_check(registry, _test(value=value, **changes)) is None) is allowed


def test_a_run_that_said_nothing_is_not_remembered() -> None:
    for finding in (failure(1, "APIConnectionError: Connection error."), {**failure(1, "x"), "status": "interrupted"},
                    failure(1, "no image", kind="continuum", physics={"status": "solver_unavailable"})):
        assert _known(finding)[0].records == []
    _, c = _known(failure(1, "diverged"))
    c["charter"]["tests"][0]["status"] = "retry"  # still being tried
    assert pr.ParamRegistry.from_campaign(c).records == []


def test_a_test_is_no_duplicate_of_itself() -> None:
    registry, c = _known(failure(1, "diverged"))
    assert _check(registry, c["charter"]["tests"][0]) is None


def test_a_passed_run_answers_only_what_it_reported_and_as_strictly_as_it_was_checked() -> None:
    registry, _ = _known(design(1, heat=94, drop=138, tier="computed"), tier="computed")
    assert _check(registry, _test(tier="computed")) is not None
    assert _check(registry, _test(tier="replicated")) is None  # never checked that strictly
    assert _check(registry, _test(tier="computed", quantities=["mass_kg"])) is None
    asked, _ = _known(design(1, heat=94, drop=138, tier="computed"), tier="replicated")
    assert _check(asked, _test(tier="replicated")) is not None  # it was tried, and would end the same way


def test_a_test_without_a_configuration_is_known_by_its_text() -> None:
    def plain(n: int, objective: str, method: str = "") -> dict[str, Any]:
        return normalise_test({"title": f"t{n}", "objective": objective, "method": method, "serves": ["D1"]}, f"T{n}",
                              d_ids={"D1"}, h_ids=set(), round_added=1)

    c = campaign([design(1, heat=1, drop=1)])
    c["charter"]["tests"] = [{**plain(1, "Compute S(1000)"), "status": "passed", "finding_ids": ["F1"]}]
    registry = pr.ParamRegistry.from_campaign(c)
    for test, hit in ((plain(2, "compute  s(1000)"), True), (plain(3, "Compute S(1001)"), False), (plain(4, "Compute S(1000)", "by recursion"), False)):
        assert (registry.check(pr.run_of_test(test), test) is not None) is hit


def test_the_nearest_of_several_is_returned() -> None:
    c = campaign([])
    c["charter"]["tests"] = [{**_test(i, v), "finding_ids": [f"F{i}"], "status": "blocked"} for i, v in ((1, "4.21 mm"), (2, "4.19 mm"))]
    c["ledger"] = [failure(1, "a"), failure(2, "b")]
    hit = _check(pr.ParamRegistry.from_campaign(c), _test(value="4.195 mm"))
    assert hit is not None and hit.record.finding_id == "F2"


# =============================================================================
# Distances and cleaning


def test_distance_uses_the_largest_difference_and_decades() -> None:
    bounds = pr.bounds_of({"parameters": pr.clean_parameters([
        {"name": "re", "min": 10, "max": 1e6}, {"name": "angle_deg", "min": -90, "max": 90}, {"name": "gap", "unit": "mm", "min": 0, "max": 1000}])})
    def d(**pair: tuple[Any, Any]) -> float:
        a, b = ({k: v[i] for k, v in pair.items()} for i in (0, 1))
        return pr.distance(pr.canonical("e", "", a, {}, "", bounds), pr.canonical("e", "", b, {}, "", bounds), bounds)

    assert d(re=(10, 100)) == pytest.approx(0.2) and d(angle=("-9 deg", "9 deg")) == pytest.approx(0.1)
    assert d(gap=("1 mm", "2 mm")) == 0.5  # a thousandth of the range, and twice as wide
    assert d(re=(1000, 1000), angle=("0 deg", "90 deg")) == pytest.approx(0.5)
    assert d(k=("1 W/m/K", "1.01 W/m/K")) == pytest.approx(0.0099, abs=1e-4)
    assert d(k=("1 W", "1 m")) == float("inf")


def test_tables_from_the_model_are_cleaned() -> None:
    rows = pr.clean_parameters([{"name": "spacing_mm", "min": 2, "max": 8}, {"name": "spacing", "min": 0, "max": 1}, {"name": "x", "min": 3, "max": 3},
                                {"name": "y", "unit": "blorp", "min": 0, "max": 1}, {"name": "re", "unit": "-", "min": "1", "max": "9"}, "no"])
    assert rows == [{"name": "spacing", "unit": "mm", "min": 2.0, "max": 8.0}, {"name": "re", "unit": "", "min": 1.0, "max": 9.0}]
    assert pr.clean_run({"solver": "x"}) is None and pr.clean_run("text") is None
    run = pr.clean_run({"params": {f"p{i}": i for i in range(99)}, "method_changed": "yes", "engine": "mine"})
    assert run is not None and len(run["params"]) == pr.MAX_ENTRIES and set(run) == {"params"}


def test_a_solver_study_is_known_by_its_spec() -> None:
    spec = {"geometry": {"parameters": {"t": "10 mm"}}, "mesh": {"element_size": "2 mm", "order": 2}, "conditions": [{"force": "5 kN"}],
            "refinement": {"levels": 3}, "support_distance": None}
    same = {**spec, "geometry": {"parameters": {"t": "0.01 m"}}, "conditions": [{"force": "5000 N"}]}
    finer = {**spec, "mesh": {"element_size": "1 mm", "order": 2}}
    a, b, c = (pr.run_of_spec("structural", s, "mesh_independent") for s in (spec, same, finer))
    assert a.key == b.key and a.engine == "calculix spec" and a.payload["boundary_conditions_si_quantized"]
    assert c.key != a.key and pr.distance(a, c, {}) == 0 and a.method != c.method
