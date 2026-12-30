"""arXiv numbers in a question, double roots and double equilibria, closed systems, levels many decades below the start, curves
that only approach their limit, and spreadsheets with a title or details above the header."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from tribos.dynamis.engine import dynamis_equilibrium, dynamis_optimize, dynamis_root_find, dynamis_simulate_ode


@pytest.mark.parametrize("text", [
    "arxiv.org/abs/1706.03762", "see arxiv.org/pdf/1706.03762.pdf", "https://arxiv.org/html/1706.03762v7", "https://huggingface.co/papers/1706.03762",
    "https://www.alphaxiv.org/abs/1706.03762", "What does 1706.03762 say?", "1706.03762: what is attention", "verify Theorem 3 in 1706.03762",
    "What is 1706.03762 about?", "Explain **1706.03762** simply", "- 1706.03762", "The paper is 1706.03762"])
def test_a_paper_is_found_by_its_number_alone(text: str) -> None:
    from tribos.archivon.identifiers import extract_literature_ids, strip_literature_ids

    assert extract_literature_ids(text) == ["arXiv:1706.03762"]
    assert "1706" not in strip_literature_ids(text)


def test_two_papers_are_found_and_links_are_normalised() -> None:
    from tribos.archivon.identifiers import extract_literature_ids, normalize_literature_id

    assert extract_literature_ids("Compare 1706.03762 with 1810.04805 for translation") == ["arXiv:1706.03762", "arXiv:1810.04805"]
    assert normalize_literature_id("arxiv.org/html/1706.03762v7") == ("arxiv", "1706.03762")


@pytest.mark.parametrize("text", ["k = 1204.5678 N/m", "a wavelength 1204.5678 nm", "3*1204.5678", "3 * 1204.5678", "1204.5678 + 3", "F/1204.5678", "The density is 1204.5678 here",
                                  "-1204.5678", "it costs 1204.5678 EUR"])
def test_a_number_in_a_calculation_is_no_paper(text: str) -> None:
    from tribos.archivon.identifiers import extract_literature_ids, strip_literature_ids

    assert extract_literature_ids(text) == [] and strip_literature_ids(text) == text


@pytest.mark.parametrize("equation, start, root", [
    ("x**2-0.6*x+0.09", 1, 0.3), ("x**2-1.4*x+0.49", 1, 0.7), ("0.1*x**2-x+2.5", 4, 5), ("x-1.4142135623730951", 1, 1.4142135623730951), ("x-(0.1+0.2)", 1, 0.3)])
def test_a_double_root_with_decimal_coefficients_is_found(equation: str, start: float, root: float) -> None:
    found = dynamis_root_find(equation, {"x": start})
    assert found["verified"] and found["roots"]["x"] == pytest.approx(root, rel=1e-12)


def test_an_equation_that_just_misses_zero_has_no_root() -> None:
    assert not dynamis_root_find("x**2-0.6*x+0.0900001", {"x": 1})["verified"]


@pytest.mark.parametrize("rhs, guess, parameters, point", [
    ({"N": "r*N*(1-N/K)-h"}, {"N": 3}, {"r": 1, "K": 4, "h": 1}, 2), ({"N": "r*N*(1-N/K)-h"}, {"N": 900}, {"r": 1, "K": 1000, "h": 250}, 500),
    ({"x": "x**2-2*x+1"}, {"x": 3}, None, 1), ({"th": "I-sin(th)"}, {"th": 1}, {"I": 1}, 1.5707963267948966)])
def test_a_double_equilibrium_is_not_called_stable(rhs: dict[str, str], guess: dict[str, float], parameters: Any, point: float) -> None:
    found = dynamis_equilibrium(rhs, guess, parameters)
    assert found["verified"] and found["stability"] == "undecided_by_linearisation"
    assert next(iter(found["fixed_point"].values())) == pytest.approx(point, rel=1e-11)


def test_slow_and_weakly_damped_systems_keep_their_type() -> None:
    assert dynamis_equilibrium({"T": "-(T-300)/3600", "i": "(5-i)/1e-10"}, {"T": 310, "i": 1})["stability"] == "stable_node"
    assert dynamis_equilibrium({"x": "-1e-9*x*(x-2)*(1+x)", "y": "-y"}, {"x": 3, "y": 1})["stability"] == "stable_node"
    assert dynamis_equilibrium({"x": "v", "v": "-sin(x)-1e-6*v"}, {"x": 0.1, "v": 0.1})["stability"] == "stable_spiral"


@pytest.mark.parametrize("k, guess", [((1, 0.5, 2, 0.3), (1, 0, 0)), ((0.1, 0.3, 0.7, 0.2), (1, 1, 1))])
def test_a_closed_system_keeps_the_total_of_the_guess(k: tuple[float, ...], guess: tuple[float, ...]) -> None:
    rhs = {"a": "-k1*a+k2*b", "b": "k1*a-k2*b-k3*b+k4*c", "c": "k3*b-k4*c"}
    found = dynamis_equilibrium(rhs, dict(zip("abc", guess, strict=True)), dict(zip(("k1", "k2", "k3", "k4"), k, strict=True)))
    a, b, c = found["fixed_point"].values()
    assert found["verified"] and "not the only one" in found["note"] and found["stability"] == "marginally_stable"
    assert a + b + c == pytest.approx(sum(guess), rel=1e-12) and k[0] * a == pytest.approx(k[1] * b) and k[2] * b == pytest.approx(k[3] * c)
    assert "note" not in dynamis_equilibrium({"x": "1-x"}, {"x": 0})


@pytest.mark.parametrize("rhs, start, span, condition, time", [
    ({"p": "-0.02*p"}, {"p": 101325}, 3600, "p-1e-4", 1036.8214), ({"N": "-2.303/0.21*N"}, {"N": 1e12}, 10, "N-1", 2.519546),
    ({"N": "-2.303/0.21*N"}, {"N": 1e12}, 10, "N=1", 2.519546), ({"x": "-x"}, {"x": 1}, 100, "x-1e-9", 20.723)])
def test_a_level_many_decades_below_the_start_is_reached(rhs: dict[str, str], start: dict[str, float], span: float, condition: str, time: float) -> None:
    assert dynamis_simulate_ode(rhs, start, (0, span), stop_when=condition)["stopped"]["t"] == pytest.approx(time, rel=3e-4)


@pytest.mark.parametrize("rhs, start, span, condition, method", [
    *(({"x": "-x"}, {"x": 1}, span, "x", method) for span in (30, 100, 1000) for method in ("RK45", "LSODA")),
    ({"x": "v", "v": "-v"}, {"x": 0, "v": 1}, 60, "x-1", "RK45"), ({"x": "v", "v": "-x"}, {"x": 1, "v": 0}, 60, "x-2", "RK45")])
def test_a_value_that_only_fades_away_never_reaches_zero(rhs: dict[str, str], start: dict[str, float], span: float, condition: str, method: str) -> None:
    with pytest.raises(ValueError, match="does not become zero"):
        dynamis_simulate_ode(rhs, start, (0, span), stop_when=condition, method=method)


@pytest.mark.parametrize("objective, start, minimize, limit", [
    ("erfc(x)", 0, True, 0), ("erfc(x)", 1, True, 0), ("100/(1+exp(-(x-37)/2))", 37, False, 100), ("1-exp(-x)", 1000, False, 1), ("1-exp(-x)", 5000, False, 1)])
def test_a_curve_that_only_approaches_its_limit_has_no_optimum(objective: str, start: float, minimize: bool, limit: float) -> None:
    found = dynamis_optimize(objective, ["x"], initial_guess={"x": start}, minimize=minimize)
    assert not found["verified"] and "without reaching it" in found["note"] and found["optimal_value"] == pytest.approx(limit, abs=1e-9)


@pytest.mark.parametrize("objective, start, point", [("(x-1)**2*exp(-x)", 0, 1), ("5+0*x", 1, 1), ("Max(0,1-x)**2", -3, None), ("(x-1)**2+(y+2)**4", 0, 1)])
def test_a_minimum_that_is_reached_stays_one(objective: str, start: float, point: float | None) -> None:
    names = ["x", "y"] if "y" in objective else ["x"]
    found = dynamis_optimize(objective, names, initial_guess=dict.fromkeys(names, start))
    assert found["verified"] and (point is None or found["optimal_point"]["x"] == pytest.approx(point, abs=1e-5))


NUMBERS: list[list[Any]] = [[0, 1, 2], [1, 2, 3], [2, 3, 4], [3, 4, 5]]
ALLOYS: list[list[Any]] = [["A", 400, 380, 350], ["B", 300, 280, 250]]


@pytest.mark.parametrize("rows, merged, header, count", [
    ([["Heat treatment study"], ["Alloy", 20, 100, 250], *ALLOYS], None, ["Alloy", 20, 100, 250], 2),
    ([["Heat treatment study"], ["Alloy", 100, 200, 300], *ALLOYS], None, ["Alloy", 100, 200, 300], 2),
    ([["Heat treatment study", None, None, None], ["Alloy", 100, 200, 300], *ALLOYS], "A1:D1", ["Alloy", 100, 200, 300], 2),
    ([["Growth"], ["Strain", 0, 24, 48], ["wt", 1, 2, 3], ["mut", 2, 3, 4]], None, ["Strain", 0, 24, 48], 2),
    ([["Operator", "Ali", None], ["Machine", "MTS", None], ["Time", "Force", "Disp"], *NUMBERS], None, ["Time", "Force", "Disp"], 4),
    ([["Operator", "Ali", None], ["Time", "Force", "Disp"], ["s", "N", "mm"], *NUMBERS], None, ["Time (s)", "Force (N)", "Disp (mm)"], 4),
    ([["Time", "Force", None], ["s", "N", "mm"], *NUMBERS], None, ["Time (s)", "Force (N)", "column_3 (mm)"], 4),
    ([["Name", None, "Role"], ["A", "x", "r"], ["B", "y", "s"]], None, ["Name", "column_2", "Role"], 2),
    ([["Sample", None], ["A", 1], ["B", 2]], None, ["Sample", "column_2"], 2)])
def test_a_title_or_details_above_the_header_are_not_the_header(tmp_path: Path, rows: list[list[Any]], merged: str | None, header: list[Any], count: int) -> None:
    from openpyxl import Workbook, load_workbook

    from tribos.datasets.plain_table import write_plain_table

    book = Workbook()
    for row in rows:
        book.active.append(row)
    if merged:
        book.active.merge_cells(merged)
    book.save(tmp_path / "in.xlsx")
    write_plain_table(tmp_path / "in.xlsx", tmp_path / "out.xlsx", ".xlsx")
    with open(tmp_path / "out.xlsx", "rb") as fh:
        names, *body = [list(r) for r in load_workbook(fh).active.iter_rows(values_only=True)]
    assert names == header and body == rows[-count:]
