"""Numbers that were stated with more certainty than the calculation gave: roots, equilibria, optima, uncertainties, the values
of an uploaded paper, merged literature records and uploaded spreadsheets."""

from __future__ import annotations

import io
import itertools
import math
from typing import Any

import pytest

from tribos.dynamis.engine import dynamis_equilibrium, dynamis_optimize, dynamis_root_find
from tribos.physis.uncertainty import propagate_uncertainty

# -- Roots ---------------------------------------------------------------------------------------------------------------
DIODE = "I_s*(exp(V/0.02585)-1)-I0"


@pytest.mark.parametrize("current", [1e-9, 1e-7, 5e-7])
@pytest.mark.parametrize("guess", [0.0, 0.1, -3.0, 5.0])
def test_a_root_of_an_equation_in_amperes_is_not_the_start_value(current: float, guess: float) -> None:
    run = dynamis_root_find(DIODE, {"V": guess}, {"I_s": 1e-12, "I0": current})
    assert run["verified"] and run["roots"]["V"] == pytest.approx(0.02585 * math.log(current / 1e-12 + 1), rel=1e-9)


@pytest.mark.parametrize("equation, guess", [("1e-9*(x^2+1)", 0.0), ("x^2+1", 3.0), ("exp(-x)", 1.0), ("exp(-x)", 1000.0), ("tanh(x)-1", 1.0),
                                             ("tanh(x)-1", 100.0), ("1/x", 1.0), ("(x-1)^2+1e-12", 0.0), ("atan(x)-pi/2", 1.0)])
def test_an_equation_without_a_root_has_no_verified_one(equation: str, guess: float) -> None:
    run = dynamis_root_find(equation, {"x": guess})
    assert not run["verified"] and not run["converged"] and "No root" in run["note"]


@pytest.mark.parametrize("equation, guess, root", [
    ("(x-1)^2", 0.0, 1.0), ("(x-1)^3", 0.0, 1.0), ("x^2", 0.5, 0.0), ("sqrt(x)", 0.3, 0.0), ("Abs(x-2)", 0.3, 2.0), ("sin(x)", 3.0, math.pi),
    ("cos(x)-1", 0.3, 0.0), ("x^2-1e-40", 1.0, 1e-20), ("5*x-5e-12", 1.0, 1e-12), ("floor(x)-2", 1.0, None), ("Max(0,x-5)", 2.0, None)])
def test_flat_tiny_and_kinked_roots_are_still_found(equation: str, guess: float, root: float | None) -> None:
    run = dynamis_root_find(equation, {"x": guess})
    assert run["verified"] and (root is None or run["roots"]["x"] == pytest.approx(root, rel=1e-9, abs=1e-30))


def test_systems_of_small_quantities_are_solved_or_refused() -> None:
    run = dynamis_root_find(["5-1e6*I_d-V", "1e-12*(exp(V/0.02585)-1)-I_d"], {"V": 0.0, "I_d": 0.0})
    volt, ampere = run["roots"]["V"], run["roots"]["I_d"]
    assert run["verified"] and 5 - 1e6 * ampere == pytest.approx(volt) and 1e-12 * math.expm1(volt / 0.02585) == pytest.approx(ampere)
    assert not dynamis_root_find(["1e-9*(x+y-1)", "1e-9*(x+y-2)"], {"x": 0.0, "y": 0.0})["verified"]


# -- Equilibria ----------------------------------------------------------------------------------------------------------
def test_an_equilibrium_that_does_not_exist_is_not_verified() -> None:
    run = dynamis_equilibrium({"x": "1e-9*(1+x^2)"}, {"x": 0.0})
    assert not run["verified"] and run["stability"] == "unknown" and "No equilibrium" in run["note"]


@pytest.mark.parametrize("sign", ["-", "+"])
def test_a_zero_real_part_of_a_nonlinear_system_decides_nothing(sign: str) -> None:
    run = dynamis_equilibrium({"x": f"-y{sign}x^3", "y": f"x{sign}y^3"}, {"x": 0.1, "y": 0.1})
    assert run["verified"] and run["stability"] == "undecided_by_linearisation" and "simulation" in run["note"]


@pytest.mark.parametrize("rhs, label", [
    ({"x": "1e-8*(1-x)"}, "stable_node"), ({"x": "-1e6*x", "y": "-1e-3*y"}, "stable_node"), ({"x": "y", "y": "-4*x"}, "center"),
    ({"x": "y", "y": "-1e-20*x"}, "center"), ({"x": "y", "y": "0*x"}, "unstable"), ({"x": "x", "y": "0*y"}, "unstable"),
    ({"x": "-x", "y": "0*y"}, "marginally_stable"), ({"x": "y", "y": "-2*0.7*y-0.7^2*x"}, "stable_node"), ({"x": "-x^3"}, "undecided_by_linearisation")])
def test_stability_is_measured_against_the_system_itself(rhs: dict[str, str], label: str) -> None:
    assert dynamis_equilibrium(rhs, dict.fromkeys(rhs, 0.5))["stability"] == label


# -- Optima --------------------------------------------------------------------------------------------------------------
VALLEYS = "(x-1)^2/50+sin(5*x)^2+(y-2)^2/50+sin(5*y)^2"
RASTRIGIN = "20+x^2-10*cos(2*pi*x)+y^2-10*cos(2*pi*y)"


@pytest.mark.parametrize("objective, side, guess, lowest", [(VALLEYS, 10, None, 0.0015806914), (RASTRIGIN, 5, {"x": 3.2, "y": -2.8}, 0.0)])
def test_one_valley_of_many_is_not_the_verified_minimum(objective: str, side: float, guess: dict[str, float] | None, lowest: float) -> None:
    run = dynamis_optimize(objective, ["x", "y"], bounds={"x": (-side, side), "y": (-side, side)}, initial_guess=guess)
    assert run["optimal_value"] == pytest.approx(lowest, abs=1e-6) if run["verified"] else run["optimum_kind"] == "local"


def test_searches_that_disagree_give_a_local_optimum(monkeypatch: pytest.MonkeyPatch) -> None:
    from tribos.dynamis import minimum

    monkeypatch.setattr(minimum, "_search", lambda *a, **k: None)
    run = dynamis_optimize(RASTRIGIN, ["x", "y"], bounds={"x": (-5, 5), "y": (-5, 5)}, initial_guess={"x": 3.2, "y": -2.8})
    assert run["converged"] and not run["verified"] and run["optimum_kind"] == "local" and "local optimum" in run["note"]


def test_a_valley_above_an_abyss_is_local_and_a_flat_objective_is_followed_down() -> None:
    run = dynamis_optimize("x^3-3*x", ["x"])
    assert run["converged"] and not run["verified"] and run["optimum_kind"] == "local"
    tiny = dynamis_optimize("1e-9*(x-3)^2", ["x"])
    assert tiny["verified"] and tiny["optimal_point"]["x"] == pytest.approx(3.0)
    assert dynamis_optimize("(x-3)^2", ["x"])["verified"]


def test_the_answer_writer_is_told_what_kind_of_optimum_and_root_it_has() -> None:
    from tribos.agents.stem_evidence import _dynamis_other

    text = "".join(_dynamis_other("t", dynamis_optimize("x^3-3*x", ["x"])))
    assert 'goal="local minimum"' in text and "no lower limit" in text
    assert "No root was found" in "".join(_dynamis_other("t", dynamis_root_find("x^2+1", {"x": 0.0})))


# -- Uncertainty ---------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("method", ["both", "linear"])
@pytest.mark.parametrize("expression, value, sigma, mean, std", [("x^2", 0, 1, 1, math.sqrt(2)), ("cos(x)", 0, 0.1, 0.995012, 0.00704),
                                                                 ("(x-1)^2", 1, 0.1, 0.01, 0.01414), ("Abs(x)", 0, 1, 0.79788, 0.60281),
                                                                 ("x^4", 0, 1, 3, math.sqrt(96)), ("x^2", 0.01, 1, 1, math.sqrt(2))])
def test_an_extremum_is_not_exact(method: str, expression: str, value: float, sigma: float, mean: float, std: float) -> None:
    out = propagate_uncertainty(expression, {"x": {"value": value, "uncertainty": sigma}}, method=method, seed=1, n_samples=200000)
    assert out["nominal_value"] == pytest.approx(mean, rel=0.03) and out["standard_uncertainty"] == pytest.approx(std, rel=0.05)
    assert out["result_from"] == "monte_carlo" and "first-order" in out["warnings"][0] and len(out["warnings"][0]) <= 300


@pytest.mark.parametrize("expression, exact", [("a-b", 0.0), ("a/b", 1.0)])
def test_quantities_that_cancel_stay_exact(expression: str, exact: float) -> None:
    same = {k: {"value": 5, "uncertainty": 0.1} for k in "ab"}
    out = propagate_uncertainty(expression, same, correlations={"a,b": 1}, seed=1)
    assert out["nominal_value"] == exact and out["standard_uncertainty"] == 0 and out["warnings"] == []


def test_an_ordinary_result_keeps_its_first_order_headline() -> None:
    out = propagate_uncertainty("x^2", {"x": {"value": 1, "uncertainty": 0.1}}, seed=1)
    assert out["nominal_value"] == 1 and out["standard_uncertainty"] == pytest.approx(0.2) and "result_from" not in out
    assert propagate_uncertainty("x^2", {"x": {"value": 1, "uncertainty": 0.1}}, method="linear")["monte_carlo"] is None


# -- Papers --------------------------------------------------------------------------------------------------------------
def _reproduce(monkeypatch: pytest.MonkeyPatch, lines: list[str]) -> tuple[dict[str, Any], dict[str, Any]]:
    from tribos.papers import extract, reproduce_paper

    page = {"page": 1, "text": "\n".join(["A study of forces", "Ann Lee and Bob Roe", *lines]), "ocr": False}
    monkeypatch.setattr(extract, "_page_texts", lambda _path: ([page], {"title": "A study", "author": None, "n_pages": 1}))
    paper = extract.extract_paper("paper.pdf")
    (row,) = reproduce_paper(paper)["claims"]
    return paper, row


@pytest.mark.parametrize("lines", [
    ["s = F/A", "with F = 12,500 N and A = 0.05 m^2.", "We obtain s = 250,000 Pa."],
    ["s = F/A", "with F = 12 500 N and A = 0.05 m^2.", "We obtain s = 250 000 Pa."],
    ["Q = m*c*dT", "with m = 2 kg, c = 4.186 kJ/(kg K) and dT = 10 °C.", "We obtain Q = 83720 J."],
    ["P = eta*Q", "with eta = 40 % and Q = 100 W.", "We obtain P = 40 W."],
    ["P = eta/100*Q", "with eta = 40 % and Q = 100 W.", "We obtain P = 40 W."],
    ["eta = 100*W/Q", "with W = 40 J and Q = 100 J.", "We obtain eta = 40 %."],
    ["q = k*(Ta - Tb)/L", "with k = 2 W/m·K, Ta = 20 K, Tb = −5 K and L = 0.5 m.", "We obtain q = 100 W/m^2."],
    ["s = F/A", "with F = 1.25 × 10⁴ N and A = 5 ± 0.1 cm².", "We obtain s = 25 MPa."],
])
def test_a_right_paper_is_reproduced_however_it_writes_its_numbers(monkeypatch: pytest.MonkeyPatch, lines: list[str]) -> None:
    _, row = _reproduce(monkeypatch, lines)
    assert row["status"] == "reproduced", row


@pytest.mark.parametrize("wrong", [["s = F/A", "with F = 12,500 N and A = 0.05 m^2.", "We obtain s = 260,000 Pa."],
                                   ["P = eta*Q", "with eta = 40 % and Q = 100 W.", "We obtain P = 4000 W."]])
def test_a_wrong_paper_still_differs(monkeypatch: pytest.MonkeyPatch, wrong: list[str]) -> None:
    assert _reproduce(monkeypatch, wrong)[1]["status"] == "differs"


@pytest.mark.parametrize("value", ["F = 5 foo/bar", "F = 0,5 N", "F = 12 500", "F = 5–10 N", "F = 3, 4 and 5 N"])
def test_a_value_that_is_read_in_part_is_named_and_not_used(monkeypatch: pytest.MonkeyPatch, value: str) -> None:
    paper, row = _reproduce(monkeypatch, ["s = F/A", value, "with A = 0.05 m^2.", "We obtain s = 250000 Pa."])
    assert row["status"] == "not_reproducible" and row["missing"] == ["F"] and "F = " in row["reason"]
    assert "F" not in [p["name"] for p in paper["parameters"]] and "could not be read" in paper["notes"][-1]


@pytest.mark.parametrize("text, value, unit", [
    ("T = 300 K at the wall", 300, "K"), ("T = 300 at the wall", 300, ""), ("N = 100 turns and", 100, ""), ("L = 5 in.", 5, "in"),
    ("T = 0.314 s for the period.", 0.314, "s"), ("M = 5 N m at", 5, "N m"), ("k = 5 W/m K", 5, "W/m K"), ("h = 5 W m−2 K−1.", 5, "W m-2 K-1"),
    ("p = 1,234,567 Pa", 1234567, "Pa"), ("x = 5 (3)", 5, ""), ("a = 9.81 m s-2", 9.81, "m s-2"), ("r = 0.3 1/s", 0.3, "1/s")])
def test_the_unit_ends_where_the_sentence_goes_on(text: str, value: float, unit: str) -> None:
    from tribos.papers.quantities import quantities

    assert [(q.value, q.unit, q.problem) for q in quantities(text)] == [(value, unit, "")]


@pytest.mark.parametrize("text", ["T = 2*pi*sqrt(m/k)", "T = 2π sqrt(m/k)", "f = 1/T    (3)", "y = 3 sin(t)", "y = 2x + 3", "a = 3 + b"])
def test_a_formula_is_not_a_value(text: str) -> None:
    from tribos.papers.quantities import quantities

    assert list(quantities(text)) == []


# -- Literature records --------------------------------------------------------------------------------------------------
def _record(**fields: Any) -> dict[str, Any]:
    return {"source": "crossref", "summary": "", "authors": ["Jane Doe"], "year": "2015", **fields}


def test_a_greek_letter_or_a_doi_makes_another_paper() -> None:
    from tribos.archivon.engine import deduplicate_articles

    title = "Synthesis and magnetic properties of {}-Fe₂O₃ nanoparticles"
    for names in (("α", "γ"), ("α", "α")):
        out = deduplicate_articles([_record(doi="10.1/a", title=title.format(names[0])),
                                    _record(doi="10.1/b", title=title.format(names[1]), is_retracted=True)])
        assert [(r["doi"], bool(r.get("is_retracted"))) for r in out] == [("10.1/a", False), ("10.1/b", True)]


def test_a_retraction_needs_more_than_the_same_title() -> None:
    from tribos.archivon.engine import deduplicate_articles

    title = "Lecture notes on fluid dynamics"
    flagged = _record(doi="10.1/b", title=title, is_retracted=True)
    assert len(deduplicate_articles([_record(title=title, authors=["Max Roe"]), flagged])) == 2
    (one,) = deduplicate_articles([_record(title=title, authors=["Doe, J."]), flagged])  # the same work, without its DOI
    assert one["is_retracted"] is True


@pytest.mark.parametrize("order", [(0, 1), (1, 0)])
def test_the_year_comes_with_the_journal(order: tuple[int, ...]) -> None:
    from tribos.archivon.engine import deduplicate_articles

    title = "Adam a method for stochastic optimization"
    records = [_record(source="arxiv", arxiv_id="1412.6980", title=title, journal="arXiv:cs.LG", year="2014", url="https://arxiv.org/abs/1412.6980"),
               _record(doi="10.1/j", title=title, journal="Journal of Optimization", year="2017", url="https://doi.org/10.1/j")]
    (one,) = deduplicate_articles([records[i] for i in order])
    assert (one["year"], one["journal"], one["doi"], one["url"]) == ("2017", "Journal of Optimization", "10.1/j", "https://doi.org/10.1/j")
    assert one["arxiv_id"] == "1412.6980"


@pytest.mark.parametrize("order", list(itertools.permutations(range(3))))
def test_records_linked_by_their_ids_are_one_work(order: tuple[int, ...]) -> None:
    from tribos.archivon.engine import deduplicate_articles

    records = [_record(source="arxiv", arxiv_id="2001.00001", title="A short title here about flow", journal="arXiv:physics", year="2020"),
               _record(doi="10.1/z", title="A different published title about flow", journal="J. Flow", year="2021"),
               _record(source="semantic_scholar", arxiv_id="2001.00001", doi="10.1/z", title="A different published title about flow")]
    (one,) = deduplicate_articles([records[i] for i in order])
    assert (one["doi"], one["arxiv_id"], one["year"], one["journal"]) == ("10.1/z", "2001.00001", "2021", "J. Flow")


# -- Uploaded tables -----------------------------------------------------------------------------------------------------
@pytest.fixture
def store(tmp_path: Any, monkeypatch: pytest.MonkeyPatch) -> Any:
    from tribos.datasets.store import DatasetStore

    monkeypatch.setenv("TRIBOS_UPLOAD_ROOT", str(tmp_path / "uploads"))
    return DatasetStore(tmp_path / "uploads")


def _upload(store: Any, data: bytes, name: str) -> tuple[dict[str, list[Any]], str]:
    """(the table as the solvers read it, the warnings of the upload)."""
    import asyncio

    from tribos.datasets.models import DatasetProvenanceIn
    from tribos.dynamis.fitting import load_measurements

    record = asyncio.run(store.create_from_stream("alice", [data], name, DatasetProvenanceIn(source_kind="own_experiment")))
    path = store._dataset_dir("alice", record.id) / f"original.{name.rpartition('.')[2]}"
    return load_measurements(str(path)).to_dict(orient="list"), " ".join(record.validation.warnings)


def _workbook(rows: list[list[Any]], merged: tuple[str, ...] = ()) -> bytes:
    from openpyxl import Workbook

    book, out = Workbook(), io.BytesIO()
    for row in rows:
        book.active.append(row)
    for cells in merged:
        book.active.merge_cells(cells)
    book.save(out)
    return out.getvalue()


@pytest.mark.parametrize("rows, merged, expected, said", [
    ([["t", "x"], ["s", "m"], [0, 1.0], [1, 0.5]], (), {"t (s)": [0, 1], "x (m)": [1.0, 0.5]}, "row of units"),
    ([["Position", None, "Force", None], ["x", "y", "Fx", "Fy"], [0, 1, 2, 3], [1, 2, 3, 4]], ("A1:B1", "C1:D1"),
     {"Position x": [0, 1], "Position y": [1, 2], "Force Fx": [2, 3], "Force Fy": [3, 4]}, "merged titles"),
    ([["t", "x"], ["0,1", "1,5"], ["0,2", "2,5"]], (), {"t": [0.1, 0.2], "x": [1.5, 2.5]}, "decimal commas"),
    ([[0, 1.0], [1, 0.5], [2, 0.25]], (), {"column_1": [0, 1, 2], "column_2": [1.0, 0.5, 0.25]}, "no header row"),
    ([["Experiment 5", None], [None, None], ["t", "x"], [0, 1.0], [1, 0.5]], (), {"t": [0, 1], "x": [1.0, 0.5]}, "above the header"),
], ids=["units", "merged header", "decimal commas", "no header", "title"])
def test_a_workbook_is_read_like_the_same_text_table(store: Any, rows: Any, merged: Any, expected: Any, said: str) -> None:
    table, warnings = _upload(store, _workbook(rows, merged), "log.xlsx")
    assert table == expected and said in warnings


def test_a_clean_workbook_is_kept_as_it_is(store: Any) -> None:
    table, warnings = _upload(store, _workbook([["t", "x", "note"], [0, 1.5, "on"], [1, None, None], [2, 3.5, None]]), "log.xlsx")
    assert table["t"] == [0, 1, 2] and "read as follows" not in warnings and "read as text" not in warnings


def test_spaces_between_decimal_commas_and_a_late_decimal_comma(store: Any) -> None:
    table, _ = _upload(store, b"x y\n1,5 2,5\n2,5 3,5\n3,5 4,5\n", "a.csv")
    assert table == {"x": [1.5, 2.5, 3.5], "y": [2.5, 3.5, 4.5]}
    late = "t;u\n" + "\n".join(f"{i};{0 if i < 450 else f'0,{i}'}" for i in range(600))
    table, _ = _upload(store, late.encode(), "b.csv")
    assert table["u"][:2] == [0, 0] and table["u"][-1] == 0.599


def test_the_way_numbers_are_written_is_decided_per_column(store: Any) -> None:
    table, _ = _upload(store, b"a;b;c\n1.234;0,5;1.5\n2.345;0,6;1.234\n3.456;0,7;2.5\n", "a.csv")
    assert table == {"a": [1234, 2345, 3456], "b": [0.5, 0.6, 0.7], "c": [1.5, 1.234, 2.5]}


def test_a_column_of_numbers_that_is_read_as_text_is_named(store: Any) -> None:
    _, warnings = _upload(store, b"day,load\n24.12.2024,1.5\n25.12.2024,off\n26.12.2024,3.5\n27.12.2024,4.5\n", "a.csv")
    assert "'load' is read as text" in warnings and "row 3 ('off')" in warnings and "'day'" not in warnings
