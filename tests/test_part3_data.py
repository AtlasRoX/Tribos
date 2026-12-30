"""Spreadsheets with gaps in the header, stability of systems with far apart time constants, optima that are never reached, zeros
that are only touched, papers that use I and E as quantities, gauge pressures, and literature records and labels."""

from __future__ import annotations

import asyncio
import csv
import math
from pathlib import Path
from typing import Any

import httpx
import pytest

from tribos.dynamis.engine import dynamis_equilibrium, dynamis_optimize, dynamis_simulate_ode


# -- Tables --------------------------------------------------------------------------------------------------------------
def _sheet(tmp_path: Path, rows: list[list[Any]], merged: tuple[str, ...] = ()) -> tuple[list[Any], list[list[Any]], str]:
    from openpyxl import Workbook, load_workbook

    from tribos.datasets.plain_table import write_plain_table

    book = Workbook()
    for row in rows:
        book.active.append(row)
    for cells in merged:
        book.active.merge_cells(cells)
    book.save(tmp_path / "in.xlsx")
    notes = write_plain_table(tmp_path / "in.xlsx", tmp_path / "out.xlsx", ".xlsx")
    with open(tmp_path / ("out.xlsx" if notes else "in.xlsx"), "rb") as fh:
        header, *body = [list(r) for r in load_workbook(fh).active.iter_rows(values_only=True)]
    return header, body, "; ".join(notes)


READINGS: list[list[Any]] = [["A", 1.2, 1.3, 1.4], ["B", 2.2, 2.3, 2.4], ["C", 3.2, 3.3, 3.4]]


@pytest.mark.parametrize("rows, merged, header, count", [
    ([["Sample", "Readings", None, None], *READINGS], ("B1:D1",), ["Sample", "Readings 1", "Readings 2", "Readings 3"], 3),
    ([["Sample", "Readings", None, None], *READINGS], (), ["Sample", "Readings", "column_3", "column_4"], 3),
    ([["Time", "Channel 1", "Channel 2", None, None], ["08:00", 1.2, 1.3, 1.4, 2], ["09:00", 2.2, 2.3, 2.4, 3]], (),
     ["Time", "Channel 1", "Channel 2", "column_4", "column_5"], 2),
    ([["Run", "Notes", None, None], ["r1", 10, 20, 30], ["r2", 11, 21, 31]], (), ["Run", "Notes", "column_3", "column_4"], 2),
    ([["t", None, None], [1, 2, 3], [2, 3, 4]], (), ["t", "column_2", "column_3"], 2),
    ([["Tensile tests"], ["Sample", "Readings", None, None], *READINGS], ("B2:D2",), ["Sample", "Readings 1", "Readings 2", "Readings 3"], 3)])
def test_a_header_with_gaps_keeps_every_row(tmp_path: Path, rows: list[list[Any]], merged: tuple[str, ...], header: list[str], count: int) -> None:
    names, body, notes = _sheet(tmp_path, rows, merged)
    assert names == header and len(body) == count and body == rows[-count:] and "without a name" in notes


@pytest.mark.parametrize("rows, merged, header, count", [
    ([["Population by region"], ["Region", 2020, 2021, 2022], ["North", 1, 2, 3], ["South", 1, 2, 4]], (), ["Region", 2020, 2021, 2022], 2),
    ([["Region", "Population", None, None], [None, 2020, 2021, 2022], ["North", 1, 2, 3], ["South", 1, 2, 4]], ("B1:D1",),
     ["Region", "Population 2020", "Population 2021", "Population 2022"], 2),
    ([["My test"], ["wavelength", 400, 500], [0.1, 1, 2], [0.2, 1, 2]], (), ["wavelength", 400, 500], 2),
    ([["My test"], ["Sample", "F", "x"], ["a", 1, 2], ["b", 1, 2]], (), ["Sample", "F", "x"], 2),
    ([[None, "b", "c", "d"], ["x", 1, 2, 3], ["y", 1, 2, 3]], (), [None, "b", "c", "d"], 2)])
def test_headings_that_are_numbers_or_stand_below_a_title_stay_the_header(tmp_path: Path, rows: list[list[Any]], merged: tuple[str, ...], header: list[Any],
                                                                          count: int) -> None:
    names, body, _notes = _sheet(tmp_path, rows, merged)
    assert names == header and len(body) == count


@pytest.mark.parametrize("text, count", [("Sample,Readings\nA,1.2,1.3,1.4\nB,2,3,4\nC,2,3,4\n", 3), ("Sample;Readings\nA;1,2;1,3;1,4\nB;2;3;4\n", 2)])
def test_a_text_table_with_a_short_header_keeps_every_row(tmp_path: Path, text: str, count: int) -> None:
    from tribos.datasets.plain_table import write_plain_table

    (tmp_path / "in.csv").write_text(text, encoding="utf-8")
    notes = write_plain_table(tmp_path / "in.csv", tmp_path / "out.csv", ".csv")
    header, *body = csv.reader((tmp_path / "out.csv").read_text(encoding="utf-8").splitlines())
    assert header == ["Sample", "Readings", "column_3", "column_4"] and len(body) == count and body[0] == ["A", "1.2", "1.3", "1.4"]
    assert any("without a name" in n for n in notes)


@pytest.mark.parametrize("text", ["t,x\n0,5,1,5\n1,5,2,5\n", "Run,F,x\nA,1,5,2,5\nB,2,5,3,5\n", "t,x,y\n0,0,5,1,5\n1,1,5,2,5\n"])
def test_decimal_commas_are_not_taken_for_columns_without_a_name(tmp_path: Path, text: str) -> None:
    from tribos.datasets.plain_table import AmbiguousTable, write_plain_table

    (tmp_path / "in.csv").write_text(text, encoding="utf-8")
    with pytest.raises(AmbiguousTable):
        write_plain_table(tmp_path / "in.csv", tmp_path / "out.csv", ".csv")


# -- Stability -----------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("rhs, guess, label", [
    ({"T": "-(T-300)/3600", "i": "(5-i)/1e-10"}, {"T": 300, "i": 1}, "stable_node"),
    ({"x": "-1e-5*x", "y": "-1e8*y"}, None, "stable_node"), ({"x": "-1e-5*x+x^2", "y": "-1e8*y"}, {"x": 0, "y": 0}, "stable_node"),
    ({"x": "1e-5*x", "y": "-1e8*y"}, None, "saddle"), ({"x": "0*x", "y": "-1e8*y"}, None, "marginally_stable"),
    ({"x": "y", "y": "-4*x"}, None, "center"), ({"x": "-y-x^3", "y": "x-y^3"}, {"x": 0.1, "y": 0.1}, "undecided_by_linearisation"),
    # 0.3 - 0.1 - 0.2 is -3e-17 in floating point, and zero.
    ({"x": "0.3*x-y", "y": "x-0.1*y-0.2*y"}, {"x": 0, "y": 0}, "center"), ({"x": "-(x-1)^2", "y": "-y"}, {"x": 3, "y": 1}, "undecided_by_linearisation")])
def test_slow_is_not_neutral_beside_something_very_fast(rhs: dict[str, str], guess: dict[str, float] | None, label: str) -> None:
    run = dynamis_equilibrium(rhs, guess or dict.fromkeys(rhs, 0.5))
    assert run["stability"] == label and run["verified"]


def test_parameters_that_cancel_give_a_zero_real_part() -> None:
    run = dynamis_equilibrium({"x": "(a-b-c)*x-y", "y": "x"}, {"x": 0.0, "y": 0.0}, {"a": 0.3, "b": 0.1, "c": 0.2})
    assert run["stability"] == "center"


# -- Optima --------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("objective, options", [
    ("exp(-x)", {}), ("1-exp(-x)", {"minimize": False, "bounds": {"x": (0, None)}}), ("tanh(x)", {}), ("1/x", {"bounds": {"x": (1, None)}}),
    ("x^2/(1+x^2)", {"minimize": False}), ("log(1+exp(-x))", {})])
def test_a_limit_is_not_an_optimum(objective: str, options: dict[str, Any]) -> None:
    from tribos.agents.stem_evidence import _dynamis_other

    run = dynamis_optimize(objective, ["x"], **options)
    assert not run["verified"] and not run["converged"] and "without reaching it" in run["note"]
    assert "without reaching it" in "".join(_dynamis_other("t", run))


@pytest.mark.parametrize("objective, options, x", [
    ("x^2", {}, 0.0), ("(x-1)^2", {}, 1.0), ("x^2*exp(-x)", {}, 0.0), ("x*exp(-x)", {"minimize": False}, 1.0), ("5+0*x", {}, None), ("Max(0,1-x)", {}, None),
    ("exp(-x)", {"bounds": {"x": (0, 5)}}, 5.0), ("x^2/(1+x^2)", {}, 0.0), ("(x-1e6)^2", {}, 1e6)])
def test_an_optimum_that_is_reached_stays_verified(objective: str, options: dict[str, Any], x: float | None) -> None:
    run = dynamis_optimize(objective, ["x"], **options)
    assert run["verified"] and (x is None or run["optimal_point"]["x"] == pytest.approx(x, abs=1e-6))


def test_a_limit_in_one_of_two_variables_is_not_an_optimum() -> None:
    assert "without reaching it" in dynamis_optimize("(x-1)^2+exp(-y)", ["x", "y"])["note"]
    assert dynamis_optimize("(x-1)^2+0*y", ["x", "y"])["verified"]


# -- Zeros of a condition ------------------------------------------------------------------------------------------------
OSCILLATOR = {"x": "v", "v": "-x"}


@pytest.mark.parametrize("start, span, condition, time", [
    ({"x": 1, "v": 0}, 10, "1+x", math.pi), ({"x": 1, "v": 0}, 100, "x = -1", math.pi), ({"x": 1, "v": 0}, 10, "v+1", math.pi / 2),
    ({"x": -1, "v": 0}, 10, "x+1", 2 * math.pi), ({"x": 1e-9, "v": 0}, 10, "x+1e-9", math.pi),
    ({"x": 1, "v": 0}, 10, "(1+x)^2", math.pi), ({"x": 1, "v": 0}, 10, "x^3", math.pi / 2), ({"x": 1, "v": 0}, 10, "x*x*x*(2+v)^2", math.pi / 2),
    ({"x": 1, "v": 0}, 10, "x+0.9999", math.acos(-0.9999)),  # through zero and back within one step
    ({"x": 1, "v": 0}, 10, "x", math.pi / 2)])
def test_a_run_stops_at_a_zero_that_is_only_touched(start: dict[str, float], span: float, condition: str, time: float) -> None:
    run = dynamis_simulate_ode(OSCILLATOR, start, (0, span), stop_when=condition)
    assert run["stopped"]["t"] == pytest.approx(time, abs=1e-6)
    assert ("only touches zero" in run["stopped"]["note"]) == (condition in ("1+x", "(1+x)^2", "x = -1", "v+1", "x+1", "x+1e-9"))


@pytest.mark.parametrize("method", ["LSODA", "Radau", "DOP853"])
def test_a_touch_is_found_at_its_time_with_every_solver(method: str) -> None:
    run = dynamis_simulate_ode(OSCILLATOR, {"x": 1, "v": 0}, (0, 10), stop_when="1+x", method=method)
    # The error of LSODA carries x a little below -1, which is no crossing 1e-4 s earlier.
    assert run["stopped"]["t"] == pytest.approx(math.pi, abs=1e-6) and "only touches zero" in run["stopped"]["note"]


@pytest.mark.parametrize("rhs, start, span, condition", [
    (OSCILLATOR, {"x": 1, "v": 0}, 10, "x+1.0001"), ({"x": "-x"}, {"x": 1}, 40, "x"),
    ({"x": "-x+(1 if 14.5<t<21 else 0)"}, {"x": 1}, 40, "x"), ({"x": "-2*x^1.5"}, {"x": 1}, 1e5, "x"),
    ({"x": "-x+(1 if 18<t<25 else 0)"}, {"x": 1}, 40, "x"), ({"x": "-x+(1 if 18<t<25 else 0)"}, {"x": 1}, 40, "x^2")])
def test_a_value_that_misses_zero_or_fades_away_does_not_reach_it(rhs: dict[str, str], start: dict[str, float], span: float, condition: str) -> None:
    with pytest.raises(ValueError, match="does not become zero"):
        dynamis_simulate_ode(rhs, start, (0, span), stop_when=condition)


# -- Papers --------------------------------------------------------------------------------------------------------------
def _paper(monkeypatch: pytest.MonkeyPatch, *lines: str) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    from tribos.papers import extract, reproduce_paper

    page = {"page": 1, "text": "\n".join(["A study of forces", "Ann Lee and Bob Roe", *lines]), "ocr": False}
    monkeypatch.setattr(extract, "_page_texts", lambda _path: ([page], {"title": "A study", "author": None, "n_pages": 1}))
    paper = extract.extract_paper("paper.pdf")
    return paper, reproduce_paper(paper)["claims"]


@pytest.mark.parametrize("lines", [
    ("V = I*R", "with I = 2 A and R = 3 kΩ", "we obtain V = 6 kV"), ("P = I^2*R", "I = 2 A, R = 3 Ω", "we obtain P = 12 W"),
    ("d = F*L^3/(3*E*I)", "with F = 100 N, L = 2 m, E = 210 GPa and I = 1e-6 m^4", "we obtain d = 1.27 mm"),
    ("r = a*(1-e^2)", "with a = 2 m and e = 0.5", "we obtain r = 1.5 m"), ("N = N0*e^(-t/T)", "with N0 = 100, t = 2 s, T = 2 s", "we obtain N = 36.8"),
    ("c = sqrt(gamma*R*T)", "with gamma = 1.4, R = 287 J/(kg K) and T = 300 K", "we obtain c = 347 m/s"),
    ("dS/dt = -beta*S*I", "dI/dt = beta*S*I - gamma*I", "S(0) = 0.99, I(0) = 0.01, beta = 0.5, gamma = 0.1", "we obtain I(10) = 0.2944"),
    ("F = p*A", "with p = 760 mm Hg and A = 1 m^2.", "We obtain F = 101325 N."), ("A = b*h", "with b = (20 ± 1) mm and h = 5 mm", "we obtain A = (100 ± 5) mm^2")])
def test_a_right_paper_is_reproduced(monkeypatch: pytest.MonkeyPatch, lines: tuple[str, ...]) -> None:
    _paper_read, rows = _paper(monkeypatch, *lines)
    assert [r["status"] for r in rows] == ["reproduced"]


def test_one_claim_that_cannot_be_worked_out_leaves_the_others(monkeypatch: pytest.MonkeyPatch) -> None:
    _p, rows = _paper(monkeypatch, "T = 2*pi*sqrt(L/g)", "with L = -1 m and g = 9.81 m/s^2", "s = 2*b", "b = 3 m", "we obtain T = 2 s and s = 7 m")
    assert [r["status"] for r in rows] == ["not_reproducible", "differs"] and "no real value" in rows[0]["reason"]
    _p, (row,) = _paper(monkeypatch, "V = I*R", "R = 3 kΩ", "we obtain V = 6 kV")
    assert row["status"] == "not_reproducible" and row["missing"] == ["I"]


def test_a_spread_in_brackets_does_not_widen_what_counts_as_equal(monkeypatch: pytest.MonkeyPatch) -> None:
    _p, (row,) = _paper(monkeypatch, "A = b*h", "with b = 20 mm and h = 5 mm", "we obtain A = (1.30 ± 0.05) x 10^-4 m^2")
    assert row["status"] == "differs"


@pytest.mark.parametrize("text, value, unit", [
    ("I = 2 A", 2, "A"), ("Q = 3 a", 3, ""), ("p = 30 in Hg", 30, "inHg"), ("p = 5 mm H₂O at", 5, "mmH2O"), ("p = 760 mmHg", 760, "mmHg"), ("h = 5 mm Al", 5, "mm"),
    ("b = (20 ± 1) mm", 20, "mm"), ("t = (1.42 ± 0.03) x 10^-3 s", 1.42e-3, "s")])
def test_a_value_is_read_whole(text: str, value: float, unit: str) -> None:
    from tribos.papers.quantities import quantities

    (q,) = quantities(text)
    assert (q.value, q.unit, q.problem) == (pytest.approx(value), unit, "")


@pytest.mark.parametrize("text", ["b = (20, 25) mm", "b = (20 ± 1 mm)", "p = 760 mm of mercury", "p = 5 mm Hg/min", "p = 760 mm (Hg)", "n = (1.2 × 10^3) m", "b = [20 ± 1] mm"])
def test_a_value_that_cannot_be_read_is_named(text: str) -> None:
    from tribos.papers.quantities import quantities

    (q,) = quantities(text)
    assert q.problem


def test_a_formula_in_brackets_is_no_value() -> None:
    from tribos.papers.quantities import quantities

    assert not [q for text in ("V = (4/3)*pi*r^3", "y = (2*x+1)", "y = (2 × 10^3)*x", "y = (2*exp(x))") for q in quantities(text)]


# -- Pressures and other units -------------------------------------------------------------------------------------------
@pytest.mark.parametrize("value, source, target, result", [
    (100, "psig", "kPa", 790.8007), (100, "psia", "kPa", 689.4757), (20, "barg", "bara", 21.01325), (21.01325, "bara", "barg", 20), (5, "bar(g)", "kPa", 601.325),
    (100, "psig", "barg", 6.894757), (10, "psid", "kPa", 68.94757), (300, "kPa(a)", "MPa", 0.3), (2, "kg/cm2(g)", "kPa", 297.458), (5, "bar", "kPa", 500),
    (1, "G", "T", 1e-4), (1, "kG", "T", 0.1), (1, "T", "gauss", 1e4), (1, "Oe", "A/m", 79.57747), (1, "mil", "mm", 0.0254), (1, "mm", "mil", 39.37008),
    (3, "mil/year", "mm/year", 0.0762), (1, "mil", "mrad", 0.9817477), (100, "C", "F", 212)])
def test_everyday_units_are_converted(value: float, source: str, target: str, result: float) -> None:
    from tribos.physis.units import convert_units

    assert convert_units(value, source, target)["converted_value"] == pytest.approx(result, rel=1e-6)


def test_the_assumed_atmosphere_is_told_to_the_writer() -> None:
    from tribos.agents.stem_evidence import render_physis
    from tribos.physis.units import convert_units
    from tribos.tools.registry import ToolResult

    data = convert_units(100, "psig", "kPa")
    assert "101.325 kPa" in data["note"] and "689.476 kPa" in data["note"] and "note" not in convert_units(100, "psi", "kPa")
    assert "101.325 kPa" in "".join(render_physis(ToolResult(success=True, tool_name="physis_units", data=data)))
    with pytest.raises(ValueError, match="vacuum"):
        convert_units(-2, "barg", "kPa")


@pytest.mark.parametrize("pressure", ["20 barg", "20 bar(g)", "21.01325 bara", "290.0755 psig", {"value": 20, "unit": "barg"}, "2 MPa"])
def test_a_vessel_takes_its_gauge_pressure(pressure: Any) -> None:
    from tribos.engcalc import run_calculator

    out = run_calculator("pressure_vessel", {"pressure": pressure, "diameter": "1 m", "thickness": "10 mm"})
    assert next(r for r in out["results"] if r["name"] == "hoop_stress")["display_value"] == pytest.approx(101.0, rel=1e-5)


def test_a_stress_is_no_gauge_pressure_and_a_mil_is_a_thickness() -> None:
    from tribos.engcalc import run_calculator

    with pytest.raises(ValueError, match="gauge pressure"):
        run_calculator("pressure_vessel", {"pressure": "20 barg", "diameter": "1 m", "allowable_stress": "20 ksig"})
    out = run_calculator("pressure_vessel", {"pressure_barg": 20, "diameter": "1 m", "thickness": "400 mil"})
    assert next(i for i in out["inputs"] if i["name"] == "thickness")["value"] == pytest.approx(0.01016)


def test_a_fluid_state_is_at_the_absolute_pressure() -> None:
    pytest.importorskip("CoolProp")
    from tribos.physis.fluids import fluid_properties

    gauge = fluid_properties("Water", temperature="20 degC", pressure="100 psig", outputs=["density"])
    assert gauge["inputs"]["P_Pa"] == pytest.approx(790800.73) and "atmosphere of 101.325 kPa" in gauge["note"]
    assert fluid_properties("Water", temperature="20 degC", pressure="100 psia", outputs=["density"])["inputs"]["P_Pa"] == pytest.approx(689475.73)
    with pytest.raises(ValueError, match="pressure difference"):
        fluid_properties("Water", temperature="20 degC", pressure="5 psid")


# -- Literature ----------------------------------------------------------------------------------------------------------
BIORXIV = {"title": "Fast transport in ordered graphene films", "authors": ["Jane Doe"], "doi": "10.1101/2020.01.01.123", "journal": "bioRxiv", "year": "2020",
           "url": "https://biorxiv.org/a", "source": "crossref"}
JOURNAL = {"title": "Fast transport in ordered graphene films", "authors": ["Doe, J."], "doi": "10.1038/x", "journal": "Nature", "year": "2021",
           "url": "https://nature.com/a", "source": "openalex"}


def test_a_preprint_with_its_own_doi_is_merged_into_the_journal_version() -> None:
    from tribos.archivon.engine import deduplicate_articles

    for pair in ([BIORXIV, JOURNAL], [JOURNAL, BIORXIV]):
        (one,) = deduplicate_articles(pair)
        assert (one["doi"], one["year"], one["journal"], one["url"]) == ("10.1038/x", "2021", "Nature", "https://nature.com/a")
    assert len(deduplicate_articles([{**BIORXIV, "doi": "10.1002/a", "journal": "Carbon"}, JOURNAL])) == 2
    assert len(deduplicate_articles([BIORXIV, {**JOURNAL, "authors": ["K. Lee"]}])) == 2


def _atom(number: str, abstract: str, comment: str = "") -> str:
    return (f"<entry><id>http://arxiv.org/abs/{number}v2</id><title>Magnetic properties of hematite nanoparticles {number[-1]}</title><summary>{abstract}</summary>"
            f"<published>2018-01-01T00:00:00Z</published><author><name>Ann Lee</name></author><arxiv:comment>{comment}</arxiv:comment></entry>")


def test_withdrawn_and_retracted_works_are_left_out_and_named(monkeypatch: pytest.MonkeyPatch) -> None:
    from tribos.archivon.clients import ArchivonClients
    from tribos.archivon.engine import ArchivonEngine
    from tribos.archivon.integrity import CrossrefIntegrityClient

    feed = ('<feed xmlns="http://www.w3.org/2005/Atom" xmlns:arxiv="http://arxiv.org/schemas/atom">'
            + _atom("1801.00001", "This paper has been withdrawn by the author due to a crucial sign error in hematite.")
            + _atom("1801.00002", "Magnetic hematite nanoparticles are measured.", "Withdrawn due to an error in Fig. 2")
            + _atom("1801.00003", "Heat is withdrawn from magnetic hematite nanoparticles.", "12 pages") + "</feed>")
    retracted = {"DOI": "10.1000/ret", "title": ["RETRACTED ARTICLE: Magnetic hematite nanoparticles with giant coercivity"], "type": "journal-article",
                 "container-title": ["J. Magn."], "author": [{"given": "Cy", "family": "Bo"}], "issued": {"date-parts": [[2019]]}}

    def handler(request: httpx.Request) -> httpx.Response:
        if "arxiv" in request.url.host:
            return httpx.Response(200, text=feed)
        return httpx.Response(200, json={"message": {"items": [] if "filter" in request.url.params else [retracted]}})

    monkeypatch.setenv("TRIBOS_ARCHIVON_FULLTEXT", "0")  # its address check asks DNS
    transport = httpx.MockTransport(handler)
    engine = ArchivonEngine(clients=ArchivonClients(transport=transport), integrity_client=CrossrefIntegrityClient(transport=transport))
    found = asyncio.run(engine.literature_search("magnetic hematite nanoparticles", sources=["arxiv", "crossref"]))
    assert [p["arxiv_id"] for p in found["passages"]] == ["1801.00003"]
    excluded = {a.get("arxiv_id") or a["doi"]: a["excluded_reason"] for a in found["excluded_articles"]}
    assert excluded == {"1801.00001": "withdrawn", "1801.00002": "withdrawn", "10.1000/ret": "retracted"}


@pytest.mark.parametrize("abstract, comment, withdrawn", [
    ("This submission has been withdrawn by arXiv administrators", "", True), ("The authors have withdrawn this paper due to an error.", "", True),
    ("This paper is temporarily withdrawn", "", True), ("Withdrawn.", "", True), ("We study heat.", "12 pages, withdrawn by the authors", True),
    ("This version is not withdrawn", "", False), ("Heat is withdrawn from the rod", "", False), ("This work was withdrawn from the grid by a pump", "", False),
    ("We study heat.", "replaces the withdrawn paper 1801.00001", False), ("The piston is withdrawn by a motor", "", False)])
def test_only_a_paper_that_was_withdrawn_itself_counts(abstract: str, comment: str, withdrawn: bool) -> None:
    from tribos.archivon.integrity import says_withdrawn

    assert says_withdrawn(abstract, comment) is withdrawn


def test_a_mark_in_the_title_survives_a_merge_and_a_survey_of_retractions_is_a_paper() -> None:
    from tribos.archivon.engine import deduplicate_articles
    from tribos.archivon.grading import is_integrity_notice
    from tribos.archivon.integrity import article_integrity

    for doi in (JOURNAL["doi"], None):
        (one,) = deduplicate_articles([JOURNAL, {**JOURNAL, "doi": doi, "title": "RETRACTED ARTICLE: " + JOURNAL["title"]}])
        assert article_integrity(one).status == "retracted"
    assert article_integrity({"title": "Retracted papers in physics: a survey"}).status == "unchecked"
    assert article_integrity({"title": "[Withdrawn] Cold fusion in a jar"}).status == "withdrawn"
    assert is_integrity_notice({"title": "Retraction: Cold fusion in a jar"}) and is_integrity_notice({"title": "Retraction Note to: Cold fusion in a jar"})
    withdrawn = {**BIORXIV, "doi": None, "arxiv_id": "1801.00001", "journal": "arXiv", "source": "arxiv", "withdrawn": True}
    assert article_integrity(deduplicate_articles([withdrawn, JOURNAL])[0]).status == "unchecked"  # the journal's version stands


@pytest.mark.parametrize("authors, label, names", [
    (["Claude E. Shannon"], "[Shannon, 1948 | DOI:10.1/x]", "Claude E. Shannon"), (["Einstein, A.", "Rosen, N."], "[Einstein and Rosen, 1948 | DOI:10.1/x]", "A. Einstein, N. Rosen"),
    (["ATLAS Collaboration"], "[ATLAS Collaboration, 1948 | DOI:10.1/x]", "ATLAS Collaboration"), (["Rosen N"], "[Rosen, 1948 | DOI:10.1/x]", "Rosen N"),
    (["Robert Smith Jr."], "[Smith, 1948 | DOI:10.1/x]", "Robert Smith Jr."), (["A. Bo", "C. Do", "E. Fo"], "[Bo et al., 1948 | DOI:10.1/x]", "A. Bo, C. Do, E. Fo")])
def test_et_al_is_for_three_authors_or_more(authors: list[str], label: str, names: str) -> None:
    from tribos.archivon.engine import _citation_label, _format_authors

    assert _citation_label({"year": 1948, "doi": "10.1/x"}, authors) == label and _format_authors(authors) == names


@pytest.mark.parametrize("authors", ["Bo et al.", "A. Bo, C. Do et al.", "Bo, A et al.", ["A. Bo", "et al."], ["A. Bo et al. (LIGO Collaboration and Virgo Collaboration)"]])
def test_et_al_of_the_source_stays(authors: Any) -> None:
    from tribos.archivon.engine import _citation_label

    assert _citation_label({"year": 1948, "doi": "10.1/x"}, authors) == "[Bo et al., 1948 | DOI:10.1/x]"


def test_zbmath_authors_are_read() -> None:
    from tribos.archivon.clients import ArchivonClients

    assert ArchivonClients._parse_zbmath_item({"zbl_id": "1", "title": {"title": "On sums"}, "contributors": {"authors": [{"name": "Smith, J."}]}})["authors"] == ["Smith, J."]


SICI = "10.1002/(sici)1097-0207(19990910)46:1<131::aid-nme726>3.0.co;2-j"


@pytest.mark.parametrize("text, ids", [
    (f"Explain {SICI.upper()}.", [SICI]), ("https://doi.org/" + SICI.replace("<", "%3C").replace(">", "%3E"), [SICI]), ('<a href="x">10.1016/j.x.2020</a>', ["10.1016/j.x.2020"]),
    ("A spring k = 1204.5678 N/m", []), ("the paper gives a mass of 1204.5678 kg", []), ("The density is 1204.5678 here", []), ("1706.03762", ["arXiv:1706.03762"]),
    ("Summarize 1706.03762", ["arXiv:1706.03762"]), ("Compare arXiv:1706.03762 with 1810.04805", ["arXiv:1706.03762", "arXiv:1810.04805"])])
def test_identifiers_are_read_whole_and_numbers_are_none(text: str, ids: list[str]) -> None:
    from tribos.archivon.identifiers import extract_literature_ids, strip_literature_ids

    assert extract_literature_ids(text) == ids
    assert ids or strip_literature_ids(text) == text
    assert "1810" not in strip_literature_ids(text)
