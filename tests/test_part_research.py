"""Research projects, uploads and exports: what a user meets when a project stops, a file is unusual or an answer has formulas."""

from __future__ import annotations

import asyncio
import base64
import io
import json
import time
from typing import Any

import pytest

from tribos.agentic import campaign as cmod
from tribos.agentic import jobs as jobs_mod

GOAL = "Investigate sums. (1) Compute S(N) = sum of k^2 for N = 10. (2) Compute S(N) for N = 100."


# --------------------------------------------------------------------------------------------- research projects
class _Model:
    """Plans one test whose code run never ends, or fails with `plan_error`."""

    def __init__(self, plan_error: Exception | None = None) -> None:
        self.plan_error = plan_error
        self.testing = asyncio.Event()

    async def text(self, system: str, user: Any, **kw: Any) -> str:
        self.testing.set()
        await asyncio.sleep(3600)
        return ""

    async def json(self, system: str, user: str, **kw: Any) -> Any:
        if self.plan_error is not None:
            raise self.plan_error
        return {"summary": "Compute.", "deliverables": [{"id": "D1", "title": "S(10)", "acceptance": "exact", "tier": "computed"}],
                "hypotheses": [], "tests": [{"id": "T1", "title": "Sums", "kind": "compute", "objective": "compute S(N)",
                                             "serves": ["D1"], "cost": "s", "tier": "computed"}]}


async def _review(request, *, user_id, event_callback, run_control, api_key=None):
    return {"response": "The formula is classical.", "thread_id": "t", "task_status": {"task_status": "completed"}, "citations": {}}


def _manager(tmp_path, model: _Model) -> cmod.CampaignManager:
    jm = jobs_mod.JobManager(jobs_mod.JobStore(str(tmp_path / "jobs")), runner=_review, workers=1)
    m = cmod.CampaignManager(cmod.CampaignStore(str(tmp_path / "campaigns")), jobs=jm)
    m.research_model = lambda c: model
    return m


def test_a_stopped_research_loop_stays_stopped(tmp_path):
    """Stop pressed during a test: the loop's last save wrote "running" over the stored "cancelled", so the project read
    "The server stopped while the project was running" and started again by itself at the next launch."""

    async def go():
        model = _Model()
        m = _manager(tmp_path, model)
        c = await m.submit("alice", GOAL, mode="loop")
        await asyncio.wait_for(model.testing.wait(), 60)
        out = await m.cancel(c["campaign_id"], "alice")
        later = _manager(tmp_path, model)
        return out, later.autostart()

    out, resumed = asyncio.run(go())
    assert (out["status"], out["error"]) == ("cancelled", "cancelled by the user")
    assert not any(s["status"] == "running" for s in out["stages"])
    assert resumed == []


def test_an_outage_while_planning_pauses_the_project_instead_of_inventing_a_plan(tmp_path):
    """The model service was unreachable for the plan: a plan made from the goal's words alone was kept for good."""

    async def go():
        m = _manager(tmp_path, _Model(plan_error=RuntimeError("APIConnectionError: Connection error.")))
        c = await m.submit("alice", GOAL, mode="loop")
        end = time.monotonic() + 60
        while m.store.get(c["campaign_id"])["status"] in cmod.RUNNING and time.monotonic() < end:
            await asyncio.sleep(0.05)
        return m.store.get(c["campaign_id"])

    c = asyncio.run(go())
    assert c["status"] == "failed" and "unreachable" in c["error"] and "Resume" in c["error"]
    assert c["charter"] is None and c["review"]["status"] == "succeeded"


# ---------------------------------------------------------------------------------------------------- uploads
SEMICOLONS = "Zeit;Kraft\n0,0;1.234,5\n0,5;2.345,75\n1,0;3.456,0\n"


@pytest.fixture
def store(tmp_path, monkeypatch):
    from tribos.datasets.store import DatasetStore

    monkeypatch.setenv("TRIBOS_UPLOAD_ROOT", str(tmp_path / "uploads"))
    return DatasetStore(tmp_path / "uploads")


def _upload(store, data: str | bytes, name: str = "log.csv"):
    from tribos.datasets.models import DatasetProvenanceIn

    raw = data if isinstance(data, bytes) else data.encode("utf-8")
    record = asyncio.run(store.create_from_stream("alice", [raw], name, DatasetProvenanceIn(source_kind="own_experiment")))
    return record, store._dataset_dir("alice", record.id)


def _columns(store, data: str | bytes, name: str = "log.csv") -> dict[str, list[Any]]:
    """The uploaded table as the solvers and the sandbox read it."""
    from tribos.dynamis.fitting import load_measurements

    _, folder = _upload(store, data, name)
    return load_measurements(str(folder / f"original.{name.rpartition('.')[2]}")).to_dict(orient="list")


def test_a_european_csv_is_read_with_its_columns_and_decimal_commas(store):
    record, folder = _upload(store, SEMICOLONS)
    assert record.validation.columns == ["Zeit", "Kraft"] and record.validation.n_rows == 3
    assert "semicolons" in record.validation.warnings[0] and "decimal commas" in record.validation.warnings[0]
    assert (folder / "uploaded.csv").read_text(encoding="utf-8") == SEMICOLONS  # the file as uploaded is kept
    assert _columns(store, SEMICOLONS) == {"Zeit": [0.0, 0.5, 1.0], "Kraft": [1234.5, 2345.75, 3456.0]}


@pytest.mark.parametrize("data, expected", [
    ("T (°C);p\n1,5;2\n2,5;3\n".encode("cp1252"), {"T (°C)": [1.5, 2.5], "p": [2, 3]}),
    ("t\tx\n0\t1\n1\t2\n".encode("utf-16"), {"t": [0, 1], "x": [1, 2]}),
    ("sep=;\nt;x\n0,1;1\n1,1;2\n", {"t": [0.1, 1.1], "x": [1, 2]}),
    ("Logger 3\nDate: 2026-01-02, 10:00\n\nt,x,y\n0,1,2\n1,2,3\n2,3,4\n", {"t": [0, 1, 2], "x": [1, 2, 3], "y": [2, 3, 4]}),
    ("time,voltage\ns,V\n0,1.5\n1,2.5\n", {"time (s)": [0, 1], "voltage (V)": [1.5, 2.5]}),
    ("0,1.5\n1,2.5\n2,3.5\n", {"column_1": [0, 1, 2], "column_2": [1.5, 2.5, 3.5]}),
    ("a,b\n1,2,\n3,4,\n", {"a": [1, 3], "b": [2, 4]}),
    ("# t,x\n0,1\n1,2\n", {"t": [0, 1], "x": [1, 2]}),
    ('N,cost\n1,"1,234"\n2,"2,345.5"\n', {"N": [1, 2], "cost": [1234.0, 2345.5]}),
], ids=["windows-1252", "utf-16", "sep line", "remarks", "unit row", "no header", "trailing comma", "comment header", "thousands"])
def test_tables_as_instruments_write_them_keep_every_value(store, data, expected):
    assert _columns(store, data) == expected


@pytest.mark.parametrize("data", ["t,x\n0,1\n1,2.5\n", ",a,b\n0,1,2\n1,3,4\n", "material,E_GPa\nsteel,200\naluminium,69\n",
                                  "x,y\nn/a,n/a\n1,2\n2,3\n", 'a,b\n"x\ny",1\nz,2\n', "1990,2000,2010\n1,2,3\n4,5,6\n",
                                  "name,city;state\nbob,x;y\nann,z;w\n", "x\n1\n2\n"])
def test_a_plain_table_is_stored_byte_for_byte(store, data):
    record, folder = _upload(store, data)
    assert (folder / "original.csv").read_bytes() == data.encode() and not (folder / "uploaded.csv").exists()
    assert not any("read as follows" in w for w in record.validation.warnings)


def test_a_table_whose_columns_cannot_be_told_apart_is_refused_with_the_reason(store):
    from tribos.datasets.store import DatasetStoreError

    with pytest.raises(DatasetStoreError) as err:
        _upload(store, "t,x\n0,5,1,5\n1,5,2,5\n")
    assert err.value.status_code == 422 and "semicolons" in err.value.detail


def test_a_log_with_a_time_column_a_gap_and_remarks_is_accepted(store):
    record, _ = _upload(store, "time,temp,note\n0,20.5,start\n1,,\n2,21.5,end\n")
    assert record.validation.n_rows == 3 and any("empty cell" in w for w in record.validation.warnings)


def test_a_workbook_says_which_sheet_is_read_and_what_stood_above_its_header(store):
    from openpyxl import Workbook

    book = Workbook()
    for row in (["Test report", None, None], [None, None, None], ["t", "x", "y"], [0, 1, 2]):
        book.active.append(row)
    book.create_sheet("Run 2").append(["t", "x"])
    buf = io.BytesIO()
    book.save(buf)
    validation = _upload(store, buf.getvalue(), "log.xlsx")[0].validation
    warnings = " ".join(validation.warnings)
    assert "2 sheets" in warnings and "'Sheet'" in warnings and "above the header" in warnings
    assert validation.columns == ["t", "x", "y"] and validation.n_rows == 1


# ---------------------------------------------------------------------------------------------------- exports
def _report(answer: str, artifacts: dict[str, Any] | None = None, question: str = "What is the period?"):
    from tribos.export import build_report_model

    return build_report_model(question, {"content": answer, "execution_artifacts": artifacts or {}})


def _pdf(report) -> tuple[str, int]:
    """(text, number of different pictures) of the PDF."""
    from pypdf import PdfReader

    from tribos.export import render_pdf

    pages = PdfReader(io.BytesIO(render_pdf(report))).pages
    return "\n".join(p.extract_text() for p in pages), len({i.data for p in pages for i in p.images})


@pytest.mark.parametrize("cell", ["**K** gain", "`x` value", "$x$ (m)", "$x$, $y$", "*a* b", "~~a~~ b", "[a](https://x.org) b"])
def test_a_table_cell_with_mixed_text_does_not_end_the_pdf_export(cell):
    text, _ = _pdf(_report(f"| name | value |\n|--|--|\n| {cell} | 7.25 |"))
    assert "7.25" in text and "$" not in text.split("Sources")[0]


def test_formulas_in_text_and_tables_of_the_pdf_are_text_in_their_place():
    text, _ = _pdf(_report(r"The period is $T = 2\pi\sqrt{L/g} \approx 2.457\ \text{s}$ here."
                           "\n\n| q | v |\n|--|--|\n| $\\omega_0$ | 3.16 |"))
    line = next(row for row in text.splitlines() if "The period" in row)
    assert "≈ 2.457 s here." in line and "√(" in line
    assert "ω₀" in text or "ω0" in text


@pytest.mark.parametrize("formula", ["$$\nf(x)\n= a\n- b\n+ c\n$$", "\\[\nf(x) = a\n- b\n\\]", "\\begin{aligned}\nx &= 1 \\\\\n- y\n\\end{aligned}",
                                     "- Energy: $$E = mc^2$$\n- next", "**$$E = mc^2$$**"])
def test_a_display_formula_never_ends_the_pdf_export_or_shows_as_source(formula):
    text, pictures = _pdf(_report(f"Before.\n\n{formula}\n\nAfter."))
    assert "After." in text and "\\" not in text and "$" not in text
    assert "**" in formula or pictures > _pdf(_report("Before.\n\nAfter."))[1]


def test_code_in_the_pdf_keeps_its_dollar_signs():
    text, _ = _pdf(_report('```python\nplt.xlabel("$x$ [m]")\n```'))
    assert 'plt.xlabel("$x$ [m]")' in text


def test_systems_cases_and_matrices_are_drawn_as_rows():
    from PIL import Image

    from tribos.export.equation_renderer import render_latex_to_png

    def size(tex: str) -> tuple[int, int]:
        return Image.open(io.BytesIO(render_latex_to_png(tex))).size

    one = size("$$x = v$$")
    for tex in (r"$$\begin{aligned} x &= v \\ y &= w \\ z &= u \end{aligned}$$", r"$$\begin{bmatrix} 1 \\ 2 \\ 3 \end{bmatrix}$$",
                r"$$f = \begin{cases} 1 & x > 0 \\ 0 & x = 0 \\ -1 & x < 0 \end{cases}$$"):
        width, height = size(tex)
        assert height > 2.2 * one[1] and width < 400, tex


@pytest.mark.parametrize("tex, text", [
    (r"\frac{1}{2}mv^2", "(1/2)mv²"), (r"E = \tfrac12 m", "E = (1/2)m"), (r"\frac{a+b}{c d}", "(a + b)/(cd)"), (r"e^{-\omega_n t}", "e^(−ωₙt)"),
    (r"\frac{dN}{dt} = -\lambda N", "dN/dt = −λN"), (r"1.2\times10^{-3}\ \mathrm{m\,s^{-1}}", "1.2 × 10⁻³ m s⁻¹"),
    (r"\omega_d t", "ω_d t"), (r"a/\frac{b}{c}", "a/(b/c)"), (r"\begin{matrix} a \end{matrix}", None), (r"\frac{a}{b", None)])
def test_a_formula_as_text_keeps_its_meaning(tex, text):
    from tribos.export.math_text import latex_to_text

    assert latex_to_text(tex) == text


def test_answer_cards_and_the_runs_figures_are_in_every_export():
    from tribos.export import render_docx, render_markdown, render_notebook

    png = base64.b64encode(_picture()).decode()
    answer = ('Values:\n\n```ui\n{"type":"stats","title":"Result","items":[{"label":"Period","value":"2.457","unit":"s"}]}\n```\n\n'
              '```ui\n{"type":"chart","title":"Decay","x":{"label":"t"},"y":{"label":"N"},"series":[{"name":"N","points":[[0,1],[1,0.5]]}]}\n```\n')
    report = _report(answer, {"plot": {"source": "simulation", "figures": [{"name": "time_course.png", "png_base64": png, "axes": []}]}})
    text, pictures = _pdf(report)
    assert "2.457 s" in text and '"type"' not in text and "Decay" in text and "time course" in text
    assert pictures == _pdf(_report("Values:"))[1] + 2
    import docx

    assert len(docx.Document(io.BytesIO(render_docx(report))).inline_shapes) == 2
    note = json.loads(render_notebook(report))["cells"][2]
    assert set(note["attachments"]) == {"figure-1.png", "figure-2.png"} and "(attachment:figure-1.png)" in "".join(note["source"])
    assert "](figure-" not in render_markdown(report).decode("utf-8")


def _picture() -> bytes:
    from PIL import Image

    buf = io.BytesIO()
    Image.new("RGB", (400, 300), "navy").save(buf, format="PNG")
    return buf.getvalue()


def test_a_second_numbered_list_in_word_starts_at_one_again():
    import docx

    from tribos.export import render_docx

    doc = docx.Document(io.BytesIO(render_docx(_report("1. a\n2. b\n\nText.\n\n1. c\n2. d\n\nText.\n\n5. e"))))
    ids = {p.text: p._p.pPr.numPr.numId.val for p in doc.paragraphs if p.style.name == "List Number"}
    assert ids["a"] == ids["b"] != ids["c"] == ids["d"]
    num = next(n for n in doc.part.numbering_part.element.num_lst if n.numId == ids["e"])
    assert num.lvlOverride_lst[0].startOverride.val == 5


def test_a_wide_formula_keeps_its_shape_in_word():
    import docx
    from PIL import Image

    from tribos.export import render_docx

    wide = "$$" + " + ".join(f"a_{{{i}}} x^{{{i}}}" for i in range(60)) + "$$"
    shape = docx.Document(io.BytesIO(render_docx(_report(wide)))).inline_shapes[0]
    from tribos.export.equation_renderer import render_latex_to_png

    px, py = Image.open(io.BytesIO(render_latex_to_png(wide))).size
    assert shape.width / shape.height == pytest.approx(px / py, rel=0.03) and shape.width.inches < 6.5


def test_numbers_of_an_answers_table_are_not_changed_in_excel():
    from openpyxl import load_workbook

    from tribos.files import build_files

    answer = "| $\\omega_0$ | n |\n|--|--|\n| 1,2 | 1,234.5 |\n| 0,5 | −3 |\n| a\\|b | =1+1 |\n"
    files, notes = build_files("Q", answer, ["xlsx"])
    rows = [[c.value for c in row] for row in load_workbook(io.BytesIO(files[0][2])).active]
    assert notes == [] and rows == [["ω₀", "n"], ["1,2", 1234.5], ["0,5", -3], ["a|b", "=1+1"]]


def _scanned_paper(path, pages: int):
    from fpdf import FPDF

    pdf = FPDF()
    for _ in range(pages):
        pdf.add_page()
        pdf.image(io.BytesIO(_picture()), w=100)
    pdf.output(str(path))
    return path


def test_every_page_of_a_scanned_paper_is_read(tmp_path, monkeypatch):
    """The page picture was handed over together with its text layer, so OCR failed on every scanned paper."""
    from types import SimpleNamespace

    from tribos.papers import extract, extract_paper
    from tribos.vision import ocr

    monkeypatch.setattr(ocr, "available", lambda: True)
    monkeypatch.setattr(ocr, "read", lambda image: SimpleNamespace(markdown="", lines=[SimpleNamespace(text=f"k = {image.ndim} N/m")]))
    path = _scanned_paper(tmp_path / "scan.pdf", 6)
    paper = extract_paper(path)
    assert [p["page"] for p in paper["parameters"]] == [1, 2, 3, 4, 5, 6] and paper["parameters"][0]["value"] == 3
    assert paper["notes"] == ["6 page(s) were read with OCR; check their values against the PDF."]
    monkeypatch.setattr(extract, "OCR_SECONDS", -1.0)
    paper = extract_paper(path)
    assert [p["ocr"] for p in paper["pages"]] == [True] + [False] * 5
    assert paper["notes"][0].startswith("1 page(s)") and "5 page(s)" in paper["notes"][1] and "2, 3, 4, 5, 6" in paper["notes"][1]


def test_values_and_formulas_of_a_scanned_page_are_found(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from tribos.papers import extract_paper
    from tribos.vision import ocr

    lines = ["Damped beam", r"$\mathrm { k } = 2 0 0 ~ \mathrm { N / m }$", r"$E = 2 . 1 \times 1 0 ^ { 1 1 } \mathrm { P a }$",
             r"$\frac { d x } { d t } = - \frac { k } { c } x \quad ( 3 )$", r"We obtain $\mathrm { T } = 0 . 5 4 4$ s"]
    page = SimpleNamespace(markdown="## " + " ".join(lines), lines=[SimpleNamespace(text=line) for line in lines])
    monkeypatch.setattr(ocr, "available", lambda: True)
    monkeypatch.setattr(ocr, "read", lambda image: page)
    paper = extract_paper(_scanned_paper(tmp_path / "scan.pdf", 1))
    assert paper["title"] == "Damped beam"
    assert [(p["name"], p["value"], p["unit"]) for p in paper["parameters"]] == [("k", 200.0, "N/m"), ("E", 2.1e11, "Pa")]
    assert [(c["name"], c["value"], c["unit"]) for c in paper["claims"]] == [("T", 0.544, "s")]
    ode = paper["odes"][0]
    assert (ode["state"], ode["number"], ode["sympy"]) == ("x", "3", "-k*x/c")
