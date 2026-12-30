"""Exported files say what the screen says: numbers beside fractions, bars in tables, the results panel, long formulas,
and the numbers of a list with blank lines."""

from __future__ import annotations

import io
import json
import os
import re
from pathlib import Path

import docx
import pytest
from pypdf import PdfReader

from tests.test_feat_response_writer import FORCED
from tribos.axiom.engine import safe_parse_expr
from tribos.export import build_report_model, render_bundle, render_docx, render_markdown, render_notebook, render_pdf
from tribos.export import thesis as tx
from tribos.export.equation_renderer import _layout, replace_equations_in_html
from tribos.export.markdown_blocks import render_html
from tribos.export.math_text import latex_to_text, math_as_plain_text, normalize_math
from tribos.files import _png, build_files, markdown_tables


def pdf_text(data: bytes) -> str:
    return "\n".join(page.extract_text() for page in PdfReader(io.BytesIO(data)).pages)


def report(answer: str, question: str = "Q?", **artifacts):
    return build_report_model(question, {"content": answer, "execution_artifacts": artifacts})


def word_tables(data: bytes) -> list[list[list[str]]]:
    return [[[c.text for c in row.cells] for row in t.rows] for t in docx.Document(io.BytesIO(data)).tables]


# ---------------------------------------------------------------------------------------------- fractions as text
FRACTIONS = [
    (r"2\frac{1}{2}", "2 1/2", 2.5),
    (r"2\tfrac12", "2 1/2", 2.5),
    (r"2{\frac{1}{3}}", "2 1/3", 7 / 3),
    (r"-2\frac{1}{2}", "−2 1/2", -2.5),
    (r"2.5\frac{1}{2}", "2.5(1/2)", 1.25),
    (r"2\frac{4}{3}", "2(4/3)", 8 / 3),
    (r"2\frac{-1}{3}", "2(−1/3)", -2 / 3),
    (r"10^3\frac{1}{2}", "10³(1/2)", 500),
    (r"\frac{1}{2}\left(3+4\right)", "(1/2)(3 + 4)", 3.5),
    (r"\frac{1}{2}\bigl(3+4\bigr)", "(1/2)(3 + 4)", 3.5),
    (r"\frac{1}{2}\,(3+4)", "(1/2) (3 + 4)", 3.5),
    (r"\left(\frac{1}{2}\right)", "(1/2)", 0.5),
    (r"6/\frac{3}{2}", "6/(3/2)", 4),
    (r"6 \div \frac{3}{2}", "6 ÷ (3/2)", 4),
    (r"\frac{1}{2}\cdot 3", "1/2 · 3", 1.5),
]


@pytest.mark.parametrize(("tex", "text", "value"), FRACTIONS)
def test_a_fraction_written_as_text_keeps_its_value(tex, text, value):
    assert latex_to_text(tex) == text
    assert re.sub("<[^>]+>", "", latex_to_text(tex, markup=True)).replace("103", "10³") == text
    plain = re.sub(r"^(−?)(\d+) (\d+/\d+)$", r"\1(\2+\3)", text)  # a mixed number is a sum
    plain = re.sub(r"(?<=[\d)³])\s*\(", "*(", plain.replace("−", "-").replace("·", "*").replace("÷", "/")).replace("³", "**3")
    assert float(safe_parse_expr(plain)) == pytest.approx(value)


@pytest.mark.parametrize(("tex", "text"), [
    (r"2\frac{1}{3}\text{ m}", "2 1/3 m"),
    (r"2\frac{a}{b}", "2(a/b)"),
    (r"2\frac{1}{2}^2", "2(1/2)²"),
    (r"x\frac{-1}{3}", "x(−1/3)"),
    (r"x_1\frac{1}{2}", "x₁(1/2)"),
    (r"\pi\frac{r}{2}", "πr/2"),
    (r"\sin\frac{x}{2}", "sin(x/2)"),
    (r"\operatorname{erf}\frac{x}{2}", "erf(x/2)"),
    (r"5\,\mathrm{kg}\frac{m}{s}", "5 kg(m/s)"),
    (r"\frac{1}{2}\left|x\right|", "(1/2)|x|"),
    (r"\left|\frac{a}{b}\right|", "|a/b|"),
    (r"\left.\frac{df}{dx}\right|_{x=0}", "df/dx|ₓ₌₀"),
    (r"\frac{1}{2}\,\text{m}", "1/2 m"),
    (r"\frac{1}{2}mv^2", "(1/2)mv²"),
    (r"\sqrt{2}x", "√(2)x"),
    (r"\sqrt{2}+1", "√2 + 1"),
    (r"1{,}000", "1,000"),
    (r"x_\text{max}", "xₘₐₓ"),
])
def test_what_stands_beside_a_fraction_or_a_root_is_not_drawn_into_it(tex, text):
    assert latex_to_text(tex) == text


def test_a_mixed_number_reaches_every_file():
    answer = "The gap is $2\\frac{1}{2}$ mm.\n\n| Part | Length |\n|---|---|\n| Rod | $2\\frac{1}{3}$ m |"
    model = report(answer, "Why is the gap $2\\frac{1}{2}$ mm?")
    text = pdf_text(render_pdf(model))
    assert "The gap is 2 1/2 mm" in text and "2 1/3 m" in text and "Why is the gap 2 1/2 mm?" in text and "21/" not in text
    word = "\n".join(p.text for p in docx.Document(io.BytesIO(render_docx(model))).paragraphs)
    assert "Why is the gap 2 1/2 mm?" in word
    assert markdown_tables(answer)[0][1] == ["Rod", "2 1/3 m"]


# ------------------------------------------------------------------------------------------ bars inside a table
BARS = "| Quantity | Symbol | Value |\n|---|---|---|\n| Field | $|E|$ | 5.2 V/m |\n| Norm | $\\|x\\|$ | 3 |\n| Gain | $|H(j\\omega)|$ | 0.707 |"


def test_a_formula_with_bars_ends_no_cell():
    rows = normalize_math(BARS).splitlines()
    assert rows[2:] == [r"| Field | $\vert E\vert$ | 5.2 V/m |", r"| Norm | $\Vert x\Vert$ | 3 |",
                        r"| Gain | $\vert H(j\omega)\vert$ | 0.707 |"]
    assert markdown_tables(BARS)[0][1:] == [["Field", "|E|", "5.2 V/m"], ["Norm", "‖x‖", "3"], ["Gain", "|H(jω)|", "0.707"]]
    model = report(BARS)
    text = pdf_text(render_pdf(model))
    assert all(part in text for part in ("|E|", "5.2 V/m", "‖x‖", "0.707"))
    table = word_tables(render_docx(model))[-2]
    assert [row[2] for row in table] == ["Value", "5.2 V/m", "3", "0.707"]
    assert "<td>5.2 V/m</td>" in tx._render_chapter(BARS, "") and "<td>0.707</td>" in tx._render_chapter(BARS, "")


def test_prices_code_and_text_with_bars_stay_as_they_are():
    prices = "| A | B |\n|---|---|\n| $5 | $10 |\n|5$|10$|\n| $5 | $|x|$ |"
    assert normalize_math(prices).splitlines()[2:] == ["| $5 | $10 |", "|5$|10$|", r"| $5 | $\vert x\vert$ |"]
    code = "```\n| A | B |\n|---|---|\n| $|a|$ | 2 |\n```\n\nA line with $|x|$ | and a bar"
    assert normalize_math(code) == code
    matrix = "| A | B |\n|---|---|\n| $\\begin{matrix}1\\\\|2|\\end{matrix}$ | 3 |"
    assert r"1\\\vert2\vert" in normalize_math(matrix)  # the bar after a row break is a bar, not a norm


def test_a_card_of_the_answer_keeps_a_formula_with_bars():
    card = {"type": "table", "columns": ["Name", "Value"], "rows": [["$|E|$", "5.2"]]}
    model = report("```ui\n" + json.dumps(card) + "\n```")
    assert word_tables(render_docx(model))[-2][1][1] == "5.2" and "|E|" in pdf_text(render_pdf(model))


# -------------------------------------------------------------------------------------------- the results panel
@pytest.fixture(scope="module")
def panel() -> dict:
    from tribos.writer.facts import compute_ode_facts
    from tribos.writer.genui import build_answer_ui

    return build_answer_ui(compute_ode_facts(FORCED))


def test_every_document_holds_the_results_panel_the_answer_refers_to(panel):
    import zipfile

    model = report("The values are in the panel above.", FORCED, answer_ui=panel)
    text = pdf_text(render_pdf(model))
    assert text.index("Results at a glance") < text.index("0.1194745") < text.index("The values are in the panel above.")
    word = docx.Document(io.BytesIO(render_docx(model)))
    assert any("0.1194745" in cell for table in word_tables(render_docx(model)) for row in table for cell in row)
    described = [d for d in word.element.xpath("//wp:docPr/@descr")]
    assert any(r"\underbrace" in d and "391" in d for d in described)  # the exact solution
    assert sum("$" not in d for d in described) >= 3  # the panel's three charts
    markdown, notebook = render_markdown(model).decode(), json.loads(render_notebook(model))
    source = "".join("".join(c["source"]) for c in notebook["cells"])
    for document in (markdown, source):
        assert "0.1194745" in document and r"\underbrace{e^{- \frac{3 t}{4}}" in document and "Passed: " in document
    assert sum(len(c.get("attachments") or {}) for c in notebook["cells"]) == 3
    with zipfile.ZipFile(io.BytesIO(render_bundle(model))) as bundle:
        assert b"0.1194745" in bundle.read("report.md") and b"0.1194745" in bundle.read("answer.md")


def test_the_formula_of_the_panel_is_drawn_with_its_braces(panel):
    from tribos.export.equation_renderer import _clean_latex

    latex = next(b["latex"] for b in panel["blocks"] if b["type"] == "equation")
    texts = [t for _, _, t in _layout(_clean_latex(latex)).texts]
    assert any("transient" in t for t in texts) and not any("underbrace" in t for t in texts)


def test_a_csv_and_an_excel_file_take_the_tables_of_the_panel(panel):
    from openpyxl import load_workbook

    files, notes = build_files(FORCED, "See the panel above.", ["csv", "xlsx"], artifacts={"answer_ui": panel})
    assert not notes
    first = files[0][2].decode("utf-8-sig").splitlines()
    assert first[0] == "t (s),exact x (m),RK4 (m),|error| (m)" and first[2].startswith("0.5,0.1194745,")
    book = load_workbook(io.BytesIO(files[-1][2]))
    values = [[c.value for c in row] for sheet in book for row in sheet.iter_rows()]
    assert 0.1194745 in [v for row in values for v in row]
    assert ["damping ratio", "3/20", 0.15, None, None] in values  # a value and its unit stand in two cells


def test_the_panel_is_named_as_not_checked_and_an_odd_part_is_said():
    ui = {"title": "Results", "blocks": [{"type": "stats", "items": [{"label": "a*b_1", "value": "[1, 2]"}]}, {"type": "table", "title": "T"}]}
    stored = {"run_id": "r", "query": "Q?", "tool_calls": []}
    model = build_report_model("Q?", {"content": "A", "execution_artifacts": {"answer_ui": ui}}, stored_manifest=stored)
    assert "results panel" in model.not_checked and "not compared with the stored run" in model.results_markdown
    assert "T: this part of the panel could not be read" in model.results_markdown
    assert "a*b_1" in pdf_text(render_pdf(model)) and "[1, 2]" in pdf_text(render_pdf(model))
    for odd in (None, [], {"blocks": None}, {"blocks": ["x", {"type": 3}]}):
        assert build_report_model("Q?", {"content": "A", "execution_artifacts": {"answer_ui": odd}}).results_markdown == ""


def test_a_chart_keeps_its_log_axes_and_its_dashed_line(monkeypatch):
    from matplotlib.figure import Figure

    drawn = []
    monkeypatch.setattr(Figure, "savefig", lambda self, *_a, **_k: drawn.append(self))
    _png({"x": {"label": "h", "scale": "log"}, "y": {"label": "e", "scale": "log"}, "marks": [[0.1, 0.01, "here"]],
          "series": [{"name": "a", "points": [[0.1, 0.01], [0.2, 0.04], [0, 1]]}, {"name": "b", "points": [[0.1, 1], [0.2, 2]], "style": "dashed"}]})
    ax = drawn[0].axes[0]
    assert ax.get_xscale() == ax.get_yscale() == "log"
    assert [line.get_linestyle() for line in ax.lines[:2]] == ["-", "--"] and len(ax.lines[0].get_xdata()) == 2
    assert [t.get_text() for t in ax.texts] == ["here"]
    _png({"x": {"label": "x"}, "y": {}, "series": [{"points": [[-1, 0], [1, 2]]}]})
    assert drawn[1].axes[0].get_xscale() == "linear"
    with pytest.raises(ValueError, match="no series"):
        _png({"series": []})


# -------------------------------------------------------------------------------------- lists with blank lines
LISTS = r"""4. **Step one**

   A detail.

   $$F = ma$$

   then more.

5. $$E = mc^2$$

6. Third

   - inner a

   - inner b

- bullet one

- bullet two
"""


def test_a_list_with_blank_lines_keeps_its_numbers_and_bullets():
    text = re.sub(r"[ \t]+", " ", pdf_text(render_pdf(report(LISTS))))
    for part in ("4. Step one", "5. ", "6. Third", "• inner a", "• inner b", "• bullet one", "• bullet two", "then more."):
        assert part in text, part
    campaign = {"title": "T", "goal": "g", "thesis": {"title": "T", "chapters": [{"title": "1 Intro", "markdown": LISTS}]}}
    thesis = re.sub(r"[ \t]+", " ", pdf_text(tx._fpdf_pdf(campaign, "")))
    assert all(part in thesis for part in ("4. Step one", "5. ", "6. Third", "• inner a", "• bullet two"))


def test_the_paragraphs_of_an_item_stand_in_it_with_breaks_between():
    assert render_html("1. a\n\n   b\n\n2. c") == "<ol>\n<li>a<br>b</li>\n<li>c</li>\n</ol>\n"
    assert render_html("1. a\n2. b") == "<ol>\n<li>a</li>\n<li>b</li>\n</ol>\n"
    markup = replace_equations_in_html(render_html(LISTS))
    assert re.search(r"</p><dd[^>]*>then more\.</dd></li>", markup)  # the text after a formula keeps the item's indent
    assert "<p>one</p>" in render_html("one\n\n- two")


def test_a_table_under_a_bold_line_is_not_bold():
    pdf = PdfReader(io.BytesIO(render_pdf(report("**Title**\n\n| A | B |\n|---|---|\n| onecell | 2 |"))))
    fonts = []
    pdf.pages[0].extract_text(visitor_text=lambda t, _cm, _tm, font, _s: fonts.append(str(font["/BaseFont"])) if "onecell" in t and font else None)
    assert fonts and not any("Bold" in f for f in fonts)


# ------------------------------------------------------------------------------- the thesis on a printed page
LONG = (r"$$f(x)=a_0+\sum_{n=1}^{\infty}\left(a_n\cos\frac{n\pi x}{L}+b_n\sin\frac{n\pi x}{L}\right)+\int_{-\infty}^{\infty}"
        r"\hat f(\xi)e^{2\pi i\xi x}d\xi+\frac{1}{\sqrt{2\pi\sigma^2}}\exp\left(-\frac{(x-\mu)^2}{2\sigma^2}\right)+\text{LASTTERM}$$")
WIDE = ("| " + " | ".join(f"coefficient_number_{i}" for i in range(12)) + " | LASTCOL |\n|" + "---|" * 13
        + "\n| " + " | ".join("0.123456789" for _ in range(12)) + " | 4711 |")
VERY_LONG = "$$" + "+".join(rf"\frac{{x_{{{i}}}}}{{y_{{{i}}}}}" for i in range(60)) + r"+\text{VERYLAST}$$"
CAMPAIGN = {"title": "T", "goal": "g", "campaign_id": "r1", "created_at": 1.7e9,
            "thesis": {"title": "T", "chapters": [{"title": "1 Intro", "key": "intro", "markdown": "\n\n".join([LONG, WIDE, VERY_LONG])}]}}


def test_the_thesis_page_cuts_nothing_and_fits_what_is_too_wide():
    page = tx.thesis_html(CAMPAIGN, "")
    printed = page.split("@media screen")[0]
    assert not re.search(r"\.(?:katex-display|table) \{[^}]*overflow", printed)
    # Formulas and tables are fitted once the fonts are there, and before the page counts as ready to print.
    assert page.index("document.fonts.ready") < page.index("tribosFit(document)") < page.index("window.__mathDone = true")
    classes = set(re.findall(r'"\.(katex-[a-z]+)"|\.(katex-[a-z]+)"', tx.FIT_JS))
    names = {name for pair in classes for name in pair if name}
    assert {"katex-base", "katex-tag"} <= names
    script = (tx.ASSETS / "katex.min.js").read_text(encoding="utf-8")
    assert all(name in script for name in names)  # the names of this KaTeX release


def _browser(chromium):
    """The browser the export would use, or another Chromium that Playwright has on this computer; None without one."""
    from playwright.sync_api import Error

    try:
        return tx_launch(chromium)
    except Error:
        root = Path(os.environ.get("LOCALAPPDATA") or Path.home() / ".cache") / "ms-playwright"
        for path in sorted(root.glob("chromium_headless_shell-*/*/*headless-shell*"), reverse=True):
            if path.suffix in ("", ".exe"):
                return chromium.launch(executable_path=str(path))
    return None


tx_launch = tx._launch_browser


def test_the_printed_thesis_shows_the_last_term_and_the_last_column(monkeypatch):
    playwright = pytest.importorskip("playwright.sync_api")
    with playwright.sync_playwright() as p:
        browser = _browser(p.chromium)
        if browser is None:
            pytest.skip("no Chromium here")
        browser.close()
    monkeypatch.setattr(tx, "_launch_browser", _browser)
    text = re.sub(r"\s", "", pdf_text(tx._chromium_pdf(tx.thesis_html(CAMPAIGN, ""), "T")))
    assert all(part in text for part in ("LASTTERM", "VERYLAST", "LASTCOL", "4711"))


def test_a_title_keeps_a_formula_in_words():
    assert math_as_plain_text(r"What is $x_\text{max}$ of $\frac{1}{2}\left(a+b\right)$?") == "What is xₘₐₓ of (1/2)(a + b)?"
