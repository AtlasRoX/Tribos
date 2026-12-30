"""Exported files show formulas, quantities and prices as the screen does; no letter is lost without a word; a table of
any shape reaches the PDF; the notebook keeps what a call assumed of its symbols."""

from __future__ import annotations

import io
import json
import re
import subprocess
import sys

import docx
import pytest
from pypdf import PdfReader

from tribos.export import build_report_model, render_docx, render_markdown, render_notebook, render_pdf
from tribos.export import markdown_blocks as mb
from tribos.export import thesis as tx
from tribos.export.equation_renderer import _clean_latex, _layout, render_latex_to_png, replace_equations_in_html
from tribos.export.latex_commands import expand
from tribos.export.math_text import escape_prices, formula_as_text, latex_to_text, math_as_plain_text, normalize_math, split_math


def pdf_text(data: bytes) -> str:
    return "\n".join(page.extract_text() for page in PdfReader(io.BytesIO(data)).pages)


def report(answer: str, question: str = "Q?", **message):
    return build_report_model(question, {"content": answer, **message})


# --------------------------------------------------------------------- commands of LaTeX packages, in plain LaTeX
QUANTITIES = [
    (r"\SI{5}{\meter}", "5 m"),
    (r"\SI[per-mode=symbol]{1.5e-3}{\kilo\gram\per\metre\cubed}", "1.5 × 10⁻³ kg/m³"),
    (r"\qty{9.81}{m/s^2}", "9.81 m/s²"),
    (r"\qty{8.314}{\joule\per\mole\per\kelvin}", "8.314 J/(mol K)"),
    (r"\si{\newton\metre\per\radian}", "N m/rad"),
    (r"\unit{\per\second}", "s⁻¹"),
    (r"\SI{3}{\square\metre}", "3 m²"),
    (r"\SI{3}{\metre\tothe{4}}", "3 m⁴"),
    (r"\SI{10}{m\per s}", "10 m/s"),
    (r"\SI{25}{\degreeCelsius}", "25 °C"),
    (r"25\,\degreeCelsius", "25 °C"),
    (r"\SI{45}{\degree}", "45°"),
    (r"90^\degree", "90°"),
    (r"\SI{5}{\percent}", "5 %"),
    (r"\SI{5 +- 0.1}{\milli\volt}", "(5 ± 0.1) mV"),
    (r"\num{6.022e23}", "6.022 × 10²³"),
    (r"\ang{12;30;5}", "12°30′5′′"),
    (r"\SIrange{1}{5}{\kilo\ohm}", "1 kΩ to 5 kΩ"),
    (r"5\,\kilo\metre\per\second", "5 km/s"),
    (r"\qty(a+b)", "(a + b)"),
    (r"\abs{x}+\norm{v}_2", "|x| + ‖v‖₂"),
    (r"\bra{\psi}\hat{H}\ket{\psi}", "⟨ψ|Ĥ|ψ⟩"),
    (r"\braket{a|b}", "⟨a|b⟩"),
    (r"\ce{2H2 + O2 -> 2H2O}", "2 H₂ + O₂ → 2 H₂O"),
    (r"\ce{SO4^2-}", "SO₄²⁻"),
    (r"\ce{Fe^{3+} + SCN- <=> [Fe(SCN)]^2+}", "Fe³⁺ + SCN⁻ ⇌ [Fe(SCN)]²⁺"),
    (r"\ce{Ag+ + Cl- -> AgCl v}", "Ag⁺ + Cl⁻ → AgCl↓"),
    (r"\ce{CaCO3 ->[\Delta] CaO + CO2 ^}", "CaCO₃ →(Δ) CaO + CO₂↑"),
    (r"\ce{CuSO4.5H2O}", "CuSO₄ · 5 H₂O"),
    (r"\ce{Na+(aq)}", "Na⁺(aq)"),
    (r"\ce{CH3-CH2-OH}", "CH₃–CH₂–OH"),
    (r"\ce{^{227}_{90}Th+}", "²²⁷₉₀Th⁺"),
    (r"\pu{5 kJ/mol}", "5 kJ/mol"),
    (r"\SI{3}{m s^-2}", "3 m s⁻²"),
    (r"\pu{1.2e3 kJ mol-1}", "1.2 × 10³ kJ mol⁻¹"),
]


@pytest.mark.parametrize(("tex", "text"), QUANTITIES)
def test_a_quantity_or_a_chemical_formula_is_read_and_drawn(tex, text):
    from tribos.export.equation_renderer import _font, _mathtext

    assert latex_to_text(tex) == text
    _mathtext().parse(f"${_clean_latex(tex)}$", dpi=72, prop=_font())  # drawn as mathematics, not as raw text


def test_quantities_written_in_text_are_formulas_and_other_text_stays():
    assert normalize_math(r"A mass of \SI{5}{\kilo\gram} of \ce{H2O}.") == r"A mass of $5\,\mathrm{kg}$ of $\mathrm{H_{2}O}$."
    for same in (r"`\SI{5}{\meter}`", r"C:\new\si.txt and \foo{a}", r"$\bar{x} + \sin x$", "```\n\\SI{5}{\\meter}\n```", r"\SI{5}"):
        assert normalize_math(same) == same
    assert expand(r"a \\\SI{5}{\meter}") == r"a \\5\,\mathrm{m}"  # after a row break
    assert expand(r"\bar{x}\second") == r"\bar{x}\mathrm{s}"
    table = normalize_math("| A | B |\n|---|---|\n| $\\abs{x}$ | \\SI{5}{\\meter} |")
    assert table.splitlines()[2] == r"| $\vert x\vert $ | $5\,\mathrm{m}$ |"


# ------------------------------------------------------------------------------------------------ formulas as text
@pytest.mark.parametrize(("tex", "text"), [
    (r"L_\text{eff}", "L_eff"),
    (r"x_\mathrm{in}^2", "xᵢₙ²"),
    (r"\psi^*\psi", "ψ*ψ"),
    (r"a*b", "a·b"),
    (r"P=12,500\,\text{N}", "P = 12,500 N"),
    (r"\frac{1,234,567.8}{x_1,200}", "1,234,567.8/(x₁, 200)"),
    (r"n=1,10,100", "n = 1, 10, 100"),
    (r"x\in[1,100]", "x ∈ [1, 100]"),
    (r"\mathbb{E}[X]", "𝔼[X]"),
    (r"\sin{x}", "sin x"),
    (r"\sin{(x)}", "sin(x)"),
    (r"x\operatorname{sgn}(x)", "x sgn(x)"),
    (r"\underbrace{a+b}_{\text{sum}}c", "(a + b) [sum]c"),
    (r"\xrightarrow[b]{a}", "→(a, b)"),
    (r"\underset{x}{\min} f", "minₓ f"),
    (r"a \not= b", "a ≠ b"),
    (r"\frac{\cancel{a}b}{\cancel{a}}", "ab/a"),
    (r"\begin{pmatrix}1&2\\3&4\end{pmatrix}^{-1}", "(1, 2; 3, 4)⁻¹"),
    (r"\begin{cases}1, & x>0\\0 & x<0\end{cases}", "{1, x > 0; 0, x < 0"),
])
def test_a_formula_as_text_loses_nothing(tex, text):
    assert formula_as_text(tex) == text


FORMULAS = [r"\mathbb{E}[X]=\mu", r"\begin{aligned} a &= \underbrace{b+c}_{\text{sum}} \\ &= \cancel{d} + \SI{5}{\meter} \end{aligned}",
            r"\frac{\underbrace{a}_{n}}{\cancel{b}}", r"\xleftarrow{k}", r"\begin{aligned} a &= \nosuch{b} \\ c &= 1 \end{aligned}",
            r"\frac{\begin{pmatrix}1\\2\end{pmatrix}}{2}", r"\overbrace{a}^{b}", r"\lvert x\rvert", r"\text{热}\,\frac{a}{b}"]


def test_no_command_is_left_in_the_text_or_in_the_picture_of_a_formula(monkeypatch):
    from matplotlib.figure import Figure

    drawn: list[str] = []
    monkeypatch.setattr(Figure, "text", lambda self, _x, _y, text, **_k: drawn.append(text))
    monkeypatch.setattr(Figure, "savefig", lambda self, out, **_k: out.write(b"png"))
    render_latex_to_png.__globals__["_render"].cache_clear()
    for tex in FORMULAS:
        assert "\\" not in formula_as_text(tex)
        render_latex_to_png(f"$${tex}$$")
    render_latex_to_png.__globals__["_render"].cache_clear()
    text = " ".join(drawn)
    assert not re.search(r"\\(?:begin|under(?:brace)|overbrace|cancel|SI|nosuch)", text) and "nosuch b" in text


def test_no_edge_of_a_formula_is_cut_off():
    from PIL import Image

    for tex in (r"\frac{1,000}{2a}", r"\sqrt{2}", "jy_g", r"\hat{H}", r"WTf", r"\sum_{i=1}^n x_i", r"\begin{aligned} a &= \frac{1}{x} \end{aligned}"):
        alpha = Image.open(io.BytesIO(render_latex_to_png(f"$${tex}$$"))).convert("RGBA").getchannel("A")
        edges = [(0, 0, alpha.width, 1), (0, alpha.height - 1, alpha.width, alpha.height), (0, 0, 1, alpha.height),
                 (alpha.width - 1, 0, alpha.width, alpha.height)]
        assert alpha.getbbox() and not any(alpha.crop(edge).getbbox() for edge in edges), tex


def test_a_cancelled_term_is_struck_out_and_one_unknown_command_spoils_no_other_row():
    box = _layout(_clean_latex(r"\cancel{x} + y"))
    assert len(box.lines) == 1 and len(_layout(_clean_latex(r"\xcancel{x}")).lines) == 2
    texts = [t for _, _, t in _layout(_clean_latex(r"\begin{aligned} a &= \nosuch{b} \\ c &= \frac{1}{2} \end{aligned}")).texts]
    assert any(r"\frac" in t for t in texts) and any("nosuch b" in t for t in texts)


# ---------------------------------------------------------------------------------------------------------- prices
@pytest.mark.parametrize(("text", "formulas"), [
    ("$100–$200 per part", []),
    ("US$3,000–US$4,000", []),
    ("costs $5 per kg and $10 per hour", []),
    ("costs $5 per part, total = $10", []),
    ("$10/$12", []),
    (r"costs $10. **Bold \alpha and $x_1$**", ["$x_1$"]),
    (r"$5 for \SI{2}{\meter} at $10", []),
    (r"costs \$5 and $x_1$", ["$x_1$"]),
    ("costs $5 and $x$ is 3", ["$x$"]),
    ("$ x_1 = a $ and $|z|$", ["$ x_1 = a $", "$|z|$"]),
    ("$0.5 < x < 1$, $$a$$ and $2x$", ["$0.5 < x < 1$", "$$a$$", "$2x$"]),
    ("$5\\,\\text{m long}$", ["$5\\,\\text{m long}$"]),
])
def test_a_price_is_no_formula(text, formulas):
    assert [part for is_math, part in split_math(text) if is_math] == formulas
    assert "".join(part for _m, part in split_math(text)) == text.replace(r"\$", "$")


def test_prices_keep_their_dollar_signs_in_every_file():
    answer = ("It costs $100–$200 or US$3,000–US$4,000. Steel is $5 per kg and the machine \\$10 per hour, *so* $x_1$ wins.\n\n"
              "| Part | Price |\n|---|---|\n| A | from $5 to $10 |")
    question = "Is $5 or $10 a fair price for $x_1$?"
    model = report(answer, question)
    text = " ".join(pdf_text(render_pdf(model)).split())
    word = docx.Document(io.BytesIO(render_docx(model)))
    shown = "\n".join(p.text for p in word.paragraphs)
    for part in ("$100–$200", "US$3,000–US$4,000", "$5 per kg", "machine $10 per hour"):
        assert part in text and part in shown, part
    assert "from $5 to $10" in text and any("from $5 to $10" in c.text for t in word.tables for row in t.rows for c in row.cells)
    assert "Is $5 or $10 a fair price for x₁?" in text and "Is $5 or $10 a fair price for x₁?" in shown
    page = replace_equations_in_html(mb.render_html(r"\$5 and \$x_1$ and `$x$`"))
    assert "$5 and $x_1$" in page and "<code>$x$</code>" in page and "\ue024" not in page
    source = "".join("".join(c["source"]) for c in json.loads(render_notebook(model))["cells"])
    assert r"\$100–\$200" in source and "$x_1$" in source  # Jupyter pairs any two dollar signs
    assert escape_prices("`$5` $5 \\$6 $x$") == "`$5` \\$5 \\$6 $x$"


def test_the_thesis_gives_no_price_to_katex():
    chapter = "The material costs $5 per kg and the machine costs $10. Then $x_1 < 2$ and `$5 to $6`; \\$5."
    body = tx._render_chapter(chapter, "")
    assert "costs <span>$</span>5 per kg and the machine costs <span>$</span>10" in body
    assert "$x_1 &lt; 2$" in body and "<code>$5 to $6</code>" in body and "; <span>$</span>5" in body
    campaign = {"title": "At $5 and $10", "goal": r"Goal: $5 or $10 for \SI{5}{\meter}", "created_at": 1.7e9,
                "thesis": {"title": "At $5 and $10", "chapters": [{"title": "1 Costs $5 and $10", "markdown": chapter}]}}
    page = tx.thesis_html(campaign, "").split("</script></head>")[1]
    prose = re.sub(r"<code>.*?</code>|<span>\$</span>", "", page)
    assert prose.count("$") == 4  # the two formulas
    assert r"$5\,\mathrm{m}$" in page
    plain = " ".join(pdf_text(tx._fpdf_pdf(campaign, "")).split())
    assert "At $5 and $10" in plain and "costs $5 per kg and the machine costs $10" in plain and "for 5 m" in plain


# --------------------------------------------------------------------------------------------- letters of a script
def test_a_letter_without_a_glyph_is_named_and_never_dropped_silently(monkeypatch):
    monkeypatch.setattr(mb, "_SYSTEM_FONTS", ())
    model = report("Chinese 热传导, Korean 한국, `code 日本`, done 🚀.", "What is 热?")
    text = " ".join(pdf_text(render_pdf(model)).split())
    assert "Some characters cannot be shown in this PDF and were left out: Chinese (6), Korean (2)." in text
    assert "The Word file has the text as it was written." in text
    assert not any("cannot be shown" in n for n in model.notices)  # the other files show them
    assert "cannot be shown" not in pdf_text(render_pdf(report("Greek αβγ, −3 °C, ✓ and 🚀.")))
    campaign = {"title": "热", "thesis": {"title": "热", "chapters": [{"title": "1", "markdown": "text"}]}}
    assert "Chinese (2)" in pdf_text(tx._fpdf_pdf({**campaign, "goal": "热"}, "")).replace("\n", " ")


def test_a_letter_that_has_a_plain_form_is_printed_as_that():
    ascii_only = set(range(128))
    assert mb.strip_unsupported_glyphs("𝔼[X] ﬁt Ａ", ascii_only) == "E[X] fit A"
    assert mb.strip_unsupported_glyphs("a ✅ b", {ord("✓")}) == "a ✓ b"
    assert mb.unprintable_notice("𝔼 Ａ", ascii_only) == ""


def test_text_that_needs_a_shaper_gets_a_notice():
    text = pdf_text(render_pdf(report("Arabic معادلة here.")))
    assert "not set correctly in this PDF" in text
    assert mb.unprintable_notice("plain", None) == ""


def test_a_font_of_the_computer_stands_in_for_a_missing_letter():
    fonts = mb.system_fallback_fonts("热", mb.report_cmap() or ())
    if not fonts:
        pytest.skip("no Chinese font on this computer")
    text = pdf_text(render_pdf(report("The word 热传导 here.", "What is 热?")))
    assert "热传导" in text and "What is 热?" in text and "cannot be shown" not in text


def test_tabs_in_code_are_spaces():
    assert "\n    return x" in mb.render_html("```\ndef f(x):\n\treturn x\n```")


# --------------------------------------------------------------------------------------------- tables of any shape
def table(columns: int, cell: str) -> str:
    return ("| " + " | ".join(f"c{i}" for i in range(columns)) + " |\n|" + "---|" * columns + "\n| "
            + " | ".join(["short"] * (columns - 1) + [cell]) + " |")


@pytest.mark.parametrize("columns", [3, 6])
def test_a_cell_longer_than_a_page_goes_on_in_the_next_row(columns):
    words = [f"word{i}" for i in range(500)]
    text = pdf_text(render_pdf(report(table(columns, " ".join(words)) + "\n\nText after.")))
    assert re.findall(r"word\d+", text) == words  # each once, in order
    assert "Text after." in text


def test_many_columns_a_long_word_and_a_table_in_a_list_reach_the_pdf():
    text = pdf_text(render_pdf(report(table(40, "LASTCELL"))))
    assert "c0: short; c1: short" in " ".join(text.split()) and "c39: LASTCELL" in " ".join(text.split())
    text = pdf_text(render_pdf(report(table(14, "0.123456"))))
    assert "0.123456" in text and "c13:" not in text  # smaller letters, still a table
    text = re.sub(r"\s", "", pdf_text(render_pdf(report(table(4, "y" * 3000)))))
    assert text.count("y") >= 3000
    nested = "- item\n\n" + "\n".join("  " + line for line in table(5, "word " * 600 + "LASTCELL").splitlines())
    assert "LASTCELL" in pdf_text(render_pdf(report(nested)))


def test_what_fpdf2_still_refuses_is_written_as_a_list(monkeypatch):
    from tribos.export import pdf_renderer

    monkeypatch.setattr(pdf_renderer, "fit_tables", lambda _pdf, markup, _family, _size: markup)
    text = " ".join(pdf_text(render_pdf(report(table(6, "word " * 700 + "LASTCELL") + "\n\nText after."))).split())
    assert "c0: short" in text and "LASTCELL" in text and "Text after." in text


def test_a_column_of_the_answer_keeps_its_alignment():
    from tribos.export.pdf_renderer import _spaced

    markup = _spaced(mb.render_html("| a | b |\n|--:|---|\n| 1 | 2 |"))
    assert '<th align="right">a' in markup and '<th align="left">b' in markup and "text-align" not in markup


def test_a_word_table_with_many_formulas_has_them_as_text():
    rows = "\n".join(f"| {i} | $x_{{{i}}}^2$ | $\\begin{{pmatrix}}1&2\\end{{pmatrix}}$ |" for i in range(101))
    many = docx.Document(io.BytesIO(render_docx(report("| n | f | m |\n|---|---|---|\n" + rows + "\n" + "| 1 | $y$ | 2 |\n" * 3))))
    cell = many.tables[1].rows[8].cells[1].paragraphs[0]
    assert cell.text == "x72" and [(bool(r.font.subscript), bool(r.font.superscript)) for r in cell.runs] == [
        (False, False), (True, False), (False, True)]
    assert many.tables[1].rows[8].cells[2]._tc.xpath(".//pic:pic")  # a matrix stays a picture
    few = docx.Document(io.BytesIO(render_docx(report("| f |\n|---|\n| $x_1$ |"))))
    assert few.tables[1].rows[1].cells[0]._tc.xpath(".//pic:pic")


def test_a_failed_export_says_what_to_do(monkeypatch):
    from fastapi.testclient import TestClient

    from app.backend.main import app
    from tribos import export

    monkeypatch.setenv("TRIBOS_AUTH_MODE", "disabled")
    monkeypatch.setattr(export, "render_pdf", lambda _report: 1 / 0)
    with TestClient(app, base_url="http://localhost") as client:
        response = client.post("/api/export/pdf", json={"question": "q", "message": {"content": "a"}})
    assert response.status_code == 500
    assert response.json()["detail"] == ("The PDF file could not be made from this answer (ZeroDivisionError). "
                                         "Export it as Word or Markdown instead.")


# --------------------------------------------------------------------------------------------------- the notebook
def test_the_notebook_keeps_what_a_call_assumed_of_its_symbols():
    from tribos.axiom.engine import axiom_calculus, axiom_simplify, axiom_solve

    calls = [("axiom_simplify", axiom_simplify, {"expression": "sqrt(x**2)", "assumptions": {"x": "positive"}}),
             ("axiom_simplify", axiom_simplify, {"expression": "sqrt(x**2)"}),
             ("axiom_simplify", axiom_simplify, {"expression": "sin(n*pi)", "assumptions": {"n": "integer"}}),
             ("axiom_calculus", axiom_calculus, {"expression": "t^2", "operation": "diff"}),
             ("axiom_solve", axiom_solve, {"equations": "Abs(x-3)=5", "variables": "x", "domain": "real"}),
             ("axiom_solve", axiom_solve, {"equations": ["V=I*R"], "variables": ["R"]})]
    manifest = {"tool_calls": [{"tool_name": name, "success": True, "inputs": inputs, "output_digest": tool(**inputs)}
                               for name, tool, inputs in calls]}
    notebook = json.loads(render_notebook(report("a", run_manifest=manifest)))
    code = "\n".join("".join(c["source"]) for c in notebook["cells"] if c["cell_type"] == "code" and "matplotlib" not in "".join(c["source"]))
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=60)
    assert done.returncode == 0, done.stderr
    assert done.stdout.split("\n")[:6] == ["x", "sqrt(x**2)", "0", "2*t", "[{x: -2}, {x: 8}]", "[{R: V/I}]"]


def test_the_question_is_read_like_the_answer():
    model = report("a", r"How heavy is \SI{5}{\cubic\metre} of \ce{H2O}?")
    assert math_as_plain_text(model.question) == "How heavy is 5 m³ of H₂O?"
    assert "How heavy is 5 m³ of H₂O?" in pdf_text(render_pdf(model))
    assert r"\SI" not in render_markdown(model).decode()
