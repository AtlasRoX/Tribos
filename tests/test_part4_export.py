"""Exported files: a unit is never written as another unit, <br> is a line break, the portable notebook compares decimals as
numbers, and number emoji leave their digit."""

from __future__ import annotations

import io
import json
import subprocess
import sys

import docx
import pytest

from tribos.export import build_report_model, render_docx, render_notebook
from tribos.export import markdown_blocks as mb
from tribos.export.latex_commands import expand
from tribos.export.math_text import math_as_plain_text
from tribos.export.notebook import _axiom


def report(answer: str, **message):
    return build_report_model("Q?", {"content": answer, **message})


UNITS = [
    (r"\SI{0.6}{\watt/(\meter\kelvin)}", "0.6 W/(m K)"),
    (r"\SI{4186}{\joule/(\kilogram\kelvin)}", "4186 J/(kg K)"),
    (r"\SI{4.18}{\kilo\joule/(\kilo\gram.\kelvin)}", "4.18 kJ/(kg K)"),
    (r"\SI{25}{\watt\per(\meter\squared\kelvin)}", "25 W/(m² K)"),
    (r"\SI{5}{\newton\cdot\meter}", "5 N · m"),
    (r"\SI{5}{\joule\per(\kilogram\cdot\kelvin)}", "5 J/(kg · K)"),
    (r"\SI{5}{\mu\meter}", "5 μm"),
    (r"\SI{5}{\mu m}", "5 μm"),
    (r"\SI{5}{\frac{\kilogram}{\meter\cubed}}", "5 kg/(m³)"),
    (r"\SI{5}{\nano\volt/\sqrt{\hertz}}", "5 nV/√(Hz)"),
    (r"\SI{5}{(\meter\per\second)^2}", "5 (m/s)²"),
    (r"\si{\watt/\meter/\kelvin}", "W/m/K"),
    # Not sure what is divided: in the order in which it is written, as on screen.
    (r"\SI{0.6}{\watt/\meter\kelvin}", "0.6 W/m K"),
    (r"\SI{0.6}{\watt\per\meter\kelvin}", "0.6 W/m K"),
    (r"5\,\joule\per\kilogram\kelvin", "5 J/kg K"),
    (r"\SI{5}{\kilo\Omega}", "5 kΩ"),
    (r"\SI{5}{k\ohm\meter}", "5 kΩ m"),
    (r"\SI{5}{\text{ppm}/\kelvin}", "5 ppm/K"),
    (r"\SI{5}{\%\per\hour}", "5 %/h"),
    (r"\SI{5}{\watt\per\square\foot}", "5 W/foot²"),
    (r"\SI{25}{\degree C}", "25 °C"),
    # Names only, as siunitx sets them.
    (r"\SI{8.314}{\joule\per\mole\per\kelvin}", "8.314 J/(mol K)"),
    (r"\SI{9.81}{\m\per\s\squared}", "9.81 m/s²"),
    (r"\SI{9.81}{\meter/\second^2}", "9.81 m/s²"),
    (r"\si{\joule\kilogram^{-1}\kelvin^{-1}}", "J kg⁻¹ K⁻¹"),
    (r"\SI{5}{\per\kelvin\squared\per\second}", "5 K⁻² s⁻¹"),
    (r"\SI{5}{1/\second}", "5 s⁻¹"),
    (r"\SI{2}{\square\centi\metre\per\hour}", "2 cm²/h"),
    (r"\SI{5}{\meter\tothe{4}}", "5 m⁴"),
]


@pytest.mark.parametrize(("tex", "shown"), UNITS)
def test_a_unit_never_becomes_another_unit(tex, shown):
    assert math_as_plain_text(f"${tex}$") == shown


def test_a_unit_keeps_the_commands_that_it_needs():
    assert expand(r"\SI{5}{\frac{\watt}{\square\meter}}") == r"5\,\mathrm{\frac{W}{m^{2}}}"
    assert expand(r"\SI{5}{\kg\,\m\,\per\s}") == r"5\,\mathrm{kg\,m/s}"
    assert expand(r"\SI{5}{\left(\meter/\second\right)^2}") == r"5\,\mathrm{\left(m/s\right)^{2}}"


def test_a_break_tag_is_a_line_break():
    text = "| A | B |\n|---|---|\n| Cell | cheap<br>light |\n\nOne<br/>two<BR>\nthree `<br>` H<sub>2</sub>O"
    table, paragraph = mb.parse_blocks(text)
    assert mb.runs_text(table.rows[0][1]) == "cheap\nlight"
    assert mb.runs_text(paragraph.runs) == "One\ntwo\nthree <br> H<sub>2</sub>O"
    page = mb.render_html(text)
    assert page.count("&lt;br") == 1 and "cheap<br />" in page
    document = docx.Document(io.BytesIO(render_docx(report(text))))
    assert "cheap\nlight" in [c.text for t in document.tables for row in t.rows for c in row.cells]


def test_a_number_emoji_leaves_its_digit():
    keycap = "1\ufe0f\u20e3 First"
    assert mb.strip_unsupported_glyphs(keycap, {0x20E3, 0xFE0F}) == "1 First"
    assert mb.system_fallback_fonts(keycap, ()) == [] and mb.unprintable_notice(keycap, ()) == ""


def test_the_checks_of_the_notebook_hold_for_decimals_and_piecewise_results():
    from tribos.axiom.engine import axiom_calculus, axiom_solve

    calls = [("axiom_calculus", axiom_calculus, {"expression": "0.5*x**2", "operation": "integrate", "lower": "0", "upper": "2"}),
             ("axiom_calculus", axiom_calculus, {"expression": "exp(-a*x**2)", "operation": "integrate", "lower": "0", "upper": "oo"}),
             ("axiom_calculus", axiom_calculus, {"expression": "0.3*exp(-0.7*x)", "operation": "diff"}),
             ("axiom_solve", axiom_solve, {"equations": ["0.1*x**2 - 0.7*x + 0.3 = 0"], "variables": ["x"]}),
             ("axiom_solve", axiom_solve, {"equations": ["2.1e11*x - 5.3e4 = 0"], "variables": ["x"]})]
    manifest = {"tool_calls": [{"tool_name": name, "success": True, "inputs": inputs, "output_digest": tool(**inputs)}
                               for name, tool, inputs in calls]}
    notebook = json.loads(render_notebook(report("a", run_manifest=manifest)))
    code = "\n".join("".join(c["source"]) for c in notebook["cells"] if c["cell_type"] == "code" and "matplotlib" not in "".join(c["source"]))
    assert code.count("\nassert ") == 4  # decimals with a symbol are not compared
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=60)
    assert done.returncode == 0, done.stderr


def test_the_checks_of_the_notebook_still_find_a_wrong_result():
    wrong = [("axiom_calculus", {"expression": "0.5*x**2", "operation": "integrate", "lower": "0", "upper": "2"}, "1.33333343333333"),
             ("axiom_calculus", {"expression": "1e-13*x", "operation": "integrate", "lower": "0", "upper": "2"}, "2.1e-13"),
             ("axiom_calculus", {"expression": "x**2", "operation": "diff"}, "3*x")]
    for name, inputs, result in wrong:
        code, checks = _axiom({"tool_name": name, "inputs": inputs, "output_digest": {"result": result}}, 1)
        names: dict = {}
        exec("from sympy import *\n" + code, names)  # noqa: S102 - the program that the exporter wrote
        with pytest.raises(AssertionError):
            exec(checks[0], names)  # noqa: S102
