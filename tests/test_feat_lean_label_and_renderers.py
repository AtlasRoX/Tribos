"""A Lean label always comes with the statement Lean checked, and long tool results reach the writer with their answer."""

from __future__ import annotations

import asyncio

import pytest

from tribos.agentic.evidence import _compact
from tribos.agents.stem_evidence import render_tool_result
from tribos.tools.registry import ToolResult, get_tool_registry
from tribos.verify.formal import lean_statement


# -- The statement is the main theorem's -----------------------------------------------------------------------------
@pytest.mark.parametrize("code, statement", [
    # Helper lemmas come first in a Lean file; the claim is the theorem that uses them.
    ("lemma aux (n : ℕ) : 0 ≤ n := by simp\n\ntheorem main (a b : ℝ) (h : a = b) : b = a := h.symm",
     "theorem main (a b : ℝ) (h : a = b) : b = a"),
    ("theorem z : 1 = 1 := by\n  have h : 2 = 2 := rfl\n  rfl\n\nexample : True := trivial", "theorem z : 1 = 1"),
    ("@[simp] private theorem m (x : ℝ := 0) : x = x := rfl", "theorem m (x : ℝ := 0) : x = x"),
    ("theorem t : let x := 2; x + 1 = 3 := by decide", "theorem t : let x := 2; x + 1 = 3"),
    ("theorem t : ∀ n : Nat, n = n\n  | 0 => rfl\n  | n+1 => rfl", "theorem t : ∀ n : Nat, n = n"),
    ("theorem t (a : ℝ) :\n    |a| ≥ 0 := abs_nonneg a", "theorem t (a : ℝ) : |a| ≥ 0"),
    ("/- theorem old : 1 = 2 := x -/\n-- theorem older : False := x\nexample : 1 = 1 := rfl", "example : 1 = 1"),
    ("def f := 1", ""),
    ("", ""),
])
def test_statement_of_the_main_theorem(code, statement):
    assert lean_statement(code) == statement


# -- The label carries it ----------------------------------------------------------------------------------------------
def _finding(**proof):
    return {"id": "F1", "test_id": "T1", "kind": "prove", "status": "passed", "tier": "formal", "round": 1, "summary": "done",
            "proof": {"statement": "Prove that the sum is even", "text": "", "lean_status": "verified",
                      "lean_code": "theorem s : 2 = 2 := rfl", "lean_statement": "theorem s : 2 = 2", **proof}}


def test_ledger_and_thesis_show_the_checked_statement():
    from tribos.agentic.research.ledger import finding_line
    from tribos.agentic.research.thesis import _proofs_md

    assert "Statement Lean checked: theorem s : 2 = 2" in finding_line(_finding())
    text = _proofs_md({"ledger": [_finding()]})
    assert text.index("Lean-verified") < text.index("```lean\ntheorem s : 2 = 2\n```") < text.index("Appendix A")
    # A record without the statement says so instead of showing the bare label.
    assert "not recorded" in finding_line(_finding(lean_statement=""))
    assert "not recorded" in _proofs_md({"ledger": [_finding(lean_statement="")]})
    # A cut statement says that it is cut.
    assert "[... statement cut]" in finding_line(_finding(lean_statement="theorem s : " + "x + " * 500))
    # Nothing was checked: no statement is claimed.
    failed = _finding(lean_status="failed", text="A written proof.")
    assert "Statement Lean checked" not in finding_line(failed) and "```lean" not in _proofs_md({"ledger": [failed]})


# -- Renderers ---------------------------------------------------------------------------------------------------------
def _run(tool, **args):
    res = asyncio.run(get_tool_registry().execute(tool, **args))
    assert res.success, res.error
    return res, "\n".join(render_tool_result(res) or [])


def test_a_long_simulation_keeps_its_result():
    res, text = _run("dynamis_simulate_ode", rhs={"x": "v", "v": "-x-0.2*v"}, initial_state={"x": 1.0, "v": 0.0}, t_span=(0, 10))
    assert "conserved_check" not in _compact(res.data)  # the generic JSON is cut before the summary is complete
    assert "<final_state" in text and "<state_ranges" in text and 'verified="true"' in text
    assert '"v": "-x-0.2*v"' in text  # the system itself, so the numbers cannot be read as another system's


def test_a_scan_shows_the_system_and_precise_results():
    res, text = _run("dynamis_parameter_scan", rhs={"x": "-k*x"}, initial_state={"x": 1.0}, parameter="k",
                     scan_range=(0.1, 1.0), num_points=5, t_span=(0, 5))
    end = res.data["scan_results"][0]["final_state"]["x"]
    assert f'"final_state": {{"x": {end:.10g}}}' in text and "mean_state" in text and '"x": "-k*x"' in text


@pytest.mark.parametrize("tool, args, shown", [
    ("axiom_nsolve", {"equation": "cos(x)-x"}, "0.739085133215161"),
    ("axiom_optimize", {"expression": "x**2-2*x", "lower": "0", "upper": "3"}, '<minimum>{"value": "-1"'),
    ("axiom_verify_identity", {"lhs": "sin(2*x)", "rhs": "2*sin(x)*cos(x)"}, "<equivalent>true</equivalent>"),
    ("axiom_interval_verify", {"expression": "x**2+1", "bounds": {"x": [-1, 1]}, "claim": "positive"}, "<status>proved</status>"),
    ("axiom_linalg", {"matrix": [[2, 1], [1, 2]], "operation": "eigen"}, "<determinant>3</determinant>"),
    ("axiom_probability", {"distribution": "normal", "parameters": [0, 1], "query": "probability", "lower": -1, "upper": 1},
     "0.6826894921370859"),
    ("physis_constants", {"query": "speed of light"}, 'value="299792458.0"'),
])
def test_a_symbolic_result_keeps_its_answer_and_its_digits(tool, args, shown):
    assert shown in _run(tool, **args)[1]


def test_a_long_field_does_not_push_out_the_others():
    res = ToolResult(success=True, tool_name="axiom_dsolve",
                     data={"equation": "y'' = " + "x + " * 2000, "solution": "Eq(y(x), <C1>)", "verified": True, "canonical_id": "c"})
    text = "\n".join(render_tool_result(res) or [])
    assert "[...]" in text and "<solution>Eq(y(x), &lt;C1&gt;)</solution>" in text and "<verified>true</verified>" in text
    assert "canonical_id" not in text
