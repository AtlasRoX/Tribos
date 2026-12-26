"""Three gaps the live plate question of 2026-12-25 showed: no simulator for a surface cooled by a fluid, an invented value
when nothing was computed, and a false warning on the right answer."""

from __future__ import annotations

import asyncio
import math
from types import SimpleNamespace

import numpy as np
import pytest

from tribos.agents.orchestration import codeact_stage, llm_call
from tribos.agents.query_context import QueryContext
from tribos.dynamis.pde import solve_pde
from tribos.extensions.pde import DynamisSolvePdeInput, execute_pde_tool
from tribos.tools.registry import ToolResult
from tribos.verify.math_claims import audit_answer
from tribos.verify.run_claims import value_without_a_run
from tribos.verify.units_audit import audit_units
from tribos.verify.verifier import TribosVerifier

PLATE = ("A large plate 40 mm thick on each side of its mid-plane is at 240 °C throughout. From t = 0 both faces are cooled by a fluid at "
         "35 °C with h = 450 W/(m²·K). The conductivity is 12 W/(m·K) and the thermal diffusivity 3.5×10^-6 m²/s. What is the temperature "
         "in °C at the mid-plane after 5 minutes?")
EXACT = 159.58203  # the series with 30 roots
FLUID = {"h": 450, "k": 12, "u_inf": 35}
HEAT = {"equation": "heat", "parameters": {"alpha": 3.5e-6}, "initial_condition": "240", "t_span": [0, 300]}


# 1. A surface cooled by a fluid --------------------------------------------------------------------------------------
@pytest.mark.parametrize("method, points", [(None, 101), ("explicit", 41), ("bdf", 101)])
def test_the_plate_is_solved_from_its_mid_plane(method, points):
    out = solve_pde(**HEAT, domain=[[0, 0.04]], boundary={"x0": "neumann", "x1": "robin"}, boundary_values={"x1": FLUID},
                    probe_at=[0], method=method, num_points=points)
    assert out["probes"][0]["values"][-1] == pytest.approx(EXACT, abs=0.02)
    assert out["convergence"]["converged"] and out["convergence"]["order"] == pytest.approx(2.0, abs=0.05)
    assert out["conservation"] is None and not out["warnings"]  # heat leaves: nothing is conserved


def test_both_faces_and_two_dimensions():
    out = solve_pde(**HEAT, domain=[[-0.04, 0.04]], boundary="convection", boundary_values={"x": FLUID}, probe_at=[0])
    assert out["probes"][0]["values"][-1] == pytest.approx(EXACT, abs=0.02) and out["boundary"] == {"x0": "robin", "x1": "robin"}
    bar = solve_pde(**HEAT, domain=[[-0.04, 0.04]] * 2, boundary="robin", boundary_values={"x": FLUID, "y": FLUID}, probe_at=[[0, 0]],
                    num_points=41)
    # The product solution of a square bar.
    assert bar["probes"][0]["values"][-1] == pytest.approx(35 + 205 * ((EXACT - 35) / 205) ** 2, abs=0.05)


def test_steady_problems_with_a_cooled_surface():
    out = solve_pde("poisson", domain=[[0, 0.04]], source="1e6/12", boundary={"x0": "neumann", "x1": "robin"},
                    boundary_values={"x1": FLUID}, probe_at=[0, 0.04])
    surface = 35 + 1e6 * 0.04 / 450
    assert [p["values"][0] for p in out["probes"]] == pytest.approx([surface + 1e6 * 0.04**2 / 24, surface], abs=1e-6)
    flow = solve_pde("advection_diffusion", parameters={"v": 1, "D": 1}, initial_condition="1", t_span=[0, 20], boundary={"x1": "robin"},
                     boundary_values={"x0": 1, "x1": {"h": 2, "k": 1, "T_inf": 0}}, probe_at=[1])
    b = -2 / (math.e + 2 * (math.e - 1))
    assert flow["probes"][0]["values"][-1] == pytest.approx(1 - b + b * math.e, abs=1e-4)


def test_a_large_transfer_keeps_the_explicit_step_stable():
    out = solve_pde(**HEAT, domain=[[0, 0.04]], boundary={"x0": "neumann", "x1": "robin"}, num_points=21, method="explicit", dt=50.0,
                    boundary_values={"x1": {"h": 1e6, "k": 12, "u_inf": 35}})
    assert out["stability"]["status"] == "adapted" and 35 - 1e-6 <= np.min(out["field"]) and np.max(out["field"]) <= 240


@pytest.mark.parametrize("kind, value, says", [
    ("robin", "450*(35 - u)", '"u_inf"'),  # what the live models wrote: a flux, or a derivative?
    ("neumann", "-450*(u - 35)/12", '"u_inf"'),
    ("robin", None, '"u_inf"'),
    ("robin", {"h": 450, "u_inf": 35}, "lacks k"),
    ("robin", {"h": 450, "k": 0, "u_inf": 35}, "k positive"),
    ("robin", {"h": 450, "k": 12, "Bi": 1.5}, "unknown"),
    ("neumann", FLUID, "make it 'robin'"),
])
def test_an_unclear_edge_says_how_to_write_it(kind, value, says):
    result = execute_pde_tool(**HEAT, domain=[[0, 0.04]], boundary={"x1": kind}, boundary_values={"x1": value})
    assert not result.success and says in result.error


def test_the_tool_takes_the_values_of_a_fluid():
    assert DynamisSolvePdeInput(equation="heat", boundary_values={"x0": 3, "x1": FLUID}).boundary_values["x1"] == FLUID


# 2. No value without a run -------------------------------------------------------------------------------------------
INVENTED = r"""The mid-plane temperature is found from the series solution.

$$\mathrm{Bi}=\frac{(450)(0.040)}{12}=1.5$$

The first root is $\lambda_1=1.2000$ (approximately), giving $C_1\approx1.04$. Substituting,

$$\boxed{T(0,300\ \mathrm{s})\approx 118^\circ\mathrm C}$$"""
OPEN = "The temperature was not computed: no tool gave it.\n\nThe Biot number is $450 \\cdot 0.04 / 12 = 1.5$."


def _tool(value, name="calcula_run_python"):
    return {"n1": ToolResult(success=True, tool_name=name, data={"result": {"T": value}})}


@pytest.mark.parametrize("answer, tools, found", [
    (INVENTED, {}, True),
    (INVENTED, _tool(118.2), False),
    (INVENTED, _tool(159.6), True),
    ("The mid-plane is at 118 °C after 5 minutes.", {}, True),
    ("After 300 s the plate, 0.04 m thick on each side, has cooled from 240 °C. The value was not computed.", {}, False),
    ("It follows from $$\\boxed{T = 35 + 205 \\sum C_n e^{-\\lambda_n^2 Fo}}$$", {}, False),
    (OPEN, {}, False),
])
def test_a_value_that_no_tool_returned_is_found(answer, tools, found):
    assert bool(value_without_a_run(answer, PLATE, tools)) is found


def test_the_numbers_of_an_unfinished_session_support_nothing():
    data = {"cells": [{"status": "ok", "stdout": "T_mid = 118.0"}], "ok_cells": 1, "stopped": "step limit"}
    session = {"codeact": ToolResult(success=True, tool_name="codeact", data=data)}
    assert value_without_a_run(INVENTED, PLATE, session)
    data["stopped"] = "final answer"
    assert not value_without_a_run(INVENTED, PLATE, session)


@pytest.mark.parametrize("value_open", [True, False])
def test_the_verifier_reports_it_only_when_the_value_is_open(value_open):
    ctx = QueryContext(raw_query=PLATE, clean_query=PLATE, value_open=value_open)
    report = TribosVerifier().verify_response(query=PLATE, response_markdown=INVENTED, tool_results={}, query_context=ctx)
    assert any("no tool of this run computed" in d.description for d in report.defects) is value_open
    assert not (value_open and report.passed)


PROGRAM = """```python
import numpy as np
from scipy.optimize import brentq
Bi, Fo = 450 * 0.040 / 12, 3.5e-6 * 300 / 0.040**2
z = [brentq(lambda s: s * np.sin(s) - Bi * np.cos(s), n * np.pi, (n + 0.5) * np.pi) for n in range(8)]
print("λ₁ =", z[0])
print("RESULT:", 35 + (240 - 35) * sum(4 * np.sin(s) / (2 * s + np.sin(2 * s)) * np.exp(-s * s * Fo) for s in z), "°C")
```"""


def _run(monkeypatch, replies, answered=False):
    asked = []

    async def ask(_run, system, messages, **_kw):
        asked.append(messages)
        return replies[len(asked) - 1]

    async def emit(*_a, **_k):
        return None

    monkeypatch.setattr("tribos.agentic.codeact.session_available", lambda: True)
    monkeypatch.setattr("tribos.agentic.sandbox.sandbox_enabled", lambda: True)
    monkeypatch.setattr(llm_call, "ask", ask)
    monkeypatch.setattr(llm_call, "budget_admits", lambda _run, _n: True)
    failed = {"cells": [{"code": "x", "status": "ok", "stdout": "T_mid = 70.12"}], "ok_cells": 1, "stopped": "step limit", "final": ""}
    run = SimpleNamespace(
        query=PLATE, clean_query=PLATE, resolved_query=PLATE, agent_options={}, llm_ok=True, agent_state=None, emit=emit, synthesis_model="m",
        ctx=QueryContext(raw_query=PLATE, clean_query=PLATE), tool_results={"codeact": ToolResult(success=True, tool_name="codeact", data=failed)},
        execution_artifacts={"engineering_loop": {"simulation": True, "answered": answered}})
    asyncio.run(codeact_stage.run_last_program(run))
    return run, asked


def test_one_program_from_the_question_alone_computes_the_open_value(monkeypatch):
    run, asked = _run(monkeypatch, [PROGRAM])
    data = run.tool_results["codeact"].data
    assert len(asked) == 1 and "70.12" not in str(asked)  # nothing of the failed session leads it
    assert "159.58" in data["cells"][0]["stdout"] and "70.12" not in str(data) and "°C" in data["final"]
    assert not data.get("doubts") and run.ctx.value_open is False
    assert codeact_stage.simulation_note(run)[0].startswith("COMPUTED RESULT")


def test_a_program_that_misreads_the_plate_carries_a_doubt(monkeypatch):
    run, _ = _run(monkeypatch, [PROGRAM.replace("0.040", "0.020")])
    assert "half of the 40 mm" in run.tool_results["codeact"].data["doubts"][0]
    assert codeact_stage.simulation_note(run)[0].startswith("COMPUTED, WITH A DOUBT")


def test_without_a_result_the_value_stays_open(monkeypatch):
    broken = "```python\nprint('RESULT:', 1/0)\n```"
    for replies in ([broken, broken], ["I estimate \\boxed{118 °C}"]):
        run, _ = _run(monkeypatch, replies)
        assert run.ctx.value_open is True and codeact_stage.simulation_note(run)[0].startswith("NOT COMPUTED")


def test_a_computed_value_needs_no_program(monkeypatch):
    run, asked = _run(monkeypatch, [], answered=True)
    assert not asked and run.ctx.value_open is False


# 3. No false warning on the right answer -------------------------------------------------------------------------------
RIGHT = r"""The mid-plane temperature after 5 minutes is

$$T(0,t)=T_\infty+(T_i-T_\infty)C_1e^{-\lambda_1^2\alpha t/L^2},$$

where $L=0.040\ \text{m}$, $T_i=240\ ^\circ\text{C}$, $T_\infty=35\ ^\circ\text{C}$, $\alpha=3.5\times10^{-6}\ \text{m}^2/\text{s}$, and $t=300\ \text{s}$. The Biot number is

$$\mathrm{Bi}=\frac{hL}{k}=\frac{450(0.040)}{12}=1.5.$$

The first root of $\tan\lambda_1=\mathrm{Bi}/\lambda_1$ is $\lambda_1=0.98824$, giving

$$C_1=\frac{4\sin\lambda_1}{2\lambda_1+\sin(2\lambda_1)}=1.15367.$$

$$\boxed{T(0,300\ \text{s})\approx 159.6\ ^\circ\text{C}}$$"""


def _failed(text):
    return [c.text for c in audit_answer(text, PLATE).claims if c.status == "failed"]


def test_an_equation_is_judged_at_the_root_the_answer_states():
    assert _failed(RIGHT) == []
    assert any("tan" in text for text in _failed(RIGHT.replace("0.98824", "1.2000")))  # an invented root is caught
    assert _failed(RIGHT.replace(r"is $\lambda_1=0.98824$", "is found by iteration")) == []


def test_a_false_relation_with_a_free_symbol_is_still_false():
    text = RIGHT.replace("The first root of", "Then").replace(r"is $\lambda_1=0.98824$", "holds")
    assert any("tan" in t for t in _failed(text))


def test_two_values_in_one_sentence_are_two_statements():
    assert audit_units("The time is $t = 300\\ \\text{s}$.", PLATE)["inconsistent"] == []
    wrong = audit_units("Then h = 5 kg.", "It is cooled for t = 20 s with h = 450 W/(m²·K).")["inconsistent"]
    assert [w["statement"] for w in wrong] == ["h = 5 kg"]
