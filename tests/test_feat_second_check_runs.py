"""The second check writes a program from the question alone, and Tribos runs it."""

from __future__ import annotations

import asyncio
from types import SimpleNamespace

import pytest

from tribos.agentic import sandbox
from tribos.agents.orchestration import llm_call, second_solve
from tribos.tools.registry import ToolResult
from tribos.verify.verifier import VerificationReport

PLATE = ("A large plate 40 mm thick on each side of its mid-plane is at 240 °C throughout. From t = 0 both faces are cooled by a fluid at "
         "35 °C with h = 450 W/(m²·K). The conductivity is 12 W/(m·K) and the thermal diffusivity 3.5×10^-6 m²/s. What is the temperature "
         "in °C at the mid-plane after 5 minutes?")
CHOICE = "Which is closest to 2^10?\n\nAnswer choices:\n(A) 10\n(B) 100\n(C) 1000\n\nChoose the single correct option and end with 'Answer: <letter>'."
# Heat conduction with a convective surface, by finite volumes from the mid-plane to the face.
PROGRAM = """40 mm is measured from the mid-plane to a face, so L = 0.040 m.
```python
import numpy as np
from scipy.integrate import solve_ivp
L, h, k, a, T0, Tf, t = 0.040, 450.0, 12.0, 3.5e-6, 240.0, 35.0, 300.0
n = 200
dx = L / n
def rhs(_t, T):
    face = (T[-1] * 2 * k / dx + h * Tf) / (2 * k / dx + h)
    q = np.concatenate([[0.0], (T[1:] - T[:-1]) / dx, [(face - T[-1]) * 2 / dx]])
    return a * (q[1:] - q[:-1]) / dx
s = solve_ivp(rhs, (0, t), np.full(n, T0), method="BDF", rtol=1e-8, atol=1e-8)
print("RESULT:", round(float(s.y[0, -1]), 2), "°C")
```"""


def _run(monkeypatch, replies, answer, question=PLATE, tools=None, permitted=True, admits=True):
    monkeypatch.setenv("TRIBOS_SECOND_SOLVE", "1")
    monkeypatch.setattr(sandbox, "sandbox_enabled", lambda: permitted)
    asked: list[tuple[str, object]] = []

    async def ask(_run, system, messages, **_kw):
        asked.append((system, messages))
        return replies[len(asked) - 1]

    async def emit(*_a, **_k):
        return None

    monkeypatch.setattr(llm_call, "ask", ask)
    monkeypatch.setattr(llm_call, "budget_admits", lambda _run, _n: admits or not asked)
    run = SimpleNamespace(
        query=question, clean_query=question, resolved_query=question, agent_options={}, llm_ok=True, agent_state=None, execution_artifacts={},
        ctx=SimpleNamespace(evidence_need=SimpleNamespace(kind="self_contained"), scope="research"), tool_results=tools or {},
        synthesis_model="m", candidate_response=answer, emit=emit, verification_report=VerificationReport(passed=True, verification_score=1.0))

    async def go():
        with second_solve.alongside(run) as task:
            await second_solve.finish(run, task)

    asyncio.run(go())
    return run.verification_report.final_answer, asked


def _script(value):
    return {"n1": ToolResult(success=True, tool_name="calcula_run_python", data={"result": {"Tmid_C": value}})}


def test_a_program_notices_the_misread_plate(monkeypatch):
    # The live run of 2026-12-25: the script took half of the 40 mm, and its 82 °C counted as computed.
    final, asked = _run(monkeypatch, [PROGRAM], "$$\\boxed{82.16\\ ^\\circ\\text{C}}$$", tools=_script(82.16))
    assert final["state"] == "differs" and "159." in final["second_result"] and "solve_ivp" in final["program"]
    assert len(asked) == 1 and "82.16" not in str(asked)


def test_agreement_is_a_hint(monkeypatch):
    right = "$$\\boxed{159.6\\ ^\\circ\\text{C}}$$"
    final, _ = _run(monkeypatch, [PROGRAM], right)
    assert final["state"] == "agrees" and "run by Tribos" in final["detail"] and final["detail"].endswith("a hint, not proof.")
    final, _ = _run(monkeypatch, [PROGRAM], right, tools=_script(159.6))
    assert final["state"] == "calculated" and "gives the same" in final["detail"] and "not proof" in final["detail"]


def test_words_do_not_cast_doubt_on_a_computed_result(monkeypatch):
    final, _ = _run(monkeypatch, ["I estimate \\boxed{120 °C}"], "\\boxed{159.6 °C}", tools=_script(159.6))
    assert final["state"] == "calculated" and "120" not in str(final) and "gives another" not in final["detail"]
    assert final["second_problem"] == "the model wrote no program" and "gave no result: the model wrote no program" in final["detail"]


def test_a_program_that_fails_is_corrected_once(monkeypatch):
    broken = "```python\nprint('RESULT:', 1/0)\n```"
    final, asked = _run(monkeypatch, [broken, PROGRAM], "\\boxed{159.6 °C}")
    assert final["state"] == "agrees" and "ZeroDivisionError" in asked[1][1][-1][1]
    final, asked = _run(monkeypatch, [broken, broken], "\\boxed{159.6 °C}")
    assert final["state"] == "not_confirmed" and len(asked) == 2
    assert "failed twice" in final["second_problem"] and "ZeroDivisionError" in final["second_problem"]
    final, asked = _run(monkeypatch, [broken, PROGRAM], "\\boxed{159.6 °C}", admits=False)
    assert final["state"] == "not_confirmed" and len(asked) == 1


def test_without_a_sandbox_the_second_solution_is_in_words(monkeypatch):
    final, asked = _run(monkeypatch, ["\\boxed{159.6 °C}"], "\\boxed{159.6 °C}", permitted=False)
    assert asked[0][0] == second_solve.SYSTEM and final["state"] == "agrees" and "program" not in final


@pytest.mark.parametrize("answer, state", [("Answer: C", "agrees"), ("Answer: A", "differs")])
def test_a_program_may_pick_an_option(monkeypatch, answer, state):
    program = "```python\nv = 2**10\nprint('RESULT:', min({'A': 10, 'B': 100, 'C': 1000}.items(), key=lambda o: abs(o[1] - v))[0])\n```"
    assert _run(monkeypatch, [program], answer, CHOICE)[0]["state"] == state


@pytest.mark.parametrize("code, letters, result, problem", [
    ("print('RESULT: 3.5 m')\nprint('RESULT: 2 s')", "", "\\boxed{3.5 m; 2 s}", ""),
    ("print(3.5)", "", "", "no RESULT line"),
    ("print('RESULT:', float('nan'), 'm')", "", "", "no usable value"),
    ("print('RESULT: E')", "ABCD", "", "not one of the options"),
    ("import socket", "", "", "not allowed"),
])
def test_what_a_program_prints_is_read(code, letters, result, problem):
    got = second_solve.run_program(code, letters)
    assert got[0] == result and problem in got[1]
