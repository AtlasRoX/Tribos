r"""The live round of 2026-12-26 had six right values of nine, and two of the six with a wrong working: the sphere's equations left
out the mass, and the "conserved quantity" of the predators and prey is not conserved. Three right answers carried a false
warning. As in arXiv 2605.09360 the check is tested with rewrites that keep the physics and with changes that do not."""

from __future__ import annotations

import asyncio
from types import SimpleNamespace

import pytest

from tribos.agents.orchestration import codeact_stage, second_solve
from tribos.dynamis.engine import dynamis_simulate_ode
from tribos.tools.registry import ToolResult
from tribos.verify.latex_math import parse_latex
from tribos.verify.math_claims import audit_answer
from tribos.verify.run_equations import compared_equations, other_equations, system_of_call, system_of_script
from tribos.verify.verifier import TribosVerifier, VerificationReport

DRAG = """import numpy as np
from scipy.integrate import solve_ivp
m=1.2; d=0.120; A=np.pi*(d/2)**2; rho=1.225; Cd=0.35; g=9.81
k=0.5*rho*Cd*A/m
v0=32.0; th=np.deg2rad(28.0)
def rhs(t,s):
    x,y,vx,vy=s
    sp=np.hypot(vx,vy)
    ax=-k*sp*vx
    ay=-g-k*sp*vy
    return [vx,vy,ax,ay]
sol=solve_ivp(rhs,[0,10],[0.0,0.0,v0*np.cos(th),v0*np.sin(th)],rtol=1e-10,atol=1e-12)
"""
PREY = {"rhs": {"x": "1.4*x - 0.45*x*y", "y": "0.3*x*y - 1.2*y"}, "initial_state": {"x": 9.0, "y": 1.5}, "t_span": [0.0, 20.0]}
PENDULUM = {"rhs": {"theta": "omega", "omega": "-(g/L)*sin(theta) - c*omega*abs(omega)"}, "t_span": [0.0, 7.0],
            "initial_state": {"theta": 2.2689280275926285, "omega": 0.0}, "parameters": {"g": 9.81, "L": 0.7, "c": 0.05},
            "units": {"theta": "rad", "omega": "rad/s"}}


def _ran(args):
    if isinstance(args, str):
        system = system_of_script(args, "n1")
        return {"loop": ToolResult(success=True, tool_name="engineering_loop", data={"equations": [system.to_dict()]})}
    return {"n1": ToolResult(success=True, tool_name="dynamis_simulate_ode", data=dynamis_simulate_ode(**args))}


RUNS = {"drag": _ran(DRAG), "prey": _ran(PREY), "pendulum": _ran(PENDULUM)}
K = r"With $k=\frac12\rho C_d A=2.4246\times10^{-3}\ \text{kg/m}$ and $m = 1.2\ \text{kg}$ the equations are" + "\n\n"
SPEED = r"$$v=\sqrt{v_x^2+v_y^2},\qquad "


# Reading ---------------------------------------------------------------------------------------------------------------
def test_a_script_is_read_and_not_run():
    system = system_of_script(DRAG + "open('never.txt', 'w')\n")
    assert set(system.rhs) == {"x", "y", "vx", "vy"} and system.parameters["k"] == pytest.approx(0.00202044, rel=1e-4)
    assert "k = 0.00202044" in system.text()


@pytest.mark.parametrize("old, new", [
    ("    ax=-k*sp*vx\n", "    ax=-k*sp*vx if t < 1 else 0\n"),
    ("    ax=-k*sp*vx\n", "    if t > 1:\n        return [0,0,0,0]\n    ax=-k*sp*vx\n"),
    ("k=0.5*rho*Cd*A/m", "k=drag_table(3)"),
    ("    x,y,vx,vy=s\n", "    vx,vy=s[2:]\n"),
])
def test_a_script_with_anything_unknown_in_it_is_left_undecided(old, new):
    assert old in DRAG and system_of_script(DRAG.replace(old, new)) is None


def test_other_tools_solve_no_system():
    assert system_of_call("calcula_run_python", {"code": "print(1)"}) is None and system_of_call("physis_calc", {"x": 1}) is None


# Comparing -------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("run, answer", [
    ("drag", K + r"$$\dot{v}_x=-\frac{k}{m}v_x\sqrt{v_x^2+v_y^2},\qquad \dot{v}_y=-g-\frac{k}{m}v_y\sqrt{v_x^2+v_y^2}$$"),
    ("drag", K + r"$$\ddot{x}=-\frac{k}{m}\dot{x}\sqrt{\dot{x}^2+\dot{y}^2}$$"),
    ("drag", K + SPEED + r"m\,\dot v_x=-k\,v\,v_x$$"),
    ("prey", r"$$x' = 1.4x-0.45xy,\qquad y'=y(0.3x-1.2)$$"),
    ("prey", r"$$\frac{dx}{dt} = x(1.4-0.45y)$$"),
    ("prey", r"The conserved quantity is $$H(x,y)=0.3x-1.2\ln x+0.45y-1.4\ln y$$"),
    ("pendulum", r"$$\ddot{\theta}=-\frac{9.81}{0.7}\sin\theta-0.05\,\dot\theta|\dot\theta|$$"),
    ("pendulum", r"$$\dot\theta=\omega,\qquad \dot\omega=-14.0143\sin\theta-0.05\,\omega|\omega|$$"),
])
def test_the_same_physics_in_another_form_is_accepted(run, answer):
    rows = compared_equations(answer, RUNS[run])
    assert rows and all(r["same"] for r in rows)  # decided, not only unreported


@pytest.mark.parametrize("run, answer, kind", [
    ("drag", K + SPEED + r"\dot{v}_x=-k\,v\,v_x$$", "equation"),  # the live answer: the mass is missing
    ("drag", K + SPEED + r"\dot{v}_y=+g-\frac{k}{m}\,v\,v_y$$", "equation"),
    ("drag", K + r"$$\dot{v}_x=-\frac{k}{m}v_x^2$$", "equation"),
    ("drag", K + r"$$\dot{v}_y=-g-k\,v_y\sqrt{v_x^2+v_y^2}$$", "equation"),  # the drag is far smaller than g here
    ("prey", r"$$x' = 1.4x-0.54xy$$", "equation"),
    ("prey", r"$$\frac{dy}{dt} = 0.3xy+1.2y$$", "equation"),
    ("prey", "The system has the conserved quantity\n\n" + r"$$H(x,y)=0.3\ln x-0.45x+1.4\ln y-1.2y.$$", "conserved"),  # live
    ("pendulum", r"$$\ddot{\theta}=-\frac{9.81}{0.7}\sin\theta-0.05\,\dot\theta$$", "equation"),
    ("pendulum", r"$$\ddot{\theta}=-\frac{9.81}{0.7}\theta-0.05\,\dot\theta|\dot\theta|$$", "equation"),
])
def test_changed_physics_is_reported(run, answer, kind):
    [found] = other_equations(answer, RUNS[run])
    assert found["kind"] == kind and found["ran"].startswith("d(")


@pytest.mark.parametrize("run, answer", [
    ("drag", r"$$\dot{v}_x=-\beta\,v_x$$"),  # nobody says what beta is
    ("drag", r"Without drag the equation is $$\dot{v}_y=-g$$"),
    ("prey", r"The predators peak when $y'=0$, at $x=1.2/0.3=4$."),
    ("pendulum", r"For small angles, if $\sin\theta\approx\theta$, one would have $$\ddot\theta=-14.0\,\theta$$"),
    ("pendulum", r"The energy is not conserved: $$E=\frac12\omega^2-14.0143\cos\theta$$"),
    ("pendulum", r"$$\dot\theta(0)=0,\qquad \theta(0)=2.26893\ \text{rad}$$"),
])
def test_what_cannot_be_decided_is_not_reported(run, answer):
    assert compared_equations(answer, RUNS[run]) == []


def test_a_question_without_a_simulation_has_no_such_check():
    assert other_equations(r"$$x' = 7x$$", {}) == [] and other_equations("", RUNS["prey"]) == []


def test_the_verifier_sends_the_working_back_and_keeps_the_result():
    report = TribosVerifier().verify_response("", K + SPEED + r"\dot{v}_x=-k\,v\,v_x$$", RUNS["drag"])
    [defect] = [d for d in report.defects if "working does not lead" in d.description]
    assert defect.severity.name == "MAJOR" and defect.suggested_correction.startswith("Keep the result.")
    assert "k = 0.00202044" in defect.suggested_correction


def test_the_writer_gets_the_equations_that_ran():
    data = {"confirmed_results": [{"quantity": "range", "value": 77.293, "unit": "m", "from": "n1"}],
            "equations": [system_of_script(DRAG, "n1").to_dict()]}
    run = SimpleNamespace(tool_results={"loop": ToolResult(success=True, tool_name="engineering_loop", data=data)},
                          execution_artifacts={"engineering_loop": {"answered": True, "simulation": True}}, agent_state=None)
    [note] = codeact_stage.simulation_note(run)
    assert "The run solved d(x)/dt = vx" in note and "k = 0.00202044" in note


# Values of a state -----------------------------------------------------------------------------------------------------
def _state_defects(answer, run):
    return [d.description for d in TribosVerifier().verify_response("", answer, RUNS[run]).defects if "state variable" in d.description]


@pytest.mark.parametrize("run, answer", [
    ("pendulum", r"It starts at $theta(0)=130^\circ=2.26893\ \text{rad}$."),
    ("pendulum", r"It starts at theta(0) = 130° from the vertical."),
    ("prey", r"The largest value is reached at $x=1.2/0.3=4$."),
    ("prey", "It is reached at x = 0.3*13.4 = 4 and x = 2**2 = 4."),
    ("prey", r"The invariant is $H(x,y)=0.3x-1.2\ln x+0.45y-1.4\ln y$."),
])
def test_an_expression_or_an_angle_in_degrees_is_no_wrong_value(run, answer):
    assert _state_defects(answer, run) == []


@pytest.mark.parametrize("run, answer", [
    ("pendulum", "It starts at theta(0) = 100° from the vertical."),
    ("pendulum", "The final value is theta = 2.1 rad."),
    ("prey", "The largest value of y is y = 9.4."),
    ("prey", "The largest value of y is y = **9.4**."),
    ("prey", "The largest value of y is y = **9.4** (at the peak)."),
    ("prey", "The largest value of y is y = *9.4* and x = 4."),
])
def test_a_wrong_value_is_still_reported(run, answer):
    assert _state_defects(answer, run)


# The sign of a standard state ------------------------------------------------------------------------------------------
def test_a_standard_state_is_a_name_and_no_angle():
    assert str(parse_latex(r"P^\circ")) == str(parse_latex(r"P^{\circ}")) != str(parse_latex("P"))
    assert parse_latex(r"P_A^\circ") == parse_latex(r"P^\circ_A")
    answer = r"With $P^\circ = 53300\ \mathrm{Pa}$ and $P = 51500\ \mathrm{Pa}$: $$\frac{53300-51500}{53300}=0.0337711$$"
    assert not audit_answer(answer, "").failed
    assert audit_answer(r"$\sin 30^\circ = 0.7$", "").failed


# The second solution ---------------------------------------------------------------------------------------------------
PLATE = "A plate at 240 °C is cooled by a fluid at 35 °C with h = 450 W/(m²·K). What is its temperature in °C after 5 minutes?"


def _solve(monkeypatch, *programs):
    asked = []

    async def ask(_run, _system, messages, **_k):
        asked.append(messages)
        return f"```python\n{programs[min(len(asked), len(programs)) - 1]}\n```"

    monkeypatch.setattr("tribos.agents.orchestration.llm_call.ask", ask)
    monkeypatch.setattr("tribos.agents.orchestration.llm_call.budget_admits", lambda *_a: True)
    run = SimpleNamespace(clean_query=PLATE, resolved_query=PLATE, query=PLATE, synthesis_model="m")
    return asyncio.run(second_solve.solve_from_question(run)), asked


def test_a_program_that_returns_a_given_number_is_asked_once_more(monkeypatch):
    second, asked = _solve(monkeypatch, 'print("RESULT:", 35 + 205 * sum([]), "°C")', 'print("RESULT:", 159.59, "°C")')
    assert "159.59" in second.text and len(asked) == 2 and "returned 35 °C, which the question gives" in str(asked[1][-1])


def test_a_result_that_equals_a_given_number_twice_stands(monkeypatch):
    second, asked = _solve(monkeypatch, 'print("RESULT:", 35.0, "°C")')
    assert "35.0" in second.text and len(asked) == 2


def _finished(monkeypatch, answer, second):
    async def nothing(*_a, **_k):
        return None

    query = "The vapour pressure falls from 53.3 kPa to 51.5 kPa. Calculate the molar mass in g/mol."
    run = SimpleNamespace(query=query, clean_query=query, resolved_query=query, candidate_response=answer, emit=nothing, send=nothing,
                          agent_options={}, ctx=SimpleNamespace(evidence_need=None, scope="research"), tool_results={}, agent_state=None,
                          execution_artifacts={}, verification_report=VerificationReport(passed=True, verification_score=1.0, fully_verified=True))

    async def go():
        async def solved():
            return second_solve.Second(second, "x = 1")
        await second_solve.finish(run, asyncio.create_task(solved()))

    asyncio.run(go())
    return run.verification_report


def test_a_contradicted_result_keeps_no_full_score(monkeypatch):
    near = _finished(monkeypatch, r"$$\boxed{84.9\ \text{g/mol}}$$", r"\boxed{87.891 g/mol}")
    far = _finished(monkeypatch, r"$$\boxed{84.9\ \text{g/mol}}$$", r"\boxed{12.1 g/mol}")
    assert [r.verification_score for r in (near, far)] == [second_solve.CONTRADICTED_SCORE] * 2 and not near.fully_verified
    assert "differ by 3.5%" in near.final_answer["detail"] and "At least one of the two is wrong" in far.final_answer["detail"]
    same = _finished(monkeypatch, r"$$\boxed{84.9\ \text{g/mol}}$$", r"\boxed{84.92 g/mol}")
    assert same.verification_score == 1.0 and same.final_answer["state"] == "agrees"


def test_a_small_term_is_compared_where_the_run_has_a_state_for_it():
    """One of the sphere's runs had "speed" as a state: the terms differ in form, and gravity hid the wrong drag."""
    from tribos.verify import run_equations as R

    flow = R._Flow(R.System({"vx": "-k*speed*vx", "vy": "-g - k*speed*vy", "speed": "sqrt(vx**2 + vy**2)"}, {"k": 0.00202, "g": 9.81}), {})
    vx, vy, speed = (next(s for s in flow.rhs if str(s) == n) for n in ("vx", "vy", "speed"))
    assert flow.same(-9.81 - 0.00202 * speed * vy, -9.81 - 0.00242 * vy * (vx**2 + vy**2)**0.5) is False
    assert flow.same(2.0 * vx * (vy + 1), 2.0 * vx * vy + 2.0 * vx) is True


REACTOR = _ran({"rhs": {"CA": "-A*exp(-E/(R*T))*CA", "T": "(15000*A*exp(-E/(R*T))*CA - 4000*(T - 300))/4.0e6"}, "initial_state": {"CA": 2000.0, "T": 320.0},
                "t_span": [0.0, 60.0], "parameters": {"A": 8.4e9, "E": 68494.0, "R": 8.314}})
FIRST_ORDER = r"""the rate constant is $k_1=0.0555\ \mathrm{min^{-1}}$ and $k_2=k_1/4$, so

$$\dot C_A=-k_1C_A,\quad \dot C_B=k_1C_A-k_2C_B.$$"""


@pytest.mark.parametrize("words, reported", [
    (r"At constant $320\ \mathrm{K}$ ", False), ("For isothermal operation ", False), (r"With the temperature held at $47\ ^\circ C$ ", False),
    ("For the reactor above ", True), ("At a constant volume ", True), ("With the pressure kept at 5 bar ", True)])
def test_a_part_at_a_constant_temperature_is_another_system_than_the_run(words, reported):
    """A question of ten parts: one simulated the runaway, another asked for the yield at a constant temperature."""
    answer = words + FIRST_ORDER.replace("so\n\n", "so ")
    assert bool(other_equations(answer, REACTOR)) is reported
    assert bool(other_equations(words + FIRST_ORDER, REACTOR)) is reported


@pytest.mark.parametrize("above, reported", [
    ("### f. The reactor is kept at a constant 320 K\n\nWe need the yield. ", False), ("At constant $T$, $k_1=k(320)$. Start with $C_B(0)=0$. ", False),
    ("The jacket temperature is held at 300 K. We start with $C_B(0)=0$. ", True),
    ("### e. The reactor at a constant 320 K\n\nDone.\n\n### f. The reactor\n\n", True)])
def test_the_temperature_can_be_held_in_an_earlier_sentence_of_the_same_part(above, reported):
    assert bool(other_equations(above + "Here " + FIRST_ORDER, REACTOR)) is reported


def test_an_isothermal_system_is_still_compared_with_an_isothermal_run():
    run = _ran({"rhs": {"CA": "-k*CA"}, "initial_state": {"CA": 1.0}, "t_span": [0.0, 10.0], "parameters": {"k": 0.2}})
    assert other_equations(r"For isothermal operation $$\dot C_A=-0.3\,C_A.$$", run) and not other_equations(r"For isothermal operation $$\dot C_A=-0.2\,C_A.$$", run)


@pytest.mark.parametrize("again, status", [("0.05556", "passed"), ("0.05656", "failed"), ("0.0561", "failed")])
def test_a_number_that_was_worked_out_and_is_written_again_stands(again, status):
    """A = 8.4e9 has two digits, so the formula gives 0.05547: the first line was accepted, and "With k_1 = 0.05556" below it was not."""
    answer = (r"With $A=8.4\times 10^9$, $E_a=68494$ and $R=8.314$ the constant is $k_1=A\exp(-E_a/(R\times 320))\approx 0.05556\ \mathrm{min^{-1}}$." + "\n\n"
              rf"With $k_1={again}\ \mathrm{{min^{{-1}}}}$ the time is $t=33.27\ \mathrm{{min}}$.")
    claims = [c for c in audit_answer(answer, "Find the time in minutes for E = 68.494 kJ/mol at 320 K.", {}).claims if c.text.startswith("k_1=")]
    assert [c.status for c in claims] == ["passed", status]


def test_a_symbol_with_a_new_value_in_between_is_not_covered_by_the_old_one():
    answer = (r"$k_1=2\times 0.02778\approx 0.0556$. " + "\n\n" + r"Later $k_1=3\times 0.02778\approx 0.0556$.")
    assert [c.status for c in audit_answer(answer, "Compute the constant.", {}).claims][-1] == "failed"
