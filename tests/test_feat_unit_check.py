"""In a live run of 2026-12-27 a reactor's energy balance was solved without its concentration: 300.002 K instead of 319.18 K,
and a second integration agreed. The units of an equation are now checked before it is solved."""

from __future__ import annotations

import asyncio
import json

import pytest

from tests.agentic_fakes import ScriptedLLM
from tests.test_agentic_planning import _ctx, _phase, _plan, make_state
from tribos.agentic.budget import RunBudget
from tribos.agentic.engineering_loop import EngineeringLoopPhase
from tribos.agentic.tool_retrieval import tool_card
from tribos.agents.stem_evidence import render_dynamis
from tribos.dynamis.engine import dynamis_simulate_ode, inline_definitions
from tribos.dynamis.unit_check import (
    DISAGREE,
    NOT_STATED,
    UnitsDisagree,
    check_units,
    parse_unit,
    quantities_of_one,
    states_units,
    unstated_units,
)
from tribos.tools.registry import get_tool_registry

QUESTION = ("A well-mixed batch reactor of constant volume 1.0 m³ runs the first-order reaction A → B. The initial concentration is 4000 "
            "mol/m³, k = A0 exp(-E/(R T)) with A0 = 2.0e9 1/s and E = 75 kJ/mol. The heat of reaction is -60 kJ/mol, the heat capacity 4.0e6 "
            "J/(m³ K). A jacket at 300 K removes heat with UA = 4.0 kW/K. Find the maximum temperature.")
LIVE = {  # the call of the live run, with the units of its parameters
    "rhs": {"X": "k0*exp(-E/(R*T))*(1-X)", "T": "((-dH)*k0*exp(-E/(R*T))*(1-X) - UA*(T-Tc))/rhoCp"},
    "initial_state": {"X": 0.0, "T": 300.0}, "t_span": [0.0, 20000.0], "method": "RK45", "stop_when": "X - 0.9",
    "parameters": {"k0": 2.0e9, "E": 75000.0, "R": 8.314, "dH": -60000.0, "UA": 4000.0, "Tc": 300.0, "rhoCp": 4.0e6},
    "units": {"X": "-", "T": "K", "t": "s", "k0": "1/s", "E": "J/mol", "R": "J/(mol K)", "dH": "J/mol", "UA": "W/K", "Tc": "K",
              "rhoCp": "J/(m³ K)"},
}
RIGHT = {**LIVE, "rhs": {**LIVE["rhs"], "T": "((-dH)*CA0*V*k0*exp(-E/(R*T))*(1-X) - UA*(T-Tc))/(rhoCp*V)"},
         "parameters": {**LIVE["parameters"], "CA0": 4000.0, "V": 1.0}, "units": {**LIVE["units"], "CA0": "mol/m3", "V": "m^3"}}


def _refusal(rhs, units, parameters=(), definitions=None):
    with pytest.raises(UnitsDisagree) as error:
        check_units(rhs, units, dict.fromkeys(parameters, 1.0), definitions)
    assert str(error.value).startswith(DISAGREE)
    return str(error.value)


def test_the_equation_of_the_live_run_is_refused_and_the_right_one_is_solved():
    with pytest.raises(UnitsDisagree) as error:
        dynamis_simulate_ode(**LIVE)
    assert "is in J/mol/s, but UA*(T - Tc) is in W" in str(error.value) and "in mol, or divide UA*(T - Tc) by it" in str(error.value)
    data = dynamis_simulate_ode(**RIGHT)
    assert data["extrema"]["T"]["dense_max"] == pytest.approx(319.1822, abs=1e-3)
    assert data["stopped"]["t"] == pytest.approx(3569.486, abs=0.01)
    assert data["unit_check"] == {"status": "checked", "equations": 2, "decided": 2, "undecided": []}
    assert '<unit_check status="checked"' in "".join(render_dynamis(type("R", (), {"data": data, "tool_name": "d"})()))


def test_the_refusal_says_which_side_lacks_which_factor():
    """The planner left out the volume of 1 m³, and after "a factor is missing" it multiplied the wrong term by it."""
    rhs = {"T": "((-dH)*CA0*k0*exp(-E/(R*T))*(1-X) - UA*(T-Tc))/rhoCp"}
    says = _refusal(rhs, RIGHT["units"], RIGHT["parameters"])
    assert "Multiply -dH*CA0*k0*exp(-E/(R*T))*(1 - X) by a quantity in m^3, such as V, or divide UA*(T - Tc) by it." in says
    assert "a quantity whose value is 1" in says
    assert "Divide the right-hand side by a quantity in kg, such as m." in _refusal({"x": "v", "v": "-c*v - k*x"}, MSD, "ck")
    says = _refusal({"x": "v/L"}, {"x": "m", "v": "m/s", "t": "s", "L": "m"}, ["L"])
    assert "Multiply the right-hand side by a quantity in m, such as x or L." in says


MSD = {"x": "m", "v": "m/s", "t": "s", "c": "N s/m", "k": "N/m", "m": "kg"}


@pytest.mark.parametrize("rhs, units, parameters, says", [
    ({"x": "v", "v": "-c*v - k*x"}, MSD, "ck", "dv/dt is in m/s^2, but the right-hand side is in N"),
    ({"x": "v", "v": "(-c*x - k*x)/m"}, MSD, "ckm", "c*x"),
    ({"T": "-k*(T-Ta)"}, {"T": "°C", "Ta": "°C", "t": "s", "k": "1/min"}, ["k", "Ta"], "factor of 60"),
    ({"X": "k*exp(-E/(R*T))*(1-X)"}, {"X": "1", "t": "s", "k": "1/s", "E": "kJ/mol", "R": "J/(mol*K)", "T": "K"}, "kERT", "which is 1000 and not 1"),
    ({"X": "k*exp(-E/(R*T))*(1-X)"}, {"X": "1", "t": "s", "k": "1/s", "E": "J/mol", "R": "J/(mol*K)", "T": "°C"}, "kERT", "that temperature in K"),
    ({"T": "-a*(T**4 - Ts**4)"}, {"T": "degC", "Ts": "degC", "t": "s", "a": "1/(s K^3)"}, ["a", "Ts"], "raised to a power"),
    ({"th": "w", "w": "-(g/L)*sin(th)"}, {"th": "deg", "w": "deg/s", "t": "s", "g": "m/s²", "L": "m"}, "gL", "the argument th of sin"),
    ({"V": "(Vs-V)/(R*C)"}, {"V": "V", "Vs": "V", "R": "kΩ", "C": "µF", "t": "s"}, ["Vs", "R", "C"], "factor of 1000"),
])
def test_what_the_units_rule_out_is_refused(rhs, units, parameters, says):
    assert says in _refusal(rhs, units, parameters)


@pytest.mark.parametrize("rhs, units, parameters, definitions", [
    ({"x": "v", "v": "(F0*cos(w*t) - c*v - k*x)/m"}, {**MSD, "F0": "N", "w": "rad/s"}, ["F0", "w", "c", "k", "m"], None),
    ({"x": "vx", "vx": "-0.5*rho*Cd*A*speed*vx/m"}, {"x": "m", "vx": "m/s", "t": "s", "rho": "kg/m^3", "Cd": "1", "A": "m2", "m": "kg"},
     ["rho", "Cd", "A", "m"], {"speed": "sqrt(vx**2 + vx**2)"}),
    ({"T": "(P - eps*s*A*(T^4 - Ts^4))/(m*c)"},
     {"T": "K", "Ts": "K", "t": "s", "P": "W", "eps": "-", "s": "W/m²/K⁴", "A": "m²", "m": "kg", "c": "J/kg/K"},
     ["P", "eps", "s", "A", "Ts", "m", "c"], None),
    ({"X": "mu*S/(Ks+S)*X", "S": "-mu*S/(Ks+S)*X/Y"}, {"X": "g/L", "S": "g/L", "t": "h", "mu": "1/h", "Ks": "g/L", "Y": "g/g"},
     ["mu", "Ks", "Y"], None),
    ({"h": "(Q - Cd*a*sqrt(2*g*h))/A"}, {"h": "m", "t": "s", "Q": "m^3/s", "Cd": "-", "a": "m^2", "g": "m/s^2", "A": "m^2"},
     ["Q", "Cd", "a", "g", "A"], None),
    ({"V": "(Vs-V)/(R*C)"}, {"V": "V", "Vs": "V", "R": "kΩ", "C": "µF", "t": "ms"}, ["Vs", "R", "C"], None),
    ({"T": "-k*(T-Ta)"}, {"T": "°C", "Ta": "°C", "t": "min", "k": "min^-1"}, ["k", "Ta"], None),
    ({"y": "v", "v": "-g"}, {"y": "m", "v": "m s^-1", "t": "s", "g": "m·s⁻²"}, ["g"], None),
])
def test_right_equations_are_checked(rhs, units, parameters, definitions):
    assert check_units(rhs, units, dict.fromkeys(parameters, 1.0), definitions)["status"] == "checked"


@pytest.mark.parametrize("rhs, units, status", [
    ({"T": "((-60000.0)*4000.0*k*(1-X) - 4000.0*(T-300.0))/4.0e6"}, {"T": "K", "t": "s", "k": "1/s", "X": "1"}, "not_checked"),
    ({"x": "v", "v": "-4*x"}, {"x": "m", "v": "m/s", "t": "s"}, "partly"),
    ({"T": "-k/60*(T-Ta)"}, {"T": "K", "Ta": "K", "t": "s", "k": "1/min"}, "not_checked"),
    ({"y": "v", "v": "-9.81 - k*v"}, {"y": "m", "v": "m/s", "t": "s", "k": "1/s"}, "partly"),
    ({"S": "-b*S"}, {"S": "people", "t": "day", "b": "1/day"}, "not_checked"),
    ({"y": "2x + if"}, {"y": "m", "t": "s"}, "not_checked"),
    ({"y": "(" * 400 + "y" + ")" * 400}, {"y": "m", "t": "s"}, "not_checked"),
])
def test_what_the_units_cannot_decide_is_reported_and_not_refused(rhs, units, status):
    out = check_units(rhs, units, dict.fromkeys(["k", "Ta", "b", "X"], 1.0))
    assert out["status"] == status and out["undecided"]


def test_a_problem_without_units_is_solved_as_before():
    data = dynamis_simulate_ode(rhs={"x": "v", "v": "-4*x"}, initial_state={"x": 1.0, "v": 0.0}, t_span=(0.0, 1.0))
    assert "unit_check" not in data and check_units({"x": "-x"}, {}) is None
    assert not states_units("Integrate x'' + 4x = 0 from x(0) = 1 for 10 s.") and states_units(QUESTION)


def test_units_are_read_as_people_write_them():
    for text, same in [("m3", "m^3"), ("J/(mol K)", "J/mol/K"), ("s-1", "1/s"), ("N-m", "N*m"), ("m·s⁻¹", "m/s"), ("Ω", "ohm"), ("-", "1")]:
        assert parse_unit(text) == parse_unit(same) is not None, text
    for text in ("J/mol K", "W/m^2*K", "people", "10^3 kg", "__import__('os')", "a" * 80):
        assert parse_unit(text) is None, text


def test_the_missing_units_are_named():
    call = {**LIVE, "units": {"X": "-", "T": "K", "t": "s"}, "definitions": {"q": "UA*T"}, "parameters": {**LIVE["parameters"], "unused": 1.0}}
    assert "Add k0, E, R, dH, UA, Tc, rhoCp to" in unstated_units(call) and "unused" not in unstated_units(call)
    assert "R: J/mol K with brackets" in unstated_units({**LIVE, "units": {**LIVE["units"], "R": "J/mol K"}})
    assert unstated_units(LIVE) == "" and unstated_units({"model_name": "pendulum", "t_span": [0, 1]}) == ""
    card = tool_card(get_tool_registry().get_entry("dynamis_simulate_ode"))
    assert card["args"]["units"]["description"].endswith("nothing is converted.")  # a card holds 160 characters


def _node(args, name="n1"):
    return {"id": name, "tool": "dynamis_simulate_ode", "args": args, "purpose": "the maximum temperature"}


def test_the_planner_corrects_the_call_and_that_costs_no_replan():
    seen, plans = [], [_plan(_node({**LIVE, "units": {"X": "-", "T": "K", "t": "s"}})), _plan(_node(LIVE)), _plan(_node(RIGHT))]

    def planner(_system, user):
        seen.append(user)
        return plans[len(seen) - 1]

    llm = ScriptedLLM({"plan_execute": planner, "plan_join": json.dumps({"decision": "finish", "reason": "ok"})})
    state, steps, _ = make_state(get_tool_registry(), ctx=_ctx(QUESTION), llm=llm, budget=RunBudget(max_replans=1))
    asyncio.run(_phase().run(state))
    art = state.artifacts["agent_plan"]
    assert [n["status"] for n in art["nodes"]] == ["error", "error", "done"] and art["replans"] == 0 and art["unit_corrections"] == 2
    assert NOT_STATED in seen[1] and "k0, E, R, dH, UA, Tc, rhoCp" in seen[1]
    assert "is in J/mol/s, but UA*(T - Tc) is in W" in seen[2] and "a unit in " in seen[2]
    assert "2 failed attempt(s) recovered" in steps[-1]["text"]


def test_a_planner_that_never_states_the_units_gets_its_run_and_the_result_says_so():
    bare = {**RIGHT, "units": None}
    calls = iter([_plan(_node({**bare, "num_points": 200 + i})) for i in range(6)])
    llm = ScriptedLLM({"plan_execute": lambda s, u: next(calls), "plan_join": json.dumps({"decision": "finish", "reason": "ok"})})
    state, _steps, _ = make_state(get_tool_registry(), ctx=_ctx(QUESTION), llm=llm)
    asyncio.run(_phase().run(state))
    assert [n["status"] for n in state.artifacts["agent_plan"]["nodes"]] == ["error", "error", "done"]


def test_the_engineering_loop_reads_the_refusal():
    seen = []

    def model(_system, user):
        seen.append(user)
        return json.dumps([{"calls": [_node(LIVE)]}, {"calls": [_node(RIGHT, "n2")]},
                           {"finish": {"results": [{"quantity": "maximum temperature", "value": 319.182, "unit": "K", "from": "n2"}],
                                       "check": "n2"}}][len(seen) - 1])

    state, _steps, _ = make_state(get_tool_registry(), ctx=_ctx(QUESTION), llm=ScriptedLLM({"engineering_loop": model}))
    asyncio.run(EngineeringLoopPhase().run(state))
    assert "is in J/mol/s, but UA*(T - Tc) is in W" in seen[1]
    assert state.artifacts["engineering_loop"]["results"][0]["value"] == 319.182


def test_a_volume_of_one_may_be_left_out_but_not_the_concentration():
    """In 6 of 8 live plans the first equation left out only the volume of 1.0 m³, which changes no number."""
    ones = quantities_of_one(QUESTION)
    assert ones == {"1 m^3": "m^3"}
    for balance in ("((-dH)*CA0*k0*exp(-E/(R*T))*(1-X) - UA*(T-Tc))/rhoCp", "((-dH)*CA0*V*k0*exp(-E/(R*T))*(1-X) - UA*(T-Tc))/rhoCp"):
        call = {**RIGHT, "rhs": {**RIGHT["rhs"], "T": balance}}
        with pytest.raises(UnitsDisagree):
            dynamis_simulate_ode(**call)
        data = dynamis_simulate_ode(**call, left_out=ones)
        assert data["extrema"]["T"]["dense_max"] == pytest.approx(319.1822, abs=1e-3)
        assert data["unit_check"]["status"] == "checked"
        assert data["unit_check"]["assumed"] == ["dT/dt: 1 m^3 is left out, which changes no number"]
    with pytest.raises(UnitsDisagree):
        dynamis_simulate_ode(**LIVE, left_out=ones)


@pytest.mark.parametrize("question, ones", [
    ("A 1.0 kg block on a spring of 4 N/m moves for 1 s.", {"1 kg": "kg"}),
    (r"The volume is $1.0\ \mathrm{m^3}$.", {"1 m^3": "m^3"}),
    ("A rod 1 m long and 2 cm wide", {}),  # the 2 cm could be the missing length
    ("a concentration of 1.0 mol/m³ at 1 K", {}),
    ("1.0 x 10^3 kg and 1e3 m", {}),
    ("1.5 m^2", {}),
    ("", {}),
])
def test_which_quantities_are_one(question, ones):
    assert quantities_of_one(question) == ones


def test_only_the_question_says_what_may_be_left_out():
    volume_out = {**RIGHT, "rhs": {**RIGHT["rhs"], "T": "((-dH)*CA0*k0*exp(-E/(R*T))*(1-X) - UA*(T-Tc))/rhoCp"}}
    for call, status in ((volume_out, "done"), ({**LIVE, "left_out": {"1 mol": "mol"}}, "error")):
        plans = iter([_plan(_node(call)), "{}", "{}"])
        llm = ScriptedLLM({"plan_execute": lambda s, u, plans=plans: next(plans), "plan_join": json.dumps({"decision": "finish", "reason": "ok"})})
        state, _steps, _ = make_state(get_tool_registry(), ctx=_ctx(QUESTION), llm=llm)
        asyncio.run(_phase().run(state))
        assert [n["status"] for n in state.artifacts["agent_plan"]["nodes"]] == [status]


def test_a_definition_may_be_written_as_a_function_of_what_it_uses():
    """The solver read k(T) as k times T: in live plans of 2026-12-27 the reactor reached 353.9 K instead of 319.2 K."""
    balance = "((-dH)*CA0*V*k(T)*(1-X) - UA*(T-Tc))/(rhoCp*V)"
    call = {**RIGHT, "rhs": {"X": "k(T)*(1-X)", "T": balance}, "definitions": {"k": "k0*exp(-E/(R*T))"}}
    for units in (RIGHT["units"], None):
        data = dynamis_simulate_ode(**{**call, "units": units})
        assert data["extrema"]["T"]["dense_max"] == pytest.approx(319.1822, abs=1e-3)
    assert dynamis_simulate_ode(**call)["unit_check"]["status"] == "checked"
    assert inline_definitions({"x": "f(x, t)*q(x + 1)*s(x)"}, {"f": "g(x)*t", "g": "2*x", "q": "3", "s": "5"}) == {
        "x": "((2*x)*t)*(3)(x + 1)*(5)(x)"}


def test_a_name_before_a_bracket_is_a_factor_as_in_the_solver():
    units = {"y": "m", "t": "s", "k": "1/s"}
    assert check_units({"y": "-k(y)"}, units, {"k": 1.0})["status"] == "checked"
    assert "Multiply" in _refusal({"y": "-k(k)"}, units, ["k"])


ROCKET = {"rhs": {"h": "v", "v": "Thrust/m - g - 0.5*rho*Abs(v)*v*Cd*A/m"},
          "definitions": {"m": "50 - 1.0*t", "rho": "rho0*exp(-h/H)"},
          "parameters": {"Thrust": 2000.0, "Cd": 0.45, "A": 0.0201061929829747, "g": 9.81, "rho0": 1.225, "H": 8500.0},
          "units": {"t": "s", "h": "m", "v": "m/s", "Thrust": "N", "Cd": "1", "A": "m^2", "g": "m/s^2", "rho0": "kg/m^3",
                    "H": "m", "m": "kg"}}


@pytest.mark.parametrize("mass", ["50 - 1.0*t", "50 - t", "50.0 - 1*t", "50 - 1.2*t"])
def test_a_rate_of_exactly_one_does_not_make_the_mass_of_a_rocket_a_time(mass):
    """In a run of 2026-12-30 "50 - 1.0*t" was read as seconds, and the right equation was refused: "Thrust/m is in N/s"."""
    definitions = {**ROCKET["definitions"], "m": mass}
    assert check_units(ROCKET["rhs"], ROCKET["units"], ROCKET["parameters"], definitions)["status"] == "partly"
    inline = {"h": "v", "v": f"Thrust/({mass}) - g"}
    assert check_units(inline, ROCKET["units"], ROCKET["parameters"])["status"] == "partly"


def test_the_rocket_is_solved():
    data = dynamis_simulate_ode(**ROCKET, initial_state={"h": 0.0, "v": 0.0}, t_span=[0.0, 20.0])
    assert data["extrema"]["h"]["dense_max"] == pytest.approx(6025.73, rel=1e-4)
    assert data["extrema"]["v"]["dense_max"] == pytest.approx(577.744, rel=1e-4)


def test_the_stated_unit_of_a_definition_wins_over_a_bare_number_in_it():
    units = {"t": "s", "v": "m/s", "s": "m", "F": "N", "m": "kg", "burnt": "s"}
    assert check_units({"v": "F/m"}, units, {"F": 1.0, "burnt": 1.0}, {"m": "50 - burnt"})["status"] == "not_checked"


def test_a_bare_number_beside_a_state_still_shows_a_wrong_unit():
    units = {"t": "s", "T": "K", "k": "1/min"}
    assert "factor of 60" in _refusal({"T": "k*(T - 300)"}, units, ["k"])
    assert "Thrust/m" in _refusal({"v": "Thrust/m - g"}, {**ROCKET["units"], "m": "s"}, ["Thrust", "m", "g"])
