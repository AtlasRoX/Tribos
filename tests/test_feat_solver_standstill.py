"""An integration ends at its condition, and one that stands still says where instead of running into a time limit."""

from __future__ import annotations

import math
import time
from types import SimpleNamespace

import pytest

from tribos.dynamis import stepping
from tribos.dynamis.engine import dynamis_simulate_ode

# A draining, heated tank. It is empty at 1273.9 s, where sqrt(h) and 1/h end.
TANK = {
    "rhs": {"h": "-Cd*a*sqrt(2*g*h)/A", "T": "(P - UA*(T - Ta))/(rho*A*h*c)"},
    "initial_state": {"h": 1.49932307, "T": 26.74105533},
    "parameters": {"Cd": 0.62, "a": 3.5e-4, "g": 9.81, "A": 0.5, "P": 6e4, "UA": 150.0, "Ta": 20.0, "rho": 1000.0, "c": 4186.0},
}


@pytest.mark.parametrize("method", ["RK45", "RK23", "DOP853", "Radau", "BDF", "LSODA"])
def test_nothing_is_integrated_beyond_the_condition(method):
    started = time.monotonic()
    data = dynamis_simulate_ode(**TANK, t_span=(0.0, 3600.0), method=method, stop_when="h - 0.3")
    k = 0.62 * 3.5e-4 * math.sqrt(2 * 9.81)
    drained = 2 * 0.5 / k * (math.sqrt(1.49932307) - math.sqrt(0.3))
    assert data["stopped"]["t"] == pytest.approx(drained, rel=1e-5)
    assert data["summary"]["T"]["final"] == pytest.approx(55.24295, rel=1e-5)
    assert time.monotonic() - started < 20


def test_a_run_that_stands_still_says_where_and_what_to_do():
    with pytest.raises(stepping.IntegrationStopped) as refused:
        dynamis_simulate_ode(**TANK, t_span=(0.0, 3600.0), method="RK45")
    said = str(refused.value)
    assert "stands still at t = 1273.9" in said and "of 3600" in said and "more time does not help" in said
    assert "h is nearly zero there" in said and "stop_when" in said


@pytest.mark.parametrize("stop", [None, "h - 0.3"])
def test_equations_without_a_value_at_the_start_are_refused_at_once(stop):
    with pytest.raises(ValueError, match="equation of h has no real, finite value at the start"):
        dynamis_simulate_ode(rhs={"h": "sqrt(-h)"}, initial_state={"h": 1.0}, t_span=(0.0, 10.0), stop_when=stop)


def test_the_time_limit_stops_the_calculation_itself(monkeypatch):
    monkeypatch.setattr(stepping, "time_limit", lambda: 0.2)
    with pytest.raises(stepping.IntegrationStopped, match="time limit, at t = .* of 1e\\+06"):
        dynamis_simulate_ode(rhs={"x": "v", "v": "-x"}, initial_state={"x": 1.0, "v": 0.0}, t_span=(0.0, 1e6))


def test_a_long_run_that_moves_on_is_not_stopped():
    data = dynamis_simulate_ode(rhs={"x": "v", "v": "-x"}, initial_state={"x": 1.0, "v": 0.0}, t_span=(0.0, 1500.0))
    assert data["solver"]["internal_steps"] > stepping.BLOCK
    assert data["summary"]["x"]["final"] == pytest.approx(math.cos(1500.0), abs=1e-3)


def test_a_condition_that_is_zero_at_the_start_is_met_when_it_is_zero_again():
    data = dynamis_simulate_ode(rhs={"y": "v", "v": "-9.81"}, initial_state={"y": 0.0, "v": 10.0}, t_span=(0.0, 50.0), stop_when="y")
    assert data["stopped"]["t"] == pytest.approx(2 * 10 / 9.81, rel=1e-9)


@pytest.mark.asyncio
async def test_a_stage_call_gives_the_client_the_time_of_the_stage(monkeypatch):
    from tribos.agents.orchestration import llm_call

    seen: dict[str, object] = {}

    class Model:
        async def ainvoke(self, _chat):
            return SimpleNamespace(content="ok")

    def get_llm(**kwargs):
        seen.update(kwargs)
        return Model()

    monkeypatch.setattr(llm_call, "orchestrator_module", lambda: SimpleNamespace(get_llm=get_llm, _edit_llm_kwargs=lambda _n: {}))
    run = SimpleNamespace(agent_state=None, synthesis_model="m", model_name="m", api_key=None)
    assert await llm_call.ask(run, "s", "q") == "ok"
    assert seen["timeout"] == llm_call.DEFAULT_TIMEOUT_S == 240.0
