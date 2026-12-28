"""A false alarm of a check must not cost a right answer: percentages, a second setting of one quantity, runs that were
stopped early, and drafts that change results which nobody judged false."""

from __future__ import annotations

import asyncio
from types import SimpleNamespace

import pytest

from tribos.agents.orchestration import best_of_n as bon
from tribos.agents.orchestration import llm_call
from tribos.tools.registry import ToolResult
from tribos.verify.math_claims import audit_answer
from tribos.verify.verifier import TribosVerifier

QUESTION = "A heater delivers 60 kW. The feed stops at t = 3600 s. Find the heater power for which the water is at 40 °C."


def _failed(text, question=QUESTION):
    return [c.text for c in audit_answer(text, query=question).failed]


@pytest.mark.parametrize("text", [
    r"$$\frac{3.3930}{216.0}\times 100=1.5708\%$$",
    r"$$\frac{3.3930}{216.0}\times 100=1.5708\ \%$$",
    r"$100\times\frac{3.3930}{216.0}=1.5708\%$",
    r"$\frac{50}{200}\times100=25\%$",
    r"$0.25\times100\%=25\%$",
    r"$100(3.36/216)=1.56\%$",
    r"$100\frac{3.36}{216}=1.56\%$",
    r"$(3.36/216)100=1.56\%$",
])
def test_times_hundred_gives_a_percentage(text):
    audit = audit_answer(text, query=QUESTION)
    assert not audit.failed and audit.counts()


@pytest.mark.parametrize("percent", ["15.708", "1.68", "0.015708", "157.08"])
def test_a_wrong_percentage_is_still_wrong(percent):
    assert _failed(r"$$\frac{3.3930}{216.0}\times 100=%s\%%$$" % percent)
    assert _failed(r"$$100(3.3930/216.0)=%s\%%$$" % percent)


def test_the_value_asked_for_does_not_contradict_the_value_given():
    text = ("### 1. Steady state\nThe heater runs at $Q_h=60$ kW.\n\n### 7. Heater power\n"
            "The power for which the water is at 40 °C is $Q_h=28.45$ kW.")
    assert not _failed(text)


def test_two_values_of_one_quantity_in_one_place_are_wrong():
    assert _failed("The heater runs at $Q_h=65$ kW. Then $Q_h=28.45$ kW.")


# --- a run that a condition stopped ---------------------------------------------------------------------------------

def _run(stopped=True, end=1280.78):
    data = {"summary": {"h": {"initial": 0.4, "final": 1.186, "min": 0.4, "max": 1.186},
                        "T": {"initial": 293.15, "final": 299.757, "min": 293.15, "max": 299.757}},
            "t_span": [0.0, end], "units": {"h": "m", "T": "K"}}
    if stopped:
        data["stopped"] = {"when": "h - 1.186 = 0", "t": end}
    return {"d": ToolResult(success=True, tool_name="dynamis_simulate_ode", data=data)}


def _judged(text, run):
    return TribosVerifier()._check_simulation_values(text, run, [], [], [], "How do level and temperature go on?")


LATER = "A second run gives $h(3600)=1.4993$ m. "


def test_a_state_after_the_stop_is_not_judged_by_that_run():
    for text in ("The draining goes on from $h=1.4993$ m.", "The final level is $h=1.4993$ m.", "The steady state is $h=1.5586$ m."):
        assert _judged(LATER + text, _run()) == (0, 0)


def test_a_state_outside_the_run_is_wrong_when_the_answer_names_no_later_time():
    assert _judged("The level goes through $h=1.4993$ m.", _run()) == (0, 1)
    assert _judged("At $h(600)=0.9$ m it rises, later $h=1.4993$ m.", _run())[1] == 1


def test_a_run_that_was_not_stopped_is_judged_as_before():
    assert _judged(LATER + "It goes through $h=1.4993$ m.", _run(stopped=False))[1] == 1


def test_a_wrong_peak_of_a_stopped_run_is_still_wrong():
    assert _judged(LATER + "The peak is $h=1.4993$ m.", _run())[1] == 1


@pytest.mark.parametrize("written", ["$T=20$ °C", r"$T=20\ ^\circ{\rm C}$", r"$T=20^{\circ}\mathrm{C}$", "T = 20 °C"])
def test_celsius_is_not_compared_with_kelvin(written):
    assert _judged(f"The water is at {written} there.", _run()) == (0, 0)


def test_kelvin_is_still_compared():
    assert _judged("The water goes through $T=350$ K.", _run()) == (0, 1)
    assert _judged("The water goes through $T=295$ K.", _run()) == (1, 0)


# --- drafts -----------------------------------------------------------------------------------------------------------

FALSE = [r"\frac {3.3930}{216.0}\times 100=1.5708%."]
DRAFT = (r"The heat lost is $3.3930$ MJ, $\frac{3.3930}{216.0}\times 100=1.5708\%$. The level is $1.4993\ \mathrm{m}$. "
         r"The heater power is $Q=28.4525\ {\rm kW}$.")


def test_a_draft_that_changes_another_result_is_refused():
    assert bon._changes_other_results(DRAFT, DRAFT.replace("28.4525", "47.0806"), FALSE, QUESTION)


@pytest.mark.parametrize("other", [
    DRAFT,
    DRAFT.replace("28.4525", "28.45"),
    DRAFT.replace(r"28.4525\ {\rm kW}", r"28452.5\ \mathrm{W}"),
    DRAFT.replace(r"28.4525\ {\rm kW}", r"2.84525\times10^{4}\ \mathrm{W}"),
    DRAFT + r" The residual is $9.6119\times10^{-4}$ and the check gives $40.00000003$ °C.",
    DRAFT.replace("28.4525", "47.0806").replace("1.5708", "1.6120"),  # corrects the statement judged false
])
def test_other_words_or_a_correction_are_no_reason_to_refuse(other):
    assert not bon._changes_other_results(DRAFT, other, FALSE, QUESTION)


def test_values_are_read_with_unit_and_power_of_ten():
    assert bon._values(r"$2.16\times10^{5}\ \mathrm{J}$ and $3{,}249.27\ {\rm s}\approx 54$ min")[:2] == [(216000.0, "j", 3), (3249.27, "s", 6)]
    assert bon._values(r"$1.2\times10^{400}$") == []


def _best_of_n(monkeypatch, draft, reply):
    async def nothing(*args, **kwargs):
        return None

    class Model:
        def get_llm(self, **kwargs):
            return self

        def _edit_llm_kwargs(self, _model):
            return {"max_tokens": 1000}

        async def ainvoke(self, _messages):
            return SimpleNamespace(content=reply, usage_metadata=None)

    monkeypatch.setattr(llm_call, "orchestrator_module", lambda: Model())
    run = SimpleNamespace(candidate_response=draft, llm_ok=True, synthesis_prompt="p" * 400, system_prompt="s" * 400,
                          synthesis_model="m", model_name="m", api_key=None, tool_results={}, clean_query=QUESTION,
                          resolved_query="", query="", agent_options={"effort_level": "medium"},
                          agent_state=SimpleNamespace(budget=None), execution_artifacts={}, streamed_draft="",
                          send=nothing, emit=nothing)
    asyncio.run(bon.best_of_n(run))
    return run.candidate_response


def test_the_loop_keeps_the_first_draft_when_the_others_change_other_results(monkeypatch):
    first = "Since $2.345 + 2.111 = 4.556$, the sum is known. The power is $28.4525$ kW."
    assert _failed(first)
    keeps_the_error = first.replace("28.4525", "47.0806").replace("4.556$,", "4.456$, not 4.556,")
    assert _best_of_n(monkeypatch, first, keeps_the_error) == first
    corrected = first.replace("4.556", "4.456")
    assert _best_of_n(monkeypatch, first, corrected) == corrected


# --- the start and the end of a feed ----------------------------------------------------------------------------------

TANK = "At t = 0 the water level is 0.40 m. A pump feeds 1.2 L/s until t = 3600 s, then the feed stops. Find the level."


def test_the_start_that_the_question_gives_is_not_wrong():
    after = r"$$h(t)=0.95h_{ss}=1.4807\ \mathrm{m}.$$ Integrating with $h(0)=%s\ \mathrm{m}$ gives $t=3249$ s."
    assert not _failed(after % "0.40", TANK)
    assert _failed(after % "0.70", TANK)


def test_a_start_that_stands_before_the_later_equation_is_not_wrong():
    text = r"$h_{95}=1.4807\ \text{m}$. From $h(0)=%s\ \text{m}$ it gives $h=h_{95}$ at $t=3249.3$ s."
    assert not _failed(text % "0.40", TANK)
    assert _failed(text % "0.70", TANK)


@pytest.mark.parametrize("unit", [r"{\rm %s}", r"\mathrm{%s}", r"\text{%s}"])
def test_minutes_that_round_the_seconds_are_right_in_every_notation(unit):
    text = rf"$$t_{{95\%}}=3249.27\ {unit % 's'}\approx %s\ {unit % 'min'}.$$"
    assert not _failed(text.replace("%s", "54.2"), TANK)
    assert _failed(text.replace("%s", "55.2"), TANK)


def test_a_unit_that_stands_behind_the_formula_belongs_to_the_result():
    text = r"The heater gives $Q_{\mathrm{heater}}t=60\times10^3(3600)=%s$ %s."
    assert not _failed(text % ("216", "MJ"), TANK)
    assert not _failed(text % ("216.0", "MJ"), TANK)
    for value, unit in (("219", "MJ"), ("216", "kJ"), ("216", "in total")):
        assert _failed(text % (value, unit), TANK)


def test_a_feed_that_is_switched_off_does_not_contradict_the_feed():
    for between in ("\n\n### 5. Draining\n", " "):
        text = r"The feed is $Q_{\mathrm{in}}=0.0012\ \mathrm{m^3/s}$." + between + r"After the failure, $Q_{\mathrm{in}}=0$."
        assert not _failed(text, TANK)
    assert _failed(r"The feed is $Q_{\mathrm{in}}=0.0012\ \mathrm{m^3/s}$. The feed is $Q_{\mathrm{in}}=0.0015\ \mathrm{m^3/s}$.", TANK)


def test_a_false_alarm_without_a_telling_number_lets_no_other_result_change():
    draft = r"With $h(0)=0.40\ \mathrm{m}$ the steady temperature is $T_{ss}=26.743\ ^\circ\mathrm{C}$."
    assert bon._changes_other_results(draft, draft.replace("26.743", "27.094"), [r"h(0)=0.40\mathrm{m}"], TANK)
    assert not bon._changes_other_results(draft, draft + " The level rises.", [r"h(0)=0.40\mathrm{m}"], TANK)
