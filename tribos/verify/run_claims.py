"""
Numerical runs: the ones an answer reports although no tool made them, and the results that a run did give.

A model that cannot integrate an equation may still write "integrating numerically (RK4) gives 0.4 rad". The number is
then a guess that reads like a result. Only a tool that can make such a run counts as one: a symbolic step, or the
summary of a phase that integrated nothing, does not.
"""

from __future__ import annotations

import math
import re
from collections.abc import Mapping
from typing import Any

# Tools that can integrate an equation of motion: simulators, solvers on a mesh, and scripts, by the start of their name.
_SIMULATORS = ("dynamis_simulate", "dynamis_parameter_scan", "dynamis_optimize", "dynamis_fit", "dynamis_solve_pde",
               "dynamis_monte_carlo", "calcula_run", "analysis_run", "codeact", "continuum_run", "physis_wolfram", "oderun", "sandbox")
# Tools that solve an equation or a definite integral numerically, which is no integration in time.
_SOLVERS = ("axiom", "dynamis", "physis_engineering_calc")
_MATH_SUMMARY = "agent.math_agent."  # the outcome of the mathematics phase; its own tool calls are recorded separately
# Methods that only a program carries out. Not Euler or Heun, whose few steps are also done by hand, nor Rosenbrock's function.
_BY_NAME = (r"\b(?:RK4|RK23|RK45|DOP853|LSODA|Tsit5|Vern[6-9]|SSP[34]3|ESDIRK43|TR-?BDF2|Rosenbrock23|Rodas(?:4|5P)|PEFRL4?|Yoshida6|"
            r"BlanesMoan[46]|KahanLi8|GaussLegendre[46])\b|(?<!Gauss[-–\u2010\u2011 ])\bRadau\b(?![- ](?:quadrature|rule|nodes?|points?|weights?|formula)\b)")
# What is worked out by hand about a method that is named: its tableau, its stability, one step of it, a rule for an integral.
_ABOUT_A_METHOD = re.compile(r"\bby hand\b|\bquadrature\b|\bstability\b|\btableau\b|\border conditions?\b|"
                             r"\b(?:one|a single|the first|1|two|2) steps?\b(?! (?:size|control))", re.I)
_NAMED = re.compile(_BY_NAME, re.I)
_IN_TIME = re.compile(_BY_NAME + r"|Runge|solve_ivp|\bsimulat", re.I)
_INTEGRAL = re.compile(r"\bintegrat", re.I)
_RUN = re.compile(
    r"\bnumerical(?:ly)?[- ](?:integrat|solv|simulat|solution)\w*|\b(?:integrat|solv|simulat)\w*\b[^.!?\n]{0,60}?\bnumerically\b|"
    + _BY_NAME + r"|\bRunge[-–\u2010\u2011 ]Kutta\b|\bsolve_ivp\b", re.I)
_RESULT = re.compile(r"\b(?:gives?|gave|yields?|yielded|shows?|results? in|returns?|obtain(?:ed|s)?|we (?:get|find)|produces?)\b", re.I)
# In the same clause before the run: advice, a method that could be used, or an open admission. No claim of a run.
_NOT_DONE = re.compile(r"\b(?:can|could|should|would|must|may|might|needs?|requires?|if|not|cannot|without|no)\b|n't\b", re.I)
_SOURCE = re.compile(r"\bet al\b|\]\(|\[\d", re.I)  # somebody else's run


# What a tool result repeats from its input or says about the run itself; none of it is a result.
_NOT_A_RESULT = {
    "spec", "parameters", "initial_state", "initial", "t_span", "args", "inputs", "code", "solver", "rtol", "atol", "units", "t",
    "trajectories", "conserved_check", "runtime_manifest", "policy", "reproducibility_bundle", "downloads", "figures", "validation",
    "exit_code", "seconds", "cross_check", "second_run", "steps", "ok_cells", "stderr", "error", "job_id", "canonical_id",
    "equations", "lengths",
    "question", "final",  # of a Python session: the question's own numbers, and the model's words about the output
}
_PRINTED = re.compile(r"(?<![\w.])[-+]?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?(?![\w.]*\w)")
_MAX_LIST, _MAX_PRINTED = 12, 40  # a longer series holds a number near almost any value
_TO_METRES = {"m": 1.0, "cm": 1e-2, "mm": 1e-3}
_LENGTH = re.compile(r"(?<![\w.])(?P<value>\d+(?:\.\d+)?)\s*\$?\s*(?P<unit>mm|cm|m)(?![\w/^²³·*]|\s*[\^/])")
# A length that is named only to say that it is another one: a point on the way, or the reading that was not taken.
_OTHER_LENGTH = re.compile(r"\b(?:not|instead|rather|misread\w*|halfway|midway|quarter)\b", re.I)
_POINT = re.compile(r"(?:(?<![\w\\])[xyzr]\s*=|\bat)\s*\$?\s*$")  # "at x = 0.02 m the plate is at 144.7 °C"
_FORMULA = re.compile(r"\\(?:sum|int|exp|sqrt|sin|cos|tan|ln|log|lambda|d?frac)\b|\be\s*\^|\bexp\b")
_CONVERSIONS = (1.0, 60.0, 3600.0, 1 / 60.0, 1 / 3600.0, *(10.0 ** n for n in (-9, -6, -3, -2, -1, 1, 2, 3, 6, 9)))
_MIN_DIGITS = 3  # fewer digits agree with some number of a run by chance


def _succeeded(tool_results: Mapping[str, Any] | None) -> list[tuple[str, str, Any]]:
    return [(str(key), str(getattr(res, "tool_name", "") or key), getattr(res, "data", None))
            for key, res in (tool_results or {}).items() if getattr(res, "success", False)]


def _numbers(data: Any, depth: int = 0) -> list[float]:
    """The results in a tool's data: no inputs, no settings and no long series."""
    if isinstance(data, bool) or data is None or depth > 6:
        return []
    if isinstance(data, (int, float)):
        return [float(data)]
    if isinstance(data, str):
        found = _PRINTED.findall(data)
        return [float(x) for x in found] if len(found) <= _MAX_PRINTED else []
    if isinstance(data, Mapping):
        return [x for k, v in data.items() if str(k) not in _NOT_A_RESULT for x in _numbers(v, depth + 1)]
    if isinstance(data, (list, tuple)) and len(data) <= _MAX_LIST:
        return [x for v in data for x in _numbers(v, depth + 1)]
    return []


def _is_given(digits: str, power: int, given: list[float]) -> bool:
    """One of the given numbers rounds to the number as it is written, which has enough digits to tell."""
    digits = digits.replace("−", "-")
    if len(re.sub(r"\D", "", digits).lstrip("0")) < _MIN_DIGITS:
        return False
    half_step = 0.501 * 10.0 ** (power - len(digits.partition(".")[2]))
    return any(abs(float(digits) * 10.0 ** power - g) <= half_step for g in given)


def result_of_a_run(answer: str, question: str, tool_results: Mapping[str, Any] | None) -> bool:
    """The final result of the answer is a number that a simulation or script of this run gave, to the digits stated."""
    from .answer_match import boxed, results

    given = [x for _key, name, data in _succeeded(tool_results) if name.startswith(_SIMULATORS) for x in _numbers(data)]
    if not given:
        return False
    asked = _numbers(question)
    end = boxed(answer)
    lead = next((p for p in re.split(r"\n\s*\n", (answer or "").strip()) if p.strip()), "")
    stated = results(end) if end else [r for s in re.split(r"(?<=[.!?])\s+", lead) for r in results(s)]
    confirmed = False
    for digits, power, _unit in stated:
        if float(digits.replace("−", "-")) * 10.0 ** power in asked:
            continue  # a number of the question, repeated
        if not _is_given(digits, power, given):
            return False
        confirmed = True
    return confirmed


def confirmed_values(tool_results: Mapping[str, Any] | None) -> list[tuple[str, float, str]]:
    """(quantity, value, unit) that the engineering loop confirmed as the result of the question."""
    out = []
    for _key, name, data in _succeeded(tool_results):
        rows = data.get("confirmed_results") if name == "engineering_loop" and isinstance(data, Mapping) else None
        for row in rows or []:
            value = row.get("value") if isinstance(row, Mapping) else None
            if isinstance(value, (int, float)) and not isinstance(value, bool):
                unit = str(row.get("unit") or "")
                out.append((str(row.get("quantity") or "result")[:120], float(value), "" if unit in ("1", "-", "none", "dimensionless") else unit))
    return out


_AT_A_POINT = re.compile(r"\$?\b[A-Za-z]\w*\s*=\s*0\b(?![.,]\d)\$?")  # "returns to $y=0$" says where, and is no result


_AT_A_MOMENT = re.compile(r"(?:\$?\bt\s*=\s*\$?|\b(?i:integrat|simulat|solv)\w*\s+(?:up\s+to|to|until|over|for)\b\s*\$?)\s*(?P<value>\d+(?:\.\d+)?)\s*\$?(?:\\[,;: ])*\s*(?:\\(?:mathrm|text)\{\s*)?s\b\}?\$?")


def _without_moments(text: str, tool_results: Mapping[str, Any] | None) -> str:
    """The sentence without "at t = 20 s" where a simulation in seconds started, ended or was read at that time: it says when."""
    known = [float(x) for _key, name, data in _succeeded(tool_results)
             if name == "dynamis_simulate_ode" and isinstance(data, Mapping) and (data.get("units") or {}).get("t") == "s"
             for x in (*(data.get("t_span") or ()), *(row.get("t") for row in data.get("at") or [])) if isinstance(x, (int, float))]
    return _AT_A_MOMENT.sub(lambda m: " " if _is_given(m["value"].ljust(4, "0") if "." in m["value"] else m["value"] + ".00", 0, known)
                            else m[0], text)


def states_confirmed_results(text: str, tool_results: Mapping[str, Any] | None) -> bool:
    """Every figure with a unit in this sentence is a result that the engineering loop confirmed, in the same unit."""
    from .answer_match import convert_unit, results

    computed = [(value, unit) for _name, value, unit in confirmed_values(tool_results) if unit]
    rest = _without_moments(text, tool_results)
    stated = [row for row in results(_AT_A_POINT.sub(" ", rest)) if row[2]]
    if rest != text and not re.search(r"\d", rest):
        return True  # "Integration to 7200 s gives a single peak": its only figure is where the run ended
    return bool(stated) and all(
        _is_given(digits, power, [x for value, own in computed if (x := value if own == unit else convert_unit(value, own, unit)) is not None])
        for digits, power, unit in stated)


def value_as_given(tool_results: Mapping[str, Any] | None) -> dict[str, Any]:
    """{value, unit, step, words}: the result with a length as the question gives it, where the confirmed one rests on half or
    twice of it against the question's own words; {} otherwise."""
    for _key, name, data in _succeeded(tool_results):
        row = data.get("with_the_length_as_given") if name == "engineering_loop" and isinstance(data, Mapping) else None
        if isinstance(row, Mapping) and isinstance(row.get("value"), (int, float)):
            return dict(row)
    return {}


def lengths_used(tool_results: Mapping[str, Any] | None) -> list[dict[str, str]]:
    """The lengths of the question that the confirmed result rests on, with the question's words for them."""
    return [dict(row) for _key, name, data in _succeeded(tool_results) if name == "engineering_loop" and isinstance(data, Mapping)
            for row in data.get("lengths") or [] if isinstance(row, Mapping)]


def working_with_another_length(answer: str, question: str, tool_results: Mapping[str, Any] | None) -> list[tuple[str, str, str]]:
    """(what the working states, the question's words, the length of the calculation) where the answer's working uses half or
    twice of a length and its result does not: the result is then right and the way to it is wrong."""
    from ..harness.engineering_gates import worded_lengths

    used, out = {row.get("the_question_says"): str(row.get("in_the_calculation")) for row in lengths_used(tool_results)}, []
    text = re.sub(r"\\(?:mathrm|text|textrm|rm|operatorname)\s*\{\s*([^{}]*?)\s*\}", r" \1 ", answer or "")
    text = re.sub(r"\\[,;:! ]|~|[{}]", " ", text)
    for words, _length, other in worded_lengths(question):
        for m in _LENGTH.finditer(text) if words in used else ():
            if not math.isclose(float(m["value"]) * _TO_METRES[m["unit"]], other, rel_tol=1e-6):
                continue
            start = max(text.rfind(end, 0, m.start()) for end in ("\n\n", ". ", "; "))
            if not _POINT.search(text[:m.start()][-20:]) and not _OTHER_LENGTH.search(text[start + 1:m.end() + 40]):
                out.append((re.sub(r"\s+", " ", text[max(0, m.start() - 25):m.end()]).strip(), words, used[words]))
                break
    return out


def states_value_as_given(answer: str, tool_results: Mapping[str, Any] | None) -> bool:
    """The answer already gives the result that reads the question's length as it is written."""
    from .answer_match import _same_value, boxed, values

    row = value_as_given(tool_results)
    return bool(row) and any(_same_value(v, (float(row["value"]), str(row.get("unit") or ""))) is True for v in values(boxed(answer)))


def doubts(tool_results: Mapping[str, Any] | None, answer: str = "") -> list[str]:
    """What the engineering loop or the Python session holds against its own result: it rests on half or twice of a number
    that the question gives. An answer that gives the value for the number as given instead is not concerned."""
    if answer and states_value_as_given(answer, tool_results):
        return []
    return [str(d)[:400] for _key, name, data in _succeeded(tool_results) if name in ("engineering_loop", "codeact") and isinstance(data, Mapping)
            for d in data.get("doubts") or []]


def replaced_results(answer: str, question: str, tool_results: Mapping[str, Any] | None) -> list[str]:
    """The final result of the answer, when it is another number than the one the tools computed for this question. Only
    for a question with one part and a result in a box, and only when every comparison is clear."""
    from ..writer.outline import task_outline
    from .answer_match import _same_value, boxed, values

    computed, end = confirmed_values(tool_results), boxed(answer)
    stated = values(end) if end else []
    if not computed or not stated or len(task_outline(question or "")) > 1 or result_of_a_run(answer, question, tool_results):
        return []
    if any(_same_value(s, (value, unit)) is not False for s in stated for _name, value, unit in computed):
        return []
    name, value, unit = computed[0]
    return [f"it states {end[:80]}, but the tools computed {f'{value:.6g} {unit}'.strip()} ({name})"]


def value_without_a_run(answer: str, question: str, tool_results: Mapping[str, Any] | None) -> list[str]:
    """The final value of an answer to a question whose value no tool computed: worked out by hand or made up. A value that
    some tool did return, or that the question itself gives, is none; neither is a formula in the box."""
    from .answer_match import boxed, results

    given = [x for _key, name, data in _succeeded(tool_results)
             if not (name == "codeact" and isinstance(data, Mapping) and data.get("stopped") != "final answer") for x in _numbers(data)]
    asked = _numbers(question)
    end = boxed(answer)
    if end:
        if _FORMULA.search(re.split(r"\\approx|\\simeq|≈|=", end)[-1]):
            return []
        stated = [(end, r) for r in results(end)]
    else:
        lead = next((p for p in re.split(r"\n\s*\n", (answer or "").strip()) if p.strip()), "")
        # Without a box only a number with a unit is read as the result: "Bi = 1.5" is a step on the way.
        stated = [(s, r) for s in re.split(r"(?<=[.!?])\s+", lead) if not _FORMULA.search(s) for r in results(s) if r[2]]
    for text, (digits, power, _unit) in stated:
        value = float(digits.replace("−", "-")) * 10.0 ** power
        half_step = 0.501 * 10.0 ** (power - len(digits.partition(".")[2]))
        if any(math.isclose(value, q * factor, rel_tol=1e-6) for q in asked for factor in _CONVERSIONS):
            continue  # a number of the question, also in another unit
        if not any(abs(value - g) <= half_step for g in given):
            return [re.sub(r"\s+", " ", text).strip()[:160]]
    return []


def _made(run_words: str, stated: str, tool_results: Mapping[str, Any] | None) -> bool:
    """A tool that can do what these words say it did succeeded, or some tool returned the stated value."""
    from .answer_match import results

    values = results(stated)
    for key, name, data in _succeeded(tool_results):
        if name.startswith(_SIMULATORS) or any(_is_given(digits, power, _numbers(data)) for digits, power, _unit in values):
            return True
        if key.startswith(_MATH_SUMMARY) or _IN_TIME.search(run_words):
            continue
        if name.startswith("axiom_nintegrate") or (name.startswith(_SOLVERS) and not _INTEGRAL.search(run_words)):
            return True
    return False


def unrun_calculations(answer: str, tool_results: Mapping[str, Any] | None) -> list[str]:
    """The sentences that give a value from a numerical run, when no tool that can make such a run succeeded."""
    text = re.sub(r"```.*?```", " ", answer or "", flags=re.S)
    # A displayed formula belongs to the sentence before it: "integrating numerically gives $$x = 0.4$$".
    text = re.sub(r"\s*\n\s*(?=\$\$|\\\[)", " ", text)
    out = []
    for sentence in re.split(r"(?<=[.!?])\s+(?=[A-Z$*])|\n+", text):
        run = _RUN.search(sentence)
        if not run or not _RESULT.search(sentence) or not re.search(r"\d", sentence[run.end():]) or _SOURCE.search(sentence):
            continue
        if _NAMED.fullmatch(run[0]) and _ABOUT_A_METHOD.search(sentence) and run[0].upper() not in ("RK4", "RK45"):
            continue
        clause = re.split(r"[;,:]", sentence[:run.start()])[-1]
        if not _NOT_DONE.search(clause) and not _made(sentence, sentence[run.end():], tool_results):
            out.append(re.sub(r"\s+", " ", sentence).strip()[:240])
    return out[:3]


__all__ = ["confirmed_values", "doubts", "lengths_used", "replaced_results", "result_of_a_run", "states_value_as_given", "unrun_calculations",
           "value_as_given", "value_without_a_run", "working_with_another_length"]
