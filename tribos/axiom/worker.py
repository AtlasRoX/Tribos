"""
The Axiom functions in a process that can be ended.

A thread cannot be stopped, and SymPy can hold the interpreter lock for minutes: four hard integrals took every thread of
the local tools, and the event loop answered late. Here each call runs in a worker process of tribos/writer/fact_worker.py
and is stopped at its time limit.
"""

from __future__ import annotations

from typing import Any

from . import accuracy, analysis, definitions, discrete, engine
from .problem import ProblemSpec
from .verifier import Check, Verdict, verify

TOOLS = {fn.__name__: fn for fn in (
    engine.axiom_simplify, engine.axiom_solve, engine.axiom_nsolve, engine.axiom_calculus, engine.axiom_dsolve,
    engine.axiom_linalg, engine.axiom_verify_identity, engine.axiom_latex,
    analysis.axiom_optimize, analysis.axiom_inequality, analysis.axiom_tangent, analysis.axiom_vector_calculus,
    analysis.axiom_transform, analysis.axiom_nintegrate,
    discrete.axiom_number_theory, discrete.axiom_recurrence, discrete.axiom_probability, discrete.calcula_statistics,
    definitions.axiom_structured,
)} | {
    "axiom_interval_verify": accuracy.interval_verify,
    "axiom_precision_check": accuracy.precision_check,
    "axiom_counterexample_search": accuracy.counterexample_search,
    "calcula_distribution_tests": accuracy.distribution_tests,
}


class WorkerFailure(Exception):
    """A function raised something other than ValueError or TypeError: "NotImplementedError: no such method"."""


# --- in the worker process ------------------------------------------------------------------------------------------


def _with_text_keys(value: Any) -> Any:
    """JSON has only text as a key, and refuses a tuple or a symbol."""
    if isinstance(value, dict):
        return {k if isinstance(k, str | int | float | bool) or k is None else str(k): _with_text_keys(v) for k, v in value.items()}
    return [_with_text_keys(v) for v in value] if isinstance(value, list | tuple) else value


def answer(request: dict[str, Any]) -> dict[str, Any]:
    """The result of one request of run_tool, run_verify or run_ode_check, or the exception as text and kind."""
    try:
        if request["job"] == "ode":
            from ..dynamis.verification import verify_ode_solution

            return {"value": _with_text_keys(verify_ode_solution(**request["arguments"]))}
        if request["job"] == "verify":
            spec = ProblemSpec(**request["spec"])
            return {"value": _with_text_keys(verify(spec, request["tool"], request["arguments"], request["data"]).to_dict())}
        return {"value": _with_text_keys(TOOLS[request["tool"]](**request["arguments"]))}
    except Exception as exc:  # noqa: BLE001 - raised again in the parent
        base = "ValueError" if isinstance(exc, ValueError) else "TypeError" if isinstance(exc, TypeError) else ""
        return {"error": str(exc)[:20_000], "kind": type(exc).__name__, "base": base}


# --- in the application ---------------------------------------------------------------------------------------------


async def _ask(request: dict[str, Any], seconds: float) -> dict[str, Any]:
    from ..writer import fact_worker

    try:
        reply = await fact_worker.compute_tool("axiom", request, seconds)
    except fact_worker.FactWorkerError as exc:
        raise WorkerFailure(f"The computation could not be finished: {exc}") from exc
    if not reply or "value" not in reply:
        text, kind, base = (str((reply or {}).get(k) or "") for k in ("error", "kind", "base"))
        if base == "ValueError":
            raise ValueError(text)
        if base == "TypeError":
            raise TypeError(text)
        raise WorkerFailure(f"{kind or 'Error'}: {text}")
    return reply["value"]


async def run_tool(tool: str, arguments: dict[str, Any], seconds: float) -> dict[str, Any]:
    """TOOLS[tool](**arguments) in a worker process. TimeoutError after `seconds`, and the process is ended then; ValueError and
    TypeError as the function raised them, WorkerFailure for anything else."""
    return await _ask({"job": "tool", "tool": tool, "arguments": arguments}, seconds)


async def run_verify(spec: ProblemSpec, tool: str, arguments: dict[str, Any], data: dict[str, Any], seconds: float) -> Verdict:
    """verifier.verify in a worker process: it re-derives the answer with SymPy, which can take as long as the call it checks."""
    found = await _ask({"job": "verify", "spec": spec.to_dict(), "tool": tool, "arguments": arguments, "data": data}, seconds)
    return Verdict(**{**found, "checks": [Check(**check) for check in found["checks"]]})


async def run_ode_check(equation: str, func: str, ics: dict[str, Any], solution: str, t_end: float, seconds: float) -> dict[str, Any] | None:
    """dynamis.verification.verify_ode_solution in a worker process: it simplifies the residual with SymPy."""
    arguments = {"equation": equation, "func": func, "ics": ics, "solution": solution, "t_end": t_end}
    return await _ask({"job": "ode", "arguments": arguments}, seconds)


__all__ = ["TOOLS", "WorkerFailure", "answer", "run_ode_check", "run_tool", "run_verify"]
