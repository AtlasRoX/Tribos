"""Parameter fitting phase: an ODE's parameters fitted to the measurements attached to the run (dynamis_fit_parameters).

Provides `FitPhase` and its older name `CalibratePhase`. Writes the artifact "model_calibration" and a
<model_calibration> evidence section. SBML models cannot be fitted: Tribos has no SBML engine.
"""

from __future__ import annotations

import asyncio
import re
from typing import Any

from .hypothesis import simulation_block_reason
from .runtime import AgentPhase, register_phase
from .state import AgentState

PHASE = "calibrate"
DYNAMIS_FIT_TOOL = "dynamis_fit_parameters"
_MIN_SECONDS_LEFT = 30.0

CALIBRATION_INTENT_RE = re.compile(
    r"\bcalibrat(?:e|es|ed|ing|ion)\s+(?:the\s+|my\s+|this\s+|a\s+|its\s+|our\s+)?(?:[\w-]+\s+)?"
    r"(?:model|parameters?|ode|kinetics?|rate\s+constants?|sbml|biomd\w*)\b"
    r"|\b(?:model|parameter|kinetic|ode)\s+calibration\b"
    r"|\bcalibrat\w*\b(?=.{0,60}\b(?:against|to)\s+(?:my|the|this|our)\s+(?:\w+\s+)?(?:data|time[- ]course|measurements))"
    r"|\bfit (?:the |my |this )?(?:model|parameters?)|parameter estimation|estimate (?:the |its |model )?parameters?",
    re.I,
)
FIT_INTENT_RE = CALIBRATION_INTENT_RE


def has_calibration_intent(text: str) -> bool:
    return bool(CALIBRATION_INTENT_RE.search(text or ""))


def has_fit_intent(text: str) -> bool:
    return has_calibration_intent(text)


class FitPhase(AgentPhase):
    key = PHASE
    stage = "augment"
    order = 55
    frameworks = None  # every agentic framework

    def applies(self, state: AgentState) -> bool:
        if getattr(state.ctx, "scope", "research") != "research":
            return False
        attached = any(getattr(a, "kind", "") in ("table", "hdf5", "mat")
                       for a in getattr(state.ctx, "attachments", []) or [])
        return has_calibration_intent(state.clean_query or state.query or "") or (attached and self._ode_spec(state) is not None)

    async def run(self, state: AgentState) -> None:
        spec = self._ode_spec(state)
        if spec is not None:
            await self._run_ode(state, spec)
            return
        if (state.artifacts.get("sandbox_analysis") or {}).get("status") == "ok":
            return  # the analysis of the attached data has fitted it already; its values are to be reported
        ctx = state.ctx
        block = simulation_block_reason(ctx)
        if block:
            reason = f"Parameter fitting was not run: {block}."
        elif getattr(ctx, "model_attachment", None) is not None or getattr(ctx, "biomodel_id", None):
            reason = "Fitting an SBML or BioModels model is not available; write out the model's differential equations."
        else:
            reason = "Parameter fitting needs the model's differential equations and an attached table of measurements."
        state.artifacts["model_calibration"] = {"status": "skipped", "reason": reason}
        state.scope_notes.append(reason + " Do not report fitted parameter values that no tool of this run computed.")
        await state.step("agent_calibrate", "Parameter fitting not run", reason, status="error", agent="Dynamis")

    @staticmethod
    def _ode_spec(state: AgentState) -> dict[str, Any] | None:
        from .hypothesis import dynamis_system

        explicit = (getattr(state.ctx, "extras", {}) or {}).get("ode_spec")
        if isinstance(explicit, dict) and explicit.get("rhs"):
            return explicit
        from tribos.dynamis.stated_fit import stated_formula, stated_rates

        # The equation the question writes out comes before any preset or earlier run: it is the model to fit.
        stated = stated_rates(state.clean_query or state.query or "")
        if stated is not None:
            return {"rhs": stated["rhs"], "stated": stated}
        formula = stated_formula(state.clean_query or state.query or "")
        if formula is not None:
            return {"rhs": {formula["output"]: formula["expression"]}, "formula": formula}
        for result in reversed(list(state.tool_results.values())):
            data = getattr(result, "data", {}) or {}
            if getattr(result, "success", False) and isinstance(data, dict) and isinstance(data.get("spec"), dict):
                if data["spec"].get("rhs"):
                    return data["spec"]
        system = dynamis_system(state.ctx, state.clean_query or state.query)
        if system:
            return {"rhs": system.rhs, "initial_state": system.initial_state,
                    "parameters": system.parameters, "model_name": system.name}
        return None

    async def _run_ode(self, state: AgentState, spec: dict[str, Any]) -> None:
        from tribos.agentic.sandbox import bound_scope, current_scope, resolve_inputs
        from tribos.agents.stem_evidence import render_calibration
        from tribos.dynamis.fitting import load_measurements
        from tribos.extensions.calibration import calibration_artifact

        attachments = [a for a in getattr(state.ctx, "attachments", []) or []
                       if getattr(a, "kind", "") in ("table", "hdf5", "mat")]
        reason = simulation_block_reason(state.ctx)
        if not attachments:
            reason = reason or "Attach measurements (CSV, XLSX, HDF5 or MAT) to fit this ODE."
        if state.registry.get_entry(DYNAMIS_FIT_TOOL) is None:
            reason = reason or "The ODE fitting tool is unavailable."
        if state.budget.remaining_seconds() < _MIN_SECONDS_LEFT:
            reason = reason or "The fitting time budget is exhausted."
        if reason:
            state.artifacts["model_calibration"] = {"status": "skipped", "reason": reason}
            await self._not_run(state, reason + " No fitted values are available.")
            return
        by_id = {a.id: a for a in attachments}
        with bound_scope(state.user_id, list(by_id)):
            files, errors = resolve_inputs(current_scope(), list(by_id))
            tables: list[tuple[Any, Any, str]] = []  # (attachment, its columns, its path)
            for file in files:
                try:
                    tables.append((by_id[file.dataset_id], await asyncio.to_thread(load_measurements, file.path), file.path))
                except Exception as exc:  # noqa: BLE001 - another attached file may hold the measurements
                    said = str(exc).replace(repr(file.path)[1:-1], file.display_name).replace(file.path, file.display_name)
                    errors.append(f"{file.display_name} could not be read ({said[:200]})")
            if not tables:
                reason = "The attached measurements could not be read: " + ("; ".join(errors) or "no file was found") + "."
                state.artifacts["model_calibration"] = {"status": "error", "reason": reason}
                await self._not_run(state, reason + " Say this and report no fitted values.")
                return
            if spec.get("formula"):
                await self._run_formula(state, spec["formula"], [(a, f) for a, f, _path in tables])
                return
            # The file whose columns hold the model's states, and not simply the first one attached.
            att, frame, path = next((t for t in tables if all(s in t[1] for s in spec["rhs"])), tables[0])
            if spec.get("stated"):
                from tribos.dynamis.stated_fit import complete

                fitted = None
                for a, f, p in sorted(tables, key=lambda t: t[0] is not att):
                    fitted = await asyncio.to_thread(complete, spec["stated"], f)
                    if fitted is not None:
                        att, frame, path = a, f, p
                        break
                if fitted is None:
                    reason = (f"The columns of {att.display_name} ({', '.join(map(str, list(frame.columns)[:12]))}) could not be matched "
                              f"to time and {', '.join(spec['rhs'])}. Name them t and {', '.join(spec['rhs'])}.")
                    state.artifacts["model_calibration"] = {"status": "error", "reason": reason, "dataset_id": att.id}
                    state.scope_notes.append(f"Parameter fitting was not run. {reason} Say this and report no fitted values.")
                    await state.step("agent_calibrate", "Parameter fitting not run", reason, status="error", agent="Dynamis")
                    return
                spec = fitted
            parameters = dict(spec.get("parameters") or {})
            question = state.clean_query or state.query
            named = [name for name in parameters if re.search(rf"\b{re.escape(name)}\b", question)]
            kwargs = {k: spec[k] for k in ("rhs", "initial_state", "parameters", "model_name", "method") if k in spec}
            mapping = {s: s for s in spec["rhs"] if s in frame}
            for match in re.finditer(r"\bmap\s+(\w+)\s+(?:to|->)\s+(\w+)", question, re.I):
                if match[1] in spec["rhs"] and match[2] in frame:
                    mapping[match[1]] = match[2]
            kwargs.update(data_path=path, param_names=named or list(parameters),
                          column_mapping=mapping or None, initial_guess=parameters)
            kwargs.update({k: spec[k] for k in ("param_names", "initial_guess", "fit_initial_state", "time_column", "column_mapping")
                           if k in spec})
            await state.step("agent_calibrate", "Fitting ODE to measurements", status="running", agent="Dynamis")
            result = await state.call_tool(DYNAMIS_FIT_TOOL, phase=PHASE, purpose="fit ODE to attached measurements",
                                           store=False, **kwargs)
        key = state.add_result(state.next_key(PHASE, DYNAMIS_FIT_TOOL), result, phase=PHASE, purpose="ODE fit", render=False)
        if not getattr(result, "success", False):
            detail = str(getattr(result, "error", "Fitting failed"))
            state.artifacts["model_calibration"] = {"status": "error", "reason": detail, "dataset_id": att.id}
            state.scope_notes.append(f"ODE fitting failed ({detail[:200]}); do not report estimated parameters.")
            await state.step("agent_calibrate", "ODE fitting failed", detail, status="error", agent="Dynamis")
            return
        artifact = {**calibration_artifact(result.data), "dataset_id": att.id, "dataset": att.display_name, "result_key": key}
        state.artifacts["model_calibration"] = artifact
        state.evidence_sections.extend(render_calibration(result))
        state.brief_notes.append("Report the ODE fit's estimates, local-Jacobian 95% confidence intervals and warnings. "
                                 "A fit does not independently verify the model; do not call it a measured truth.")
        await state.step("agent_calibrate", "ODE fit complete", str(artifact.get("status")), agent="Dynamis")

    @staticmethod
    async def _not_run(state: AgentState, note: str) -> None:
        """Both the writer and the person who asked learn why there is no fit."""
        state.scope_notes.append(note)
        await state.step("agent_calibrate", "Parameter fitting not run", note[:300], status="error", agent="Dynamis")

    @staticmethod
    async def _run_formula(state: AgentState, formula: dict[str, Any], tables: list[tuple[Any, Any]]) -> None:
        from tribos.agents.stem_evidence import render_calibration
        from tribos.dynamis.stated_fit import fit_formula
        from tribos.extensions.calibration import calibration_artifact
        from tribos.tools.registry import ToolResult

        await state.step("agent_calibrate", "Fitting the formula to the data", status="running", agent="Dynamis")
        att, frame = tables[0]
        data = None
        for a, f in tables:
            data = await asyncio.to_thread(fit_formula, formula, f)
            if data is not None:
                att, frame = a, f
                break
        if data is None:
            reason = (f"The columns of {att.display_name} ({', '.join(map(str, list(frame.columns)[:12]))}) could not be matched to the "
                      f"variables of {formula['output']} = {formula['expression']}, or there are fewer points than unknown constants.")
            state.artifacts["model_calibration"] = {"status": "error", "reason": reason, "dataset_id": att.id}
            state.scope_notes.append(f"The formula was not fitted. {reason} Say this and report no fitted values.")
            await state.step("agent_calibrate", "Parameter fitting not run", reason, status="error", agent="Dynamis")
            return
        result = ToolResult(success=True, tool_name=DYNAMIS_FIT_TOOL, data=data)
        key = state.add_result(state.next_key(PHASE, DYNAMIS_FIT_TOOL), result, phase=PHASE, purpose="formula fit", render=False)
        artifact = {**calibration_artifact(data), "dataset_id": att.id, "dataset": att.display_name, "result_key": key}
        state.artifacts["model_calibration"] = artifact
        state.evidence_sections.extend(render_calibration(result))
        state.brief_notes.append("Report the fit's estimates with their standard errors or 95% confidence intervals, R squared and warnings.")
        await state.step("agent_calibrate", "Fit complete", str(artifact.get("status")), agent="Dynamis")


CalibratePhase = FitPhase

register_phase(FitPhase())

__all__ = [
    "CALIBRATION_INTENT_RE",
    "CalibratePhase",
    "FIT_INTENT_RE",
    "FitPhase",
    "has_calibration_intent",
    "has_fit_intent",
]
