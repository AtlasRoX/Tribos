"""The solver studies as tools: 3D geometry, stress, circuits and flow (tribos.continuum).

A tool takes the task in words; a model writes the typed spec, and code checks, runs and judges it (continuum/author.py).
A caller that has a spec may pass it. The result is compact, and it says which seal it earned. When the solvers are not
installed the tool fails as `solver_unavailable` and gives no number.

The verifier check here compares the answer with the seals: an answer may not call a result mesh independent, converged
or watertight when no run earned that, nor claim a solver run that did not happen.
"""

from __future__ import annotations

import asyncio
import base64
import functools
import re
from typing import Any

from pydantic import Field, ValidationError

from tribos.extensions import hooks
from tribos.tools.tool_input import ToolInput

KEY = "continuum"
_MAX_PICTURE_BYTES = 600_000
TOOLS: dict[str, tuple[str, str]] = {
    "continuum_build_geometry": (
        "geometry",
        "Build a 3D parametric CAD part or assembly (boxes, cylinders, extrusions, holes and bolt circles, fillets, shells) "
        "and export STEP and STL. Verified for a watertight solid, STEP round trip, collisions, clearances, wall thickness "
        "and rebuilds with changed dimensions.",
    ),
    "continuum_run_fea": (
        "structural",
        "3D finite element stress analysis of one part (Gmsh and CalculiX, linear static): von Mises stress, displacement, "
        "safety factor. Verified by mesh quality, force and moment equilibrium and an automatic mesh independence study.",
    ),
    "continuum_run_circuit": (
        "circuit",
        "Simulate an analog circuit in ngspice (operating point, DC sweep, AC, transient) and check it against stated "
        "requirements: gain, bandwidth, rise time, overshoot, levels. Passes only when every requirement holds.",
    ),
    "continuum_run_cfd": (
        "flow",
        "3D computational fluid dynamics in OpenFOAM: steady incompressible flow, laminar or k-omega SST, with heat in "
        "laminar flow. Pressure drop, velocity, outlet temperature. Verified by checkMesh, residuals, mass and energy "
        "balance and a mesh independence study.",
    ),
}
_TAGS = {
    "geometry": ["cad", "3d", "step", "stl", "assembly", "bracket", "flange", "parametric"],
    "structural": ["fea", "finite_element", "stress", "calculix", "gmsh", "von_mises", "mesh"],
    "circuit": ["spice", "ngspice", "netlist", "analog", "amplifier", "filter"],
    "flow": ["cfd", "openfoam", "navier_stokes", "pressure_drop", "turbulence", "mesh"],
}


class ContinuumInput(ToolInput):
    task: str = Field(
        ..., min_length=10, max_length=8000,
        description="What to build or simulate, complete by itself: every dimension, material, load, boundary condition and "
                    "requirement with its unit, and the quantities wanted.",
    )
    title: str = Field(default="", max_length=120, description="A short name for the study.")
    spec: dict[str, Any] | None = Field(
        default=None, description="A complete typed spec, when the caller has one. Leave it out to have it written from the task.")


async def execute(tool: str, task: str, title: str = "", spec: dict[str, Any] | None = None) -> Any:
    from tribos.continuum.author import settle
    from tribos.continuum.studies import compact, outline, run_study, solvers_missing, spec_problems
    from tribos.tools.registry import ErrorType, ToolResult

    kind: Any = TOOLS[tool][0]
    failed = functools.partial(ToolResult, success=False, tool_name=tool)
    missing = await asyncio.to_thread(solvers_missing)
    if missing is not None:
        return failed(error=_unavailable(missing), error_type=ErrorType.SIMULATION_FAILED,
                      metadata={"status": "solver_unavailable"})
    attempts: list[dict[str, Any]] = []
    assumptions: list[str] = []
    if spec is not None:
        try:
            record = compact(await asyncio.to_thread(run_study, kind, spec, title=title))
        except ValidationError as exc:
            return failed(error="The spec is not valid: " + "; ".join(spec_problems(exc)), error_type=ErrorType.VALIDATION_ERROR)
    else:
        from tribos.agentic.research.model import LiveModel

        done = await settle(LiveModel(), kind, task, title=title)
        if done.record is None:
            return failed(error=done.error, error_type=ErrorType.VALIDATION_ERROR)
        record, attempts, assumptions = done.record, done.attempts, done.assumptions
    if record["status"] == "solver_unavailable":
        return failed(error=_unavailable(str(record.get("message") or "")), error_type=ErrorType.SIMULATION_FAILED,
                      metadata={"status": "solver_unavailable"})
    if record["status"] == "failed":
        return failed(error=outline(record), error_type=ErrorType.SIMULATION_FAILED, metadata={"status": "failed"})
    return ToolResult(
        success=True, tool_name=tool, data={**record, "attempts": attempts, "assumptions": assumptions},
        canonical_ids={"computation_id": record["run_id"]},
        metadata={"engine": "continuum", "status": record["status"], "seals": record["seals"]},
    )


def _unavailable(reason: str) -> str:
    return (f"solver_unavailable: {reason}. Nothing was computed. Say so; do not present an estimate as a simulation. "
            "See docs/agentic/continuum-solvers.md for the installation.")


def register_tools(registry: Any) -> None:
    from tribos.tools.registry import AdapterType, ToolUniverseEntry

    for name, (kind, description) in TOOLS.items():
        registry.register(
            ToolUniverseEntry(
                name=name,
                description=description,
                domain="physis" if kind == "geometry" else "dynamis",
                adapter_type=AdapterType.LOCAL_COMPUTE,
                input_schema=ContinuumInput,
                # Several solver jobs, each with a wall-clock limit of its own (TRIBOS_CONTINUUM_TIMEOUT_S).
                timeout_seconds=1800.0,
                # "sandbox": it starts programs, so a stored run is never replayed from a client's manifest.
                tags=[*_TAGS[kind], "solver", "expensive", "sandbox"],
                is_async=True,
            ),
            executor=functools.partial(execute, name),
        )


# =============================================================================
# Evidence, result card, memory


def _records(tool_results: dict[str, Any]) -> list[dict[str, Any]]:
    """The solver results of a run, each once."""
    out: dict[str, dict[str, Any]] = {}
    for result in (tool_results or {}).values():
        data = getattr(result, "data", None)
        if getattr(result, "tool_name", "") in TOOLS and getattr(result, "success", False) and isinstance(data, dict):
            out[str(data.get("run_id"))] = data
    return list(out.values())


def _without_unproven_numbers(tool_key: str, data: dict[str, Any]) -> dict[str, Any]:
    """What a run without its seal computed is not evidence: only its failed checks and measured requirements are."""
    if not {"wanted_seal", "report", "run_id"} <= set(data):
        return data
    from tribos.continuum.studies import holds

    if not holds(data)[0]:
        data.pop("solution", None)
    return data


def _artifact(tool_results: dict[str, Any], ctx: Any) -> dict[str, Any]:
    """The last runs for the browser's result card, each with its picture."""
    from tribos.continuum.studies import holds, picture, quantities

    cards = []
    for record in _records(tool_results)[-3:]:
        earned, reason = holds(record)
        path = picture(str(record["run_id"]))
        image = path.read_bytes() if path is not None and path.stat().st_size <= _MAX_PICTURE_BYTES else b""
        cards.append({
            "run_id": record["run_id"], "kind": record["kind"], "title": record.get("title") or "", "verified": earned,
            "wanted_seal": record["wanted_seal"], "reason": reason, "seals": record.get("seals") or [],
            "quantities": [q for q in quantities(record) if isinstance(q["value"], (int, float))][:24] if earned else [],
            "requirements": record.get("requirements") or [], "checks": record["report"]["checks"],
            "assumptions": record.get("assumptions") or [], "notes": record.get("notes") or [],
            "files": [a["name"] for a in record.get("artifacts") or []],
            "picture": f"data:image/png;base64,{base64.b64encode(image).decode()}" if image else None,
        })
    return {KEY: cards} if cards else {}


# =============================================================================
# The answer against the seals

_CLAIMS: tuple[tuple[str, re.Pattern[str], frozenset[str]], ...] = (
    ("mesh_independent", re.compile(r"\b(?:mesh|grid)[- ](?:independen\w*|converged)|\bconverged with (?:the )?mesh", re.I),
     frozenset({"structural", "flow"})),
    ("solver_converged", re.compile(
        r"\b(?:FEA|FEM|CFD|finite[- ]element|OpenFOAM|CalculiX|ngspice|SPICE)\b.*\b(?:converged|verified|validated|confirms?|passe[sd])\b",
        re.I), frozenset({"structural", "flow", "circuit"})),
    ("geometry_valid", re.compile(r"\bwater[- ]?tight\b|\bvalid (?:B-?Rep |3D )?solid\b|\bno (?:collisions?|interference)\b", re.I),
     frozenset({"geometry", "structural", "flow"})),
)
_RAN_RE = re.compile(
    r"\b(?:I|we)\s+(?:\w+\s+)?(?:ran|run|performed|carried out|simulated|solved|computed|meshed)\b.*"
    r"\b(?:FEA|CFD|finite[- ]element|OpenFOAM|CalculiX|ngspice|Gmsh)\b", re.I)
_NOT_A_CLAIM_RE = re.compile(
    r"\b(?:not|no longer|never|without|cannot|could|would|should|must|if|when|until|unless|before|recommend\w*|need\w*|"
    r"unavailable|unverified|failed|missing|lacks?)\b|n't\b|\?\s*$", re.I)


def seal_claims_check(ctx: hooks.VerificationContext) -> list[dict[str, Any]]:
    """Defects for sentences that claim more than the runs earned."""
    from tribos.continuum.studies import holds

    records = _records(ctx.tool_results)
    defects = []
    for sentence in ctx.sentences:
        if _RAN_RE.search(sentence) and not records and not _NOT_A_CLAIM_RE.search(sentence):
            defects.append(_defect("CRITICAL", sentence, "The answer says a solver ran, but no solver run is on record.",
                                   "Say that no simulation was run, and label any number as an estimate."))
            continue
        for seal, claim, kinds in _CLAIMS:
            relevant = [r for r in records if r.get("kind") in kinds]
            # "no collisions" is the claim itself, not a denial of one.
            if not relevant or not (found := claim.search(sentence)) or _NOT_A_CLAIM_RE.search(sentence.replace(found.group(0), "")):
                continue
            wanted = [("solver_converged" if r["kind"] == "circuit" else seal) for r in relevant]
            verdicts = [holds(r, s) for r, s in zip(relevant, wanted, strict=True)]
            reason = next((why for ok, why in verdicts if not ok), "")
            if reason:
                some = any(ok for ok, _ in verdicts)
                defects.append(_defect(
                    "MINOR" if some else "MAJOR", sentence,
                    f"{'Not every' if some else 'No'} solver run earned the seal {seal}: {reason}",
                    "Name the run that earned it." if some else "Remove the claim, and state which check failed."))
                break
    return defects


def _defect(severity: str, sentence: str, description: str, correction: str) -> dict[str, Any]:
    return {"category": "PHYSICS_SEAL", "severity": severity, "claim": sentence.strip()[:300], "description": description[:500],
            "suggested_correction": correction}


def register_hooks() -> None:
    """Register the hooks (idempotent)."""
    hooks.register_artifact_builder(KEY, _artifact)
    hooks.register_serialization_filter(KEY, _without_unproven_numbers)
    hooks.register_verification_check("physics_seal", seal_claims_check)


register_hooks()

__all__ = ["ContinuumInput", "TOOLS", "execute", "register_hooks", "register_tools", "seal_claims_check"]
