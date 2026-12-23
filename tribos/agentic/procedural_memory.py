"""
Procedural memory in an agentic run (tribos/memory/procedural, docs/agentic/procedural-memory.md).

`recalled_procedures` gives the stages that write code or plan tool calls a few verified method templates, as marked
data. The writer of the answer never sees them, so a procedure cannot be cited or read as evidence, and whatever is
computed with one goes through the same verification as everything else.

Recall is off unless TRIBOS_PROCEDURAL_MEMORY_ENABLED is set and the run may read memory. Evaluations and reruns pass
`agent_options["procedural_memory"] = False`; only an ablation passes True.
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Sequence
from typing import Any

from ..config.settings import get_bool
from .runtime import AgentPhase, PhaseOutcome, register_phase
from .state import AgentState

logger = logging.getLogger(__name__)

ARTIFACT = "procedural_memory"


def feature_enabled() -> bool:
    return bool(get_bool("TRIBOS_PROCEDURAL_MEMORY_ENABLED"))


def _allowed(state: Any, switch: str) -> bool:
    """The setting must be on. The run's own option then decides; without one, the run's memory switch does."""
    if not feature_enabled():
        return False
    option = (state.options or {}).get("procedural_memory")
    return option if isinstance(option, bool) else bool(state.bag.get(switch, False))


def recall_enabled(state: Any) -> bool:
    return _allowed(state, "recall_memory")


def readable_scopes(user_id: str, project_id: str | None) -> list[str]:
    """The user's own skills, and the project's when the user is a member of it."""
    from ..memory.procedural.models import project_scope, user_scope
    from ..utils.memory.project_store import get_project_store

    scopes = [user_scope(user_id)]
    if project_id and get_project_store().is_member(project_id, user_id):
        scopes.append(project_scope(project_id))
    return scopes


def recall(
    query: str, *, user_id: str, project_id: str | None, engines: Sequence[str], run_id: str
) -> tuple[str, list[str]]:
    """The prompt block for the best matching skills and their names. Never raises: a run goes on without memory."""
    from ..memory.procedural.retriever import reference_block, retrieve
    from ..memory.procedural.store import get_skill_store

    try:
        store = get_skill_store()
        found = retrieve(store, query, scopes=readable_scopes(user_id, project_id), engines=engines)
        block, used = reference_block(found)
        if used:
            store.record_retrieval(run_id, used)
        return block, [s.ref for s in used]
    except Exception as exc:  # noqa: BLE001 - memory is an aid
        logger.warning("Procedural recall failed: %s", exc)
        return "", []


def recalled_procedures(state: Any, *, tools: Sequence[str]) -> str:
    """The block for a stage that is about to use `tools`; "" when recall is off or nothing fits. The first result of
    a run is kept, so replanning and repeated steps see the same text and the run stays inside one budget."""
    if not recall_enabled(state):
        return ""
    if ARTIFACT not in state.bag:
        from ..memory.procedural.retriever import engine_of_tool

        engines = sorted({e for e in map(engine_of_tool, tools) if e})
        block, refs = recall(
            state.clean_query or state.query,
            user_id=state.user_id,
            project_id=state.project_id,
            engines=engines,
            run_id=state.control.run_id,
        )
        state.bag[ARTIFACT] = block
        if refs:
            state.artifacts[ARTIFACT] = {"recalled": refs, "chars": len(block)}
    return str(state.bag[ARTIFACT])


RESEARCH_ENGINES = {
    "compute": ("axiom", "calcula"),
    "simulate": ("calcula", "dynamis"),
    "estimate": ("calcula", "dynamis"),
    "prove": ("lean",),
}


def research_reference(campaign: dict[str, Any], test: dict[str, Any], finding_id: str) -> dict[str, str]:
    """{"reference": block} for one attempt at a research test, or {} when nothing is recalled."""
    engines = RESEARCH_ENGINES.get(str(test.get("kind")))
    if engines is None or not feature_enabled():
        return {}
    query = " ".join(str(test.get(k) or "") for k in ("title", "objective", "method"))
    block, _ = recall(
        query,
        user_id=str(campaign["user_id"]),
        project_id=campaign.get("project_id"),
        engines=engines,
        run_id=f"{campaign['campaign_id']}:{finding_id}",
    )
    return {"reference": block} if block else {}


# -- after a run ---------------------------------------------------------------------------------------------------------


def owner_scope(user_id: str, project_id: str | None) -> str:
    """Where a new skill goes: to the project (it then waits for review) when the user belongs to one, else to the user."""
    return readable_scopes(user_id, project_id)[-1]


def run_findings(state: Any) -> list[dict[str, Any]]:
    """What an answered question may teach, as findings: a proof Lean verified and simulations that converged. Each
    carries the verdict on the run's answer; admission refuses it unless that verdict and the seal both hold."""
    verdict = getattr(state.verification, "status", None)
    run_id = state.control.run_id
    out: list[dict[str, Any]] = []
    proof = state.artifacts.get("formal_proof") or {}
    if proof.get("status") == "verified":
        out.append(
            {
                "id": f"{run_id}:formal_proof",
                "kind": "prove",
                "status": "passed",
                "tier": "formal",
                "run_verification": verdict,
                "checks": [{"name": "Lean 4 formal proof", "passed": True}],
                "proof": {
                    "lean_status": "verified",
                    "lean_code": proof.get("lean_code") or "",
                    "lean_statement": proof.get("statement") or "",
                },
                "lean_failures": [a for a in proof.get("attempts") or [] if a.get("status") == "failed"][:4],
            }
        )
    for key, result in state.tool_results.items():
        data = getattr(result, "data", None)
        if (
            getattr(result, "tool_name", "") == "dynamis_solve_pde"
            and getattr(result, "success", False)
            and isinstance(data, dict)
        ):
            out.append(
                {
                    "id": f"{run_id}:{key}",
                    "kind": "simulation",
                    "status": "passed",
                    "run_verification": verdict,
                    "tool": "dynamis_solve_pde",
                    "arguments": data.get("spec"),
                    "warnings": data.get("warnings"),
                    "convergence": data.get("convergence"),
                }
            )
    return out


def learn(
    findings: list[dict[str, Any]],
    *,
    model: Any,
    user_id: str,
    project_id: str | None,
    run_id: str,
    earlier: Sequence[dict[str, Any]] = (),
) -> int:
    """Distil the sealed findings in the background; returns how many were handed over. Unsealed ones are dropped here."""
    from ..memory.procedural.admission import AdmissionGate, check_seal
    from ..memory.procedural.distiller import distill, in_background
    from ..memory.procedural.store import get_skill_store

    sealed = [f for f in findings if check_seal(f).seal is not None]
    if sealed:
        gate, scope = AdmissionGate(get_skill_store()), owner_scope(user_id, project_id)
        for finding in sealed:
            in_background(distill(finding, model=model, gate=gate, scope=scope, run_id=run_id, earlier=list(earlier)))
    return len(sealed)


def record_run_outcome(run_id: str, verdict: str | None) -> None:
    """Count the run for the skills it recalled. "checked" and "not_evaluated" say nothing about them."""
    from ..memory.procedural.maintenance import record_outcome
    from ..memory.procedural.store import Outcome, get_skill_store

    outcomes: dict[str, Outcome] = {"verified": "verified_pass", "failed": "failed"}
    if verdict in outcomes:
        record_outcome(get_skill_store(), run_id, outcomes[verdict], f"answer {verdict}")


def after_research_test(campaign: dict[str, Any], finding: dict[str, Any], model: Any) -> None:
    """Called once per finished attempt at a research test. Never raises."""
    if not feature_enabled():
        return
    from ..memory.procedural.admission import check_seal
    from .research.loop import is_provider_outage

    try:
        run_id = f"{campaign['campaign_id']}:{finding['id']}"
        sealed = check_seal(finding).seal is not None
        failed = finding.get("status") in ("failed", "disputed") and not is_provider_outage(finding.get("error"))
        record_run_outcome(run_id, "verified" if sealed else "failed" if failed else None)
        if sealed:
            learn(
                [finding],
                model=model,
                user_id=str(campaign["user_id"]),
                project_id=campaign.get("project_id"),
                run_id=str(campaign["campaign_id"]),
                earlier=campaign.get("ledger") or [],
            )
    except Exception as exc:  # noqa: BLE001 - memory is an aid
        logger.warning("Procedural memory after a research test failed: %s", exc)


class ProceduralMemoryPhase(AgentPhase):
    """After verification: count the run for the skills it recalled and distil what it proved."""

    key = ARTIFACT
    stage = "finalize"
    order = 60  # after the project's facts (50)
    needs_llm = False

    def applies(self, state: AgentState) -> bool:
        return _allowed(state, "persist_memory") and state.bag.get("persist_memory") is not False

    async def run(self, state: AgentState) -> PhaseOutcome | None:
        if (state.artifacts.get(ARTIFACT) or {}).get("recalled"):
            await asyncio.to_thread(
                record_run_outcome, state.control.run_id, getattr(state.verification, "status", None)
            )
        findings = run_findings(state)
        if findings:
            from .research.model import LiveModel

            learn(
                findings,
                model=LiveModel(state.model_name, state.api_key),
                user_id=state.user_id,
                project_id=state.project_id,
                run_id=state.control.run_id,
            )
        return None


register_phase(ProceduralMemoryPhase())

__all__ = [
    "ARTIFACT",
    "ProceduralMemoryPhase",
    "after_research_test",
    "feature_enabled",
    "learn",
    "owner_scope",
    "readable_scopes",
    "recall",
    "recall_enabled",
    "recalled_procedures",
    "record_run_outcome",
    "research_reference",
    "run_findings",
]
