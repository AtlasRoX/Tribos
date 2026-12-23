"""A made-up design study: heat sinks whose heat rejection and pressure drop follow from the fin spacing."""

from __future__ import annotations

from typing import Any

from tribos.agentic.research.charter import validate_charter

GOAL = "Maximise heat rejection of a pin-fin heat sink under a pressure drop of 150 Pa."

RAW_CHARTER: dict[str, Any] = {
    "summary": "A sweep of the fin spacing.",
    "deliverables": [{"id": "D1", "title": "The best spacing", "acceptance": "a spacing with its heat rejection", "tier": "formal"}],
    "hypotheses": [
        {"id": "H1", "statement": "Staggered pins beat plate fins above Re = 4000",
         "falsification": "the plate-fin frontier dominates the pin-fin frontier"},
        {"id": "H2", "statement": "Heat rejection grows with spacing", "falsification": "a wider spacing rejects less heat"}],
    "parameters": [{"name": "spacing", "unit": "mm", "min": 1, "max": 11}],
    "objectives": [{"name": "heat_rejection", "unit": "W", "goal": "max"},
                   {"name": "pressure_drop", "unit": "Pa", "goal": "min", "at_most": 150}],
    "tests": [{"id": "T1", "title": "first point", "kind": "compute", "objective": "evaluate spacing 1.5 mm", "serves": ["D1"],
               "hypotheses": ["H1", "H2"], "quantities": ["heat_rejection_w", "pressure_drop_pa"], "tier": "replicated",
               "run": {"solver": "correlation", "params": {"spacing": "1.5 mm"}}}],
}


def charter(**changes: Any) -> dict[str, Any]:
    return validate_charter({**RAW_CHARTER, **changes}, GOAL)


def design(n: int, *, heat: float, drop: float, round_no: int = 1, test: str | None = None, **changes: Any) -> dict[str, Any]:
    """A verified design point F<n>."""
    return {"id": f"F{n}", "test_id": test or f"T{n}", "kind": "compute", "status": "passed", "tier": "replicated", "round": round_no,
            "summary": f"Design {n} evaluated.", "checks": [], "error": None,
            "quantities": [{"name": "heat_rejection_w", "value": heat}, {"name": "pressure_drop_pa", "value": drop}], **changes}


def failure(n: int, error: str, *, round_no: int = 1, test: str | None = None, **changes: Any) -> dict[str, Any]:
    return {"id": f"F{n}", "test_id": test or f"T{n}", "kind": "compute", "status": "failed", "tier": "none", "round": round_no,
            "summary": "", "quantities": [], "checks": [], "error": error, **changes}


def campaign(ledger: list[dict[str, Any]], *, rounds: int = 1, **changes: Any) -> dict[str, Any]:
    ch = changes.pop("charter", None) or charter()
    known = {t["id"] for t in ch["tests"]}
    for f in ledger:
        if f["test_id"] not in known:
            known.add(f["test_id"])
            ch["tests"].append({**ch["tests"][0], "id": f["test_id"], "title": f"point {f['test_id']}", "finding_ids": [], "run": {}})
        test = next(t for t in ch["tests"] if t["id"] == f["test_id"])
        test["finding_ids"] = [*test["finding_ids"], f["id"]]
        test["status"] = "blocked" if f["status"] == "failed" else "passed"
    return {"campaign_id": "cmp_0123456789abcdef", "goal": GOAL, "charter": ch, "ledger": ledger, "loop": {},
            "rounds": [{"round": r + 1, "finished_at": 1.0} for r in range(rounds)], **changes}
