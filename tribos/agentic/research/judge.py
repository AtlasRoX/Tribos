"""
Analysis and judgement after each research round, and the adaptive stopping rule.

Both calls start from nothing: no earlier prompt, reply or summary is carried over. They get the anchor (the goal, the
deliverables, the hypotheses and what would refute them) and the project's state, which code works out and which has a
fixed ceiling (state_reducer). The judge may open artifacts before it answers, a few at a time and each cut to size; what
it saw is gone in the next round.

The judge (one model call) reads that and proposes: the status of every deliverable with the
findings behind it, a verdict on every hypothesis, the discrepancies it sees, new tests, and whether the project has
reached its conclusion. The code below accepts only what the evidence supports:

- a deliverable is "done" only when it cites a finding that exists, passed (not disputed), and meets the
  deliverable's required verification tier; otherwise it falls back to "partial" (some evidence) or "open";
- a solver run counts only with the seal its test needs, evaluated again from its checks, and a deliverable that needs a
  seal is settled by a finding that holds it and by nothing else;
- "infeasible" needs a stated reason and a cited finding of the deliverable's own tests that shows it: one that refutes
  what the test set out to show, or a passed one at the sourced level or stronger. The judge's word alone leaves the
  deliverable "partial" or "open";
- a hypothesis verdict needs at least one cited finding that exists (a decided verdict without evidence becomes
  "undecided");
- "concluded" holds only when every deliverable is done or infeasible.

Stopping (stop_reason): concluded; stagnation (TRIBOS_RESEARCH_STAGNATION_ROUNDS rounds without progress); nothing
left to run; or a safety ceiling (rounds, hours, test runs). Progress in a round is a deliverable newly done, a
hypothesis newly decided or decided the other way, or a new verified finding. When the charter has objectives, a
verified design counts only by what it adds to the Pareto frontier: a sweep that keeps finding equally good designs has
stopped learning. After a follow-up (`Continue`) all of this is counted from there on (`run_since`): the rounds, hours and
test runs of a project that had already stopped say nothing about the new work.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

from ..guardrails import spotlight
from .artifact_reader import ArtifactError, inspect_artifact
from .charter import RUN_NOTE
from .continuum import seal_problem
from .ledger import holds_up, is_strong, meets
from .model import ResearchModel
from .state import CampaignState
from .state_reducer import clip, frontier_gain, objective_values

MIN_FRONTIER_GAIN = 1e-3  # share of the observed objective range (state_reducer.frontier_gain)
MAX_ANALYSIS_CHARS = 8000
INSPECT_PER_TURN = 3

ANALYSIS_SYSTEM = """You are the critical analyst of a research project. Read the plan and the state of the project (the last round in full, earlier rounds as far as open questions rest on them) and write a short critical analysis in Markdown (at most 400 words):
- what the findings establish, with their exact numbers and finding ids (F1, F2, ...);
- disagreements, suspicious numbers, numerical artefacts, missing controls or checks;
- what is still missing for each deliverable that is not done.
Be specific and sceptical. A computation is evidence, not a proof. Never invent a number."""

JUDGE_SYSTEM = """You are the judge of a research project. Decide, from the evidence only, how far the project has got and what to do next.

Reply with ONE JSON object:
{
 "deliverables": [{"id": "D1", "status": "done|partial|open|infeasible", "evidence": ["F3"], "note": "one sentence"}],
 "hypotheses": [{"id": "H1", "verdict": "supported|refuted|undecided", "evidence": ["F2"], "note": "one sentence"}],
 "discrepancies": ["..."],
 "new_tests": [{"title": "...", "kind": "compute|prove|simulate|literature|estimate|continuum", "objective": "...", "method": "...", "acceptance": "...", "quantities": ["..."], "serves": ["D2"], "hypotheses": ["H1"], "depends_on": [], "cost": "s|m|l", "tier": "replicated|computed|certified|formal|sourced|reasoned"}],
 "concluded": false,
 "headline": "one sentence a reader should take away now"
}

Rules:
- "done" only when a passed finding fully meets the deliverable's acceptance criterion; cite it. "infeasible" only when a finding of this deliverable's own tests shows it (a refuted claim, or a passed finding at the sourced level or stronger, e.g. a source that states the problem is open): cite that finding and give the concrete reason in the note. Without such a finding leave it open and propose the test that would show it.
- Propose new tests only for gaps that block a deliverable or a hypothesis verdict, or to resolve a discrepancy (re-run a doubtful number another way). Do not repeat a test that already passed. At most 6 new tests.
- A deliverable that "needs a solver run with the seal ..." is settled only by a finding with that seal. For it, propose a test of kind "continuum" with two more fields, "study" ("geometry|structural|circuit|flow") and "seal" (as the deliverable states); never a hand calculation instead. When a finding says the solver is not available, do not propose the test again: leave the deliverable open.
- "concluded" is true only when every deliverable is done or infeasible.
- You are given the state of the project, not its history. "findings_by_seal" lists every finding; "failure_frontier" says which regions of the parameters failed and why: do not go back there with the same method.
- To see more before you judge, reply instead with {"inspect": [{"ref": "artifact://r07/F17/summary.json", "section": "quantities[0:5]"}]} and nothing else: at most 3 references in a reply, each to a file named in the state or next to one ("summary.json" lists the files of a finding under "files"). "section" is a path in a JSON file, or lines in a text file ("10-60", "tail 40"). Look only when a decision depends on it.
- Reply with the JSON object only.""" + RUN_NOTE


def anchor_text(campaign: dict[str, Any]) -> str:
    """What the project is about. Rounds do not change it: only the user can, with a follow-up instruction."""
    charter, loop = campaign["charter"], campaign.get("loop") or {}
    lines = [f"Research goal:\n{campaign['goal']}"]
    if loop.get("answers"):
        lines += ["", "Inputs the user gave when asked:"] + [f"- {clip(a, 2000)}" for a in loop["answers"][-3:]]
    lines += ["", "Deliverables:"]
    lines += [f"- {d['id']} {d['title']}. Done when: {d['acceptance']} "
              + (f"(needs a solver run with the seal {d['seal']})" if d.get("seal") else f"(needs: {d.get('tier')})")
              for d in charter["deliverables"]]
    if charter["hypotheses"]:
        lines.append("Hypotheses:")
        lines += [f"- {h['id']} {h['statement']} (refuted if: {h['falsification']})" for h in charter["hypotheses"]]
    if charter.get("objectives"):
        lines.append("Objectives: " + "; ".join(
            f"{o['name']} [{o['unit'] or '1'}] {o['goal']}" + "".join(
                f", {word} {o[key]:g}" for key, word in (("at_most", "at most"), ("at_least", "at least")) if key in o)
            for o in charter["objectives"]))
    if charter.get("parameters"):
        lines.append("Parameter ranges: " + "; ".join(
            f"{p['name']} {p['min']:g} to {p['max']:g} {p['unit']}".strip() for p in charter["parameters"]))
    if charter.get("missing_inputs"):
        lines.append("Inputs the goal leaves open (state the value assumed): "
                     + "; ".join(q["question"] for q in charter["missing_inputs"]))
    if loop.get("instructions"):
        lines += ["", "Follow-up instructions from the user (must be addressed):"]
        lines += [f"- {clip(i, 1500)}" for i in loop["instructions"][-5:]]
    return "\n".join(lines)


def judge_context(campaign: dict[str, Any], state: CampaignState) -> str:
    """The whole of what the analyst, the judge and the planner of new tests are given about a project."""
    text = state.for_prompt()
    return (f"{anchor_text(campaign)}\n\nState of the project in round {state.round}, worked out by code from the findings "
            f"(units of parameters are SI):\n{spotlight(text, 'campaign_state', max_chars=len(text) + 1)}")


async def ask_judge(model: ResearchModel, user: str, *, root: Path, effort: str, turns: int) -> Any:
    """The judge's reply. It may first ask to see artifacts, at most `turns` times. Every call is a new conversation
    with the same text plus the parts asked for, so the prompt has a ceiling whatever the project's length."""
    shown: list[str] = []
    for turn in range(turns + 1):
        extra = "\n\nArtifacts you asked to see:\n" + "\n".join(shown) if shown else ""
        if turn == turns and turns:
            extra += "\n\nThere are no more artifacts to see. Reply with the judgement now."
        raw = await model.json(JUDGE_SYSTEM, user + extra, effort=effort)
        wanted = raw.get("inspect") if isinstance(raw, dict) and not raw.get("deliverables") else None
        if not isinstance(wanted, list) or not wanted or turn == turns:
            return raw
        for item in wanted[:INSPECT_PER_TURN]:
            ref, section = (item.get("ref"), item.get("section")) if isinstance(item, dict) else (item, "")
            try:
                shown.append(inspect_artifact(root, ref, section))
            except ArtifactError as exc:
                shown.append(spotlight(f"cannot be shown: {exc}", clip(ref, 120)))
    raise AssertionError("unreachable")


def apply_judgement(campaign: dict[str, Any], raw: Any) -> dict[str, Any]:
    """Validate the judge's proposal against the ledger and write it into the charter. Returns the accepted record."""
    raw = raw if isinstance(raw, dict) else {}
    charter = campaign["charter"]
    ledger = {f["id"]: f for f in campaign.get("ledger") or []}
    good = {fid for fid, f in ledger.items() if holds_up(f)}
    tests = {t["id"]: t for t in charter.get("tests") or []}

    def relevant(fid: str, key: str, item_id: str) -> bool:
        """The finding comes from a test the charter planned for this deliverable (serves) or hypothesis, or is the
        earlier result such a test was answered with, because it asked for the same configuration again."""
        test = tests.get(ledger[fid].get("test_id"))
        planned = [test] if test is not None else []
        planned += [t for t in tests.values() if t.get("duplicate_of") == fid]
        return any(item_id in (t.get(key) or []) for t in planned)

    props = {str(d.get("id")): d for d in raw.get("deliverables") or [] if isinstance(d, dict)}
    accepted_d = []
    for d in charter["deliverables"]:
        p = props.get(d["id"], {})
        status = str(p.get("status") or d.get("status") or "open").lower()
        evidence = [e for e in (p.get("evidence") or d.get("evidence") or []) if e in ledger]
        note = str(p.get("note") or (d.get("note") if not p else "") or "")[:400]
        if status == "done":
            # Done needs a passed finding at the required level from a test planned for this deliverable: a finding
            # of another deliverable's test, however strong, does not settle this one (audit AUDIT-106).
            strong = [e for e in evidence if e in good and meets(ledger[e].get("tier"), d.get("tier"))
                      and relevant(e, "serves", d["id"]) and not (d.get("seal") and seal_problem(ledger[e], d["seal"]))]
            if not strong:
                weaker = [e for e in evidence if e in good and relevant(e, "serves", d["id"])]
                status = "partial" if weaker else "open"
                if weaker:
                    note = (note + " " if note else "") + (
                        f"(no solver run with the seal '{d['seal']}' yet)" if d.get("seal")
                        else f"(not yet at the required '{d.get('tier')}' verification level)")
                elif any(e in good for e in evidence):
                    note = (note + " " if note else "") + "(the cited findings come from tests for other deliverables)"
        elif status == "infeasible":
            # Shown, not declared: the same evidence a refuted hypothesis needs, from this deliverable's own tests.
            shown = [e for e in evidence if relevant(e, "serves", d["id"]) and (
                ledger[e].get("status") == "refuted" or (e in good and meets(ledger[e].get("tier"), "sourced")))]
            if not shown or len(note) < 15:
                status = "partial" if evidence else "open"
                if not shown:
                    note = (note + " " if note else "") + (
                        "(called infeasible by the judge, but no finding of its own tests shows it)")
        elif status not in ("partial", "open"):
            status = "partial" if evidence else "open"
        d.update(status=status, evidence=evidence, note=note.strip())
        accepted_d.append({"id": d["id"], "status": status, "evidence": evidence})
    hprops = {str(h.get("id")): h for h in raw.get("hypotheses") or [] if isinstance(h, dict)}
    for h in charter["hypotheses"]:
        p = hprops.get(h["id"], {})
        verdict = str(p.get("verdict") or h.get("verdict") or "untested").lower()
        # A judgement that says nothing about this hypothesis keeps its earlier verdict and evidence.
        evidence = [e for e in (p.get("evidence") or ([] if p else h.get("evidence")) or []) if e in ledger]
        note = str(p.get("note") or (h.get("note") if not p else "") or "")[:400]
        # A decided verdict needs evidence from a test planned for this hypothesis, at least at the `sourced` level
        # (a model-written argument alone decides nothing), and "supported" may not cite a finding that refutes it
        # (audit AUDIT-106).
        mine = [e for e in evidence if relevant(e, "hypotheses", h["id"])]
        decisive = [e for e in mine if e in good and meets(ledger[e].get("tier"), "sourced")]
        contrary = [e for e in mine if ledger[e].get("status") == "refuted"]
        reason = ""
        if verdict == "supported" and (contrary or not decisive):
            reason = ("a cited finding refutes it" if contrary else
                      "no finding of its own tests at the sourced level or stronger supports it")
        elif verdict == "refuted" and not (contrary or decisive):
            reason = "no finding of its own tests at the sourced level or stronger refutes it"
        if reason:
            verdict = "undecided"
            note = (note + " " if note else "") + f"(undecided: {reason})"
        if verdict not in ("supported", "refuted", "undecided", "untested"):
            verdict = "undecided"
        h.update(verdict=verdict, evidence=evidence or h.get("evidence") or [], note=note.strip())
    open_d = [d for d in charter["deliverables"] if d["status"] not in ("done", "infeasible")]
    return {"deliverables": accepted_d, "discrepancies": [str(x)[:400] for x in (raw.get("discrepancies") or [])][:10],
            "new_tests": [t for t in (raw.get("new_tests") or []) if isinstance(t, dict)][:6],
            "concluded": not open_d, "model_concluded": bool(raw.get("concluded")),
            "headline": str(raw.get("headline") or "")[:300]}


def progress_snapshot(campaign: dict[str, Any]) -> dict[str, Any]:
    charter = campaign["charter"]
    return {"done": sorted(d["id"] for d in charter["deliverables"] if d["status"] in ("done", "infeasible")),
            "decided": sorted(f"{h['id']} {h['verdict']}" for h in charter["hypotheses"] if h["verdict"] in ("supported", "refuted")),
            "strong": sorted(f["id"] for f in campaign.get("ledger") or [] if is_strong(f))}


def made_progress(campaign: dict[str, Any], before: dict[str, Any], after: dict[str, Any], round_no: int) -> bool:
    """Whether a judged round moved the project (see the module docstring)."""
    if any(set(after[k]) - set(before.get(k) or []) for k in ("done", "decided")):
        return True
    objectives, ledger = campaign["charter"].get("objectives") or [], campaign.get("ledger") or []
    new = [f for f in ledger if is_strong(f) and int(f.get("round") or 0) == round_no]
    if any(o["goal"] in ("max", "min") for o in objectives):
        new = [f for f in new if objective_values(f, objectives) is None]
    return bool(new) or (frontier_gain(ledger, objectives, round_no) or 0.0) >= MIN_FRONTIER_GAIN


# The running time is counted in steps of a few seconds (loop.ResearchLoop.tick). A longer gap between two steps is a
# computer that slept, so no more than this much of it counts.
MAX_STEP_S = 60.0


def active_seconds(loop: dict[str, Any], now: float | None = None) -> float:
    """Seconds the loop has actually been running: what was counted up to `segment_started`, and the time since then."""
    now = now or time.time()
    current = now - float(loop["segment_started"]) if loop.get("segment_started") else 0.0
    return float(loop.get("active_s") or 0.0) + min(MAX_STEP_S, max(0.0, current))


def run_since(campaign: dict[str, Any], now: float | None = None) -> dict[str, Any]:
    """What the project has used since it was last continued, or since its start: {rounds: the rounds themselves, active_s,
    test_runs}. `loop.segment` holds the totals at the time of the follow-up."""
    loop = campaign["loop"]
    now = now or time.time()
    start = loop.get("segment") or {}
    # Active running time (paused periods excluded); records from before active-time tracking use their round times.
    active = active_seconds(loop, now)
    if not loop.get("active_s") and not loop.get("segment_started"):
        active = now - float(loop.get("started_at") or now)
    return {"rounds": (campaign.get("rounds") or [])[int(start.get("rounds") or 0):],
            "active_s": max(0.0, active - float(start.get("active_s") or 0.0)),
            "test_runs": max(0, int(loop.get("test_runs") or 0) - int(start.get("test_runs") or 0))}


def open_deliverables(campaign: dict[str, Any]) -> list[str]:
    return [d["id"] for d in (campaign.get("charter") or {}).get("deliverables") or []
            if d.get("status") not in ("done", "infeasible")]


def stop_reason(campaign: dict[str, Any], *, max_rounds: int, max_hours: float, max_test_runs: int,
                stagnation: int, ready_tests: int, now: float | None = None) -> str | None:
    """Why the loop stops now, or None to run another round."""
    used = run_since(campaign, now)
    rounds = used["rounds"]
    if rounds and rounds[-1].get("concluded") and not open_deliverables(campaign):
        return "concluded"
    if len(rounds) >= max_rounds:
        return "round ceiling"
    if used["active_s"] > max_hours * 3600:
        return "time ceiling"
    if used["test_runs"] >= max_test_runs:
        return "test-run ceiling"
    recent = rounds[-stagnation:]
    if len(rounds) >= stagnation and recent and not any(r.get("progress") for r in recent):
        return "stagnated"
    if ready_tests == 0:
        return "nothing left to run"
    return None


STOP_TEXT = {
    "concluded": "Every deliverable is done or shown infeasible.",
    "stagnated": "Recent rounds made no progress, so the project stopped and reported what it established.",
    "nothing left to run": "Every remaining test is blocked or finished; nothing further could be run.",
    "round ceiling": "The safety ceiling on rounds was reached.",
    "time ceiling": "The safety ceiling on running time was reached.",
    "test-run ceiling": "The safety ceiling on test runs was reached.",
    "stopped by user": "Stopped by the user.",
}

__all__ = ["ANALYSIS_SYSTEM", "JUDGE_SYSTEM", "STOP_TEXT", "active_seconds", "anchor_text", "apply_judgement", "ask_judge", "judge_context",
           "made_progress", "open_deliverables", "progress_snapshot", "run_since", "stop_reason"]
