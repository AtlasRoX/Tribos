"""S(r+1) = reduce(S(r), results of round r, ledger): plain code, no model, no clock, no files.

The state has a hard ceiling in tokens. When it does not fit, lists are shortened and texts are cut in a fixed order,
from the loosest of LEVELS to the tightest; the same input always gives the same state. Some things are never left out:
every hypothesis with its status and what would refute it, every deliverable, and the seal or status of every finding.
What is left out is counted in `omitted` and kept whole in the record named by `full_record_ref`.

Pareto frontier: the verified findings that report every objective, meet its limits, and are not beaten in all of them
by another. When there are too many, the most crowded go first (crowding distance of NSGA-II, Deb et al. 2002), so the
ends of the frontier and its sparse regions stay.
"""

from __future__ import annotations

import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal

from .artifact_reader import finding_ref, record_ref
from .ledger import finding_line, holds_up, is_strong
from .param_registry import CanonicalRun, run_of_test, says_nothing, split_unit, to_base
from .state import (
    BudgetRemaining,
    CampaignState,
    DeliverableState,
    FailureCluster,
    FindingCard,
    HypothesisState,
    ParetoEntry,
    RoundDelta,
)

MAX_STATE_TOKENS = 6000
MAX_OBJECTIVES = 4
_LINK_TOKENS = 24  # the hash of the previous snapshot, added when the state is written
_STATUS: dict[str, Literal["open", "supported", "refuted", "inconclusive"]] = {
    "untested": "open", "undecided": "inconclusive", "supported": "supported", "refuted": "refuted"}
_NO_RESULT = ("running", "interrupted", "duplicate")


@dataclass(frozen=True)
class RoundResults:
    """What one round left behind, copied from the project's record by `round_results`. `judged` is False for the view
    the judge itself is given, before there is a judgement."""

    campaign_id: str
    goal: str
    round: int
    charter: Mapping[str, Any]
    budget: BudgetRemaining = field(default_factory=BudgetRemaining)
    duplicates: Sequence[str] = ()
    judged: bool = True
    discrepancies: Sequence[str] = ()
    headline: str = ""
    progress: bool = False


def round_results(campaign: Mapping[str, Any], *, budget: BudgetRemaining, judged: bool = True) -> RoundResults:
    rounds = campaign.get("rounds") or []
    last = rounds[-1] if rounds else {}
    return RoundResults(
        str(campaign.get("campaign_id") or ""), str(campaign["goal"]), int(last.get("round") or 0), campaign["charter"],
        budget, tuple(f"{d['test']} was not run: {d['message']}" for d in last.get("duplicates") or []), judged,
        tuple((last.get("judgement") or {}).get("discrepancies") or ()) if judged else (),
        str(last.get("headline") or "") if judged else "", bool(last.get("progress")) if judged else False)


@dataclass(frozen=True)
class Level:
    """How much room each list and text gets."""

    text: int
    line: int
    lines: int
    card: int
    cards: int
    pareto: int
    failures: int
    evidence: int


# The first level is the size of the state in a long project with room to spare: its slots are full after about ten rounds,
# and from then on a round replaces entries instead of adding them.
LEVELS = (
    Level(1200, 1500, 24, 300, 8, 10, 10, 12), Level(1200, 900, 24, 260, 8, 10, 8, 12),
    Level(800, 600, 24, 220, 8, 8, 8, 10), Level(400, 400, 20, 200, 7, 8, 6, 10), Level(240, 260, 16, 160, 6, 6, 5, 8),
    Level(140, 180, 12, 130, 4, 5, 4, 6), Level(80, 140, 8, 110, 2, 4, 3, 4), Level(40, 110, 4, 90, 1, 3, 2, 3),
)


def reduce_state(prev_state: CampaignState | None, round_results: RoundResults, ledger: Sequence[Mapping[str, Any]], *,
                 max_state_tokens: int = MAX_STATE_TOKENS) -> CampaignState:
    """The state after a round. Raises ValueError when even the shortest form does not fit the ceiling."""
    facts = _Facts(prev_state, round_results, ledger)
    state = facts.state(LEVELS[0])
    for level in LEVELS[1:]:
        if state.tokens() + _LINK_TOKENS <= max_state_tokens:
            return state
        state = facts.state(level)
    if state.tokens() + _LINK_TOKENS <= max_state_tokens:
        return state
    raise ValueError(f"the research state needs {state.tokens() + _LINK_TOKENS} tokens in its shortest form, "
                     f"and the ceiling is {max_state_tokens}")


def full_record(round_results: RoundResults, ledger: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Everything the state may have shortened, for the file behind `full_record_ref`."""
    facts = _Facts(None, round_results, ledger)
    return {"round": round_results.round, "deliverables": facts.charter["deliverables"],
            "hypotheses": facts.charter["hypotheses"],
            "tests": [{k: t.get(k) for k in ("id", "title", "kind", "status", "objective", "method", "run", "serves",
                                             "hypotheses", "finding_ids", "duplicate_of", "last_error") if t.get(k)}
                      for t in facts.charter["tests"]],
            "pareto_frontier": [p.model_dump(mode="json") for p in facts.pareto(len(facts.frontier))[0]],
            "failure_frontier": [c.model_dump(mode="json") for c in facts.clusters],
            "findings": [finding_line(dict(f), numbers=40) for f in facts.findings],
            "duplicates": list(round_results.duplicates), "discrepancies": list(round_results.discrepancies)}


class _Facts:
    """What the state is made of, before anything is shortened."""

    def __init__(self, prev: CampaignState | None, results: RoundResults, ledger: Sequence[Mapping[str, Any]]) -> None:
        self.prev, self.results, self.charter = prev, results, results.charter
        self.findings = [f for f in ledger if f.get("status") not in _NO_RESULT and int(f.get("round") or 0) <= results.round]
        self.by_id = {str(f["id"]): f for f in self.findings}
        self.tests = {str(t["id"]): t for t in self.charter.get("tests") or []}
        self.objectives = self.charter.get("objectives") or []
        self.points = design_points(self.findings, self.objectives)
        self.frontier = pareto_front(self.points, self.objectives)
        self.clusters = self._clusters()

    # -- lists --------------------------------------------------------------------------------------------------
    def pareto(self, limit: int) -> tuple[list[ParetoEntry], int]:
        kept = crowded_out(self.frontier, self.objectives, limit)
        rows = []
        for fid, values in kept:
            f = self.by_id[fid]
            rows.append(ParetoEntry(finding_id=fid, seal=seal_of(f), params=dict(list(self._run(f).shown().items())[:12]),
                                    objectives={k: float(f"{v:.6g}") for k, v in values.items()}, artifact_ref=finding_ref(f)))
        return rows, len(self.frontier) - len(rows)

    def _run(self, finding: Mapping[str, Any]) -> CanonicalRun:
        stored = CanonicalRun.from_json(finding.get("config"))
        run = stored or run_of_test(self.tests.get(str(finding.get("test_id"))) or {}, self.charter)
        return run if run.comparable else CanonicalRun(run.engine, run.solver, run.mesh_level, comparable=False)

    def _clusters(self) -> list[FailureCluster]:
        groups: dict[tuple[str, str], dict[str, Mapping[str, Any]]] = {}
        for f in self.findings:
            if f.get("status") == "failed" and not says_nothing(f):
                groups.setdefault((self._run(f).engine, _reason(f)), {})[str(f.get("test_id"))] = f
        rows = []
        for (engine, reason), by_test in groups.items():
            members = sorted(by_test.values(), key=_number)
            runs = [self._run(f) for f in members]
            rows.append((-len(members), -_number(members[-1]), FailureCluster(
                cluster=reason, engine=engine, count=len(members), params=_ranges_of(runs), example_finding_id=str(members[-1]["id"]),
                example_param_hash=runs[-1].key[:23] if runs[-1].comparable else "", artifact_ref=finding_ref(members[-1]))))
        return [row for _, _, row in sorted(rows, key=lambda r: r[:2])]

    def _cards(self, width: int) -> list[FindingCard]:
        """Findings of earlier rounds behind questions that are still open: the cited ones first, then the strongest,
        then the newest."""
        items = [("serves", d) for d in self.charter["deliverables"] if d.get("status") not in ("done", "infeasible")]
        items += [("hypotheses", h) for h in self.charter["hypotheses"] if h.get("verdict") not in ("supported", "refuted")]
        cited = {e for _, item in items for e in item.get("evidence") or []}
        wanted = {str(fid) for key, item in items for t in self.tests.values() if item["id"] in (t.get(key) or [])
                  for fid in t.get("finding_ids") or []} | cited
        rows = [f for fid, f in self.by_id.items() if fid in wanted and f.get("status") != "failed"
                and int(f.get("round") or 0) < self.results.round]
        rows.sort(key=lambda f: (str(f["id"]) not in cited, not is_strong(f), -_number(f)))
        return [FindingCard(finding_id=str(f["id"]), test_id=str(f.get("test_id")), status=str(f["status"]), seal=seal_of(f),
                            text=clip(finding_line(dict(f)).partition("): ")[2], width), artifact_ref=finding_ref(f))
                for f in rows]

    def _completed(self, level: Level) -> list[str]:
        now = {str(f.get("test_id")): f for f in self.findings if int(f.get("round") or 0) == self.results.round}
        rows = [(f, clip(finding_line(dict(f)), level.line)) for f in now.values()]
        shown = [text if not text.endswith("…") else f"{text} [{finding_ref(f)}]" for f, text in rows[:level.lines]]
        rest = [str(f["id"]) for f, _ in rows[level.lines:]]
        return shown + ([f"and {len(rest)} more: {id_ranges(rest)}"] if rest else [])

    def _changes(self) -> list[str]:
        prev = self.prev
        if prev is None or not self.results.judged:
            return []
        before = {h.id: h.status for h in prev.hypotheses} | {d.id: d.status for d in prev.deliverables}
        now = {h["id"]: _STATUS.get(str(h.get("verdict")), "open") for h in self.charter["hypotheses"]}
        now |= {d["id"]: str(d.get("status") or "open") for d in self.charter["deliverables"]}
        rows = [f"{k}: {before.get(k, 'new')} -> {v}" for k, v in now.items() if before.get(k) != v]
        old = {fid for fid, _ in pareto_front(design_points(
            [f for f in self.findings if int(f.get("round") or 0) <= prev.round], self.objectives), self.objectives)}
        new = {fid for fid, _ in self.frontier}
        rows += [f"{fid} entered the Pareto frontier" for fid in sorted(new - old, key=_id_number)]
        return rows + [f"{fid} left the Pareto frontier" for fid in sorted(old - new, key=_id_number)]

    # -- the whole ----------------------------------------------------------------------------------------------
    def state(self, level: Level) -> CampaignState:
        r = self.results
        pareto, pareto_left = self.pareto(level.pareto)
        cards = self._cards(level.card)
        open_tests = [t for t in self.tests.values() if t.get("status") in ("pending", "retry", "running")]
        changes, now = self._changes(), [f for f in self.findings if int(f.get("round") or 0) == r.round]
        discrepancies = list(r.discrepancies) if r.judged or self.prev is None else self.prev.last_round_delta.discrepancies
        short = min(level.line, 300)
        omitted = {"pareto_frontier": pareto_left, "failure_frontier": len(self.clusters) - level.failures,
                   "findings_in_play": len(cards) - level.cards, "open_tests": len(open_tests) - level.lines,
                   "judge_changes": len(changes) - level.lines, "duplicates": len(r.duplicates) - level.lines,
                   "discrepancies": len(discrepancies) - level.lines}
        by_seal: dict[str, list[str]] = {}
        for f in self.findings:
            by_seal.setdefault(seal_of(f), []).append(str(f["id"]))
        counts: dict[str, int] = {}
        for t in self.tests.values():
            counts[str(t.get("status"))] = counts.get(str(t.get("status")), 0) + 1
        quiet = 0 if r.progress else (self.prev.rounds_without_progress if self.prev else 0) + 1
        return CampaignState(
            campaign_id=r.campaign_id, round=r.round, budget_remaining=r.budget, goal=clip(r.goal, max(200, level.text)),
            hypotheses=[HypothesisState(
                id=h["id"], statement=clip(h["statement"], level.text), falsification_criteria=clip(h["falsification"], level.text),
                status=_STATUS.get(str(h.get("verdict")), "open"), evidence_finding_ids=(h.get("evidence") or [])[-level.evidence:],
                evidence_omitted=max(0, len(h.get("evidence") or []) - level.evidence)) for h in self.charter["hypotheses"]],
            deliverables=[DeliverableState(
                id=d["id"], title=clip(d["title"], level.text), acceptance=clip(d["acceptance"], level.text),
                needs=f"seal {d['seal']}" if d.get("seal") else str(d.get("tier")), status=str(d.get("status") or "open"),
                evidence_finding_ids=(d.get("evidence") or [])[-level.evidence:],
                evidence_omitted=max(0, len(d.get("evidence") or []) - level.evidence)) for d in self.charter["deliverables"]],
            pareto_frontier=pareto, findings_in_play=cards[:level.cards],
            findings_by_seal={k: id_ranges(v) for k, v in sorted(by_seal.items())},
            last_round_delta=RoundDelta(
                round=r.round, completed_tests=self._completed(level),
                duplicates=[clip(d, short) for d in r.duplicates[:level.lines]],
                judge_changes=[clip(c, short) for c in changes[:level.lines]],
                discrepancies=[clip(d, short) for d in discrepancies[:level.lines]], headline=clip(r.headline, short)),
            failure_frontier=[c.model_copy(update={"cluster": clip(c.cluster, level.card),
                                                   "params": dict(list(c.params.items())[:level.failures])})
                              for c in self.clusters[:level.failures]],
            open_tests=[clip(f"{t['id']} ({t.get('kind')}): {t.get('title')}", min(short, 140)) for t in open_tests[:level.lines]],
            tests_by_status=dict(sorted(counts.items())),
            recent_artifact_refs=[finding_ref(f) for f in now[-level.evidence:]],
            rounds_without_progress=quiet if r.judged else (self.prev.rounds_without_progress if self.prev else 0),
            hypervolume_gain=frontier_gain(self.findings, self.objectives, r.round),
            omitted={k: v for k, v in omitted.items() if v > 0}, full_record_ref=record_ref(r.round))


# =============================================================================
# Objectives and the frontier

Point = tuple[str, dict[str, float]]


def clean_objectives(raw: Any) -> list[dict[str, Any]]:
    """The charter's objectives: a quantity to maximise or minimise, or one that has to stay within a limit."""
    out: list[dict[str, Any]] = []
    for row in raw if isinstance(raw, list) else []:
        if not isinstance(row, Mapping):
            continue
        name, suffix = split_unit(str(row.get("name") or ""))
        unit = str(row.get("unit") or suffix).strip()
        unit = "" if unit.lower() in ("-", "1", "none", "dimensionless") else unit
        limits: dict[str, float] = {}
        try:
            to_base(1.0, unit)
            for key in ("at_most", "at_least"):
                if row.get(key) is not None:
                    limits[key] = float(row[key])
        except (TypeError, ValueError):
            continue
        goal = str(row.get("goal") or "").strip().lower()[:3]
        if not name or name in {o["name"] for o in out} or (goal not in ("max", "min") and not limits):
            continue
        out.append({"name": name, "unit": unit, "goal": goal if goal in ("max", "min") else "limit", **limits})
    return out[:MAX_OBJECTIVES]


def objective_values(finding: Mapping[str, Any], objectives: Sequence[Mapping[str, Any]]) -> dict[str, float] | None:
    """The value of every objective, in the objective's own unit; None when the finding does not report them all."""
    found: dict[str, float] = {}
    for q in finding.get("quantities") or []:
        value = q.get("value")
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)):
            continue
        name, unit = split_unit(str(q.get("name") or ""))
        for o in objectives:
            # Names asked of a test are lower case: "heat_rejection_w" is the objective in watts.
            plain = name == f"{o['name']}_{str(o['unit']).lower()}"
            if (o["name"] == name or plain) and o["name"] not in found:
                try:
                    found[o["name"]] = _in_unit(float(value), "" if plain else str(q.get("unit") or unit), str(o["unit"]))
                except ValueError:
                    pass  # another quantity of the same name
    return {o["name"]: found[o["name"]] for o in objectives} if objectives and len(found) == len(objectives) else None


def _in_unit(value: float, unit: str, wanted: str) -> float:
    if not unit or unit == wanted:
        return value
    base, dimension = to_base(value, unit)
    zero, other = to_base(0.0, wanted)
    one, _ = to_base(1.0, wanted)
    if dimension != other:
        raise ValueError(f"{unit} is not {wanted}")
    return (base - zero) / (one - zero)


def design_points(findings: Sequence[Mapping[str, Any]], objectives: Sequence[Mapping[str, Any]]) -> list[Point]:
    """The verified findings that report every objective and meet every limit."""
    if not any(o["goal"] in ("max", "min") for o in objectives):
        return []
    points = []
    for f in findings:
        values = objective_values(f, objectives) if is_strong(f) else None
        if values is not None and all(values[o["name"]] <= o.get("at_most", math.inf) and
                                      values[o["name"]] >= o.get("at_least", -math.inf) for o in objectives):
            points.append((str(f["id"]), values))
    return points


def _gains(values: Mapping[str, float], objectives: Sequence[Mapping[str, Any]]) -> tuple[float, ...]:
    """The objectives to optimise, turned so that more is better."""
    return tuple(values[o["name"]] * (1 if o["goal"] == "max" else -1) for o in objectives if o["goal"] in ("max", "min"))


def _beats(a: Sequence[float], b: Sequence[float]) -> bool:
    return all(x >= y for x, y in zip(a, b, strict=True)) and any(x > y for x, y in zip(a, b, strict=True))


def pareto_front(points: Sequence[Point], objectives: Sequence[Mapping[str, Any]]) -> list[Point]:
    """The points no other point beats. Of equal points the first stays."""
    rows = [(p, _gains(p[1], objectives)) for p in points]
    out: list[Point] = []
    seen: set[tuple[float, ...]] = set()
    for p, g in rows:
        if g not in seen and not any(_beats(other, g) for _, other in rows):
            seen.add(g)
            out.append(p)
    return out


def crowded_out(front: Sequence[Point], objectives: Sequence[Mapping[str, Any]], limit: int) -> list[Point]:
    """At most `limit` points of a frontier, dropping the most crowded one at a time; ties go to the older finding."""
    kept = list(front)
    while len(kept) > max(0, limit):
        gains = [_gains(p[1], objectives) for p in kept]
        room = [0.0] * len(kept)
        for axis in range(len(gains[0])):
            order = sorted(range(len(kept)), key=lambda i: (gains[i][axis], _id_number(kept[i][0])))
            low, high = gains[order[0]][axis], gains[order[-1]][axis]
            room[order[0]] = room[order[-1]] = math.inf
            if high > low:
                for before, i, after in zip(order, order[1:], order[2:], strict=False):
                    room[i] += (gains[after][axis] - gains[before][axis]) / (high - low)
        kept.pop(min(range(len(kept)), key=lambda i: (room[i], -_id_number(kept[i][0]))))
    return kept


def hypervolume(points: Sequence[Sequence[float]]) -> float:
    """The volume between the origin and a set of points, more being better in every dimension (exact, by slicing)."""
    inside = [tuple(p) for p in points if all(x > 0 for x in p)]
    if not inside:
        return 0.0
    if len(inside[0]) == 1:
        return max(p[0] for p in inside)
    inside.sort(key=lambda p: -p[-1])
    total = 0.0
    for i, p in enumerate(inside):
        depth = p[-1] - (inside[i + 1][-1] if i + 1 < len(inside) else 0.0)
        if depth > 0:
            total += depth * hypervolume([q[:-1] for q in inside[: i + 1]])
    return total


def frontier_gain(findings: Sequence[Mapping[str, Any]], objectives: Sequence[Mapping[str, Any]], round_no: int) -> float | None:
    """How much the frontier grew in a round, as a share of the box that holds every verified design so far (with a
    margin of a tenth, and at least 5 % of the value wide, so noise on one design is not growth). The first design
    counts as 1; None when there is no design."""
    now = design_points([f for f in findings if int(f.get("round") or 0) <= round_no], objectives)
    if not now:
        return None
    ids = {str(f["id"]) for f in findings if int(f.get("round") or 0) < round_no}
    gains = {fid: _gains(values, objectives) for fid, values in now}
    if not ids & set(gains):
        return 1.0
    axes = list(zip(*gains.values(), strict=True))
    low = [min(a) for a in axes]
    scale = [max(max(a) - min(a), 0.05 * max(abs(x) for x in a)) or 1.0 for a in axes]
    box = {fid: [(x - lo) / s + 0.1 for x, lo, s in zip(g, low, scale, strict=True)] for fid, g in gains.items()}
    after, before = hypervolume(list(box.values())), hypervolume([v for fid, v in box.items() if fid in ids])
    return round(max(0.0, after - before) / 1.1 ** len(axes), 6)


# =============================================================================
# Texts


def clip(text: Any, limit: int) -> str:
    """At most `limit` bytes of a text, whole characters, with a mark where it was cut."""
    clean = re.sub(r"\s+", " ", str(text or "")).strip()
    raw = clean.encode("utf-8")
    return clean if len(raw) <= limit else raw[: max(0, limit - 3)].decode("utf-8", "ignore").rstrip() + "…"


def seal_of(finding: Mapping[str, Any]) -> str:
    """The seal a finding holds, or its tier; its status when it settles nothing. A solver run whose seal does not
    survive a second evaluation has none, whatever is stored."""
    if finding.get("status") != "passed":
        return str(finding.get("status"))
    if not holds_up(dict(finding)):
        return "no seal"
    return str(finding.get("seal") if finding.get("kind") == "continuum" else finding.get("tier") or "none")


def _reason(finding: Mapping[str, Any]) -> str:
    """Why a run failed, without its numbers, so that runs that failed alike fall together."""
    failed = next((c for c in finding.get("checks") or [] if c.get("passed") is False and str(c.get("name")).startswith("L")), None)
    text = str(failed["name"]) if failed else str(finding.get("error") or "no reason given")
    text = text.rpartition("last error: ")[2] or text
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    text = lines[-1] if lines else text  # the last line of a traceback names the error
    if failed is None:
        text = re.sub(r"[-+]?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?", "#", text)
    return clip(text, 160)


def _ranges_of(runs: Sequence[CanonicalRun]) -> dict[str, str]:
    """Where a group of runs lies: the range of each number they share, and the words all of them have."""
    out: dict[str, str] = {}
    for name in sorted(set.intersection(*(set(r.numbers) for r in runs)) if runs else ()):
        values, unit = [r.numbers[name][0] for r in runs], runs[0].numbers[name][1]
        low, high = f"{min(values):.4g}", f"{max(values):.4g}"
        out[name[2:]] = (low if low == high else f"{low} to {high}") + (f" {unit}" if unit else "")
    for name, value in sorted(runs[0].words.items() if runs else ()):
        if all(r.words.get(name) == value for r in runs):
            out[name[2:]] = clip(value, 60)
    return out


def _id_number(fid: str) -> int:
    digits = re.sub(r"\D", "", fid)
    return int(digits) if digits else 0


def _number(finding: Mapping[str, Any]) -> int:
    return _id_number(str(finding.get("id")))


def id_ranges(ids: Sequence[str]) -> str:
    """"F1-F4, F9": every id, in little room."""
    numbers = sorted({_id_number(i) for i in ids})
    runs: list[list[int]] = []
    for n in numbers:
        if runs and n == runs[-1][1] + 1:
            runs[-1][1] = n
        else:
            runs.append([n, n])
    return ", ".join(f"F{a}" if a == b else f"F{a}-F{b}" for a, b in runs)


__all__ = ["LEVELS", "MAX_STATE_TOKENS", "RoundResults", "clean_objectives", "clip", "crowded_out", "design_points",
           "frontier_gain", "full_record", "hypervolume", "id_ranges", "objective_values", "pareto_front", "reduce_state",
           "round_results", "seal_of"]
