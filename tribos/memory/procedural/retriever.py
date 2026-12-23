"""
Recall of procedural skills: hard filters first, then a hybrid ranking, then a hard cap.

A skill is a candidate for recall only when it is verified, belongs to a scope the caller may read, uses an engine the
caller is about to use, and its envelope does not exclude the question. What passes is ranked by BM25 and by similarity
(a locally cached embedding model when TRIBOS_TOOL_EMBEDDINGS names one, else the cosine of character trigrams), fused
by reciprocal rank. At most MAX_TOP_K skills are returned: more of them distract the model more than they help.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from collections.abc import Collection, Sequence
from dataclasses import dataclass

from .models import Regime, Skill
from .store import SkillStore

MAX_TOP_K = 3
REFERENCE_BUDGET_CHARS = 6000  # about 1500 tokens for all recalled skills together
_RRF = 60
_STATED = 0.75  # share of a condition's words the question must contain for the condition to count as stated
_PRECONDITION = 0.5

_ENGINE_OF_PREFIX = {
    "dynamis": "dynamis",
    "oderun": "dynamis",
    "axiom": "axiom",
    "calcula": "calcula",
    "analysis": "calcula",
    "physis": "physis",
}
_NUMBER = r"([-+]?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?)"


def engine_of_tool(tool: str) -> str | None:
    if tool == "axiom_formal_check":
        return "lean"
    return _ENGINE_OF_PREFIX.get(tool.split("_", 1)[0])


@dataclass(frozen=True)
class Recalled:
    skill: Skill
    score: float


def _stems(text: str) -> set[str]:
    from tribos.agents.context_gate import tokens

    return {w[:6] for w in tokens(text) if not w[0].isdigit()}


def _coverage(condition: str, query: set[str]) -> float:
    words = _stems(condition)
    return len(words & query) / len(words) if words else 0.0


def _outside(regime: Regime, query: str) -> bool:
    """The question states a value of the group ("Re = 5000") and it lies outside the range."""
    for m in re.finditer(rf"(?<![A-Za-z]){re.escape(regime.group)}\s*(?:=|≈|~|\bis\b|\bof\b)\s*{_NUMBER}", query, re.I):
        value = float(m.group(1))
        if (regime.low is not None and value < regime.low) or (regime.high is not None and value > regime.high):
            return True
    return False


def applies(skill: Skill, query: str, engines: Collection[str]) -> bool:
    """The hard filter. Anything but a verified skill fails it."""
    if skill.status != "verified" or not set(skill.engines) & set(engines):
        return False
    words = _stems(query)
    envelope = skill.validity_envelope
    if any(_coverage(c, words) >= _STATED for c in envelope.not_applicable_when):
        return False
    if any(_outside(r, query) for r in envelope.regimes):
        return False
    tagged = any(_stems(t) and _stems(t) <= words for t in skill.domain_tags)
    return tagged or any(_coverage(c, words) >= _PRECONDITION for c in skill.preconditions)


def _document(skill: Skill) -> str:
    return " ".join(
        [
            skill.skill_id.replace(".", " ").replace("_", " "),
            skill.summary,
            *skill.domain_tags,
            *skill.preconditions,
            *(s.action for s in skill.procedure_steps),
            skill.failure_signature,
        ]
    )


def _trigrams(text: str) -> Counter[str]:
    text = f" {re.sub(r'[^a-z0-9]+', ' ', text.lower()).strip()} "
    return Counter(text[i : i + 3] for i in range(len(text) - 2))


def _similarities(query: str, docs: list[str]) -> list[float]:
    from tribos.agentic.tool_retrieval import _dense_ranking

    dense = _dense_ranking(query, docs)
    if dense is not None:
        return [1.0 / (1 + dense.index(i)) for i in range(len(docs))]
    q = _trigrams(query)
    norm = math.sqrt(sum(n * n for n in q.values())) or 1.0
    out = []
    for doc in docs:
        d = _trigrams(doc)
        size = math.sqrt(sum(n * n for n in d.values())) or 1.0
        out.append(sum(n * d[t] for t, n in q.items()) / (norm * size))
    return out


def _ranks(scores: Sequence[float]) -> list[int]:
    order = sorted(range(len(scores)), key=lambda i: (-scores[i], i))
    ranks = [0] * len(scores)
    for place, i in enumerate(order, 1):
        ranks[i] = place
    return ranks


def retrieve(
    store: SkillStore, query: str, *, scopes: Sequence[str], engines: Collection[str], top_k: int = MAX_TOP_K
) -> list[Recalled]:
    """The best matching verified skills, at most MAX_TOP_K whatever the caller asks for."""
    from tribos.agents.context_gate import bm25, tokens

    if not query.strip() or not scopes or not engines:
        return []
    skills = [s for s in store.list_skills(scopes, ["verified"]) if applies(s, query, engines)]
    if not skills:
        return []
    docs = [_document(s) for s in skills]
    lexical = _ranks(bm25(tokens(query), [tokens(d) for d in docs]))
    similar = _ranks(_similarities(query, docs))
    fused = [1 / (_RRF + a) + 1 / (_RRF + b) for a, b in zip(lexical, similar, strict=True)]
    best = sorted(range(len(skills)), key=lambda i: (-fused[i], skills[i].skill_id))
    return [Recalled(skills[i], fused[i]) for i in best[: max(0, min(int(top_k), MAX_TOP_K))]]


def render(skill: Skill) -> str:
    """The skill as text for a prompt: the method and its limits, without results, sources or statistics."""
    envelope = skill.validity_envelope
    lines = [f"{skill.kind} {skill.ref}: {skill.summary}", f"Engines: {', '.join(skill.engines)}"]
    if skill.failure_signature:
        lines.append(f"Failure it avoids: {skill.failure_signature}")
    lines += [f"Requires: {c}" for c in skill.preconditions]
    lines += [f"Does not apply when: {c}" for c in envelope.not_applicable_when]
    lines += [
        f"Seen to work for {r.group}"
        + (f" from {r.low:g}" if r.low is not None else "")
        + (f" up to {r.high:g}" if r.high is not None else "")
        for r in envelope.regimes
    ]
    lines += [f"Assumes: {a}" for a in envelope.assumptions]
    if envelope.units:
        lines.append("Units: " + ", ".join(f"{k} in {v}" for k, v in envelope.units.items()))
    for n, step in enumerate(skill.procedure_steps, 1):
        after = f" (after {', '.join(step.depends_on)})" if step.depends_on else ""
        uses = f" [skill {step.uses_skill}]" if step.uses_skill else ""
        lines.append(f"{n}. {step.id}: {step.action}{uses}{after}")
    lines += [f"Template ({skill.template_language}):", skill.executable_template.rstrip()]
    return "\n".join(lines)


def reference_block(
    recalled: Sequence[Recalled], budget_chars: int = REFERENCE_BUDGET_CHARS
) -> tuple[str, list[Skill]]:
    """The prompt text for the recalled skills and the skills it holds: gated to the budget, then marked as data."""
    from tribos.agentic.guardrails import PROCEDURE_RULE, spotlight_procedure
    from tribos.agents.context_gate import gate_procedures

    wrapped = [(r.skill, spotlight_procedure(render(r.skill), r.skill.ref)) for r in recalled]
    room = min(budget_chars, REFERENCE_BUDGET_CHARS) - len(PROCEDURE_RULE) - 1
    kept = gate_procedures([text for _, text in wrapped], room, MAX_TOP_K)
    if not kept:
        return "", []
    return "\n".join([PROCEDURE_RULE, *(wrapped[i][1] for i in kept)]), [wrapped[i][0] for i in kept]


__all__ = [
    "MAX_TOP_K",
    "REFERENCE_BUDGET_CHARS",
    "Recalled",
    "applies",
    "engine_of_tool",
    "reference_block",
    "render",
    "retrieve",
]
