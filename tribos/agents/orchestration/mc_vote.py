"""
Self-consistency for choose-one questions (opt-in: TRIBOS_MC_VOTES, the number of drafts that vote).

The same question answered twice can pick different options (run-to-run variation on GPQA items, 2026-11-07). Majority
voting over independent drafts (Wang et al., "Self-Consistency Improves Chain of Thought Reasoning", ICLR 2023) is a
different mechanism from adjudicating one disagreement, which was tried as an independent cross-check and removed: it
only overturned right answers (docs/benchmarks/2026-11-06-failure-analysis.md). Here no draft is judged, the most
frequent option wins, and a tie keeps the first draft.

Off by default (1 vote): it multiplies the drafting cost by the number of votes. Set 3 or 5 to use it.
"""

from __future__ import annotations

import asyncio
import re
from collections import Counter
from typing import TYPE_CHECKING, Any

from .context import RunContext, logger

if TYPE_CHECKING:
    from ...agentic.budget import Allocation

DRAFT_TIMEOUT_S = 240.0
_ANSWER_RE = re.compile(r"(?i)\banswer\s*[:\-]?\s*\**\s*\(?([A-H])\)?(?![A-Za-z])")
_LEAD_RE = re.compile(r"^\s*(?:#+\s*)?\**\s*\(([A-H])\)")


def answer_letter(text: str, letters: str) -> str:
    """The option a draft chooses: its last "Answer: X", else the option it opens with, else ""."""
    found = [m.group(1).upper() for m in _ANSWER_RE.finditer(text or "")]
    found = [x for x in found if x in letters]
    if found:
        return found[-1]
    m = _LEAD_RE.match(text or "")
    return m.group(1).upper() if m and m.group(1).upper() in letters else ""


def votes_setting() -> int:
    from ...config.settings import get_int

    try:
        return max(1, int(get_int("TRIBOS_MC_VOTES")))
    except Exception:  # noqa: BLE001
        return 1


def tally(first: str, others: list[str]) -> tuple[str, Counter[str]]:
    """The winning option: the most frequent; on a tie with the first draft's option, the first draft's."""
    counts = Counter([first] + [x for x in others if x])
    best = max(counts.values())
    winners = [k for k, v in counts.items() if v == best]
    return (first if first in winners else sorted(winners)[0]), counts


# At temperature 0 every vote is the same draft again.
VOTE_TEMPERATURE = 0.7


async def mc_vote(run: RunContext) -> None:
    """Replace the draft by one choosing the majority option of `TRIBOS_MC_VOTES` independent drafts."""
    k = votes_setting()
    draft = run.candidate_response or ""
    if k <= 1 or not draft.strip() or not run.llm_ok or not run.synthesis_prompt:
        return
    from ..question_text import is_choice_question, option_texts

    question = run.clean_query or run.resolved_query or run.query or ""
    if not is_choice_question(question):
        return
    letters = "".join(chr(ord("A") + i) for i in range(len(option_texts(question))))
    first = answer_letter(draft, letters)
    if not first:
        return
    from .agent_rounds import parallel_allocations
    from .llm_call import ask

    prompt = run.synthesis_prompt
    allocations: list[Allocation | None] = [None] * (k - 1)
    budget = getattr(run.agent_state, "budget", None) if run.agent_state is not None else None
    if budget is not None:
        # One extra draft can only tie with the first, which then stays: fewer than two are not worth their cost.
        allocations = [*parallel_allocations(budget, "mc_vote", len(run.system_prompt) + len(prompt), len(draft), k - 1,
                                             at_least=min(2, k - 1))]
        if not allocations:
            return
    await run.emit("mc_vote", f"Drafting {len(allocations)} more answers to vote on the option", status="running")
    results = await asyncio.gather(
        *(ask(run, run.system_prompt, prompt, timeout_s=DRAFT_TIMEOUT_S, model=run.synthesis_model, allocation=a,
              temperature=VOTE_TEMPERATURE)
          for a in allocations), return_exceptions=True)
    texts = [t for t in results if isinstance(t, str) and t]
    for t in results:
        if isinstance(t, BaseException):
            logger.info("mc-vote: a draft failed: %s", t)
    chosen, counts = tally(first, [answer_letter(t, letters) for t in texts])
    record: dict[str, Any] = {"votes": dict(counts), "drafts": 1 + len(texts), "first": first, "chosen": chosen,
                              "replaced": chosen != first}
    run.execution_artifacts["mc_vote"] = record
    if chosen == first:
        await run.emit("mc_vote", f"Kept option {first}", f"votes {dict(counts)}", status="done")
        return
    replacement = next(t for t in texts if answer_letter(t, letters) == chosen)
    run.cut_off = ""  # a whole answer of its own
    run.candidate_response = replacement
    run.streamed_draft = replacement
    await run.send({"type": "content_reset", "reason": "mc_vote"})
    await run.send({"type": "content_delta", "delta": replacement})
    await run.emit("mc_vote", f"Majority chose option {chosen} over the first draft's {first}", f"votes {dict(counts)}",
                   status="done")


__all__ = ["answer_letter", "mc_vote", "tally", "votes_setting"]
