"""
Best-of-N drafting with the math auditor as the verifier (docs/plans/tribos-research-upgrade-plan.md 2.2).

When the first draft of a mathematical answer has a statement the auditor (tribos.verify.math_claims) finds false, and
no code module already computed the answer, a few alternative drafts are written in parallel from the same prompt and
audited the same way; the draft with the fewest failed and most passed statements is kept. Tool-integrated
verification of candidates outperforms a larger single model under the same compute (T1, arXiv 2504.04718), and
matched-compute studies favour this over critic debate.

It never runs for an answer that code computed (computed_results covers it) or for a draft with no failed statement.
Every extra call is admitted by the run budget before it starts (its prompt and its largest reply) and settled when it
ends, so parallel drafts cannot overspend it: fewer alternatives are written when fewer fit, and none when none does.
"""

from __future__ import annotations

import asyncio
import re
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from .context import RunContext, logger, mark_layer
from .whole_answer import lost_from, settle_cut_off

if TYPE_CHECKING:
    from ...agentic.budget import Allocation

EXTRA_DRAFTS = {"low": 0, "medium": 2, "high": 2, "ultra": 4, "max": 4}
DRAFT_TIMEOUT_S = 240.0
ALTERNATIVE_TEMPERATURE = 0.7  # at 0 the alternatives repeat the draft that failed


def _score(audit: Any) -> tuple[int, int]:
    """(failed, -passed): lower is better."""
    claims = getattr(audit, "claims", None) or []
    failed = sum(1 for c in claims if getattr(c, "status", "") == "failed")
    passed = sum(1 for c in claims if getattr(c, "status", "") == "passed")
    return failed, -passed


_VALUE_RE = re.compile(
    r"(?<![\w.])(\d+(?:\.\d+)?)(?:\s*[×*]\s*10\s*\^\s*(-?\d+))?(?![\w.]*\d)\s*(°\s?C|[A-Za-zµμΩ][A-Za-z]*(?:[/·^]-?[A-Za-z0-9]+)*|%)?"
)
_MARKUP = (  # LaTeX around a number and its unit, in the order in which it is taken away
    (re.compile(r"\\(?:mathrm|text|textbf|mathbf|operatorname|rm|bf|left|right)(?![A-Za-z])"), ""),
    (re.compile(r"\^\s*\{?\s*\\circ\s*\}?"), "°"),
    (re.compile(r"\\(?:times|cdot)(?![A-Za-z])"), " × "),
    (re.compile(r"(?<=\d)(?:\\[,;]|\{,\}|\u202f|,)(?=\d{3}(?!\d))"), ""),
    (re.compile(r"\\[,;:! ]|~|\\[A-Za-z]+"), " "),
    (re.compile(r"[{}$\\*]"), ""),
)


def _values(text: str) -> list[tuple[float, str, int]]:
    """The numbers of a text, each with the unit written after it ("" when none) and its count of significant digits."""
    from ...verify.verifier import cased_unit_key

    text = (text or "").translate(str.maketrans("⁰¹²³⁴⁵⁶⁷⁸⁹−", "0123456789-"))
    for pattern, new in _MARKUP:
        text = pattern.sub(new, text)
    found = []
    for m in _VALUE_RE.finditer(text):
        power = int(m.group(2) or 0)
        if abs(power) > 30:
            continue
        unit, scale = cased_unit_key(re.sub(r"\s", "", m.group(3) or ""))
        digits = len((m.group(1).replace(".", "") if "." in m.group(1) else m.group(1).rstrip("0")).lstrip("0"))
        found.append((float(m.group(1)) * 10.0**power * scale, unit if m.group(3) else "", digits))
    return found


def _missing(values: list[tuple[float, str, int]], text: str) -> list[tuple[float, str, int]]:
    """The values that `text` does not contain, to a thousandth, whatever unit or prefix it gives them."""
    there = [w for w, _unit, _digits in _values(text)]
    factors = (1.0, 1e3, 1e-3, 1e6, 1e-6, 60.0, 1 / 60.0)
    return [v for v in values if not any(abs(v[0] * f - w) <= 1e-3 * abs(w) for w in there for f in factors)]


def _changes_other_results(draft: str, alternative: str, failures: list[str], question: str) -> bool:
    """Whether an alternative keeps the values of the statements judged false and changes another result instead: a value
    of four digits or more is gone, and another one in the same unit is new. It has corrected nothing then. The statement
    was a false alarm or is still wrong, and a different result for another part is no reason to prefer a draft. A
    statement such as "h(0) = 0.40 m" has no value that shows whether it was corrected: it is taken as kept."""
    judged = [v for v in _values(" ".join(failures)) if v[2] >= 3]
    if _missing(judged, alternative):
        return False

    def results(text: str) -> list[tuple[float, str, int]]:
        return [v for v in _values(text) if v[1] and v[2] >= 4]

    lost = {unit for _v, unit, _d in _missing(results(draft), alternative)}
    new = {unit for _v, unit, _d in _missing(results(alternative), f"{draft}\n{question}")}
    return bool(lost & new)


def _says_enough(score: tuple[int, int], text: str, first_score: tuple[int, int], draft: str) -> bool:
    """A draft with no false statement because it hardly states anything is not better: a replacement keeps at least half
    of the first draft's proven statements, and is not a fraction of its length."""
    return -score[1] >= (-first_score[1] + 1) // 2 and len(text) >= len(draft) / 4


async def best_of_n(run: RunContext) -> None:
    """Replace a first draft that has failed mathematical statements by the best of a few audited alternatives."""
    from ...config.settings import get_bool

    if not get_bool("TRIBOS_BEST_OF_N"):
        return
    draft = run.candidate_response or ""
    if not draft.strip() or not run.llm_ok or not run.synthesis_prompt:
        return
    from ...verify.math_claims import audit_answer
    from .presentation import computations_cover_question

    if computations_cover_question(run.tool_results):
        return
    question = run.clean_query or run.resolved_query or run.query or ""
    mark_layer(run, "best_of_n")
    try:
        first = await asyncio.to_thread(audit_answer, draft, question, run.tool_results)
    except Exception as exc:  # noqa: BLE001 - selection is an improvement, never a reason to fail the run
        logger.info("best-of-n: audit failed: %s", exc)
        return
    first_score = _score(first)
    if first_score[0] == 0:
        return  # no false statement: nothing to choose between
    # Kept with the run: which statements cost the extra drafts, so a false alarm of the checker can be found later.
    failures = [c.text for c in (first.failed or [])]
    judged_false = [{"text": c.text[:300], "detail": c.detail[:200]} for c in (first.failed or [])[:8]]
    run.execution_artifacts["best_of_n_failed_statements"] = judged_false
    logger.info("best-of-n: statements judged false in the first draft: %s", judged_false)
    effort = str((run.agent_options or {}).get("effort_level") or "medium")
    extra = EXTRA_DRAFTS.get(effort, 2)
    budget = getattr(run.agent_state, "budget", None) if run.agent_state is not None else None
    if extra <= 0:
        return
    from .agent_rounds import parallel_allocations

    # Generator-Verifier-Reviser (Aletheia): a draft with a few false statements is revised in place; only a draft the
    # revision cannot fix, or one with many false statements, is regenerated.
    revised: tuple[tuple[int, int], str] | None = None
    messages = _revision(run, draft, first)
    allocated: list[Allocation] = []
    if budget is not None and first_score[0] <= MINOR_FAILURES:
        prompt_chars = len(run.system_prompt or "") + sum(len(text) for _role, text in messages)
        allocated = parallel_allocations(budget, "best_of_n", prompt_chars, len(draft), 1)
    if first_score[0] <= MINOR_FAILURES and (budget is None or allocated):
        await run.emit("best_of_n", f"Revising {first_score[0]} false statement(s) in the draft", status="running")
        try:
            text = await _write(run, messages, allocated[0] if allocated else None)
            audit = await asyncio.to_thread(audit_answer, text, question, run.tool_results) if text else None
            if audit is not None:
                revised = (_score(audit), text)
        except Exception as exc:  # noqa: BLE001
            logger.info("best-of-n: revision failed: %s", exc)
        if revised is not None and (_changes_other_results(draft, revised[1], failures, question)
                                    or not _says_enough(revised[0], revised[1], first_score, draft)
                                    or lost_from(draft, revised[1], [_Judged(text) for text in failures], question)):
            revised = None  # it corrected nothing, or lost a part of the answer
        if revised is not None and revised[0][0] == 0:
            await _keep(run, draft, first_score, [(first_score, draft), revised], revised, mode="revised")
            return

    allocations: list[Allocation | None] = [None] * extra
    if budget is not None:
        prompt_chars = len(run.system_prompt or "") + len(run.synthesis_prompt)
        allocations = [*parallel_allocations(budget, "best_of_n", prompt_chars, len(draft), extra)]
    if not allocations and revised is None:
        return  # the budget has no room for another draft: the first one stands
    if allocations:
        await run.emit("best_of_n", f"Drafting {len(allocations)} alternatives: the first draft has "
                                    f"{first_score[0]} false statement(s)", status="running")
    texts = await asyncio.gather(*(_write(run, run.synthesis_prompt, a, ALTERNATIVE_TEMPERATURE) for a in allocations), return_exceptions=True)
    scored: list[tuple[tuple[int, int], str]] = [(first_score, draft)] + ([revised] if revised else [])
    for alternative in texts:
        if isinstance(alternative, str) and alternative:
            try:
                audit = await asyncio.to_thread(audit_answer, alternative, question, run.tool_results)
            except Exception:  # noqa: BLE001
                continue
            if (not _changes_other_results(draft, alternative, failures, question)
                    and _says_enough(_score(audit), alternative, first_score, draft)):
                scored.append((_score(audit), alternative))
    await _keep(run, draft, first_score, scored, min(scored, key=lambda s: s[0]), mode="best_of_n")


@dataclass(frozen=True)
class _Judged:
    """A statement judged false, as `lost_from` reads a defect."""

    claim: str


MINOR_FAILURES = 2  # at most this many false statements: revise the draft before drafting alternatives

_REVISE_INSTRUCTION = """An exact checker found these statements in your draft false:
{failures}

Rewrite the complete answer. Correct exactly these statements and anything that depends on them; keep everything else (structure, citations, verified values) unchanged. Do not mention the checker or that the answer was revised."""


def _revision(run: RunContext, draft: str, audit: Any) -> list[tuple[str, str]]:
    """The conversation that asks the model to correct the draft's failed statements."""
    failures = "\n".join(f"- {c.text[:300]}" + (f" (checker: {c.detail[:200]})" if c.detail else "")
                         for c in (getattr(audit, "failed", None) or [])[:8])
    return [("user", run.synthesis_prompt), ("assistant", draft), ("user", _REVISE_INSTRUCTION.format(failures=failures))]


async def _write(run: RunContext, messages: list[tuple[str, str]] | str, allocation: Allocation | None,
                 temperature: float | None = None) -> str:
    """One whole answer from the synthesis model, paid from its allocation (None: the run has no budget)."""
    from .llm_call import ask

    return (await ask(run, run.system_prompt, messages, timeout_s=DRAFT_TIMEOUT_S, model=run.synthesis_model,
                      allocation=allocation, temperature=temperature)).strip()


async def _keep(run: RunContext, draft: str, first_score: tuple[int, int], scored: list[tuple[tuple[int, int], str]],
                chosen: tuple[tuple[int, int], str], *, mode: str) -> None:
    best_score, best = chosen
    record = {"candidates": len(scored), "mode": mode, "first": {"failed": first_score[0], "passed": -first_score[1]},
              "kept": {"failed": best_score[0], "passed": -best_score[1]}, "replaced": best is not draft}
    run.execution_artifacts["best_of_n"] = record
    mark_layer(run, "best_of_n", worked=True)
    if best is draft:
        await run.emit("best_of_n", "Kept the first draft", f"{len(scored)} drafts audited; none had fewer false "
                                                           "statements", status="done")
        return
    settle_cut_off(run, draft, best)
    run.candidate_response = best
    run.streamed_draft = best
    await run.send({"type": "content_reset", "reason": "best_of_n"})
    await run.send({"type": "content_delta", "delta": best})
    title = "Revised the false statements" if mode == "revised" else "Kept the most accurate of the drafts"
    await run.emit("best_of_n", title,
                   f"{len(scored)} drafts audited; false statements {first_score[0]} -> {best_score[0]}", status="done")


__all__ = ["best_of_n"]
