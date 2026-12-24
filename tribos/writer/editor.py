"""
The copy editor: one rewrite of a drafted answer for the reader, changing presentation only.

The editor receives the question, the user's task outline, the code-computed results and the presentation issues found
by tribos.writer.lint, and returns the answer rewritten. Its output is accepted only when it keeps every quantity (sign,
value, unit), citation, negation and caveat of the draft and adds none (a rounded form of an existing number, or a value
from the computed results or the question, is allowed; see tribos.writer.edit_guard), and has fewer presentation issues
than the draft.
"""

from __future__ import annotations

import json
from html import escape
from typing import Any

from .edit_guard import IDENT_RE, Quantity, changed_meaning, changed_quantities, quantities, rounds_to
from .lint import Issue

EDITOR_SYSTEM_PROMPT = """\
You are the copy editor of a technical answer in mathematics, physics or engineering. You receive a draft that is \
mathematically checked but badly presented, and you rewrite it for the researcher who asked the question.

<editing_rules>
1. Change presentation only. Keep every result, equation, value, unit, citation and link of the draft, and every \
statement about what was or was not checked. Do not add facts. You may add a value from <computed_results> where the \
question asks for it and the draft omitted it, quoting it as given (to at most 6 significant figures). An edit that \
changes or drops a number, sign, unit, negation, caveat or confidence level is discarded.
2. Open with the key result, without a heading above it and without stock headings such as "Executive Summary" or \
"Conclusion". Then, when <answer_outline> is present, write one section per task in the user's order, headed \
"### <number>. <short title from the user's wording>"; otherwise use a heading only where the answer has several separate \
parts, and let it name its content. Keep a stated confidence level where the draft has one, and \
"Evidence limitations" or "Suggested next experiments" only if the draft has them and they are useful.
3. Write for the reader: never mention agents, tools, pipelines, "the evidence", tags, internal ids (q1, req-2), tool \
names, sandboxes or what was "quoted exactly"; describe checks as mathematics ("substituting x(t) back gives the forcing \
term identically").
4. Mathematics in LaTeX ($...$, $$...$$ with aligned for derivations), never computer-algebra syntax such as 5*cos(4*t)/13 \
or sqrt(391); drop pasted raw tool output entirely and state its meaning in one sentence. Exact values first, then a \
decimal with a sensible number of significant figures; never show more than 10 significant digits.
5. Lists of values go in a Markdown table with units in the headers.
6. Output only the rewritten answer in Markdown: no preamble, no notes about the edit.
</editing_rules>
"""


def copy_edit_enabled() -> bool:
    """Whether a model may rewrite a draft for presentation. The deterministic clean-up (lint.clean_presentation) does
    not depend on it."""
    from ..config.settings import get_bool

    return bool(get_bool("TRIBOS_LLM_COPY_EDIT_ENABLED"))


def guard_view(computed: dict[str, Any] | None) -> dict[str, Any]:
    """The computed results as evidence for number checks: without the dense plotting samples (the solution curve,
    the frequency response), which would make almost any number look sourced."""
    return {k: v for k, v in (computed or {}).items() if k not in ("curve", "frequency_response")}


def build_editor_request(question: str, draft: str, issues: list[Issue], outline: str, computed: dict[str, Any] | None) -> str:
    computed = guard_view(computed) if computed else None
    issue_lines = "\n".join(f"- {i.detail}" + (f": \"{i.excerpt[:140]}\"" if i.excerpt else "") for i in issues[:40])
    parts = [f"<question>\n{escape(question, quote=False)}\n</question>"]
    if outline:
        parts.append(f"<answer_outline>\n{escape(outline, quote=False)}\n</answer_outline>")
    if computed:
        parts.append(f"<computed_results>\n{escape(json.dumps(computed, default=str)[:12000], quote=False)}\n</computed_results>")
    parts.append(f"<presentation_issues>\n{escape(issue_lines, quote=False)}\n</presentation_issues>")
    parts.append(f"<draft>\n{escape(draft, quote=False)}\n</draft>")
    parts.append("Rewrite the draft following the editing rules.")
    return "\n\n".join(parts)


def _explained(shown: Quantity, sources: list[Quantity]) -> bool:
    """Whether a source states this signed value, exactly or before rounding. Small integers are no exception: a changed
    "12 mm" or "7 kN" is as wrong as a changed decimal."""
    return any(rounds_to(shown, s) for s in sources)


def unexplained_numbers(edited: str, *sources: str) -> list[str]:
    """Numbers in the edited text that are neither in a source nor a rounding of a source value (units are not compared;
    `accept_edit` does that)."""
    pool = [q for s in sources for q in quantities(s or "")]
    return [q.number for q in quantities(edited) if not _explained(q, pool)]


def lost_identifiers(draft: str, edited: str) -> list[str]:
    kept = {x.lower().rstrip(".,;") for x in IDENT_RE.findall(edited)}
    return [x for x in IDENT_RE.findall(draft) if x.lower().rstrip(".,;") not in kept]


def accept_edit(question: str, draft: str, edited: str, computed: dict[str, Any] | None) -> tuple[bool, str]:
    """Whether the editor's text may replace the draft, and why not."""
    if not edited or len(edited.split()) < max(12, len(draft.split()) // 4):
        return False, "the edit is empty or drops most of the answer"
    lost = lost_identifiers(draft, edited)
    if lost:
        return False, f"the edit drops citations or links: {', '.join(lost[:4])}"
    facts = json.dumps(guard_view(computed), default=str)
    new = lost_identifiers(edited, f"{draft} {question} {facts}")
    if new:
        return False, f"the edit adds citations or links: {', '.join(new[:4])}"
    why = changed_quantities(draft, edited, question, facts) or changed_meaning(draft, edited)
    return why is None, why or ""


__all__ = ["EDITOR_SYSTEM_PROMPT", "accept_edit", "build_editor_request", "copy_edit_enabled", "lost_identifiers",
           "unexplained_numbers"]
