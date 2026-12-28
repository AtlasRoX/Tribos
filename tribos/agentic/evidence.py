"""
Evidence XML for results that agentic phases added to tool_results (keys 'agent.<phase>.<n>.<tool>').

Literature payloads (ranked_passages) render as citable <document> elements like the pipeline's own
literature section; web results and other free text are spotlighted as untrusted data; everything else is
compact JSON. Phases that render their own section set render=False on the result label.
"""

from __future__ import annotations

import json
from html import escape
from typing import Any

from .guardrails import spotlight

_MAX_JSON_CHARS = 3000
_MAX_PASSAGES = 5
_PASSAGE_CHARS = 700


def _attr(value: Any) -> str:
    return escape("" if value is None else str(value), quote=True)


def _shorten(value: Any, rows: int, chars: int) -> Any:
    """The value with images removed, and long lists and texts shortened; each place that lost something says so."""
    if isinstance(value, dict):
        return {k: _shorten(v, rows, chars) for k, v in value.items()
                if not str(k).endswith(("_base64_png", "_png", "base64"))}
    if isinstance(value, list | tuple):
        if len(value) <= rows:
            return [_shorten(v, rows, chars) for v in value]
        head = rows - rows // 2
        tail = value[len(value) - rows // 2:]  # the end of a series is often the answer
        return [*(_shorten(v, rows, chars) for v in value[:head]), f"... {len(value) - rows} more ...",
                *(_shorten(v, rows, chars) for v in tail)]
    if isinstance(value, str) and len(value) > chars:
        return f"{value[:chars]} ... {len(value) - chars} more characters ..."
    return value


def _compact(data: Any) -> str:
    """A result as JSON of at most _MAX_JSON_CHARS characters. Lists and long texts are shortened before anything is
    dropped, so that a long series does not push the values that follow it out of the evidence."""
    text = ""
    for rows, chars in ((40, 2000), (12, 800), (6, 400), (2, 160)):
        try:
            text = json.dumps(_shorten(data, rows, chars), default=str, ensure_ascii=False)
        except (TypeError, ValueError):
            text = str(data)
        if len(text) <= _MAX_JSON_CHARS:
            return text
    # With more names than room for values ("key_0": ..., 1000 times) the shares would show none of them.
    if not isinstance(data, dict) or not data or sum(len(str(k)) + 30 for k in data) > _MAX_JSON_CHARS:
        return text[:_MAX_JSON_CHARS] + " ...(truncated: the rest of this result is not shown)"
    # Every field keeps a share, the short ones first, so that a long field cannot push out a warning or a unit.
    fields = {str(k): json.dumps(v, default=str, ensure_ascii=False) for k, v in _shorten(data, 2, 160).items()}
    left, shown = _MAX_JSON_CHARS, {}
    for n, (k, v) in enumerate(sorted(fields.items(), key=lambda kv: len(kv[1]))):
        share = max(0, left // (len(fields) - n) - len(k) - 6)
        shown[k] = v if len(v) <= share else v[:max(0, share - 16)] + " ...(truncated)"
        left -= len(shown[k]) + len(k) + 6
    return "{" + ", ".join(f'"{k}": {shown[k]}' for k in fields) + "}"


def render_result(key: str, result: Any, label: dict[str, str]) -> str:
    data = getattr(result, "data", None)
    tool = getattr(result, "tool_name", "")
    head = (
        f'<tool_output key="{_attr(key)}" tool="{_attr(tool)}" phase="{_attr(label.get("phase"))}" '
        f'purpose="{_attr(label.get("purpose"))}">'
    )
    body: list[str] = []
    if isinstance(data, dict) and isinstance(data.get("ranked_passages"), list):
        # Exact-identifier lookups and correction linkage (papersearch limitations): what was and was not retrieved.
        for note in (data.get("limitations") or [])[:6]:
            if isinstance(note, str) and note.strip():
                body.append(f"<search_note>{escape(note.strip()[:400])}</search_note>")
        relaxed = (data.get("retrieval") or {}).get("anchor_relaxed") or []
        if relaxed:
            body.append(
                f"<search_note>No retrieved record names {escape(', '.join(map(str, relaxed)))}; these passages are "
                "about the broader subject.</search_note>"
            )
        for i, p in enumerate(data["ranked_passages"][:_MAX_PASSAGES], 1):
            if not isinstance(p, dict):
                continue
            text = str(p.get("passage_text", ""))
            if len(text) > _PASSAGE_CHARS:
                text = text[:_PASSAGE_CHARS].rsplit(" ", 1)[0] + " [...]"
            from ..agents.prompts import (
                level_attr,  # the same "evidence_level" label the synthesis evidence carries
            )

            level = level_attr(p).strip()
            pmid = str(p.get("pmid") or "")
            # The paper's own title and record URL: an answer asked for "exact title" and "source URL" needs them.
            url = str(p.get("url") or "") or (f"https://pubmed.ncbi.nlm.nih.gov/{pmid}/" if pmid.isdigit() else "")
            body.append(
                f'<document index="{i}" pmid="{_attr(pmid)}" doi="{_attr(p.get("doi") or "")}" '
                f'title="{_attr(p.get("title") or "")}" url="{_attr(url)}" '
                f'citation="{_attr(p.get("citation") or p.get("citation_label") or "")}" '
                f'setting="{_attr(p.get("grade_label") or p.get("experimental_setting") or "unspecified")}"'
                f'{" " + level if level else ""}>'
                f"{escape(text)}</document>"
            )
    elif isinstance(data, dict) and isinstance(data.get("results"), list) and tool.startswith("websurfer"):
        from ..utils.source_authority import record_url, source_authority

        for r in data["results"][:4]:
            if isinstance(r, dict):
                body.append(
                    f'<result url="{_attr(record_url(r))}" title="{_attr(r.get("title"))}" '
                    f'authority="{source_authority(record_url(r))}">'
                    + spotlight(str(r.get("snippet") or r.get("content") or ""), str(r.get("url") or "web"), 500)
                    + "</result>"
                )
    else:
        from ..agents.stem_evidence import render_tool_result

        dedicated = render_tool_result(result)
        body.extend(dedicated if dedicated else [f"<data>{escape(_compact(data), quote=False)}</data>"])
    return "\n".join([head, *body, "</tool_output>"])


def render_agent_evidence(tool_results: dict[str, Any], labels: dict[str, dict[str, str]], sections: list[str]) -> list[str]:
    """XML sections for agentic results that succeeded, plus the phases' own sections."""
    rendered: list[str] = []
    for key, label in labels.items():
        res = tool_results.get(key)
        if res is None or not getattr(res, "success", False) or not label.get("render"):
            continue
        rendered.append(render_result(key, res, label))
    out: list[str] = []
    if rendered:
        out.append('<agent_evidence note="gathered by follow-up agent steps; the same grounding and citation rules apply">')
        out.extend(rendered)
        out.append("</agent_evidence>")
    out.extend(s for s in sections if s and s.strip())
    return out
