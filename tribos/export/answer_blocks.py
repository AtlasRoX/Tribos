"""
What an answer shows besides its prose: figures, and the ```ui blocks the web app draws as cards.

A document has no cards, so each block is written as Markdown (a table, a quote, a list, an equation) and a chart is
drawn. Figures are named "figure-1.png", ... and stand in the answer as Markdown images; the renderers insert the
picture of that name and never open a file or an address an answer names.
"""

from __future__ import annotations

import json
import re
from typing import Any

MAX_FIGURES = 12
_UI_RE = re.compile(r"^[ \t]*```ui[ \t]*\n(.*?)^[ \t]*```[ \t]*$", re.S | re.M)
_FIGURE_RE = re.compile(r"^[ \t]*!\[([^\]\n]*)\]\((figure-\d+\.png)\)[ \t]*$", re.M)


def _cell(value: Any) -> str:
    return str("" if value is None else value).replace("|", "\\|").replace("\n", " ").strip()


def _table(header: list[str], rows: list[list[Any]]) -> str:
    lines = [header, ["---"] * len(header), *rows]
    return "\n".join("| " + " | ".join(_cell(c) for c in row) + " |" for row in lines)


def add_figure(figures: dict[str, bytes], png: bytes, title: Any) -> str:
    """Keep the picture and return the Markdown line that stands for it ("" when there are too many)."""
    if len(figures) >= MAX_FIGURES:
        return ""
    name = f"figure-{len(figures) + 1}.png"
    figures[name] = png
    return f"![{re.sub(r'[\[\]\s]+', ' ', str(title or '')).strip() or 'Figure'}]({name})"


def _block(block: dict[str, Any], figures: dict[str, bytes]) -> str:
    title = f"**{_cell(block['title'])}**\n\n" if block.get("title") else ""
    kind = block["type"]
    if kind == "chart":
        from ..files import _png

        return add_figure(figures, _png(block), block.get("title"))
    if kind == "stats":
        noted = any(i.get("note") for i in block["items"])
        rows = [[i["label"], f"{i['value']} {i.get('unit') or ''}".strip(), *([i.get("note")] if noted else [])] for i in block["items"]]
        return title + _table(["Quantity", "Value", *(["Note"] if noted else [])], rows)
    if kind == "table":
        return title + _table(block["columns"], block["rows"])
    if kind == "callout":
        return "> " + (title.replace("\n\n", " ") + " ".join(block["text"].split()))
    if kind == "equation":
        parts = "".join(f"\n\n{_cell(p.get('label'))}\n\n$${p['latex']}$$" for p in block.get("parts") or [])
        return f"{title}$${block['latex']}$${parts}"
    steps = []
    for n, item in enumerate(block["items"], 1):
        body = [t for t in (_cell(item.get("title")), f"${item['latex']}$" if item.get("latex") else "", _cell(item.get("note"))) if t]
        steps.append(f"{n}. " + ": ".join(body[:2]) + (f" ({body[2]})" if len(body) > 2 else ""))
    return title + "\n".join(steps)


def expand_ui_blocks(answer: str, figures: dict[str, bytes]) -> str:
    """The answer with its ```ui blocks as Markdown; one that cannot be read stays as it is."""
    from ..writer.genui import validate_ui_block

    def repl(m: re.Match[str]) -> str:
        try:
            block = validate_ui_block(json.loads(m.group(1)))
            return f"\n{_block(block, figures)}\n" if block else m.group(0)
        except Exception:  # noqa: BLE001 - one odd block never costs the export
            return m.group(0)

    return _UI_RE.sub(repl, answer or "")


def run_figures(artifacts: dict[str, Any], decode: Any, figures: dict[str, bytes]) -> list[str]:
    """The figures a run drew for the answer (its plot, its simulation, its data analysis), as Markdown images."""
    lines = []
    for key in ("plot", "sandbox_analysis"):
        entry = artifacts.get(key)
        for fig in (entry.get("figures") or [] if isinstance(entry, dict) else [])[:MAX_FIGURES]:
            png = decode("".join(str(fig.get("png_base64") or "").split())) if isinstance(fig, dict) else None
            if png:
                axes = [a for a in fig.get("axes") or [] if isinstance(a, dict) and a.get("title")]
                name = re.sub(r"[_-]+", " ", re.sub(r"\.png$", "", str(fig.get("name") or "")))
                lines.append(add_figure(figures, png, axes[0]["title"] if axes else name))
    return [line for line in lines if line]


def split_figures(markdown: str, figures: dict[str, bytes]) -> list[tuple[str, str]]:
    """The Markdown in order as ("text", markdown) and ("figure", name) pieces; an unknown figure stays text."""
    out: list[tuple[str, str]] = []
    start = 0
    for m in _FIGURE_RE.finditer(markdown or ""):
        if m.group(2) in figures:
            out += [("text", markdown[start:m.start()]), ("figure", m.group(2))]
            start = m.end()
    out.append(("text", (markdown or "")[start:]))
    return [(kind, value) for kind, value in out if value.strip()]


def figure_title(markdown: str, name: str) -> str:
    return next((m.group(1) for m in _FIGURE_RE.finditer(markdown or "") if m.group(2) == name), "")


def figures_as_text(markdown: str, figures: dict[str, bytes]) -> str:
    """For a file that stands alone: where the figure is, instead of a link to a file that is not there."""
    return _FIGURE_RE.sub(lambda m: f"_Figure: {m.group(1)} (the picture is in the PDF and Word exports)._"
                          if m.group(2) in figures else m.group(0), markdown or "")


__all__ = ["add_figure", "expand_ui_blocks", "figure_title", "figures_as_text", "run_figures", "split_figures"]
