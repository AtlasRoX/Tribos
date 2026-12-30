"""
What an answer shows besides its prose: figures, the ```ui blocks the web app draws as cards, and the results panel
that stands above the answer on screen (artifact "answer_ui", built by tribos.writer.genui.build_answer_ui).

A document has no cards, so each block is written as Markdown (a table, a quote, a list, an equation) and a chart is
drawn. Figures are named "figure-1.png", ... and stand in the answer as Markdown images; the renderers insert the
picture of that name and never open a file or an address an answer names.
"""

from __future__ import annotations

import json
import re
from typing import Any

from .math_text import bars_in_formulas

MAX_FIGURES = 12
_UI_RE = re.compile(r"^[ \t]*```ui[ \t]*\n(.*?)^[ \t]*```[ \t]*$", re.S | re.M)
_FIGURE_RE = re.compile(r"^[ \t]*!\[([^\]\n]*)\]\((figure-\d+\.png)\)[ \t]*$", re.M)


def _cell(value: Any) -> str:
    return bars_in_formulas(str("" if value is None else value)).replace("|", "\\|").replace("\n", " ").strip()


def _literal(value: Any) -> str:
    """Text that code wrote ("a*b*c", "|error|") so that Markdown shows it as it is."""
    return re.sub(r"[\\`*<>~$]|\](?=\()|(?<!\w)_|_(?!\w)", r"\\\g<0>", str("" if value is None else value))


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


def _named(label: Any, unit: Any) -> str:
    return f"{label} ({unit})" if unit else str(label)


def _table_of(block: dict[str, Any], text: Any = str, *, units_apart: bool = False) -> tuple[list[str], list[list[str]]]:
    """Header and rows of a stats or table block. The columns of a table are names or {key, label, unit}, its rows
    lists or {key: value}; `units_apart` keeps a value a number for a spreadsheet."""
    if block["type"] == "table":
        columns = [c if isinstance(c, dict) else {"key": i, "label": c} for i, c in enumerate(block["columns"])]
        rows = [[(r.get(c.get("key")) if isinstance(r, dict) else r[i] if i < len(r) else "") for i, c in enumerate(columns)]
                for r in block["rows"]]
        return ([text(_named(c.get("label"), c.get("unit"))) for c in columns],
                [[text("" if v is None else v) for v in row] for row in rows])
    out = []
    for item in block["items"]:
        exact, value, unit = str(item.get("exact_latex") or ""), str(item["value"]), str(item.get("unit") or "")
        out.append([text(item["label"]), f"${exact}$" if exact and exact != value else "",
                    *([text(value), text(unit)] if units_apart else [text(f"{value} {unit}".strip())]),
                    " · ".join(text(item[k]) for k in ("secondary", "note") if item.get(k))])
    header = ["Quantity", "Exact", "Value", *(["Unit"] if units_apart else []), "Note"]
    used = [i for i, name in enumerate(header) if name in ("Quantity", "Value") or any(row[i] for row in out)]
    return [header[i] for i in used], [[row[i] for i in used] for row in out]


def _checks(items: list[dict[str, Any]], text: Any) -> str:
    def detail(c: dict[str, Any]) -> str:
        said = str(c.get("detail") or "")
        return f" (${said}$)" if "\\" in said and "$" not in said else f" ({text(said)})" if said else ""

    return "\n".join(f"- {'Passed' if c.get('passed') else 'Failed'}: {text(c['name'])}{detail(c)}" for c in items)


def _block(block: dict[str, Any], figures: dict[str, bytes], text: Any = str) -> str:
    title = f"**{text(' '.join(str(block['title']).split()))}**\n\n" if block.get("title") else ""
    caption = f"\n\n_{text(block['caption'])}_" if block.get("caption") else ""
    kind = block["type"]
    if kind == "chart":
        from ..files import _png

        return add_figure(figures, _png(block), block.get("title"))
    if kind in ("stats", "table"):
        return title + _table(*_table_of(block, text)) + caption
    if kind == "callout":
        return "> " + (title.replace("\n\n", " ") + " ".join(text(block["text"]).split()))
    if kind == "checks":
        return title + _checks(block["items"], text) + caption
    if kind == "equation":
        # A formula that names its parts itself (\\underbrace) needs no list of them.
        named = r"\underbrace" in block["latex"]
        parts = "".join(f"\n\n{text(p.get('label') or '')}\n\n$${p['latex']}$$" for p in ([] if named else block.get("parts") or []))
        checks = f"\n\nChecks of this formula:\n\n{_checks(block['checks'], text)}" if block.get("checks") else ""
        return f"{title}$${block['latex']}$${parts}{checks}"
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


def _panel(artifacts: dict[str, Any]) -> dict[str, Any]:
    panel = (artifacts or {}).get("answer_ui")
    blocks = panel.get("blocks") if isinstance(panel, dict) else None
    known = [b for b in blocks if isinstance(b, dict) and isinstance(b.get("type"), str)] if isinstance(blocks, list) else []
    return {"title": str(panel.get("title") or "Results at a glance"), "blocks": known} if known else {"title": "", "blocks": []}


def results_panel(artifacts: dict[str, Any], figures: dict[str, bytes]) -> tuple[str, str]:
    """(title, Markdown) of the results panel, or ("", "") without one. A part that cannot be read is named."""
    panel, parts = _panel(artifacts), []
    for block in panel["blocks"]:
        try:
            parts.append(_block(block, figures, _literal))
        except Exception:  # noqa: BLE001 - one odd block never costs the export
            parts.append(f"_{_literal(block.get('title') or block['type'])}: this part of the panel could not be read._")
    return panel["title"], "\n\n".join(p for p in parts if p)


def panel_tables(artifacts: dict[str, Any]) -> list[list[list[str]]]:
    """The tables of the results panel as rows of cells, the header first: its tables, then its key quantities."""
    out = []
    for kind in ("table", "stats"):
        for block in _panel(artifacts)["blocks"]:
            if block["type"] == kind:
                try:
                    header, rows = _table_of(block, units_apart=True)
                except Exception:  # noqa: BLE001 - one odd block never costs the others
                    continue
                if rows:
                    out.append([header, *rows])
    return out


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


__all__ = ["add_figure", "expand_ui_blocks", "figure_title", "figures_as_text", "panel_tables", "results_panel",
           "run_figures", "split_figures"]
