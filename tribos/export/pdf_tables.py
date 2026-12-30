"""
Tables of the PDF, made to fit before fpdf2 sets them.

fpdf2 gives every column the same width and refuses a row that is taller than a page, which ended the whole export. Here
the columns share the page by what they hold, a table with many columns gets smaller letters, a tall row goes on in the
next one, and a table with more columns than the page has room for is written as a list of "column: value".
"""

from __future__ import annotations

import html
import re
from dataclasses import dataclass
from typing import Any

_TABLE = re.compile(r"(<table\b[^>]*>)(.*?)</table>", re.S)
_ROW = re.compile(r"(<tr\b[^>]*>)(.*?)</tr>", re.S)
_CELL = re.compile(r"<(t[hd])\b([^>]*)>(.*?)</\1>", re.S)
_WIDTH = re.compile(r'\s+width="([\d.]+)%"')
_TAG = re.compile(r"<[^>]+>")
_FONT = re.compile(r'<font face="([^"]+)" size="([\d.]+)">')
_PAD = 2.6  # both sides of a cell in mm (cellpadding 1.2 and the rule)
_SMALLEST_PT = 6.0
_WHOLE_WORD_MM = 34.0  # a longer word may break
_ROW_LINES = 36  # a taller row is divided, so that it leaves no half page empty
_PART_LINES = 8


@dataclass
class _Cell:
    tag: str
    attrs: str
    inner: str

    @property
    def text(self) -> str:
        return " ".join(html.unescape(_TAG.sub("", self.inner)).split())

    def font(self, family: str, size: float, body: float) -> tuple[str, str, float]:
        own = _FONT.search(self.inner)
        if own:
            return own.group(1), "", float(own.group(2))
        return family, "B" if self.tag == "th" or "<b>" in self.inner else "", size

    def write(self, text: str | None = None, attrs: str | None = None) -> str:
        inner = self.inner if text is None else (
            "".join(re.match(r"(?:<[^>]+>)*", self.inner).group(0)) + html.escape(text, quote=False)
            + re.search(r"(?:</[^>]+>)*$", self.inner).group(0))
        return f"<{self.tag}{self.attrs if attrs is None else attrs}>{inner}</{self.tag}>"


def _widths(pdf: Any, rows: list[list[_Cell]], count: int, family: str, size: float, wide: list[list[tuple[float, float]]]) -> list[float] | None:
    """Column widths in mm for this size of the letters, or None when a word would not fit."""
    needs, wishes = [8.0] * count, [8.0] * count
    space = 0.0
    for r, row in enumerate(rows):
        for i, cell in enumerate(row):
            if r >= len(wide):
                wide.append([])
            if i >= len(wide[r]):  # measured once, at 10 points
                pdf.set_font(*cell.font(family, 10.0, 10.0)[:2], 10.0)
                space = space or pdf.get_string_width(" ")
                words = [pdf.get_string_width(w) for w in cell.text.split()] or [0.0]
                wide[r].append((max(words), sum(words) + space * (len(words) - 1)))
            own = cell.font(family, size, size)[2] / 10.0
            longest, whole = wide[r][i]
            needs[i] = max(needs[i], min(longest * own, _WHOLE_WORD_MM) + _PAD)
            wishes[i] = max(wishes[i], whole * own + _PAD)
    page = pdf.epw
    if sum(needs) > page:
        return None
    if max(wishes) <= page / count:  # everything fits on one line in equal columns
        return [page / count] * count
    if sum(wishes) <= page:
        return [w + (page - sum(wishes)) / count for w in wishes]
    # A column that asks for less than an equal share gets what it asks for; the others share the rest by their text.
    widths, rest = [0.0] * count, page
    order = sorted(range(count), key=lambda i: wishes[i])
    for k, i in enumerate(order):
        others = order[k:]
        if wishes[i] > rest / len(others) or rest - wishes[i] < sum(needs[j] for j in others[1:]):
            more = [min(wishes[j], 1.5 * page) - needs[j] for j in others]
            spare = rest - sum(needs[j] for j in others)
            for j, m in zip(others, more, strict=True):
                widths[j] = needs[j] + spare * m / sum(more)
            break
        widths[i] = wishes[i]
        rest -= wishes[i]
    return widths


def _parts(pdf: Any, cell: _Cell, width: float, family: str, size: float, line_mm: float) -> list[str]:
    """The text of a cell in parts of at most _PART_LINES lines, or whole when it is short."""
    text = cell.text
    name, style, points = cell.font(family, size, size)
    pdf.set_font(name, style, points)
    if len(text) < _ROW_LINES or pdf.get_string_width(text) < width * _ROW_LINES * 0.5:
        return [text]
    lines = pdf.multi_cell(w=width, h=line_mm, text=text, align="L", dry_run=True, output="LINES", padding=(0, 1.2, 0, 1.2))
    if len(lines) <= _ROW_LINES:
        return [text]
    parts, start, at = [], 0, 0
    for n, line in enumerate(lines, start=1):
        found = text.find(line.strip(), at)
        at = found + len(line.strip()) if found >= 0 else at
        if n % _PART_LINES == 0:
            parts.append(text[start:at].strip())
            start = at
    return [part for part in [*parts, text[start:].strip()] if part]


def _as_list(rows: list[list[_Cell]]) -> str:
    """The table as one paragraph per row, each value behind the name of its column."""
    head = rows[0] if rows and all(cell.tag == "th" for cell in rows[0]) else []
    names = [cell.text for cell in head]
    out = []
    for row in rows[1:] if head else rows:
        values = [f"<b>{html.escape(names[i], quote=False)}:</b> {html.escape(cell.text, quote=False)}" if i < len(names) and names[i]
                  else html.escape(cell.text, quote=False) for i, cell in enumerate(row) if cell.text]
        out.append(f'<p line-height="1.4">{"; ".join(values)}</p>')
    return "".join(out)


def _read(body: str) -> list[tuple[str, list[_Cell]]]:
    return [(m.group(1), [_Cell(*c.groups()) for c in _CELL.finditer(m.group(2))]) for m in _ROW.finditer(body)]


def fit_tables(pdf: Any, markup: str, family: str, size: float) -> str:
    """The HTML with each table in a form that fits the page (see above)."""

    def fitted(m: re.Match[str]) -> str:
        read = _read(m.group(2))
        rows = [cells for _tr, cells in read]
        count = max((len(r) for r in rows), default=0)
        if not count:
            return m.group(0)
        given = [_WIDTH.search(cell.attrs) for cell in rows[0]]
        points = size
        wide: list[list[tuple[float, float]]] = []
        if len(given) == count and all(given):
            widths = [pdf.epw * float(w.group(1)) / 100 for w in given if w]
        else:
            widths = _widths(pdf, rows, count, family, points, wide)
            while widths is None and points > _SMALLEST_PT:
                points = max(_SMALLEST_PT, points - 0.5)
                widths = _widths(pdf, rows, count, family, points, wide)
            if widths is None:
                return _as_list(rows)
        line_mm = points / pdf.k * 1.3
        shares = [f' width="{100 * w / sum(widths):.3f}%"' for w in widths]
        out = []
        for r, (tr, cells) in enumerate(read):
            parts = [_parts(pdf, cell, widths[i], family, points, line_mm) for i, cell in enumerate(cells)]
            for k in range(max((len(p) for p in parts), default=1)):
                out.append(tr + "".join(
                    cell.write(None if len(parts[i]) == 1 and k == 0 else parts[i][k] if k < len(parts[i]) else "",
                               _WIDTH.sub("", cell.attrs) + shares[i] if r == k == 0 else cell.attrs)
                    for i, cell in enumerate(cells)) + "</tr>")
        table = m.group(1) + "".join(out) + "</table>"
        return table if points == size else f'<font size="{points:g}">{table}</font>'

    return _TABLE.sub(fitted, markup) if "<table" in markup else markup


def tables_as_lists(markup: str) -> str:
    """The HTML without any table, for what fpdf2 still cannot set."""
    return _TABLE.sub(lambda m: _as_list([cells for _tr, cells in _read(m.group(2))]), markup)


__all__ = ["fit_tables", "tables_as_lists"]
