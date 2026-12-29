"""
Text tables as instruments and spreadsheets write them, turned into a plain one.

Everything that reads an uploaded table (the solvers' fits, the sandbox, the preview) expects UTF-8, one header row, "," between
columns (a tab in .tsv) and "." in numbers. A European Excel writes "1,5;2,3"; loggers put remarks above the header and a row
of units below it; older programs write Windows-1252. Such a file parses without an error and gives one column of text, or
values in the wrong columns, so it is rewritten once, at upload, and what was changed is reported.
"""

from __future__ import annotations

import codecs
import csv
import re
from collections import Counter
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path

_HEAD_BYTES = 1 << 20
_SAMPLE_ROWS = 400
_MAX_REMARKS = 60  # lines above the header
_NAMES = {";": "semicolons", ",": "commas", "\t": "tabs", "|": "vertical bars", " ": "spaces"}
_POINT = re.compile(r"[+-]?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?")
_COMMA = re.compile(r"[+-]?(?:\d{1,3}(?:[.\u00a0\u202f' ]\d{3})+|\d*),\d+(?:[eE][+-]?\d+)?")  # 0,5   1.234,5
_THOUSANDS = re.compile(r"[+-]?[1-9]\d{0,2}(?:,\d{3})+(?:\.\d*)?(?:[eE][+-]?\d+)?")  # 1,234   1,234.5
_DOTTED = re.compile(r"[+-]?[1-9]\d{0,2}(?:\.\d{3})+")  # 1.234 beside decimal commas
_BLANK = {"", "na", "n/a", "nan", "null", "none", "-", "--", "?", "inf", "-inf"}
_UNIT = re.compile(r"[\[(]?[A-Za-zµμΩ°%‰][\w%‰µμΩ°²³⁻¹/^*·.\- ]{0,14}[\])]?|[\[(]\s*[-1]?\s*[\])]")


class AmbiguousTable(ValueError):
    """The columns cannot be told apart from the text alone."""


@dataclass
class _Layout:
    encoding: str = "utf-8"
    delimiter: str = ","
    first_line: int = 0  # the header's line
    header: list[str] | None = None  # written instead of the file's own header
    skip_rows: int = 0  # rows after `first_line` that `header` replaces
    decimal: str = "."  # "," for decimal commas, "1,000" for thousands separators
    width: int | None = None  # keep this many columns
    notes: list[str] = field(default_factory=list)


def _encoding(path: Path) -> str:
    with open(path, "rb") as fh:
        head = fh.read(4096)
        if head.startswith((codecs.BOM_UTF16_LE, codecs.BOM_UTF16_BE)):
            return "utf-16"
        if head.startswith(codecs.BOM_UTF8):
            return "utf-8-sig"
        if len(head) > 3 and head[1::2].count(0) > len(head) // 4:
            return "utf-16-le"
        decoder = codecs.getincrementaldecoder("utf-8")()
        fh.seek(0)
        try:
            while block := fh.read(_HEAD_BYTES):
                decoder.decode(block)
            decoder.decode(b"", final=True)
            return "utf-8"
        except UnicodeDecodeError:
            return "cp1252"


def _split(lines: list[str] | Iterator[str], delimiter: str) -> Iterator[list[str]]:
    if delimiter == " ":
        return (line.split() for line in lines)
    return csv.reader(lines, delimiter=delimiter)


def _numeric(cell: str) -> bool:
    text = cell.strip()
    return bool(_POINT.fullmatch(text) or _COMMA.fullmatch(text) or _THOUSANDS.fullmatch(text))


def _numeric_share(rows: list[list[str]]) -> float:
    cells = [c for row in rows for c in row if c.strip().lower() not in _BLANK]
    return sum(map(_numeric, cells)) / len(cells) if cells else 0.0


def _table_at(lines: list[str], delimiter: str) -> tuple[int, list[list[str]], bool] | None:
    """(line of the first row, rows, whether the file is this table from its first line on) for a table with at least two
    columns under this delimiter, else None."""
    rows = [next(iter(_split([line], delimiter)), []) for line in lines]
    counts = Counter(len(r) for r in rows if len(r) > 1)
    if not counts:
        return None
    width = counts.most_common(1)[0][0]
    start = next(i for i, r in enumerate(rows) if len(r) == width)
    body = [r for r in rows[start:] if any(c.strip() for c in r)]
    if start > _MAX_REMARKS or sum(len(r) == width for r in body) < 0.9 * len(body):
        return None
    regular = start == 0
    if start and len(rows[start - 1]) == width - 1 and any(map(_numeric, rows[start])) and not any(map(_numeric, rows[start - 1])):
        start -= 1  # a header without a name for the first column, or data rows that end in a separator
        body.insert(0, rows[start])
    return start, body, regular


def _sample(path: Path, encoding: str) -> list[str]:
    with open(path, encoding=encoding, errors="replace", newline="") as fh:
        text = fh.read(_HEAD_BYTES)
    lines = text.splitlines()
    return (lines if len(text) < _HEAD_BYTES else lines[:-1])[:_SAMPLE_ROWS]


def _decimal(rows: list[list[str]], delimiter: str) -> str:
    """How the numbers are written: "." plain, "," decimal commas, "1,000" commas between thousands."""
    cells = [c.strip() for row in rows for c in row if "," in c]
    commas = [c for c in cells if _COMMA.fullmatch(c) or _THOUSANDS.fullmatch(c)]
    if not commas:
        return "."
    if any(not _THOUSANDS.fullmatch(c) for c in commas):
        return ","
    points = any("." in c for c in commas) or any(_POINT.fullmatch(c.strip()) and "." in c for row in rows for c in row)
    return "1,000" if points or delimiter == "," else ","


def _units_row(rows: list[list[str]]) -> bool:
    if len(rows) < 3 or any(map(_numeric, rows[0])):
        return False
    units, body, named = rows[1], rows[2:], 0
    for i, unit in enumerate(units):
        if unit.strip() == "":
            continue
        values = [r[i] for r in body if i < len(r) and r[i].strip().lower() not in _BLANK]
        if unit.strip().lower() in _BLANK or not _UNIT.fullmatch(unit.strip()) or not values or not all(map(_numeric, values)):
            return False
        named += 1
    return named > 0


def _layout(path: Path, extension: str) -> _Layout:
    own = "\t" if extension == ".tsv" else ","
    out = _Layout(encoding=_encoding(path), delimiter=own)
    lines = _sample(path, out.encoding)
    if out.encoding not in ("utf-8", "utf-8-sig"):
        out.notes.append(f"its text encoding ({'UTF-16' if out.encoding.startswith('utf-16') else 'Windows-1252'}) was converted")
    offset = 0
    stated = re.fullmatch(r"\ufeff?\"?sep=(.)\"?;*,*", lines[0].strip(), re.I) if lines else None
    if stated:
        offset, lines = 1, lines[1:]
    found = {d: t for d in dict.fromkeys([own, ";", "\t", "|", ","]) if (t := _table_at(lines, d)) is not None}
    if not found:
        spaced = _table_at([line.strip() for line in lines], " ")
        if spaced is None or _numeric_share(spaced[1][1:]) < 0.8:
            out.first_line = offset
            return out  # one column, or not a table: read as it is
        found = {" ": spaced}
    # Decimal commas split "1,5;2,3" into three equal columns too. The right separator is the one the header agrees with; when
    # several do, the one that leaves numbers in the cells.
    share = {d: _numeric_share(t[1][1:]) for d, t in found.items()}
    best = max(found, key=lambda d: (found[d][2], round(share[d], 1), d == own))
    if own in found and found[own][2] == found[best][2] and share[best] < share[own] + 0.2:
        best = own
    start, rows, _ = found[best]
    above = next(iter(_split([lines[start - 1]], best)), []) if start else []
    if best == own == "," and len(above) > 1 and len(rows[0]) == 2 * len(above) and not any(map(_numeric, above)) and all(
            re.fullmatch(r"[+-]?\d+", c.strip()) for r in rows for c in r):
        raise AmbiguousTable("Its numbers use a decimal comma and its columns are separated by commas too, so the columns cannot be "
                             "told apart. Save it with semicolons between the columns or with decimal points.")
    out.delimiter, out.first_line = best, start + offset
    if best != own:
        out.notes.append(f"its columns are separated by {_NAMES[best]}")
    remarks = [line for line in lines[:start] if line.strip()]
    commented = rows[0][0].lstrip().startswith("#") if rows and rows[0] else False
    if commented:
        rows[0][0] = rows[0][0].lstrip().lstrip("#").strip()
        out.header, out.skip_rows = rows[0], 1
        out.notes.append("the # before its column names was removed")
    if remarks:
        out.notes.append(f"{len(remarks)} line(s) above the header were left out")

    header, body = rows[0], rows[1:]
    width = max((len(r) for r in rows), default=0)
    if body and width > 2 and all(len(r) < width or not r[-1].strip() for r in body) and (len(header) < width or not header[-1].strip()):
        out.width = width - 1  # every row ends in a separator, which is not a column
        header = header[:width - 1]
        out.notes.append("its empty last column was left out")
    out.decimal = _decimal(rows, best)
    if out.decimal != ".":
        out.notes.append("its decimal commas were written as points" if out.decimal == "," else "commas between thousands were removed")
    if _units_row(rows):
        units = [u.strip().strip("[]()").strip() for u in rows[1]]
        out.header = [f"{name.strip()} ({units[i]})" if i < len(units) and units[i] else name.strip() for i, name in enumerate(header)]
        out.skip_rows = 2
        out.notes.append("the row of units was joined to the column names")
    elif len(rows) > 1 and header and all(map(_numeric, header)):
        values = [_number(c, out.decimal) for c in header]
        steps = {round(b - a, 9) for a, b in zip(values, values[1:], strict=False)}
        if len(values) < 3 or len(steps) != 1 or 0.0 in steps:  # evenly spaced numbers can be real headings (years, wavelengths)
            out.header = [f"column_{i}" for i in range(1, len(header) + 1)]
            out.skip_rows = 0
            out.notes.append(f"it has no header row, so the columns are named {out.header[0]} to {out.header[-1]}")
    elif out.width is not None and out.header is None:
        out.header, out.skip_rows = header, 1
    return out


def _convert(cell: str, decimal: str) -> str:
    text = cell.strip()
    if decimal == "," and (_COMMA.fullmatch(text) or _DOTTED.fullmatch(text)):
        return re.sub(r"[.\u00a0\u202f' ]", "", text).replace(",", ".")
    if decimal == "1,000" and _THOUSANDS.fullmatch(text):
        return text.replace(",", "")
    return cell


def _number(cell: str, decimal: str) -> float:
    try:
        return float(_convert(cell, decimal))
    except ValueError:
        return float("nan")


def write_plain_table(source: Path, target: Path, extension: str) -> list[str]:
    """Write `source` (.csv or .tsv) to `target` in the plain form and say what differed; nothing is written, and the list is
    empty, when it already has that form. Raises AmbiguousTable for a file whose columns cannot be told apart."""
    layout = _layout(source, extension)
    if not layout.notes and layout.header is None and layout.first_line == 0:
        return []
    with open(source, encoding=layout.encoding, errors="replace", newline="") as fh, \
            open(target, "w", encoding="utf-8", newline="") as out:
        for _ in range(layout.first_line):
            fh.readline()
        writer = csv.writer(out, delimiter="\t" if extension == ".tsv" else ",", lineterminator="\n")
        if layout.header is not None:
            writer.writerow(layout.header)
        skip = layout.skip_rows
        for row in _split(fh, layout.delimiter):
            if not any(c.strip() for c in row):
                continue
            if skip:
                skip -= 1
                continue
            if layout.width is not None:
                row = row[:layout.width]
            writer.writerow([_convert(c, layout.decimal) for c in row] if layout.decimal != "." else row)
    return layout.notes


__all__ = ["AmbiguousTable", "write_plain_table"]
