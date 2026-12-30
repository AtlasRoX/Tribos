"""
Text tables as instruments and spreadsheets write them, turned into a plain one.

Everything that reads an uploaded table (the solvers' fits, the sandbox, the preview) expects UTF-8, one header row, "," between
columns (a tab in .tsv) and "." in numbers. A European Excel writes "1,5;2,3"; loggers put remarks above the header and a row
of units below it; older programs write Windows-1252. Such a file parses without an error and gives one column of text, or
values in the wrong columns, so it is rewritten once, at upload, and what was changed is reported. The first sheet of a
workbook goes through the same steps: a row of units or a title above the header makes text of every column there too.
"""

from __future__ import annotations

import codecs
import csv
import re
import zipfile
from collections import Counter
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

_HEAD_BYTES = 1 << 20
_SAMPLE_ROWS = 400
_MAX_REMARKS = 60  # lines above the header
_MAX_SHEET_ROWS = 200_200  # a longer sheet is refused by the validation
_NAMES = {";": "semicolons", ",": "commas", "\t": "tabs", "|": "vertical bars", " ": "spaces"}
_POINT = re.compile(r"[+-]?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?")
_COMMA = re.compile(r"[+-]?(?:\d{1,3}(?:[.\u00a0\u202f' ]\d{3})+|\d*),\d+(?:[eE][+-]?\d+)?")  # 0,5   1.234,5
_THOUSANDS = re.compile(r"[+-]?[1-9]\d{0,2}(?:,\d{3})+(?:\.\d*)?(?:[eE][+-]?\d+)?")  # 1,234   1,234.5
_DOTTED = re.compile(r"[+-]?[1-9]\d{0,2}(?:\.\d{3})+")  # 1.234 beside decimal commas
_BLANK = {"", "na", "n/a", "nan", "null", "none", "-", "--", "?", "inf", "-inf"}
_UNIT = re.compile(r"[\[(]?[A-Za-zµμΩ°%‰][\w%‰µμΩ°²³⁻¹/^*·.\- ]{0,14}[\])]?|[\[(]\s*[-1]?\s*[\])]")


_DATE = re.compile(r"\s*(?:\d{4}-\d\d-\d\d|\d{1,2}:\d\d)(?!\d)")


class AmbiguousTable(ValueError):
    """The columns cannot be told apart from the text alone."""


@dataclass
class _Layout:
    encoding: str = "utf-8"
    delimiter: str = ","
    first_line: int = 0  # the header's line
    header: list[str] | None = None  # written instead of the file's own header
    skip_rows: int = 0  # rows after `first_line` that `header` replaces
    decimals: list[str] = field(default_factory=list)  # per column: "," for decimal commas, "1,000" for thousands separators
    width: int | None = None  # keep this many columns
    notes: list[str] = field(default_factory=list)

    def decimal(self, column: int) -> str:
        return self.decimals[column] if column < len(self.decimals) else "."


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


def _split_numbers(rows: list[list[str]], names: int) -> bool:
    """Whether decimal commas may have made the rows longer than the header: "0,5,1,5" under "t,x" can be 0.5 and 1.5."""
    return all(len(re.findall(r"(?:^|(?<=,))[+-]?\d+,\d+(?=,|$)", ",".join(c.strip() for c in row))) >= len(row) - names for row in rows)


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
    elif start and delimiter != " " and 1 < len(rows[start - 1]) < width and not any(map(_numeric, rows[start - 1])) and not _is_header(body[0], body[1:]) and not (
            delimiter == "," and _split_numbers(body, len(rows[start - 1]))):
        start -= 1  # a header that names only the first columns
        body.insert(0, rows[start])
    return start, body, regular


def _sample(path: Path, encoding: str) -> list[str]:
    with open(path, encoding=encoding, errors="replace", newline="") as fh:
        text = fh.read(_HEAD_BYTES)
    lines = text.splitlines()
    return (lines if len(text) < _HEAD_BYTES else lines[:-1])[:_SAMPLE_ROWS]


def _decimals(rows: Callable[[], Iterator[list[str]]], delimiter: str) -> list[str]:
    """How each column writes its numbers: "." plain, "," decimal commas, "1,000" commas between thousands. Every row counts:
    a counter that starts with whole numbers shows its first decimal comma late."""
    if not any("," in c and (_COMMA.fullmatch(c.strip()) or _THOUSANDS.fullmatch(c.strip())) for row in rows() for c in row):
        return []
    columns: list[Counter[str]] = []
    for row in rows():
        while len(columns) < len(row):
            columns.append(Counter())
        for seen, cell in zip(columns, row, strict=False):
            c = cell.strip()
            if "," in c:
                seen["thousands" if _THOUSANDS.fullmatch(c) else "decimal" if _COMMA.fullmatch(c) else "text"] += 1
                seen["point"] += "." in c and bool(_THOUSANDS.fullmatch(c))
            elif "." in c and _POINT.fullmatch(c):
                seen["dotted" if _DOTTED.fullmatch(c) else "point"] += 1
    commas = any(c["decimal"] for c in columns)
    points = any(c["point"] or c["dotted"] for c in columns)

    def style(seen: Counter[str]) -> str:
        if seen["decimal"]:
            return ","
        if seen["thousands"]:
            return "1,000" if seen["point"] or not commas and (points or delimiter == ",") else ","
        return "," if commas and seen["dotted"] and not seen["point"] else "."

    return [style(c) for c in columns]


def _is_header(row: list[str], below: list[list[str]]) -> bool:
    """Whether a row can hold the column names although a row of text stands directly above it: it has no number, a name over
    numbers, or years. "A | 1.2 | 1.3" is a row of data."""
    numbers = [i for i, c in enumerate(row) if _numeric(c) or _DATE.match(c)]
    if not numbers:
        return True
    for i, cell in enumerate(row):
        under = [r[i] for r in below[:20] if i < len(r) and r[i].strip().lower() not in _BLANK]
        if i not in numbers and cell.strip().lower() not in _BLANK and under and all(map(_numeric, under)):
            return True
    years = [int(row[i]) for i in numbers if re.fullmatch(r"(?:1[89]|2[01])\d\d", row[i].strip())]
    return len(years) == len(numbers) > 1 and len({b - a for a, b in zip(years, years[1:], strict=False)} - {0}) == 1


def _name_the_rest(header: list[str], titles: dict[int, str], notes: list[str]) -> None:
    """A name for every column without one: "Readings 1", "Readings 2" below a merged title, else "column_3"."""
    named = []
    for i, name in enumerate(header):
        if i in titles or not name.strip():
            header[i] = titles.get(i) or f"column_{i + 1}"
            named.append(header[i])
    if named:
        notes.append(f"{len(named)} column(s) without a name of their own were named {', '.join(named[:6])}{', ...' if len(named) > 6 else ''}")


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
    # "1,5 2,5" is two numbers with a space between them, not three columns between commas.
    spaced = _table_at([line.strip() for line in lines], " ")
    if spaced is not None and (_numeric_share(spaced[1][1:]) < 0.8 or found and not spaced[2] or any(
            regular and _numeric_share(rows[1:]) > 0.7 for _, rows, regular in found.values())):
        spaced = None
    if spaced is not None:
        found = {" ": spaced}
    if not found:
        out.first_line = offset
        return out  # one column, or not a table: read as it is
    # Decimal commas split "1,5;2,3" into three equal columns too. The right separator is the one the header agrees with; when
    # several do, the one that leaves numbers in the cells.
    share = {d: _numeric_share(t[1][1:]) for d, t in found.items()}
    best = max(found, key=lambda d: (found[d][2], round(share[d], 1), d == own))
    if own in found and found[own][2] == found[best][2] and share[best] < share[own] + 0.2:
        best = own
    start, rows, _ = found[best]
    above = next(iter(_split([lines[start - 1]], best)), []) if start else []
    if best == own == "," and 1 < len(above) < len(rows[0]) and not any(map(_numeric, above)) and _split_numbers(rows, len(above)):
        raise AmbiguousTable("Its rows hold more values than its header has names. Either its numbers have decimal commas, or some columns have "
                             "no name, so the columns cannot be told apart. Save it with semicolons between the columns or with decimal "
                             "points, and with a name for every column.")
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
    if len(rows) > 1 and 1 < len(rows[0]) < len(rows[1]) - 1:  # pandas would take the first columns for an index
        rows[0] += [""] * (len(rows[1]) - len(rows[0]))
        _name_the_rest(rows[0], {}, out.notes)
        out.header, out.skip_rows = rows[0], 1

    _columns(out, rows, lambda: _rows_of(path, out))
    return out


def _rows_of(path: Path, layout: _Layout) -> Iterator[list[str]]:
    with open(path, encoding=layout.encoding, errors="replace", newline="") as fh:
        for _ in range(layout.first_line):
            fh.readline()
        yield from _split(fh, layout.delimiter)


def _columns(out: _Layout, rows: list[list[str]], every_row: Callable[[], Iterator[list[str]]]) -> None:
    """The column names, the units and the way numbers are written, for a table whose first row is `rows[0]`."""
    header, body = rows[0], rows[1:]
    width = max((len(r) for r in rows), default=0)
    if body and width > 2 and all(len(r) < width or not r[-1].strip() for r in body) and (len(header) < width or not header[-1].strip()):
        out.width = width - 1  # every row ends in a separator, which is not a column
        header = header[:width - 1]
        out.notes.append("its empty last column was left out")
    out.decimals = _decimals(every_row, out.delimiter)
    if "," in out.decimals:
        out.notes.append("its decimal commas were written as points")
    if "1,000" in out.decimals:
        out.notes.append("commas between thousands were removed")
    if _units_row(rows):
        units = [u.strip().strip("[]()").strip() for u in rows[1]]
        out.header = [f"{name.strip()} ({units[i]})" if i < len(units) and units[i] else name.strip() for i, name in enumerate(header)]
        out.skip_rows = 2
        out.notes.append("the row of units was joined to the column names")
    elif len(rows) > 1 and header and all(map(_numeric, header)):
        values = [_number(c, out.decimal(i)) for i, c in enumerate(header)]
        steps = {round(b - a, 9) for a, b in zip(values, values[1:], strict=False)}
        if len(values) < 3 or len(steps) != 1 or 0.0 in steps:  # evenly spaced numbers can be real headings (years, wavelengths)
            out.header = [f"column_{i}" for i in range(1, len(header) + 1)]
            out.skip_rows = 0
            out.notes.append(f"it has no header row, so the columns are named {out.header[0]} to {out.header[-1]}")
    elif out.width is not None and out.header is None:
        out.header, out.skip_rows = header, 1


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
    """Write `source` (.csv, .tsv or .xlsx) to `target` in the plain form and say what differed; nothing is written, and the
    list is empty, when it already has that form. Raises AmbiguousTable for a file whose columns cannot be told apart."""
    if extension == ".xlsx":
        return _write_plain_workbook(source, target)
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
            writer.writerow([_convert(c, layout.decimal(i)) for i, c in enumerate(row)] if layout.decimals else row)
    return layout.notes


# -- Workbooks ---------------------------------------------------------------------------------------------------------
def _text(value: Any) -> str:
    return "" if value is None else str(value).upper() if isinstance(value, bool) else str(value)


def _merged(source: Path, part: str) -> list[tuple[int, int, int]]:
    """(row, first column, last column), from 1, of the cells that are merged across columns within one row."""
    from openpyxl.utils.cell import range_boundaries

    with zipfile.ZipFile(source) as book, book.open(part) as sheet:
        tail = b""
        while block := sheet.read(_HEAD_BYTES):
            tail = (tail + block)[-2 * _HEAD_BYTES:]  # the merged cells are listed behind the data
    out = []
    for ref in re.findall(rb'<(?:\w+:)?mergeCell\s[^>]*?ref="([A-Z]+\d+:[A-Z]+\d+)"', tail):
        left, top, right, bottom = range_boundaries(ref.decode())
        if top == bottom and right > left:
            out.append((top, left, right))
    return out


def _sheet_start(texts: list[list[str]]) -> int | None:
    """The first row of the table: the first one that fills (nearly) every column that most rows fill."""
    filled = [r for r in texts if any(r)]
    if len(filled) < 2:
        return None
    dense = [i for i in range(len(texts[0])) if 2 * sum(bool(r[i]) for r in filled) > len(filled)]
    if not dense:
        return None
    allowed = 1 if len(dense) > 2 else 0  # a header may leave the first column without a name
    full = next((k for k, r in enumerate(texts) if sum(not r[i] for i in dense) <= allowed and any(r)), None)
    if full is not None and any(not texts[full][i] for i in dense[1:]) and (names_below := _names_below(texts, full, dense)):
        full = names_below
    if not full or _is_header(texts[full], texts[full + 1:]):
        return full
    above, row = texts[full - 1], texts[full]
    if above[0] and not any(above[1:]) and row[0] and not _numeric(row[0]) and sum(map(_numeric, row)) > 1:
        return full  # one title over "Alloy | 20 | 100 | 250"
    if not any(above[i] for i in dense) or any(map(_numeric, above)) or any(a and not c for a, c in zip(above, row, strict=True)) and _even(row):
        return full  # "Region | Population" over "  | 400 | 500 | 600" are two rows of names
    # A row of names with gaps ("Sample | Readings" over three columns), and a row of units may stand between it and the data.
    names = texts[full - 2] if full > 1 else []
    return full - 2 if sum(map(bool, names)) > 1 and not any(a and not n for a, n in zip(above, names, strict=False)) and _units_row(texts[full - 2:]) else full - 1


def _names_below(texts: list[list[str]], start: int, dense: list[int]) -> int | None:
    """The row of names below "Operator | Ali |  ", which misses one: the next row without a gap, when it has no number and stands
    above numbers. A row of units directly below ("s | N | mm") is none."""
    k = next((k for k in range(start + 1, len(texts)) if all(texts[k][i] for i in dense)), None)
    if k is None or k + 1 >= len(texts) or any(map(_numeric, texts[k])) or not (any(map(_numeric, texts[k + 1])) or _units_row(texts[k:])):
        return None
    return k if k > start + 1 or any(re.fullmatch(r"[^\W\d_]{4,}", c) for c in texts[k]) else None


def _even(row: list[str]) -> bool:
    values = [_number(c, ".") for c in row if c]
    return len(values) > 1 and len({round(b - a, 9) for a, b in zip(values, values[1:], strict=False)} - {0.0}) == 1


def _write_plain_workbook(source: Path, target: Path) -> list[str]:
    from openpyxl import Workbook, load_workbook

    with open(source, "rb") as fh:  # opened here: openpyxl refuses the upload's temporary name
        book = load_workbook(fh, read_only=True, data_only=True)
        sheet = book.worksheets[0] if book.worksheets else None
        if sheet is None:
            return []
        sheet.reset_dimensions()  # some writers state a wrong size
        cells = [list(row) for row in sheet.iter_rows(values_only=True, max_row=_MAX_SHEET_ROWS)]
        names, part = book.sheetnames, str(getattr(sheet, "_worksheet_path", "")).lstrip("/")
    width = max((i + 1 for row in cells for i, v in enumerate(row) if v not in (None, "")), default=0)
    while cells and all(v in (None, "") for v in cells[-1]):
        cells.pop()
    if not width or len(cells) >= _MAX_SHEET_ROWS:
        return []
    cells = [(row + [None] * width)[:width] for row in cells]
    empty = 0
    while all(row[empty] in (None, "") for row in cells):
        empty += 1
    texts = [[_text(v).strip() for v in row[empty:]] for row in cells[:_SAMPLE_ROWS]]
    start = _sheet_start(texts)
    if start is None or start > _MAX_REMARKS:
        return []
    out = _Layout(delimiter="")
    if empty:
        out.notes.append(f"{empty} empty column(s) on its left were left out")

    above = [k for k in range(start) if any(texts[k])]
    groups = [m for m in _merged(source, part) if m[0] == start] if above and above[-1] == start - 1 and part else []
    groups = [m for m in groups if m[1] > empty + 1 or m[2] < width]  # one over the whole table is its title
    if groups and (_is_header(texts[start], texts[start + 1:]) or _even(texts[start])):  # "Position | Force" merged over "x | y | Fx | Fy"
        for _row, left, right in groups:
            title = texts[start - 1][left - 1 - empty] if left > empty else ""
            for i in range(max(0, left - 1 - empty), min(right - empty, width - empty)):
                texts[start][i] = f"{title} {texts[start][i]}".strip()
        for i, name in enumerate(texts[start]):  # a title over one column, "Time" over "t"
            if (title := texts[start - 1][i]) and not any(left - 1 - empty <= i < right - empty for _row, left, right in groups):
                texts[start][i] = f"{title} {name}".strip()
        out.header, out.skip_rows = texts[start], 1
        out.notes.append("the merged titles above the column names were joined to them")
        above = above[:-1]
    # A header with gaps, such as "Sample | Readings" merged over three columns of numbers.
    heads = texts[start]
    gaps = [i for i, name in enumerate(heads) if not name and any(t[i] for t in texts[start + 1:])]
    if gaps not in ([], [0]) and not any(map(_numeric, heads)):
        titles = {}
        for _row, left, right in (m for m in _merged(source, part) if m[0] == start + 1 and m[1] > empty) if part else ():
            under = [i for i in range(left - 1 - empty, min(right - empty, len(heads))) if i in gaps or heads[i]]
            titles.update({i: f"{heads[left - 1 - empty]} {n}".strip() for n, i in enumerate(under, 1) if len(under) > 1})
        _name_the_rest(heads, titles, out.notes)
        out.header, out.skip_rows = heads, 1
    if start and not any(any(t) for t in texts[:start]):
        out.notes.append(f"{start} empty row(s) above the header were left out")
    if above:
        out.notes.append(f"{len(above)} line(s) above the header were left out")

    body = [row[empty:] for row in cells[start:]]
    _columns(out, texts[start:], lambda: ([v if isinstance(v, str) else "" for v in row] for row in body))
    rows = body[out.skip_rows if out.header is not None else 0:]
    typed = _numbers_as_text(rows if out.header is not None else rows[1:], out)
    if not out.notes and out.header is None and start == 0:
        return []
    if len(names) > 1:
        out.notes.append(f"the workbook has {len(names)} sheets and only the first, '{names[0]}', is read; upload another sheet as its own file")

    plain = Workbook(write_only=True)
    page = plain.create_sheet(names[0])
    if out.header is not None:
        page.append(out.header)
    for k, row in enumerate(rows):
        head = out.header is None and k == 0
        page.append(row if head else [_cell(v, out.decimal(i), i in typed) for i, v in enumerate(row)])
    with open(target, "wb") as fh:
        plain.save(fh)
    return out.notes


def _numbers_as_text(rows: list[list[Any]], layout: _Layout) -> set[int]:
    """Columns of numbers that were typed as text with commas ("1,5"); pandas reads the ones with points itself."""
    out = set()
    for i in (i for i, style in enumerate(layout.decimals) if style != "."):
        values = [row[i] for row in rows if not (row[i] is None or isinstance(row[i], str) and row[i].strip().lower() in _BLANK)]
        numbers = sum(bool(_POINT.fullmatch(_convert(v, layout.decimal(i)).strip())) if isinstance(v, str) else isinstance(v, (int, float))
                      for v in values)
        if 2 * numbers > len(values):
            out.add(i)
    return out


def _cell(value: Any, decimal: str, typed: bool) -> Any:
    if not (typed and isinstance(value, str)):
        return value
    text = _convert(value, decimal).strip()
    return float(text) if _POINT.fullmatch(text) else value


__all__ = ["AmbiguousTable", "write_plain_table"]
