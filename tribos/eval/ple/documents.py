"""
Reading the files of a task, and checking the ones the agent hands in. No model is involved.

The bytes come from the task container and are parsed here, so reading a PDF or a workbook does not depend on what is
installed there. The checks find what a grader would trip over: a file that is missing, empty or does not open, formula
errors, formulas without a stored value, text left to fill in, and arithmetic that does not hold.
"""

from __future__ import annotations

import base64
import io
import re
import zipfile
from collections.abc import Iterator
from pathlib import PurePosixPath
from typing import Any

from ...verify.math_claims import audit_answer

IMAGES = {".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".gif": "image/gif", ".webp": "image/webp"}
MAX_ROWS = 5000  # of one sheet
AUDIT_CHARS = 40_000
_ERROR_CELL = re.compile(r"#(?:REF!|DIV/0!|VALUE!|NAME\?|N/A|NUM!|NULL!)")
_TO_FILL_IN = re.compile(r"\b(?:TODO|TBD|FIXME|lorem ipsum|to be (?:completed|filled in))\b|\[(?:insert|your|name|date)\b[^\]]*\]", re.I)
_PATH = re.compile(r"(?<![\w/.:])/(?:[\w.@+-]+/)+[\w.@+-]*\w\.[A-Za-z]\w{0,5}\b")


def suffix(path: str) -> str:
    return PurePosixPath(path).suffix.lower()


def _pdf(data: bytes) -> Iterator[str]:
    from pypdf import PdfReader

    for n, page in enumerate(PdfReader(io.BytesIO(data)).pages, 1):
        text = (page.extract_text() or "").strip()
        yield f"--- page {n} ---\n{text or '(no text on this page: look at it with view_page)'}"


def _docx(data: bytes) -> Iterator[str]:
    from docx import Document
    from docx.table import Table

    for block in Document(io.BytesIO(data)).iter_inner_content():
        if isinstance(block, Table):
            for row in block.rows:
                yield "| " + " | ".join(cell.text.replace("\n", " ") for cell in row.cells) + " |"
        elif block.text.strip():
            style = (block.style.name if block.style is not None else "") or ""
            yield ("# " if style.startswith(("Heading", "Title")) else "") + block.text


def _xlsx(data: bytes) -> Iterator[str]:
    """Each filled cell with its address: the stored value, and the formula behind it."""
    from openpyxl import load_workbook  # type: ignore[import-untyped]

    formulas = load_workbook(io.BytesIO(data), read_only=True)
    values = load_workbook(io.BytesIO(data), read_only=True, data_only=True)
    for sheet in formulas.worksheets:
        yield f"--- sheet {sheet.title} ---"
        rows = zip(sheet.iter_rows(max_row=MAX_ROWS), values[sheet.title].iter_rows(max_row=MAX_ROWS), strict=False)
        for row, stored in rows:
            cells = []
            for cell, value in zip(row, stored, strict=False):
                if cell.value is None:
                    continue
                formula = isinstance(cell.value, str) and cell.value.startswith("=")
                shown = "(not calculated)" if value.value is None else value.value
                cells.append(f"{cell.coordinate}: {shown}" + (f" [{cell.value}]" if formula else ""))
            if cells:
                yield " | ".join(cells)


def _zip(data: bytes) -> Iterator[str]:
    with zipfile.ZipFile(io.BytesIO(data)) as archive:
        broken = archive.testzip()
        if broken:
            raise ValueError(f"{broken} in the archive is damaged")
        yield from (f"{item.file_size:>12} {item.filename}" for item in archive.infolist())


_READERS = {".pdf": _pdf, ".docx": _docx, ".xlsx": _xlsx, ".xlsm": _xlsx, ".zip": _zip}


def text_of(path: str, data: bytes) -> str:
    """The file as text. Raises whatever its reader raises when it does not open; ValueError for a binary file."""
    kind = suffix(path)
    if kind in _READERS:
        return "\n".join(_READERS[kind](data))
    if kind in IMAGES:
        raise ValueError("this is an image: look at it with view_page")
    if b"\0" in data[:4096] and not data.startswith((b"\xff\xfe", b"\xfe\xff")):
        raise ValueError(f"a binary file ({len(data)} bytes) with no reader here; use a program in the container")
    return data.decode("utf-16" if data.startswith((b"\xff\xfe", b"\xfe\xff")) else "utf-8", "replace")


def picture(path: str, data: bytes, page: int = 1, width: int = 1600) -> str:
    """One page of a PDF, or an image, as a data address for the model."""
    kind = suffix(path)
    if kind in IMAGES:
        return f"data:{IMAGES[kind]};base64,{base64.b64encode(data).decode()}"
    if kind != ".pdf":
        raise ValueError("only PDF pages and images can be shown; convert the file in the container first")
    import pypdfium2

    document = pypdfium2.PdfDocument(data)
    try:
        if not 1 <= page <= len(document):
            raise ValueError(f"the file has pages 1 to {len(document)}")
        sheet = document[page - 1]
        out = io.BytesIO()
        sheet.render(scale=min(4.0, width / max(sheet.get_size()))).to_pil().convert("RGB").save(out, "JPEG", quality=85)
    finally:
        document.close()
    return f"data:image/jpeg;base64,{base64.b64encode(out.getvalue()).decode()}"


def named_paths(instruction: str) -> list[str]:
    """Absolute file paths the task text names: inputs, and the places where results have to be."""
    return list(dict.fromkeys(_PATH.findall(instruction)))


def problems(path: str, data: bytes) -> tuple[str, list[str]]:
    """(the file's text, what is wrong with it)."""
    if not data:
        return "", [f"{path} is empty."]
    kind = suffix(path)
    try:
        text = text_of(path, data)
    except Exception as exc:  # noqa: BLE001 - each reader has its own errors
        if kind in _READERS:
            return "", [f"{path} does not open as {kind}: {type(exc).__name__}: {str(exc)[:200]}"]
        return "", []
    found = []
    if kind in (".xlsx", ".xlsm", ".docx", ".csv", ".md", ".txt") and (errors := _ERROR_CELL.findall(text)):
        found.append(f"{path} holds {len(errors)} formula error(s): {', '.join(sorted(set(errors)))}.")
    if kind in (".xlsx", ".xlsm") and (blank := text.count("(not calculated)")):
        found.append(f"{path} has {blank} formula cell(s) without a stored value; a reader that does not calculate sees "
                     "them empty. Recalculate it (LibreOffice headless, if installed), or write the values.")
    if kind not in (".py", ".zip") and (left := sorted({m.group(0) for m in _TO_FILL_IN.finditer(text)})):
        found.append(f"{path} still has text to fill in: {', '.join(left[:5])}.")
    if kind in (".docx", ".md", ".txt", ".pdf"):
        found += [f"{path}: \"{claim.text[:160]}\" does not hold: {claim.detail[:240]}" for claim in _wrong_sums(text)]
    return text, found


def _wrong_sums(text: str) -> list[Any]:
    try:
        failed = audit_answer(text[:AUDIT_CHARS]).failed
    except Exception:  # noqa: BLE001 - the audit reads free text; what it cannot read it does not judge
        return []
    # Only sums written out in numbers. In a long document a letter stands for different things in different sections.
    return [c for c in failed if re.search(r"\d\s*(?:[-+*/×^]|\\cdot|\\times)\s*\d", c.text)][:6]
