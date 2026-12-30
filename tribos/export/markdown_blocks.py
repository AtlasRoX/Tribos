"""
Markdown to typed blocks for the report renderers (owned by EXPORT, feature 9).

markdown-it-py with commonmark plus GFM tables and strikethrough; raw HTML is disabled, so HTML in an
answer is shown as text rather than interpreted.
"""

from __future__ import annotations

import functools
import os
import re
import unicodedata
from collections.abc import Iterable
from dataclasses import dataclass, field
from typing import Any

from markdown_it import MarkdownIt
from markdown_it.common.utils import escapeHtml
from markdown_it.token import Token

from .math_text import DOLLAR, dollars, formula_end


def _image_as_text(self: Any, tokens: Any, idx: int, options: Any, env: Any) -> str:
    # fpdf2's write_html loads <img src> from local files and URLs; answers are client-supplied, so an
    # image is shown as its alt text and never fetched.
    alt = self.renderInlineAsText(tokens[idx].children or [], options, env) or "image"
    return f"<i>[{escapeHtml(alt)}]</i>"


def _math_span(state: Any, silent: bool) -> bool:
    """Keep $...$ and $$...$$ as literal text: without this, "*" and "_" in "$a_1 * b_2 * c$" become emphasis and
    "\\{" loses its backslash, so the PDF export cannot find or render the equation. An escaped dollar sign gets a
    mark of its own, so that no renderer pairs it with a later one."""
    escaped = state.src.startswith("\\$", state.pos)
    if state.src[state.pos] != "$" and not escaped:
        return False
    end = 0 if escaped else formula_end(state.src, state.pos)
    if not silent:
        token = state.push("text", "", 0)
        token.content = state.src[state.pos:end] if end else DOLLAR if escaped else "$"
    state.pos = end or state.pos + 1 + escaped
    return True


_BREAK_TAG = re.compile(r"<br\s*/?>[ \t]*\n?", re.I)


def _break_tag(state: Any, silent: bool) -> bool:
    """<br>, which answers use in table cells, is a line break as on screen; any other tag stays text."""
    m = _BREAK_TAG.match(state.src, state.pos)
    if not m:
        return False
    if not silent:
        state.push("hardbreak", "br", 0)
    state.pos = m.end()
    return True


@functools.lru_cache(maxsize=1)
def markdown_parser() -> MarkdownIt:
    # breaks: a single newline is a line break, as on screen (two written lines export as two lines, not one).
    md = MarkdownIt("commonmark", {"html": False, "breaks": True}).enable("table").enable("strikethrough")
    md.inline.ruler.before("escape", "math_span", _math_span)
    md.inline.ruler.before("escape", "break_tag", _break_tag)
    md.add_render_rule("image", _image_as_text)
    return md


def render_html(text: str, parser: MarkdownIt | None = None) -> str:
    """The Markdown as HTML for fpdf2, which prints the number or bullet of <li>text but loses that of <li><p>text (a
    list with blank lines). So the paragraphs of an item stand in it bare, with a line break between two of them, and an
    item that begins with a formula, a table or code gets a line for its marker."""
    md = parser or markdown_parser()
    tokens = md.parse(text or "")
    items: list[list[int]] = []  # per open item: its level, and how many blocks it holds so far
    out: list[Token] = []
    for i, t in enumerate(tokens):
        if t.type in ("fence", "code_block"):
            t.content = t.content.expandtabs(4)  # fpdf2 prints no tab: the indentation of the code would be lost
        if t.type == "list_item_open":
            items.append([t.level, 0])
        elif t.type == "list_item_close":
            items.pop()
        elif items and t.level == items[-1][0] + 1:
            if t.type in ("paragraph_open", "paragraph_close"):
                t.hidden = True
            if t.nesting >= 0:
                text = t.type == "paragraph_open" and not tokens[i + 1].content.lstrip().startswith("$$")
                if not items[-1][1] and not text:
                    out.append(Token("html_block", "", 0, content="&nbsp;"))
                elif items[-1][1] and t.type == "paragraph_open":
                    out.append(Token("html_block", "", 0, content="<br>"))
                items[-1][1] += 1
        out.append(t)
    return md.renderer.render(out, md.options, {})


@dataclass
class Run:
    text: str
    bold: bool = False
    italic: bool = False
    code: bool = False
    strike: bool = False
    link: str | None = None


@dataclass
class Block:
    type: str  # heading | paragraph | table | code | hr
    level: int = 0
    runs: list[Run] = field(default_factory=list)
    list_kind: str | None = None  # bullet | ordered (paragraph inside a list item)
    depth: int = 0  # list nesting depth, 1-based when list_kind is set
    first_in_item: bool = True
    list_id: int = 0  # which list of the document the item belongs to
    list_start: int = 1  # the number its first item carries
    quote: bool = False
    header: list[list[Run]] = field(default_factory=list)
    rows: list[list[list[Run]]] = field(default_factory=list)
    text: str = ""
    lang: str = ""


def inline_runs(token: Any) -> list[Run]:
    runs: list[Run] = []
    bold = italic = strike = False
    link: str | None = None
    link_text_start = 0
    for ch in getattr(token, "children", None) or []:
        t = ch.type
        if t == "strong_open":
            bold = True
        elif t == "strong_close":
            bold = False
        elif t == "em_open":
            italic = True
        elif t == "em_close":
            italic = False
        elif t == "s_open":
            strike = True
        elif t == "s_close":
            strike = False
        elif t == "link_open":
            link = str(ch.attrs.get("href") or "") or None
            link_text_start = len(runs)
        elif t == "link_close":
            text = dollars("".join(r.text for r in runs[link_text_start:]))
            if link and text.strip() != link:
                runs.append(Run(text=f" ({link})", italic=italic, bold=bold))
            link = None
        elif t == "text":
            runs.append(Run(text=ch.content, bold=bold, italic=italic, strike=strike, link=link))
        elif t == "code_inline":
            runs.append(Run(text=ch.content, bold=bold, italic=italic, code=True, link=link))
        elif t in ("softbreak", "hardbreak"):
            # A written newline is a line break in the document as on screen (python-docx turns "\n" into <w:br/>).
            runs.append(Run(text="\n"))
        elif t == "image":
            alt = ch.content or "image"
            runs.append(Run(text=f"[{alt}]", italic=True))
    return runs


def parse_blocks(text: str) -> list[Block]:
    tokens = markdown_parser().parse(text or "")
    blocks: list[Block] = []
    lists: list[tuple[str, int, int]] = []  # (kind, id, first number) of the open lists
    n_lists = 0
    quote_depth = 0
    item_fresh: list[bool] = []
    table: Block | None = None
    row: list[list[Run]] | None = None
    in_head = False
    i = 0
    while i < len(tokens):
        t = tokens[i]
        tt = t.type
        if tt == "heading_open":
            blocks.append(Block(type="heading", level=int(t.tag[1]), runs=inline_runs(tokens[i + 1])))
            i += 3
            continue
        if tt in ("bullet_list_open", "ordered_list_open"):
            n_lists += 1
            start = (t.attrs or {}).get("start", 1)
            lists.append(("ordered" if tt == "ordered_list_open" else "bullet", n_lists, int(start)))
        elif tt in ("bullet_list_close", "ordered_list_close"):
            if lists:
                lists.pop()
        elif tt == "list_item_open":
            item_fresh.append(True)
        elif tt == "list_item_close":
            if item_fresh:
                item_fresh.pop()
        elif tt == "blockquote_open":
            quote_depth += 1
        elif tt == "blockquote_close":
            quote_depth = max(0, quote_depth - 1)
        elif tt == "paragraph_open" and table is None:
            block = Block(type="paragraph", runs=inline_runs(tokens[i + 1]), quote=quote_depth > 0)
            if lists:
                block.list_kind, block.list_id, block.list_start = lists[-1]
                block.depth = len(lists)
                block.first_in_item = item_fresh[-1] if item_fresh else True
                if item_fresh:
                    item_fresh[-1] = False
            blocks.append(block)
            i += 3
            continue
        elif tt == "table_open":
            table = Block(type="table")
        elif tt == "thead_open":
            in_head = True
        elif tt == "thead_close":
            in_head = False
        elif tt == "tr_open":
            row = []
        elif tt == "tr_close" and table is not None and row is not None:
            if in_head and not table.header:
                table.header = row
            else:
                table.rows.append(row)
            row = None
        elif tt in ("th_open", "td_open") and row is not None:
            row.append(inline_runs(tokens[i + 1]))
            i += 3
            continue
        elif tt == "table_close" and table is not None:
            blocks.append(table)
            table = None
        elif tt in ("fence", "code_block"):
            blocks.append(Block(type="code", text=t.content.rstrip("\n"), lang=(t.info or "").strip()))
        elif tt == "hr":
            blocks.append(Block(type="hr"))
        i += 1
    return blocks


def runs_text(runs: Iterable[Run]) -> str:
    return "".join(r.text for r in runs)


# -----------------------------------------------------------------------------
# Glyph coverage for the PDF fonts
# -----------------------------------------------------------------------------

# Google Sans and Google Sans Code (SIL Open Font License 1.1, see fonts/OFL-*.txt), bundled so every export uses the
# same typeface as the web app on any server. DejaVu (shipped with matplotlib) is the fallback for the few glyphs
# Google Sans lacks.
REPORT_FONT_DIR = os.path.join(os.path.dirname(__file__), "fonts")
REPORT_FONTS = {
    "regular": "GoogleSans-Regular.ttf",
    "medium": "GoogleSans-Medium.ttf",
    "bold": "GoogleSans-Bold.ttf",
    "italic": "GoogleSans-Italic.ttf",
    "bold_italic": "GoogleSans-BoldItalic.ttf",
    "mono": "GoogleSansCode-Regular.ttf",
    "mono_bold": "GoogleSansCode-Bold.ttf",
}


def report_font_path(key: str) -> str | None:
    path = os.path.join(REPORT_FONT_DIR, REPORT_FONTS[key])
    return path if os.path.isfile(path) else None


# Windows fonts for letters that the bundled fonts lack: (file, a test for the text that needs it first).
_SYSTEM_FONTS = (
    ("YuGothM.ttc", "[\u3040-\u30ff]"),  # kana: Japanese forms of the Chinese characters
    ("malgun.ttf", "[\u1100-\u11ff\u3130-\u318f\uac00-\ud7af]"),  # Hangul
    ("msyh.ttc", ""), ("msgothic.ttc", ""), ("malgun.ttf", ""), ("YuGothM.ttc", ""), ("seguisym.ttf", ""), ("segoeui.ttf", ""),
    ("Nirmala.ttc", ""),
)
# Scripts whose letters have to be joined or set from right to left, which needs a text shaper.
_SHAPED = re.compile("[\u0590-\u08ff\u0900-\u0dff\u0e00-\u109f\u1780-\u17ff\ufb1d-\ufdff\ufe70-\ufeff]")
_PLAIN_SIGNS = str.maketrans({"✅": "✓", "❌": "✗", "❎": "✗", "➡": "→", "⬅": "←", "⭐": "★"})


def system_fallback_fonts(text: str, covered: Iterable[int]) -> list[str]:
    """Fonts of this computer that together have the characters of the text that `covered` lacks (as far as there are any)."""
    folder = os.path.join(os.environ.get("SYSTEMROOT") or "", "Fonts")
    missing = {ord(ch) for ch in text if ord(ch) > 127} - set(covered) - _NEVER_DRAWN
    found: list[str] = []
    for name, wanted_by in _SYSTEM_FONTS:
        path = os.path.join(folder, name)
        if not missing or path in found or not os.path.isfile(path) or not re.search(wanted_by, text):
            continue
        try:
            has = missing & font_cmap(path)
        except Exception:  # noqa: BLE001 - a font that cannot be read is no fallback
            continue
        if has:
            found.append(path)
            missing -= has
    return found


def unprintable_notice(text: str, cmap: Iterable[int] | None) -> str:
    """What the PDF cannot show of the text, in words, or "" when it shows all of it. Pictures such as emoji are not named."""
    covered = set(cmap or ())
    lost: dict[str, int] = {}
    for ch in text:
        if ord(ch) > 127 and unicodedata.category(ch)[0] in "LMN" and ch != DOLLAR and ord(ch) not in _NEVER_DRAWN and not _drawable(ch, covered):
            word = unicodedata.name(ch, "UNKNOWN").split()[0]
            script = {"CJK": "Chinese", "HIRAGANA": "Japanese", "KATAKANA": "Japanese", "HANGUL": "Korean"}.get(word, word.capitalize())
            lost[script] = lost.get(script, 0) + 1
    notes = []
    if lost:
        names = ", ".join(f"{script} ({count})" for script, count in sorted(lost.items()))
        notes.append(f"Some characters cannot be shown in this PDF and were left out: {names}.")
    if _SHAPED.search(text):
        notes.append("Text in Arabic, Hebrew, Hindi, Bengali, Thai or a similar script is not set correctly in this PDF: its letters are "
                     "not joined or stand in the wrong order.")
    return " ".join([*notes, "The Word file has the text as it was written."]) if notes else ""


def report_cmap() -> set[int] | None:
    """Code points the report fonts can draw: Google Sans plus the DejaVu fallback."""
    covered: set[int] = set()
    regular = report_font_path("regular")
    try:
        if regular:
            covered |= font_cmap(regular)
    except Exception:  # noqa: BLE001
        pass
    covered |= default_cmap() or set()
    return covered or None


def dejavu_font_dir() -> str | None:
    try:
        import matplotlib
    except ImportError:
        return None
    path = os.path.join(os.path.dirname(matplotlib.__file__), "mpl-data", "fonts", "ttf")
    return path if os.path.isfile(os.path.join(path, "DejaVuSans.ttf")) else None


@functools.lru_cache(maxsize=12)
def font_cmap(font_path: str) -> frozenset:
    from fontTools.ttLib import TTFont

    font = TTFont(font_path, lazy=True, fontNumber=0)
    try:
        return frozenset((font.getBestCmap() or {}).keys())
    finally:
        font.close()


def default_cmap() -> set[int] | None:
    folder = dejavu_font_dir()
    if not folder:
        return None
    try:
        return set(font_cmap(os.path.join(folder, "DejaVuSans.ttf")))
    except Exception:  # noqa: BLE001
        return None


# Variation selectors, the joiner and the box of the number emoji: marks of the sign before them.
_NEVER_DRAWN = {0xFE0F, 0xFE0E, 0x200D, 0x20E3}
_SPACE_BEFORE_CLOSE = re.compile(r"([(\[]) +| +([)\]])")


def _drawable(ch: str, covered: set[int]) -> str:
    """The character, or the plain ones it stands for ("𝔼" is E, "✅" is ✓), or "" when the fonts have neither."""
    for form in (ch, ch.translate(_PLAIN_SIGNS), unicodedata.normalize("NFKC", ch)):
        if all(ord(c) in covered or ord(c) < 128 for c in form):
            return form
    return ""


def strip_unsupported_glyphs(text: str, cmap: Iterable[int] | None = None) -> str:
    """Drop characters the font cannot draw (emoji, variation selectors); keeps ⚠ ≥ ± µ × → and Greek. A letter that is
    dropped here has to be named by `unprintable_notice`."""
    covered = set(cmap) if cmap is not None else default_cmap()
    out = []
    for ch in text or "":
        cp = ord(ch)
        if cp < 128 or ch in "\n\t":
            out.append(ch)
        elif cp in _NEVER_DRAWN:
            continue
        elif covered is None or cp in covered:
            out.append(ch)
        else:
            out.append(_drawable(ch, covered))
    cleaned = "".join(out)
    return _SPACE_BEFORE_CLOSE.sub(lambda m: m.group(1) or m.group(2), cleaned)

