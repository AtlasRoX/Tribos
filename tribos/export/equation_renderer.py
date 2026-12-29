"""
LaTeX equation renderer using matplotlib.mathtext (owned by EXPORT, feature 9).

Mathtext draws one line of mathematics. Systems of equations, cases, matrices and boxed results are laid out here:
their cells are drawn by mathtext and placed in rows and columns.
"""

from __future__ import annotations

import base64
import functools
import html
import io
import logging
import re
import threading
from dataclasses import dataclass, field
from typing import Any

import matplotlib

logger = logging.getLogger(__name__)

# Use headless Agg backend
matplotlib.use("Agg")
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.mathtext import math_to_image

# Matches block math $$...$$ and inline math $...$
# Disallows space right after opening $ or right before closing $ for inline math to prevent matching currency
MATH_TOKEN_RE = re.compile(r"(\$\$[\s\S]+?\$\$|\$(?!\s)(?:\\\$|[^\$\n])+?(?<!\s)\$)")


def _clean_latex(latex_str: str) -> str:
    """Strip bounding dollar delimiters and fix common mathtext differences."""
    clean = (latex_str or "").strip()
    if clean.startswith("$$") and clean.endswith("$$") and len(clean) >= 4:
        clean = clean[2:-2].strip()
    elif clean.startswith("$") and clean.endswith("$") and len(clean) >= 2:
        clean = clean[1:-1].strip()

    # Common LaTeX macros not recognized by mathtext or with different syntax
    clean = re.sub(r"\\le(?![a-zA-Z])", r"\\leq", clean)
    clean = re.sub(r"\\ge(?![a-zA-Z])", r"\\geq", clean)
    clean = re.sub(r"\\(?:tfrac|cfrac)(?![a-zA-Z])", r"\\frac", clean)
    clean = re.sub(r"\\(d?frac)\s*([0-9a-zA-Z])\s*([0-9a-zA-Z])", r"\\\1{\2}{\3}", clean)
    clean = re.sub(r"\\sqrt\s+(\\?[0-9a-zA-Z]+)", r"\\sqrt{\1}", clean)
    clean = re.sub(r"\\(?:[bB]igg?[lrm]?|displaystyle|textstyle|scriptstyle|limits|nolimits|nonumber|notag)(?![a-zA-Z])", "", clean)
    clean = re.sub(r"\\label\s*\{[^{}]*\}", "", clean)
    clean = re.sub(r"\\tag\*?\s*\{([^{}]*)\}", r"\\qquad (\1)", clean)
    clean = re.sub(r"\\operatorname\*", r"\\operatorname", clean)
    clean = re.sub(r"\\(?:color\s*\{[^{}]*\}|textcolor\s*\{[^{}]*\}|mathop(?![a-zA-Z]))", "", clean)
    clean = re.sub(r"\\pmod\s*\{([^{}]*)\}", r"\\ (\\mathrm{mod}\\ \1)", clean)
    clean = re.sub(r"\\hspace\*?\s*\{[^{}]*\}", r"\\quad ", clean)
    clean = re.sub(r"\\xrightarrow\s*\{([^{}]*)\}", r"\\overset{\1}{\\longrightarrow}", clean)
    return re.sub(r"\\([a-zA-Z]+)", lambda m: _MACROS.get(m.group(1), m.group(0)), clean)


# LaTeX commands mathtext does not know, and what draws the same.
_MACROS = {"implies": r"\Longrightarrow", "iff": r"\Longleftrightarrow", "lVert": r"\|", "rVert": r"\|", "bm": r"\boldsymbol",
           "textbf": r"\mathbf", "textit": r"\mathit", "textrm": r"\text", "mbox": r"\text", "stackrel": r"\overset",
           "land": r"\wedge", "lor": r"\vee", "coloneqq": ":=", "bmod": r"\ \mathrm{mod}\ ", "tr": r"\mathrm{tr}"}


# ---------------------------------------------------------------------------------------- rows, columns and frames
_PT = 10.0  # font size of a formula, in points
_ENV_RE = re.compile(r"\\begin\{(aligned|align\*?|equation\*?|gathered|gather\*?|split|cases|array|[pbBvV]?matrix|smallmatrix|"
                     r"multline\*?|eqnarray\*?)\}")
_DELIMITERS = {"pmatrix": "()", "bmatrix": "[]", "Bmatrix": "{}", "vmatrix": "||", "Vmatrix": "‖‖", "cases": "{."}


@dataclass
class _Box:
    """Drawn pieces around a baseline at y = 0, in points."""

    width: float = 0.0
    up: float = 0.0
    down: float = 0.0
    texts: list[tuple[float, float, str]] = field(default_factory=list)
    lines: list[list[tuple[float, float]]] = field(default_factory=list)

    def put(self, other: _Box, x: float, y: float) -> None:
        self.texts += [(x + a, y + b, t) for a, b, t in other.texts]
        self.lines += [[(x + a, y + b) for a, b in line] for line in other.lines]


def _split_top(tex: str, separator: str) -> list[str]:
    """The parts between separators ("&" or a row break) that are not inside braces or an inner environment."""
    parts, depth, start, i = [], 0, 0, 0
    while i < len(tex):
        if tex.startswith(r"\begin{", i):
            depth += 1
        elif tex.startswith(r"\end{", i):
            depth -= 1
        if depth == 0 and tex.startswith(separator, i):
            parts.append(tex[start:i])
            i += len(separator)
            start = i
            continue
        if tex[i] == "\\":
            i += 2
            continue
        depth += {"{": 1, "}": -1}.get(tex[i], 0)
        i += 1
    return [*parts, tex[start:]]


def _math_box(tex: str) -> _Box:
    body = tex.strip()
    if not body:
        return _Box()
    if body.startswith(("=", "<", ">", "\\")):
        body = "{}" + body  # keeps the space around a relation that starts a cell
    out = _mathtext().parse(f"${body}$", dpi=72, prop=_font())
    return _Box(out.width, out.height - out.depth, out.depth, [(0.0, 0.0, f"${body}$")])


@functools.lru_cache(maxsize=1)
def _mathtext() -> Any:
    from matplotlib.mathtext import MathTextParser

    return MathTextParser("path")


@functools.lru_cache(maxsize=1)
def _font() -> Any:
    from matplotlib.font_manager import FontProperties

    return FontProperties(size=_PT)


def _delimiter(mark: str, up: float, down: float) -> _Box:
    """A bracket as tall as the rows it encloses."""
    top, bottom, w = up, -down, 4.0
    mid = (top + bottom) / 2
    if mark in ("[", "]"):
        points = [(w, top), (0.0, top), (0.0, bottom), (w, bottom)]
    elif mark in ("|", "‖"):
        points = [(w / 2, top), (w / 2, bottom)]
    elif mark in ("(", ")"):
        half = (top - bottom) / 2
        points = [(w * (abs(t) ** 2.2), mid - half * t) for t in (k / 10 - 1 for k in range(21))]
    else:  # a brace: two mirrored curves that meet in a point at the middle
        half, w = (top - bottom) / 2, 5.0
        upper = [(w, 1.0), (w * .72, .97), (w * .56, .88), (w * .5, .75), (w * .5, .3), (w * .42, .12), (w * .25, .03), (0.0, 0.0)]
        points = [(x, mid + half * y) for x, y in upper] + [(x, mid - half * y) for x, y in reversed(upper[:-1])]
    if mark in ("]", ")", "}"):
        points = [(w - x, y) for x, y in points]
    box = _Box(w, up, down, lines=[points])
    if mark == "‖":
        box.lines.append([(x + 2.2, y) for x, y in points])
        box.width += 2.2
    return box


def _row(boxes: list[_Box], gap: float = 0.0) -> _Box:
    out = _Box()
    for box in boxes:
        if out.width and box.width:
            out.width += gap
        out.put(box, out.width, 0.0)
        out.width += box.width
        out.up, out.down = max(out.up, box.up), max(out.down, box.down)
    return out


def _grid(env: str, body: str, delimiters: str = "") -> _Box:
    columns = ""
    if env == "array":
        spec = re.match(r"\s*(?:\[[^\]]*\])?\s*\{([^{}]*)\}", body)
        if spec:
            columns, body = re.sub(r"[^lcr]", "", spec.group(1)), body[spec.end():]
    body = re.sub(r"\\(?:hline|toprule|midrule|bottomrule)(?![a-zA-Z])", "", body)
    rows = [re.sub(r"^\s*\[[-\d.]+\s*[a-z]{2}\]", "", r) for r in _split_top(body, r"\\")]
    cells = [[_layout(c) for c in _split_top(r, "&")] for r in rows if r.strip()]
    if not cells:
        return _Box()
    aligned = env.startswith(("align", "split", "eqnarray"))
    count = max(len(r) for r in cells)
    widths = [max((r[i].width for r in cells if i < len(r)), default=0.0) for i in range(count)]
    gaps = [0.0 if i == 0 else (2.0 if i % 2 else 2.0 * _PT) if aligned else 1.1 * _PT for i in range(count)]
    out, y = _Box(width=sum(widths) + sum(gaps)), 0.0
    for r in cells:
        up, down = max(max(b.up for b in r), .75 * _PT), max(max(b.down for b in r), .25 * _PT)
        y -= up
        x = 0.0
        for i, box in enumerate(r):
            x += gaps[i]
            side = "rl"[i % 2] if aligned else "l" if env == "cases" else columns[i] if i < len(columns) else "c"
            out.put(box, x + {"l": 0.0, "c": .5, "r": 1.0}[side] * (widths[i] - box.width), y)
            x += widths[i]
        y -= down + .45 * _PT
    height, axis = -y - .45 * _PT, .25 * _PT
    grid = _Box(out.width)
    grid.put(out, 0.0, height / 2 + axis)
    grid.up, grid.down = height / 2 + axis, height / 2 - axis
    marks = delimiters or _DELIMITERS.get(env, "")
    sides = [_delimiter(m, grid.up + 1.5, grid.down + 1.5) if m != "." else _Box() for m in marks]
    return _row([sides[0], grid, sides[1]], gap=3.0) if sides else grid


def _closing(tex: str, start: int, opened: str, closed: str) -> int:
    """Where the group opened just before `start` ends."""
    depth = 1
    for m in re.compile(f"{re.escape(opened)}|{re.escape(closed)}").finditer(tex, start):
        depth += 1 if m.group(0) == opened else -1
        if depth == 0:
            return m.start()
    raise ValueError("an environment or a group is not closed")


def _layout(tex: str) -> _Box:
    env, boxed = _ENV_RE.search(tex), re.search(r"\\(?:boxed|fbox)\s*\{", tex)
    if boxed and (env is None or boxed.start() < env.start()):
        end = _closing(tex, boxed.end(), "{", "}")
        inner = _layout(tex[boxed.end():end])
        frame = _Box(inner.width + 8, inner.up + 4, inner.down + 4)
        frame.put(inner, 4, 0)
        x, up, down = frame.width, frame.up, -frame.down
        frame.lines.append([(0, down), (0, up), (x, up), (x, down), (0, down)])
        return _row([_layout(tex[:boxed.start()]), frame, _layout(tex[end + 1:])], gap=3.0)
    if env is None:
        return _math_box(tex)
    name = env.group(1)
    end = _closing(tex, env.end(), f"\\begin{{{name}}}", f"\\end{{{name}}}")
    before, after = tex[:env.start()], tex[end + len(f"\\end{{{name}}}"):]
    left = re.search(r"\\left\s*(\\[{}|]|[\[\](){}|.])\s*$", before)
    right = re.match(r"\s*\\right\s*(\\[{}|]|[\[\](){}|.])", after)
    marks = ""
    if left and right:
        marks = "".join({r"\|": "‖"}.get(m.group(1), m.group(1)[-1]) for m in (left, right))
        before, after = before[:left.start()], after[right.end():]
    return _row([_layout(before), _grid(name, tex[env.end():end], marks), _layout(after)], gap=3.0)


def _draw_layout(clean: str, dpi: int) -> bytes:
    """A formula with rows, columns or a frame, drawn from mathtext pieces."""
    if len(_split_top(clean, r"\\")) > 1:
        clean = r"\begin{gathered}" + clean + r"\end{gathered}"
    box, pad = _layout(clean), 1.5
    width, height = box.width + 2 * pad, box.up + box.down + 2 * pad
    fig = Figure(figsize=(width / 72, height / 72), dpi=dpi)
    for x, y, text in box.texts:
        fig.text((x + pad) / width, (y + box.down + pad) / height, text, fontsize=_PT, va="baseline", ha="left")
    for line in box.lines:
        fig.add_artist(Line2D([(x + pad) / width for x, _ in line], [(y + box.down + pad) / height for _, y in line],
                              color="black", linewidth=.7, solid_joinstyle="round"))
    out = io.BytesIO()
    fig.savefig(out, format="png", dpi=dpi, transparent=True)
    return out.getvalue()


def _display_fractions(tex: str) -> str:
    """Fractions of a display formula at full size; those inside a script or another group keep theirs."""
    out, depth = [], 0
    for piece in re.split(r"(\\[a-zA-Z]+|\\.|[{}])", tex):
        depth += {"{": 1, "}": -1}.get(piece, 0)
        out.append(r"\dfrac" if piece == r"\frac" and depth == 0 else piece)
    return "".join(out)


# "Download everything" renders the PDF and the Word file at the same time, and mathtext's parser is one shared object.
_LOCK = threading.RLock()


def render_latex_to_png(latex_str: str, dpi: int = 180) -> bytes:
    """Render a LaTeX equation into PNG bytes with a transparent background and tight bounding box."""
    with _LOCK:
        return _render(latex_str, dpi)


@functools.lru_cache(maxsize=256)
def _render(latex_str: str, dpi: int) -> bytes:
    clean = _clean_latex(latex_str)
    if not clean:
        return b""
    if (latex_str or "").strip().startswith("$$"):
        clean = _display_fractions(clean)

    buf = io.BytesIO()
    if _ENV_RE.search(clean) or r"\boxed" in clean or r"\\" in clean:
        try:
            return _draw_layout(clean, dpi)
        except Exception:  # noqa: BLE001 - a construct mathtext cannot draw: fall through to the plain text
            logger.debug("Formula layout failed", exc_info=True)
    try:
        math_to_image(f"${clean}$", buf, dpi=dpi, format="png")
        return buf.getvalue()
    except Exception:
        # A command mathtext does not know: the formula as readable text, else as it was written.
        from .math_text import latex_to_text

        for text in (latex_to_text(clean), clean.replace("$", "")):
            if not text:
                continue
            fig = Figure(figsize=(0.01, 0.01))
            try:
                fig.text(0, 0, text, fontsize=_PT, parse_math=False)
                out = io.BytesIO()
                fig.savefig(out, format="png", dpi=dpi, transparent=True, bbox_inches="tight", pad_inches=0.02)
                return out.getvalue()
            except Exception:  # noqa: BLE001 - try the next, simpler rendering
                continue
        return b""


def render_latex_to_data_uri(latex_str: str, dpi: int = 180) -> str:
    """Render a LaTeX equation into a base64 data URI string."""
    png = render_latex_to_png(latex_str, dpi=dpi)
    if not png:
        return ""
    b64 = base64.b64encode(png).decode("ascii")
    return f"data:image/png;base64,{b64}"


_TAG_RE = re.compile(r"(<[^>]+>)")
_VOID_TAGS = {"br", "hr", "img"}
_MAX_DISPLAY_PT = 470.0  # the text width of an A4 page


def _equation_img(tex: str, dpi: int) -> str:
    """The formula as an <img> at its printed size (fpdf2 reads width and height in points)."""
    from PIL import Image

    png = render_latex_to_png(tex, dpi=dpi)
    if not png:
        return ""
    with Image.open(io.BytesIO(png)) as img:
        gap = round(4 * dpi / 72)  # 4 points of air above and below: fpdf2 gives pictures no margins
        spaced = Image.new("RGBA", (img.width, img.height + 2 * gap), (255, 255, 255, 0))
        spaced.paste(img, (0, gap))
        buf = io.BytesIO()
        spaced.save(buf, format="PNG")
        png = buf.getvalue()
        width, height = (px * 72.0 / dpi for px in spaced.size)
    scale = min(1.0, _MAX_DISPLAY_PT / width)
    b64 = base64.b64encode(png).decode("ascii")
    return f'<img src="data:image/png;base64,{b64}" width="{width * scale:.2f}" height="{height * scale:.2f}">'


def _plain_cell(markup: str) -> str:
    """A table cell as one run of text: fpdf2 raises on tags inside a cell. A cell that is bold throughout stays bold."""
    text = MATH_TOKEN_RE.sub(lambda m: html.escape(_math_as_text(html.unescape(m.group(0))), quote=False), markup)
    plain = " ".join(_TAG_RE.sub("", re.sub(r"<br\s*/?>", " ", text)).split())
    whole = re.fullmatch(r"\s*<strong>(?:(?!</?strong>).)*</strong>\s*", markup, re.S)
    return f"<b>{plain}</b>" if whole and plain else plain


def _math_as_text(tex: str) -> str:
    from .math_text import latex_to_text

    return latex_to_text(tex) or _clean_latex(tex)


def replace_equations_in_html(html_text: str, dpi: int = 300) -> str:
    """Formulas in the report's HTML, in the forms fpdf2 can lay out.

    A display formula becomes a centred picture in a paragraph of its own. A formula in running text becomes text with
    real subscripts and superscripts, because fpdf2 cannot put a picture inside a line. Table cells become plain text.
    Code is left exactly as written.
    """
    from .math_text import latex_to_text

    html_text = re.sub(r"(<t([dh])\b[^>]*>)(?!<font)(.*?)(</t\2>)",
                       lambda m: m.group(1) + _plain_cell(m.group(3)) + m.group(4), html_text, flags=re.S)
    out: list[str] = []
    stack: list[tuple[str, str]] = []  # (name, tag as written) of the open elements

    def formula(m: re.Match[str]) -> str:
        tex = html.unescape(m.group(0))
        names = [name for name, _ in stack]
        inline = latex_to_text(tex, markup=not any(n.startswith("h") for n in names))
        # Inside a heading, a link or emphasis a picture has no place; a matrix in a sentence needs one.
        holds_picture = not stack or names[-1] in ("p", "li", "blockquote")
        if holds_picture and (tex.startswith("$$") or inline is None):
            img = _equation_img(tex, dpi)
            if img:
                centred = f'<p align="center">{img}</p>'
                return f"</p>{centred}{stack[-1][1]}" if stack and names[-1] == "p" else centred
        return inline if inline is not None else html.escape(_clean_latex(tex), quote=False)

    for piece in _TAG_RE.split(html_text):
        tag = re.match(r"<(/?)([a-zA-Z0-9]+)", piece) if piece.startswith("<") else None
        if tag is None:
            in_code = any(name in ("code", "pre", "font", "td", "th") for name, _ in stack)
            out.append(piece if in_code else MATH_TOKEN_RE.sub(formula, piece))
            continue
        name = tag.group(2).lower()
        if tag.group(1):
            while stack and stack.pop()[0] != name:
                pass
        elif name not in _VOID_TAGS:
            stack.append((name, piece))
        out.append(piece)
    # The paragraphs that a formula on its own line leaves empty before and after it.
    return re.sub(r"<p(?: line-height=\"[^\"]*\")?>(?:\s|<br\s*/?>)*</p>", "", "".join(out))
