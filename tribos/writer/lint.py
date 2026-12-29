"""
Presentation check for a written answer: what a reader must never see, and whether the answer follows the user's own
task list. Deterministic, so it runs on every answer at no model cost.

`presentation_issues` lists the problems; `clean_presentation` removes the ones that can be removed without
rewriting (internal ids in headings, "established background:" tags, "(see q3)" cross references, report-template headings);
the rest are given to the editor (tribos.writer.editor) as instructions.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

# Internal identifiers: sub-question ids, requested-item ids.
_ID_HEADING = re.compile(r"(?m)^(#{1,6}\s*)\[?\s*(?:q|req-?)\d+\s*\]?\s*[:.)\-–—]?\s*")
# "Q1 = 500 kJ" is a heat and "q1 = 40 W/m²" a flux: only a small q that is given no value is an id.
_ID_INLINE = re.compile(r"\[\s*(?:q|req-?)\d+\s*\]|\((?:see\s+)?(?:q|req-?)\d+\)|\b(?:sub-?question\s+)?(?-i:q)\d+\b(?!\s*(?:=|≈|\\approx))(?=[\s,;:.)\]–-]*(?:[–-]\s*q\d+|above|below)?)", re.I)
_BG_TAG = re.compile(r"\(?\b(?:established|textbook)\s+background\b\)?\s*[:,—–-]?\s*", re.I)

# Pipeline vocabulary that tells the reader about the machinery instead of the answer.
_JARGON = [
    (re.compile(r"\b(?:in|from|within|per)\s+(?:the\s+)?evidence\b|\bthe\s+evidence\s+(?:shows|contains|provides|gives|states)\b", re.I), "refers to 'the evidence'"),
    (re.compile(r"\btool_status\b|\bexecution_artifacts?\b|<\/?[a-z_]+(?:\s[^>]*)?>", re.I), "shows internal tags or fields"),
    (re.compile(r"`?\b(?:axiom|dynamis|physis|calcula|archivon|sage)_[a-z_]+\b`?", re.I), "names an internal tool"),
    (re.compile(r"\b(?:the\s+)?(?:verified\s+)?mathematics\s+agent\b|\bmath(?:s)?\s+agent\b|\bthe\s+agent(?:'s)?\b|\bagent\.[a-z_.]+", re.I), "mentions an internal agent"),
    (re.compile(r"\b(?:Calcula|Axiom|Dynamis|Physis|Archivon)\b(?!\s*\()"), "names an internal engine"),
    (re.compile(r"\bcopied\s+exactly\b|\bquoted\s+exactly\b|\bas\s+(?:quoted|returned)\s+by\b", re.I), "narrates copying tool output"),
    (re.compile(r"\b(?:is|are|was|were)\s+not\s+(?:quoted|reported|computed)\s+here\b", re.I), "declines to give a value without a reason the reader can use"),
]
# Computer-algebra output pasted as prose: '**' powers, '*' products between symbols, sqrt( / exp( calls.
_RAW_CAS = re.compile(r"(?<![`$\\])\b(?:sqrt|exp|sin|cos|log)\([^)]{0,80}\)\s*[*/]|\w\*\*\w|\d\*[a-z(]|\)\*\(", re.I)
_LONG_FLOAT = re.compile(r"(?<![\w.])-?\d+\.\d{10,}(?![\w])")


@dataclass
class Issue:
    kind: str
    detail: str
    excerpt: str = ""


def _outside_code(text: str) -> str:
    """The text with fenced and inline code blanked out (code may legitimately show raw expressions)."""
    text = re.sub(r"```.*?```", lambda m: " " * len(m.group(0)), text, flags=re.S)
    return re.sub(r"`[^`\n]*`", lambda m: " " * len(m.group(0)), text)


def _outside_math(text: str) -> str:
    text = re.sub(r"\$\$.*?\$\$", lambda m: " " * len(m.group(0)), text, flags=re.S)
    return re.sub(r"\$[^$\n]+\$", lambda m: " " * len(m.group(0)), text)


def _excerpt(text: str, start: int, end: int) -> str:
    s = max(0, start - 40)
    return " ".join(text[s:end + 40].split())


def presentation_issues(answer: str, outline: list[tuple[str, str]] | None = None) -> list[Issue]:
    issues: list[Issue] = []
    text = answer or ""
    prose = _outside_math(_outside_code(text))
    for m in _ID_HEADING.finditer(text):
        issues.append(Issue("internal_id", "heading carries an internal id", m.group(0).strip()))
    for m in _ID_INLINE.finditer(prose):
        issues.append(Issue("internal_id", "internal id in the text", _excerpt(prose, m.start(), m.end())))
    for m in _BG_TAG.finditer(prose):
        issues.append(Issue("label", "'established background' tag", _excerpt(prose, m.start(), m.end())))
    for pat, why in _JARGON:
        for m in pat.finditer(prose if "tag" not in why else _outside_code(text)):
            issues.append(Issue("jargon", why, _excerpt(prose, m.start(), m.end())))
    no_code = _outside_code(text)
    for m in _RAW_CAS.finditer(_outside_math(no_code)):
        issues.append(Issue("raw_math", "computer-algebra syntax instead of LaTeX", _excerpt(no_code, m.start(), m.end())))
    for line in no_code.splitlines():
        if len(line) > 400 and line.count(" ") < len(line) / 25:
            issues.append(Issue("raw_math", "very long unbroken expression", line[:120]))
    for m in _LONG_FLOAT.finditer(_outside_math(no_code)):
        issues.append(Issue("precision", "number with more digits than are meaningful", m.group(0)))
    if outline:
        issues.extend(outline_issues(text, outline))
    # One issue per excerpt and kind is enough for the editor.
    seen: set[tuple[str, str]] = set()
    unique = []
    for i in issues:
        key = (i.kind, i.excerpt[:60])
        if key not in seen:
            seen.add(key)
            unique.append(i)
    return unique


def _headings(text: str) -> list[str]:
    return [m.group(1).strip() for m in re.finditer(r"(?m)^#{2,4}\s+(.+?)\s*$", text)]


def outline_issues(text: str, outline: list[tuple[str, str]]) -> list[Issue]:
    """Each user task should have its own heading starting with its label, in the user's order."""
    heads = _headings(text)
    positions = []
    missing = []
    for label, body in outline:
        pat = re.compile(rf"^(?:task\s+|part\s+|\()?{re.escape(label)}[.):\s]", re.I)
        idx = next((i for i, h in enumerate(heads) if pat.match(h)), None)
        if idx is None:
            missing.append(f"{label}. {body[:70]}")
        else:
            positions.append(idx)
    out = []
    if missing:
        out.append(Issue("outline", "the user's tasks are not each answered under their own numbered heading",
                         "; ".join(missing[:8])))
    if positions != sorted(positions):
        out.append(Issue("outline", "the task sections are not in the user's order"))
    return out


def _drop_echoed_instructions(text: str, question: str) -> str:
    """Remove the question's own prohibitions repeated verbatim as a sentence of the answer ("... infinitely many twin
    primes. Do not claim a proof that does not exist."): an instruction to the writer, not part of the answer."""
    rules = {re.sub(r"\s+", " ", m.group(0)).strip() for m in _PROHIBITION_RE.finditer(question or "")}
    rules = {r for r in rules if len(r.split()) >= 4}
    if not rules:
        return text
    parts = re.split(r"(```.*?```)", text, flags=re.S)
    for i in range(0, len(parts), 2):  # outside code fences
        for rule in rules:
            pattern = r"(?<![^\s])" + r"\s+".join(map(re.escape, rule.split())) + r"(?=\s|$)"
            parts[i] = re.sub(r"[ \t]*" + pattern, "", parts[i], flags=re.I)
    return "".join(parts)


_PROHIBITION_RE = re.compile(r"(?:^|(?<=[.!?\n]))\s*(?:Do\s+not|Don't|Never|Avoid)\b[^.!?\n]*[.!]", re.I)


# "self-weight is neglected as stated" when the question states no such thing: the assumption is the method's own.
_AS_STATED = re.compile(r"\b((?:neglected|ignored|omitted|negligible|excluded))\s*,?\s+as\s+(?:stated|given|specified)(?:\s+in\s+the\s+(?:question|problem))?\b", re.I)
_ASSUMPTION_WORDS = re.compile(r"neglect|ignor|negligib|omit|exclud|assum|weightless|massless|frictionless|\bideal\b|without", re.I)


# A display formula whose end the model split up or left out: "$$V = 45.7$" and then "$$$" on the next line.
_DISPLAY_OR_CODE = re.compile(
    r"```.*?(?:```|\Z)|`[^`\n]*`|\$\$(?P<body>(?:(?!\n[ \t]*\n)[^$])+)"
    r"(?P<end>\$\$|\$[ \t]*\n?[ \t]*\${1,3}(?=\s|\Z)|\$?(?=[ \t]*(?:\n[ \t]*\n|\Z)))", re.S)


def _close_display_formulas(text: str) -> str:
    def close(m: re.Match[str]) -> str:
        return m.group(0) if m["body"] is None or m["end"] == "$$" else f"$${m['body'].rstrip()}$$"

    return _DISPLAY_OR_CODE.sub(close, text)


def clean_presentation(answer: str, question: str = "") -> str:
    """Remove what needs no rewriting: internal ids in headings and bracketed references, background tags, and the
    question's prohibitions echoed back as sentences."""
    text = _close_display_formulas(_drop_echoed_instructions(answer or "", question))
    text = _ID_HEADING.sub(lambda m: m.group(1), text)
    text = re.sub(r"\s*\[\s*(?:q|req-?)\d+\s*\]", "", text)
    # "The transistor (Q1)" and "the heat rejected (Q2)" are names of the subject, and so is an id the question uses.
    text = re.sub(r"\s*\((?:[Ss]ee\s+(?:[Qq]|[Rr]eq-?)|q|[Rr]eq-?)(\d+)\)",
                  lambda m: m.group(0) if re.search(rf"\bq_?{m.group(1)}\b", question or "") else "", text)

    lines = []
    in_fence = False
    for line in text.split("\n"):
        if line.lstrip().startswith("```"):
            in_fence = not in_fence
        if not in_fence and _BG_TAG.search(line):
            lead = re.match(r"^(\s*(?:[-*]|\d+\.)?\s*)", line).group(1)
            starts_with_tag = bool(_BG_TAG.match(line[len(lead):]))
            line = _BG_TAG.sub("", line)
            if starts_with_tag:  # "established background: the natural ..." -> "The natural ..."
                rest = line[len(lead):]
                line = lead + rest[:1].upper() + rest[1:]
        lines.append(line)
    text = "\n".join(lines)
    if not _ASSUMPTION_WORDS.search(question or ""):
        text = _AS_STATED.sub(lambda m: m.group(1), text)
    text = _tidy_evidence_labels(text)
    text = _drop_stock_headings(text, question)
    return _drop_closing_box(_drop_step_headings(text, question), question)


_PAREN_RE = re.compile(r"\s?\(([^()\n]{0,240})\)")
# "[Getachew et al., 2025 | DOI:10.1109/x] (DOI:10.1109/x; preprint)": the identifier written twice.
_CITED_THEN_ID_RE = re.compile(r"(\[[^\[\]\n]*?\|\s*([^\[\]\n|]+?)\s*\])\s*\(\s*([^();\n]+?)\s*(?:;\s*([^()\n]*?)\s*)?\)")


def _same_id(a: str, b: str) -> bool:
    norm = lambda s: re.sub(r"\s+", "", s).lower().rstrip(".")  # noqa: E731
    return norm(a) == norm(b)


def _tidy_evidence_labels(text: str) -> str:
    """Evidence labels a reader can use: an identifier repeated right after the citation that names it is dropped
    (its level stays), and "unclassified" (no level known) is dropped from a label. Code and math are untouched."""
    def tidy(segment: str) -> str:
        # The tools' spelling of the unit: "138.9 degC", "$T$ in degC".
        segment = re.sub(r"(?<![\w°])deg(?:rees?)?[ _]?(?:C|Celsius)\b", "°C", segment)

        def unlabel(m: re.Match[str]) -> str:
            inner = m.group(1)
            if not re.search(r"\bunclassified\b", inner, re.I):
                return m.group(0)
            parts = [p.strip() for p in re.split(r"[;,]", inner)]
            kept = [p for p in parts if p and p.lower() != "unclassified"]
            return f"{m.group(0)[:1] if m.group(0)[:1].isspace() else ''}({'; '.join(kept)})" if kept else ""

        segment = _PAREN_RE.sub(unlabel, segment)

        def dedupe(m: re.Match[str]) -> str:
            if not _same_id(m.group(2), m.group(3)):
                return m.group(0)
            return m.group(1) + (f" ({m.group(4)})" if m.group(4) else "")

        return _CITED_THEN_ID_RE.sub(dedupe, segment)

    # Outside fenced code, inline code and math.
    parts = re.split(r"(```.*?```|`[^`\n]*`|\$\$.*?\$\$|\$[^$\n]*\$)", text, flags=re.S)
    text = "".join(p if i % 2 else tidy(p) for i, p in enumerate(parts))
    return re.sub(r"(\d)(?:\s|\\[,;: ])*\\(?:text|mathrm)\{\s*deg\s?C\s*\}", r"\1\\,^\\circ\\mathrm{C}", text)


# Headings that name a slot of a report instead of its content, alone on a line or as a run-in label.
_STOCK = r"(?:Executive Summary|Bottom line|Direct answer|Brief analysis)"
_STOCK_LINE = re.compile(rf"^[ \t]*(?:#{{1,6}}[ \t]*)?(?:\*\*|__)?{_STOCK}[ \t]*[:.]?(?:\*\*|__)?[ \t]*[:.]?[ \t]*$", re.I)
_STOCK_LABEL = re.compile(
    rf"^[ \t]*(?:#{{1,6}}[ \t]*)?(?:\*\*|__)?{_STOCK}(?:[ \t]*[:.—–](?:\*\*|__)?|(?:\*\*|__)[ \t]*[:.—–]?)[ \t]*(?=\S)", re.I)


# Headings that name a step of any calculation. A long answer may need them; a short one reads as a filled-in form.
_STEP_HEADING = re.compile(
    r"^[ \t]*(?:#{1,6}[ \t]*)?(?:\*\*|__)?(?:Derivation|Calculation|Solution|Explanation|Answer|Final answer|Result|"
    r"Given|Substituting|Substitution)[ \t]*:?(?:\*\*|__)?[ \t]*:?[ \t]*$", re.I)
_HEADING_MARK = re.compile(r"^[ \t]*(?:#{1,6}[ \t]+\S|(?:\*\*|__)[^*_]+(?:\*\*|__)[ \t]*:?[ \t]*$)")
_SHORT_ANSWER = 1500  # characters

# A last paragraph that only puts the result in a box: "Thus \[ \boxed{...} \]".
_CLOSING_BOX = re.compile(
    r"\n\s*\n(?:(?:Thus|Hence|So|Therefore|Finally)\b[^\n\\$]{0,60}\n?\s*)?(?:\\\[|\$\$)\s*\\boxed\s*\{(?P<box>[^\n]*)\}"
    r"\s*[.,]?\s*(?:\\\]|\$\$)\s*[.]?\s*$")
_BOX_NUMBER = re.compile(r"(?:(?<![\w.)}\]])[-−])?(?<![\d.])\d+(?:\.\d+)?")  # with its sign: -2 is not 2


def _drop_step_headings(text: str, question: str) -> str:
    """A short answer without headings such as "**Derivation**", when it has no other kind of heading."""
    if len(text) > _SHORT_ANSWER or "```" in text:
        return text
    lines = text.split("\n")
    marks = [i for i, line in enumerate(lines) if _STEP_HEADING.match(line) and _HEADING_MARK.match(line)]
    if not marks or any(_HEADING_MARK.match(line) for i, line in enumerate(lines) if i not in marks):
        return text
    if any(re.search(rf"\b{re.escape(re.sub(r'[^A-Za-z ]', '', lines[i]).strip())}\b", question or "", re.I) for i in marks):
        return text  # the question names that part itself
    kept = "\n".join(line for i, line in enumerate(lines) if i not in marks)
    return re.sub(r"\n{3,}", "\n\n", kept).strip("\n")


def _drop_closing_box(text: str, question: str) -> str:
    """The answer without a last line that only repeats, in a box, the value its first paragraph gives. A box with a
    number the opening does not have, or with a formula, is kept."""
    if re.search(r"\bbox", question or "", re.I):
        return text
    m = _CLOSING_BOX.search(text)
    if not m:
        return text
    opening = text[:m.start()].lstrip().split("\n\n", 1)
    if len(opening) < 2:
        return text
    box = m.group("box")
    sides = re.split(r"=|\\approx|\\simeq|≈", box)
    values = [s for s in sides if re.match(r"[\s\\,;:!~]*[-+]?\d", s)]
    # One symbol on the left, then only values: a formula in the box is a result of its own.
    if not values or len(sides) - len(values) > 1:
        return text
    if any(re.search(r"\\(?:frac|sqrt|sin|cos|tan|exp|ln|log|pi|pm)\b|\be\^", v) for v in values):
        return text
    shown = set(_BOX_NUMBER.findall(opening[0]))
    last = _BOX_NUMBER.search(values[-1])
    if last is None or last.group(0) not in shown or r"\times" in values[-1]:
        return text
    return text[:m.start()].rstrip()


def _drop_stock_headings(text: str, question: str) -> str:
    """The answer without report-template headings: "### Executive Summary" goes, the text below it stays. A heading the
    question itself names is kept, and code is untouched."""
    if re.search(_STOCK, question or "", re.I):
        return text
    parts = re.split(r"(```.*?```)", text, flags=re.S)
    for i in range(0, len(parts), 2):
        lines: list[str] = []
        dropped = False  # the previous line was a dropped heading: one blank line is left in its place
        for line in parts[i].split("\n"):
            if _STOCK_LINE.match(line):
                dropped = True
                continue
            if dropped and not line.strip() and (not lines or not lines[-1].strip()):
                continue
            dropped = False
            label = _STOCK_LABEL.match(line)
            if label:
                rest = line[label.end():]
                # "the system is ..." starts a sentence now; "x = 2" and "$x$" keep their letters.
                line = rest[:1].upper() + rest[1:] if re.match(r"[a-z]{2,} [a-z]", rest) else rest
            lines.append(line)
        parts[i] = "\n".join(lines)
    cleaned = "".join(parts)
    return cleaned if cleaned == text else cleaned.lstrip("\n")


__all__ = ["Issue", "clean_presentation", "outline_issues", "presentation_issues"]
