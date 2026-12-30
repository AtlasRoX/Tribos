"""The user's own task list, so the answer is organised by the user's numbering rather than by internal sub-questions.

"Tasks: 1. Derive x(t). 2. Separate transient and steady-state parts. ..." yields
[("1", "Derive x(t)."), ("2", "Separate transient and steady-state parts."), ...]. Lettered lists ("a)", "(b)") and
roman numerals ("i.", "(ii)") are read the same way, and so are "Part (a):" and "A) Find ...". The options of a
multiple-choice question are no tasks. A question without an explicit list yields [].

A list may hold another one. Parts that only group others give the parts below them, with both labels: "1. (a) ... (b) ...
2. (a) ..." yields 1a, 1b, 2a, each with the text that describes its case. A list of given data before the tasks is not
one of tasks. A list inside one task ("(b) Find the deflection for (i) steel and (ii) aluminium") stays in
the text of that task.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from ..agents.question_text import _STEM_ASKS_RE, ASK_VERB, asks, has_answer_options

_ITEM = re.compile(
    r"(?:^|(?<=\s)|(?<=[.)])(?=\())(?:(?i:part|task|question|problem|q)\s*\(?(?P<w>\d{1,2}|(?<=[\s(])[a-zA-Z])\)?\s*[:.]|"
    r"\(\s*(?P<p>\d{1,2}|[a-z]|i{1,3}|iv|vi{0,3}|ix|xi{0,2})\s*\):?|(?P<n>\d{1,2})[.)]|(?P<l>[a-z])\)|"
    r"(?P<r>i{1,3}|iv|vi{0,3}|ix|xi{0,2})[.)]|\(?(?P<u>[A-Z])\))(?:\s+(?=\S)|(?=\([a-z]))|"
    r"^[ \t]*(?P<d>[a-zA-Z])\.\s+(?=\S)|"
    r"^[ \t]*(?i:question|problem)\s+(?P<h>\d{1,2})[ \t]*(?=\n|\([a-z]\))\s*",
    re.M,
)
_ASKS = re.compile(rf"(?:{ASK_VERB}|what|how|why|when|where|which)\b", re.I)
# "Find", "For the beam find", "Determine the following:": the text before a list whose items are the tasks.
_ONLY_ASKS = re.compile(rf"(?:.*[.;:?!,]\s+|for\b.*\s)?(?:then|also|and|now)?\s*{ASK_VERB}\s*(?:(?:for\s+(?:it|this\s+case)|the\s+following)\s*)?:?\s*$",
                        re.I | re.S)
# "Fig. 2 (a)", "Eq. (1)": a reference, not an item of a list.
_REFERENCE = re.compile(r"\b(?:(?:figs?\.|Figures?|Tables?)[ ]?|(?i:fig(?:ure)?s?|tables?|eqs?|equations?|sections?|chapters?|refs?)"
                        r"\.?[ ]?\(?\d+\)?[ ]?)\Z")
_NUMBER_REFERENCE = re.compile(r"\b(?:fig(?:ure)?s?|tables?|eqs?|equations?|sections?|chapters?|refs?|references?)\.?[ ]?\Z", re.I)
_ROMAN = {"i": 1, "ii": 2, "iii": 3, "iv": 4, "v": 5, "vi": 6, "vii": 7, "viii": 8, "ix": 9, "x": 10, "xi": 11, "xii": 12}
MAX_DEPTH = 3


@dataclass
class _Item:
    label: str
    start: int  # of the mark
    body: int  # of the text after it
    end: int = 0
    sub: _List | None = None


@dataclass
class _List:
    scheme: str
    style: str  # how the marks are written: a list inside another one may use the same numbers in another form
    last: int
    items: list[_Item]


def _readings(label: str) -> list[tuple[str, int]]:
    """(scheme, position) of a list label: ("n", 3) for "3", ("a", 2) for "b", ("r", 4) for "iv". "i", "v" and "x" are
    letters as well as numerals."""
    if label.isdigit():
        return [("n", int(label))]
    low = label.lower()
    letter = [("a", ord(low) - ord("a") + 1)] if len(low) == 1 else []
    return ([("r", _ROMAN[low])] if low in _ROMAN and label == low else []) + letter


def _mark(m: re.Match[str]) -> str:
    return next(value for value in m.groupdict().values() if value)


def _parse(text: str) -> list[_List]:
    """The lists of the text, each with the lists inside its items. An item that continues an outer list closes the
    inner ones; a first item ("a", "1", "i") of another kind opens a list inside the last item."""
    found: list[_List] = []
    open_lists: list[_List] = []
    matches = [m for m in _ITEM.finditer(text) if not (
        _NUMBER_REFERENCE if m.group("n") or (m.group("p") or "").isdigit() else _REFERENCE).search(text[max(0, m.start() - 30):m.start()])]
    # "(iv) Find v. (v) Find w.": the first "v." is the end of a task.
    matches = [m for m, after in zip(matches, [*matches[1:], None], strict=False)
               if not after or after.start() > m.end() or _mark(after) != _mark(m)]
    for k, m in enumerate(matches):
        style, label = next((name, value) for name, value in m.groupdict().items() if value)
        if style == "u" and not _ASKS.match(text, m.end()):
            continue  # "(A)" also names a block, a point or a unit
        if style in "nr" or (style in "wd" and label.isupper()):
            style += text[m.end(style):m.end(style) + 1] if style in "nr" else "u"
        before = text[:m.start()].rstrip(" \t")
        at_line_start = not before or before.endswith("\n")
        readings = _readings(label)
        if len(readings) == 2 and label == "i":
            # "(h) ... (i) ...": a letter, unless "(ii)" comes next.
            following = _mark(matches[k + 1]) if k + 1 < len(matches) else ""
            if any(o.scheme == "a" and o.last == 8 for o in open_lists) and following != "ii":
                readings.reverse()
        item = _Item(label, m.start(), m.end())
        # "... if the ratio is 2. (c) ...": the end of a sentence, not the second part.
        loose = style == "n." and before[-1:].isalnum() and not _ASKS.match(text, m.end())
        home = None
        for scheme, pos in readings:
            candidates = [o for o in reversed(open_lists) if o.scheme == scheme and (
                pos == o.last + 1
                # A numbered item on its own line may also skip numbers ("1. 2. 6. 7." when the researcher kept only some
                # of a longer list).
                or (scheme == "n" and pos > o.last and at_line_start))]
            if loose and candidates and candidates[0] is not open_lists[-1]:
                candidates = []
            home = next((o for o in candidates if o.style == style), candidates[0] if candidates else None)
            if home is not None:
                home.last = pos
                break
        if home is not None:
            del open_lists[open_lists.index(home) + 1:]
            home.items.append(item)
            continue
        opened = next((s for s, pos in readings if pos == 1), None)
        if opened is None:
            continue
        if any(o.scheme == opened and o.style == style for o in open_lists):
            if len(open_lists) > 1 or len(open_lists[0].items) > 1:
                continue  # the list starts again without a heading that would tell the two apart
            if k + 1 < len(matches) and matches[k + 1].start() == m.end():
                continue  # "1. Find the stress in rod 1. 2. Find ...": the end of the first task
            open_lists.clear()  # a single "1." before it was no list
        new = _List(opened, style, 1, [item])
        if not open_lists:
            found.append(new)
        elif len(open_lists) < MAX_DEPTH:
            open_lists[-1].items[-1].sub = new
        else:
            continue
        open_lists.append(new)
    return found


def _set_ends(items: list[_Item], end: int) -> None:
    for item, following in zip(items, [*items[1:], None], strict=True):
        item.end = following.start if following else end
        if item.sub:
            _set_ends(item.sub.items, item.end)


def _body(text: str) -> str:
    text = " ".join(text.split()).strip()
    return re.sub(r"(?:[\s,;]+(?:and|then|also|or))+[\s,;.]*$|[\s,;]+$", "", text, flags=re.I).strip()


def _tasks(text: str, items: list[_Item], with_case: bool, prefix: str = "", case: str = "") -> list[tuple[str, str]]:
    out: list[tuple[str, str]] = []
    for item in items:
        inner = item.sub.items if item.sub and len(item.sub.items) >= 2 else []
        if inner:
            lead = _body(text[item.body:inner[0].start])
            if not lead or _ONLY_ASKS.match(lead) or any(_ASKS.match(text, i.body) for i in inner):
                if lead and with_case:
                    lead += ": " if lead[-1].isalnum() and _ASKS.match(text, inner[0].body) else " "
                out += _tasks(text, inner, with_case, prefix + item.label, case + lead if with_case else "")
                continue
        if body := _body(text[item.body:item.end]):
            out.append((prefix + item.label, case + body))
    return out


def _after_given(text: str, items: list[_Item]) -> list[_Item]:
    """The tasks that follow a list of given data: "(i) flow 20 L/s, (ii) head 30 m. (a) Find ... (b) Find ..." has the
    tasks a and b. `items` when it asks for something itself."""
    last = items[-1]
    if not last.sub or len(last.sub.items) < 2 or any(i.sub for i in items[:-1]) or _STEM_ASKS_RE.search(text[:items[0].start]):
        return items
    inner = last.sub.items
    gap = text[last.body:inner[0].start]
    data = _last_text(gap)
    if any("?" in s or asks(s) for s in (*(text[i.body:after.start] for i, after in zip(items, items[1:], strict=False)), data)):
        return items
    return inner if all(_ASKS.match(text, i.body) for i in inner) or _ONLY_ASKS.match(gap[len(data):]) else items


def task_outline(question: str, limit: int = 20, with_case: bool = True) -> list[tuple[str, str]]:
    """The first explicit list of at least two consecutive items (1, 2, 3 ... / a, b, c ... / i, ii, iii ...).
    `with_case`: a task in a group starts with the text of the group: "A copper beam of 2 m. Find the largest moment."."""
    text = question or ""
    if has_answer_options(text):
        return []
    for found in _parse(text):
        items = found.items
        while len(items) == 1 and items[0].sub:
            items = items[0].sub.items  # one part only: its own parts are the list
        if len(items) >= 2:
            items = _after_given(text, items)
            last = items[-1]
            while last.sub:
                inner = last.sub.items
                gap = text[last.body:inner[0].start]
                if gap[len(_last_text(gap)):].strip() and not any(_ASKS.match(text, i.body) for i in inner):
                    last.sub = None  # a list after the tasks ("The data: (i) ..."), not a part of the last one
                else:
                    last = inner[-1]
            _set_ends(items, last.body + len(_last_text(text[last.body:])))
            return _tasks(text, items, with_case)[:limit]
    return []


def _last_text(text: str) -> str:
    # The last item ends at a blank line or at a following non-item paragraph ("Requirements: ...").
    text = re.split(r"\n\s*\n|\n(?=[A-Z][A-Za-z ]{2,30}:)", text, maxsplit=1)[0]
    # So do the data on a line of their own ("D = 0.1 m, V = 2 m/s").
    return re.split(r"\n(?=\s*[A-Za-z\u0370-\u03FF]\w{0,5}\s*=)", text, maxsplit=1)[0]


def outline_text(items: list[tuple[str, str]]) -> str:
    return "\n".join(f"{label}. {body}" for label, body in items)


__all__ = ["outline_text", "task_outline"]
