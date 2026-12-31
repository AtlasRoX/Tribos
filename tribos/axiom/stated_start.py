"""Where a run starts, written as a point: "from (1, 1, 1)", "starting at (x, y, z) = (1, 1, 1)", "from x = 0.994, y = 0",
"released from rest". The conditions "x(0) = 1" themselves are read by tribos.axiom.problem."""

from __future__ import annotations

import re

_NUMBER = r"[-+−]?\s*(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+−]?\d+)?(?:\s*/\s*\d+(?:\.\d+)?)?"
_NAME = r"[A-Za-z][A-Za-z0-9_]{0,7}"
_REST = r"(?:\b(?:is\s+)?(?:released|dropped|let\s+go|set\s+free|initially|starts?|starting|begins?|beginning)\s+)(?:from|at)\s+rest\b|\bfrom\s+rest\b"
_START = (
    rf"(?:(?:{_REST})\s*,?\s*(?:and\s+)?(?:at|from|with|in)\b|"
    r"\b(?:from|start(?:s|ing|ed)?(?:\s+(?:at|from|with|in|point))?|initial(?:ly)?(?:\s+(?:states?|conditions?|values?|points?|positions?|data|at))?))"
    r"(?:\s+(?:is|are|at|of|from|the\s+(?:initial\s+|starting\s+)?(?:point|state|position|conditions?|values?)))*\s*[:=]?\s*"
)
_POINT = re.compile(
    rf"(?i){_START}(?:\(\s*(?P<names>{_NAME}'*(?:\(0\))?(?:\s*,\s*{_NAME}'*(?:\(0\))?)+)\s*\)\s*=\s*)?"
    rf"(?P<open>[(\[])\s*(?P<values>{_NUMBER}(?:\s*,\s*{_NUMBER})+)\s*[)\]]")
_VALUES = re.compile(rf"(?i){_START}(?P<list>{_NAME}'*\s*=\s*{_NUMBER}.*)")
_ONE_VALUE = re.compile(rf"(?:\s*,\s*(?:and\s+)?|\s+and\s+|\s*)(?P<name>{_NAME}'*)\s*=\s*(?P<value>{_NUMBER})(?![\w^*(]|\s*[*^(])")
_AT_REST = re.compile(rf"(?i){_REST}")


def _plain(number: str) -> str:
    return re.sub(r"\s+", "", number).replace("−", "-")


def unknowns(text: str) -> dict[str, int]:
    """{name: order} of what the text differentiates with respect to time, in the order in which the equations stand."""
    found: dict[str, int] = {}
    for m in re.finditer(r"(?<![A-Za-z_])([A-Za-z][A-Za-z0-9_]*)('+)|\bd\s*\^?\s*(\d)?\s*([A-Za-z]\w*)\s*/\s*dt\b", text or ""):
        name, order = m[1] or m[4], len(m[2]) if m[2] else int(m[3] or 1)
        found[name] = max(order, found.get(name, 0))
    return found


def stated_start(text: str, orders: dict[str, int] | None = None) -> tuple[dict[str, str], list[str]]:
    """({"x(0)": "1", "x'(0)": "0"}, the phrases that say so). The values of a point belong to the unknowns in the order of their
    equations: positions first and then their rates. A point with another number of values is not read."""
    orders = orders or unknowns(text)
    if not orders:
        return {}, []
    places = [f"{name}{chr(39) * k}" for k in range(max(orders.values())) for name, order in orders.items() if k < order]
    given: dict[str, str] = {}
    said: list[str] = []
    m = _POINT.search(text or "")
    if m:
        values = [_plain(v) for v in m["values"].split(",")]
        names = [re.sub(r"\(0\)|\s", "", n) for n in m["names"].split(",")] if m["names"] else None
        if names is None and len(values) in (len(places), len(orders)):
            names = places[:len(values)]
        elif names is None and len(places) == 1 and len(values) == 2 and float(values[0].split("/")[0]) == 0:
            names, values = places, values[1:]  # "from the point (0, 1)": x = 0 and the value there
        if names is not None and len(names) == len(values) and set(names) <= set(places):
            given, said = dict(zip(names, values, strict=True)), [m[0]]
    if not given:
        for m in _VALUES.finditer(text or ""):
            at, pairs = 0, {}
            while one := _ONE_VALUE.match(m["list"], at):
                pairs[one["name"]] = _plain(one["value"])
                at = one.end()
            if pairs and set(pairs) <= set(places):
                given, said = pairs, [m[0][: m.start("list") - m.start() + at]]
                break
    if (rest := _AT_REST.search(text or "")) and any(place.endswith("'") for place in places):
        if not any(rest[0] in phrase for phrase in said):
            said.append(rest[0])
        for place in places:
            if place.endswith("'"):
                given.setdefault(place, "0")
    return {f"{place}(0)": value for place, value in given.items()}, said
