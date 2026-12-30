"""
Commands of LaTeX packages written with plain LaTeX: siunitx (\\SI, \\qty, \\si, \\num, \\ang), mhchem (\\ce, \\pu),
\\abs, \\norm, \\bra, \\ket and the short names the web app gives to KaTeX (KATEX_MACROS in markdownNormalize.ts).

None of the exporters knows these packages, so `expand` runs once, before any of them (math_text.normalize_math).
"""

from __future__ import annotations

import re
from collections.abc import Callable

# ------------------------------------------------------------------------------------------------ units (siunitx)
_PREFIXES = dict(pair.split(":") for pair in """
yocto:y zepto:z atto:a femto:f pico:p nano:n micro:\\mu milli:m centi:c deci:d deca:da deka:da hecto:h kilo:k mega:M
giga:G tera:T peta:P exa:E zetta:Z yotta:Y kibi:Ki mebi:Mi gibi:Gi tebi:Ti
""".split())
_UNITS = dict(pair.split(":") for pair in """
metre:m meter:m second:s kilogram:kg gram:g ampere:A kelvin:K mole:mol candela:cd newton:N joule:J watt:W pascal:Pa
hertz:Hz volt:V coulomb:C farad:F henry:H tesla:T weber:Wb siemens:S lumen:lm lux:lx becquerel:Bq gray:Gy sievert:Sv
katal:kat radian:rad steradian:sr litre:L liter:L hour:h minute:min day:d tonne:t hectare:ha electronvolt:eV dalton:Da
astronomicalunit:au decibel:dB bel:B neper:Np ohm:\\Omega angstrom:Å bar:bar atmosphere:atm mmHg:mmHg knot:kn barn:b
km:km cm:cm mm:mm um:\\mu{}m nm:nm pm:pm kg:kg mg:mg ug:\\mu{}g ms:ms us:\\mu{}s ns:ns mA:mA kV:kV mV:mV kW:kW MW:MW mW:mW
kPa:kPa MPa:MPa GPa:GPa kHz:kHz MHz:MHz GHz:GHz kN:kN kJ:kJ MJ:MJ kWh:kWh eV:eV keV:keV MeV:MeV GeV:GeV mol:mol
m:m s:s g:g A:A K:K N:N J:J W:W Pa:Pa Hz:Hz V:V C:C F:F T:T L:L rad:rad rpm:rpm Omega:\\Omega
degree:^{\\circ} arcminute:' arcsecond:'' degreeCelsius:{}^{\\circ}C celsius:{}^{\\circ}C percent:\\%
""".split())
# Outside \SI only names that mean nothing else in LaTeX are read as units: \bar is an accent, \pm a sign.
_LOOSE = "|".join(sorted({"metre", "meter", "second", "kilogram", "gram", "ampere", "kelvin", "newton", "joule", "watt", "pascal",
                          "hertz", "volt", "coulomb", "farad", "tesla", "radian", "litre", "liter", *_PREFIXES} - {"micro"},
                         key=len, reverse=True))
_LOOSE_UNIT = re.compile(rf"\\(?:{_LOOSE}|micro(?=\s*\\(?:{_LOOSE})(?![A-Za-z])))(?![A-Za-z])"
                         rf"(?:\s*\\(?:{_LOOSE}|ohm|per|squared|cubed|square|cubic|micro)(?![A-Za-z]))*")
_POWERS = {"per", "squared", "cubed", "square", "cubic", "tothe", "raiseto"}
_UNIT_TOKEN = re.compile(r"\\([A-Za-z]+)|\\(.)|(\^\s*(?:\{[^{}]*\}|[+-]?\d+|.))|([A-Za-zµμΩ°ÅΩ]+)|(.)", re.S)
_END = r"(?![A-Za-z])(?:\s|~|\.|\\[,;: ])*"
_ONE = (rf"(?:(?:\\(?:square|cubic|{'|'.join(_PREFIXES)})|\\raiseto\s*\{{[^{{}}]*\}}){_END})*\\(?:{'|'.join(_UNITS)}){_END}"
        rf"(?:(?:\\(?:squared|cubed)|\\tothe\s*\{{SIGN[^{{}}]*\}}|\^\s*(?:\{{SIGN[^{{}}]*\}}|SIGN[+-]?\d+)){_END})*")
# Names of units only, with \per before each one from the first divided unit on: only then is it sure what is divided.
_SURE = re.compile(rf"\s*(?:{_ONE.replace('SIGN', '')})*(?:\\per{_END}{_ONE.replace('SIGN', '(?!-)')})*")


def _unit(text: str) -> str:
    """\\kilo\\gram\\per\\metre\\cubed, or "kg/m^3", as upright letters. A unit of names is set as siunitx does; any other form
    (a bracket, a slash, \\cdot, \\frac, an unknown name) keeps its order and its signs, so that it never becomes another unit."""
    text = re.sub(rf"\\degree\s*(?:C(?![A-Za-z])|\\[cC]elsius{_END})", r"\\degreeCelsius ", text.strip())
    names = {m.group(1) for m in _UNIT_TOKEN.finditer(text)} - {"Omega"}
    if names.isdisjoint(_UNITS.keys() | _PREFIXES.keys() | _POWERS):
        text = re.sub(r"\^([+-]\d+|\d{2,})", r"^{\1}", text)
        plain = re.sub(r"\s*[.~]\s*|(?<=[\w}])(?<!\\mu)\s+(?=[\w\\])", r"\\,", text).replace("µ", r"\mu ").replace("°", r"{}^{\circ}")
        written = re.sub(r"(?<!\\)%", r"\\%", plain)
    else:
        named = re.sub(r"^(?:1\s*\\per(?![A-Za-z])|1?\s*/)", r"\\per", text)  # "1/\\second"
        written = _named_unit(named) if _SURE.fullmatch(named) else _unit_in_order(text)
    return rf"\mathrm{{{written}}}" if written else ""


def _named_unit(text: str) -> str:
    over: list[str] = []
    under: list[str] = []
    separator = r"\,"
    for i, part in enumerate(re.split(r"\\per(?![A-Za-z])", text)):
        for one in re.finditer(_ONE.replace("SIGN", ""), part):
            (under if i else over).append(_unit_in_order(one.group(0)))
    if not over:
        under = [f"{{{unit}}}" if unit == _UNITS["degree"] else unit for unit in under]
        return separator.join(re.sub(r"(?:\^\{([^{}]*)\})?$", lambda m: f"^{{-{m.group(1) or 1}}}", unit, count=1) for unit in under)
    return separator.join(over) + (f"/({separator.join(under)})" if len(under) > 1 else f"/{under[0]}" if under else "")


def _unit_in_order(text: str) -> str:
    out = prefix = power = ""
    joined = False  # a unit ends here: the next one needs a space
    tokens = list(_UNIT_TOKEN.finditer(text))
    i = 0
    while i < len(tokens):
        name, escaped, exponent, letters, char = tokens[i].groups()
        i += 1
        if name in ("mu", "micro") or name in _PREFIXES:
            prefix += _PREFIXES["micro" if name == "mu" else name]
            continue
        if name in ("square", "cubic"):
            power = "^{2}" if name == "square" else "^{3}"
            continue
        if name in ("tothe", "raiseto") and (group := _group(text, tokens[i - 1].end())):
            while i < len(tokens) and tokens[i].start() < group[1]:
                i += 1
            if name == "raiseto":
                power = f"^{{{group[0]}}}"
                continue
            exponent = "^" + group[0]
        if (char or "").isspace():
            continue
        if name in _UNITS or letters or escaped == "%" or char == "%":
            symbol = _UNITS[name] if name in _UNITS else (letters or r"\%").replace("µ", r"\mu ").replace("°", r"{}^{\circ}")
            if symbol == _UNITS["ohm"] and i > 1 and tokens[i - 2].group(4):  # "k\\ohm"
                joined = False
            out += (r"\," if joined else "") + prefix + (" " if prefix.startswith("\\") else "") + symbol + power
            prefix, power, joined = "", "", symbol != _UNITS["degree"]
            continue
        out, prefix = out + (r"\," if joined and prefix else "") + prefix, ""
        if name in ("squared", "cubed") or exponent:
            out += {"squared": "^{2}", "cubed": "^{3}"}.get(name or "") or f"^{{{exponent.strip('^{} ')}}}"
            joined = True
        elif name in ("text", "textrm", "mathrm", "mbox") and (group := _group(text, tokens[i - 1].end())):
            while i < len(tokens) and tokens[i].start() < group[1]:
                i += 1
            out, joined = out + (r"\," if joined else "") + rf"\{name}{{{group[0]}}}{power}", True
            power = ""
        elif name == "per":
            out, joined = out + "/", False
        elif escaped or char in ("~", "."):
            out, joined = out + (rf"\{escaped}" if escaped and escaped not in ",;: " else r"\,"), False
        else:
            out, joined = out + (rf"\{name} " if name else char), char is not None and char in ")]}"
            if name and name not in ("left", "right", "cdot", "times"):
                out, power = out + power, ""
    out = re.sub(r"(?:\\,)+(?=\\,|[/)]|$)|(?<=[A-Za-z]) (?=[/{(\[|)])", "", out + prefix)
    return out.strip()


_NUMBER = re.compile(r"([+-]?[\d., ]*\d\.?)?(\(\d+\))?\s*(?:(?:\+-|\\pm|±)\s*([\d.,]+))?\s*(?:[eEdD]([+-]?\d+))?")


def _number(text: str) -> str:
    """1.5e-3, 5 +- 0.1, 2 x 3 as LaTeX; what is no such number stays as it is written."""
    text = text.strip().replace("−", "-")
    if re.search(r"[\d.]\s*x\s*[\d.]", text):
        return r" \times ".join(_number(part) for part in text.split("x"))
    m = _NUMBER.fullmatch(text)
    if not m or not text:
        return expand(text)
    value, digits, error, power = m.groups()
    out = (value or "").replace(" ", "") + (digits or "") + (rf" \pm {error}" if error else "")
    if power:
        out = (f"({out})" if error else out) + (r" \times " if out else "") + f"10^{{{int(power)}}}"
    return out


def _quantity(number: str, unit: str) -> str:
    value, unit = _number(number), _unit(unit)
    if not value or not unit:
        return value or unit
    if r"\pm" in value and not value.startswith("("):
        value = f"({value})"
    return value + ("" if unit.startswith((r"\mathrm{^", r"\mathrm{'")) else r"\,") + unit


def _angle(text: str) -> str:
    return "".join(_number(part) + mark for part, mark in zip(text.split(";"), (r"^{\circ}", "'", "''"), strict=False) if part.strip())


# ------------------------------------------------------------------------------------------------ formulas (mhchem)
_ARROWS = {"->": "right", "<-": "left", "<->": "leftright", "<-->": "leftright", "<=>": "", "<=>>": "", "<<=>": ""}
_CHEM_TOKEN = re.compile(
    r"\s*(?P<arrow><-->|<->|<=>>|<<=>|<=>|->|<-)(?:\[(?P<above>[^\]]*)\])?(?:\[(?P<below>[^\]]*)\])?\s*"
    r"|(?P<plus>\s+\+\s+)|\s+(?P<gas>[v^])(?=\s|$)|(?P<space>\s+)|\$(?P<math>[^$]*)\$"
    r"|(?P<command>\\[A-Za-z]+\s*|\\.)|(?P<bond>[*.#=](?=[\w(\[^\\]))|(?P<script>[_^])|(?P<number>\d+(?:[./]\d+)?)|(?P<other>.)", re.S)


def _chem(text: str) -> str:
    """\\ce{2H2 + O2 -> 2H2O}: digits after a letter or a bracket are subscripts, those before a formula its amount."""
    text, out, at = text.strip(), "", 0
    start = True  # nothing of the current formula has been read yet

    def upright(tex: str) -> str:
        return rf"\mathrm{{{tex}}}"

    while at < len(text):
        m = _CHEM_TOKEN.match(text, at)
        kind, at = m.lastgroup, m.end()
        if m["arrow"]:
            side = _ARROWS[m["arrow"]]
            above, below = (_chem(m[k]) if m[k] and m[k].strip() else "" for k in ("above", "below"))
            name = f"{side}arrow" if side else "rightleftharpoons"
            out += (rf" \x{name}" + (f"[{{{below}}}]" if below else "") + f"{{{above}}} ") if above or below else rf" \{name} "
            start = True
        elif kind == "plus":
            out, start = out + " + ", True
        elif kind == "gas":
            out += r"\downarrow " if m["gas"] == "v" else r"\uparrow "
        elif kind == "space":
            out, start = out + r"\,", True
        elif kind == "math":
            out, start = out + f"{{{m['math']}}}", False
        elif kind == "command":
            out, start = out + upright(m["command"].strip()), False
        elif kind == "bond":
            out += {"*": r" \cdot ", ".": r" \cdot ", "#": r" \equiv ", "=": "="}[m["bond"]]
            start = m["bond"] in "*."
        elif kind == "script":
            group = _group(text, at) if text[at:at + 1] == "{" else None
            if group:
                script, at = group
            else:
                mark = re.compile(r"\d*[+-]|\d+|[A-Za-z]|.|").match(text, at)
                script, at = mark.group(0), mark.end()
            out += ("{}" if start and not out.endswith("}") else "") + f"{m['script']}{{{upright(script) if script.isalpha() else script}}}"
        elif kind == "number" and not start:
            digits = re.match(r"\d+", m["number"]).group(0)  # "CuSO4.5H2O": the dot ends the formula
            out, at = out + f"_{{{digits}}}", m.end() - len(m["number"]) + len(digits)
        elif kind == "number":
            top, _, bottom = m["number"].partition("/")
            out += (rf"\frac{{{top}}}{{{bottom}}}" if bottom else top) + r"\,"
            at += len(text[at:]) - len(text[at:].lstrip())
        else:
            char = m["other"]
            if char in "+-" and not start:  # a charge at the end of a formula, else a bond ("C-C")
                bond = re.match(r"[A-Za-z(\[\\]", text[at:]) and not re.match(r"\((?:aq|s|l|g)\)", text[at:])
                out += r"\text{–}" if bond and char == "-" else f"^{{{char}}}"
                continue
            if start and re.match(r"[a-z]\s+[A-Z]", text[at - 1:]):  # "n H2O": an amount
                out, at = out + char + r"\,", at + len(text[at:]) - len(text[at:].lstrip())
                continue
            out += upright(char) if char.isalpha() else char
            start = False
    # One group of upright letters per formula, so that nothing is set between its parts.
    part = r"(?:\\mathrm\{[A-Za-z]+\}|[()\[\]])(?:[_^]\{[^{}\\]*\})*"
    return re.sub(rf"(?:{part})+", lambda m: upright(re.sub(r"\\mathrm\{([A-Za-z]+)\}", r"\1", m.group(0)))
                  if "mathrm" in m.group(0) else m.group(0), out).strip()


def _physical(text: str) -> str:
    """\\pu{5 kJ/mol} of mhchem."""
    m = re.match(r"\s*([+-]?[\d.,]+(?:[eE][+-]?\d+)?)?\s*(.*)$", text, re.S)
    unit = re.sub(r"(?<=[A-Za-z])([+-]?\d+)", r"^{\1}", m.group(2).replace("//", "/"))  # "kJ mol-1", "m3"
    return _quantity(m.group(1) or "", unit)


# --------------------------------------------------------------------------------------------------- the commands
_TALL = re.compile(r"\\(?:[dtc]?frac|sum|prod|o?i{1,3}nt|begin|binom|sqrt)(?![A-Za-z])")


def _between(bar: str) -> Callable[..., str]:
    def write(inner: str) -> str:
        tex = expand(inner)
        return rf"\left{bar} {tex}\right{bar} " if _TALL.search(tex) else rf"{bar} {tex}{bar} "

    return write


def _bars(inner: str) -> str:
    return re.sub(r"(?<!\\)\|", r"\\vert ", expand(inner))


def _listed(join: str, last: str) -> Callable[..., str]:
    def write(text: str, unit: str = "") -> str:
        parts = [_quantity(p, unit) for p in text.split(";")]
        return join.join(parts[:-1]) + (last if len(parts) > 1 else "") + parts[-1]

    return write


# name: (number of arguments in braces, what writes them)
_COMMANDS: dict[str, tuple[int, Callable[..., str]]] = {
    "SI": (2, _quantity), "qty": (2, _quantity), "si": (1, _unit), "unit": (1, _unit), "num": (1, _number), "ang": (1, _angle),
    "SIrange": (3, lambda a, b, u: rf"{_quantity(a, u)}\text{{ to }}{_quantity(b, u)}"),
    "numrange": (2, lambda a, b: rf"{_number(a)}\text{{ to }}{_number(b)}"),
    "SIlist": (2, _listed(", ", r"\text{ and }")), "numlist": (1, _listed(", ", r"\text{ and }")),
    "ce": (1, _chem), "pu": (1, _physical),
    "abs": (1, _between(r"\vert")), "norm": (1, _between(r"\Vert")),
    "bra": (1, lambda a: rf"\langle {_bars(a)}\vert "), "ket": (1, lambda a: rf"\vert {_bars(a)}\rangle "),
    "braket": (1, lambda a: rf"\langle {_bars(a)}\rangle "),
}
_COMMANDS.update({"qtyrange": _COMMANDS["SIrange"], "qtylist": _COMMANDS["SIlist"], "Bra": _COMMANDS["bra"], "Ket": _COMMANDS["ket"],
                  "Braket": _COMMANDS["braket"]})
_SHORT = {"degree": r"^{\circ}", "celsius": r"\mathrm{{}^{\circ}C}", "degreeCelsius": r"\mathrm{{}^{\circ}C}", "ohm": r"\Omega ",
          "micro": r"\mu ", "dd": r"\mathrm{d}", "argmax": r"\operatorname{arg\,max}", "argmin": r"\operatorname{arg\,min}",
          "sgn": r"\operatorname{sgn}", "Tr": r"\operatorname{Tr}", "Q": r"\mathbb{Q}", "textdegree": r"{}^{\circ}"}
_COMMAND = re.compile(rf"{_LOOSE_UNIT.pattern}|\\({'|'.join(sorted([*_COMMANDS, *_SHORT], key=len, reverse=True))})(?![A-Za-z])\*?")
# These are commands of text too: "a mass of \SI{5}{\kilo\gram}" stands in no formula.
_IN_TEXT = re.compile(r"(?<!\\)\\(?:SI|si|qty|unit|num|ang|SIrange|qtyrange|numrange|SIlist|qtylist|numlist|ce|pu)\s*(?=[\[{])")


def _group(tex: str, at: int) -> tuple[str, int] | None:
    """The braces that open at `at` (after spaces) without them, and where they end; None when there are none."""
    while tex[at:at + 1].isspace():
        at += 1
    if tex[at:at + 1] != "{":
        return None
    depth = 0
    for m in re.compile(r"\\.|[{}]", re.S).finditer(tex, at):
        depth += {"{": 1, "}": -1}.get(m.group(0), 0)
        if depth == 0:
            return tex[at + 1:m.start()], m.end()
    return None


def _command(name: str, tex: str, at: int) -> tuple[str, int] | None:
    """The command that ends at `at`, written with plain LaTeX, and where its arguments end; None when they are missing."""
    count, write = _COMMANDS[name]
    arguments = []
    while len(arguments) < count:
        if option := re.compile(r"\s*\[[^\]]*\]").match(tex, at):  # options of siunitx
            at = option.end()
        group = _group(tex, at)
        if group is None:
            break
        arguments.append(group[0])
        at = group[1]
    if len(arguments) == count:
        return write(*arguments), at
    if name == "qty" and arguments:  # \qty{...} and \qty(...) of the physics package are brackets
        return rf"\left\{{{expand(arguments[0])}\right\}}", at
    if name == "qty":
        return "", at
    if name in ("abs", "norm", "bra", "ket") and not arguments and (one := re.compile(r"\s*(\\[A-Za-z]+|[^\s{}\\])").match(tex, at)):
        return write(one.group(1)), one.end()
    return None


def expand(tex: str) -> str:
    """The formula with every command of these packages written with plain LaTeX; nothing else is changed."""
    out, end = [], 0
    while m := _COMMAND.search(tex, end):
        name, start = m.group(1), m.start()
        if len(re.search(r"\\*$", tex[:start]).group(0)) % 2:  # the second backslash of a row break
            out.append(tex[end:start + 1])
            end = start + 1
            continue
        written: tuple[str, int] | None = None
        if name is None:
            written = _unit(m.group(0)), m.end()
        elif name in _SHORT:
            written = _SHORT[name], m.end()
            if name == "degree" and tex[:start].rstrip().endswith("^"):  # "90^\\degree"
                written = r"{\circ}", m.end()
        else:
            written = _command(name, tex, m.end())
        out.append(tex[end:start] + (written[0] if written else m.group(0)))
        end = written[1] if written else m.end()
    return "".join([*out, tex[end:]])


def formulas_in_text(text: str) -> str:
    """Running text with its \\SI{..}{..} and \\ce{..} as formulas between dollar signs."""
    out, end = [], 0
    for m in _IN_TEXT.finditer(text):
        if m.start() < end:
            continue
        written = _command(m.group(0).strip()[1:], text, m.end())
        if written and written[0].strip():
            out += [text[end:m.start()], f"${written[0].strip()}$"]
            end = written[1]
    return "".join([*out, text[end:]])


__all__ = ["expand", "formulas_in_text"]
