"""Draws the Tribos banners, buttons, seals and brand parts. The rules behind them are in README.md in this folder.

    python docs/design/draw.py --fonts DIR

DIR holds GoogleSans-Medium.ttf and GoogleSans-Bold.ttf (SIL Open Font License). Words become outlines, so a picture looks
the same on every computer. Every picture is written twice, for a dark and for a light page. Needs fontTools, which
matplotlib already brings.
"""

from __future__ import annotations

import argparse
import math
from collections.abc import Callable, Sequence
from pathlib import Path
from xml.sax.saxutils import escape

from fontTools.pens.svgPathPen import SVGPathPen
from fontTools.pens.transformPen import TransformPen
from fontTools.ttLib import TTFont

ASSETS = Path(__file__).resolve().parents[1] / "assets"
Point = tuple[float, float]

# The colours of web/src/app/globals.css. "contour" and "trace" are its border colours, mixed with the ground.
DARK = {"ground": "#0c151d", "surface": "#14212c", "rule": "#22323f", "contour": "#1f313f", "trace": "#33495a",
        "heading": "#f4f9fc", "body": "#d5e0e8", "muted": "#a0b3c1", "faint": "#8297a6", "walk": "#6fb4ec", "on_walk": "#04121d",
        "checked": "#4fd1a5", "proved": "#b7b3f5", "care": "#f0b45b", "wrong": "#ff8a80"}
LIGHT = {"ground": "#f3f6f8", "surface": "#ffffff", "rule": "#cfdae2", "contour": "#dbe4ea", "trace": "#afc0cc",
         "heading": "#0b1a25", "body": "#1c2d39", "muted": "#4a5e6d", "faint": "#546878", "walk": "#0a4c86", "on_walk": "#ffffff",
         "checked": "#0b7a5b", "proved": "#5a4bb0", "care": "#935000", "wrong": "#b3261e"}

# The three parts of the logo, traced from docs/assets/logo.png. (0, 0) is where its three gaps meet.
BOTTOM = ("M0 45.8C-8.4 45.4-21.2 46.6-29.8 47.6C-86.5 53.9-118.2 76.3-166.8 102.7C-172.4 105.8-202.9 121.7-205.1 124.8"
          "C-207.7 128.5-205.8 132.9-203.6 136.2C-190.3 156.9-166.9 174.4-142.2 178.4C-91.2 186.6-65.5 151.4 0 148.5"
          "C65.5 151.4 91.2 186.6 142.2 178.4C166.9 174.4 190.3 156.9 203.6 136.2C205.8 132.9 207.7 128.5 205.1 124.8"
          "C202.9 121.7 172.4 105.8 166.8 102.7C118.2 76.3 86.5 53.9 29.8 47.6C21.2 46.6 8.4 45.4 0 45.8Z")
LEFT = ("M-10.3-186C-10.3-191.1-10-230.5-10.3-232C-10.7-233.6-11.5-235.1-12.8-236.1C-16.2-239.1-23.6-237.3-27.8-236.3"
        "C-62.5-228.6-96.1-205.1-109.3-171.2C-112.4-163.2-114.1-153.2-116.1-144.8C-123-115.8-128.7-97.5-145.4-72"
        "C-154.3-58.4-167.4-42.7-179.2-31.6C-199-12.9-223.4 1.7-232.6 28C-240.4 50.3-238.8 70.8-229.2 92.2"
        "C-227.5 96-224.3 102.9-221 105.3C-218.6 107.1-215.3 107.4-212.5 106.6C-207.8 105.1-117.4 54.6-109 49.1"
        "C-99.4 42.8-89.3 34.6-81 26.8C-59.8 6.6-42.5-17.9-30.5-44.5C-7.3-95.9-10.3-131.9-10.3-186Z")


# --- Numbers, curves and words ------------------------------------------------------------------------------------------------


def n(value: float) -> str:
    text = f"{value:.1f}".rstrip("0").rstrip(".")
    return "0" if text == "-0" else text


def smooth(points: Sequence[Point]) -> str:
    """A curve through the points (Catmull-Rom as cubic Bezier pieces)."""
    out = [f"M{n(points[0][0])} {n(points[0][1])}"]
    for i in range(len(points) - 1):
        a, b, c, d = points[max(i - 1, 0)], points[i], points[i + 1], points[min(i + 2, len(points) - 1)]
        first = (b[0] + (c[0] - a[0]) / 6, b[1] + (c[1] - a[1]) / 6)
        second = (c[0] - (d[0] - b[0]) / 6, c[1] - (d[1] - b[1]) / 6)
        out.append("C" + " ".join(f"{n(x)} {n(y)}" for x, y in (first, second, c)))
    return "".join(out)


def contours(box: tuple[float, float, float, float], at: Point, levels: Sequence[float]) -> str:
    """The level lines of the monkey saddle z = x^3 - 3xy^2 inside box (x0, y0, x1, y1), with its centre at `at`.

    Three valleys of this surface meet in one point, as the three gaps of the logo do. In polar form a level line is
    r = level / cos(3 a)^(1/3) on each side of the three ridges."""
    x0, y0, x1, y1 = box
    lines = []
    for ridge in (90, 210, 330):  # degrees, clockwise from the right: the ridges lie under the three parts of the logo
        for level in levels:
            reach = math.degrees(math.acos((level / 1700) ** 3)) / 3  # to a distance that lies outside every picture
            line = []
            for step in range(-20, 21):
                a = reach * math.sin(math.radians(step * 90 / 20))  # closer together where the line runs far out
                r = level / math.cos(math.radians(3 * a)) ** (1 / 3)
                line.append((at[0] + r * math.cos(math.radians(ridge + a)), at[1] + r * math.sin(math.radians(ridge + a))))
            near = [x0 - 30 < x < x1 + 30 and y0 - 30 < y < y1 + 30 for x, y in line]
            run: list[Point] = []
            for k, point in enumerate(line):
                if any(near[max(k - 1, 0):k + 2]):  # one point beyond the edge on each side
                    run.append(point)
                elif run:
                    lines.append(run)
                    run = []
            lines.append(run)
    return "".join(smooth(line) for line in lines if len(line) > 1)


class Face:
    """One font file: words as outlines, with its kerning."""

    def __init__(self, path: Path, key: str) -> None:
        font, self.key = TTFont(path), key
        self.glyphs, self.names, self.em = font.getGlyphSet(), font.getBestCmap(), font["head"].unitsPerEm
        table = font["GPOS"].table
        wanted = {i for f in table.FeatureList.FeatureRecord if f.FeatureTag == "kern" for i in f.Feature.LookupListIndex}
        self.pairs = [getattr(s, "ExtSubTable", s) for i in sorted(wanted) for s in table.LookupList.Lookup[i].SubTable]

    def kern(self, left: str, right: str) -> float:
        for sub in self.pairs:
            if sub.LookupType != 2 or left not in sub.Coverage.glyphs:
                continue
            if sub.Format == 1:
                for record in sub.PairSet[sub.Coverage.glyphs.index(left)].PairValueRecord:
                    if record.SecondGlyph == right:
                        return getattr(record.Value1, "XAdvance", 0) or 0
            else:
                row = sub.Class1Record[sub.ClassDef1.classDefs.get(left, 0)]
                value = row.Class2Record[sub.ClassDef2.classDefs.get(right, 0)].Value1
                return getattr(value, "XAdvance", 0) or 0
        return 0

    def place(self, text: str) -> tuple[list[tuple[str, float]], float]:
        """Each glyph of text with its place, and the width of all, in units of the font."""
        names, at, places = [self.names[ord(c)] for c in text], 0.0, []
        for i, name in enumerate(names):
            at += self.kern(names[i - 1], name) if i else 0
            places.append((name, at))
            at += self.glyphs[name].width
        return places, at

    def outline(self, name: str) -> str:
        pen = SVGPathPen(self.glyphs, ntos=lambda v: str(round(v)))
        self.glyphs[name].draw(TransformPen(pen, (1, 0, 0, -1, 0, 0)))
        return pen.getCommands()


MEDIUM: Face
BOLD: Face


# --- A picture ----------------------------------------------------------------------------------------------------------------


class Picture:
    """Collects elements and rules, and writes the file. All motion sits behind prefers-reduced-motion: without it the picture
    stands finished."""

    def __init__(self, width: float, height: float, title: str, desc: str, ink: dict[str, str]) -> None:
        self.w, self.h, self.title, self.desc, self.ink = width, height, title, desc, ink
        self.body: list[str] = []
        self.motion: dict[str, str] = {}
        self.clip = False
        self.letters: dict[str, str] = {}  # each letter is drawn once and used again

    def add(self, *elements: str) -> None:
        self.body += elements

    def note(self, text: str) -> None:
        self.body.append(f"<!-- {text} -->")

    def text(self, words: str, x: float, y: float, size: float, colour: str = "body", face: Face | None = None,
             anchor: str = "start") -> None:
        face = face or MEDIUM
        places, total = face.place(words)
        x -= {"start": 0, "middle": total / 2, "end": total}[anchor] * size / face.em
        uses = []
        for name, at in places:
            if outline := face.outline(name):
                self.letters.setdefault(f"{face.key}-{name}", outline)
                uses.append(f'<use href="#{face.key}-{name}" x="{round(at)}"/>')
        self.add(f"<!-- {words} -->", f'<g fill="{self.ink[colour]}" transform="translate({n(x)} {n(y)}) scale({size / face.em:g})">'
                 + "".join(uses) + "</g>")

    def line(self, d: str, colour: str = "walk", width: float = 5, extra: str = "") -> None:
        self.add(f'<path d="{d}" fill="none" stroke="{self.ink[colour]}" stroke-width="{n(width)}" stroke-linecap="round" '
                 f'stroke-linejoin="round"{extra}/>')

    def dot(self, x: float, y: float, r: float, colour: str = "walk", ring: str = "", width: float = 4, extra: str = "") -> None:
        stroke = f' stroke="{self.ink[ring]}" stroke-width="{n(width)}"' if ring else ""
        self.add(f'<circle cx="{n(x)}" cy="{n(y)}" r="{n(r)}" fill="{self.ink[colour]}"{stroke}{extra}/>')

    def ground(self, radius: float, at: Point, levels: Sequence[float]) -> None:
        """The map sheet that a banner lies on."""
        self.clip = True
        self.radius = radius
        self.add(f'<path fill="{self.ink["ground"]}" d="M0 0H{n(self.w)}V{n(self.h)}H0Z"/>')
        self.add(f'<path fill="none" stroke="{self.ink["contour"]}" stroke-width="1.5" '
                 f'd="{contours((0, 0, self.w, self.h), at, levels)}"/>')

    def walker(self, d: str, seconds: float, colour: str = "heading", size: float = 11, delay: float = 0, until: float = 80) -> None:
        """A dot that goes along the path d, then rests. It is a dash of length 0 with round ends, so it needs no script. The
        finished picture does not show it."""
        name = f"go{n(until)}".replace(".", "_")
        self.motion[f"@keyframes {name}"] = (f"0%{{stroke-dashoffset:0;opacity:0}}4%{{opacity:1}}{n(until - 4)}%{{opacity:1}}"
                                             f"{n(until)}%,100%{{stroke-dashoffset:-100;opacity:0}}")
        self.add(f'<path d="{d}" fill="none" stroke="{self.ink[colour]}" stroke-width="{n(size)}" stroke-linecap="round" '
                 f'pathLength="100" stroke-dasharray="0.01 200" opacity="0" '
                 f'style="animation:{name} {n(seconds)}s linear {n(delay)}s infinite"/>')

    def drawn(self, d: str, seconds: float, delay: float, colour: str = "walk", width: float = 5) -> None:
        """A path that is worn in once, over a faint trace that is always there."""
        self.motion["@keyframes wear"] = "from{stroke-dashoffset:100}to{stroke-dashoffset:0}"
        self.line(d, "trace", 2)
        self.line(d, colour, width, f' pathLength="100" stroke-dasharray="100 200" '
                                    f'style="animation:wear {n(seconds)}s cubic-bezier(.4,0,.3,1) {n(delay)}s backwards"')

    def write(self, path: Path) -> None:
        body = "\n".join(self.body)
        style = ""
        if self.letters:
            body = "<defs>\n" + "\n".join(f'<path id="{k}" d="{d}"/>' for k, d in self.letters.items()) + f"\n</defs>\n{body}"
        if self.motion:
            rules = "\n".join(f"  {name}{{{rule}}}" for name, rule in self.motion.items())
            style = f"<style>\n{rules}\n  @media (prefers-reduced-motion:reduce){{*{{animation:none!important}}}}\n</style>\n"
        if self.clip:
            inset = f'x="1" y="1" width="{n(self.w - 2)}" height="{n(self.h - 2)}" rx="{n(self.radius)}"'
            body = (f'<clipPath id="sheet"><rect {inset}/></clipPath>\n<g clip-path="url(#sheet)">\n{body}\n</g>\n'
                    f'<rect {inset} fill="none" stroke="{self.ink["rule"]}" stroke-width="1.5"/>')
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {n(self.w)} {n(self.h)}" width="{n(self.w)}" '
                        f'height="{n(self.h)}" role="img" aria-labelledby="t d">\n<title id="t">{escape(self.title)}</title>\n'
                        f'<desc id="d">{escape(self.desc)}</desc>\n{style}{body}\n</svg>\n', encoding="utf-8", newline="\n")


def both(name: str, width: float, height: float, title: str, desc: str, paint: Callable[[Picture], None]) -> None:
    for page, ink in (("dark", DARK), ("light", LIGHT)):
        picture = Picture(width, height, title, desc, ink)
        paint(picture)
        picture.write(ASSETS / f"{name}-{page}.svg")


# --- The parts: the mark, and the treads ----------------------------------------------------------------------------------------


def mark(p: Picture, x: float, y: float, scale: float, halo: float = 0) -> None:
    edge = f' stroke="{p.ink["ground"]}" stroke-width="{n(halo / scale)}" paint-order="stroke"' if halo else ""
    p.add(f'<g transform="translate({n(x)} {n(y)}) scale({scale:g})" fill="{p.ink["heading"]}"{edge}>',
          f'<path d="{LEFT}"/>', f'<path transform="scale(-1 1)" d="{LEFT}"/>', f'<path d="{BOTTOM}"/>', "</g>")


# The parts of the mark in colour, as in the launch film: what each part does runs inside it. (path, mirrored, centre, face, edge)
EMBLEM = (
    ("read", LEFT, False, (-122, -66), "#6fb4ec", "#1c5a8f"),
    ("prove", LEFT, True, (122, -66), "#a29cf0", "#5a4bb0"),
    ("compute", BOTTOM, False, (0, 112), "#4fd1a5", "#17775a"),
)


def inside(kind: str) -> tuple[str, str]:
    """The lines inside one part, about its centre: quiet ones, and the few that stand out."""
    quiet, bright = [], []
    if kind == "read":  # lines of a paper, one of them found
        rows = ((-152, -8, 78), (-116, -22, 88), (-86, 0, 104), (-56, -44, 92), (-26, -56, 98), (4, -76, 98), (34, -92, 84),
                (64, -104, 74), (96, -100, 34), (126, -112, 10))
        for i, (y, a, b) in enumerate(rows):
            (bright if i in (2, 6) else quiet).append(f"M{a} {y}H{b}")
    elif kind == "prove":  # steps, most of them ticked
        for row in range(-4, 5):
            for column in range(-3, 4):
                x, y = column * 44, row * 40
                (bright if (row * 3 + column * 5) % 7 in (0, 3) else quiet).append(f"M{x - 12} {y + 1}L{x - 4} {y + 10}L{x + 13} {y - 9}")
    else:  # a computed curve among others
        for k in range(4):
            wave = [(u, (k - 1.5) * 27 + math.sin(u * .035 + k * .9 + 1.2) * 20 * math.exp(-((u / 170) ** 2))) for u in range(-220, 221, 20)]
            (bright if k == 1 else quiet).append(smooth(wave))
    return "".join(quiet), "".join(bright)


def emblem(p: Picture, x: float, y: float, scale: float, halo: float) -> None:
    """The mark in colour: three solid parts with a lower edge."""
    p.add(f'<g transform="translate({n(x)} {n(y)}) scale({scale:g})" stroke-linecap="round" stroke-linejoin="round">')
    for kind, d, mirrored, (cx, cy), face, edge in EMBLEM:
        turn = ' transform="scale(-1 1)"' if mirrored else ""
        quiet, bright = inside(kind)
        p.add(f'<clipPath id="{kind}"><path{turn} d="{d}"/></clipPath>',
              f'<g transform="translate(0 9)"><path{turn} d="{d}" fill="{edge}" stroke="{p.ink["ground"]}" '
              f'stroke-width="{n(halo / scale)}" paint-order="stroke"/></g>',
              f'<path{turn} d="{d}" fill="{face}"/>',
              f'<g clip-path="url(#{kind})"><g transform="translate({cx} {cy})" fill="none">'
              f'<path d="{quiet}" stroke="{edge}" stroke-width="8" opacity=".5"/>'
              f'<path d="{bright}" stroke="#f4f9fc" stroke-width="10"/></g></g>')
    p.add("</g>")


TREADS = {
    "argued": ("faint", "Argued", "A row of separate dots: an argument alone."),
    "sourced": ("care", "Sourced", "A dashed line that starts at a post: taken from a cited source."),
    "computed": ("muted", "Computed", "One line: calculated once."),
    "replicated": ("checked", "Replicated", "Two lines that part and meet again: two separate calculations agree."),
    "certified": ("walk", "Certified", "Two lines with ties between them: every exact integer was reproduced exactly."),
    "lean": ("proved", "Lean-verified", "A paved band: Lean accepted the statement."),
}


def tread(p: Picture, kind: str, x0: float, x1: float, y: float, size: float = 1) -> None:
    """The line from (x0, y) to (x1, y) that shows how far a claim was checked."""
    colour, s, long = TREADS[kind][0], size, x1 - x0
    if kind == "argued":
        count = max(2, round(long / (13 * s)))
        for i in range(count):
            p.dot(x0 + 3 * s + i * (long - 6 * s) / (count - 1), y, 2.8 * s, colour)
    elif kind == "sourced":
        p.line(f"M{n(x0 + 2 * s)} {n(y - 13 * s)}V{n(y + 13 * s)}", colour, 4.5 * s)
        count = max(2, round(long / (24 * s)))
        pitch = (long - 14 * s) / count
        p.line("".join(f"M{n(x0 + 16 * s + i * pitch)} {n(y)}h{n(pitch - 11 * s)}" for i in range(count)), colour, 4.5 * s)
    elif kind == "computed":
        p.line(f"M{n(x0 + 2 * s)} {n(y)}H{n(x1 - 2 * s)}", colour, 4.5 * s)
    elif kind in ("replicated", "certified"):
        rise, bend = 8 * s, min(26 * s, long / 3)
        for side in (-rise, rise):
            p.line(f"M{n(x0 + 2 * s)} {n(y)}C{n(x0 + bend * .6)} {n(y)} {n(x0 + bend * .5)} {n(y + side)} {n(x0 + bend)} {n(y + side)}"
                   f"H{n(x1 - bend)}C{n(x1 - bend * .5)} {n(y + side)} {n(x1 - bend * .6)} {n(y)} {n(x1 - 2 * s)} {n(y)}", colour, 4 * s)
        if kind == "certified":
            count = max(3, round((long - 2 * bend) / (13 * s)))
            step = (long - 2 * bend) / (count - 1)
            p.line("".join(f"M{n(x0 + bend + i * step)} {n(y - rise)}v{n(2 * rise)}" for i in range(count)), colour, 3 * s)
    else:
        p.line(f"M{n(x0 + 9 * s)} {n(y)}H{n(x1 - 9 * s)}", colour, 18 * s)
        joints = max(2, round(long / (20 * s)))
        p.line("".join(f"M{n(x0 + 9 * s + i * (long - 18 * s) / joints)} {n(y - 9 * s)}v{n(18 * s)}" for i in range(1, joints)),
               "ground", 2.5 * s, ' stroke-opacity=".7"')


STATES = {
    "verified": "A filled disc on a path: every material claim was checked and supported.",
    "checked": "A ring with a filled centre on a path: the claims that could be checked hold, others could not be checked.",
    "failed": "A path that stops at a bar: a check failed.",
    "not-evaluated": "An open ring without a path: nothing in the answer could be checked.",
}


def state(p: Picture, kind: str, x: float, y: float) -> None:
    """The end of a path, for the status of a whole answer. (x, y) is the middle of the ring."""
    if kind == "verified":
        p.line(f"M{n(x - 40)} {n(y)}H{n(x)}", "checked", 5)
        p.dot(x, y, 13, "checked")
    elif kind == "checked":
        p.line(f"M{n(x - 40)} {n(y)}H{n(x - 13)}", "checked", 5)
        p.dot(x, y, 11.5, "ground", "checked", 4)
        p.dot(x, y, 4.5, "checked")
    elif kind == "failed":
        p.line(f"M{n(x - 40)} {n(y)}H{n(x - 14)}", "wrong", 5)
        p.line(f"M{n(x)} {n(y - 13)}V{n(y + 13)}", "wrong", 5)
    else:
        p.dot(x, y, 11.5, "ground", "faint", 4, ' stroke-dasharray="6 6"')


# --- The banners ----------------------------------------------------------------------------------------------------------------

HERO_DESC = ("A map with level lines. The Tribos mark, in blue, violet and green, lies where three valleys meet. Three paths, marked look up, compute and "
             "prove, run through its three gaps and meet at a green point: the checked answer.")


def junction(p: Picture, x: float, y: float, scale: float, routes: Sequence[str], seconds: float = 10) -> None:
    """The mark with three paths that meet in it. Each route is the outer part of a path and ends in a valley."""
    middle = f"L{n(x)} {n(y)}"
    emblem(p, x, y, scale, halo=14)
    for route in routes:  # a rim, so that a path never touches the parts beside it
        p.line(route + middle, "ground", max(5, 11 * scale) + 7)
    for i, route in enumerate(routes):
        p.drawn(route + middle, 3.2, .3 + .35 * i, "walk", max(5, 11 * scale))
    p.motion["@keyframes arrive"] = "from{transform:scale(0)}to{transform:scale(1)}"
    p.motion["@keyframes ring"] = "0%,78%{r:14px;opacity:0}80%{r:14px;opacity:.55}100%{r:38px;opacity:0}"
    for i, route in enumerate(routes):
        p.walker(route + middle, seconds, "heading", max(9, 17 * scale), 4.5 + .12 * i)
    p.dot(x, y, 26 * scale, "checked", "ground", 9 * scale,
          f' style="transform-origin:{n(x)}px {n(y)}px;animation:arrive .5s cubic-bezier(.16,1,.3,1) 3.4s backwards"')
    p.add(f'<circle cx="{n(x)}" cy="{n(y)}" r="14" fill="none" stroke="{p.ink["checked"]}" stroke-width="3" opacity="0" '
          f'style="animation:ring {n(seconds)}s ease-out 4.5s infinite"/>')


def hero(p: Picture) -> None:
    x, y, s = 716, 214, .62
    p.ground(16, (x, y), (132, 176, 220, 264, 308, 352, 396, 440, 484, 528, 572, 616, 660, 704))
    left, right = (x - 160, y + 88.6), (x + 160, y + 88.6)
    junction(p, x, y, s, (
        f"M-10 396C170 396 330 408 430 364C476 344 516 325 {n(left[0])} {n(left[1])}",
        f"M810-10C806 20 {n(x)} 12 {n(x)} 62",
        f"M970 372C940 380 920 327 {n(right[0])} {n(right[1])}"))
    p.text("Compute", 48, 378, 21, "muted")
    p.text("Look up", 826, 38, 21, "muted")
    p.text("Prove", 890, 410, 21, "muted")
    p.text("Tribos", 44, 138, 112, "heading", BOLD)
    p.text("τρίβος, a worn path", 50, 182, 24, "muted")
    p.text("Answers that say", 48, 250, 36, "heading")
    p.text("how they were checked", 48, 294, 36, "heading")


def hero_phone(p: Picture) -> None:
    x, y, s = 240, 206, .62
    p.ground(16, (x, y), (132, 176, 220, 264, 308, 352, 396, 440))
    junction(p, x, y, s, (
        f"M-10 372C10 372 {n(x - 200)} {n(y + 110.8)} {n(x - 160)} {n(y + 88.6)}",
        f"M330-10C326 20 {n(x)} 12 {n(x)} 62",
        f"M490 372C470 372 {n(x + 200)} {n(y + 110.8)} {n(x + 160)} {n(y + 88.6)}"))
    p.text("Tribos", 240, 446, 104, "heading", BOLD, "middle")
    p.text("τρίβος, a worn path", 240, 490, 25, "muted", anchor="middle")
    p.text("Answers that say", 240, 546, 34, "heading", anchor="middle")
    p.text("how they were checked", 240, 588, 34, "heading", anchor="middle")


TOOLS = ("Exact algebra", "Simulation", "Python sandbox", "Constants and units", "Literature", "Lean 4 proofs")
PATH_DESC = ("A path runs from the question to a plan, parts into the tools (exact algebra, simulation, Python sandbox, constants "
             "and units, literature, Lean 4 proofs), comes together in the draft and passes the checks. A draft that fails goes "
             "back once for a revision. The path ends in an answer with its status.")


def station(p: Picture, x: float, y: float, r: float = 15, colour: str = "walk") -> None:
    p.dot(x, y, r, "ground", colour, 5)


def answer_path(p: Picture) -> None:
    y = 206
    p.ground(16, (420, 620), tuple(range(190, 900, 46)))
    p.line(f"M84 {y}H262", "walk", 7)
    rows = [y + (i - 2.5) * 56 for i in range(6)]
    fans = [f"M262 {y}C302 {y} 292 {n(r)} 334 {n(r)}H512C554 {n(r)} 544 {y} 584 {y}" for r in rows]
    for d in fans:
        p.line(d, "walk", 3.5)
    p.line(f"M584 {y}H884", "walk", 7)
    p.note("The way back for a draft that fails")
    back = f"M766 {y}C766 330 640 330 640 {y + 24}"
    p.line(back, "care", 4, ' stroke-dasharray="2 11"')
    p.line(f"M630 {y + 36}L640 {y + 23}L650 {y + 36}", "care", 4)
    for i, d in enumerate(fans):
        p.walker(f"M84 {y}H262{d[d.index('C'):]}H884", 9, "heading", 11, .5 + .1 * i, 78)
    for x in (84, 200, 640, 766):
        station(p, x, y)
    p.dot(884, y, 19, "checked", "ground", 6)
    for r, label in zip(rows, TOOLS, strict=True):
        p.text(label, 423, r - 11, 20, "body", anchor="middle")
    for x, label in ((84, "Question"), (200, "Plan"), (640, "Draft"), (766, "Checks"), (884, "Answer")):
        p.text(label, x, y - 36, 24, "heading", BOLD, "middle")
    p.text("One revision", 703, 332, 20, "care", anchor="middle")


def answer_path_phone(p: Picture) -> None:
    x = 240
    p.ground(16, (640, 420), tuple(range(190, 900, 46)))
    p.line(f"M{x} 96V196", "walk", 7)
    rows = [284 + 44 * i for i in range(6)]
    columns = [x + side for side in (-196, -165, -134, 134, 165, 196)]
    fans = [f"M{x} 196C{x} 236 {n(c)} 214 {n(c)} 262V516C{n(c)} 564 {x} 542 {x} 582" for c in columns]
    for d in fans:
        p.line(d, "walk", 3.5)
    p.line(f"M{x} 582V830", "walk", 7)
    p.line(f"M{x} 724C112 724 112 616 {x - 24} 616", "care", 4, ' stroke-dasharray="2 11"')
    p.line(f"M{x - 37} 606L{x - 24} 616L{x - 37} 626", "care", 4)
    for i, d in enumerate(fans):
        p.walker(f"M{x} 96V196{d[d.index('C'):]}V830", 9, "heading", 12, .5 + .1 * i, 78)
    for y in (96, 180, 616, 724):
        station(p, x, y)
    p.dot(x, 830, 19, "checked", "ground", 6)
    for r, label in zip(rows, TOOLS, strict=True):
        p.text(label, x, r + 10, 25, "body", anchor="middle")
    for y, label in ((96, "Question"), (180, "Plan"), (616, "Draft"), (724, "Checks"), (830, "Answer")):
        p.text(label, x + 36, y + 10, 30, "heading", BOLD)
    p.text("One", 116, 662, 23, "care", anchor="end")
    p.text("revision", 116, 690, 23, "care", anchor="end")


# --- Head strips: one per section. The path comes in on the left in every one ------------------------------------------------------

H, Y = 112, 56


def strip_ways(p: Picture) -> None:
    ends = [Y + (i - 2.5) * 17 for i in range(6)]
    for i, end in enumerate(ends):
        d = f"M0 {Y}H300C420 {Y} 420 {n(end)} 540 {n(end)}H{860 - 26 * abs(i - 2.5):.0f}"
        if i == 1:
            chosen = d
        else:
            p.line(d, "trace", 4)
            p.dot(860 - 26 * abs(i - 2.5), end, 5.5, "ground", "trace", 3.5)
    p.line(chosen, "walk", 5)
    p.dot(821, ends[1], 5.5, "ground", "walk", 3.5)
    p.walker(chosen, 8)


def strip_checked(p: Picture) -> None:
    for i, kind in enumerate(TREADS):
        tread(p, kind, 34 + i * 152, 166 + i * 152, Y, 1.15)
    p.walker(f"M34 {Y}H926", 9, size=12)


def strip_methods(p: Picture) -> None:
    wave = [(x, Y - 28 * math.sin((x - 20) / 280 * 4 * math.pi)) for x in range(20, 266, 7)]
    start = wave[-1][0]
    rise = [(start + x, 26 + 58 * math.exp(-x / 9)) for x in (0, 3, 6, 9, 13, 18, 24, 32, 44, 60)]
    turn = [(770 + 92 * math.sin(a), Y - 30 * math.cos(a)) for a in (math.radians(15 * i) for i in range(25))]
    p.line(smooth([(0, Y + 14), *wave]), "walk", 4)
    p.line(smooth([*rise, (400, 26)]) + "H770" + smooth(turn).replace("M770 26", "", 1), "walk", 4)
    p.note("Even steps, then small steps where the solution turns quickly, then equal steps on a closed orbit")
    for x, y in [*wave[::4], *turn[::2]]:
        p.dot(x, y, 4.5, "heading")
    for x in (0, 3, 8, 15, 26, 46, 80, 135, 215, 325):
        p.dot(start + x, 26 + 58 * math.exp(-x / 9), 4.5, "heading")


def strip_research(p: Picture) -> None:
    loops = [(150 + 172 * t - 62 * math.sin(2 * math.pi * t), Y + 30 - 34 * (1 - math.cos(2 * math.pi * t)) * .95)
             for t in (i / 20 for i in range(61))]
    d = smooth([(0, Y + 30), (70, Y + 30), *loops, (740, Y + 30), (800, Y + 12), (838, Y)])
    p.line(d, "walk", 5)
    for i in range(4):
        p.dot(150 + 172 * i, Y + 30, 7, "ground", "checked" if i else "walk", 4)
    p.add(f'<path d="M842 16H902L922 36V96H842Z" fill="{p.ink["surface"]}" stroke="{p.ink["heading"]}" stroke-width="4" '
          f'stroke-linejoin="round"/>')
    p.line("M902 16V36H922", "heading", 4)
    p.line("M856 52H908M856 66H908M856 80H888", "muted", 4)
    p.walker(d, 11)


def strip_engines(p: Picture) -> None:
    p.line(f"M0 {Y}H960", "walk", 5)
    p.walker(f"M0 {Y}H960", 9)
    for i in range(7):
        p.dot(96 + 128 * i, Y, 33, "ground", "walk", 4)
    p.note("Axiom, Dynamis, Calcula, Physis, Archivon, Formal, Continuum")
    p.line("M106 39C100 33 97 40 96 56C95 72 92 79 86 73", "heading", 4)
    spiral = [(224 + 1.45 * a * math.cos(a), Y + 1.45 * a * math.sin(a)) for a in (i * .5 for i in range(27))]
    p.line(smooth(spiral), "heading", 3.5)
    p.line("M342 44L332 56L342 68M362 44L372 56L362 68", "heading", 4)
    p.line("M462 46H498V66H462ZM471 46V54M480 46V58M489 46V54", "heading", 3.5)
    p.line("M608 44C600 38 592 38 588 40V68C592 66 600 66 608 72C616 66 624 66 628 68V40C624 38 616 38 608 44V72", "heading", 3.5)
    p.line("M726 38V74M726 56H748", "heading", 5)
    p.line("M864 36L884 72H844ZM854 54H874L864 72Z", "heading", 3.5)


def strip_models(p: Picture) -> None:
    for i in range(12):
        start = 10 + i * 8.4
        d = f"M0 {n(start)}H150C330 {n(start)} 330 {Y} 520 {Y}"
        if i == 3:
            chosen = d
        else:
            p.line(d, "trace", 3)
    p.line(chosen + "H960", "walk", 5)
    p.dot(520, Y, 11, "ground", "walk", 4.5)
    p.walker(chosen + "H960", 8)


def strip_windows(p: Picture) -> None:
    p.line(f"M676 {Y + 9}H960", "trace", 4, ' stroke-dasharray="1 14"')
    p.add(f'<rect x="310" y="12" width="340" height="88" rx="10" fill="{p.ink["surface"]}" stroke="{p.ink["heading"]}" stroke-width="4"/>')
    p.line("M312 30H648", "heading", 3)
    d = f"M0 {Y + 9}H380C430 {Y + 9} 430 44 470 44S520 86 560 86S590 65 604 65"
    p.line(d, "walk", 5)
    p.dot(604, 65, 10, "checked")
    p.walker(d, 8)


def strip_start(p: Picture) -> None:
    d = "M0 92H190C216 92 210 70 236 70H390C416 70 410 48 436 48H590C616 48 610 26 636 26H866"
    p.line(d, "walk", 5)
    for x, y in ((110, 92), (312, 70), (512, 48), (722, 26)):
        p.dot(x, y, 10, "ground", "walk", 4.5)
    p.dot(872, 26, 11, "checked")
    p.walker(d, 8)


def strip_limits(p: Picture) -> None:
    p.line(f"M0 {Y}H350", "walk", 5)
    p.line("".join(f"M{374 + 34 * i} {Y}h16" for i in range(7)), "walk", 5)
    for i in range(9):
        p.dot(628 + 22 * i, Y, 3.4 - .12 * i, "faint")
    p.dot(880, Y, 14, "ground", "faint", 4, ' stroke-dasharray="7 7.6"')
    p.walker(f"M0 {Y}H800", 8)


def strip_code(p: Picture) -> None:
    p.line(f"M0 {Y}H960", "walk", 5)
    side = f"M170 {Y}C230 {Y} 220 22 280 22H520C580 22 570 {Y} 630 {Y}"
    p.line(side, "checked", 4)
    p.line(f"M430 {Y}C480 {Y} 470 90 520 90H730C780 90 770 {Y} 820 {Y}", "trace", 4)
    for x, y, colour in ((170, Y, "walk"), (330, 22, "checked"), (420, 22, "checked"), (630, Y, "walk"), (430, Y, "walk"),
                         (600, 90, "trace"), (690, 90, "trace"), (820, Y, "walk")):
        p.dot(x, y, 7, "ground", colour, 4)
    p.walker(f"M0 {Y}H170{side[side.index('C'):]}H960", 9)


STRIPS: dict[str, tuple[Callable[[Picture], None], str, str]] = {
    "ways": (strip_ways, "Six ways in", "A path parts into six; one of them is taken."),
    "checked": (strip_checked, "Six kinds of evidence", "Six pieces of path, from loose dots to a paved band."),
    "methods": (strip_methods, "Steps that fit the equations",
                "A path with even steps on a wave, small steps at a sudden drop, and equal steps round a closed orbit."),
    "research": (strip_research, "Rounds that end in a thesis", "A path makes three rounds and ends at a written page."),
    "engines": (strip_engines, "Seven engines", "A path through seven stations, one for each engine."),
    "models": (strip_models, "Any provider", "Twelve thin paths come together into one."),
    "windows": (strip_windows, "It stays on the PC", "A path enters a window and ends there at a green point."),
    "start": (strip_start, "Four steps", "A path climbs four steps to a green point."),
    "limits": (strip_limits, "Where the path ends", "A solid path becomes dashed, then dotted, and stops before an open ring."),
    "code": (strip_code, "Changes that join the main path", "Side paths leave the main path and come back to it."),
}


# --- Buttons, seals and brand parts -------------------------------------------------------------------------------------------------


def button(label: str, icon: Callable[[Picture, str], None], first: bool = False) -> Callable[[Picture], None]:
    def paint(p: Picture) -> None:
        fill, edge, ink = ("walk", "walk", "on_walk") if first else ("surface", "trace", "heading")
        p.add(f'<rect x="1.5" y="1.5" width="317" height="77" rx="16" fill="{p.ink[fill]}" stroke="{p.ink[edge]}" stroke-width="2.5"/>')
        icon(p, "on_walk" if first else "walk")
        p.text(label, 76, 50, 29, ink)
    return paint


BUTTONS: dict[str, tuple[str, str, Callable[[Picture, str], None], bool]] = {
    "windows": ("Get the app", "Get the Windows app",
                lambda p, c: p.line("M42 22V48M31 38L42 49L53 38M27 58H57", c, 5), True),
    "source": ("Run from source", "Run Tribos from source", lambda p, c: p.line("M28 28L40 40L28 52M44 54H60", c, 5), False),
    "docs": ("Read the docs", "Read the documentation",
             lambda p, c: p.line("M42 30C36 25 30 25 26 27V54C30 52 36 52 42 57C48 52 54 52 58 54V27C54 25 48 25 42 30V57", c, 4), False),
}


def empty_state(p: Picture) -> None:
    """Three traces that nobody has walked yet, for a page without content."""
    x, y, s = 240, 122, .4
    mark(p, x, y, s)
    for d in (f"M20 226C90 226 {n(x - 130)} {n(y + 75)} {n(x - 104)} {n(y + 60)}L{x} {y}", f"M{x} 4V{y}",
              f"M460 226C390 226 {n(x + 130)} {n(y + 75)} {n(x + 104)} {n(y + 60)}L{x} {y}"):
        p.line(d, "trace", 4, ' stroke-dasharray="1 10"')
    p.dot(x, y, 9, "ground", "walk", 4)


def progress(p: Picture) -> None:
    """Work without a known end: somebody walks the path."""
    d = "M8 20C48 20 48 8 80 8S112 32 144 32S192 20 232 20"
    p.line(d, "trace", 4)
    p.dot(232, 20, 5, "ground", "walk", 3)
    p.walker(d, 2.8, "walk", 11, until=92)


def plain(name: str, title: str, desc: str, box: str, elements: str) -> None:
    """A part in one colour that takes the colour of the text around it."""
    (ASSETS / "brand").mkdir(parents=True, exist_ok=True)
    (ASSETS / "brand" / f"{name}.svg").write_text(
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="{box}" role="img" aria-labelledby="t d">\n<title id="t">{title}</title>\n'
        f'<desc id="d">{desc}</desc>\n{elements}\n</svg>\n', encoding="utf-8", newline="\n")


def main() -> None:
    global MEDIUM, BOLD
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n", 1)[0])
    parser.add_argument("--fonts", type=Path, required=True, help="folder with GoogleSans-Medium.ttf and GoogleSans-Bold.ttf")
    fonts = parser.parse_args().fonts
    MEDIUM, BOLD = Face(fonts / "GoogleSans-Medium.ttf", "m"), Face(fonts / "GoogleSans-Bold.ttf", "b")

    title = "Tribos: answers that say how they were checked"
    both("readme/hero", 960, 430, title, HERO_DESC, hero)
    both("readme/hero-phone", 480, 620, title, HERO_DESC, hero_phone)
    both("readme/path", 960, 370, "From a question to a checked answer", PATH_DESC, answer_path)
    both("readme/path-phone", 480, 880, "From a question to a checked answer", PATH_DESC, answer_path_phone)
    for i, (name, (paint, title, desc)) in enumerate(STRIPS.items()):
        # Every strip is another piece of the same map.
        at = (-160 + 150 * i, 420 if i % 2 else -330)

        def strip(p: Picture, paint: Callable[[Picture], None] = paint, at: Point = at) -> None:
            p.ground(12, at, tuple(range(120, 1500, 48)))
            paint(p)

        both(f"readme/strip-{name}", 960, H, title, desc, strip)
    for name, (label, title, icon, first) in BUTTONS.items():
        both(f"readme/button-{name}", 320, 80, title, f"Button: {label}.", button(label, icon, first))
    for name, (_, label, desc) in TREADS.items():
        both(f"brand/seal-{name}", 120, 32, label, desc, lambda p, name=name: tread(p, name, 2, 118, 16))
    for name, desc in STATES.items():
        both(f"brand/state-{name}", 64, 32, name.replace("-", " ").capitalize(), desc, lambda p, name=name: state(p, name, 46, 16))
    both("brand/empty", 480, 240, "Nothing here yet", "The Tribos mark with three dotted traces that meet in it.", empty_state)
    both("brand/progress", 240, 40, "Working", "A dot goes along a path.", progress)
    logo = f'<g fill="currentColor">\n<path d="{LEFT}"/>\n<path transform="scale(-1 1)" d="{LEFT}"/>\n<path d="{BOTTOM}"/>\n</g>'
    plain("mark", "Tribos", "The Tribos mark: three parts, and three paths between them that meet.", "-256 -286 512 512", logo)
    ground = f'<path fill="none" stroke="currentColor" stroke-width="1.5" d="{contours((0, 0, 960, 540), (480, 270), range(60, 700, 44))}"/>'
    plain("contours", "Contour ground", "Level lines of the surface z = x^3 - 3xy^2, where three valleys meet.", "0 0 960 540", ground)


if __name__ == "__main__":
    main()
