"""Fused ring names with hydro prefixes and bridges: the names Diels-Alder adducts and their relatives are given.

    8-chloro-3a,4,7,7a-tetrahydro-4,7-methanoisobenzofuran-1,3-dione
    diethyl 1,4,4a,4b,5,8,8a,8b-octahydro-1,4-ethano-5,8-methanobiphenylene-10,11-dicarboxylate
    1,4-dihydro-1,4-epoxynaphthalene, 3a,4,7,7a-tetrahydroisobenzofuran-1,3-dione

A model writing these as SMILES closed rings between the wrong locants, and the stereodescriptor translation then
described the wrong molecule. Here the structure is built by code:

1. The fused parent (isobenzofuran, benzofuran, isoindole, naphthalene, biphenylene) with its IUPAC numbering,
   letter locants included (3a, 7a, 4a, 4b, 8a, 8b).
2. Bridges ("4,7-methano", "1,4-ethano", "1,4-epoxy", "9,10-etheno") are added and numbered on from the parent's
   highest locant: the bridge attached to the higher-numbered bridgehead first, each bridge from its end nearer the
   higher-numbered bridgehead.
3. Hydro prefixes, bridgeheads, ketone carbons and ring oxygens are saturated; the remaining ring carbons are paired
   into double bonds (a perfect matching). A name whose atoms cannot be paired is refused.
4. The suffix (-one, -ol, -carboxylate with its ester alkyl, -carboxylic acid) and prefix substituents are attached.

Locants map to atom-map numbers: 7 -> 7, and a letter locant n + letter -> 100 n + its place in the alphabet
(3a -> 301, 4b -> 402); `locants` gives the labels back.
"""

from __future__ import annotations

import re

# Parent ring systems: locant -> element, and the bonds of their skeleton.
_PARENTS: dict[str, tuple[dict[str, str], list[tuple[str, str]]]] = {
    "isobenzofuran": ({"1": "C", "2": "O", "3": "C", "3a": "C", "4": "C", "5": "C", "6": "C", "7": "C", "7a": "C"},
                      [("1", "2"), ("2", "3"), ("3", "3a"), ("3a", "4"), ("4", "5"), ("5", "6"), ("6", "7"),
                       ("7", "7a"), ("7a", "1"), ("3a", "7a")]),
    "isoindole": ({"1": "C", "2": "N", "3": "C", "3a": "C", "4": "C", "5": "C", "6": "C", "7": "C", "7a": "C"},
                  [("1", "2"), ("2", "3"), ("3", "3a"), ("3a", "4"), ("4", "5"), ("5", "6"), ("6", "7"),
                   ("7", "7a"), ("7a", "1"), ("3a", "7a")]),
    "benzofuran": ({"1": "O", "2": "C", "3": "C", "3a": "C", "4": "C", "5": "C", "6": "C", "7": "C", "7a": "C"},
                   [("1", "2"), ("2", "3"), ("3", "3a"), ("3a", "4"), ("4", "5"), ("5", "6"), ("6", "7"),
                    ("7", "7a"), ("7a", "1"), ("3a", "7a")]),
    "naphthalene": ({k: "C" for k in ("1", "2", "3", "4", "4a", "5", "6", "7", "8", "8a")},
                    [("1", "2"), ("2", "3"), ("3", "4"), ("4", "4a"), ("4a", "5"), ("5", "6"), ("6", "7"),
                     ("7", "8"), ("8", "8a"), ("8a", "1"), ("4a", "8a")]),
    "biphenylene": ({k: "C" for k in ("1", "2", "3", "4", "4a", "4b", "5", "6", "7", "8", "8a", "8b")},
                    [("1", "2"), ("2", "3"), ("3", "4"), ("4", "4a"), ("4a", "8b"), ("8b", "1"),
                     ("4b", "5"), ("5", "6"), ("6", "7"), ("7", "8"), ("8", "8a"), ("8a", "4b"),
                     ("4a", "4b"), ("8a", "8b")]),
}
_BRIDGES = {"methano": ["C"], "ethano": ["C", "C"], "propano": ["C", "C", "C"], "epoxy": ["O"],
            "etheno": ["C", "C"]}
_HYDRO = {"di": 2, "tetra": 4, "hexa": 6, "octa": 8, "deca": 10, "dodeca": 12}
_MULT = {"": 1, "di": 2, "tri": 3, "tetra": 4}
_SUBST = {"methyl": ("C", 1), "ethyl": ("CC", 1), "fluoro": ("F", 1), "chloro": ("Cl", 1), "bromo": ("Br", 1),
          "iodo": ("I", 1), "hydroxy": ("O", 1), "methoxy": ("OC", 1), "oxo": ("O", 2), "nitro": ("[N+](=O)[O-]", 1),
          "phenyl": ("c1ccccc1", 1), "isopropyl": ("C(C)C", 1), "tert-butyl": ("C(C)(C)C", 1), "cyano": ("C#N", 1)}
_ESTER_ALKYL = {"methyl": "C", "ethyl": "CC", "propyl": "CCC", "tert-butyl": "C(C)(C)C", "benzyl": "Cc1ccccc1"}

_LOC = r"\d+[a-z]?'?"
_LOCS = rf"{_LOC}(?:,{_LOC})*"
_HYDRO_RE = re.compile(rf"(?P<locs>{_LOCS})-(?P<mult>di|tetra|hexa|octa|deca|dodeca)hydro-?")
_BRIDGE_RE = re.compile(rf"(?P<a>{_LOC}),(?P<b>{_LOC})-(?P<kind>methano|ethano|propano|epoxy|etheno)")
_SUBST_RE = re.compile(rf"(?P<locs>{_LOCS})-(?P<mult>di|tri|tetra)?(?P<sub>" +
                       "|".join(sorted((re.escape(k) for k in _SUBST), key=len, reverse=True)) + r")-?")
_INDICATED_RE = re.compile(rf"{_LOC}h-")
_SUFFIX_RE = re.compile(rf"-(?P<locs>{_LOCS})(?:\(\d+h\))?-(?P<mult>di|tri)?(?P<suffix>one|ol|carboxylate|carboxylic\s*acid)$")
_ESTER_RE = re.compile(r"^(?P<mult>di|tri)?(?P<alkyl>tert-butyl|methyl|ethyl|propyl|benzyl)\s+")


def locant_number(loc: str) -> int:
    m = re.fullmatch(r"(\d+)([a-z]?)'?", loc)
    if not m:
        raise ValueError(loc)
    return int(m.group(1)) * (100 if m.group(2) else 1) + (ord(m.group(2)) - 96 if m.group(2) else 0)


def _order(loc: str) -> tuple[int, int]:
    m = re.fullmatch(r"(\d+)([a-z]?)'?", loc)
    return (int(m.group(1)), ord(m.group(2)) - 96 if m and m.group(2) else 0) if m else (10**6, 0)


def parse_fused(body: str) -> tuple[str, dict[str, str]] | None:
    """(SMILES with locant map numbers, map number -> locant) for a fused, hydro-prefixed, bridged name; None outside
    the grammar. `body` is the name without its stereodescriptors, lower case."""
    try:
        from rdkit import Chem
    except ImportError:  # pragma: no cover
        return None
    text = body.strip()
    ester_alkyl, ester_mult = None, 1
    m = _ESTER_RE.match(text)
    if m:
        ester_alkyl, ester_mult = _ESTER_ALKYL[m.group("alkyl")], _MULT[m.group("mult") or ""]
        text = text[m.end():]
    text = text.replace(" ", "")
    parent_name = next((p for p in sorted(_PARENTS, key=len, reverse=True) if p in text), None)
    if parent_name is None:
        return None
    head, tail = text.split(parent_name, 1)
    suffix = None
    if tail:
        sm = _SUFFIX_RE.fullmatch(tail)
        if not sm:
            return None
        suffix = (sm.group("locs").split(","), _MULT[sm.group("mult") or ""], sm.group("suffix").replace(" ", ""))
        if len(suffix[0]) != suffix[1]:
            return None
    hydro: list[str] = []
    bridges: list[tuple[str, str, str]] = []
    subs: list[tuple[str, str, int]] = []
    pos = 0
    head = head.rstrip("-")
    while pos < len(head):
        if head[pos] == "-":
            pos += 1
            continue
        for regex in (_HYDRO_RE, _BRIDGE_RE, _SUBST_RE, _INDICATED_RE):
            mm = regex.match(head, pos)
            if mm:
                break
        else:
            return None
        if regex is _HYDRO_RE:
            locs = mm.group("locs").split(",")
            if len(locs) != _HYDRO[mm.group("mult")]:
                return None
            hydro += locs
        elif regex is _BRIDGE_RE:
            bridges.append((mm.group("a"), mm.group("b"), mm.group("kind")))
        elif regex is _SUBST_RE:
            locs = mm.group("locs").split(",")
            if len(locs) != _MULT[mm.group("mult") or ""]:
                return None
            frag, order = _SUBST[mm.group("sub")]
            subs += [(loc, frag, order) for loc in locs]
        pos = mm.end()

    elements, bonds = _PARENTS[parent_name]
    elements = dict(elements)
    bonds = list(bonds)
    # Bridges: numbered on from the parent's highest numeric locant, the bridge at the higher bridgehead first.
    next_number = max(int(re.match(r"\d+", k).group(0)) for k in elements) + 1
    unsaturated_bridge: list[str] = []
    bridgeheads: set[str] = set()
    for a, b, kind in sorted(bridges, key=lambda t: max(_order(t[0]), _order(t[1])), reverse=True):
        if a not in elements or b not in elements:
            return None
        high, low = (a, b) if _order(a) > _order(b) else (b, a)
        path = [high]
        for el in _BRIDGES[kind]:
            loc = str(next_number)
            next_number += 1
            elements[loc] = el
            path.append(loc)
            if kind == "etheno":
                unsaturated_bridge.append(loc)
        path.append(low)
        bonds += list(zip(path, path[1:]))
        bridgeheads |= {a, b}
    if any(loc not in elements for loc in hydro) or any(loc not in elements for loc, _, _ in subs):
        return None
    ketones = suffix[0] if suffix and suffix[2] == "one" else []
    bridge_atoms = set(elements) - set(_PARENTS[parent_name][0])
    saturated = set(hydro) | bridgeheads | set(ketones) | (bridge_atoms - set(unsaturated_bridge))
    saturated |= {k for k, el in elements.items() if el in ("O", "S")}
    candidates = [k for k, el in elements.items() if k not in saturated and el in ("C", "N")]
    pairs = _matching(candidates, bonds, required={k for k in candidates if elements[k] == "C"})
    if pairs is None:
        return None

    rw = Chem.RWMol()
    index: dict[str, int] = {}
    for loc, el in elements.items():
        atom = Chem.Atom(Chem.GetPeriodicTable().GetAtomicNumber(el))
        atom.SetAtomMapNum(locant_number(loc))
        index[loc] = rw.AddAtom(atom)
    double = {frozenset(p) for p in pairs}
    for a, b in bonds:
        rw.AddBond(index[a], index[b], Chem.BondType.DOUBLE if frozenset((a, b)) in double else Chem.BondType.SINGLE)

    def attach(loc: str, frag: str, order: int) -> None:
        piece = Chem.MolFromSmiles(frag)
        offset = rw.GetNumAtoms()
        for atom in piece.GetAtoms():
            rw.AddAtom(atom)
        for bnd in piece.GetBonds():
            rw.AddBond(bnd.GetBeginAtomIdx() + offset, bnd.GetEndAtomIdx() + offset, bnd.GetBondType())
        rw.AddBond(index[loc], offset, Chem.BondType.DOUBLE if order == 2 else Chem.BondType.SINGLE)

    if suffix:
        locs, _, kind = suffix
        if kind == "carboxylate" and (ester_alkyl is None or ester_mult != len(locs)):
            return None
        for loc in locs:
            if loc not in index:
                return None
            if kind == "one":
                attach(loc, "O", 2)
            elif kind == "ol":
                attach(loc, "O", 1)
            elif kind == "carboxylate":
                attach(loc, f"C(=O)O{ester_alkyl}", 1)
            else:
                attach(loc, "C(=O)O", 1)
    elif ester_alkyl is not None:
        return None
    for loc, frag, order in subs:
        attach(loc, frag, order)
    mol = rw.GetMol()
    try:
        Chem.SanitizeMol(mol)
    except Exception:  # noqa: BLE001 - an impossible valence: the name is outside the grammar or wrong
        return None
    labels = {str(locant_number(loc)): loc for loc in elements}
    return Chem.MolToSmiles(mol), labels


def _matching(nodes: list[str], bonds: list[tuple[str, str]], required: set[str]) -> list[tuple[str, str]] | None:
    """Double bonds: a matching on the unsaturated atoms that covers every required one (small graphs: backtracking)."""
    allowed = set(nodes)
    adj: dict[str, list[str]] = {n: [] for n in nodes}
    for a, b in bonds:
        if a in allowed and b in allowed:
            adj[a].append(b)
            adj[b].append(a)
    order = sorted(nodes, key=lambda n: len(adj[n]))

    def solve(free: set[str]) -> list[tuple[str, str]] | None:
        pending = [n for n in order if n in free]
        if not pending:
            return []
        n = pending[0]
        for m in adj[n]:
            if m in free:
                rest = solve(free - {n, m})
                if rest is not None:
                    return [(n, m), *rest]
        if n not in required:  # a nitrogen may stay single-bonded (it carries the hydrogen)
            return solve(free - {n})
        return None

    return solve(set(nodes))


__all__ = ["locant_number", "parse_fused"]
