"""Gives the patches of an OpenFOAM mesh their type. Standard library only; runs inside the isolated environment.

    python foam_boundary.py constant/polyMesh/boundary types.json

gmshToFoam makes every patch a plain one. types.json maps names to types ("wall", "symmetry"); a patch that is not in it
stays as it is. A name that is not in the mesh is an error, because the solver would silently run without it.
"""

import json
import re
import sys


def main(path: str, types_path: str) -> None:
    with open(types_path, encoding="utf-8") as fh:
        types = json.load(fh)
    with open(path, encoding="utf-8") as fh:
        text = fh.read()
    for name, kind in types.items():
        block = re.compile(r"(^[ \t]*" + re.escape(name) + r"\s*\{[^}]*?\btype\s+)\w+(\s*;)", re.MULTILINE)
        text, count = block.subn(lambda m, k=kind: m.group(1) + k + m.group(2), text)  # type: ignore[misc]
        if count != 1:
            raise SystemExit(f"the mesh has no patch {name}")
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(text)


if __name__ == "__main__":
    main(*sys.argv[1:3])
