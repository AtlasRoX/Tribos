"""Builds the resolved geometry with CadQuery and measures it. Runs inside the isolated environment.

    python build_cad.py geometry.json

geometry.json holds {"variants": [{"label": ..., "parts": [...]}, ...]} in metres; the first variant is the design, the
others are the same design with one parameter changed. For the design the driver writes one STEP and one STL file per
part, assembly.step for several parts, and drawings. cad.json gets what was measured: facts only. Whether they are good
enough is decided by tribos.verify.physical on the host.

CAD kernels work in millimetres, so lengths are converted here and measurements are converted back to SI.
"""

import json
import math
import sys
from typing import Any

import cadquery as cq
from OCP.BRepCheck import BRepCheck_Analyzer
from OCP.BRepExtrema import BRepExtrema_DistShapeShape

MM = 1000.0
STL_TOLERANCE_MM = 0.05
STL_ANGLE = 0.15
AXES = {"x": (1.0, 0.0, 0.0), "y": (0.0, 1.0, 0.0), "z": (0.0, 0.0, 1.0)}


def mm(values: Any) -> tuple[float, ...]:
    return tuple(float(v) * MM for v in values)


def cylinder(diameter: float, height: float, at: tuple[float, ...], axis: str) -> Any:
    return cq.Workplane(cq.Solid.makeCylinder(diameter * MM / 2, height * MM, cq.Vector(*at), cq.Vector(*AXES[axis])))


def solid_of(feature: dict[str, Any]) -> Any:
    at = mm(feature["at"])
    if feature["kind"] == "box":
        return cq.Workplane(cq.Solid.makeBox(*mm(feature["size"]), cq.Vector(*at)))
    if feature["kind"] == "cylinder":
        return cylinder(feature["diameter"], feature["height"], at, feature["axis"])
    plane = {"z": "XY", "x": "YZ", "y": "ZX"}[feature["axis"]]
    outline = cq.Workplane(plane, origin=at).polyline([mm(p) for p in feature["points"]]).close()
    return outline.extrude(feature["height"] * MM)


def hole_tool(feature: dict[str, Any], box: Any) -> Any:
    """The cylinder a hole removes. A through hole's reaches past the part on both sides."""
    at = list(mm(feature["at"]))
    along = "xyz".index(feature["axis"])
    if feature["through"]:
        low, high = ((box.xmin, box.xmax), (box.ymin, box.ymax), (box.zmin, box.zmax))[along]
        margin = 1.0 + (high - low) * 0.1
        at[along] = low - margin
        return cylinder(feature["diameter"], (high - low + 2 * margin) / MM, tuple(at), feature["axis"])
    depth = feature["depth"] * MM
    if feature["direction"] == "-":
        at[along] -= depth
    return cylinder(feature["diameter"], feature["depth"], tuple(at), feature["axis"])


def build(part: dict[str, Any]) -> tuple[Any, list[dict[str, Any]]]:
    """The part's shape, placed, and what every hole removed."""
    work: Any = None
    holes: list[dict[str, Any]] = []
    for feature in part["features"]:
        kind = feature["kind"]
        if kind in ("box", "cylinder", "extrusion"):
            tool = solid_of(feature)
            if work is None:
                work = tool
            elif feature["op"] == "add":
                work = work.union(tool)
            elif feature["op"] == "cut":
                work = work.cut(tool)
            else:
                work = work.intersect(tool)
        elif kind == "hole":
            before = work.val().Volume()
            work = work.cut(hole_tool(feature, work.val().BoundingBox()))
            holes.append({"name": feature["name"], "removed_volume_m3": (before - work.val().Volume()) / MM**3})
        elif kind == "fillet":
            work = work.edges(None if feature["edges"] == "all" else feature["edges"]).fillet(feature["radius"] * MM)
        elif kind == "chamfer":
            work = work.edges(None if feature["edges"] == "all" else feature["edges"]).chamfer(feature["length"] * MM)
        elif kind == "shell":
            faces = work.faces(feature["open"][0])
            for selector in feature["open"][1:]:
                faces = faces.add(work.faces(selector))
            work = faces.shell(-feature["thickness"] * MM)
    shape = work.val()
    for turn in part["rotate"]:
        shape = shape.rotate(cq.Vector(0, 0, 0), cq.Vector(*AXES[turn["axis"]]), turn["angle"])
    return shape.translate(cq.Vector(*mm(part["translate"]))), holes


def measure(shape: Any) -> dict[str, Any]:
    solids = shape.Solids()
    box = shape.BoundingBox()
    shells = shape.Shells()
    return {
        "valid": bool(BRepCheck_Analyzer(shape.wrapped).IsValid()),
        "solids": len(solids),
        "closed": bool(shells) and all(s.wrapped.Closed() for s in shells),
        "volume_m3": shape.Volume() / MM**3,
        "area_m2": shape.Area() / MM**2,
        "bbox_m": [[box.xmin / MM, box.ymin / MM, box.zmin / MM], [box.xmax / MM, box.ymax / MM, box.zmax / MM]],
        "centre_m": [c / MM for c in shape.Center().toTuple()],
        "faces": len(shape.Faces()),
    }


def round_trip(shape: Any, path: str) -> dict[str, Any]:
    """Write a STEP file, read it back and measure what came back."""
    cq.exporters.export(cq.Workplane(shape), path, exportType="STEP")
    again = cq.importers.importStep(path)
    solids = [s for v in again.vals() for s in v.Solids()]
    return {"solids": len(solids), "volume_m3": sum(s.Volume() for s in solids) / MM**3,
            "valid": bool(solids) and all(BRepCheck_Analyzer(s.wrapped).IsValid() for s in solids)}


def pairs(names: list[str], shapes: list[Any]) -> list[dict[str, Any]]:
    """The common volume and the distance of every two parts."""
    out = []
    for i, a in enumerate(shapes):
        for j in range(i + 1, len(shapes)):
            distance = BRepExtrema_DistShapeShape(a.wrapped, shapes[j].wrapped)
            common = a.intersect(shapes[j])
            volume = sum(s.Volume() for s in common.Solids()) if common is not None else 0.0
            out.append({"parts": [names[i], names[j]], "overlap_m3": volume / MM**3,
                        "distance_m": distance.Value() / MM if distance.IsDone() else None})
    return out


def draw(shape: Any) -> None:
    for name, direction in (("top", (0, 0, 1)), ("front", (0, -1, 0)), ("right", (1, 0, 0)), ("iso", (1, -1, 1))):
        cq.exporters.export(cq.Workplane(shape), f"{name}.svg", opt={
            "projectionDir": direction, "showAxes": False, "showHidden": name != "iso", "width": 600, "height": 450,
            "marginLeft": 30, "marginTop": 30,
        })


def main(path: str) -> None:
    with open(path, encoding="utf-8") as fh:
        variants = json.load(fh)["variants"]
    report: dict[str, Any] = {"kernel": f"CadQuery {cq.__version__}", "parts": [], "pairs": [], "rebuilds": []}
    names: list[str] = []
    shapes: list[Any] = []
    for part in variants[0]["parts"]:
        shape, holes = build(part)
        name = part["name"]
        facts = {"name": name, **measure(shape), "holes": holes, "step": round_trip(shape, f"{name}.step")}
        cq.exporters.export(cq.Workplane(shape), f"{name}.stl", exportType="STL", tolerance=STL_TOLERANCE_MM,
                            angularTolerance=STL_ANGLE)
        report["parts"].append(facts)
        names.append(name)
        shapes.append(shape)
    report["pairs"] = pairs(names, shapes)
    whole = shapes[0] if len(shapes) == 1 else cq.Compound.makeCompound(shapes)
    if len(shapes) > 1:
        cq.exporters.export(cq.Workplane(whole), "assembly.step", exportType="STEP")
    try:
        draw(whole)
    except Exception as exc:  # noqa: BLE001 - a drawing is for the reader; the measurements stand without it
        report["drawing_error"] = f"{type(exc).__name__}: {exc}"[:300]
    for variant in variants[1:]:
        outcome: dict[str, Any] = {"label": variant["label"], "parts": []}
        try:
            for part in variant["parts"]:
                shape, _ = build(part)
                outcome["parts"].append({"name": part["name"], **measure(shape),
                                         "step": round_trip(shape, "rebuild.tmp.stp")})
        except Exception as exc:  # noqa: BLE001 - a rebuild that fails is a finding, not a crash
            outcome["error"] = f"{type(exc).__name__}: {exc}"[:300]
        report["rebuilds"].append(outcome)
    if not all(math.isfinite(p["volume_m3"]) for p in report["parts"]):
        report["error"] = "the kernel returned a volume that is not a number"
    with open("cad.json", "w", encoding="utf-8") as fh:
        json.dump(report, fh, allow_nan=True)


if __name__ == "__main__":
    main(sys.argv[1])
