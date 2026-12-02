#!/usr/bin/env python3
"""Generate Willis's NSF part set (sim #255) for FWDCenterLabSivaPool.

The scene YAML is authoritative; this script is how its NSF block and the two
prism meshes were produced, so they can be regenerated and checked
(`tests/unit/test_nsf_part_set.py` does).  Nothing here reads nsf_blocks.stl:
the numbers are the parsed dimensions in issue #255 and the geometry is built
from primitives and from a mesh generated out of those dimensions.

    python scripts/make_nsf_parts.py            # print the YAML block
    python scripts/make_nsf_parts.py --write    # splice it into the Pool scene
                                                # and (re)write the two meshes
"""

from __future__ import annotations

import argparse
import math
import pathlib
import re
import sys

_ROOT = pathlib.Path(__file__).resolve().parents[1]
_SCENES = _ROOT / "scenes"
POOL = _SCENES / "FWDCenterLabSivaPool.yaml"
MESH_DIR = _SCENES / "meshes"

# ── The design table (issue #255, parsed 2026-11-30, millimetres) ───────────
SIDE = 0.049                  # block side; right-isosceles legs; cylinder diameter
RADIUS = SIDE / 2             # 24.5 mm
BORE_R = 0.015                # Ø30 through hole, vertical
SHORT_BY = 0.0002             # 0.1 mm at each end, as the #212 holed parts (D1/D3)
SEGMENTS = 16
TALL_70, TALL_90 = 0.070, 0.090

BLOCK, ROUND, TRI = "block", "cylinder", "triangle"

#: id: (shape, height m, holed, real volume cm3 from the STL table)
DESIGNS = {
    "NSF-CYL70":   (ROUND, TALL_70, False, 131.9),
    "NSF-CYL70-H": (ROUND, TALL_70, True,   82.5),
    "NSF-BLK70":   (BLOCK, TALL_70, False, 168.1),
    "NSF-BLK70-H": (BLOCK, TALL_70, True,  118.6),
    "NSF-TRI70":   (TRI,   TALL_70, False,  84.0),
    "NSF-CYL90":   (ROUND, TALL_90, False, 169.7),
    "NSF-CYL90-H": (ROUND, TALL_90, True,  106.1),
    "NSF-BLK90":   (BLOCK, TALL_90, False, 216.1),
    "NSF-BLK90-H": (BLOCK, TALL_90, True,  152.5),
    "NSF-TRI90":   (TRI,   TALL_90, False, 108.0),
}

#: PROVISIONAL family colours, pending Willis (owner, 2026-12-01): one per shape
#: family.  Chosen to be far (CIELAB dE76 >= 25, see tests) from the four PART
#: colours, the pool's red/blue/grey/cream and each other.
COLOURS = {
    ROUND: (0.490, 0.250, 0.600, 1.0),    # violet
    BLOCK: (0.080, 0.560, 0.580, 1.0),    # teal
    TRI:   (0.850, 0.250, 0.500, 1.0),    # magenta-pink
}

#: MEASURED masses (#256): Willis's print weights, printed PLA, weighed
#: 2026-11-30 (weights_and_rules.xlsx, gitignored; SHA-256 and the per-value
#: provenance are in scenes/mass_provenance.json).  Owner mapping, 2026-12-02:
#: "short" = 70 mm, "tall" = 90 mm.  id: (spreadsheet item, its label, grams).
#: The body's inertia is MuJoCo's (or scene_compiler's) from the geometry at
#: one uniform density: an assumption, since real infill is not uniform.
MEASURED_G = {
    "NSF-BLK90":   (1, "tall square block solid", 51.97),
    "NSF-BLK90-H": (2, "tall square block hole", 47.08),
    "NSF-BLK70":   (3, "short square block solid", 44.91),
    "NSF-BLK70-H": (4, "short square block hole", 41.09),
    "NSF-CYL90":   (5, "tall cylinder solid", 42.89),
    "NSF-CYL90-H": (6, "tall cylinder hole", 38.63),
    "NSF-CYL70":   (7, "short cylinder solid", 35.54),
    "NSF-CYL70-H": (8, "short cylinder hole", 30.78),
    "NSF-TRI90":   (9, "tall triangle solid", 32.34),
    "NSF-TRI70":   (10, "short triangle solid", 26.29),
}


def mass_kg(design: str) -> float:
    return round(MEASURED_G[design][2] / 1000, 5)


def friction_for(shape: str) -> tuple:
    return (0.75 if shape == ROUND else 0.8, 0.01, 0.001)


def restitution_for(shape: str) -> float:
    return 0.03 if shape == ROUND else 0.05


# ── Slots: parked on the floor outside the arm's reach (#212 pattern) ───────
#: Blocks and triangles at y = +1.35 (one row beyond the PART blocks at +1.15),
#: cylinders at y = -1.35 (beyond the PART cylinders at -1.15); x step 0.2 m.
#: Everything is more than 1.3 m from the shoulder.
PARK = {
    "NSF-BLK70":   (0.15, 1.35), "NSF-BLK70-H": (0.35, 1.35),
    "NSF-BLK90":   (0.55, 1.35), "NSF-BLK90-H": (0.75, 1.35),
    "NSF-TRI70":   (0.95, 1.35), "NSF-TRI90":   (1.15, 1.35),
    "NSF-CYL70":   (0.15, -1.35), "NSF-CYL70-H": (0.35, -1.35),
    "NSF-CYL90":   (0.55, -1.35), "NSF-CYL90-H": (0.75, -1.35),
}


def mesh_path(design: str) -> str:
    return f"meshes/{design.lower().replace('-', '_')}.obj"


def _f(v: float) -> str:
    """Compact, stable number text (7 decimals, trailing zeros dropped)."""
    s = f"{v:.7f}".rstrip("0").rstrip(".")
    return "0.0" if s in ("", "-0") else (s if "." in s else s + ".0")


def _q(angle: float) -> list:
    return [math.cos(angle / 2), 0.0, 0.0, math.sin(angle / 2)]


def _ring(r_in: float, r_out: float, height: float) -> list:
    """SEGMENTS boxes between flats at r_in and r_out (a 16-sided ring); every
    other one stops SHORT_BY short, as in the #212 holed parts."""
    depth = r_out - r_in
    width = 2.0 * r_out * math.tan(math.pi / SEGMENTS)
    out = []
    for i in range(SEGMENTS):
        a = 2.0 * math.pi * i / SEGMENTS
        rc = r_in + depth / 2
        out.append({"size": [depth, width, height if i % 2 == 0 else height - SHORT_BY],
                    "pos": [rc * math.cos(a), rc * math.sin(a), 0.0], "quat": _q(a)})
    return out


def holed_cylinder_parts(height: float) -> list:
    return _ring(BORE_R, RADIUS, height)


def holed_block_parts(height: float) -> list:
    wall = RADIUS - BORE_R                       # 9.5 mm
    centre = BORE_R + wall / 2
    # Opening corners of the square bore are at BORE_R * sqrt(2) = 21.2 mm; the
    # ring that rounds it reaches just past them.
    ring_out = 0.0217
    unit = [1.0, 0.0, 0.0, 0.0]
    walls = [
        {"size": [SIDE, wall, height], "pos": [0.0, centre, 0.0], "quat": unit},
        {"size": [SIDE, wall, height], "pos": [0.0, -centre, 0.0], "quat": unit},
        {"size": [wall, 2 * BORE_R, height - SHORT_BY], "pos": [centre, 0.0, 0.0], "quat": unit},
        {"size": [wall, 2 * BORE_R, height - SHORT_BY], "pos": [-centre, 0.0, 0.0], "quat": unit},
    ]
    return walls + _ring(BORE_R, ring_out, height - SHORT_BY)


def _part_line(p: dict) -> str:
    return ("        - {kind: box, size: [%s], pos: [%s], quat_wxyz: [%s]}" % (
        ", ".join(_f(v) for v in p["size"]), ", ".join(_f(v) for v in p["pos"]),
        ", ".join(_f(v) for v in p["quat"])))


def object_yaml(design: str) -> str:
    shape, height, holed, _volume = DESIGNS[design]
    x, y = PARK[design]
    rgba = ", ".join(_f(v) for v in COLOURS[shape])
    fr = ", ".join(_f(v) for v in friction_for(shape))
    lines = [f"  # {design}: {shape}, {height * 1000:.0f} mm"
             f"{', through hole' if holed else ', solid'}"
             f" -- provisional {'violet' if shape == ROUND else 'teal' if shape == BLOCK else 'magenta'}"
             f"; mass measured (#256, item {MEASURED_G[design][0]})"]
    lines.append(f"  - id: {design}")
    if shape == TRI:
        lines.append(f"    geometry: {{kind: mesh, path: {mesh_path(design)}}}")
    elif not holed and shape == BLOCK:
        lines.append(f"    geometry: {{kind: box, size: [{_f(SIDE)}, {_f(SIDE)}, {_f(height)}]}}")
    elif not holed:
        lines.append(f"    geometry: {{kind: cylinder, radius: {_f(RADIUS)}, length: {_f(height)}}}")
    else:
        parts = holed_block_parts(height) if shape == BLOCK else holed_cylinder_parts(height)
        lines.append("    geometry:")
        lines.append("      kind: compound")
        lines.append("      parts:")
        lines.extend(_part_line(p) for p in parts)
    lines.append(f"    pose: {{position: [{_f(x)}, {_f(y)}, {_f(height / 2)}], "
                 f"orientation_wxyz: [1.0, 0.0, 0.0, 0.0]}}")
    lines.append(f"    material: {{rgba: [{rgba}], roughness: 0.85}}")
    lines.append(f"    physics: {{dynamic: true, collision: true, mass: {_f(mass_kg(design))},")
    lines.append(f"              friction: [{fr}], restitution: {_f(restitution_for(shape))}}}")
    lines.append("    tracked: true")
    lines.append(f"    semantic_class: {'cylinder' if shape == ROUND else 'block' if shape == BLOCK else 'prism'}")
    lines.append("    tags: [pool, part-set, nsf, manipulable, pickable]")
    return "\n".join(lines)


BEGIN = "  # >>> NSF PARTS (generated by scripts/make_nsf_parts.py; YAML is authoritative) >>>"
END = "  # <<< NSF PARTS <<<"


def yaml_block() -> str:
    return "\n\n".join([BEGIN] + [object_yaml(d) for d in DESIGNS] + [END])


# ── The two prism meshes ────────────────────────────────────────────────────
RELIEF = 0.0003               # 0.3 mm corner relief on the prism's two ends (see below)


def _relieved_triangle() -> list:
    """The 49 mm right-isosceles triangle, counter-clockwise from +z, with each of
    its three corners cut off by RELIEF along both edges: a hexagon.

    WHY: MuJoCo's plane-versus-convex-mesh contact gives a three-cornered flat end
    only TWO contacts, so a prism standing on the floor rocks on them and creeps
    (measured: 11 mm in 30 s in a bare model, 0.9 mm in the pool scene).  With six
    corners it gets three contacts and rests (0.2 mm settle, then still).  The cut
    is 0.3 mm: the bounding box shrinks by 0.21 mm (limit 0.5), the volume by
    0.02 %.  Against a board (a box) the plain triangle was already stable."""
    a = SIDE / 2
    tri = [(-a, -a), (a, -a), (-a, a)]
    out = []
    for i, (x, y) in enumerate(tri):
        px, py = tri[(i - 1) % 3]
        nx, ny = tri[(i + 1) % 3]
        for qx, qy in ((px, py), (nx, ny)):      # toward the previous, then the next
            d = math.hypot(qx - x, qy - y)
            out.append((x + RELIEF * (qx - x) / d, y + RELIEF * (qy - y) / d))
    return out


def prism_vertices(height: float) -> list:
    """Right-isosceles prism, right angle at (-a, -a), both ends relieved (above),
    centred on its bounding box so the object origin is the box centre like every
    other part.  Bottom ring first (counter-clockwise from +z), then the top."""
    ring = _relieved_triangle()
    cx = (min(x for x, _ in ring) + max(x for x, _ in ring)) / 2
    cy = (min(y for _, y in ring) + max(y for _, y in ring)) / 2
    ring = [(x - cx, y - cy) for x, y in ring]
    h = height / 2
    return [(x, y, -h) for x, y in ring] + [(x, y, h) for x, y in ring]


def prism_faces() -> list:
    """1-based, outward (counter-clockwise from outside) triangles."""
    n = 6
    bottom = [(1, k + 1, k) for k in range(2, n)]                    # fan, normal -z
    top = [(n + 1, n + k + 1, n + k + 2) for k in range(1, n - 1)]       # fan, normal +z
    sides = []
    for k in range(n):
        a, b = k + 1, (k + 1) % n + 1
        sides += [(a, b, n + b), (a, n + b, n + a)]
    return bottom + top + sides


def obj_text(design: str) -> str:
    _, height, _, volume = DESIGNS[design]
    lines = [
        f"# {design}: right-isosceles triangular prism, legs {SIDE * 1000:.0f} mm, "
        f"height {height * 1000:.0f} mm, metres.",
        "# GENERATED by scripts/make_nsf_parts.py from the dimensions in sim issue #255",
        "# (sim truth for Willis's NSF set, 2026-11-30). It is NOT nsf_blocks.stl and holds",
        "# nothing of it. Convex, so MuJoCo's convex-hull collision is exact; each corner",
        f"# is cut {RELIEF * 1000:.1f} mm so a plane contact gets three points (see _relieved_triangle).",
        "# Origin: centre of the bounding box. Axes: x, y in the triangle's plane, z up.",
    ]
    lines += [f"v {_f(x)} {_f(y)} {_f(z)}" for x, y, z in prism_vertices(height)]
    lines += [f"f {a} {b} {c}" for a, b, c in prism_faces()]
    return "\n".join(lines) + "\n"


def write(pool: pathlib.Path = POOL, mesh_dir: pathlib.Path = MESH_DIR) -> None:
    mesh_dir.mkdir(exist_ok=True)
    for design, (shape, *_rest) in DESIGNS.items():
        if shape == TRI:
            (mesh_dir / pathlib.Path(mesh_path(design)).name).write_text(obj_text(design))
    text = pool.read_text()
    block = yaml_block()
    if BEGIN in text:
        text = re.sub(re.escape(BEGIN) + r".*?" + re.escape(END), lambda _m: block, text,
                      flags=re.S)
    else:
        marker = "  # ───────────────────────────────────────────────────────────────────────────\n  # THE BOARD STARTS EMPTY."
        if marker not in text:
            raise SystemExit("anchor 'THE BOARD STARTS EMPTY' not found in the Pool scene")
        text = text.replace(marker, block + "\n\n" + marker, 1)
    pool.write_text(text)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--write", action="store_true")
    args = ap.parse_args(argv)
    if args.write:
        write()
        print(f"wrote {POOL} and {MESH_DIR}")
    else:
        print(yaml_block())
    return 0


if __name__ == "__main__":
    sys.exit(main())
