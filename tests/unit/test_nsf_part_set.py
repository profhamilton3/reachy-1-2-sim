"""sim #255: Willis's NSF part set (nsf_blocks.stl), ten parts, in FWDCenterLabSivaPool.

The table below is copied from issue #255, not from the YAML, so the scene is
checked against the specification and not against itself.  Nothing here reads
nsf_blocks.stl: it is not committed.  Holed parts are compound primitives, the
two triangular prisms are a mesh generated from their dimensions.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import pathlib
import sys

import pytest

_ROOT = pathlib.Path(__file__).resolve().parents[2]
for _p in (_ROOT, _ROOT / "native_mujoco", _ROOT / "scripts"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from placement import cells_from_scene, pool_ids, shoulder_distance  # noqa: E402
from scene_io import (SceneLoadError, compound_bounds, load_scene,  # noqa: E402
                      mesh_bounds, mesh_size, mesh_vertices)
from scene_loader import load_scene as validate_scene  # noqa: E402

import make_nsf_parts as G  # noqa: E402

_SCENES = _ROOT / "scenes"
FAMILY = _SCENES / "FWDCenterLabSivaPool.yaml"
BLACK = _SCENES / "FWDCenterLabSivaPoolBlack.yaml"
RANDOM = _SCENES / "FWDCenterLabSivaPoolRandom.yaml"

BLOCK, ROUND, TRI = "block", "cylinder", "triangle"
SIDE, HOLE_D = 0.049, 0.030

#: id: (shape, height m, holed, volume cm3)   -- issue #255's table, in order
DESIGNS = {
    "NSF-CYL70":   (ROUND, 0.070, False, 131.9),
    "NSF-CYL70-H": (ROUND, 0.070, True,   82.5),
    "NSF-BLK70":   (BLOCK, 0.070, False, 168.1),
    "NSF-BLK70-H": (BLOCK, 0.070, True,  118.6),
    "NSF-TRI70":   (TRI,   0.070, False,  84.0),
    "NSF-CYL90":   (ROUND, 0.090, False, 169.7),
    "NSF-CYL90-H": (ROUND, 0.090, True,  106.1),
    "NSF-BLK90":   (BLOCK, 0.090, False, 216.1),
    "NSF-BLK90-H": (BLOCK, 0.090, True,  152.5),
    "NSF-TRI90":   (TRI,   0.090, False, 108.0),
}
NSF_IDS = list(DESIGNS)
OLD_PART_COLOURS = {(0.812, 0.627, 0.137), (0.784, 0.353, 0.090),
                    (0.306, 0.604, 0.204), (0.420, 0.510, 0.600)}
TOL = 0.0005                                    # 0.5 mm, the owner's tolerance


def _by_id(doc):
    return {o["id"]: o for o in doc["objects"]}


@pytest.fixture(scope="module")
def doc():
    return load_scene(FAMILY)


@pytest.fixture(scope="module")
def parts(doc):
    objects = _by_id(doc)
    return {oid: objects[oid] for oid in NSF_IDS}


def _bounds(obj):
    geo = obj["geometry"]
    if geo["kind"] == "compound":
        return compound_bounds(geo)
    if geo["kind"] == "mesh":
        return mesh_bounds(geo)
    if geo["kind"] == "box":
        h = [s / 2 for s in geo["size"]]
        return tuple(-v for v in h), tuple(h)
    r, h = geo["radius"], geo["length"] / 2
    return (-r, -r, -h), (r, r, h)


def _size(obj):
    lo, hi = _bounds(obj)
    return tuple(b - a for a, b in zip(lo, hi))


def _compile(obj, extra=""):
    from scene_compiler import compile_scene
    return compile_scene({"objects": [obj]}).replace(
        "<worldbody>", f'<worldbody><geom type="plane" size="2 2 0.1"/>{extra}')


def _hit_fn(obj):
    """hit(x, y): does a vertical ray through (x, y) strike the part?"""
    mujoco = pytest.importorskip("mujoco")
    import numpy as np
    from scene_compiler import compile_scene
    model = mujoco.MjModel.from_xml_string(
        compile_scene({"objects": [dict(obj, pose={"position": [0, 0, 0.5]})]}))
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    geomid = np.zeros(1, dtype=np.int32)
    return lambda x, y: mujoco.mj_ray(model, data, np.array([x, y, 1.0]),
                                      np.array([0.0, 0.0, -1.0]), None, 1, -1, geomid) >= 0


def _lab(rgb):
    """sRGB (0..1) to CIELAB, D65."""
    def lin(c):
        return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4
    r, g, b = (lin(c) for c in rgb[:3])
    x = (0.4124 * r + 0.3576 * g + 0.1805 * b) / 0.95047
    y = 0.2126 * r + 0.7152 * g + 0.0722 * b
    z = (0.0193 * r + 0.1192 * g + 0.9505 * b) / 1.08883

    def f(t):
        return t ** (1 / 3) if t > 216 / 24389 else (24389 / 27 * t + 16) / 116
    fx, fy, fz = f(x), f(y), f(z)
    return 116 * fy - 16, 500 * (fx - fy), 200 * (fy - fz)


def _de(a, b):
    return math.dist(_lab(a), _lab(b))


# ── The ten parts ───────────────────────────────────────────────────────────

class TestTheTenParts:
    def test_exactly_these_ten_are_declared_and_tagged(self, doc):
        tagged = sorted(o["id"] for o in doc["objects"] if "nsf" in o.get("tags", []))
        assert tagged == sorted(NSF_IDS)
        assert sorted(o["id"] for o in doc["objects"] if o["id"].startswith("NSF")) == sorted(NSF_IDS)

    def test_the_set_joins_the_part_set_and_the_pool(self, doc, parts):
        for oid, obj in parts.items():
            assert {"pool", "part-set", "nsf", "manipulable", "pickable"} <= set(obj["tags"]), oid
        assert set(NSF_IDS) <= set(pool_ids(doc))
        # The sixteen PART objects are all still there.
        assert len([o for o in doc["objects"] if o["id"].startswith("part")]) == 16

    @pytest.mark.parametrize("oid", NSF_IDS)
    def test_footprint_and_height_within_half_a_millimetre(self, parts, oid):
        shape, height, _, _ = DESIGNS[oid]
        sx, sy, sz = _size(parts[oid])
        assert sx == pytest.approx(SIDE, abs=TOL)
        assert sy == pytest.approx(SIDE, abs=TOL)
        assert sz == pytest.approx(height, abs=TOL)
        lo, hi = _bounds(parts[oid])
        centre = [(a + b) / 2 for a, b in zip(lo, hi)]
        assert max(abs(c) for c in centre) < 1e-5, "object origin is the box centre"

    @pytest.mark.parametrize("oid", NSF_IDS)
    def test_geometry_kind_by_design(self, parts, oid):
        shape, _, holed, _ = DESIGNS[oid]
        geo = parts[oid]["geometry"]
        if shape == TRI:
            assert geo["kind"] == "mesh"
        elif holed:
            assert geo["kind"] == "compound"
            assert all(p["kind"] == "box" for p in geo["parts"])
            assert len(geo["parts"]) == (20 if shape == BLOCK else 16)
        else:
            assert geo["kind"] == ("box" if shape == BLOCK else "cylinder")
        assert parts[oid]["semantic_class"] in ("block", "cylinder", "prism")
        assert (parts[oid]["semantic_class"] == "cylinder") == (shape == ROUND)

    @pytest.mark.parametrize("oid", [i for i in NSF_IDS if DESIGNS[i][2]])
    def test_the_hole_is_30_mm_through_and_the_rest_is_solid(self, parts, oid):
        """Ray down the vertical axis at points across the part: nothing within
        the bore, solid just outside it, and solid out to the footprint."""
        shape = DESIGNS[oid][0]
        hit = _hit_fn(parts[oid])
        r_hole = HOLE_D / 2
        for ang in range(0, 360, 15):
            c, s = math.cos(math.radians(ang)), math.sin(math.radians(ang))
            assert not hit(0.0, 0.0)
            assert not hit(0.0145 * c, 0.0145 * s), ang          # inside the bore
            # The bore is a 16-gon with apothem 15 mm, corners at 15.29 mm.
            assert hit(0.0156 * c, 0.0156 * s), ang
            assert hit(0.0235 * c * (1 if shape == ROUND else 0.999),
                       0.0235 * s * (1 if shape == ROUND else 0.999)), ang
            assert not hit(0.0265 * c, 0.0265 * s) or shape == BLOCK, ang

    @pytest.mark.parametrize("oid", [i for i in NSF_IDS if DESIGNS[i][0] != TRI])
    def test_volume_is_close_to_the_stl_volume(self, parts, oid):
        """Grid-sampled with vertical rays (the part is a vertical extrusion)."""
        hit = _hit_fn(parts[oid])
        step = 0.0005
        n = int(round(SIDE / step))
        inside = sum(hit(-SIDE / 2 + (i + 0.5) * step, -SIDE / 2 + (j + 0.5) * step)
                     for i in range(n) for j in range(n))
        volume = inside * step * step * DESIGNS[oid][1] * 1e6          # cm3
        assert volume == pytest.approx(DESIGNS[oid][3], rel=0.03)

    @pytest.mark.parametrize("oid", ["NSF-TRI70", "NSF-TRI90"])
    def test_the_prism_is_a_right_isosceles_triangle_with_49_mm_legs(self, parts, oid):
        """A 49 mm right-isosceles triangle, each corner cut by the 0.3 mm contact
        relief (scripts/make_nsf_parts.py, _relieved_triangle): the legs and the
        height are within the 0.5 mm table tolerance and the area within 0.2 %."""
        verts = mesh_vertices(parts[oid]["geometry"])
        height = DESIGNS[oid][1]
        assert len(verts) == 12                       # a hexagon at each end
        zs = sorted({round(v[2], 7) for v in verts})
        assert zs == pytest.approx([-height / 2, height / 2], abs=1e-7)
        ring = [(v[0], v[1]) for v in verts if v[2] < 0]
        assert len(ring) == 6
        xs, ys = [p[0] for p in ring], [p[1] for p in ring]
        for lo, hi in ((min(xs), max(xs)), (min(ys), max(ys))):
            assert hi - lo == pytest.approx(SIDE, abs=0.0005)
            assert hi - lo < SIDE                          # relieved, never oversize
            assert (hi + lo) / 2 == pytest.approx(0.0, abs=1e-6)      # box-centred
        # the shoelace area is the triangle's, less three small corner cuts
        area = 0.5 * abs(sum(ring[i][0] * ring[(i + 1) % 6][1] - ring[(i + 1) % 6][0] * ring[i][1]
                             for i in range(6)))
        assert area == pytest.approx(SIDE * SIDE / 2, rel=0.002)
        assert area < SIDE * SIDE / 2
        # the top ring is the bottom ring, straight up
        assert sorted((round(v[0], 7), round(v[1], 7)) for v in verts if v[2] > 0) == \
            sorted((round(x, 7), round(y, 7)) for x, y in ring)

    @pytest.mark.parametrize("oid", ["NSF-TRI70", "NSF-TRI90"])
    def test_the_prism_mesh_is_a_closed_outward_solid(self, oid):
        """Every edge is shared by two faces, run in opposite directions, and the
        signed volume is positive (outward winding) and the part's volume."""
        from make_nsf_parts import prism_faces, prism_vertices
        verts = prism_vertices(DESIGNS[oid][1])
        faces = prism_faces()
        edges = {}
        for f in faces:
            for i in range(3):
                e = (f[i], f[(i + 1) % 3])
                assert e not in edges, f"edge {e} used twice in one direction"
                edges[e] = True
        assert all((b, a) in edges for a, b in edges)
        vol = sum(
            sum(c * v for c, v in zip(verts[a - 1], _cross(verts[b - 1], verts[c_ - 1])))
            for a, b, c_ in faces) / 6.0
        assert vol > 0
        assert vol * 1e6 == pytest.approx(DESIGNS[oid][3], rel=0.01)

    def test_masses_are_the_measured_weights(self, parts):
        """#256: Willis's print weights (tests/unit/test_measured_masses.py holds
        the table and the provenance); the 0.270 kg synthetic cap is gone."""
        for oid in DESIGNS:
            assert parts[oid]["physics"]["mass"] == pytest.approx(
                G.MEASURED_G[oid][2] / 1000, abs=1e-9), oid
            assert 0.020 < parts[oid]["physics"]["mass"] < 0.060, oid

    @pytest.mark.parametrize("oid", NSF_IDS)
    def test_physics_and_tracking(self, parts, oid):
        shape = DESIGNS[oid][0]
        phys = parts[oid]["physics"]
        assert phys["dynamic"] is True and phys["collision"] is True
        assert phys["friction"] == pytest.approx([0.75 if shape == ROUND else 0.8, 0.01, 0.001])
        assert parts[oid]["tracked"] is True

    def test_every_object_that_is_not_an_nsf_part_is_what_origin_main_had(self):
        """The Pool file's own objects, read raw from origin/main, are all still
        there, byte-equal as data, in the same order."""
        import subprocess
        import yaml
        old = subprocess.run(["git", "show", "origin/main:scenes/FWDCenterLabSivaPool.yaml"],
                             cwd=_ROOT, capture_output=True, text=True)
        if old.returncode != 0:
            pytest.skip("origin/main is not available in this checkout")
        before = [o for o in yaml.safe_load(old.stdout)["objects"] if o["id"] not in NSF_IDS]
        after = [o for o in yaml.safe_load(FAMILY.read_text())["objects"]
                 if o["id"] not in NSF_IDS]
        # #256 changed only the pool pieces' masses (measured items 11-12).
        measured = {"pool_cyl": 0.02474, "pool_box": 0.02249}
        for o in before:
            stem = o["id"].rsplit("_", 1)[0]
            if stem in measured and o["physics"]["mass"] == 0.05:
                o["physics"]["mass"] = measured[stem]
        assert after == before


# ── Colours ─────────────────────────────────────────────────────────────────

class TestColours:
    def test_one_provisional_colour_per_shape_family(self, parts):
        cols = {}
        for oid, (shape, *_r) in DESIGNS.items():
            cols.setdefault(shape, set()).add(tuple(parts[oid]["material"]["rgba"]))
        assert {s: len(v) for s, v in cols.items()} == {ROUND: 1, BLOCK: 1, TRI: 1}

    def test_the_new_colours_stay_distinct_from_every_existing_one(self, doc, parts):
        new = {tuple(parts[o]["material"]["rgba"]) for o in NSF_IDS}
        assert len(new) == 3
        existing = {tuple(o["material"]["rgba"]) for o in doc["objects"]
                    if o["id"] not in NSF_IDS and "rgba" in (o.get("material") or {})}
        assert OLD_PART_COLOURS <= {tuple(round(v, 3) for v in c[:3]) for c in existing}
        for c in new:
            assert c[3] == 1.0
            for e in existing:
                assert _de(c, e) >= 25.0, (c, e)
        for a in new:
            for b in new - {a}:
                assert _de(a, b) >= 40.0


class TestColourVariants:
    def test_black_paints_every_nsf_part_matte_black(self):
        black = _by_id(load_scene(BLACK))
        for oid in NSF_IDS:
            assert black[oid]["material"]["rgba"] == [0.05, 0.05, 0.05, 1.0], oid

    def test_black_changes_nothing_but_colour(self, doc):
        black = load_scene(BLACK)
        a, b = json.loads(json.dumps(doc)), json.loads(json.dumps(black))
        for d in (a, b):
            for key in ("name", "description", "color_randomization"):
                d.pop(key, None)
            for o in d["objects"]:
                if "part-set" in o.get("tags", []):
                    o["material"].pop("rgba")
        assert a == b
        validate_scene(BLACK)

    def test_random_recolours_the_nsf_parts_from_the_existing_palette(self):
        rnd = load_scene(RANDOM)
        palette = {tuple(c) for c in rnd["color_randomization"]["palette"]}
        by_id = _by_id(rnd)
        for oid in NSF_IDS:
            assert tuple(by_id[oid]["material"]["rgba"]) in palette, oid
        validate_scene(RANDOM)

    def test_random_colours_for_the_old_parts_did_not_move(self):
        """The draw is per object id and seed, so adding ten ids moved nothing."""
        rnd = _by_id(load_scene(RANDOM))
        palette = load_scene(RANDOM)["color_randomization"]["palette"]
        seed = load_scene(RANDOM)["color_randomization"]["seed"]
        for oid in NSF_IDS + ["part221_a", "part110_b"]:
            digest = hashlib.sha256(f"{seed}:{oid}".encode()).digest()
            want = palette[int.from_bytes(digest[:8], "big") % len(palette)]
            assert rnd[oid]["material"]["rgba"] == pytest.approx(want), oid

    def test_the_per_run_generator_recolours_them_too(self, tmp_path):
        from make_part_colour_scene import write_scene
        doc = load_scene(write_scene(7, tmp_path))
        by_id = _by_id(doc)
        palette = {tuple(c) for c in doc["color_randomization"]["palette"]}
        assert all(tuple(by_id[o]["material"]["rgba"]) in palette for o in NSF_IDS)


# ── Parking ─────────────────────────────────────────────────────────────────

class TestParking:
    @pytest.mark.parametrize("oid", NSF_IDS)
    def test_parked_flat_on_the_floor_out_of_reach(self, parts, oid):
        x, y, z = parts[oid]["pose"]["position"]
        assert z == pytest.approx(DESIGNS[oid][1] / 2, abs=1e-5)
        assert parts[oid]["pose"]["orientation_wxyz"] == [1.0, 0.0, 0.0, 0.0]
        assert shoulder_distance(x, y, z) > 0.9

    def test_nothing_parked_overlaps_anything_else_parked(self, doc):
        parked = [o for o in doc["objects"] if "pool" in (o.get("tags") or [])]
        assert len(parked) == 40
        for i, a in enumerate(parked):
            for b in parked[i + 1:]:
                ea, eb = _size(a), _size(b)
                dx = abs(a["pose"]["position"][0] - b["pose"]["position"][0])
                dy = abs(a["pose"]["position"][1] - b["pose"]["position"][1])
                assert (dx > (ea[0] + eb[0]) / 2 + 0.02
                        or dy > (ea[1] + eb[1]) / 2 + 0.02), (a["id"], b["id"])

    def test_the_new_rows_are_beyond_the_old_ones(self, parts):
        ys = {oid: parts[oid]["pose"]["position"][1] for oid in NSF_IDS}
        assert {y for o, y in ys.items() if DESIGNS[o][0] == ROUND} == {-1.35}
        assert {y for o, y in ys.items() if DESIGNS[o][0] != ROUND} == {1.35}

    def test_the_scene_validates_and_has_sixty_three_objects(self, doc):
        assert len(validate_scene(FAMILY, document=doc).objects) == len(doc["objects"]) == 63
        assert len([o for o in doc["objects"] if "manipulable" in o.get("tags", [])]) == 40


# ── Provenance and the generated assets ─────────────────────────────────────

class TestNoPrinterFiles:
    def test_only_the_two_prisms_use_a_mesh_and_it_is_not_the_stl(self, doc):
        meshes = {o["id"]: o["geometry"]["path"] for o in doc["objects"]
                  if o["geometry"]["kind"] == "mesh"}
        assert meshes == {"NSF-TRI70": "meshes/nsf_tri70.obj",
                          "NSF-TRI90": "meshes/nsf_tri90.obj"}
        for path in (FAMILY, BLACK, RANDOM):
            assert "nsf_blocks" not in path.read_text()
        assert not list(_SCENES.rglob("*.stl")) and not list(_SCENES.rglob("*.stp"))

    def test_the_meshes_are_small_and_say_they_are_generated(self):
        for name in ("nsf_tri70.obj", "nsf_tri90.obj"):
            text = (_SCENES / "meshes" / name).read_text()
            assert len(text) < 1500
            assert "GENERATED by scripts/make_nsf_parts.py" in text
            assert "NOT nsf_blocks.stl" in text

    def test_the_scene_block_and_meshes_equal_what_the_generator_writes(self):

        text = FAMILY.read_text()
        assert G.yaml_block() in text
        for d in ("NSF-TRI70", "NSF-TRI90"):
            assert (_SCENES / G.mesh_path(d)).read_text() == G.obj_text(d)

    def test_mesh_paths_cannot_leave_the_scenes_root(self):
        for bad in ("../README.md", "../../etc/passwd", "/etc/hosts", "http://x/y.obj"):
            with pytest.raises(SceneLoadError):
                mesh_vertices({"kind": "mesh", "path": bad})
        with pytest.raises(SceneLoadError, match="not found"):
            mesh_vertices({"kind": "mesh", "path": "meshes/none.obj"})
        with pytest.raises(SceneLoadError, match="only .obj"):
            mesh_vertices({"kind": "mesh", "path": "meshes/nsf_tri70.stl"})

    def test_the_compiled_text_holds_the_vertices_and_no_path(self, doc):
        pytest.importorskip("mujoco")  # objects.py imports mujoco at module level
        from objects import build_scene_model_xml
        xml = build_scene_model_xml(doc)
        assert 'name="NSF-TRI70" vertex="' in xml
        assert "nsf_tri70.obj" not in xml and "/Users/" not in xml


# ── Compiles; existing scenes unchanged ─────────────────────────────────────

#: sha256 of the compiled MJCF text (re-pinned 2026-12-03 for #243: r_tip group=4 changes
#: the robot's text; original pin at origin/main 97248ce).  The Pool scene and its children are not here: they grow by design.
UNCHANGED = {
    "FWDCenterLabSiva": "794d7220398b5661", "FWDCenterLabMCC": "2e8f1bfc3fa74866",
    "tabletop_demo": "a80254249da15f5c", "tabletop.example": "a536520778a2f906",
    "control_panel": "2084c2844d7aeddd",
}


def test_the_pool_scene_compiles_to_a_model_with_every_new_part():
    mujoco = pytest.importorskip("mujoco")
    from objects import build_scene_model
    model = build_scene_model(load_scene(FAMILY))
    for oid in NSF_IDS:
        bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, oid)
        assert bid >= 0, oid
        assert model.body_mass[bid] == pytest.approx(
            _by_id(load_scene(FAMILY))[oid]["physics"]["mass"], rel=1e-6)


@pytest.mark.parametrize("name", sorted(UNCHANGED))
def test_existing_scenes_compile_to_the_same_text_as_before(name):
    pytest.importorskip("mujoco")
    from objects import build_scene_model_xml
    xml = build_scene_model_xml(load_scene(_SCENES / f"{name}.yaml"))
    assert hashlib.sha256(xml.encode()).hexdigest().startswith(UNCHANGED[name]), name


# ── Other consumers read the new objects ────────────────────────────────────

def _state_for(doc, ids):
    return {"type": "state", "scene_revision": "r1", "sim_step": 1, "sim_time_s": 0.002,
            "paused": False,
            "objects": [{"object_id": o["id"], "pos_xyz": list(o["pose"]["position"]),
                         "quat_wxyz": [1.0, 0.0, 0.0, 0.0]}
                        for o in doc["objects"] if o["id"] in ids]}


class TestConsumers:
    def test_truth_export_reports_every_new_part(self, doc):
        from truth_export import build_truth
        out = {o["id"]: o for o in build_truth(_state_for(doc, NSF_IDS), doc)["objects"]}
        assert sorted(out) == sorted(NSF_IDS)
        for oid, (shape, height, holed, _) in DESIGNS.items():
            o = out[oid]
            assert o["size_m"] == pytest.approx([SIDE, SIDE, height], abs=TOL)
            if shape == ROUND:
                assert o["shape"] == "cylinder" and o["radius_m"] == pytest.approx(SIDE / 2, abs=TOL)
            else:
                assert o["shape"] == "box" and o["radius_m"] is None
            # truth.v1 has no triangle: the prism is its bounding box, told apart
            # by its semantic_class
            assert (o["semantic_class"] == "prism") == (shape == TRI)

    def test_truth_export_refuses_a_mesh_it_cannot_describe(self, doc):
        from truth_export import TruthError, build_truth
        odd = json.loads(json.dumps(doc))
        for o in odd["objects"]:
            if o["id"] == "NSF-TRI70":
                o["semantic_class"] = "widget"
        with pytest.raises(TruthError, match="prism"):
            build_truth(_state_for(odd, ["NSF-TRI70"]), odd)

    def test_the_planner_scene_reads_every_part_with_its_real_extent(self, doc):
        from reachy_ai.scene.awareness import SceneModel
        scene = SceneModel.from_yaml(str(FAMILY))
        for oid, (shape, height, _, _) in DESIGNS.items():
            obj = scene.get(oid)
            assert obj.size == pytest.approx((SIDE, SIDE, height), abs=TOL), oid
            assert obj.kind == {ROUND: "cylinder" if not DESIGNS[oid][2] else "compound",
                                BLOCK: "box" if not DESIGNS[oid][2] else "compound",
                                TRI: "mesh"}[shape]

    def test_the_prism_is_its_bounding_box_for_clearance(self, doc):
        from reachy_ai.scene import awareness as A
        obj = A.SceneModel.from_yaml(str(FAMILY)).get("NSF-TRI90")
        x, y, _ = obj.center
        # inside the box (even over the empty half of the triangle), outside it, and on it
        assert A.object_sdf(obj, (x, y, obj.center[2])) < 0
        half = obj.size[0] / 2                  # the relieved box, not the nominal 49 mm
        assert half == pytest.approx(SIDE / 2, abs=0.0005)
        assert A.object_sdf(obj, (x + half + 0.01, y, obj.center[2])) == pytest.approx(0.01, abs=1e-6)

    @pytest.mark.parametrize("oid", ["NSF-TRI70", "NSF-TRI90"])
    def test_the_grasp_planners_refuse_a_prism_with_a_reason(self, oid):
        from reachy_ai.scene.awareness import SceneModel
        from reachy_ai.scene.grasp_envelope import grasp_envelope
        from reachy_ai.tasks import crane_pick_live as CP
        from reachy_ai.tasks.side_grasp_live import side_shape
        obj = grasp_envelope(SceneModel.from_yaml(str(FAMILY)).get(oid))
        assert obj.kind == "mesh"
        with pytest.raises(CP.CraneRefused):
            side_shape(obj)

    def test_the_scene_loader_resolves_the_mesh_under_the_scenes_root(self):
        loaded = validate_scene(FAMILY)
        meshes = [o for o in loaded.objects if o.geometry.kind == "mesh"]
        assert sorted(o.id for o in meshes) == ["NSF-TRI70", "NSF-TRI90"]
        for o in meshes:
            assert pathlib.Path(o.geometry.path).is_file()
            # Path.is_relative_to needs Python 3.9; the container runs 3.8.
            assert os.path.commonpath([str(pathlib.Path(o.geometry.path).resolve()),
                                       str(_SCENES.resolve())]) == str(_SCENES.resolve())

    def test_a_mesh_asset_outside_the_scenes_root_fails_validation(self, tmp_path):
        from scene_loader import SceneValidationError
        scene = tmp_path / "s.yaml"
        scene.write_text("schema_version: '1.0'\nname: bad\nobjects:\n"
                         "  - id: m\n    geometry: {kind: mesh, path: '../x.obj'}\n"
                         "    pose: {position: [0, 0, 0]}\n")
        with pytest.raises(SceneValidationError):
            validate_scene(scene)


def _cross(u, v):
    return (u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2], u[0] * v[1] - u[1] * v[0])


# ── The exit gate: every new part rests stably on a board cell ──────────────

_SIM_SECONDS = 2.0


@pytest.fixture(scope="module")
def world(doc):
    """The model and the server's own SimState, in this process: no sockets, no
    server thread, no render loop."""
    pytest.importorskip("mujoco")
    pytest.importorskip("websockets")
    from objects import build_scene_model
    return build_scene_model(doc)


def _sim(world, doc):
    from server import SimState
    from scene_compiler import interactive_specs, tracked_object_ids
    return SimState(world, tracked_ids=tracked_object_ids(doc),
                    interactive_specs=interactive_specs(doc), scene_doc=doc)


#: #256: the two pool-piece shapes, at their measured masses, take the same gate.
POOL_PIECES = {"pool_box_1": 0.0508, "pool_cyl_1": 0.0711}


def _height(oid):
    return POOL_PIECES[oid] if oid in POOL_PIECES else DESIGNS[oid][1]


@pytest.mark.parametrize("oid", NSF_IDS + list(POOL_PIECES))
def test_each_part_rests_stably_on_a_board_cell(world, doc, oid):
    import mujoco
    model, sim = world, _sim(world, doc)
    cell = cells_from_scene(doc)["r2c2"]
    sim.submit_place({"request_id": "t", "object_id": oid, "cell": "r2c2"})
    sim.apply_pending()
    result = sim.drain_place_results()[0]
    assert result["accepted"], result
    dt = model.opt.timestep
    for _ in range(int(round(_SIM_SECONDS / dt))):
        sim.apply_pending()
        sim.control_step(dt)
        mujoco.mj_step(model, sim.data)

    bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, oid)
    pos = sim.data.xpos[bid]
    board = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "table_top")
    g = int(model.body_geomadr[board])
    board_top = float(sim.data.geom_xpos[g][2] + model.geom_size[g][2])
    assert board_top == pytest.approx(0.740, abs=1e-6)
    assert math.hypot(pos[0] - cell.x, pos[1] - cell.y) < 0.002
    assert pos[2] == pytest.approx(board_top + _height(oid) / 2, abs=TOL)
    assert sim.data.xmat[bid][8] > math.cos(math.radians(1.0))
    adr = model.jnt_dofadr[model.body_jntadr[bid]]
    assert max(abs(float(v)) for v in sim.data.qvel[adr:adr + 3]) < 0.002
    assert max(abs(float(v)) for v in sim.data.qvel[adr + 3:adr + 6]) < 0.05
    others = set()
    for i in range(sim.data.ncon):
        c = sim.data.contact[i]
        pair = [int(model.geom_bodyid[c.geom1]), int(model.geom_bodyid[c.geom2])]
        if bid in pair:
            other = pair[1 - pair.index(bid)]
            others.add(mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, other))
    assert others == {"table_top"}, others


def test_no_parked_part_creeps_on_the_floor(world, doc):
    """The pool parts stand on the floor PLANE.  MuJoCo gives a convex mesh with a
    three-cornered flat end only two contacts against a plane, so the plain prism
    rocked and crept (0.9 mm in 30 s here; 11 mm in a bare model) and failed every
    existing flight's "nothing else moved" bar.  The 0.3 mm corner relief
    (make_nsf_parts._relieved_triangle) fixes it; this keeps it fixed."""
    import mujoco
    model, sim = world, _sim(world, doc)
    ids = [o["id"] for o in doc["objects"] if "manipulable" in o.get("tags", [])]
    bid = {i: mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, i) for i in ids}
    start = {i: sim.data.xpos[b].copy() for i, b in bid.items()}
    dt = model.opt.timestep
    for _ in range(int(round(20.0 / dt))):
        sim.apply_pending()
        sim.control_step(dt)
        mujoco.mj_step(model, sim.data)
    moved = {i: 1000 * float(math.dist(sim.data.xpos[b], start[i])) for i, b in bid.items()}
    worst = max(moved, key=moved.get)
    assert moved[worst] < 0.2, (worst, moved[worst])                     # mm; was 0.9 and rising
    for oid in ("NSF-TRI70", "NSF-TRI90"):
        b = bid[oid]
        n = sum(1 for k in range(sim.data.ncon)
                if b in (model.geom_bodyid[sim.data.contact[k].geom1],
                         model.geom_bodyid[sim.data.contact[k].geom2]))
        assert n == 3, (oid, n)                                          # plain triangle: 2
        assert sim.data.xmat[b][8] > math.cos(math.radians(0.2))


# ── Step-cost guard: #219's contact budget, extended ────────────────────────
#
# The four classes are #219's numbers, unchanged (D3).  The holed NSF parts have
# the same structure (the long walls / every other ring segment reach the end
# faces), so they get the same limits.  The triangular prism is new: a convex
# mesh on a plane, measured at 3 contacts on the board (MuJoCo 3.11.0), pinned
# at 4.
MAX_CONTACTS_AT_REST = {(BLOCK, False): 4, (BLOCK, True): 8,
                        (ROUND, False): 5, (ROUND, True): 32, (TRI, False): 4}


@pytest.mark.parametrize("oid", NSF_IDS)
def test_resting_on_a_cell_a_part_makes_no_more_contacts_than_the_design(world, doc, oid):
    import mujoco
    model, sim = world, _sim(world, doc)
    sim.submit_place({"object_id": oid, "cell": "r2c2"})
    sim.apply_pending()
    assert sim.drain_place_results()[0]["accepted"]
    bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, oid)
    steps = int(round(_SIM_SECONDS / model.opt.timestep))
    most = 0
    for step in range(steps):
        sim.apply_pending()
        sim.control_step(model.opt.timestep)
        mujoco.mj_step(model, sim.data)
        if step >= steps - 250:
            active = sum(
                1 for i in range(sim.data.ncon)
                if sim.data.contact[i].efc_address >= 0
                and bid in (model.geom_bodyid[sim.data.contact[i].geom1],
                            model.geom_bodyid[sim.data.contact[i].geom2]))
            most = max(most, active)
    assert sim.data.xmat[bid][8] > math.cos(math.radians(1.0)), "not upright"
    shape, _, holed, _ = DESIGNS[oid]
    assert 0 < most <= MAX_CONTACTS_AT_REST[(shape, holed)], most


@pytest.mark.parametrize("oid", [i for i in NSF_IDS if DESIGNS[i][2]])
def test_only_the_full_height_parts_of_a_holed_part_touch_the_ground(parts, oid):
    mujoco = pytest.importorskip("mujoco")
    shape, height, _, _ = DESIGNS[oid]
    for flipped in (False, True):
        obj = dict(parts[oid], pose={
            "position": [0, 0, height / 2 + 0.0005],
            "orientation_wxyz": [0, 1, 0, 0] if flipped else [1, 0, 0, 0]})
        model = mujoco.MjModel.from_xml_string(_compile(obj))
        data = mujoco.MjData(model)
        for _ in range(1000):
            mujoco.mj_step(model, data)
        touching = {int(data.contact[i].geom2) for i in range(data.ncon)}
        assert len(touching) == (2 if shape == BLOCK else 8), (oid, flipped)
        assert data.xpos[1][2] == pytest.approx(height / 2, abs=TOL)


def test_the_new_parts_leave_the_physics_step_cost_inside_the_pool_budget(world, doc):
    """All 40 pool objects parked.  A timing test would fail on a busy machine,
    so this counts what the no-slip pass's cost grows with: active contacts in
    the parked scene, which is deterministic.  Measured with MuJoCo 3.11.0: 239
    before this change (26 pool objects + the PART set), 337 with the NSF ten
    (98 more: the holed parts' flat faces, 8/32 each).  Pinned at 350."""
    import mujoco
    data = mujoco.MjData(world)
    for _ in range(500):
        mujoco.mj_step(world, data)
    active = sum(1 for i in range(data.ncon) if data.contact[i].efc_address >= 0)
    assert 0 < active <= 350, active


def test_reshape_refuses_the_holed_nsf_parts_and_resizing_a_mesh(world, doc):
    from placement import PlacementError
    sim = _sim(world, doc)
    for oid in ("NSF-CYL70-H", "NSF-BLK90-H"):
        sim.submit_place({"request_id": "r", "object_id": oid, "cell": "r2c2",
                          "reshape": {"rgba": [1, 0, 0, 1]}})
        sim.apply_pending()
        result = sim.drain_place_results()[0]
        assert result["accepted"] is False and "compound" in result["error"], oid
    with pytest.raises(PlacementError, match="mesh"):
        sim.placer.reshape("NSF-TRI70", size=[0.1, 0.1, 0.1])
    with pytest.raises(PlacementError, match="mesh"):
        sim.placer.reshape("NSF-TRI70", radius=0.05)
    sim.placer.reshape("NSF-TRI70", rgba=[1, 0, 0, 1], mass=0.25)      # these still apply
