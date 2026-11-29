"""#233: the clearance checks skip far objects only by a proven lower bound.

The PART set (#219) doubled the colliding bodies in FWDCenterLabSivaPool,
and the hand and whole-arm clearance checks compared every hand pose against
every body, most of them parked a metre away.  They now skip a pair whose
lower bound cannot beat the running worst.  These tests prove the bounds, and
that every reported worst (value, object, sample) equals the exhaustive loop's
exactly: nothing is loosened.
"""

import math
import os
import random
import sys
from dataclasses import replace

import pytest

_HERE = os.path.dirname(__file__)
for _p in ("../../src", "../../native_mujoco", "."):
    _abs = os.path.join(_HERE, _p)
    if _abs not in sys.path:
        sys.path.insert(0, _abs)

pytest.importorskip("scipy")

import numpy as np  # noqa: E402

from host_ik_arm import HostIKArm  # noqa: E402
from reachy_ai.motion import grasp_alignment as G  # noqa: E402
from reachy_ai.motion import kinematics as K  # noqa: E402
from reachy_ai.motion.kinematics import ArmClearanceError, CartesianPlanner  # noqa: E402
from reachy_ai.scene.awareness import SceneModel, segment_object_distance  # noqa: E402
from reachy_ai.tasks import side_grasp_live as SG  # noqa: E402

SCENE = os.path.join(_HERE, "../../scenes/FWDCenterLabSivaPool.yaml")


def _rot(rng):
    q = rng.normal(size=4)
    return G._quat_to_rot(q / np.linalg.norm(q))


def _box(rng, spread):
    return G.Box("b", rng.uniform(-spread, spread, 3), _rot(rng), rng.uniform(0.002, 0.08, 3))


@pytest.fixture(scope="module")
def scene():
    s = SceneModel.from_yaml(SCENE)
    # part221_a on r2c2, as in the live request.
    x, y, z = s.cell_center("cell_r2c2")
    s.update_poses({"part221_a": (x, y, z + s.get("part221_a").size[2] / 2.0)})
    return s


def _routes(seed, n=3, length=3):
    """Joint routes about the arm's working region, inside its limits."""
    rng = random.Random(seed)
    base = [-30.0, -10.0, 20.0, -90.0, 0.0, -20.0, 10.0]
    lim = [(-180, 90), (-90, 20), (-120, 120), (-135, 0), (-150, 150), (-45, 45), (-45, 45)]
    out = []
    for _ in range(n):
        q = list(base)
        seq = []
        for _ in range(length):
            q = [min(hi, max(lo, v + rng.uniform(-25, 25))) for v, (lo, hi) in zip(q, lim)]
            seq.append(list(q))
        out.append(seq)
    return out


# -- the bounds ----------------------------------------------------------

def test_box_bound_never_exceeds_the_separation():
    rng = np.random.default_rng(233)
    for spread in (0.02, 0.1, 0.5, 2.0):            # overlapping to far apart
        for _ in range(1500):
            a, b = _box(rng, spread), _box(rng, spread)
            c, r = G.box_bounds([b])
            lb = float(G.separation_lower_bounds(a, c, r)[0])
            assert lb <= G.obb_separation(a, b) + 1e-12


def test_box_bound_is_useful_far_away():
    a = G.Box("a", np.zeros(3), np.eye(3), np.full(3, 0.03))
    b = G.Box("b", np.array([1.0, 0.0, 0.0]), np.eye(3), np.full(3, 0.03))
    c, r = G.box_bounds([b])
    assert float(G.separation_lower_bounds(a, c, r)[0]) > 0.4


def test_segment_bound_never_exceeds_the_capsule_distance(scene):
    rng = np.random.default_rng(2330)
    kinds = {}
    for oid in ("red_cube", "pool_cyl_1", "part221_a", "part210_a", "soda_can", "foam_block"):
        kinds.setdefault(scene.get(oid).kind, oid)
    assert {"box", "cylinder", "compound"} <= set(kinds)
    for oid in kinds.values():
        base = scene.get(oid)
        for _ in range(400):
            q = rng.normal(size=4)
            obj = replace(base, center=tuple(rng.uniform(-0.2, 0.2, 3)),
                          quat=tuple(q / np.linalg.norm(q)))
            p0, p1 = rng.uniform(-0.3, 0.3, 3), rng.uniform(-0.3, 0.3, 3)
            radius = float(rng.uniform(0.0, 0.05))
            d, _at = segment_object_distance(obj, tuple(p0), tuple(p1), radius)
            lb = SG._point_segment_distance(obj.center, p0, p1) - SG.bounding_radius(obj) - radius
            assert lb <= d + 1e-9, (oid, lb, d)


def test_candidates_keep_everything_until_a_worst_exists(scene):
    ids = scene.obstacle_ids(include_static=True)
    caps = [("upper_arm", (0.0, -0.2, 0.0), (0.0, -0.2, -0.28), 0.04)]
    assert SG.arm_link_candidates(scene, ids, caps, math.inf) == list(ids)
    near = SG.arm_link_candidates(scene, ids, caps, 0.05)
    assert set(near) <= set(ids) and len(near) < len(ids)


# -- the checks equal the exhaustive loops --------------------------------

def _hand_clearance_exhaustive(scene, object_id, seq, gripper_deg, max_step_deg=1.0):
    boxes = SG._others(scene, object_id)
    worst = (math.inf, "", -1)
    for k, q in enumerate(G.densify(seq, max_step_deg)):
        h = G.hand_frames(q, gripper_deg)
        for hb in (h.thumb, h.finger, h.palm, SG.hand_back(h)):
            for o in boxes:
                d = G.obb_separation(hb, o)
                if d < worst[0]:
                    worst = (d, o.name, k)
    return worst


@pytest.mark.parametrize("seed", [1, 2])
def test_hand_clearance_equals_the_exhaustive_loop(scene, seed):
    for seq in _routes(seed):
        for g in (-46.0, 0.0):
            assert SG.hand_clearance(scene, "part221_a", seq, g) == \
                _hand_clearance_exhaustive(scene, "part221_a", seq, g)


def _carried_exhaustive(scene, object_id, seq, gripper_deg, obj, rel, max_step_deg=0.5):
    others = [o for o in scene.objects.values()
              if o.collides and o.id != object_id and o.id != (
                  scene.table.id if scene.table is not None else None)
              and "grid-cell" not in o.tags]
    boxes = [G.object_box(o) for o in others]
    top = scene.table_surface_z
    tm, ti, om, oid, oi = math.inf, -1, math.inf, "", -1
    for k, q in enumerate(G.densify(seq, max_step_deg)):
        b = G.carried_box(G.hand_frames(q, gripper_deg), obj, rel)
        if b.lowest_z - top < tm:
            tm, ti = b.lowest_z - top, k
        for o in boxes:
            d = G.obb_separation(b, o)
            if d < om:
                om, oid, oi = d, o.name, k
    return G.CarriedReport(tm, ti, om, oid, oi)


@pytest.mark.parametrize("seed", [4, 5])
def test_carried_clearance_equals_the_exhaustive_loop(scene, seed):
    obj = G.object_box(scene.get("part221_a"))
    for seq in _routes(seed):
        h = G.hand_frames(seq[0], -27.0)
        rel = G.grasp_transform(h, obj)
        assert G.carried_clearance(scene, "part221_a", seq, -27.0, obj, rel) == \
            _carried_exhaustive(scene, "part221_a", seq, -27.0, obj, rel)


def _worst_of_box_hand(planner, seq, target, monkeypatch, exhaustive):
    """The box-hand preflight's worst (it raises only below the margin, so the
    margin is raised past any clearance to make it always report)."""
    monkeypatch.setattr(K, "WHOLE_ARM_MARGIN_M", 1e6)
    if exhaustive:
        monkeypatch.setattr(SG, "arm_link_candidates", lambda scene, ids, caps, worst: list(ids))
    with pytest.raises(ArmClearanceError) as exc:
        SG.box_hand(planner).check_arm_path(seq, segment="t", gripper_deg=-46.0, target=target)
    monkeypatch.undo()
    e = exc.value
    return (e.clearance_m, e.obstacle, e.link, e.pose_index)


@pytest.mark.parametrize("seed", [6, 7])
def test_box_hand_preflight_equals_the_exhaustive_loop(scene, seed, monkeypatch):
    planner = CartesianPlanner(HostIKArm(), scene=scene)
    target = K.TargetContact(object_id="part221_a", hand_contact=False)
    for seq in _routes(seed, n=2, length=2):
        for tgt in (None, target):
            assert _worst_of_box_hand(planner, seq, tgt, monkeypatch, False) == \
                _worst_of_box_hand(planner, seq, tgt, monkeypatch, True)
