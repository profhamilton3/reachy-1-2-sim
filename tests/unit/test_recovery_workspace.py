"""#213, owner decisions 2026-11-30 (Option 1): the look's WORKSPACE
(`recovery.workspace`, design note §2.4).

The look grades the swept points INSIDE the workspace: the table_top footprint,
from the surface (exclusive) up to the surface plus `LOOK_WORKSPACE_HEIGHT_M`
(inclusive), less a keep-out column round each of the robot's fixed bodies grown by
`LOOK_WORKSPACE_KEEPOUT_M`.  Points outside are counted, summarised and never a
refusal reason.  Bound (a)'s denominator is the inside points.

Pure geometry on the real scene file, plus `plan_recovery` through the job the panel
uses.  Python 3.8 compatible.
"""

import copy
import os
import sys

import pytest

_HERE = os.path.dirname(__file__)
for _p in ("../../src", "../../native_mujoco", "."):
    _abs = os.path.join(_HERE, _p)
    if _abs not in sys.path:
        sys.path.insert(0, _abs)

np = pytest.importorskip("numpy")

from reachy_ai.motion import gaze  # noqa: E402
from reachy_ai.motion import rig_routes as R  # noqa: E402
from reachy_ai.scene.awareness import SceneModel  # noqa: E402
from reachy_ai.tasks import recovery_defaults as D  # noqa: E402
from reachy_ai.tasks.recovery import jobs as J  # noqa: E402
from reachy_ai.tasks.recovery import look as L  # noqa: E402
from reachy_ai.tasks.recovery import plan as PL  # noqa: E402
from reachy_ai.tasks.recovery import visibility as V  # noqa: E402
from reachy_ai.tasks.recovery import workspace as W  # noqa: E402

SCENE = os.path.join(_HERE, "../../scenes/FWDCenterLabSivaPool.yaml")
EPS = 1e-6


@pytest.fixture(scope="module")
def scene():
    return SceneModel.from_yaml(SCENE)


@pytest.fixture(scope="module")
def ws(scene):
    return W.workspace_from_scene(scene)


def keep(ws_, name):
    return [k for k in ws_.keepouts if k.name == name][0]


# -- the height constant is the derivation, not a number to drift ---------------------

class TestHeightDerivation:
    def test_the_height_equals_its_derivation(self, scene):
        """max(POINT_LIFT_MAX, via_rungs x rung_m + the tallest manipulable part): a
        change in the lift limit, the crane's rungs or the tallest part of the scene
        fails here, so the constant is revisited, not left to drift."""
        from reachy_ai.tasks import crane_pick_live as C
        spec = C.CraneSpec()
        tallest = max(o.top_z - o.bottom_z for o in scene.objects.values()
                      if "manipulable" in o.tags)
        derived = max(R.POINT_LIFT_MAX, spec.via_rungs * spec.rung_m + tallest)
        assert D.LOOK_WORKSPACE_HEIGHT_M == pytest.approx(derived, abs=1e-9)
        assert D.LOOK_WORKSPACE_HEIGHT_M == pytest.approx(0.302, abs=1e-9)

    def test_the_two_terms_today(self, scene):
        from reachy_ai.tasks import crane_pick_live as C
        spec = C.CraneSpec()
        assert R.POINT_LIFT_MAX == 0.25
        assert spec.via_rungs * spec.rung_m == pytest.approx(0.18, abs=1e-9)

    def test_the_keepout_margin_is_five_centimetres_provisional(self):
        assert D.LOOK_WORKSPACE_KEEPOUT_M == 0.05

    def test_both_are_in_the_values_in_force(self):
        v = D.values_in_force()
        assert v["LOOK_WORKSPACE_HEIGHT_M"] == 0.302 and v["LOOK_WORKSPACE_KEEPOUT_M"] == 0.05

    def test_the_constants_are_read_when_called(self, scene, monkeypatch):
        monkeypatch.setattr(D, "LOOK_WORKSPACE_HEIGHT_M", 0.25)
        monkeypatch.setattr(D, "LOOK_WORKSPACE_KEEPOUT_M", 0.0)
        got = W.workspace_from_scene(scene)
        assert got.height_m == 0.25 and got.top_z == pytest.approx(got.floor_z + 0.25)
        assert got.keepout_m == 0.0


# -- built from the scene and the model, no number typed -------------------------------

class TestFromTheScene:
    def test_the_footprint_and_the_floor_are_the_tables(self, scene, ws):
        t = scene.table
        assert ws.table_id == t.id
        assert ws.x0 == pytest.approx(t.center[0] - t.size[0] / 2.0)
        assert ws.x1 == pytest.approx(t.center[0] + t.size[0] / 2.0)
        assert ws.y0 == pytest.approx(t.center[1] - t.size[1] / 2.0)
        assert ws.y1 == pytest.approx(t.center[1] + t.size[1] / 2.0)
        assert ws.floor_z == pytest.approx(scene.table_surface_z)
        assert ws.top_z == pytest.approx(scene.table_surface_z + 0.302)

    def test_the_columns_are_the_three_fixed_bodies_grown_by_the_margin(self, ws):
        assert [k.name for k in ws.keepouts] == ["torso", "pedestal", "r_shoulder"]
        bare = W.workspace_from_scene(SceneModel.from_yaml(SCENE), keepout_m=0.0)
        for grown, base in zip(ws.keepouts, bare.keepouts):
            assert grown.x0 == pytest.approx(base.x0 - 0.05)
            assert grown.x1 == pytest.approx(base.x1 + 0.05)
            assert grown.y0 == pytest.approx(base.y0 - 0.05)
            assert grown.y1 == pytest.approx(base.y1 + 0.05)

    def test_the_bare_columns_are_the_bodies_own_extents(self):
        bare = W.workspace_from_scene(SceneModel.from_yaml(SCENE), keepout_m=0.0)
        pedestal = keep(bare, "pedestal")
        assert (pedestal.x0, pedestal.x1) == pytest.approx(
            (V.PEDESTAL_CENTER[0] - V.PEDESTAL_RADIUS_M,
             V.PEDESTAL_CENTER[0] + V.PEDESTAL_RADIUS_M))
        shoulder = keep(bare, "r_shoulder")
        assert (shoulder.y0, shoulder.y1) == pytest.approx(
            (V.R_SHOULDER_BALL_CENTER[1] - V.R_SHOULDER_BALL_RADIUS_M,
             V.R_SHOULDER_BALL_CENTER[1] + V.R_SHOULDER_BALL_RADIUS_M))
        torso = keep(bare, "torso")
        rot = np.abs(np.array(V.TORSO_BOX_ROT))
        half = rot @ np.array(V.TORSO_BOX_HALF)
        assert (torso.x0, torso.x1) == pytest.approx(
            (V.TORSO_BOX_CENTER[0] - half[0], V.TORSO_BOX_CENTER[0] + half[0]))
        assert (torso.y0, torso.y1) == pytest.approx(
            (V.TORSO_BOX_CENTER[1] - half[1], V.TORSO_BOX_CENTER[1] + half[1]))

    def test_the_torso_stands_inside_the_table_footprint(self, ws):
        """Why the footprint and the height alone do not exclude the points beside the
        torso: its column's centre is inside the table (offline analysis 2026-11-30)."""
        torso = keep(ws, "torso")
        cx = 0.5 * (torso.x0 + torso.x1)
        assert ws.x0 < cx < ws.x1 and ws.y0 < 0.0 < ws.y1

    def test_a_scene_without_a_table_has_no_workspace(self):
        class NoTable:
            table = None
        assert W.workspace_from_scene(NoTable()) is None

    def test_the_record_names_the_region_and_the_constants(self, ws):
        d = ws.to_dict()
        assert d["height_m"] == 0.302 and d["keepout_m"] == 0.05
        assert d["table"] == "table_top" and len(d["keepouts"]) == 3
        assert ws.constants_in_force() == {
            "LOOK_WORKSPACE_HEIGHT_M": 0.302, "LOOK_WORKSPACE_KEEPOUT_M": 0.05,
            "LOOK_ROBOT_SHADOW_MAX_FRACTION": 0.02}


# -- inside versus outside --------------------------------------------------------------

def mid_z(ws_):
    return ws_.floor_z + 0.10


def inside(ws_, *pts):
    return [bool(b) for b in ws_.inside_mask(np.array(pts, dtype=float))]


class TestPartition:
    def test_a_point_over_the_table_clear_of_the_robot_is_inside(self, ws):
        assert inside(ws, (0.55, 0.20, mid_z(ws))) == [True]

    def test_the_footprint_edges_are_inside_and_just_beyond_is_outside(self, ws):
        z = mid_z(ws)
        far_x, far_y = 0.55, 0.25                        # clear of every column
        got = inside(ws, (ws.x1, far_y, z), (ws.x1 + EPS, far_y, z),
                     (far_x, ws.y1, z), (far_x, ws.y1 + EPS, z),
                     (far_x, ws.y0, z), (far_x, ws.y0 - EPS, z))
        assert got == [True, False, True, False, True, False]
        # the near edge (x0) lies in the torso's column; carry the point out of it in y
        y = ws.y1 - 0.01
        assert inside(ws, (ws.x0, y, z), (ws.x0 - EPS, y, z)) == [True, False]

    def test_the_floor_is_outside_and_just_above_it_is_inside(self, ws):
        x, y = 0.55, 0.20
        assert inside(ws, (x, y, ws.floor_z), (x, y, ws.floor_z - 0.01),
                      (x, y, ws.floor_z + EPS)) == [False, False, True]

    def test_the_top_is_inside_and_just_above_it_is_outside(self, ws):
        x, y = 0.55, 0.20
        assert inside(ws, (x, y, ws.top_z), (x, y, ws.top_z + EPS),
                      (x, y, ws.top_z - EPS)) == [True, False, True]

    def test_the_top_is_the_height_above_the_surface(self, ws):
        assert ws.top_z - ws.floor_z == pytest.approx(D.LOOK_WORKSPACE_HEIGHT_M)

    @pytest.mark.parametrize("body", ["torso", "pedestal", "r_shoulder"])
    def test_each_column_edge_is_outside_and_just_beyond_is_inside(self, ws, body):
        k = keep(ws, body)
        z = mid_z(ws)
        cx, cy = 0.5 * (k.x0 + k.x1), 0.5 * (k.y0 + k.y1)
        # an edge point is IN the column (outside the workspace) when no other body's
        # column covers it, and the point just past the edge is inside the workspace
        # when nothing else covers it either; pick the far side of each axis
        assert inside(ws, (cx, cy, z)) == [False]
        if body == "torso":
            assert inside(ws, (k.x1, 0.0, z)) == [False]
            assert inside(ws, (k.x1 + EPS, 0.0, z)) == [True]
            assert inside(ws, (0.2, k.y1, z)) == [False]
            assert inside(ws, (0.2, k.y1 + EPS, z)) == [True]
            assert inside(ws, (0.2, k.y0, z)) == [False]
        elif body == "pedestal":
            assert inside(ws, (k.x1, 0.0, z)) == [False]       # in the torso column too
        else:
            assert inside(ws, (cx, k.y0, z)) == [False]
            assert inside(ws, (cx, k.y0 - EPS, z)) == [True]
            assert inside(ws, (k.x1, cy, z)) == [False]

    def test_the_margin_is_the_distance_beside_the_body(self, scene, ws):
        """4 cm beside the torso's bare face is in the 5 cm column; 6 cm is clear; with
        no margin both are clear."""
        bare = W.workspace_from_scene(scene, keepout_m=0.0)
        face = keep(bare, "torso").x1
        z = mid_z(ws)
        near, clear = (face + 0.04, 0.0, z), (face + 0.06, 0.0, z)
        assert inside(ws, near, clear) == [False, True]
        assert inside(bare, near, clear) == [True, True]

    def test_a_column_runs_from_the_surface_to_the_top(self, ws):
        k = keep(ws, "torso")
        x, y = k.x1 - 0.01, 0.12
        assert inside(ws, (x, y, ws.floor_z + EPS), (x, y, ws.top_z)) == [False, False]

    def test_the_keepout_off_changes_the_partition(self, ws):
        """The columns are what carve the points beside the robot out."""
        no_cols = W.Workspace(ws.x0, ws.x1, ws.y0, ws.y1, ws.floor_z, ws.top_z,
                              ws.height_m, ws.keepout_m, ())
        torso = (0.25, 0.0, mid_z(ws))
        assert inside(ws, torso) == [False] and inside(no_cols, torso) == [True]


class TestOutsideSummary:
    def test_the_summary_counts_the_bounding_box_the_reasons_and_the_nearest_body(self, ws):
        k = keep(ws, "r_shoulder")
        z = mid_z(ws)
        pts = [(0.2, -0.2, z), (0.22, -0.19, z),            # r_shoulder's column
               (0.55, 0.20, ws.top_z + 0.1),                # above
               (0.3, 0.5, z)]                               # beyond the footprint
        s = W.outside_summary(pts, ws)
        assert s["count"] == 4
        assert s["bbox_m"]["min"] == pytest.approx([0.2, -0.2, z])
        assert s["bbox_m"]["max"][1] == pytest.approx(0.5)
        assert s["reasons"] == {W.OUT_KEEPOUT: 2, W.OUT_ABOVE: 1, W.OUT_FOOTPRINT: 1}
        assert s["nearest_body"] in ("torso", "pedestal", "r_shoulder")
        assert k.x0 <= 0.2 <= k.x1

    def test_with_no_point_in_a_column_the_nearest_body_is_by_distance(self, ws):
        s = W.outside_summary([(0.4, 0.6, mid_z(ws))], ws)
        assert s["count"] == 1 and s["reasons"] == {W.OUT_FOOTPRINT: 1}
        assert s["nearest_body"] == "torso"                  # the torso column is nearest

    def test_no_point_is_an_empty_summary(self, ws):
        s = W.outside_summary(np.zeros((0, 3)), ws)
        assert s == {"count": 0, "bbox_m": None, "reasons": {}, "nearest_body": None}


# -- the look plans, grades and decides on the inside points only ----------------------------

def points_xyz(inside_n, outside_n, ws_):
    """``inside_n`` easy-to-frame points over the table, and ``outside_n`` above the
    workspace, as SweptPoints."""
    rng = np.random.RandomState(7)
    ins = np.column_stack([rng.uniform(0.40, 0.65, inside_n),
                           rng.uniform(0.0, 0.25, inside_n),
                           rng.uniform(ws_.floor_z + 0.02, ws_.floor_z + 0.12, inside_n)])
    out = np.column_stack([rng.uniform(0.40, 0.65, outside_n),
                           rng.uniform(0.0, 0.25, outside_n),
                           rng.uniform(ws_.top_z + 0.02, ws_.top_z + 0.2, outside_n)])
    return L.SweptPoints(np.vstack([ins, out]), 3, 40, 2.0)


class TestPlanLookWorkspace:
    def test_the_plan_is_of_the_inside_points_and_the_rest_are_counted(self, ws):
        pts = points_xyz(80, 20, ws)
        plan = L.plan_look(pts, workspace=ws)
        assert plan.total == 80 and len(plan.points) == 80
        assert ws.inside_mask(plan.points.xyz).all()
        assert plan.outside["count"] == 20 and plan.outside["swept_total"] == 100
        rec = plan.workspace_record()
        assert rec["inside"] == 80 and rec["outside"] == 20 and rec["swept_total"] == 100
        assert rec["excluded_in_start_volume"] == 3
        assert rec["constants"]["LOOK_WORKSPACE_HEIGHT_M"] == 0.302
        assert "#245" in rec["caveat"] and "mast" in rec["caveat"]
        assert plan.to_dict()["workspace"]["inside"] == 80
        assert plan.to_dict()["points_total"] == 80

    def test_no_pose_grades_an_outside_point(self, ws):
        plan = L.plan_look(points_xyz(80, 20, ws), workspace=ws)
        for k in range(len(plan.poses)):
            for p in plan.points_to_grade(k):
                assert ws.inside_mask([p["xyz"]])[0]

    def test_without_a_workspace_every_point_is_planned_as_before(self, ws):
        plan = L.plan_look(points_xyz(80, 20, ws))
        assert plan.total == 100 and plan.workspace is None and plan.outside is None
        assert plan.workspace_record() is None and plan.to_dict()["workspace"] is None

    def test_an_outside_point_no_pose_can_frame_never_refuses(self, ws):
        # the neck's own pivot: behind both cameras at every pose, so nothing frames it
        behind = np.array([list(gaze.NECK_PIVOT_IN_WORLD)])
        base = points_xyz(40, 0, ws)
        pts = L.SweptPoints(np.vstack([base.xyz, behind]), 0, 10, 2.0)
        strict = L.plan_look(pts)
        assert strict.refused and len(strict.unframeable) == 1
        got = L.plan_look(pts, workspace=ws)
        assert not got.refused and got.unframeable == () and got.outside["count"] == 1

    def test_an_outside_point_is_never_in_the_decision(self, ws):
        plan = L.plan_look(points_xyz(60, 40, ws), workspace=ws)
        graded = [[{"name": L.point_name(i), "seen": True, "hider": None} for i in range(60)]]
        d = L.look_decision(plan, graded, robot_shadow_max_fraction=0.02)
        assert d.action == L.PROCEED and d.total == 60 and d.exempt == ()

    def test_an_inside_shadowed_point_counts_toward_bound_a_over_the_inside_points(self, ws):
        """3 of 100 inside points shadowed is 3 %, over the 2 % bound, even though 900
        points outside make it 0.3 % of every swept point."""
        plan = L.plan_look(points_xyz(100, 900, ws), workspace=ws)
        assert plan.total == 100

        def grade(k):
            return [[{"name": L.point_name(i), "seen": i >= k,
                      "hider": None if i >= k else "robot"} for i in range(100)]]
        over = L.look_decision(plan, grade(3), robot_shadow_max_fraction=0.02)
        assert over.action == L.REFUSE and over.refused_by == "bound_a"
        assert over.shadow_fraction == pytest.approx(0.03) and over.total == 100
        ok = L.look_decision(plan, grade(2), robot_shadow_max_fraction=0.02)
        assert ok.action == L.PROCEED and ok.shadow_fraction == pytest.approx(0.02)

    @pytest.mark.parametrize("hider", ["board", "part", None])
    def test_an_inside_point_hidden_by_the_environment_or_out_of_frame_still_refuses(
            self, ws, hider):
        plan = L.plan_look(points_xyz(100, 100, ws), workspace=ws)
        graded = [[{"name": L.point_name(i), "seen": i != 0,
                    "hider": hider if i == 0 else None} for i in range(100)]]
        d = L.look_decision(plan, graded, robot_shadow_max_fraction=0.02)
        assert d.action == L.REFUSE and d.refused_by == "coverage" and d.exempt == ()
        assert len(d.blocked_by_environment) + len(d.out_of_frame) == 1

    def test_a_candidate_wholly_outside_has_nothing_to_look_at(self, ws):
        plan = L.plan_look(points_xyz(0, 30, ws), workspace=ws)
        assert plan.total == 0 and plan.poses == [] and not plan.refused
        assert plan.workspace_record()["outside"] == 30


# -- through plan_recovery and the job the panel uses ---------------------------------------------

class FakeIK:
    def __call__(self, xyz, **kw):
        return [R.PRESENT[n] for n in R.ARM7]


IDENT = {"model_sha256": "abc", "scene_sha256": "", "backend_name": "native_mujoco"}


@pytest.fixture(scope="module")
def planned(scene):
    present = dict(R.REST_OUT)
    present["r_shoulder_pitch"] += 25.0
    job = {"backend": "mujoco-remote", "identity": IDENT, "needed_posture": "present",
           "trigger": {"code": "RecoveryNeeded", "text": "stuck"}, "live": {},
           "lift_steps_m": [0.05]}
    return J.run_plan(job, present=present, neck=None, scene=scene, solve=FakeIK())


class TestThroughThePlanner:
    def test_every_proposal_carries_its_inside_and_outside_counts(self, planned):
        pset = planned["recovery"]["proposal_set"]
        assert pset["proposals"]
        for p in pset["proposals"]:
            w = p["look_plan"]["workspace"]
            assert w["inside"] + w["outside"] == w["swept_total"] > 0
            assert w["inside"] == p["look_plan"]["points_total"]
            assert w["outside"] > 0                 # the shoulder column and the height
            assert w["constants"]["LOOK_WORKSPACE_KEEPOUT_M"] == 0.05
            assert "#245" in w["caveat"]
            out = w["outside_points"]
            assert out["count"] == w["outside"] and out["bbox_m"] and out["nearest_body"]

    def test_the_job_hands_the_panel_the_inside_total_and_the_record(self, planned):
        for pid, lp in planned["recovery"]["look_points"].items():
            w = lp["workspace"]
            assert lp["total"] == w["inside"]
            assert sum(len(pose["points"]) for pose in lp["poses"]) >= 0
            names = {pt["name"] for pose in lp["poses"] for pt in pose["points"]}
            assert all(int(n[1:]) < lp["total"] for n in names)

    def test_n2_a_set_with_the_workspace_still_passes_assert_normal_set(self, planned):
        pset = copy.deepcopy(planned["recovery"]["proposal_set"])
        PL.assert_normal_set(pset)
        text = repr(pset)
        for banned in ("'rating'", "'learned_edge", "'promoted", "'stored_strategy"):
            assert banned not in text

    def test_the_set_is_json_ready(self, planned):
        import json
        json.dumps(planned)

    def test_the_planner_reads_the_workspace_from_the_scene(self, scene, planned, monkeypatch):
        """A taller workspace puts more of the same candidate's points inside."""
        base = planned["recovery"]["look_points"]
        monkeypatch.setattr(D, "LOOK_WORKSPACE_HEIGHT_M", 0.6)
        present = dict(R.REST_OUT)
        present["r_shoulder_pitch"] += 25.0
        job = {"backend": "mujoco-remote", "identity": IDENT, "needed_posture": "present",
               "trigger": {"code": "RecoveryNeeded", "text": "stuck"}, "live": {},
               "lift_steps_m": [0.05]}
        tall = J.run_plan(job, present=present, neck=None, scene=scene, solve=FakeIK())
        pid = sorted(set(base) & set(tall["recovery"]["look_points"]))[0]
        assert (tall["recovery"]["look_points"][pid]["workspace"]["inside"]
                >= base[pid]["workspace"]["inside"])
