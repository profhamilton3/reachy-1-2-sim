"""#213 stage A: the look planner, its decision and the grading contract
(design note §2.4).

Pure geometry and synthetic depth buffers: no simulator.  Python 3.8
compatible.
"""

import math
import os
import sys

import pytest

_HERE = os.path.dirname(__file__)
for _p in ("../../src", "../../native_mujoco", "."):
    _abs = os.path.join(_HERE, _p)
    if _abs not in sys.path:
        sys.path.insert(0, _abs)

np = pytest.importorskip("numpy")

import capture_grading as CG  # noqa: E402
import swept_grading as SG  # noqa: E402
from reachy_ai.motion import gaze  # noqa: E402
from reachy_ai.motion import kinematics as K  # noqa: E402
from reachy_ai.motion import rig_routes as R  # noqa: E402
from reachy_ai.tasks import recovery_defaults as D  # noqa: E402
from reachy_ai.tasks.recovery import look as L  # noqa: E402
from reachy_ai.tasks.recovery import paths as P  # noqa: E402


def candidate(frm=R.PRESENT_SHUT, to=R.REST_OUT):
    return P.Candidate(
        id="t:look", kind="joint", strategy="retreat:joint", target="REST_OUT",
        arrival_posture="rest",
        points=[P.point_from_pose(frm, "start"), P.point_from_pose(to, "end")])


# -- the vectorised in-frame test equals the scalar one ---------------------------

class TestPointMargins:
    POINTS = [(0.45, 0.0, 0.74), (0.5, -0.3, 0.8), (0.3, 0.4, 0.9), (-0.5, 0.1, 1.1),
              (0.2, 0.0, 0.6), (0.9, 0.9, 0.7)]

    @pytest.mark.parametrize("pitch,yaw", [(0.0, 0.0), (30.0, -20.0), (64.0, 0.0),
                                           (-20.0, 100.0), (10.0, -159.0)])
    @pytest.mark.parametrize("level", ["inter", "out"])
    def test_it_equals_frame_margin_point_by_point(self, pitch, yaw, level):
        cams = gaze.cameras_for_zoom(level)
        many = gaze.point_margins(self.POINTS, pitch, yaw, cams)
        for p, got in zip(self.POINTS, many):
            want = gaze.frame_margin([p], pitch, yaw, cams)
            if math.isinf(want):
                assert math.isinf(got) and got < 0
            else:
                assert got == pytest.approx(want, abs=1e-6)

    def test_the_scalar_functions_are_unchanged(self):
        assert gaze.project((0.45, 0.0, 0.74), 30.0, 0.0)[0] == pytest.approx(
            gaze.project((0.45, 0.0, 0.74), 30.0, 0.0, gaze.CAMERAS[0])[0])


# -- the swept points -------------------------------------------------------------

class TestSweptPoints:
    def test_end_points_and_a_ring_per_capsule_at_the_checks_spacing(self):
        c = candidate()
        pts = L.swept_points(c)
        assert len(pts) > 0 and pts.xyz.shape[1] == 3
        assert pts.step_deg == 2.0 and pts.ring_points == L.LOOK_RING_POINTS == 8
        assert pts.samples == len(P.sample_path(c.points, c.offset, 2.0))

    def test_ring_points_lie_on_the_capsules_surface(self):
        a = np.array([0.0, 0.0, 0.0])
        b = np.array([0.0, 0.0, 0.3])
        pts = L._capsule_points(a, b, 0.035, 8)
        assert len(pts) == 2 + 8
        for p in pts[2:]:
            assert math.hypot(p[0], p[1]) == pytest.approx(0.035)
            assert p[2] == pytest.approx(0.15)

    def test_a_zero_length_capsule_still_gives_points(self):
        pts = L._capsule_points(np.zeros(3), np.zeros(3), 0.02, 8)
        assert len(pts) == 10

    def test_points_inside_the_start_arm_are_left_out_and_counted(self):
        c = candidate()
        pts = L.swept_points(c)
        assert pts.excluded_in_start_volume > 0
        start = P.sample_path(c.points, c.offset, 2.0)[0]
        caps = K.link_capsules(start.joints, "right", start.gripper_deg, hand="tube")
        for p in pts.xyz:
            assert not L._inside_any(p, caps)

    def test_points_are_unique_to_a_tenth_of_a_millimetre(self):
        pts = L.swept_points(candidate())
        keys = {tuple(np.round(p, 4)) for p in pts.xyz}
        assert len(keys) == len(pts)

    def test_the_names_are_stable_and_carry_xyz(self):
        pts = L.swept_points(candidate())
        named = pts.named([0, 3])
        assert [n["name"] for n in named] == ["s00000", "s00003"]
        assert len(named[0]["xyz"]) == 3


# -- the plan ---------------------------------------------------------------------

class TestPlan:
    def test_the_poses_are_inside_the_neck_travel_and_within_the_budget(self):
        plan = L.plan_look(L.swept_points(candidate()))
        assert 1 <= len(plan.poses) <= D.LOOK_MAX_POSES
        for p in plan.poses:
            assert gaze.PITCH_LIMITS[0] <= p.pitch_deg <= gaze.PITCH_LIMITS[1]
            assert gaze.YAW_LIMITS[0] <= p.yaw_deg <= gaze.YAW_LIMITS[1]
            assert p.neck_goals()["neck_roll"] == 0.0

    def test_every_planned_point_is_in_both_frames_at_its_pose_with_the_out_cameras(self):
        pts = L.swept_points(candidate())
        plan = L.plan_look(pts)
        out = gaze.cameras_for_zoom("out")
        assert plan.zoom == "out"
        for pose in plan.poses:
            m = gaze.point_margins(pts.xyz[list(pose.framed)], pose.pitch_deg,
                                   pose.yaw_deg, out)
            assert (m >= 0.0).all()
        covered = set()
        for pose in plan.poses:
            covered.update(pose.framed)
        assert plan.coverage_fraction == pytest.approx(len(covered) / float(len(pts)))
        if not plan.refused:
            assert plan.coverage_fraction == 1.0

    def test_the_look_uses_the_out_intrinsics_and_never_the_inter_ones(self, monkeypatch):
        seen = []
        real = gaze.cameras_for_zoom
        monkeypatch.setattr(gaze, "cameras_for_zoom",
                            lambda level: seen.append(level) or real(level))
        L.plan_look(L.swept_points(candidate()))
        assert seen == ["out"]

    def test_each_new_pose_adds_points_the_earlier_ones_missed(self):
        # two clusters 1.2 m apart cannot share a view
        left = [(-0.3, 0.9 + 0.01 * i, 1.1) for i in range(5)]
        right = [(-0.3, -0.9 - 0.01 * i, 1.1) for i in range(5)]
        sp = L.SweptPoints(np.array(left + right), 0, 1, 2.0)
        plan = L.plan_look(sp)
        assert len(plan.poses) == 2 and not plan.refused
        assert plan.poses[0].new and plan.poses[1].new
        assert set(plan.poses[0].new).isdisjoint(plan.poses[1].new)
        assert set(plan.poses[0].new) | set(plan.poses[1].new) == set(range(10))

    def test_a_pose_budget_too_small_for_the_points_refuses(self):
        left = [(-0.3, 0.9, 1.1)]
        right = [(-0.3, -0.9, 1.1)]
        sp = L.SweptPoints(np.array(left + right), 0, 1, 2.0)
        plan = L.plan_look(sp, max_poses=1)
        assert plan.refused and len(plan.unplanned) == 1 and not plan.unframeable
        assert "not framed by the 1 neck poses allowed" in plan.refusal_reason

    def test_a_point_no_neck_pose_can_frame_is_unseen_already(self):
        # the neck pivot itself is behind both eyes (0.0033 m back along the
        # head's x) at every pose
        inside_head = tuple(gaze.NECK_PIVOT_IN_WORLD)
        sp = L.SweptPoints(np.array([inside_head, (0.45, 0.0, 0.74)]), 0, 1, 2.0)
        plan = L.plan_look(sp)
        assert plan.unframeable == (0,)
        assert plan.refused and "outside both frames" in plan.refusal_reason
        assert plan.to_dict(include_points=True)["unframeable_points"][0]["name"] == "s00000"

    def test_the_plan_is_json_and_grades_only_the_points_framed_at_a_pose(self):
        import json
        plan = L.plan_look(L.swept_points(candidate()))
        d = plan.to_dict()
        json.dumps(d)
        assert d["input_source"] == "sim_truth" and d["zoom"] == "out"
        graded = plan.points_to_grade(0)
        assert len(graded) == len(plan.poses[0].framed)
        assert set(graded[0]) == {"name", "xyz"}

    def test_an_empty_point_set_needs_no_look(self):
        plan = L.plan_look(L.SweptPoints(np.zeros((0, 3)), 0, 1, 2.0))
        assert plan.poses == [] and not plan.refused and plan.coverage_fraction == 1.0


# -- the decision -----------------------------------------------------------------

def _plan(n_points=4, poses=2, unframeable=()):
    pts = L.SweptPoints(np.zeros((n_points, 3)), 0, 1, 2.0)
    ps = [L.LookPose(0.0, 0.0, tuple(range(n_points)), tuple(range(n_points)), 10.0)
          for _ in range(poses)]
    return L.LookPlan("out", ps, pts, tuple(unframeable), (), D.LOOK_MAX_POSES)


def _graded(*seen_by_name):
    return [{"name": L.point_name(i), "seen": bool(s)} for i, s in enumerate(seen_by_name)]


class TestDecision:
    def test_every_point_seen_proceeds(self):
        d = L.look_decision(_plan(), [_graded(1, 1, 1, 1)])
        assert d.action == L.PROCEED and d.coverage_fraction == 1.0 and d.unseen == ()

    def test_some_unseen_with_poses_left_looks_again(self):
        d = L.look_decision(_plan(poses=2), [_graded(1, 1, 0, 1)])
        assert d.action == L.NEXT_POSE and d.next_pose == 1 and d.unseen == (2,)

    def test_a_point_seen_at_a_later_pose_counts(self):
        d = L.look_decision(_plan(poses=2), [_graded(1, 1, 0, 1), _graded(0, 0, 1, 0)])
        assert d.action == L.PROCEED

    def test_unseen_with_no_pose_left_refuses(self):
        d = L.look_decision(_plan(poses=2), [_graded(1, 1, 0, 1), _graded(1, 1, 0, 1)])
        assert d.action == L.REFUSE and d.unseen == (2,)
        assert "unseen" in d.reason and "not assumed free" not in d.reason

    def test_nothing_graded_yet_asks_for_the_first_pose(self):
        d = L.look_decision(_plan(), [])
        assert d.action == L.NEXT_POSE and d.next_pose == 0 and len(d.unseen) == 4

    def test_an_unframeable_point_refuses_before_any_look(self):
        d = L.look_decision(_plan(unframeable=(1,)), [])
        assert d.action == L.REFUSE and "outside both frames" in d.reason

    def test_a_point_never_graded_is_unseen_not_assumed_free(self):
        d = L.look_decision(_plan(poses=1), [[{"name": "s00000", "seen": True}]])
        assert d.action == L.REFUSE and d.unseen == (1, 2, 3)

    def test_seen_must_be_true_not_merely_present(self):
        d = L.look_decision(_plan(poses=1), [[{"name": "s00000", "seen": None},
                                              {"name": "s00001", "seen": False}]])
        assert d.action == L.REFUSE

    def test_the_decision_serialises_and_says_it_is_truth(self):
        import json
        d = L.look_decision(_plan(), [_graded(1, 1, 1, 1)]).to_dict()
        json.dumps(d)
        assert d["input_source"] == "sim_truth" and d["action"] == "proceed"


# -- the grading contract stage B implements -----------------------------------

W, H = 64, 48
FOVY = 60.0
CAM_POS = (0.0, 0.0, 0.0)
CAM_MAT = np.eye(3)            # looks down -Z, +X right, +Y up


def buffers(background=5.0):
    return np.full((H, W), background), np.zeros((H, W), dtype=int)


def point_at_depth(d, x=0.0, y=0.0):
    return {"name": "p", "xyz": (x, y, -d)}


def grade(depth, seg, pts, tol=D.CONFIRM_DEPTH_TOL_M, names=None):
    return SG.grade_swept_points(depth, seg, pts, CAM_POS, CAM_MAT, FOVY, tol, names)


def centre_pixel():
    return H // 2, W // 2


class TestGrading:
    def test_open_space_is_seen(self):
        depth, seg = buffers()
        g = grade(depth, seg, [point_at_depth(1.0)])[0]
        assert g["in_frame"] and g["seen"] and not g["hidden"]
        assert g["block_px"] == 9 and g["occluded_pixels"] == 0

    def test_the_projection_is_capture_gradings(self):
        depth, seg = buffers()
        pt = point_at_depth(1.0, x=0.1, y=-0.05)
        g = grade(depth, seg, [pt])[0]
        want = CG.project_point(pt["xyz"], CAM_POS, CAM_MAT, FOVY, W, H)
        assert g["u"] == pytest.approx(want["u"], abs=0.01)
        assert g["v"] == pytest.approx(want["v"], abs=0.01)
        assert g["depth_m"] == pytest.approx(1.0)

    def test_something_nearer_than_the_tolerance_hides_it(self):
        depth, seg = buffers()
        iy, ix = centre_pixel()
        depth[iy - 3:iy + 4, ix - 3:ix + 4] = 0.8          # a body 20 cm in front
        seg[iy - 3:iy + 4, ix - 3:ix + 4] = 7
        g = grade(depth, seg, [point_at_depth(1.0)], names={7: "r_forearm"})[0]
        assert g["hidden"] and not g["seen"]
        assert g["nearest_occluder"] == "r_forearm" and g["occluded_pixels"] == 9

    def test_a_surface_within_the_tolerance_in_front_still_lets_it_be_seen(self):
        depth, seg = buffers()
        iy, ix = centre_pixel()
        depth[iy - 2:iy + 3, ix - 2:ix + 3] = 1.0 - D.CONFIRM_DEPTH_TOL_M + 0.001
        assert grade(depth, seg, [point_at_depth(1.0)])[0]["seen"]
        depth[iy - 2:iy + 3, ix - 2:ix + 3] = 1.0 - D.CONFIRM_DEPTH_TOL_M - 0.001
        assert grade(depth, seg, [point_at_depth(1.0)])[0]["hidden"]

    def test_the_tolerance_is_the_one_in_the_config(self):
        depth, seg = buffers()
        iy, ix = centre_pixel()
        depth[iy, ix] = 0.9                                 # 10 cm in front
        assert grade(depth, seg, [point_at_depth(1.0)], tol=D.CONFIRM_DEPTH_TOL_M)[0]["hidden"]
        assert grade(depth, seg, [point_at_depth(1.0)], tol=0.11)[0]["seen"]

    def test_all_nine_pixels_must_be_clear_one_near_neighbour_hides_it(self):
        depth, seg = buffers()
        iy, ix = centre_pixel()
        depth[iy + 1, ix + 1] = 0.5                          # the 3 x 3 block's corner
        g = grade(depth, seg, [point_at_depth(1.0)])[0]
        assert g["hidden"] and g["occluded_pixels"] == 1
        depth[iy + 1, ix + 1] = 5.0
        depth[iy + 2, ix + 2] = 0.5                          # two pixels away: outside
        assert grade(depth, seg, [point_at_depth(1.0)])[0]["seen"]

    def test_the_arm_itself_in_front_hides_it_with_no_own_body_exemption(self):
        depth, seg = buffers()
        iy, ix = centre_pixel()
        depth[iy - 3:iy + 4, ix - 3:ix + 4] = 0.7
        seg[iy - 3:iy + 4, ix - 3:ix + 4] = 3               # the arm's own body
        pt = point_at_depth(1.0)
        swept = grade(depth, seg, [pt])[0]
        assert swept["hidden"]
        # the tip grading of #215 would call the same pixels the hand and SEE it
        tip = CG.grade_point(depth, seg, pt["xyz"], CAM_POS, CAM_MAT, FOVY, {3},
                             0.015, D.CONFIRM_DEPTH_TOL_M)
        assert tip["hidden"] is False

    def test_a_point_out_of_frame_or_behind_the_camera_is_not_seen(self):
        depth, seg = buffers()
        off = grade(depth, seg, [point_at_depth(1.0, x=5.0)])[0]
        assert not off["in_frame"] and not off["seen"] and not off["hidden"]
        assert off["reason"] == CG.REASON_OUT_OF_FRAME
        behind = grade(depth, seg, [{"name": "b", "xyz": (0.0, 0.0, 1.0)}])[0]
        assert behind["reason"] == CG.REASON_BEHIND_CAMERA and not behind["seen"]

    def test_a_point_at_the_image_edge_uses_the_clipped_block(self):
        depth, seg = buffers()
        # u just inside the left edge
        f = (H / 2.0) / math.tan(math.radians(FOVY) / 2.0)
        x = -(W / 2.0 - 0.25) / f
        g = grade(depth, seg, [point_at_depth(1.0, x=x)])[0]
        assert g["in_frame"] and g["seen"] and g["block_px"] == 6

    def test_a_nan_depth_hides_rather_than_passes(self):
        depth, seg = buffers()
        iy, ix = centre_pixel()
        depth[iy, ix] = np.nan
        assert grade(depth, seg, [point_at_depth(1.0)])[0]["hidden"]

    def test_the_two_eyes_combine_to_seen_in_both(self):
        depth, seg = buffers()
        occluded = depth.copy()
        iy, ix = centre_pixel()
        occluded[iy, ix] = 0.2
        pts = [point_at_depth(1.0)]
        a = grade(depth, seg, pts)
        b = grade(occluded, seg, pts)
        both = SG.seen_in_both(a, b)[0]
        assert both["left"] and not both["right"] and not both["seen"]
        assert SG.seen_in_both(a, a)[0]["seen"] is True
        assert both["input_source"] == "sim_truth"
        with pytest.raises(ValueError):
            SG.seen_in_both(a, [{"name": "other", "seen": True, "hidden": False,
                                 "in_frame": True}])

    def test_the_combined_records_feed_look_decision(self):
        depth, seg = buffers()
        pts = [dict(point_at_depth(1.0), name=L.point_name(0)),
               dict(point_at_depth(1.0, x=0.1), name=L.point_name(1))]
        both = SG.seen_in_both(grade(depth, seg, pts), grade(depth, seg, pts))
        d = L.look_decision(_plan(n_points=2, poses=1), [both])
        assert d.action == L.PROCEED
