"""#213, owner decision 2026-11-30: the MODEL-SIDE line-of-sight prediction and the
line-of-sight look planner built on it (`visibility`, `look.plan_look(visibility=)`).

The prediction is the kinematic and scene model only; simulator truth grades the look
and is never fed to the plan.  The tests that compare it with the grade need MuJoCo
and are skipped where it is not installed (the compatibility container).
Python 3.8 compatible.
"""

import ast
import math
import os
import sys

import pytest

_HERE = os.path.dirname(__file__)
for _p in ("../../src", "../../native_mujoco"):
    _abs = os.path.join(_HERE, _p)
    if _abs not in sys.path:
        sys.path.insert(0, _abs)

np = pytest.importorskip("numpy")

from reachy_ai.motion import gaze  # noqa: E402
from reachy_ai.motion import rig_routes as R  # noqa: E402
from reachy_ai.tasks import recovery_defaults as D  # noqa: E402
from reachy_ai.tasks.recovery import candidates as CA  # noqa: E402
from reachy_ai.tasks.recovery import look as L  # noqa: E402
from reachy_ai.tasks.recovery import reseat as RS  # noqa: E402
from reachy_ai.tasks.recovery import visibility as V  # noqa: E402

SRC = os.path.join(_HERE, "../../src/reachy_ai/tasks/recovery")
IDENT_ROT = ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0))


def model_at(delta, joint="r_elbow_pitch"):
    present = dict(R.REST)
    present[joint] += delta
    vm = V.VisibilityModel.for_start([present[n] for n in R.ARM7], present["r_gripper"])
    return present, vm


# -- the model is a model --------------------------------------------------------------

class TestNoTruth:
    @pytest.mark.parametrize("fname", ["visibility.py", "look.py", "board_bound.py", "plan.py"])
    def test_the_plan_never_imports_a_render_or_the_grade(self, fname):
        tree = ast.parse(open(os.path.join(SRC, fname)).read())
        names = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                names.update(a.name.split(".")[0] for a in node.names)
            elif isinstance(node, ast.ImportFrom) and node.module:
                names.add(node.module.split(".")[0])
        assert not names & {"mujoco", "renderer", "capture_grading", "swept_grading",
                            "simulation_core"}, names

    def test_the_planner_takes_a_model_not_buffers(self):
        import inspect
        params = inspect.signature(L.plan_look).parameters
        assert "visibility" in params
        for banned in ("depth", "seg", "render", "frame", "image"):
            assert banned not in params


# -- the ray primitives -----------------------------------------------------------------

def blocked(prims, eye, point, tol=0.04):
    vm = V.VisibilityModel(prims, tol_m=tol)
    eye = np.array(eye, float)
    axis = np.array([1.0, 0.0, 0.0])
    return bool(vm._blocked(eye, axis, np.array([point], float))[0])


class TestPrimitives:
    EYE = (0.0, 0.0, 0.0)

    def test_a_sphere_between_eye_and_point_blocks(self):
        s = V.Primitive("s", "sphere", (0.5, 0.0, 0.0), r=0.05)
        assert blocked([s], self.EYE, (1.0, 0.0, 0.0))

    def test_a_sphere_beside_the_ray_does_not(self):
        s = V.Primitive("s", "sphere", (0.5, 0.2, 0.0), r=0.05)
        assert not blocked([s], self.EYE, (1.0, 0.0, 0.0))

    def test_a_sphere_beyond_the_point_does_not(self):
        s = V.Primitive("s", "sphere", (1.5, 0.0, 0.0), r=0.05)
        assert not blocked([s], self.EYE, (1.0, 0.0, 0.0))

    def test_a_surface_within_the_depth_tolerance_of_the_point_does_not_hide_it(self):
        s = V.Primitive("s", "sphere", (0.99, 0.0, 0.0), r=0.02)       # front face at 0.97
        assert not blocked([s], self.EYE, (1.0, 0.0, 0.0), tol=0.04)
        assert blocked([s], self.EYE, (1.0, 0.0, 0.0), tol=0.01)

    def test_a_capsule_blocks_across_its_length_and_not_past_its_end(self):
        c = V.Primitive("c", "capsule", (0.5, -0.1, 0.0), (0.5, 0.1, 0.0), 0.02)
        assert blocked([c], self.EYE, (1.0, 0.05, 0.0))
        assert not blocked([c], self.EYE, (1.0, 0.25, 0.0))

    def test_a_box_blocks_and_a_rotated_box_blocks_where_it_is(self):
        b = V.Primitive("b", "box", (0.5, 0.0, 0.0), half=(0.02, 0.1, 0.1), rot=IDENT_ROT)
        assert blocked([b], self.EYE, (1.0, 0.0, 0.0))
        assert not blocked([b], self.EYE, (1.0, 0.0, 0.5))
        a = math.radians(45.0)
        rot = ((math.cos(a), -math.sin(a), 0.0), (math.sin(a), math.cos(a), 0.0), (0.0, 0.0, 1.0))
        narrow = V.Primitive("n", "box", (0.5, 0.0, 0.0), half=(0.01, 0.15, 0.1), rot=rot)
        assert blocked([narrow], self.EYE, (1.0, 0.0, 0.0))
        assert not blocked([narrow], self.EYE, (1.0, 0.4, 0.0))

    def test_a_cylinder_blocks_through_its_side_and_its_cap(self):
        cyl = V.Primitive("c", "cylinder", (0.5, 0.0, 0.0), r=0.05, h=0.1, rot=IDENT_ROT)
        assert blocked([cyl], self.EYE, (1.0, 0.0, 0.0))
        assert not blocked([cyl], self.EYE, (1.0, 0.3, 0.0))
        # looking down at a point under a standing cylinder: through the cap
        down = V.Primitive("d", "cylinder", (0.0, 0.0, 0.5), r=0.05, h=0.05, rot=IDENT_ROT)
        assert blocked([down], (0.0, 0.0, 1.0), (0.0, 0.0, 0.0))

    def test_the_far_end_is_cut_short_so_a_point_on_a_surface_is_seen(self):
        """A point on the surface of the body the ray ends at is not hidden by it."""
        b = V.Primitive("b", "box", (1.0, 0.0, 0.0), half=(0.05, 0.1, 0.1), rot=IDENT_ROT)
        assert not blocked([b], self.EYE, (0.95, 0.0, 0.0))

    def test_no_occluders_means_visible_exactly_where_framed(self):
        vm = V.VisibilityModel([])
        rng = np.random.default_rng(0)
        pts = np.array([0.4, -0.2, 0.9]) + rng.normal(scale=0.2, size=(200, 3))
        got = vm.visible(pts, 40.0, -30.0)
        cams = gaze.cameras_for_zoom("out")
        want = gaze.point_margins(pts, 40.0, -30.0, cams) >= 0.0
        assert (got["both"] == want).all()

    def test_the_eye_positions_are_the_gaze_cameras(self):
        pos, axis = V.eyes(30.0, 20.0)
        b = math.radians(gaze.BUILT_IN_PITCH_DEG + 30.0)
        yw = math.radians(20.0)
        hx = np.array((math.cos(b) * math.cos(yw), math.sin(yw), -math.sin(b) * math.cos(yw)))
        assert np.allclose(axis, hx)
        # a point on the optical axis projects to the image centre of each eye
        for (name, _y, _fx, _fy), eye in zip(gaze.cameras_for_zoom("out"), pos):
            target = eye + 0.5 * hx
            u, v = gaze.project(tuple(target), 30.0, 20.0, gaze.cameras_for_zoom("out")[
                [c[0] for c in gaze.cameras_for_zoom("out")].index(name)])
            assert abs(u - gaze.IMAGE_SIZE[0] / 2) < 1e-6 and abs(v - gaze.IMAGE_SIZE[1] / 2) < 1e-6


# -- the robot's own bodies ----------------------------------------------------------------

class TestRobotBodies:
    def test_the_static_bodies_and_the_arm_at_its_start_are_occluders(self):
        present, vm = model_at(-20.0)
        names = {p.name for p in vm.primitives}
        assert {"torso", "pedestal", "r_shoulder", "r_upper_arm", "r_forearm", "r_hand",
                "r_elbow", "r_wrist"} <= names

    def test_the_head_and_the_left_arm_are_not_occluders(self):
        """The eyes are in the head, and the left arm is in a geom group the renderer
        does not draw."""
        _present, vm = model_at(0.0)
        assert not any(p.name.startswith(("head", "l_", "antenna")) for p in vm.primitives)

    def test_the_torso_hides_a_point_behind_it(self):
        _present, vm = model_at(0.0)
        eye = np.array([0.30, 0.0, 1.30])
        behind = np.array([[0.12, 0.0, 1.0]])             # the far side of the torso box
        axis = (behind[0] - eye) / np.linalg.norm(behind[0] - eye)
        assert vm._blocked(eye, axis, behind)[0]

    def test_scene_parts_are_occluders_when_given(self):
        from reachy_ai.scene.awareness import SceneModel
        scene = SceneModel.from_yaml(os.path.join(_HERE, "../../scenes/FWDCenterLabSivaPool.yaml"))
        prims = V.scene_primitives(scene)
        ids = {p.name for p in prims}
        assert "table_top" in ids and "red_cube" in ids
        assert not any(p.name.startswith("cell_") for p in prims)    # the taped grid is a marking

    def test_relevant_to_drops_far_occluders_and_keeps_the_answers(self):
        from reachy_ai.scene.awareness import SceneModel
        scene = SceneModel.from_yaml(os.path.join(_HERE, "../../scenes/FWDCenterLabSivaPool.yaml"))
        present = dict(R.REST)
        full = V.VisibilityModel.for_start([present[n] for n in R.ARM7], present["r_gripper"], scene)
        rng = np.random.default_rng(3)
        pts = np.array([0.3, -0.3, 0.85]) + rng.normal(scale=0.08, size=(300, 3))
        small = full.relevant_to(pts)
        assert len(small.primitives) < len(full.primitives)
        for pose in ((45.0, -50.0), (20.0, 10.0), (60.0, -120.0)):
            assert (full.visible(pts, *pose)["both"] == small.visible(pts, *pose)["both"]).all()


# -- the planner ----------------------------------------------------------------------------

STARTS = [("r_arm_yaw", 15.0), ("r_shoulder_pitch", -15.0), ("r_elbow_pitch", -20.0),
          ("r_shoulder_roll", -9.0), ("r_arm_yaw", -9.0)]


def reseat_points(joint, delta):
    present = dict(R.REST)
    present[joint] += delta
    plan, _why = RS.reseat_plan(present)
    assert plan is not None
    return present, L.swept_points(CA.reseat_candidate(plan))


class TestLineOfSightPlanner:
    @pytest.mark.parametrize("joint,delta", STARTS)
    def test_it_beats_or_equals_the_framing_planner_on_predicted_sight(self, joint, delta):
        present, pts = reseat_points(joint, delta)
        vm = V.VisibilityModel.for_start([present[n] for n in R.ARM7], present["r_gripper"])
        los = L.plan_look(pts, visibility=vm)
        fr = L.plan_look(pts)
        seen = np.zeros(len(pts), bool)
        for pose in fr.poses:                         # what the framing poses would see
            seen |= vm.visible(pts.xyz, pose.pitch_deg, pose.yaw_deg)["both"]
        framing_fraction = float(seen.mean())
        assert los.predicted_seen_fraction >= framing_fraction - 1e-9
        assert los.cover == "line_of_sight" and fr.cover == "framing"

    def test_it_is_strictly_better_where_the_framing_pose_looks_into_the_shadow(self):
        present, pts = reseat_points("r_arm_yaw", 15.0)
        vm = V.VisibilityModel.for_start([present[n] for n in R.ARM7], present["r_gripper"])
        los = L.plan_look(pts, visibility=vm)
        fr = L.plan_look(pts)
        seen = np.zeros(len(pts), bool)
        for pose in fr.poses:
            seen |= vm.visible(pts.xyz, pose.pitch_deg, pose.yaw_deg)["both"]
        assert los.predicted_seen_fraction > float(seen.mean())

    def test_the_poses_are_inside_the_neck_travel_and_within_the_bound(self):
        present, pts = reseat_points("r_elbow_pitch", -20.0)
        vm = V.VisibilityModel.for_start([present[n] for n in R.ARM7], present["r_gripper"])
        los = L.plan_look(pts, visibility=vm)
        assert 1 <= len(los.poses) <= D.LOOK_MAX_POSES == 4
        for p in los.poses:
            assert gaze.PITCH_LIMITS[0] <= p.pitch_deg <= gaze.PITCH_LIMITS[1]
            assert gaze.YAW_LIMITS[0] <= p.yaw_deg <= gaze.YAW_LIMITS[1]

    def test_every_pose_lists_what_it_frames_for_the_grade(self):
        present, pts = reseat_points("r_elbow_pitch", -20.0)
        vm = V.VisibilityModel.for_start([present[n] for n in R.ARM7], present["r_gripper"])
        los = L.plan_look(pts, visibility=vm)
        cams = gaze.cameras_for_zoom("out")
        for p in los.poses:
            m = gaze.point_margins(pts.xyz, p.pitch_deg, p.yaw_deg, cams)
            assert set(p.framed) == set(int(i) for i in np.nonzero(m >= 0.0)[0])
            # predicted seen only with the neck-offset margin inside the frame
            assert all(m[i] >= los.neck_margin_px for i in p.seen_pred)
            assert set(p.seen_pred) <= set(p.framed)

    def test_the_neck_offset_is_a_framing_margin_in_the_plan(self):
        present, pts = reseat_points("r_elbow_pitch", -20.0)
        vm = V.VisibilityModel.for_start([present[n] for n in R.ARM7], present["r_gripper"])
        los = L.plan_look(pts, visibility=vm)
        f = gaze.cameras_for_zoom("out")[0][2]
        assert los.neck_margin_px == pytest.approx(f * math.tan(math.radians(D.LOOK_NECK_OFFSET_DEG)))
        assert los.neck_margin_px > 4.0
        wide = L.plan_look(pts, visibility=vm, neck_offset_deg=0.0)
        assert wide.neck_margin_px == 0.0

    def test_a_pose_the_offset_would_push_off_frame_is_not_chosen_for_a_point_on_the_edge(self):
        present, pts = reseat_points("r_elbow_pitch", -20.0)
        vm = V.VisibilityModel.for_start([present[n] for n in R.ARM7], present["r_gripper"])
        cams = gaze.cameras_for_zoom("out")
        los = L.plan_look(pts, visibility=vm)
        for p in los.poses:
            for i in p.seen_pred:
                for dp in (-D.LOOK_NECK_OFFSET_DEG, D.LOOK_NECK_OFFSET_DEG):
                    m = gaze.point_margins(pts.xyz[i:i + 1], p.pitch_deg + dp, p.yaw_deg, cams)
                    assert m[0] >= -1.0            # still in frame to within a pixel

    def test_without_a_model_it_is_the_framing_cover_unchanged(self):
        present, pts = reseat_points("r_arm_yaw", -9.0)
        plan = L.plan_look(pts)
        assert plan.cover == "framing" and all(not p.seen_pred for p in plan.poses)

    def test_the_plan_dict_says_how_it_was_covered(self):
        present, pts = reseat_points("r_arm_yaw", -9.0)
        vm = V.VisibilityModel.for_start([present[n] for n in R.ARM7], present["r_gripper"])
        d = L.plan_look(pts, visibility=vm).to_dict()
        assert d["cover"] == "line_of_sight" and "predicted_seen_fraction" in d
        assert "predicted_hidden" in d and d["neck_margin_px"] > 0

    def test_plan_recovery_plans_by_line_of_sight_unless_told_not_to(self):
        from reachy_ai.scene.awareness import SceneModel
        from reachy_ai.tasks.recovery import plan as PL
        scene = SceneModel.from_yaml(os.path.join(_HERE, "../../scenes/FWDCenterLabSivaPool.yaml"))
        present = dict(R.REST)
        present["r_arm_yaw"] += 15.0
        kw = dict(scene=scene, trigger_code="RecoveryNeeded", backend="mujoco-remote",
                  identity=__import__("reachy_ai.experience.models", fromlist=["x"]).SimulatorIdentity(
                      model_sha256="abc", backend_name="native_mujoco"),
                  env={}, needed_posture="rest", stop_after_first=True, lift_steps_m=(0.05,),
                  solve=lambda *a, **k: [R.PRESENT[n] for n in R.ARM7])
        got = PL.plan_recovery(present, **kw)
        assert got.proposals and all(p.look.cover == "line_of_sight" for p in got.proposals)
        off = PL.plan_recovery(present, line_of_sight=False, **kw)
        assert off.proposals and all(p.look.cover == "framing" for p in off.proposals)
        PL.assert_normal_set(got.proposal_set)                   # N2 still holds


# -- the recorded offline cases (the grade's truth, kept as data) -----------------------------

class TestRecordedCases:
    FIXTURE = os.path.join(_HERE, "../fixtures/look_los_cases.json")

    def cases(self):
        import json
        with open(self.FIXTURE) as handle:
            return json.load(handle)

    def test_the_los_poses_see_at_least_what_the_framing_poses_saw_by_the_grade(self):
        doc = self.cases()
        assert len(doc["cases"]) >= 100, "the fixture is the offline re-run's cases"
        worse = [c for c in doc["cases"] if c["los_truth_coverage"] < c["framing_truth_coverage"] - 0.005]
        assert not worse, worse[:3]

    def test_it_is_better_on_most_cases(self):
        doc = self.cases()
        better = [c for c in doc["cases"] if c["los_truth_coverage"] > c["framing_truth_coverage"] + 0.005]
        assert len(better) > 0.8 * len(doc["cases"])

    def test_the_fixture_names_its_source_and_the_grade(self):
        doc = self.cases()
        assert doc["input_source"] == "sim_truth" and "provenance" in doc


# -- against the render (MuJoCo, host only) ------------------------------------------------------

class TestAgainstTheGrade:
    @pytest.fixture(scope="class")
    def world(self):
        mujoco = pytest.importorskip("mujoco", reason="MuJoCo is not installed here, so the "
                                     "prediction was not compared with the render")
        from calibration import apply_to_model, load_calibration
        from renderer import StereoRenderer
        from simulation_core import SimulationCore
        root = os.path.join(_HERE, "../..")
        core = SimulationCore.from_paths(os.path.join(root, "native_mujoco/model/reachy_1_2.xml"),
                                         os.path.join(root, "scenes/FWDCenterLabSivaPool.yaml"))
        apply_to_model(load_calibration(os.path.join(root, "scenes/calibration_measured_2026_08_27.yaml")),
                       core.model)
        renderer = StereoRenderer(core.model, width=640, height=480)
        renderer.set_zoom(gaze.fov_y_out_deg(640, 480))
        yield mujoco, core, renderer
        renderer.close()

    def test_the_static_numbers_are_the_mjcf(self, world):
        mujoco, core, _r = world
        m, d = core.model, core.data
        mujoco.mj_forward(m, d)

        def geom(name):
            return mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, name)
        g = geom("torso_main")
        assert np.allclose(d.geom_xpos[g], V.TORSO_BOX_CENTER, atol=1e-4)
        assert np.allclose(m.geom_size[g], V.TORSO_BOX_HALF, atol=1e-6)
        assert np.allclose(d.geom_xmat[g].reshape(3, 3), np.array(V.TORSO_BOX_ROT), atol=1e-4)
        g = geom("pedestal_geom")
        assert np.allclose(d.geom_xpos[g], V.PEDESTAL_CENTER, atol=1e-4)
        assert m.geom_size[g][0] == pytest.approx(V.PEDESTAL_RADIUS_M)
        assert m.geom_size[g][1] == pytest.approx(V.PEDESTAL_HALF_HEIGHT_M)
        g = geom("r_shoulder_ball")
        assert np.allclose(d.geom_xpos[g], V.R_SHOULDER_BALL_CENTER, atol=1e-4)
        assert m.geom_size[g][0] == pytest.approx(V.R_SHOULDER_BALL_RADIUS_M)
        assert m.geom_size[geom("r_elbow_ball")][0] == pytest.approx(V.R_ELBOW_BALL_RADIUS_M)
        assert m.geom_size[geom("r_wrist_ball")][0] == pytest.approx(V.R_WRIST_BALL_RADIUS_M)

    def test_the_left_arm_is_in_a_group_the_renderer_does_not_draw(self, world):
        mujoco, core, _r = world
        m = core.model
        opt = mujoco.MjvOption()
        for name in ("l_upper_arm_cap", "l_forearm_cap", "l_thumb_body"):
            g = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, name)
            assert not opt.geomgroup[int(m.geom_group[g])]

    def test_the_prediction_agrees_with_the_grade_on_the_points_in_both_frames(self, world):
        import math as _m
        mujoco, core, renderer = world
        from capture_grading import project_point
        from joint_map import by_name
        from swept_grading import grade_swept_points
        m, d = core.model, core.data
        present = dict(R.REST)
        for n in R.R_JOINTS:
            d.qpos[m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, n)]] = \
                by_name(n).sdk_deg_to_mjcf_rad(present[n])
        from reachy_ai.scene.awareness import SceneModel
        scene = SceneModel.from_yaml(os.path.join(_HERE, "../../scenes/FWDCenterLabSivaPool.yaml"))
        vm = V.VisibilityModel.for_start([present[n] for n in R.ARM7], present["r_gripper"], scene)
        rng = np.random.default_rng(7)
        pts = np.array([0.30, -0.28, 0.9]) + rng.normal(scale=0.12, size=(400, 3))
        named = [{"name": str(i), "xyz": [float(v) for v in p]} for i, p in enumerate(pts)]
        agree = total = false_visible = hidden = 0
        for pitch, yaw in ((39.0, -55.0), (55.0, -20.0), (20.0, -90.0), (60.0, -63.0)):
            for name, deg in (("neck_pitch", pitch), ("neck_yaw", yaw)):
                jid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, name)
                d.qpos[m.jnt_qposadr[jid]] = by_name(name).sdk_deg_to_mjcf_rad(deg)
            mujoco.mj_forward(m, d)
            cap = renderer.render_capture(d)
            seen = np.ones(len(pts), bool)
            inframe = np.ones(len(pts), bool)
            for cam in ("left_camera", "right_camera"):
                cr = cap[cam]
                g = grade_swept_points(cr.depth, cr.seg, named, cr.cam_pos, cr.cam_mat,
                                       cr.fovy_deg, D.CONFIRM_DEPTH_TOL_M, None)
                seen &= np.array([x["seen"] for x in g])
                inframe &= np.array([x["in_frame"] for x in g])
            pred = vm.visible(pts, pitch, yaw)["both"]
            sel = inframe
            agree += int((pred[sel] == seen[sel]).sum())
            total += int(sel.sum())
            false_visible += int((pred[sel] & ~seen[sel]).sum())
            hidden += int((~seen[sel]).sum())
        assert total > 300
        assert agree / total >= 0.97, (agree, total)
        assert false_visible <= 0.03 * max(hidden, 1)
