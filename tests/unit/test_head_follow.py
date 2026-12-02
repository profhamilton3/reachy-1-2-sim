"""#215: head follows the arm.  The pure logic and the OUT intrinsics.

Nothing here moves anything.  Python 3.8 compatible (it runs in the container
suite too); the two tests that need `mujoco` or `native_mujoco` skip cleanly
without them, and say why.
"""

import math
import os
import sys

import pytest

_ROOT = os.path.join(os.path.dirname(__file__), "..", "..")
sys.path.insert(0, os.path.join(_ROOT, "src"))

from reachy_ai.motion import gaze  # noqa: E402
from reachy_ai.motion import head_follow as HF  # noqa: E402
from reachy_ai.motion import rig_routes as R  # noqa: E402
from reachy_ai.tasks import recovery_defaults as D  # noqa: E402


# -- the one config module -------------------------------------------------

class TestRecoveryDefaults:
    def test_the_head_follow_rows_are_the_design_note_values(self):
        assert D.HEAD_FOLLOW_SPEED_DEG_S == 40.0
        assert D.HEAD_FOLLOW_RATE_HZ == 5.0
        assert D.HEAD_FOLLOW_DEADBAND_DEG == 2.0

    def test_the_two_grading_rows_this_issue_adds(self):
        assert D.CONFIRM_WINDOW_M == 0.015
        assert not hasattr(D, "CONFIRM_WINDOW_PX")
        assert D.CONFIRM_DEPTH_TOL_M == 0.04

    def test_values_in_force_names_every_constant(self):
        v = D.values_in_force()
        # The #215 rows, then the #213 rows (tests/unit/test_recovery_defaults.py
        # pins those).  A row added by a later issue extends this set in that
        # issue's PR; nothing here is loosened.
        assert set(v) == {"HEAD_FOLLOW_SPEED_DEG_S", "HEAD_FOLLOW_RATE_HZ",
                          "HEAD_FOLLOW_DEADBAND_DEG", "CONFIRM_WINDOW_M",
                          "CONFIRM_DEPTH_TOL_M",
                          "RESEAT_RADIUS_DEG", "RESEAT_LANDING_MARGIN_DEG",
                          "RECOVER_SPEED_DEG_S", "RECOVER_LEG_MAX_DEG",
                          "RETREAT_LIFT_STEPS_M", "LOOK_MAX_POSES",
                          "START_CLUSTER_BIN_DEG", "RETREAT_RULE_VERSION",
                          "RESEAT_CONTACT_FORCE_FACTOR",
                          # the look rule's rows (#213, owner decision 2026-11-30)
                          "LOOK_ROBOT_SHADOW_MAX_FRACTION", "LOOK_BOARD_READ_MAX_AGE_S",
                          "LOOK_BOARD_CELL_MARGIN_M", "LOOK_NECK_OFFSET_DEG",
                          # the workspace rows (#213, owner decisions 2026-11-30)
                          "LOOK_WORKSPACE_HEIGHT_M", "LOOK_WORKSPACE_KEEPOUT_M",
                          # the owner-set promotion count (#214a)
                          "PROMOTION_K",
                          # the physics rollout (#248)
                          "ROLLOUT_LEGS", "ROLLOUT_HOLD_S", "ROLLOUT_MAX_SIM_S",
                          "ROLLOUT_BUDGET_S",
                          # #248b (owner decision D1): the override's acceptance bounds
                          "ROLLOUT_ACCEPT_DEPTH_M", "ROLLOUT_ACCEPT_FORCE_FACTOR"}
        assert v["HEAD_FOLLOW_RATE_HZ"] == D.HEAD_FOLLOW_RATE_HZ

    def test_no_later_issue_constants_yet(self):
        # #214b/#214c and later: orientation classes and seeding.
        assert D.PROMOTION_K == 3                    # owner-set (#214a)
        # #248, provisional: what the rollout looks at and its bounds
        assert (D.ROLLOUT_LEGS, D.ROLLOUT_HOLD_S, D.ROLLOUT_MAX_SIM_S,
                D.ROLLOUT_BUDGET_S) == (6, 0.1, 8.0, 5.0)
        # #248b, provisional: how far past its rollout a predicted pair may go
        assert (D.ROLLOUT_ACCEPT_DEPTH_M, D.ROLLOUT_ACCEPT_FORCE_FACTOR) == (1.0e-3, 1.5)
        for name in ("ORIENTATION_UPRIGHT_MAX_DEG",
                     "ORIENTATION_LYING_MIN_DEG", "SEED_POSE_JITTER_MM",
                     "SEED_YAW_JITTER_DEG"):
            assert not hasattr(D, name), name

    def test_the_numbers_are_not_restated_in_head_follow(self):
        import inspect
        src = inspect.getsource(HF)
        for literal in ("40.0", "5.0", "2.0"):
            assert literal not in src.replace("1.0", "")


# -- OUT intrinsics ----------------------------------------------------------

class TestOutIntrinsics:
    def test_inter_and_zero_are_exactly_the_measured_cameras(self):
        assert gaze.cameras_for_zoom("inter") is gaze.CAMERAS
        assert gaze.cameras_for_zoom("zero") is gaze.CAMERAS
        assert gaze.cameras_for_zoom("INTER") is gaze.CAMERAS

    def test_out_is_square_pixel_from_the_diagonal(self):
        fovy = gaze.fov_y_out_deg()
        f = 240.0 / math.tan(math.radians(fovy) / 2)
        out = gaze.cameras_for_zoom("out")
        assert [c[0] for c in out] == ["left", "right"]
        assert [c[1] for c in out] == [c[1] for c in gaze.CAMERAS]
        for _name, _y, fx, fy in out:
            assert fx == pytest.approx(f) and fy == pytest.approx(f)
        # wider than INTER: a shorter focal length
        assert f < min(c[2] for c in gaze.CAMERAS)

    def test_in_is_narrower_than_inter(self):
        assert gaze.cameras_for_zoom("in")[0][2] > gaze.CAMERAS[0][2]

    def test_unknown_level_is_refused(self):
        with pytest.raises(ValueError):
            gaze.cameras_for_zoom("sideways")

    def test_the_out_fov_is_the_natives(self):
        sys.path.insert(0, os.path.join(_ROOT, "native_mujoco"))
        try:
            from zoom import ZoomLevel, fov_y_for_level
        except Exception as exc:                         # noqa: BLE001
            pytest.skip("native_mujoco.zoom is not importable here: %r" % (exc,))
        want = fov_y_for_level(ZoomLevel.OUT, 640, 480, 61.1)
        assert gaze.fov_y_out_deg(640, 480) == pytest.approx(want, abs=1e-9)
        # the calibrated value is irrelevant at OUT
        assert gaze.fov_y_out_deg() == pytest.approx(
            fov_y_for_level(ZoomLevel.OUT, 640, 480, 12.3), abs=1e-9)

    def test_frame_margin_default_is_unchanged_and_cameras_is_honoured(self):
        pts = [(0.62, -0.35, 1.35)]
        before = gaze.frame_margin(pts, -12.0, -39.0)
        assert before == gaze.frame_margin(pts, -12.0, -39.0, gaze.CAMERAS)
        wide = gaze.frame_margin(pts, -12.0, -39.0, gaze.cameras_for_zoom("out"))
        assert wide != before

    def test_a_point_in_both_frames_at_out_can_be_outside_at_inter(self):
        # Aim at one point, then judge a second 20 deg off axis.
        pitch, yaw = -12.0, -39.0
        pts = [(0.62, -0.35, 1.35)]
        edge = None
        for dy in [i * 0.02 for i in range(1, 60)]:
            p = (0.62, -0.35 + dy, 1.35)
            if gaze.frame_margin([p], pitch, yaw) < 0:
                edge = p
                break
        assert edge is not None
        assert gaze.frame_margin([edge], pitch, yaw,
                                 gaze.cameras_for_zoom("out")) > 0
        assert pts


def test_out_projection_matches_the_compiled_models_cameras():
    """`gaze.project` with the OUT cameras against MuJoCo's own camera pose with
    cam_fovy set to the OUT value (the style of test_robot_mount).

    MEASURED: the worst difference over 4 pitches x 4 yaws x both eyes x a 3x3
    pixel grid at two depths is 0.31 px, so the tolerance is the 0.5 px that
    test_robot_mount uses for INTER.  What is left is the eye offsets being
    rounded to 0.03625 m in `CAMERA_IN_HEAD`.
    """
    mujoco = pytest.importorskip("mujoco")
    np = pytest.importorskip("numpy")
    model = mujoco.MjModel.from_xml_path(
        os.path.join(_ROOT, "native_mujoco", "model", "reachy_1_2.xml"))
    fovy = gaze.fov_y_out_deg()
    for name in ("left_camera", "right_camera"):
        model.cam_fovy[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, name)] = fovy
    for pitch in (-30.0, 0.0, 30.0, 64.0):
        for yaw in (0.0, -38.0, 45.0, 120.0):
            d = mujoco.MjData(model)
            for joint, deg in (("neck_pitch", pitch), ("neck_yaw", yaw)):
                jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, joint)
                d.qpos[model.jnt_qposadr[jid]] = math.radians(deg)
            mujoco.mj_forward(model, d)
            for cam in gaze.cameras_for_zoom("out"):
                cid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA,
                                        cam[0] + "_camera")
                pos, rot = d.cam_xpos[cid], d.cam_xmat[cid].reshape(3, 3)
                f = 240.0 / math.tan(math.radians(model.cam_fovy[cid]) / 2)
                for depth in (0.4, 0.9):
                    for u in (20, 320, 620):
                        for v in (20, 240, 460):
                            local = ((u - 320) / f * depth, -(v - 240) / f * depth,
                                     -depth)
                            point = tuple(pos + rot @ np.array(local))
                            got = gaze.project(point, pitch, yaw, cam)
                            assert got == pytest.approx((u, v), abs=0.5)


# -- the aim ------------------------------------------------------------------

class TestAim:
    def test_a_reachable_tip_is_not_clamped_and_matches_gaze(self):
        tip = (0.62, -0.35, 1.33)
        p, y, clamped = HF.aim_for_tip(tip)
        assert clamped is False
        assert (p, y) == pytest.approx(gaze.neck_angles_for(tip, clamp=False))

    def test_the_hand_at_rest_clamps_pitch_and_holds_the_limit(self):
        rest_tip = HF.tip_world_from_pose(R.REST)
        p, y, clamped = HF.aim_for_tip(rest_tip)
        assert clamped is True
        assert p == gaze.PITCH_LIMITS[1]
        assert y == pytest.approx(-38.0, abs=0.5)    # #208's value at REST
        assert "outside the gaze's reach" in HF.OUT_OF_REACH

    def test_yaw_clamps_too(self):
        p, y, clamped = HF.aim_for_tip((-3.0, 3.0, 1.2))
        assert gaze.YAW_LIMITS[0] <= y <= gaze.YAW_LIMITS[1]
        assert gaze.PITCH_LIMITS[0] <= p <= gaze.PITCH_LIMITS[1]

    def test_tip_world_is_the_torso_frame_tip_plus_the_mount(self):
        from reachy_ai.motion import kinematics as K
        q = [R.PRESENT[n] for n in K.R_ARM_JOINTS]
        base = gaze.ARM_BASE_IN_WORLD
        tip = K.tip_pose(q)[:3, 3]
        assert HF.tip_world(q) == pytest.approx(tuple(tip[i] + base[i] for i in range(3)))


# -- the stepper -------------------------------------------------------------

class TestStepper:
    def test_defaults_give_eight_degrees_an_update(self):
        assert HF.max_step_deg() == pytest.approx(8.0)

    def test_inside_the_deadband_nothing_is_sent(self):
        s = HF.step_aim((10.0, -20.0), (11.5, -21.9), 1.0)
        assert (s.updated, s.reason) == (False, "deadband")
        assert (s.pitch, s.yaw) == (10.0, -20.0)

    def test_one_axis_outside_the_deadband_moves_both_toward_their_aims(self):
        s = HF.step_aim((10.0, -20.0), (11.0, -25.0), 1.0)
        assert s.updated and s.reason == "moved"
        assert s.pitch == pytest.approx(11.0) and s.yaw == pytest.approx(-25.0)

    def test_speed_limit_is_per_update_and_per_axis(self):
        s = HF.step_aim((0.0, 0.0), (50.0, -30.0), 0.2)
        assert s.pitch == pytest.approx(8.0)
        assert s.yaw == pytest.approx(-8.0)

    def test_a_target_within_the_speed_limit_is_reached_exactly(self):
        s = HF.step_aim((0.0, 0.0), (5.0, 0.5), 0.2)
        assert (s.pitch, s.yaw) == pytest.approx((5.0, 0.5))

    def test_rate_limit_refuses_an_update_that_is_too_soon(self):
        s = HF.step_aim((0.0, 0.0), (30.0, 0.0), 0.19)
        assert (s.updated, s.reason) == (False, "rate")
        assert (s.pitch, s.yaw) == (0.0, 0.0)
        assert HF.step_aim((0.0, 0.0), (30.0, 0.0), 0.2).updated

    def test_never_more_than_rate_updates_a_second(self):
        """Simulate 3 s of 100 Hz asks against a far aim, counting updates."""
        cur, last, n, t = (0.0, 0.0), -1.0, 0, 0.0
        while t < 3.0:
            s = HF.step_aim(cur, (60.0, 0.0), t - last)
            if s.updated:
                cur, last, n = (s.pitch, s.yaw), t, n + 1
            t += 0.01
        assert n <= int(3.0 * D.HEAD_FOLLOW_RATE_HZ) + 1

    def test_the_command_never_overshoots_the_aim(self):
        cur = (0.0, 0.0)
        for _ in range(20):
            s = HF.step_aim(cur, (21.0, -13.0), 0.2)
            if not s.updated:
                break
            cur = (s.pitch, s.yaw)
            assert cur[0] <= 21.0 + 1e-9 and cur[1] >= -13.0 - 1e-9

    def test_interpolate(self):
        assert HF.interpolate((0.0, 10.0), (10.0, 0.0), 0.5) == (5.0, 5.0)
        assert HF.interpolate((0.0, 10.0), (10.0, 0.0), 2.0) == (10.0, 0.0)
        assert HF.interpolate((0.0, 10.0), (10.0, 0.0), -1.0) == (0.0, 10.0)


# -- the wave ------------------------------------------------------------------

class TestWave:
    def test_the_default_wave_is_held_at_out(self):
        d = HF.wave_hold_decision()
        assert d["mode"] == "hold" and d["margin_px"] >= 0.0
        assert d["zoom"] == "out"
        assert gaze.PITCH_LIMITS[0] <= d["neck_pitch"] <= gaze.PITCH_LIMITS[1]
        assert len(d["points"]) == 4          # tip and wrist at both apexes

    def test_every_apex_point_is_in_both_frames_at_the_held_pose(self):
        d = HF.wave_hold_decision()
        pts = [tuple(p) for p in d["points"]]
        assert gaze.frame_margin(pts, d["neck_pitch"], d["neck_yaw"],
                                 gaze.cameras_for_zoom("out")) >= 0.0

    def test_the_wave_does_not_fit_when_the_apexes_are_far_apart(self):
        far = dict(R.WAVE_A, r_shoulder_pitch=R.WAVE_A["r_shoulder_pitch"] - 60.0,
                   r_elbow_pitch=-120.0)
        d = HF.wave_hold_decision([far, R.REST])
        assert d["mode"] == "track" and d["margin_px"] < 0.0

    def test_the_same_wave_may_not_fit_at_inter(self):
        d_out = HF.wave_hold_decision()
        d_in = HF.wave_hold_decision(cameras=gaze.CAMERAS)
        assert d_out["margin_px"] >= d_in["margin_px"]

    def test_predicted_pixels_use_the_zoom_asked_for(self):
        tip = (0.62, -0.35, 1.33)
        out = HF.predicted_pixels(tip, -12.0, -39.0, "out")
        inter = HF.predicted_pixels(tip, -12.0, -39.0, "inter")
        assert set(out) == {"left", "right"}
        assert out["left"] != inter["left"]
        assert HF.predicted_pixels((1.0, 0.0, 1.2), 0.0, 180.0, "out")["left"] is None
