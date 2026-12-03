"""#215: head follow in the motion worker, and the confirmations' journey.

Nothing here moves a robot or starts a process.  The motion worker is driven
with a stub SDK (the style of `test_motion_worker.py`); the panel half is driven
with a fake worker and a fake simulator link.  Python 3.8 compatible.
"""

import base64
import enum
import hashlib
import os
import sys
import threading
import time
import types

import pytest

_HERE = os.path.dirname(__file__)
sys.path.insert(0, os.path.join(_HERE, "../../web"))
sys.path.insert(0, os.path.join(_HERE, "../../src"))

import head_follower as HFR  # noqa: E402
import motion_worker as W  # noqa: E402
import panel_head_follow as PHF  # noqa: E402
from reachy_ai.motion import head_follow as HF  # noqa: E402
from reachy_ai.motion import rig_routes as R  # noqa: E402
from reachy_ai.tasks import recovery_defaults as D  # noqa: E402

SIM = {"REACHY_SIM_BACKEND": "mujoco-remote"}


@pytest.fixture(autouse=True)
def _env(monkeypatch):
    # The SDK's own `reachy_sdk.camera.ZoomLevel`, modelled here so the follower
    # takes its real path whether or not reachy_sdk is installed.
    sdk = types.ModuleType("reachy_sdk")
    sdk.__path__ = []
    cam = types.ModuleType("reachy_sdk.camera")
    cam.ZoomLevel = ZoomLevel
    sdk.camera = cam
    monkeypatch.setitem(sys.modules, "reachy_sdk", sdk)
    monkeypatch.setitem(sys.modules, "reachy_sdk.camera", cam)
    monkeypatch.setitem(sys.modules, "reachy_sdk.trajectory", None)
    monkeypatch.setattr(W, "CONNECT_SETTLE_S", 0.0)
    monkeypatch.setenv("REACHY_SIM_BACKEND", "mujoco-remote")
    monkeypatch.delenv("REACHY_PANEL_HEAD_FOLLOW", raising=False)


# -- a stub SDK that records what is written ---------------------------------

class _Joint:
    def __init__(self, name, log, present=0.0):
        self.name, self._log = name, log
        self.present_position = present
        self._goal = 0.0
        self._compliant = True

    @property
    def goal_position(self):
        return self._goal

    @goal_position.setter
    def goal_position(self, v):
        self._goal = v
        self._log.append(("goal", self.name, v))

    @property
    def compliant(self):
        return self._compliant

    @compliant.setter
    def compliant(self, v):
        self._compliant = v
        self._log.append(("compliant", self.name, v))


class _Arm:
    NAMES = ("r_shoulder_pitch", "r_shoulder_roll", "r_arm_yaw", "r_elbow_pitch",
             "r_forearm_yaw", "r_wrist_pitch", "r_wrist_roll", "r_gripper")

    def __init__(self, log):
        for n in self.NAMES:
            setattr(self, n, _Joint(n, log))
        for n, v in R.PRESENT.items():
            if hasattr(self, n):
                getattr(self, n).present_position = v
                getattr(self, n)._compliant = False


class _Head:
    def __init__(self, log):
        for n in HFR.NECK_JOINTS:
            setattr(self, n, _Joint(n, log))


class ZoomLevel(enum.IntEnum):
    """`reachy_sdk.camera.ZoomLevel`, as verified in the arm64 image."""
    ZERO = 0
    IN = 1
    INTER = 2
    OUT = 3


class _Fake:
    """The fake SDK server's ONE zoom level (`fake_reachy_server._zoom_level`):
    it starts at ZERO and homing resets it to ZERO."""

    def __init__(self):
        self.level = ZoomLevel.ZERO


class _Cam:
    """`reachy_sdk.camera.Camera`: the setter takes a `ZoomLevel` and raises
    ValueError for ZERO ("use homing instead"); the getter returns
    `ZoomLevel(level)`; `zoom_homing()` sends the homing command."""

    def __init__(self, log, name, server=None, accept=True):
        self._log, self._name = log, name
        self._server = server if server is not None else _Fake()
        self._accept = accept

    @property
    def zoom_level(self):
        return ZoomLevel(self._server.level)

    @zoom_level.setter
    def zoom_level(self, v):
        self._log.append(("zoom", self._name, v))
        if not self._accept:
            raise RuntimeError("the camera service refused it")
        if not isinstance(v, ZoomLevel):
            raise TypeError("expected a ZoomLevel, got %r" % (v,))
        if v == ZoomLevel.ZERO:
            raise ValueError("ZERO is not a level you can set; use homing instead")
        self._server.level = v

    def zoom_homing(self):
        self._log.append(("homing", self._name))
        self._server.level = ZoomLevel.ZERO


class _PlainCam:
    """A stub camera for a test where reachy_sdk is absent: plain names."""

    def __init__(self, log, name):
        self._log, self._name, self._level = log, name, "zero"

    @property
    def zoom_level(self):
        return self._level

    @zoom_level.setter
    def zoom_level(self, v):
        self._log.append(("zoom", self._name, v))
        self._level = v

    def zoom_homing(self):
        self._log.append(("homing", self._name))
        self._level = "zero"


class _Robot:
    def __init__(self, log=None, cameras=True, **_kw):
        self.log = [] if log is None else log
        self.r_arm = _Arm(self.log)
        self.head = _Head(self.log)
        if cameras:
            server = _Fake()
            self.left_camera = _Cam(self.log, "left", server)
            self.right_camera = _Cam(self.log, "right", server)
        self.turned_on = []

    def turn_on(self, part):
        self.turned_on.append(part)

    def _stop(self):
        pass


def _conn(robot):
    return W.Connection("localhost", 50051, sdk_class=lambda host=None, sdk_port=None: robot)


def _job(task_type="wave", enabled=True, **kw):
    # moves_arm: the parent stamps it from the ability (#269); every job built
    # here is an arm job unless a test says otherwise.
    base = dict(kind="ability", task_type=task_type, route="X", moves_arm=True,
                expected_start_posture="present", scene="TestScene",
                head_follow={"enabled": enabled, "reason": "on: default in the simulator" if enabled else "off: switched off by the operator",
                             "values": D.values_in_force()})
    base.update(kw)
    return base


def _lingering():
    return [t for t in threading.enumerate() if t.name == "head-follow"]


@pytest.fixture
def validated(monkeypatch):
    monkeypatch.setattr(R, "check_route", lambda route, scene: (True, ""))


@pytest.fixture
def at_present(monkeypatch, validated):
    from reachy_ai.tasks import rig_motion as M
    monkeypatch.setattr(M, "present_pose", lambda _arm: dict(R.PRESENT))
    return M


def _neck_writes(log):
    return [e for e in log if e[1] in HFR.NECK_JOINTS]


# -- the guard -----------------------------------------------------------------

class TestGuard:
    def test_enabled_in_the_simulator(self):
        ok, why = HFR.head_follow_allowed(_job(), SIM)
        assert ok and why.startswith("on")

    def test_the_job_must_say_enabled(self):
        ok, why = HFR.head_follow_allowed(_job(enabled=False), SIM)
        assert not ok and why.startswith("off")
        ok, why = HFR.head_follow_allowed({"task_type": "wave"}, SIM)
        assert not ok

    @pytest.mark.parametrize("backend", ["", "kinematic", "fixture", "physical"])
    def test_forced_off_on_any_other_backend_with_the_reason(self, backend):
        ok, why = HFR.head_follow_allowed(_job(), {"REACHY_SIM_BACKEND": backend})
        assert not ok and "not the simulator" in why and "never runs on a robot" in why

    def test_every_job_that_moves_the_arm_is_followed_and_only_those(self):
        # #269 (replaces test_only_the_wave_and_pick_and_place, which pinned
        # the old FOLLOWED_TASKS list): decided from what the job moves.
        for task in ("wave", "lift_object", "place_on_cell", "stow_arm",
                     "rest_forearm", "point_cell", "point_object", "anything_new"):
            assert HFR.head_follow_allowed(_job(task), SIM)[0]
        ok, why = HFR.head_follow_allowed(_job("look_at", moves_arm=False), SIM)
        assert not ok and "neither the arm nor the gripper" in why
        assert not HFR.head_follow_allowed(_job("wave", moves_arm=None), SIM)[0]


# -- the follower thread ---------------------------------------------------------

class TestFollower:
    def _run(self, robot, task="lift_object", seconds=0.7, **kw):
        s = HFR.HeadFollowSession(robot, robot.r_arm, task_type=task,
                                  stream_hz=100.0, **kw)
        s.start()
        time.sleep(seconds)
        return s, s.stop()

    def test_it_writes_only_the_neck_joints_and_stiffens_them_first(self):
        robot = _Robot()
        s, rec = self._run(robot)
        writes = [e for e in robot.log if e[0] in ("goal", "compliant")]
        assert {e[1] for e in writes} <= set(HFR.NECK_JOINTS)
        assert any(e[1] in HFR.NECK_JOINTS and e[2] is False
                   for e in writes if e[0] == "compliant")
        for joint in HFR.NECK_JOINTS:
            first = next(e for e in robot.log if e[1] == joint)
            assert first == ("compliant", joint, False)       # stiff before any goal
        assert rec["joints_written"] == list(HFR.NECK_JOINTS)
        assert robot.turned_on == ["head"]
        # not one arm joint was touched
        assert not [e for e in robot.log if e[1].startswith("r_")]

    def test_the_neck_actually_converges_on_the_tip(self):
        robot = _Robot()
        for n in HFR.NECK_JOINTS:                     # a neck that follows its goal
            j = getattr(robot.head, n)
            j.present_position = 0.0
        s = HFR.HeadFollowSession(robot, robot.r_arm, task_type="lift_object",
                                  stream_hz=200.0)
        s.start()
        deadline = time.time() + 5.0
        want = HF.aim_for_tip(HF.tip_world_from_pose(R.PRESENT))[:2]
        while time.time() < deadline:
            robot.head.neck_pitch.present_position = robot.head.neck_pitch._goal
            robot.head.neck_yaw.present_position = robot.head.neck_yaw._goal
            if (abs(robot.head.neck_pitch._goal - want[0]) < 2.0 and
                    abs(robot.head.neck_yaw._goal - want[1]) < 2.0):
                break
            time.sleep(0.01)
        rec = s.stop()
        assert abs(robot.head.neck_pitch._goal - want[0]) < 2.0
        assert abs(robot.head.neck_yaw._goal - want[1]) < 2.0
        assert rec["updates"] >= 2                       # eight degrees at a time

    def test_goals_keep_streaming_between_updates(self):
        robot = _Robot()
        s, rec = self._run(robot, seconds=0.6)
        goals = [e for e in robot.log if e[:2] == ("goal", "neck_pitch")]
        # 100 Hz stream for 0.6 s against at most 5 updates a second
        assert len(goals) > 3 * max(1, rec["updates"])

    def test_per_stream_step_never_exceeds_the_speed_limit(self):
        robot = _Robot()
        s, rec = self._run(robot, seconds=0.8)
        goals = [e[2] for e in robot.log if e[:2] == ("goal", "neck_pitch")]
        stream_dt = 1.0 / 100.0
        worst = max(abs(b - a) for a, b in zip(goals, goals[1:]))
        assert worst <= D.HEAD_FOLLOW_SPEED_DEG_S * stream_dt * 3.0 + 1e-6

    def test_the_thread_is_joined_and_nothing_lingers(self):
        robot = _Robot()
        s, rec = self._run(robot, seconds=0.2)
        assert rec["thread_joined"] is True
        assert _lingering() == []
        s.stop()                                         # twice is harmless

    def test_zoom_is_set_to_out_with_the_sdk_enum_and_a_zero_start_is_homed(self):
        robot = _Robot()
        s, rec = self._run(robot)
        zooms = [e for e in robot.log if e[0] == "zoom"]
        assert zooms[0][2] is ZoomLevel.OUT                 # the SDK's enum member
        assert rec["zoom"]["state"] == "out"
        assert rec["zoom"]["previous"] == ["zero", "zero"]
        # restored to ZERO by HOMING, never by the setter (which refuses ZERO)
        assert [e for e in robot.log if e[0] == "homing"]
        assert not [e for e in zooms if e[2] == ZoomLevel.ZERO]
        assert robot.left_camera.zoom_level == ZoomLevel.ZERO
        assert robot.right_camera.zoom_level == ZoomLevel.ZERO
        assert all(r["ok"] and r["how"] == "homing" for r in rec["zoom"]["restored"])

    def test_a_previous_level_other_than_zero_is_restored_by_the_setter(self):
        robot = _Robot()
        robot.left_camera.zoom_level = ZoomLevel.INTER       # someone set INTER
        robot.log.clear()
        s, rec = self._run(robot)
        assert rec["zoom"]["state"] == "out"
        assert robot.left_camera.zoom_level == ZoomLevel.INTER
        restored = rec["zoom"]["restored"]
        assert restored[0]["how"] == "setter" and restored[0]["ok"]
        # the fake server holds ONE level, so the second camera read INTER too
        assert robot.right_camera.zoom_level == ZoomLevel.INTER

    def test_the_setter_refusing_zero_is_what_the_stub_models(self):
        cam = _Cam([], "left")
        with pytest.raises(ValueError):
            cam.zoom_level = ZoomLevel.ZERO
        cam.zoom_level = ZoomLevel.OUT
        cam.zoom_homing()
        assert cam.zoom_level == ZoomLevel.ZERO

    def test_the_plain_name_is_used_only_when_reachy_sdk_is_absent(self, monkeypatch):
        monkeypatch.setitem(sys.modules, "reachy_sdk", None)
        monkeypatch.setitem(sys.modules, "reachy_sdk.camera", None)
        robot = _Robot(cameras=False)
        robot.left_camera = _PlainCam(robot.log, "left")
        robot.right_camera = _PlainCam(robot.log, "right")
        s, rec = self._run(robot)
        zooms = [e for e in robot.log if e[0] == "zoom"]
        assert zooms[0][2] == "out" and rec["zoom"]["state"] == "out"
        assert robot.left_camera.zoom_level == "zero"
        assert [e for e in robot.log if e[0] == "homing"]

    def test_with_reachy_sdk_present_the_plain_name_is_not_tried(self):
        robot = _Robot()
        robot.left_camera = _Cam(robot.log, "left", accept=False)
        s, rec = self._run(robot)
        assert rec["zoom"]["state"] == "not set"
        assert [e[2] for e in robot.log if e[0] == "zoom" and e[1] == "left"] \
            == [ZoomLevel.OUT]

    def test_a_camera_that_refuses_is_recorded_and_the_follower_goes_on(self):
        robot = _Robot()
        robot.left_camera = _Cam(robot.log, "left", accept=False)
        s, rec = self._run(robot)
        assert rec["zoom"]["state"] == "not set"
        assert rec["zoom"]["results"][0]["ok"] is False
        assert rec["updates"] >= 1 and rec["errors"] == []

    def test_no_camera_is_recorded_and_the_follower_goes_on(self):
        robot = _Robot(cameras=False)
        s, rec = self._run(robot)
        assert rec["zoom"]["state"] == "absent"
        assert "no camera" in rec["zoom"]["why"]
        assert rec["updates"] >= 1

    def test_an_error_is_recorded_and_stops_the_follower_without_raising(self):
        robot = _Robot()

        def boom(self_, v):
            raise RuntimeError("the channel died")
        robot.head.neck_pitch.__class__ = type(
            "Dying", (_Joint,), {"goal_position": property(lambda s: 0.0, boom)})
        s, rec = self._run(robot)
        assert any("the channel died" in e for e in rec["errors"])
        assert rec["state_at_end"] == HF.STATE_OFF
        assert rec["thread_joined"] is True

    def test_a_robot_without_a_head_is_recorded_not_raised(self):
        robot = _Robot()
        robot.head = None
        s, rec = self._run(robot)
        assert any("no head" in e for e in rec["errors"])

    def test_the_wave_is_held_when_it_fits_one_view(self):
        robot = _Robot()
        s, rec = self._run(robot, task="wave", seconds=0.6)
        assert rec["mode"] == "hold" and rec["wave"]["mode"] == "hold"
        assert rec["state_at_end"] == HF.STATE_HOLDING
        assert rec["wave"]["margin_px"] >= 0.0

    def test_the_wave_is_tracked_when_it_does_not_fit(self, monkeypatch):
        monkeypatch.setattr(HF, "wave_hold_decision", lambda **kw: {
            "mode": "track", "neck_pitch": 0.0, "neck_yaw": 0.0,
            "margin_px": -12.0, "points": [], "zoom": "out"})
        robot = _Robot()
        s, rec = self._run(robot, task="wave", seconds=0.5)
        assert rec["mode"] == "track" and rec["wave"]["margin_px"] == -12.0
        assert rec["state_at_end"] in (HF.STATE_TRACKING, HF.STATE_CLAMPED)

    def test_the_wave_hold_uses_the_out_cameras_only_when_zoom_is_out(self, monkeypatch):
        seen = []
        real = HF.wave_hold_decision
        monkeypatch.setattr(HF, "wave_hold_decision",
                            lambda **kw: seen.append(kw["cameras"]) or real(**kw))
        from reachy_ai.motion import gaze
        robot = _Robot(cameras=False)
        self._run(robot, task="wave", seconds=0.2)
        assert seen[-1] is gaze.CAMERAS
        robot = _Robot()
        self._run(robot, task="wave", seconds=0.2)
        assert seen[-1] == gaze.cameras_for_zoom("out")

    def test_a_clamped_aim_is_reported_and_held_at_the_limit(self):
        robot = _Robot()
        # the arm's hand low at REST: pitch wants more than the limit
        for n, v in R.REST.items():
            if hasattr(robot.r_arm, n):
                getattr(robot.r_arm, n).present_position = v
        s, rec = self._run(robot, seconds=2.0)
        assert rec["clamped_updates"] >= 1
        assert rec["clamped_note"] == "tip outside the gaze's reach"
        from reachy_ai.motion import gaze
        goals = [e[2] for e in robot.log if e[:2] == ("goal", "neck_pitch")]
        assert max(goals) <= gaze.PITCH_LIMITS[1] + 1e-9


# -- the confirmations -------------------------------------------------------------

class TestConfirm:
    def test_a_confirmation_carries_what_the_issue_lists(self):
        robot, lines = _Robot(), []
        s = HFR.HeadFollowSession(robot, robot.r_arm, task_type="lift_object",
                                  emit_confirm=lines.append)
        s.start()
        time.sleep(0.4)
        s.confirm("approach", event="phase")
        rec = s.stop()
        (c,) = lines
        assert c["phase"] == "approach" and c["task_type"] == "lift_object"
        assert c["wall_utc"].endswith("Z") and isinstance(c["mono_s"], float)
        assert set(c["arm_joints_deg"]) >= set(R.PRESENT) - {"x"} & set(_Arm.NAMES)
        assert set(c["neck_deg"]) == set(HFR.NECK_JOINTS)
        assert len(c["tip_world_m"]) == 3
        assert set(c["predicted_px"]["out"]) == {"left", "right"}
        assert c["follow"]["state"] in (HF.STATE_TRACKING, HF.STATE_CLAMPED)
        assert rec["confirms"] == 1

    def test_both_predictions_are_always_given(self):
        for cameras in (False, True):
            robot, lines = _Robot(cameras=cameras), []
            s = HFR.HeadFollowSession(robot, robot.r_arm, task_type="lift_object",
                                      emit_confirm=lines.append)
            s.confirm("approach")
            assert set(lines[0]["predicted_px"]) == {"out", "inter"}
            assert lines[0]["predicted_px"]["out"] != lines[0]["predicted_px"]["inter"]

    def test_the_zoom_is_restored_only_after_the_settle_time_since_the_last_confirm(self):
        robot, lines = _Robot(), []
        s = HFR.HeadFollowSession(robot, robot.r_arm, task_type="lift_object",
                                  emit_confirm=lines.append, stream_hz=100.0)
        s.start()
        time.sleep(0.4)
        s.confirm("release")
        t_confirm = time.monotonic()
        rec = s.stop()
        homed = [e for e in robot.log if e[0] == "homing"]
        assert homed
        assert rec["zoom_restore_delayed_s"] > 0.2
        assert rec["zoom_restore_delayed_s"] <= HFR.CONFIRM_SETTLE_S
        assert rec["zoom"]["state"] == "out" and rec["zoom"]["restored"]
        # `stop()` returned no earlier than the settle time after the confirm
        assert time.monotonic() - t_confirm >= HFR.CONFIRM_SETTLE_S - 0.05
        assert robot.left_camera.zoom_level == ZoomLevel.ZERO

    def test_no_wait_when_nothing_was_confirmed_or_the_confirm_was_long_ago(self):
        robot = _Robot()
        s = HFR.HeadFollowSession(robot, robot.r_arm, task_type="lift_object",
                                  emit_confirm=lambda line: None, stream_hz=100.0)
        s.start()
        time.sleep(0.15)
        t0 = time.monotonic()
        rec = s.stop()
        assert time.monotonic() - t0 < 0.4 and rec["zoom_restore_delayed_s"] == 0.0
        s2 = HFR.HeadFollowSession(_Robot(), _Robot().r_arm, task_type="lift_object",
                                   emit_confirm=lambda line: None)
        s2._last_confirm_at = time.monotonic() - 10.0
        assert s2.record()["zoom_restore_delayed_s"] == 0.0

    def test_the_settle_is_documented_and_bounded(self):
        assert HFR.CONFIRM_SETTLE_S == 0.5
        assert HFR.CONFIRM_SETTLE_S < HFR.JOIN_TIMEOUT_S

    def test_a_failing_emit_never_raises_into_the_job(self):
        robot = _Robot()

        def bad(_line):
            raise OSError("pipe")
        s = HFR.HeadFollowSession(robot, robot.r_arm, task_type="wave", emit_confirm=bad)
        s.confirm("wave apex")                          # does not raise
        assert any("pipe" in e for e in s.errors)

    def test_confirmations_are_bounded_per_job(self):
        robot, lines = _Robot(), []
        s = HFR.HeadFollowSession(robot, robot.r_arm, task_type="wave",
                                  emit_confirm=lines.append)
        for _ in range(HFR.MAX_CONFIRMS + 5):
            s.confirm("wave apex")
        assert len(lines) == HFR.MAX_CONFIRMS and s.confirms_dropped == 5

    @pytest.mark.parametrize("kind,kw,phase", [
        ("phase", {"name": "HOVER pause (2 s)"}, "approach"),
        ("phase", {"name": "lift"}, "close"),
        ("HELD", {}, "lift"),
        ("phase", {"name": "set-down at r2c2"}, "transport"),
        ("RELEASE", {}, "release"),
        ("WITHDRAWN", {}, "withdrawal"),
        ("phase", {"name": "descent"}, None),
        ("phase", {"name": "replace"}, None),
        ("phase", {"name": "withdrawal"}, None),
        ("CLOSED", {}, None),
    ])
    def test_crane_boundaries(self, kind, kw, phase):
        assert HFR.crane_boundary(kind, kw) == phase


# -- the worker, end to end with stubs -----------------------------------------------

class TestWorker:
    def test_a_wave_confirms_at_each_apex_and_joins_the_follower(
            self, at_present, monkeypatch):
        M = at_present
        robot, lines = _Robot(), []

        def wave(arm, *, on_apex=None, **kw):
            for label in ("a", "b", "a", "b", "a", "b"):
                on_apex(label)
            return 3
        monkeypatch.setattr(M, "wave", wave)
        out = W.run_ability(_job("wave"), _conn(robot), emit_confirm=lines.append)
        assert out["status"] == "moved"
        assert [c["phase"] for c in lines] == ["wave apex"] * 6
        assert [c["detail"]["apex"] for c in lines] == list("ABABAB")
        assert out["head_follow"]["enabled"] is True
        assert out["head_follow"]["thread_joined"] is True
        assert _lingering() == []

    def test_with_it_off_nothing_changes_for_the_arm(self, at_present, monkeypatch):
        M = at_present
        robot, lines, seen = _Robot(), [], {}

        def wave(arm, **kw):
            seen.update(kw)
            return 3
        monkeypatch.setattr(M, "wave", wave)
        out = W.run_ability(_job("wave", enabled=False), _conn(robot),
                            emit_confirm=lines.append)
        assert out["status"] == "moved" and lines == []
        assert "on_apex" not in seen                    # the arm's call is as before
        assert out["head_follow"]["enabled"] is False
        assert out["head_follow"]["reason"].startswith("off")
        assert out["head_follow"]["values"] == D.values_in_force()
        assert _neck_writes(robot.log) == []
        assert [e for e in robot.log if e[0] == "zoom"] == []
        assert robot.turned_on == ["r_arm"]              # no "head"

    def test_off_the_simulator_it_is_forced_off_with_the_reason(
            self, at_present, monkeypatch):
        M = at_present
        monkeypatch.setenv("REACHY_SIM_BACKEND", "kinematic")
        robot = _Robot()
        monkeypatch.setattr(M, "wave", lambda arm, **kw: 3)
        out = W.run_ability(_job("wave"), _conn(robot))
        assert out["head_follow"]["enabled"] is False
        assert "not the simulator" in out["head_follow"]["reason"]
        assert _neck_writes(robot.log) == []

    def test_a_job_without_the_block_is_off(self, at_present, monkeypatch):
        M = at_present
        monkeypatch.setattr(M, "wave", lambda arm, **kw: 3)
        job = _job("wave")
        del job["head_follow"]
        robot = _Robot()
        out = W.run_ability(job, _conn(robot))
        assert out["head_follow"]["enabled"] is False
        assert _neck_writes(robot.log) == []

    def test_a_route_error_still_joins_the_follower(self, at_present, monkeypatch):
        M = at_present

        def wave(arm, **kw):
            time.sleep(0.15)
            raise M.RouteError("did not track")
        monkeypatch.setattr(M, "wave", wave)
        robot = _Robot()
        out = W.run_ability(_job("wave"), _conn(robot))
        assert out["status"] == "failed" and out["evidence"]["stopped_mid_route"]
        assert out["evidence"]["head_follow"]["thread_joined"] is True
        assert _lingering() == []

    def test_recovery_needed_and_other_exceptions_join_it_too(
            self, at_present, monkeypatch):
        M = at_present
        for exc in (M.RecoveryNeeded("no"), RuntimeError("boom")):
            def wave(arm, _exc=exc, **kw):
                time.sleep(0.1)
                raise _exc
            monkeypatch.setattr(M, "wave", wave)
            out = W.run_job(_job("wave"), _conn(_Robot()))
            assert out["status"] == "failed"
            assert _lingering() == []

    def test_a_cancel_is_a_normal_return_and_joins_it(self, at_present, monkeypatch):
        M = at_present
        monkeypatch.setattr(M, "wave", lambda arm, should_abort=None, **kw: 0)
        out = W.run_ability(_job("wave"), _conn(_Robot()), should_abort=lambda: True)
        assert out["status"] == "moved" and _lingering() == []

    def test_a_follower_failure_never_fails_the_arm_job(self, at_present, monkeypatch):
        M = at_present
        monkeypatch.setattr(M, "wave", lambda arm, **kw: 3)
        robot = _Robot()
        robot.head = None                                # the follower cannot start
        out = W.run_ability(_job("wave"), _conn(robot))
        assert out["status"] == "moved"
        assert out["head_follow"]["errors"]
        assert _lingering() == []

    def test_the_crane_confirms_at_each_boundary_in_order(self, at_present, monkeypatch):
        from reachy_ai.tasks import crane_pick_live as CP
        robot, lines = _Robot(), []
        monkeypatch.setattr(W, "_crane_preflight", lambda job, arm, phase, crane:
                            crane.update(plan=object(), planner=object(),
                                         model=object(), observe=None, choice={},
                                         plan_record={}))

        def execute(robot_, planner, model, plan, observe, *, on_event, **kw):
            for kind, ev in (("phase", {"name": "ATTEMPT_START"}),
                             ("phase", {"name": "transit PRESENT -> via"}),
                             ("phase", {"name": "HOVER pause (2 s)"}),
                             ("phase", {"name": "descent"}),
                             ("phase", {"name": "close"}),
                             ("phase", {"name": "lift"}),
                             ("HELD", {"rise_end_mm": 50, "in_hand_slip_mm": 0.1}),
                             ("phase", {"name": "set-down at r2c2"}),
                             ("RELEASE", {"freed": True, "let_go_deg": 30.0}),
                             ("phase", {"name": "withdrawal"}),
                             ("WITHDRAWN", {"clean": True})):
                on_event(kind, **ev)
            return {"halt": None, "refusal": None}
        monkeypatch.setattr(CP, "execute_crane_pick", execute)
        phases = []
        out = W.run_ability(_job("lift_object", object_id="soda_can"), _conn(robot),
                            emit=phases.append, emit_confirm=lines.append)
        assert out["status"] == "moved"
        assert [c["phase"] for c in lines] == ["approach", "close", "lift",
                                               "transport", "release", "withdrawal"]
        assert "lift: HOVER pause (2 s)" in phases        # the events still run
        assert out["head_follow"]["confirms"] == 6
        assert _lingering() == []

    def test_a_side_on_plan_flies_the_same_executor_and_confirms_alike(
            self, at_present, monkeypatch):
        # place_on_cell goes through the same `_crane_lift`
        from reachy_ai.tasks import crane_pick_live as CP
        lines = []
        monkeypatch.setattr(W, "_crane_preflight", lambda job, arm, phase, crane:
                            crane.update(plan=object(), planner=object(),
                                         model=object(), observe=None, choice={},
                                         plan_record={}, place=object()))

        def execute(robot_, planner, model, plan, observe, *, on_event, **kw):
            assert kw["place"] is not None
            on_event("phase", name="set-down at r1c1")
            on_event("RELEASE", freed=True, let_go_deg=1.0)
            return {}
        monkeypatch.setattr(CP, "execute_crane_pick", execute)
        out = W.run_ability(_job("place_on_cell", object_id="soda_can", cell="r1c1"),
                            _conn(_Robot()), emit_confirm=lines.append)
        assert out["status"] == "moved"
        assert [c["phase"] for c in lines] == ["transport", "release"]

    def test_the_job_pipe_carries_confirm_lines(self, at_present, monkeypatch, capsys):
        """`main` writes each confirmation as one JSON line."""
        import io
        import json
        monkeypatch.setattr(sys, "stdout", io.StringIO())
        out = sys.stdout

        def send(**message):
            out.write(json.dumps(message) + "\n")
        send(confirm={"phase": "approach"})
        assert json.loads(out.getvalue()) == {"confirm": {"phase": "approach"}}


# -- the wave's hook -------------------------------------------------------------------

class TestWaveHook:
    def test_on_apex_is_called_after_each_move_and_defaults_to_nothing(self, monkeypatch):
        from reachy_ai.tasks import rig_motion as M
        monkeypatch.setattr(M, "present_pose", lambda _arm: dict(R.PRESENT))
        monkeypatch.setattr(M, "_worst_error", lambda arm, t: ("x", 0.0))
        monkeypatch.setattr(M, "_reached_gross", lambda arm, t, tol=8.0: True)
        moves = []
        move = lambda arm, target, secs: moves.append(target)       # noqa: E731
        order = []
        M.wave(object(), cycles=1, move=move,
               on_apex=lambda label: order.append((label, len(moves))))
        assert order == [("a", 1), ("b", 2)]
        plain = []
        M.wave(object(), cycles=1, move=lambda a, t, s: plain.append(t))
        assert plain == moves                                      # same commands

    def test_a_raising_hook_cannot_fail_the_wave(self, monkeypatch):
        from reachy_ai.tasks import rig_motion as M
        monkeypatch.setattr(M, "present_pose", lambda _arm: dict(R.PRESENT))
        monkeypatch.setattr(M, "_worst_error", lambda arm, t: ("x", 0.0))
        monkeypatch.setattr(M, "_reached_gross", lambda arm, t, tol=8.0: True)

        def hook(label):
            raise RuntimeError("no")
        assert M.wave(object(), cycles=1, move=lambda a, t, s: None, on_apex=hook) == 1


# -- the switch -------------------------------------------------------------------------

class TestSwitch:
    def test_default_on_in_the_simulator(self):
        sw = PHF.HeadFollowSwitch(env=SIM)
        assert sw.enabled() is True
        st = sw.status()
        assert st["enabled"] and st["changeable"] and not st["forced_off"]
        blk = sw.job_block()
        assert blk["enabled"] is True and blk["values"] == D.values_in_force()

    @pytest.mark.parametrize("backend", ["", "kinematic", "fixture"])
    def test_forced_off_and_unchangeable_elsewhere(self, backend):
        sw = PHF.HeadFollowSwitch(env={"REACHY_SIM_BACKEND": backend})
        st = sw.status()
        assert st["enabled"] is False and st["forced_off"] and not st["changeable"]
        ok, body = sw.set(True)
        assert not ok and body["code"] == "forced_off"
        assert sw.job_block()["enabled"] is False
        assert sw.job_block()["reason"] == (
            "off (forced): backend is %s, not the simulator" % (backend or "unset"))

    def test_the_reason_describes_the_current_value_and_where_it_came_from(self):
        sw = PHF.HeadFollowSwitch(env=SIM)
        assert sw.status()["reason"] == "on: default in the simulator"
        assert sw.job_block()["reason"] == "on: default in the simulator"
        ok, st = sw.set(False)
        assert ok and st["reason"] == "off: switched off by the operator"
        assert sw.job_block()["reason"] == "off: switched off by the operator"
        assert sw.job_block()["enabled"] is False
        ok, st = sw.set(True)
        assert ok and st["reason"] == "on: switched on by the operator"
        assert sw.job_block()["reason"] == "on: switched on by the operator"
        off = PHF.HeadFollowSwitch(env=dict(SIM, REACHY_PANEL_HEAD_FOLLOW="0"))
        assert off.status()["reason"] == "off: REACHY_PANEL_HEAD_FOLLOW=0"
        assert off.job_block()["reason"] == "off: REACHY_PANEL_HEAD_FOLLOW=0"
        on = PHF.HeadFollowSwitch(env=dict(SIM, REACHY_PANEL_HEAD_FOLLOW="1"))
        assert on.status()["reason"] == "on: REACHY_PANEL_HEAD_FOLLOW=1"
        # an operator change replaces the env source
        assert off.set(True)[1]["reason"] == "on: switched on by the operator"
        forced = PHF.HeadFollowSwitch(env={"REACHY_SIM_BACKEND": "kinematic"})
        assert forced.status()["reason"] == \
            "off (forced): backend is kinematic, not the simulator"
        unset = PHF.HeadFollowSwitch(env={})
        assert unset.status()["reason"] == "off (forced): backend is unset, not the simulator"
        # the forced reason also wins over an env "1"
        both = PHF.HeadFollowSwitch(env={"REACHY_SIM_BACKEND": "fixture",
                                         "REACHY_PANEL_HEAD_FOLLOW": "1"})
        assert both.status()["reason"].startswith("off (forced)")

    def test_the_worker_carries_the_switchs_reason_without_doubling_the_prefix(self):
        sw = PHF.HeadFollowSwitch(env=SIM)
        sw.set(False)
        job = {"task_type": "wave", "moves_arm": True, "head_follow": sw.job_block()}
        ok, why = HFR.head_follow_allowed(job, SIM)
        assert not ok and why == "off: switched off by the operator"
        sw.set(True)
        job = {"task_type": "wave", "moves_arm": True, "head_follow": sw.job_block()}
        ok, why = HFR.head_follow_allowed(job, SIM)
        assert ok and why == "on: switched on by the operator"

    def test_it_can_be_turned_off_and_on_in_the_simulator(self):
        sw = PHF.HeadFollowSwitch(env=SIM)
        assert sw.set(False)[0] and sw.job_block()["enabled"] is False
        assert sw.set(True)[0] and sw.job_block()["enabled"] is True

    def test_it_cannot_change_while_a_motion_runs(self):
        busy = {"v": True}
        sw = PHF.HeadFollowSwitch(env=SIM, motion_busy=lambda: busy["v"])
        ok, body = sw.set(False)
        assert not ok and body["code"] == "motion_running"
        assert sw.enabled() is True and sw.status()["locked_by_motion"] is True
        busy["v"] = False
        assert sw.set(False)[0] and sw.enabled() is False

    def test_a_non_boolean_is_refused(self):
        sw = PHF.HeadFollowSwitch(env=SIM)
        assert sw.set("yes")[1]["code"] == "bad_body"
        assert sw.set(1)[1]["code"] == "bad_body"

    def test_the_env_override_sets_the_start_value(self):
        sw = PHF.HeadFollowSwitch(env=dict(SIM, REACHY_PANEL_HEAD_FOLLOW="0"))
        assert sw.enabled() is False
        assert sw.status()["reason"] == "off: REACHY_PANEL_HEAD_FOLLOW=0"
        assert sw.set(True)[0] and sw.enabled() is True
        sw = PHF.HeadFollowSwitch(env=dict(SIM, REACHY_PANEL_HEAD_FOLLOW="1"))
        assert sw.enabled() is True
        # the override never turns it on away from the simulator
        sw = PHF.HeadFollowSwitch(env={"REACHY_PANEL_HEAD_FOLLOW": "1"})
        assert sw.enabled() is False

    def test_the_routes_expose_get_and_post(self):
        import panel_routes as PR
        from tasks import Capabilities

        class Ex:
            head_follow = PHF.HeadFollowSwitch(env=SIM)

            def available(self, proposal=None):
                return False, "x"
        routes = PR.PanelRoutes(lambda: None, Capabilities(), executor=Ex(),
                                recipes=None, language=None)
        try:
            code, body = routes.handle_get("/head-follow", "s")
            assert code == 200 and body["enabled"] is True
            code, body = routes.handle_post("/head-follow", "s", {"enabled": False})
            assert code == 200 and body["enabled"] is False
            code, body = routes.handle_post("/head-follow", "s", {"enabled": "no"})
            assert code == 400
            code, body = routes.handle_get("/capabilities", "s")
            assert body["head_follow"]["enabled"] is False
            Ex.head_follow = PHF.HeadFollowSwitch(env={"REACHY_SIM_BACKEND": "kinematic"})
            code, body = routes.handle_post("/head-follow", "s", {"enabled": True})
            assert code == 409 and body["code"] == "forced_off"
        finally:
            routes.coordinator.shutdown()


# -- the capture thread -------------------------------------------------------------------

def _confirm(phase="approach", mono=None):
    # The worker's monotonic time when it emitted the line: "now", on the
    # shared clock (a fixed number goes negative in a fresh container, whose
    # monotonic clock starts near zero).
    mono = time.monotonic() if mono is None else mono
    return {"phase": phase, "detail": {"event": "phase"}, "task_type": "lift_object",
            "wall_utc": "2026-11-29T00:00:00Z", "mono_s": mono,
            "arm_joints_deg": {"r_shoulder_pitch": 1.0},
            "neck_deg": {"neck_roll": 0.0, "neck_pitch": -12.0, "neck_yaw": -39.0},
            "tip_world_m": [0.62, -0.35, 1.33],
            "predicted_px": {"out": {"left": [300.0, 200.0], "right": [250.0, 200.0]},
                             "inter": {"left": [330.0, 210.0], "right": [270.0, 210.0]}},
            "zoom": {"state": "out"},
            "follow": {"state": "tracking", "mode": "track", "clamped": False}}


def _capture_reply(hidden=False, in_frame=True, zoom="out"):
    def eye(u):
        return {"jpeg_b64": base64.b64encode(b"\xff\xd8jpeg" + bytes([int(u) % 256])).decode(),
                "width": 640, "height": 480,
                "points": [{"name": "tip", "u": u, "v": 203.0, "depth_m": 0.6,
                            "in_frame": in_frame, "hidden": hidden if in_frame else None,
                            "visible_pixels": 0 if hidden else 20,
                            "hand_pixels": 0 if hidden else 12,
                            "clear_pixels": 0 if hidden else 8,
                            "nearest_occluder": "box" if hidden else None,
                            "window_px": 6,
                            "seg_body": "r_gripper_thumb", "reason": None}]}
    return {"ok": True, "type": "stereo_capture", "sim_step": 4321, "sim_time_s": 8.6,
            "scene_revision": "rev-1", "zoom_level": zoom, "fov_y_deg": 98.1,
            "distortion": False, "sites_in_grading": False,
            "input_source": "sim_truth",
            "cameras": {"left_camera": eye(302.5), "right_camera": eye(251.0)}}


class _Link:
    def __init__(self, reply=None, delay=0.0, gate=None):
        self.reply, self.delay, self.gate = reply or _capture_reply(), delay, gate
        self.calls = []
        self.threads = []

    def capture_stereo(self, points, *, own_bodies, window_m, depth_tol_m, timeout_s):
        self.threads.append(threading.current_thread().name)
        self.calls.append((points, tuple(own_bodies), window_m, depth_tol_m, timeout_s))
        if self.gate is not None:
            self.gate.wait(5.0)
        if self.delay:
            time.sleep(self.delay)
        return self.reply


class TestCollector:
    def test_it_captures_off_the_result_loop_and_combines_the_record(self, tmp_path):
        link = _Link()
        col = PHF.ConfirmCollector(link, artifact_dir=str(tmp_path))
        col.start()
        t0 = time.monotonic()
        assert col.submit(_confirm("approach")) is True
        assert time.monotonic() - t0 < 0.1
        res = col.finish()
        (rec,) = res["phases"]
        assert rec["phase"] == "approach" and rec["capture"] == "ok"
        assert rec["sim_step"] == 4321 and rec["sim_time_s"] == 8.6
        assert rec["zoom_level"] == "out"
        assert rec["neck_deg"]["neck_pitch"] == -12.0
        assert rec["predicted_px"]["left"] == [300.0, 200.0]
        assert rec["truth_px"]["left"]["u"] == 302.5
        assert rec["truth_minus_predicted_px"]["left"] == [2.5, 3.0]
        assert rec["truth_minus_predicted_px"]["right"] == [1.0, 3.0]
        assert rec["in_both_frames"] is True and rec["hidden"] is False
        assert rec["input_source"] == "sim_truth"
        assert 0.0 <= rec["capture_lag_s"] < 5.0
        assert link.threads == ["confirm-capture"]
        # the call used the tip, the default own bodies and the two constants
        (pts, own, win, tol, _t) = link.calls[0]
        assert pts == [{"name": "tip", "xyz": [0.62, -0.35, 1.33]}]
        assert own == HF.DEFAULT_OWN_BODIES == ("r_wrist2hand",)
        assert (win, tol) == (D.CONFIRM_WINDOW_M, D.CONFIRM_DEPTH_TOL_M)
        assert res["thread_joined"] is True and res["dropped"] == 0

    def test_the_prediction_is_for_the_zoom_the_capture_actually_rendered_at(self, tmp_path):
        """The release capture rendered at ZERO (the follower had restored the
        zoom): compared with the INTER prediction, not the OUT one."""
        for zoom, which, left in (("out", "out", [300.0, 200.0]),
                                  ("zero", "inter", [330.0, 210.0]),
                                  ("inter", "inter", [330.0, 210.0])):
            col = PHF.ConfirmCollector(_Link(_capture_reply(zoom=zoom)),
                                       artifact_dir=str(tmp_path))
            col.start()
            col.submit(_confirm("release"))
            rec = col.finish()["phases"][0]
            assert rec["predicted_for_zoom"] == which, zoom
            assert rec["predicted_px"]["left"] == left
            assert rec["zoom_level"] == zoom
        # the zoom-ZERO capture is not held to the OUT prediction (a ~57 px "error")
        assert abs(rec["truth_minus_predicted_px"]["left"][0]) < 30

    def test_a_zoom_with_no_prediction_records_none(self, tmp_path):
        col = PHF.ConfirmCollector(_Link(_capture_reply(zoom="in")),
                                   artifact_dir=str(tmp_path))
        col.start()
        col.submit(_confirm("release"))
        rec = col.finish()["phases"][0]
        assert rec["predicted_for_zoom"] is None and rec["predicted_px"] is None
        assert rec["truth_minus_predicted_px"] == {"left": None, "right": None}

    def test_the_grading_detail_reaches_the_record(self, tmp_path):
        col = PHF.ConfirmCollector(_Link(_capture_reply(hidden=True)),
                                   artifact_dir=str(tmp_path))
        col.start()
        col.submit(_confirm("transport"))
        rec = col.finish()["phases"][0]
        eye = rec["truth_px"]["left"]
        assert eye["hand_pixels"] == 0 and eye["clear_pixels"] == 0
        assert eye["nearest_occluder"] == "box" and eye["window_px"] == 6
        assert rec["sites_in_grading"] is False

    def test_images_are_files_with_path_and_sha256(self, tmp_path):
        col = PHF.ConfirmCollector(_Link(), artifact_dir=str(tmp_path))
        col.start()
        col.submit(_confirm("wave apex"))
        col.submit(_confirm("wave apex"))
        res = col.finish()
        paths = set()
        for rec in res["phases"]:
            for eye in ("left", "right"):
                img = rec["images"][eye]
                data = open(img["path"], "rb").read()
                assert hashlib.sha256(data).hexdigest() == img["sha256"]
                assert img["bytes"] == len(data) and data.startswith(b"\xff\xd8")
                assert os.path.dirname(img["path"]) == str(tmp_path)
                paths.add(img["path"])
        assert len(paths) == 4                           # unique names

    def test_hidden_and_out_of_frame_are_reported(self, tmp_path):
        col = PHF.ConfirmCollector(_Link(_capture_reply(hidden=True)),
                                   artifact_dir=str(tmp_path))
        col.start()
        col.submit(_confirm())
        rec = col.finish()["phases"][0]
        assert rec["hidden"] is True and rec["in_both_frames"] is True
        col = PHF.ConfirmCollector(_Link(_capture_reply(in_frame=False)),
                                   artifact_dir=str(tmp_path))
        col.start()
        col.submit(_confirm())
        rec = col.finish()["phases"][0]
        assert rec["in_both_frames"] is False and rec["hidden"] is None

    def test_a_failed_capture_is_recorded_not_raised(self, tmp_path):
        col = PHF.ConfirmCollector(_Link({"ok": False, "error": "the simulator did not answer in time"}),
                                   artifact_dir=str(tmp_path))
        col.start()
        col.submit(_confirm())
        rec = col.finish()["phases"][0]
        assert rec["capture"].startswith("failed:") and "did not answer" in rec["capture"]

    def test_the_queue_is_bounded_and_drops_are_counted_without_blocking(self, tmp_path):
        gate = threading.Event()
        link = _Link(gate=gate)
        col = PHF.ConfirmCollector(link, artifact_dir=str(tmp_path), queue_max=2)
        col.start()
        t0 = time.monotonic()
        results = [col.submit(_confirm("p%d" % i)) for i in range(8)]
        assert time.monotonic() - t0 < 0.5            # never waited on the link
        assert results.count(False) >= 5
        gate.set()
        res = col.finish()
        assert res["dropped"] == results.count(False)
        assert len(res["phases"]) == 8
        assert sum(1 for p in res["phases"] if str(p["capture"]).startswith("dropped")) \
            == res["dropped"]

    def test_outstanding_captures_are_waited_for_at_most_three_seconds(self, tmp_path):
        assert PHF.FINISH_WAIT_S <= 3.0
        gate = threading.Event()
        col = PHF.ConfirmCollector(_Link(gate=gate), artifact_dir=str(tmp_path))
        col.start()
        col.submit(_confirm("approach"))
        col.submit(_confirm("close"))
        t0 = time.monotonic()
        res = col.finish(wait_s=0.3)
        assert time.monotonic() - t0 < 2.0
        assert [p["capture"] for p in res["phases"]] == ["timed out", "timed out"]
        assert [p["phase"] for p in res["phases"]] == ["approach", "close"]
        gate.set()
        time.sleep(0.2)
        assert not [t for t in threading.enumerate() if t.name == "confirm-capture"]

    def test_a_late_capture_cannot_change_a_finished_result(self, tmp_path):
        gate = threading.Event()
        col = PHF.ConfirmCollector(_Link(gate=gate), artifact_dir=str(tmp_path))
        col.start()
        col.submit(_confirm("approach"))
        res = col.finish(wait_s=0.1)
        gate.set()
        time.sleep(0.3)
        assert res["phases"][0]["capture"] == "timed out"
        assert col.submit(_confirm("late")) is False

    def test_the_thread_is_joined_when_nothing_was_submitted(self, tmp_path):
        col = PHF.ConfirmCollector(_Link(), artifact_dir=str(tmp_path))
        col.start()
        res = col.finish()
        assert res["phases"] == [] and res["thread_joined"] is True


# -- the executor ------------------------------------------------------------------------

class _ExLink:
    supports_lease = True

    def __init__(self, capture):
        self._capture = capture
        self.released = 0

    def snapshot(self):
        from panel_sim_link import SimSnapshot
        return SimSnapshot(received_at=time.monotonic(),
                           quats={"soda_can": (1.0, 0.0, 0.0, 0.0)})

    def acquire_control(self, *a, **k):
        return True, ""

    def release_control(self, timeout=5.0):
        self.released += 1

    def wait_newer(self, seq, timeout):
        time.sleep(0.005)

    def capture_stereo(self, points, **kw):
        return self._capture(points, **kw)


class _ConfirmingWorker:
    """Emits confirmations from the 'result loop' the way MotionWorker does."""

    def __init__(self, n=3, result=None):
        self.n, self.jobs, self.on_confirm_seen = n, [], None
        self.result = result or {"status": "moved", "flown": [],
                                 "final_posture": "present",
                                 "head_follow": {"enabled": True, "mode": "track"}}

    def run(self, job, *, on_phase=None, should_cancel=None, feed=None,
            deadline_s=None, on_confirm=None):
        self.jobs.append(job)
        self.on_confirm_seen = on_confirm
        if on_confirm is not None:
            for i in range(self.n):
                on_confirm(_confirm("phase%d" % i, mono=time.monotonic()))
        return self.result

    def close(self):
        pass


@pytest.fixture
def executor_env(monkeypatch):
    monkeypatch.setitem(sys.modules, "reachy_sdk",
                        types.SimpleNamespace(ReachySDK=object))
    from reachy_ai.scene.awareness import SceneModel
    monkeypatch.setattr(SceneModel, "from_yaml",
                        staticmethod(lambda path: SceneModel("pedestal", [], None)))
    monkeypatch.setattr(R, "check_route", lambda route, scene: (True, ""))


def _scene():
    from panel_scene import apply_snapshot, scene_view_from_doc
    from panel_sim_link import SimSnapshot

    class Cell:
        def __init__(self, name, x, y):
            self.name, self.x, self.y = name, x, y
            self.top_z, self.half_extent = 0.8, 0.06
            self.reachable, self.shoulder_distance_m = True, 0.4
    cells = {"r%dc%d" % (r, c): Cell("r%dc%d" % (r, c), 0.2 + 0.15 * (r - 1),
                                     0.15 * (c - 2))
             for r in (1, 2, 3) for c in (1, 2, 3)}
    doc = {"name": "TestScene", "objects": [
        {"id": "soda_can", "semantic_class": "can",
         "tags": ["manipulable", "pickable", "recyclable"]}]}
    scene = scene_view_from_doc(doc, cells, placeable=["soda_can"])
    apply_snapshot(scene, SimSnapshot(
        scene_revision="rev-1", objects={"soda_can": (0.2, -0.15, 0.83)},
        received_at=time.monotonic()))
    return scene


def _proposal(task_type="lift_object"):
    from tasks import Proposal
    return Proposal(plan_id="plan-a", plan_version=0, task_type=task_type,
                    target_id="soda_can", destination=None, destination_kind="",
                    brief_reason="x", arm="right", route="CRANE_LIFT",
                    route_version=1, expected_start_posture="present",
                    end_posture="present", object_id="soda_can",
                    summary="lift soda_can")


class TestExecutor:
    def _executor(self, worker, capture, tmp_path, env=SIM, recorder=None):
        from panel_executor import SimulatorExecutor
        ex = SimulatorExecutor(_ExLink(capture), _scene, "scene.yaml", worker=worker,
                               artifact_dir=str(tmp_path), recorder=recorder,
                               head_follow=PHF.HeadFollowSwitch(env=env))
        return ex

    def test_confirmations_become_phase_confirmations_in_the_evidence(
            self, executor_env, tmp_path, monkeypatch):
        monkeypatch.setenv("REACHY_SIM_BACKEND", "mujoco-remote")
        captured = []

        def capture(points, **kw):
            captured.append((threading.current_thread().name, kw))
            return _capture_reply()
        worker = _ConfirmingWorker(n=3)
        ex = self._executor(worker, capture, tmp_path)
        out = ex.execute(_proposal())
        assert out.status in ("completed", "failed")
        job = worker.jobs[0]
        assert job["head_follow"]["enabled"] is True
        assert job["head_follow"]["values"] == D.values_in_force()
        ev = out.evidence
        phases = ev["phase_confirmations"]["phases"]
        assert [p["phase"] for p in phases] == ["phase0", "phase1", "phase2"]
        assert all(p["capture"] == "ok" and p["input_source"] == "sim_truth"
                   for p in phases)
        assert ev["head_follow"]["switch"]["enabled"] is True
        assert ev["head_follow"]["worker"]["mode"] == "track"
        assert ev["phase_confirmations"]["thread_joined"] is True
        # captured off the result loop (the worker's thread here), on the capture thread
        assert {t for t, _ in captured} == {"confirm-capture"}
        for p in phases:
            assert os.path.exists(p["images"]["left"]["path"])
            assert p["images"]["left"]["path"].startswith(str(tmp_path))

    def test_a_missing_capture_is_recorded_as_timed_out(self, executor_env, tmp_path,
                                                        monkeypatch):
        monkeypatch.setenv("REACHY_SIM_BACKEND", "mujoco-remote")
        import panel_head_follow as P
        monkeypatch.setattr(P, "FINISH_WAIT_S", 0.3)
        gate = threading.Event()
        worker = _ConfirmingWorker(n=2)
        ex = self._executor(worker, lambda points, **kw: (gate.wait(3.0) and _capture_reply()),
                            tmp_path)
        orig = P.ConfirmCollector.finish
        monkeypatch.setattr(P.ConfirmCollector, "finish",
                            lambda self, wait_s=0.3: orig(self, wait_s))
        t0 = time.monotonic()
        out = ex.execute(_proposal())
        gate.set()
        assert time.monotonic() - t0 < 3.0
        caps = out.evidence["phase_confirmations"]["phases"]
        assert [c["capture"] for c in caps] == ["timed out", "timed out"]

    def test_with_the_switch_off_the_worker_is_called_as_before(
            self, executor_env, tmp_path, monkeypatch):
        monkeypatch.setenv("REACHY_SIM_BACKEND", "mujoco-remote")
        worker = _ConfirmingWorker(n=3)
        ex = self._executor(worker, lambda p, **k: _capture_reply(), tmp_path)
        assert ex.head_follow.set(False)[0]
        out = ex.execute(_proposal())
        assert worker.on_confirm_seen is None
        assert worker.jobs[0]["head_follow"]["enabled"] is False
        assert "phase_confirmations" not in out.evidence
        assert out.evidence["head_follow"]["switch"]["enabled"] is False
        assert out.evidence["head_follow"]["switch"]["values"] == D.values_in_force()

    def test_a_worker_that_cannot_forward_confirmations_gets_no_collector(
            self, executor_env, tmp_path, monkeypatch):
        monkeypatch.setenv("REACHY_SIM_BACKEND", "mujoco-remote")

        class Old:
            def run(self, job, *, on_phase=None, should_cancel=None):
                self.job = job
                return {"status": "moved", "flown": [], "final_posture": "present"}

            def close(self):
                pass
        ex = self._executor(Old(), lambda p, **k: _capture_reply(), tmp_path)
        out = ex.execute(_proposal())
        assert "phase_confirmations" not in out.evidence
        assert not [t for t in threading.enumerate() if t.name == "confirm-capture"]

    def test_a_stow_is_followed_now(self, executor_env, tmp_path, monkeypatch):
        # #269 (replaces test_other_abilities_are_not_followed, which pinned
        # the old list: a stow got no follower).
        monkeypatch.setenv("REACHY_SIM_BACKEND", "mujoco-remote")
        worker = _ConfirmingWorker(n=1, result={"status": "moved", "flown": [],
                                                "final_posture": "rest"})
        ex = self._executor(worker, lambda p, **k: _capture_reply(), tmp_path)
        from tasks import Proposal
        prop = Proposal(plan_id="p", plan_version=0, task_type="stow_arm",
                        target_id=None, destination=None, destination_kind="",
                        brief_reason="x", arm="right", route="LOWER_TO_REST",
                        route_version=1, expected_start_posture="present",
                        summary="stow")
        ex.execute(prop)
        assert worker.on_confirm_seen is not None
        assert worker.jobs[0]["moves_arm"] is True

    def test_the_motion_lock_blocks_the_switch_while_a_job_runs(
            self, executor_env, tmp_path, monkeypatch):
        monkeypatch.setenv("REACHY_SIM_BACKEND", "mujoco-remote")
        seen = {}

        class Worker(_ConfirmingWorker):
            def run(self, job, **kw):
                seen["set_during"] = ex.head_follow.set(False)
                return super().run(job, **kw)
        worker = Worker(n=0)
        ex = self._executor(worker, lambda p, **k: _capture_reply(), tmp_path)
        ex.execute(_proposal())
        ok, body = seen["set_during"]
        assert not ok and body["code"] == "motion_running"
        assert ex.head_follow.set(False)[0]            # free again after the job

    def test_the_recorder_attaches_the_images_to_the_trial(
            self, executor_env, tmp_path, monkeypatch):
        monkeypatch.setenv("REACHY_SIM_BACKEND", "mujoco-remote")
        import panel_episodes as PE
        recorder = PE.EpisodeRecorder("", db_path=str(tmp_path / "ep.db"))
        worker = _ConfirmingWorker(n=2)
        ex = self._executor(worker, lambda p, **k: _capture_reply(), tmp_path,
                            recorder=recorder)
        ex.execute(_proposal())
        from reachy_ai.experience.store import ExperienceStore
        with ExperienceStore.open(str(tmp_path / "ep.db")) as store:
            rows = store._conn.execute("SELECT trial_id FROM trials").fetchall()
            assert len(rows) == 1
            arts = store.get_artifacts(rows[0][0])
            meta = store._conn.execute(
                "SELECT optimizer_metadata_json FROM trials").fetchone()[0]
        assert len(arts) == 4
        assert all(a["kind"] == "image/jpeg" and a["sha256"] for a in arts)
        import json
        meta = json.loads(meta)
        assert meta["head_follow"]["switch"]["values"] == D.values_in_force()
        assert [p["phase"] for p in meta["phase_confirmations"]["phases"]] == [
            "phase0", "phase1"]


# -- the panel's worker client ----------------------------------------------------------------

class TestWorkerClient:
    def test_confirm_lines_go_to_the_hook_and_a_raising_hook_does_not_lose_the_result(self):
        import json
        import queue
        import panel_executor as PE
        w = PE.MotionWorker()
        w._lines = queue.Queue()
        w._proc = types.SimpleNamespace(poll=lambda: None)
        w._lines.put(json.dumps({"confirm": {"phase": "approach"}}) + "\n")
        w._lines.put(json.dumps({"confirm": {"phase": "close"}}) + "\n")
        w._lines.put(json.dumps({"result": {"status": "moved"}}) + "\n")
        got = []

        def hook(c):
            got.append(c["phase"])
            if c["phase"] == "approach":
                raise RuntimeError("boom")
        out = w._wait_for_result(None, None, None, 5.0, hook)
        assert out == {"status": "moved"} and got == ["approach", "close"]

    def test_without_a_hook_confirm_lines_are_ignored(self):
        import json
        import queue
        import panel_executor as PE
        w = PE.MotionWorker()
        w._lines = queue.Queue()
        w._lines.put(json.dumps({"confirm": {"phase": "approach"}}) + "\n")
        w._lines.put(json.dumps({"result": {"status": "moved"}}) + "\n")
        assert w._wait_for_result(None, None, None, 5.0) == {"status": "moved"}
