"""Records the commanded joint stream of today's abilities, offline (N3).

Design note docs/design/recovery-and-learning.md §8, acceptance N3: for
non-recovery behaviour, `normal` mode gives the same refusals and the same
COMMANDED JOINT STREAMS as a baseline recorded from `main` at `59940e7`, with
head follow OFF and no promoted strategy loaded.

WHAT IS RECORDED.  Every goal write, in order, of each ability the motion
worker flies, against a stub SDK whose joints converge instantly (so a route's
tracking checks pass and its re-stream passes are as few as they ever are):

  * `goto` calls (what `rig_motion.sdk_move` makes): the joint -> degrees pairs
    in dict order, the duration in seconds and the interpolation mode;
  * direct ``goal_position`` writes, if any code makes them;
  * for each ability run through `motion_worker.run_ability`: the phase names it
    emitted and the result's status, flown list and postures.

THIS FILE RUNS UNCHANGED AGAINST ANY COMMIT.  It imports only modules that
exist at `59940e7` and uses no head-follow code; `REACHY_PANEL_HEAD_FOLLOW=0`
and an unset `REACHY_SIM_BACKEND` keep head follow off wherever it exists.  To
regenerate the golden (see tests/fixtures/normal_mode_baseline/README.md)::

    python3 tests/unit/normal_mode_recorder.py > baseline.json

Python 3.8 compatible.  Nothing here touches a simulator, a server or a robot.
"""

import contextlib
import json
import os
import sys
import time
import types

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.abspath(os.path.join(_HERE, "..", ".."))
for _p in (os.path.join(_ROOT, "web"), os.path.join(_ROOT, "src"), _HERE):
    if _p not in sys.path:
        sys.path.insert(0, _p)

ARM_JOINTS = ("r_shoulder_pitch", "r_shoulder_roll", "r_arm_yaw", "r_elbow_pitch",
              "r_forearm_yaw", "r_wrist_pitch", "r_wrist_roll", "r_gripper")

SCENE_FILE = os.path.join(_ROOT, "scenes", "FWDCenterLabSivaPool.yaml")
SCHEMA = 1


def _r(v):
    return round(float(v), 6)


class StubJoint:
    """A joint that converges instantly and logs every goal write."""

    compliant = False

    def __init__(self, name, value, log):
        self.name = name
        self._present = float(value)
        self._goal = float(value)
        self._log = log

    @property
    def present_position(self):
        return self._present

    @present_position.setter
    def present_position(self, value):
        self._present = float(value)

    @property
    def goal_position(self):
        return self._goal

    @goal_position.setter
    def goal_position(self, value):
        self._goal = float(value)
        self._present = float(value)
        self._log.append({"op": "goal_position", "joint": self.name,
                          "value": _r(value)})


class StubArm:
    def __init__(self, pose, log):
        for n in ARM_JOINTS:
            setattr(self, n, StubJoint(n, pose[n], log))
        self.log = log

    def move_to(self, pose):
        for n, v in pose.items():
            getattr(self, n).present_position = v

    # The slice of the SDK arm `CartesianPlanner` uses, for pointing: the host
    # mirror of the simulator's kinematics service.
    def forward_kinematics(self, q):
        return _host_arm().forward_kinematics(q)

    def inverse_kinematics(self, M, q0=None):
        return _host_arm().inverse_kinematics(M, q0)


_HOST_ARM = []


def _host_arm():
    if not _HOST_ARM:
        from host_ik_arm import HostIKArm
        _HOST_ARM.append(HostIKArm())
    return _HOST_ARM[0]


class StubRobot:
    def __init__(self, arm):
        self.r_arm = arm

    def turn_on(self, _part):
        pass

    def _stop(self):
        pass


@contextlib.contextmanager
def stub_sdk(log, lag=1.0):
    """`reachy_sdk.trajectory.goto` replaced by a recorder, and `time.sleep` by
    nothing, for the duration.  ``lag`` is the share of the way to its goal a
    joint gets on each call: 1.0 converges at once; less makes a route's
    re-stream passes run (deterministically)."""
    saved = {k: sys.modules.get(k) for k in
             ("reachy_sdk", "reachy_sdk.trajectory", "reachy_sdk.trajectory.interpolation")}
    sdk = types.ModuleType("reachy_sdk")
    traj = types.ModuleType("reachy_sdk.trajectory")
    interp = types.ModuleType("reachy_sdk.trajectory.interpolation")

    class InterpolationMode:
        MINIMUM_JERK = "MINIMUM_JERK"
        LINEAR = "LINEAR"
    interp.InterpolationMode = InterpolationMode

    def goto(goal_positions, duration, interpolation_mode=None, **_kw):
        log.append({"op": "goto",
                    "goals": [[j.name, _r(v)] for j, v in goal_positions.items()],
                    "seconds": _r(duration),
                    "mode": str(interpolation_mode)})
        for j, v in goal_positions.items():
            j.present_position = j.present_position + lag * (v - j.present_position)

    traj.goto = goto
    traj.interpolation = interp
    sdk.trajectory = traj
    sys.modules["reachy_sdk"] = sdk
    sys.modules["reachy_sdk.trajectory"] = traj
    sys.modules["reachy_sdk.trajectory.interpolation"] = interp
    real_sleep = time.sleep
    time.sleep = lambda _s: None
    try:
        yield
    finally:
        time.sleep = real_sleep
        for k, v in saved.items():
            if v is None:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = v


def _env():
    """Head follow off, wherever it exists."""
    os.environ["REACHY_PANEL_HEAD_FOLLOW"] = "0"
    os.environ.pop("REACHY_SIM_BACKEND", None)


def _pose_of(arm):
    return {n: getattr(arm, n).present_position for n in ARM_JOINTS}


def _run_rig(name, start, call, lag=1.0):
    from reachy_ai.motion import rig_routes as R
    from reachy_ai.tasks import rig_motion as M
    log = []
    with stub_sdk(log, lag):
        arm = StubArm(start, log)
        try:
            out = call(M, arm)
        except M.RouteError as exc:
            out = "refused: %s" % exc
    return {"ability": name, "lag": lag, "calls": log,
            "result": out, "final_posture": R.posture_of(_pose_of(arm)),
            "final_pose": {k: _r(v) for k, v in _pose_of(arm).items()}}


def _run_ability(name, start, job, scene_fixture=False):
    import motion_worker as W
    from reachy_ai.motion import rig_routes as R
    log = []
    phases = []
    saved = (R.check_route, W.CONNECT_SETTLE_S)
    R.check_route = lambda route, scene: (True, "")
    W.CONNECT_SETTLE_S = 0.0
    try:
        with stub_sdk(log):
            arm = StubArm(start, log)
            conn = W.Connection("localhost", 50051,
                                sdk_class=lambda host=None, sdk_port=None, **kw:
                                StubRobot(arm))
            out = W.run_ability(job, conn, emit=phases.append)
    finally:
        R.check_route, W.CONNECT_SETTLE_S = saved
    return {"ability": name, "calls": log, "phases": phases,
            "result": {k: out.get(k) for k in
                       ("status", "flown", "start_posture", "final_posture")},
            "detail": out.get("detail"),
            "final_pose": {k: _r(v) for k, v in _pose_of(arm).items()}}


def record_all(include_pointing=True):
    """Every recorded ability, as one JSON-able dict."""
    _env()
    from reachy_ai.motion import rig_routes as R
    out = {"schema": SCHEMA, "head_follow": "off", "abilities": {}}
    rest, present = dict(R.REST), dict(R.PRESENT)

    runs = [
        _run_rig("travel_rest_to_present (LIFT_TO_PRESENT)", rest,
                 lambda M, arm: M.travel(arm, "present")),
        _run_rig("travel_rest_to_present_lagging", rest,
                 lambda M, arm: M.travel(arm, "present"), lag=0.6),
        _run_rig("travel_present_to_rest_lagging", present,
                 lambda M, arm: M.travel(arm, "rest"), lag=0.6),
        _run_rig("travel_from_no_posture_refuses", dict(R.REST_OUT),
                 lambda M, arm: M.travel(arm, "present")),
        _run_rig("travel_present_to_rest (LOWER_TO_REST)", present,
                 lambda M, arm: M.travel(arm, "rest")),
        _run_rig("wave_from_present", present,
                 lambda M, arm: ["wave x%d" % M.wave(arm)]),
        _run_ability("ability_wave_from_present", present,
                     dict(kind="ability", task_type="wave", route="WAVE",
                          expected_start_posture="present", scene="TestScene")),
        _run_ability("ability_wave_from_rest", rest,
                     dict(kind="ability", task_type="wave", route="WAVE",
                          expected_start_posture="present", scene="TestScene")),
        _run_ability("ability_rest_forearm_from_present", present,
                     dict(kind="ability", task_type="rest_forearm",
                          route="LOWER_TO_REST", expected_start_posture="present",
                          scene="TestScene")),
        _run_ability("ability_refusal_no_posture", dict(R.REST_OUT),
                     dict(kind="ability", task_type="wave", route="WAVE",
                          expected_start_posture="present", scene="TestScene")),
        _run_ability("ability_refusal_no_measured_way", present,
                     dict(kind="ability", task_type="wave", route="WAVE",
                          expected_start_posture="nowhere", scene="TestScene")),
        _run_ability("ability_stow_arm_from_present", present,
                     dict(kind="ability", task_type="stow_arm", route="LOWER_TO_REST",
                          expected_start_posture="present", scene="TestScene")),
    ]
    if include_pointing:
        runs.append(_run_ability(
            "ability_point_cell_r2c2_from_present", present,
            dict(kind="ability", task_type="point_cell", route="POINT",
                 expected_start_posture="present", scene="TestScene",
                 cell="cell_r2c2", scene_file=SCENE_FILE, live={})))
    for r in runs:
        out["abilities"][r["ability"]] = r
    return out


def main():
    include = "--no-pointing" not in sys.argv[1:]
    json.dump(record_all(include), sys.stdout, indent=1, sort_keys=False)
    sys.stdout.write("\n")


if __name__ == "__main__":
    main()
