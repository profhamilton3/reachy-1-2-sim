"""The recovery jobs of the motion process (#213 stage B), SDK-bound.

`reachy_ai.tasks.recovery.jobs` holds what each job DOES, with the SDK handed in;
this module is the handing in.  It lives beside `motion_worker.py` because the SDK
lives in that process (#79): the planning job needs the SDK's IK service, the look
job writes the neck goals, the flight job writes the arm's.

  recovery_plan   measure the arm (and the neck), plan every recovery that applies
                  (`plan_recovery`), return the proposal set and each proposal's
                  path.  Moves nothing.
  recovery_look   one look pose: zoom OUT, neck to the pose, and report what the
                  neck and the zoom did.  The parent captures the stereo pair and
                  grades it; this process only aims.  Aims through `gaze`'s own
                  angles, which the plan already holds, never the SDK's head IK
                  (#222).  With ``restore_zoom`` it puts the zoom back instead.
  recovery_fly    fly ONE confirmed proposal with `RecoveryFlight`, the contact
                  monitor read through the parent (see `MonitorChannel`), then the
                  `then` follow-on.

Each calls the guard (N4) before it touches the SDK, and `motion_worker` re-checks
`gate_check()` before every job.  Python 3.8 compatible.
"""

from __future__ import annotations

import logging
import os
import queue
import sys
import threading
import time
from typing import Any, Callable, Dict, List, Optional

log = logging.getLogger("reachy12.motion.recovery")

#: How long the look waits for the neck to reach its pose and for the zoom to be
#: applied by the simulator's render thread, seconds (bounds, not measurements).
LOOK_SETTLE_S = 4.0
LOOK_TOLERANCE_DEG = 1.0
#: The neck has stopped moving when its reading changes by no more than this per poll.
LOOK_STEADY_DEG = 0.05
ZOOM_APPLY_S = 0.5
#: How long the flight waits for the parent's answer to one monitor read.  A flight
#: whose monitor does not answer is told so (stale feedback) and stops.
MONITOR_TIMEOUT_S = 1.5

NECK_JOINTS = ("neck_roll", "neck_pitch", "neck_yaw")


def _ensure_paths() -> None:
    here = os.path.dirname(os.path.abspath(__file__))
    for candidate in (os.path.join(here, "..", "src"), "/opt/src"):
        if os.path.isdir(candidate) and candidate not in sys.path:
            sys.path.insert(0, candidate)


class MonitorChannel:
    """The worker's side of the contact monitor, which the PARENT owns.

    The parent holds the simulator link; this process has none (#79).  A flight's
    ``observe`` asks for a window with a ``{"monitor": {"seq": n}}`` line on stdout
    and waits, bounded, for the matching ``{"monitor_reply": {"seq": n, ...}}``
    the parent writes to stdin.  The reply queue is bounded and an answer to an
    earlier request is dropped.
    """

    def __init__(self) -> None:
        self._replies: "queue.Queue" = queue.Queue(maxsize=4)
        self._send: Optional[Callable[..., None]] = None
        self._seq = 0
        self._lock = threading.Lock()

    def bind(self, send: Callable[..., None]) -> None:
        self._send = send

    def put(self, reply: Dict[str, Any]) -> None:
        try:
            self._replies.put_nowait(reply)
        except queue.Full:
            try:
                self._replies.get_nowait()
                self._replies.put_nowait(reply)
            except (queue.Empty, queue.Full):
                pass

    def read(self, timeout_s: float = MONITOR_TIMEOUT_S) -> Optional[Dict[str, Any]]:
        """One contact window, or None (no channel, no answer in time)."""
        if self._send is None:
            return None
        with self._lock:
            self._seq += 1
            seq = self._seq
            while True:                              # forget anything unclaimed
                try:
                    self._replies.get_nowait()
                except queue.Empty:
                    break
            self._send(monitor={"seq": seq})
            deadline = time.monotonic() + timeout_s
            while True:
                left = deadline - time.monotonic()
                if left <= 0:
                    return None
                try:
                    reply = self._replies.get(timeout=left)
                except queue.Empty:
                    return None
                if int(reply.get("seq", -1)) == seq:
                    return reply.get("window")


MONITOR = MonitorChannel()


class RolloutChannel:
    """The worker's side of the physics rollout (#248), which the PARENT owns
    (it holds the simulator link, #79).

    ``request(req, timeout_s)`` writes ``{"rollout": {"seq": n, "request": req,
    "timeout_s": t}}`` on stdout and waits, bounded, for the matching
    ``{"rollout_reply": {"seq": n, "result": ...}}`` on stdin.  Returns the
    simulator's ``rollout_result`` (or the parent's ``{"ok": False, "error"}``),
    or None when nothing answered in time: the caller treats both as a rollout
    that could not run, which refuses.  The reply queue is bounded and an answer
    to an earlier request is dropped.
    """

    def __init__(self) -> None:
        self._replies: "queue.Queue" = queue.Queue(maxsize=2)
        self._send: Optional[Callable[..., None]] = None
        self._seq = 0
        self._lock = threading.Lock()

    def bind(self, send: Callable[..., None]) -> None:
        self._send = send

    def put(self, reply: Dict[str, Any]) -> None:
        try:
            self._replies.put_nowait(reply)
        except queue.Full:
            try:
                self._replies.get_nowait()
                self._replies.put_nowait(reply)
            except (queue.Empty, queue.Full):
                pass

    def request(self, req: Dict[str, Any], timeout_s: float) -> Optional[Dict[str, Any]]:
        if self._send is None:
            return {"ok": False, "error": "this process has no channel to the "
                                          "simulator's rollout"}
        with self._lock:
            self._seq += 1
            seq = self._seq
            while True:
                try:
                    self._replies.get_nowait()
                except queue.Empty:
                    break
            # The parent waits timeout_s on the simulator; this side a little
            # longer, so the parent's own answer (an error) is what arrives.
            self._send(rollout={"seq": seq, "request": req,
                                "timeout_s": float(timeout_s)})
            deadline = time.monotonic() + float(timeout_s) + 5.0
            while True:
                left = deadline - time.monotonic()
                if left <= 0:
                    return None
                try:
                    reply = self._replies.get(timeout=left)
                except queue.Empty:
                    return None
                if int(reply.get("seq", -1)) == seq:
                    return reply.get("result")


ROLLOUT = RolloutChannel()


# -- the SDK's side ----------------------------------------------------------------

def _fail(detail: str, **evidence) -> Dict[str, Any]:
    return {"status": "failed", "detail": detail, "evidence": evidence}


def run_recovery_plan(job, conn, *, emit=None, should_abort=None,
                      emit_confirm=None) -> Dict[str, Any]:
    _ensure_paths()
    from reachy_ai.motion.kinematics import CartesianPlanner
    from reachy_ai.scene.awareness import SceneModel
    from reachy_ai.tasks import rig_motion as M
    from reachy_ai.tasks.recovery import jobs as RJ
    from reachy_ai.tasks.recovery.check import live_scene

    refused = RJ.guard_job(job)
    if refused is not None:
        return refused
    phase = emit or (lambda _n: None)
    phase("connecting to the arm")
    robot = conn.robot()
    if robot is None or robot.r_arm is None:
        return _fail("the right arm is not available on the simulator")
    arm = robot.r_arm
    present = M.present_pose(arm)
    neck = None
    head = getattr(robot, "head", None)
    if head is not None:
        try:
            neck = {n: float(getattr(head, n).present_position) for n in NECK_JOINTS}
        except Exception:                                  # noqa: BLE001 - a record only
            neck = None
    scene = SceneModel.from_yaml(job["scene_file"])
    live = {k: tuple(v) for k, v in (job.get("live") or {}).items()}
    planner = CartesianPlanner(arm, scene=live_scene(scene, live))
    phase("planning the recovery")
    return RJ.run_plan(job, present=present, neck=neck, scene=scene, planner=planner,
                       rollout=ROLLOUT.request)


def run_recovery_look(job, conn, *, emit=None, should_abort=None,
                      emit_confirm=None) -> Dict[str, Any]:
    _ensure_paths()
    from reachy_ai.motion import gaze
    from reachy_ai.tasks.recovery import jobs as RJ
    import head_follower as HF

    refused = RJ.guard_job(job)
    if refused is not None:
        return refused
    robot = conn.robot()
    if robot is None:
        return _fail("the simulator connection is not available")
    cams = [c for c in (getattr(robot, "left_camera", None),
                        getattr(robot, "right_camera", None)) if c is not None]
    restore = job.get("restore_zoom")
    if restore:
        results = []
        for cam, level in zip(cams, restore):
            results.append(HF.set_zoom(cam, str(level)) if level else
                           {"ok": False, "why": "no previous level"})
        return {"status": "looked", "look": {"zoom_restored": results}}

    pose = job.get("neck") or {}
    try:
        pitch, yaw = float(pose["neck_pitch"]), float(pose["neck_yaw"])
    except (KeyError, TypeError, ValueError):
        return _fail("the look pose has no neck pitch and yaw")
    if not (gaze.PITCH_LIMITS[0] <= pitch <= gaze.PITCH_LIMITS[1]
            and gaze.YAW_LIMITS[0] <= yaw <= gaze.YAW_LIMITS[1]):
        return _fail("the look pose is outside the neck's travel")
    head = getattr(robot, "head", None)
    if head is None:
        return _fail("the SDK connection has no head")
    prev = []
    for cam in cams:
        try:
            prev.append(HF._level_name(HF.read_zoom(cam)))
        except Exception:                                  # noqa: BLE001
            prev.append(None)
    zoom = [HF.set_zoom(cam, "out") for cam in cams]
    try:
        robot.turn_on("head")
    except Exception as exc:                               # noqa: BLE001
        log.warning("turn_on(head): %r", exc)
    for name in NECK_JOINTS:
        getattr(head, name).compliant = False
    from reachy_ai.tasks import recovery_defaults as D
    settled = 0
    last = None
    t0 = time.monotonic()
    abort = should_abort or (lambda: False)
    while time.monotonic() - t0 < LOOK_SETTLE_S and not abort():
        head.neck_roll.goal_position = 0.0
        head.neck_pitch.goal_position = pitch
        head.neck_yaw.goal_position = yaw
        now = (float(head.neck_pitch.present_position), float(head.neck_yaw.present_position))
        # STEADY, not "at the goal": the neck holds about 1.3 deg off its goal at
        # high pitch (measured live 2026-11-30), so it is settled when it has stopped
        # moving and its offset is inside the allowance the look planner keeps
        # (`LOOK_NECK_OFFSET_DEG`); the measured pose is returned and recorded.
        steady = last is not None and max(abs(now[0] - last[0]),
                                          abs(now[1] - last[1])) <= LOOK_STEADY_DEG
        offset_ok = max(abs(now[0] - pitch), abs(now[1] - yaw)) <= D.LOOK_NECK_OFFSET_DEG
        settled = settled + 1 if (steady and offset_ok) else 0
        last = now
        if settled >= 5:
            break
        time.sleep(0.05)
    time.sleep(ZOOM_APPLY_S)                 # the render thread applies the zoom
    return {"status": "looked", "look": {
        "neck_goal": {"neck_pitch": pitch, "neck_yaw": yaw},
        "neck_measured": {n: float(getattr(head, n).present_position)
                          for n in NECK_JOINTS},
        "settled": settled >= 5, "zoom": zoom, "previous_zoom": prev}}


class _FlyIO:
    """`jobs.FlyIO` over the SDK arm."""

    def __init__(self, robot, arm, scene, monitor, wait_for_motors=None) -> None:
        self._robot, self._arm, self._monitor = robot, arm, monitor
        self._wait = wait_for_motors

    def present(self):
        from reachy_ai.tasks import rig_motion as M
        return M.present_pose(self._arm)

    def move(self, pose, seconds):
        from reachy_ai.tasks import rig_motion as M
        M.sdk_move(self._arm, dict(pose), float(seconds))

    def monitor_read(self):
        return self._monitor.read()

    def turn_on(self):
        self._robot.turn_on("r_arm")
        return True if self._wait is None else bool(self._wait(self._arm))

    def lower_to_rest(self, should_abort, on_phase, move):
        from reachy_ai.tasks import rig_motion as M
        return M.from_present(self._arm, should_abort=should_abort,
                              on_phase=on_phase,
                              move=lambda arm, pose, seconds: move(pose, seconds))


def run_recovery_fly(job, conn, *, emit=None, should_abort=None,
                     emit_confirm=None, monitor: Optional[MonitorChannel] = None,
                     wait_for_motors=None) -> Dict[str, Any]:
    _ensure_paths()
    from reachy_ai.motion import footprint as FP
    from reachy_ai.motion import rig_routes as R
    from reachy_ai.scene.awareness import SceneModel
    from reachy_ai.tasks.recovery import jobs as RJ
    from reachy_ai.tasks.recovery.check import live_scene

    refused = RJ.guard_job(job)
    if refused is not None:
        return refused
    phase = emit or (lambda _n: None)
    phase("connecting to the arm")
    robot = conn.robot()
    if robot is None or robot.r_arm is None:
        return _fail("the right arm is not available on the simulator")
    scene = SceneModel.from_yaml(job["scene_file"])
    live = {k: tuple(v) for k, v in (job.get("live") or {}).items()}

    def footprint(live_poses):
        clear = FP.route_footprint_clearances(
            live_scene(scene, {k: tuple(v) for k, v in live_poses.items()}),
            ["LOWER_TO_REST"])
        return min((c.distance for c in clear.values()), default=None)

    io = _FlyIO(robot, robot.r_arm, scene, monitor or MONITOR, wait_for_motors)
    # HEAD FOLLOW (#269): a recovery flight (and the learning-mode override,
    # which is one) moves the arm, so it is followed like any arm job.  Started
    # after the guard and the scene load, stopped and joined whatever happens.
    import head_follower as HF
    follow, follow_off = HF.start_session(
        dict(job, task_type="recovery_fly", moves_arm=True), robot, robot.r_arm,
        emit_confirm=emit_confirm)
    run_phase = phase
    if follow is not None:
        def run_phase(name):
            phase(name)
            follow.confirm(str(name))
    try:
        out = RJ.run_fly(job, io, scene=scene, should_abort=should_abort,
                         emit=run_phase, footprint=footprint,
                         route_check=R.check_route, rollout=ROLLOUT.request)
        if follow is not None:
            follow.confirm("finished")
    finally:
        record = follow.stop() if follow is not None else follow_off
    if isinstance(out, dict):
        out = dict(out, head_follow=record)
    return out
