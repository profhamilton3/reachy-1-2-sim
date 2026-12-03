"""Head follow, applied: the follower thread of one motion job (#215, design §7).

`reachy_ai.motion.head_follow` decides where to aim and how far one update may
move the neck.  This module applies it, inside the motion worker, with the
rules the issue sets:

ONE MOVER, ONE SDK CONNECTION.  The head goals come from the same process and
the same SDK client as the arm.  The follower is a thread of that process; it
writes `goal_position` on the three neck joints and nothing else, as plain
non-blocking writes, so the arm's streaming is never blocked or delayed by it.
It reads the arm's `present_position`s (local cache, no RPC) and runs the FK
locally (`kinematics.tip_pose`): no IK/FK RPCs.  It aims only through `gaze`,
never `head.look_at()` (#222).

IT MUST NEVER HURT THE ARM JOB.  Nothing in here raises into the job.  Any
follower error is recorded and the follower stops; the arm goes on.  `stop()`
joins the thread (bounded) and always returns the record.

SIM ONLY.  `head_follow_allowed` refuses unless the job's head-follow block says
enabled AND the environment says the backend is the simulator
(`REACHY_SIM_BACKEND == "mujoco-remote"`).  Forced off otherwise, with the reason
recorded.

THE SETPOINTS KEEP STREAMING.  Under mujoco-remote the neck only converges if
goals keep arriving, so between the (at most 5 Hz) aim updates the follower
streams the interpolated goal at `STREAM_HZ`; each update is a segment the
stream walks in one update period.

TRUTH NEVER AIMS.  The per-phase confirmation carries the model's predicted
pixels; the simulator's graded truth for them is added downstream, by the panel,
and only grades.
"""

from __future__ import annotations

import datetime
import logging
import os
import sys
import threading
import time
from typing import Any, Callable, Dict, List, Optional

log = logging.getLogger("reachy12.motion.head_follow")

#: The environment variable that names the backend, and the one value that
#: allows head follow.
BACKEND_ENV = "REACHY_SIM_BACKEND"
SIM_BACKEND = "mujoco-remote"

#: WHICH JOBS ARE FOLLOWED (#269, owner decision 2026-12-03): every job that
#: moves the arm or the gripper, decided from what the job moves and not from a
#: list of task types, so a new arm or gripper ability is followed without
#: touching this file.  The parent stamps `job["moves_arm"]` (from the ability's
#: `moves_arm`; a recovery flight always moves the arm).  A job that moves
#: neither (look_at, a question, a refusal) has no follower.
MOVES_KEY = "moves_arm"

#: How often the interpolated neck goal is written between aim updates.  Not a
#: head-follow tunable (those are in `recovery_defaults`): it only keeps
#: setpoints arriving so the neck converges.
STREAM_HZ = 20.0

#: Most confirmations one job emits (a bound; the crane has about six
#: boundaries and a wave six apexes).
MAX_CONFIRMS = 24

#: How long `stop()` waits for the follower thread.
JOIN_TIMEOUT_S = 2.0

#: Before restoring the zoom, the follower waits until at least this long after
#: the last confirmation it emitted, so that confirmation's capture renders at
#: the follow zoom and not at the restored one.  The capture lag measured live
#: was 35-95 ms; this is several times that.  Bounded: never more than this.
CONFIRM_SETTLE_S = 0.5

#: The only joints this module ever writes.
NECK_JOINTS = ("neck_roll", "neck_pitch", "neck_yaw")


def _ensure_paths() -> None:
    here = os.path.dirname(os.path.abspath(__file__))
    for candidate in (os.path.join(here, "..", "src"), "/opt/src"):
        if os.path.isdir(candidate) and candidate not in sys.path:
            sys.path.insert(0, candidate)


def head_follow_allowed(job: Dict[str, Any], env: Optional[Dict[str, str]] = None):
    """(allowed, reason).  The job's block must say enabled AND the backend must
    be the simulator.  The reason is recorded either way."""
    env = os.environ if env is None else env
    block = job.get("head_follow") or {}
    if not block.get("enabled"):
        why = str(block.get("reason") or "the job did not enable head follow")
        return False, (why if why.startswith("off") else "off: " + why)
    if job.get(MOVES_KEY) is not True:
        return False, "off: the job moves neither the arm nor the gripper"
    backend = str(env.get(BACKEND_ENV, "")).strip().lower()
    if backend != SIM_BACKEND:
        return False, ("off: the backend is not the simulator "
                       f"({BACKEND_ENV}={backend or 'unset'}); head follow never "
                       "runs on a robot")
    why = str(block.get("reason") or "enabled")
    return True, (why if why.startswith("on") else "on: " + why)


# -- zoom through the SDK camera API ------------------------------------------

def _level_name(raw: Any) -> str:
    """A zoom level as a lower-case word, whatever the SDK returns for it."""
    name = getattr(raw, "name", None)
    if isinstance(name, str):
        return name.lower()
    value = getattr(raw, "value", raw)
    return str(value).strip().lower()


def _sdk_zoom_level(level: str):
    """``reachy_sdk.camera.ZoomLevel.<LEVEL>`` (ZERO=0, IN=1, INTER=2, OUT=3),
    or None when reachy_sdk is not importable (a stub SDK in a test)."""
    try:
        from reachy_sdk.camera import ZoomLevel                # type: ignore
    except Exception:                                          # noqa: BLE001
        return None
    return getattr(ZoomLevel, level.upper())


def read_zoom(cam: Any) -> Any:
    return getattr(cam, "zoom_level")


def set_zoom(cam: Any, level: str, raw: Any = None) -> Dict[str, Any]:
    """Set one camera's zoom and verify by reading it back.

    The SDK's setter (`Camera.zoom_level = ZoomLevel.X`) sends SendZoomCommand
    and refuses ZERO ("use homing instead"), so ZERO is reached with
    `zoom_homing()`, never the setter.  The value is ``reachy_sdk.camera.
    ZoomLevel.<LEVEL>`` (``raw`` first, when a value read earlier from the same
    camera is given); the plain name is used ONLY when reachy_sdk is not
    importable (a stub in a test).  Returns ``{"ok": bool, "how": ...,
    "read_back": str|None}``; never raises.
    """
    how = "homing" if level.lower() == "zero" else "setter"
    read_back = None
    try:
        if how == "homing":
            cam.zoom_homing()
        else:
            value = raw if raw is not None else _sdk_zoom_level(level)
            cam.zoom_level = level.lower() if value is None else value
        read_back = _level_name(read_zoom(cam))
        return {"ok": read_back == level.lower(), "how": how,
                "read_back": read_back}
    except Exception as exc:                   # noqa: BLE001
        return {"ok": False, "how": how, "read_back": read_back,
                "error": f"{exc.__class__.__name__}: {exc}"}


class HeadFollowSession:
    """The follower of one job.  ``start()``, then the job runs and calls
    ``confirm(phase)`` at its boundaries, then ``stop()`` (always, in a
    `finally`) returns the record."""

    def __init__(self, robot: Any, arm: Any, *, task_type: str,
                 emit_confirm: Optional[Callable[[Dict[str, Any]], None]] = None,
                 values: Optional[Dict[str, Any]] = None,
                 clock: Callable[[], float] = time.monotonic,
                 stream_hz: Optional[float] = None) -> None:
        _ensure_paths()
        from reachy_ai.motion import head_follow as HF
        from reachy_ai.tasks import recovery_defaults as D
        self._HF, self._D = HF, D
        self._robot, self._arm = robot, arm
        self._task = task_type
        self._emit = emit_confirm
        self._clock = clock
        self._stream_period = 1.0 / (stream_hz or STREAM_HZ)
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._head = getattr(robot, "head", None)
        # What the follower is doing, read by `confirm` from the arm's thread.
        self.state = HF.STATE_OFF
        self.mode = "track" if task_type != "wave" else "pending"
        self.clamped = False
        self.neck_goal = (0.0, 0.0)                  # last streamed (pitch, yaw)
        self.zoom: Dict[str, Any] = {"requested": "out", "state": "pending"}
        self.wave: Optional[Dict[str, Any]] = None
        self.updates = 0
        self.clamped_updates = 0
        self.errors: List[str] = []
        self.confirms = 0
        self.confirms_dropped = 0
        self.joined = None                           # None until stop()
        self._last_confirm_at: Optional[float] = None
        self.zoom_restore_delayed_s = 0.0
        self._prev_zoom: Dict[str, Any] = {}
        self._values = dict(values or {})

    # -- the thread ---------------------------------------------------------

    def start(self) -> None:
        if self._thread is not None:
            return
        self._thread = threading.Thread(target=self._run, name="head-follow",
                                        daemon=True)
        self._thread.start()

    def stop(self) -> Dict[str, Any]:
        """Stop and join (bounded), restore the zoom, and return the record.
        Never raises."""
        self._stop.set()
        t = self._thread
        if t is not None:
            try:
                t.join(timeout=JOIN_TIMEOUT_S)
            except Exception as exc:                 # noqa: BLE001
                self._error(f"join: {exc!r}")
            self.joined = not t.is_alive()
            if not self.joined:
                self._error("the follower thread did not stop in time")
        return self.record()

    def _error(self, message: str) -> None:
        if len(self.errors) < 8:
            self.errors.append(message)
        log.warning("head follow: %s", message)

    def _cameras(self) -> List[Any]:
        return [c for c in (getattr(self._robot, "left_camera", None),
                            getattr(self._robot, "right_camera", None))
                if c is not None]

    def _setup(self) -> None:
        """Neck stiff, zoom OUT.  Each part is recorded, none is fatal."""
        head = self._head
        if head is None:
            raise RuntimeError("the SDK connection has no head")
        try:
            self._robot.turn_on("head")
        except Exception as exc:                     # noqa: BLE001 - best effort
            self._error(f"turn_on(head): {exc!r}")
        for name in NECK_JOINTS:
            joint = getattr(head, name)
            # Stiff FIRST (as `primitives.look_at` does): a goal written to a
            # compliant neck is quietly ignored.  The goal that follows holds
            # where the neck is, so stiffening does not make it jump.
            joint.compliant = False
            try:
                joint.goal_position = float(joint.present_position)
            except Exception:                        # noqa: BLE001
                pass
        cams = self._cameras()
        if not cams:
            self.zoom = {"requested": "out", "state": "absent",
                         "why": "the SDK connection has no camera, so zoom "
                                "stays where it is"}
            return
        # Read EVERY camera's level before setting any: the simulator holds one
        # level for both eyes, so reading the second after setting the first
        # would record OUT as "previous" and restore it at the end.
        results = []
        for cam in cams:
            try:
                raw = read_zoom(cam)
            except Exception as exc:                 # noqa: BLE001
                raw = None
                results.append({"ok": False, "why": f"read: {exc!r}"})
            self._prev_zoom[id(cam)] = (cam, raw)
        for cam in cams:
            results.append(set_zoom(cam, "out"))
        ok = all(r.get("ok") for r in results)
        self.zoom = {"requested": "out", "state": "out" if ok else "not set",
                     "previous": [(_level_name(raw) if raw is not None else None)
                                  for _cam, raw in self._prev_zoom.values()],
                     "results": results}

    def _restore_zoom(self) -> None:
        if self.zoom.get("state") != "out":
            return
        # Let the last confirmation's capture render at the follow zoom.
        delay = 0.0
        if self._last_confirm_at is not None:
            delay = min(CONFIRM_SETTLE_S, max(
                0.0, self._last_confirm_at + CONFIRM_SETTLE_S - self._clock()))
        if delay > 0.0:
            time.sleep(delay)
        self.zoom_restore_delayed_s = round(delay, 3)
        restored = []
        for cam, raw in self._prev_zoom.values():
            if raw is None:
                restored.append({"ok": False, "why": "no previous level was read"})
                continue
            restored.append(set_zoom(cam, _level_name(raw), raw=raw))
        self.zoom["restored"] = restored

    def _read_arm_joints(self) -> List[float]:
        from reachy_ai.motion.kinematics import R_ARM_JOINTS
        return [float(getattr(self._arm, n).present_position) for n in R_ARM_JOINTS]

    def _write_neck(self, pitch: float, yaw: float) -> None:
        self._head.neck_pitch.goal_position = float(pitch)
        self._head.neck_yaw.goal_position = float(yaw)
        self.neck_goal = (float(pitch), float(yaw))

    def _run(self) -> None:
        HF, D = self._HF, self._D
        try:
            try:
                self._setup()
            except Exception as exc:                 # noqa: BLE001
                self._error(f"setup: {exc!r}")
                return
            self._head.neck_roll.goal_position = 0.0
            zoom_level = "out" if self.zoom.get("state") == "out" else "inter"
            if self._task == "wave":
                from reachy_ai.motion import gaze
                self.wave = HF.wave_hold_decision(
                    cameras=gaze.cameras_for_zoom(zoom_level))
                self.mode = self.wave["mode"]
            hold_aim = ((self.wave["neck_pitch"], self.wave["neck_yaw"])
                        if self.mode == "hold" else None)

            cur = (float(self._head.neck_pitch.present_position),
                   float(self._head.neck_yaw.present_position))
            self.neck_goal = cur
            target = cur                      # the aim the stream is walking to
            seg_start, seg_t0 = cur, self._clock()
            last_eval = seg_t0 - 1.0 / D.HEAD_FOLLOW_RATE_HZ   # first one is due
            period = 1.0 / D.HEAD_FOLLOW_RATE_HZ
            self.state = HF.STATE_HOLDING if hold_aim else HF.STATE_TRACKING
            while not self._stop.is_set():
                now = self._clock()
                if now - last_eval >= period - 1e-9:
                    if hold_aim is not None:
                        aim, clamped = hold_aim, False
                    else:
                        tip = HF.tip_world(self._read_arm_joints())
                        ap, ay, clamped = HF.aim_for_tip(tip)
                        aim = (ap, ay)
                    step = HF.step_aim(target, aim, now - last_eval)
                    last_eval = now
                    self.clamped = bool(clamped)
                    if hold_aim is None:
                        self.state = (HF.STATE_CLAMPED if clamped
                                      else HF.STATE_TRACKING)
                    if step.updated:
                        seg_start, seg_t0 = self.neck_goal, now
                        target = (step.pitch, step.yaw)
                        self.updates += 1
                        if clamped:
                            self.clamped_updates += 1
                f = (now - seg_t0) / period
                p, y = HF.interpolate(seg_start, target, f)
                self._write_neck(p, y)
                self._stop.wait(self._stream_period)
        except Exception as exc:                     # noqa: BLE001 - recorded, never raised
            self._error(f"{exc.__class__.__name__}: {exc}")
            self.state = self._HF.STATE_OFF
        finally:
            try:
                self._restore_zoom()
            except Exception as exc:                 # noqa: BLE001
                self._error(f"zoom restore: {exc!r}")

    # -- the confirmation ---------------------------------------------------

    def confirm(self, phase: str, **detail: Any) -> None:
        """Emit one per-phase confirmation line.  A report: it reads, it never
        moves anything, and it never raises into the job."""
        if self._emit is None:
            return
        if self.confirms >= MAX_CONFIRMS:
            self.confirms_dropped += 1
            return
        try:
            HF = self._HF
            from reachy_ai.motion.kinematics import R_ARM_JOINTS
            arm = {n: round(float(getattr(self._arm, n).present_position), 3)
                   for n in list(R_ARM_JOINTS) + ["r_gripper"]
                   if hasattr(self._arm, n)}
            joints = [arm[n] for n in R_ARM_JOINTS]
            neck = {}
            for n in NECK_JOINTS:
                try:
                    neck[n] = round(float(getattr(self._head, n).present_position), 3)
                except Exception:                    # noqa: BLE001
                    neck[n] = None
            tip = HF.tip_world(joints)
            pitch = neck.get("neck_pitch")
            yaw = neck.get("neck_yaw")
            predicted: Dict[str, Any] = {}
            if pitch is not None and yaw is not None:
                # BOTH, always (cheap): the capture's own zoom decides which
                # one the panel compares it with, so a capture that rendered
                # at another zoom than the follow zoom is not held to the
                # wrong prediction.
                predicted["out"] = HF.predicted_pixels(tip, pitch, yaw, "out")
                predicted["inter"] = HF.predicted_pixels(tip, pitch, yaw, "inter")
            line = {
                "phase": phase,
                "detail": detail or None,
                "task_type": self._task,
                "wall_utc": datetime.datetime.now(datetime.timezone.utc).strftime(
                    "%Y-%m-%dT%H:%M:%S.%fZ"),
                "mono_s": self._clock(),
                "arm_joints_deg": arm,
                "neck_deg": neck,
                "tip_world_m": [round(v, 5) for v in tip],
                "predicted_px": predicted,
                "zoom": {"state": self.zoom.get("state")},
                "follow": {"state": self.state, "mode": self.mode,
                           "clamped": self.clamped},
            }
            self.confirms += 1
            self._last_confirm_at = self._clock()
            self._emit(line)
        except Exception as exc:                     # noqa: BLE001
            self._error(f"confirm {phase}: {exc!r}")

    # -- the record ---------------------------------------------------------

    def record(self) -> Dict[str, Any]:
        return {
            "enabled": True,
            "mode": self.mode,
            "state_at_end": self.state,
            "wave": self.wave,
            "zoom": self.zoom,
            "zoom_restore_delayed_s": self.zoom_restore_delayed_s,
            "updates": self.updates,
            "clamped_updates": self.clamped_updates,
            "clamped_note": (self._HF.OUT_OF_REACH if self.clamped_updates else None),
            "joints_written": list(NECK_JOINTS),
            "stream_hz": 1.0 / self._stream_period,
            "confirms": self.confirms,
            "confirms_dropped": self.confirms_dropped,
            "errors": list(self.errors),
            "thread_joined": self.joined,
            "values": dict(self._values),
        }


def start_session(job: Dict[str, Any], robot: Any, arm: Any, *,
                  emit_confirm: Optional[Callable[[Dict[str, Any]], None]] = None,
                  env: Optional[Dict[str, str]] = None):
    """(session or None, record-when-off).  Never raises.

    ``session`` is started; the caller must `stop()` it in a `finally`.  When
    head follow does not run, ``session`` is None and the second value says why
    (it goes into the result as the job's ``head_follow`` record).
    """
    block = job.get("head_follow") or {}
    allowed, why = head_follow_allowed(job, env)
    if not allowed:
        return None, {"enabled": False, "reason": why,
                      "values": dict(block.get("values") or {})}
    try:
        session = HeadFollowSession(robot, arm, task_type=job.get("task_type"),
                                    emit_confirm=emit_confirm,
                                    values=block.get("values"))
        session.start()
        return session, None
    except Exception as exc:                         # noqa: BLE001
        return None, {"enabled": False,
                      "reason": f"off: the follower could not start: {exc!r}",
                      "values": dict(block.get("values") or {})}


# -- the boundaries of a crane/side/place flight --------------------------------

def crane_boundary(kind: str, kw: Dict[str, Any]) -> Optional[str]:
    """The confirmation phase a crane event marks, or None.

    approach  = the phase "HOVER pause ..." (the hand is over the part)
    close     = the phase "lift" (the grip is closed, the lift about to start)
    lift      = the HELD event
    transport = the phase "set-down at ..."
    release   = the RELEASE event
    withdrawal = the WITHDRAWN event
    """
    if kind == "phase":
        name = str(kw.get("name") or "")
        if name.startswith("HOVER pause"):
            return "approach"
        if name == "lift":
            return "close"
        if name.startswith("set-down at "):
            return "transport"
        return None
    return {"HELD": "lift", "RELEASE": "release",
            "WITHDRAWN": "withdrawal"}.get(kind)


def with_confirms(on_event: Callable[..., None],
                  session: Optional[HeadFollowSession]) -> Callable[..., None]:
    """``on_event`` with a confirmation at each boundary.  The original event
    handler runs first and unchanged; the confirmation never raises."""
    if session is None:
        return on_event

    def wrapped(kind, **kw):
        on_event(kind, **kw)
        boundary = crane_boundary(kind, kw)
        if boundary is not None:
            session.confirm(boundary, event=kind)
    return wrapped
