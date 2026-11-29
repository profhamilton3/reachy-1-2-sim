"""The panel's side of head follow (#215): the switch and the confirmation capture.

Two things live here, both Python 3.8 and both free of any import of the SDK or
of `native_mujoco`:

THE SWITCH (`HeadFollowSwitch`)
    Head follow has its own enable switch, separate from anything else.  Its
    value is held in the panel SERVER's state (one value for the panel, not the
    browser's storage, and not per browser tab: there is one arm and one motion
    worker).  Default ON when the backend is the simulator
    (`REACHY_SIM_BACKEND == "mujoco-remote"`); forced OFF and not changeable on
    any other backend; not changeable while a motion runs, so a change applies
    from the NEXT job.  `REACHY_PANEL_HEAD_FOLLOW=0|1` sets the initial value
    (for regression runs: the N3 normal-mode regression runs with it OFF).
    `job_block()` is what travels in the job to the motion worker, which checks
    the backend again itself.

THE CONFIRMATION CAPTURE (`ConfirmCollector`)
    The motion worker emits one `{"confirm": {...}}` line at each phase
    boundary.  The result loop (`MotionWorker._wait_for_result`) handles those
    under the task lock and must never wait, so it only hands each one to this
    collector's BOUNDED queue (full: drop and count).  A background thread asks
    the simulator for a stereo capture of the tip (`SimLink.capture_stereo`),
    combines the worker's line with the graded capture into one record, and
    writes the two JPEGs into the artifacts directory.  `finish()` waits a
    bounded time for what is outstanding, marks the rest `timed out`, and joins
    the thread.

    The grading is simulator TRUTH (`input_source: sim_truth`).  It is a REPORT:
    it never feeds planning or aiming, and a missing or failed capture never
    fails the motion.
"""

from __future__ import annotations

import base64
import hashlib
import logging
import os
import queue
import re
import threading
import time
import uuid
from typing import Any, Callable, Dict, List, Optional, Tuple

log = logging.getLogger("reachy12.panel.head_follow")

BACKEND_ENV = "REACHY_SIM_BACKEND"
SIM_BACKEND = "mujoco-remote"
OVERRIDE_ENV = "REACHY_PANEL_HEAD_FOLLOW"

#: Confirmations waiting for the capture thread.  Full: drop and count.
QUEUE_MAX = 16
#: The most `finish()` waits for outstanding captures, seconds in total.
FINISH_WAIT_S = 3.0
#: One capture's own bound (under FINISH_WAIT_S so a thread never outlives it).
CAPTURE_TIMEOUT_S = 2.5
JOIN_S = 1.0


def _ensure_paths() -> None:
    import sys
    here = os.path.dirname(os.path.abspath(__file__))
    for candidate in (os.path.join(here, "..", "src"), "/opt/src"):
        if os.path.isdir(candidate) and candidate not in sys.path:
            sys.path.insert(0, candidate)


def values_in_force() -> Dict[str, Any]:
    _ensure_paths()
    from reachy_ai.tasks import recovery_defaults
    return recovery_defaults.values_in_force()


def default_artifact_dir() -> str:
    explicit = os.environ.get("REACHY_PANEL_ARTIFACT_DIR", "")
    if explicit:
        return explicit
    if os.path.isdir("/opt/artifacts"):
        return "/opt/artifacts"
    return os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "artifacts")


# -- the switch ------------------------------------------------------------

class HeadFollowSwitch:
    """See the module docstring.  Thread-safe; never raises."""

    def __init__(self, *, env: Optional[Dict[str, str]] = None,
                 motion_busy: Callable[[], bool] = lambda: False) -> None:
        self._env = os.environ if env is None else env
        self._motion_busy = motion_busy
        self._lock = threading.Lock()
        override = str(self._env.get(OVERRIDE_ENV, "")).strip().lower()
        self._override = (override if override in ("0", "1", "false", "true",
                                                   "off", "on") else "")
        self._value = self._override not in ("0", "false", "off")
        # Where the current value came from: "default", "env" or "operator".
        self._source = "env" if self._override else "default"

    def bind_motion_busy(self, motion_busy: Callable[[], bool]) -> None:
        """Tell the switch how to ask whether a motion is running (the
        executor passes its motion lock's `locked`)."""
        self._motion_busy = motion_busy

    def backend(self) -> str:
        return str(self._env.get(BACKEND_ENV, "")).strip().lower()

    def is_simulator(self) -> bool:
        return self.backend() == SIM_BACKEND

    def enabled(self) -> bool:
        """Whether the NEXT job runs head follow."""
        with self._lock:
            return bool(self._value) and self.is_simulator()

    def status(self) -> Dict[str, Any]:
        sim = self.is_simulator()
        try:
            busy = bool(self._motion_busy())
        except Exception:                             # noqa: BLE001
            busy = False
        with self._lock:
            value = bool(self._value)
            source = self._source
        if not sim:
            reason = (f"off (forced): backend is {self.backend() or 'unset'}, "
                      "not the simulator")
        elif source == "operator":
            reason = ("on: switched on by the operator" if value
                      else "off: switched off by the operator")
        elif source == "env":
            reason = f"{'on' if value else 'off'}: {OVERRIDE_ENV}={self._override}"
        else:
            reason = "on: default in the simulator"
        return {"enabled": value and sim, "value": value, "forced_off": not sim,
                "changeable": sim and not busy,
                "locked_by_motion": sim and busy,
                "backend": self.backend(), "reason": reason}

    def set(self, enabled: Any) -> Tuple[bool, Dict[str, Any]]:
        """Change the switch.  (ok, status or {"error", "code"}).  Refused off
        the simulator and while a motion runs."""
        if not isinstance(enabled, bool):
            return False, {"error": "enabled must be true or false.",
                           "code": "bad_body"}
        if not self.is_simulator():
            return False, {"error": "Head follow is forced off on this backend.",
                           "code": "forced_off", **self.status()}
        with self._lock:
            if self._motion_busy():
                return False, {"error": ("A motion is running; a change applies "
                                         "from the next one."),
                               "code": "motion_running"}
            self._value = enabled
            self._source = "operator"
        return True, self.status()

    def job_block(self) -> Dict[str, Any]:
        """What travels in the job to the motion worker."""
        st = self.status()
        return {"enabled": bool(st["enabled"]), "reason": st["reason"],
                "values": values_in_force()}


# -- the capture -----------------------------------------------------------

def _slug(text: str) -> str:
    return re.sub(r"[^A-Za-z0-9]+", "-", str(text)).strip("-").lower()[:24] or "phase"


#: The prediction that goes with a capture's actual zoom: ZERO is the SDK's
#: "unset", rendered as INTER.  IN has no prediction.
_PREDICTION_FOR_ZOOM = {"out": "out", "inter": "inter", "zero": "inter"}


def _pick_predicted(confirm: Dict[str, Any], zoom_level: str):
    """(prediction, which) for the capture's ACTUAL zoom, or (None, None)."""
    which = _PREDICTION_FOR_ZOOM.get(str(zoom_level).lower())
    pred = (confirm.get("predicted_px") or {}).get(which) if which else None
    return (pred, which) if pred else (None, None)


def _eye(cap_cam: Dict[str, Any]) -> Dict[str, Any]:
    pts = cap_cam.get("points") or []
    return dict(pts[0]) if pts else {}


def combine(confirm: Dict[str, Any], capture: Dict[str, Any],
            images: Dict[str, Dict[str, Any]], received_mono: float) -> Dict[str, Any]:
    """The worker's confirmation and the graded capture, as one record."""
    zoom = str(capture.get("zoom_level") or "")
    predicted, predicted_for = _pick_predicted(confirm, zoom)
    truth: Dict[str, Any] = {}
    error_px: Dict[str, Any] = {}
    in_frame: List[Optional[bool]] = []
    hidden: List[Optional[bool]] = []
    for cam, key in (("left_camera", "left"), ("right_camera", "right")):
        g = _eye((capture.get("cameras") or {}).get(cam) or {})
        truth[key] = {k: g.get(k) for k in ("u", "v", "depth_m", "in_frame",
                                            "hidden", "visible_pixels",
                                            "hand_pixels", "clear_pixels",
                                            "nearest_occluder", "window_px",
                                            "seg_body", "reason")}
        in_frame.append(g.get("in_frame"))
        hidden.append(g.get("hidden"))
        p = (predicted or {}).get(key)
        if p and g.get("u") is not None:
            error_px[key] = [round(g["u"] - p[0], 2), round(g["v"] - p[1], 2)]
        else:
            error_px[key] = None
    both = (None if any(v is None for v in in_frame) else all(in_frame))
    if any(v is True for v in hidden):
        hid: Optional[bool] = True
    elif all(v is False for v in hidden):
        hid = False
    else:
        hid = None
    return {
        "phase": confirm.get("phase"),
        "capture": "ok",
        "event": (confirm.get("detail") or None),
        "sim_step": capture.get("sim_step"),
        "sim_time_s": capture.get("sim_time_s"),
        "scene_revision": capture.get("scene_revision"),
        "zoom_level": zoom,
        "fov_y_deg": capture.get("fov_y_deg"),
        "distortion": capture.get("distortion"),
        "sites_in_grading": capture.get("sites_in_grading"),
        "neck_deg": confirm.get("neck_deg"),
        "follow": confirm.get("follow"),
        "tip_world_m": confirm.get("tip_world_m"),
        "arm_joints_deg": confirm.get("arm_joints_deg"),
        "worker_wall_utc": confirm.get("wall_utc"),
        "predicted_px": predicted,
        "predicted_for_zoom": predicted_for,
        "predicted_px_all": confirm.get("predicted_px"),
        "truth_px": truth,
        "truth_minus_predicted_px": error_px,
        "in_both_frames": both,
        "hidden": hid,
        "input_source": "sim_truth",
        "capture_lag_s": round(received_mono - float(confirm.get("mono_s") or 0.0), 3),
        "images": images,
    }


class ConfirmCollector:
    """Collects one job's per-phase confirmations.  Create one per job, call
    ``start()``, hand it ``submit`` as the worker's ``on_confirm``, and call
    ``finish()`` before returning the job's result."""

    def __init__(self, link: Any, *, artifact_dir: str = "",
                 own_bodies: Optional[Tuple[str, ...]] = None,
                 window_m: Optional[float] = None,
                 depth_tol_m: Optional[float] = None,
                 clock: Callable[[], float] = time.monotonic,
                 queue_max: int = QUEUE_MAX,
                 capture_timeout_s: float = CAPTURE_TIMEOUT_S) -> None:
        _ensure_paths()
        from reachy_ai.motion import head_follow as HF
        from reachy_ai.tasks import recovery_defaults as D
        self._link = link
        self._dir = artifact_dir or default_artifact_dir()
        self._own = tuple(own_bodies if own_bodies is not None
                          else HF.DEFAULT_OWN_BODIES)
        self._window = float(D.CONFIRM_WINDOW_M if window_m is None else window_m)
        self._tol = float(D.CONFIRM_DEPTH_TOL_M if depth_tol_m is None else depth_tol_m)
        self._clock = clock
        self._timeout = capture_timeout_s
        self._q: "queue.Queue" = queue.Queue(maxsize=queue_max)
        self._run_id = uuid.uuid4().hex[:10]
        self._lock = threading.Lock()
        self._records: Dict[int, Dict[str, Any]] = {}
        self._phases: Dict[int, str] = {}
        self._seq = 0
        self.dropped = 0
        self._closed = False
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, name="confirm-capture",
                                        daemon=True)
        self.joined: Optional[bool] = None

    # -- the result loop's side: never blocks --------------------------------

    def start(self) -> None:
        self._thread.start()

    def submit(self, confirm: Dict[str, Any]) -> bool:
        """Hand one confirmation over.  Never blocks; False when dropped."""
        with self._lock:
            if self._closed:
                return False
            seq = self._seq
            self._seq += 1
            self._phases[seq] = str(confirm.get("phase"))
        try:
            self._q.put_nowait((seq, confirm))
            return True
        except queue.Full:
            with self._lock:
                self.dropped += 1
                self._records[seq] = {"phase": self._phases[seq],
                                      "capture": "dropped: the capture queue was full"}
            return False

    # -- the capture thread --------------------------------------------------

    def _run(self) -> None:
        while not self._stop.is_set():
            try:
                item = self._q.get(timeout=0.1)
            except queue.Empty:
                continue
            if item is None:
                break
            seq, confirm = item
            try:
                rec = self._capture_one(seq, confirm)
            except Exception as exc:                  # noqa: BLE001 - a report only
                rec = {"phase": confirm.get("phase"),
                       "capture": f"failed: {exc.__class__.__name__}: {exc}"}
            with self._lock:
                if not self._closed:
                    self._records[seq] = rec

    def _capture_one(self, seq: int, confirm: Dict[str, Any]) -> Dict[str, Any]:
        phase = confirm.get("phase")
        tip = confirm.get("tip_world_m")
        if not tip:
            return {"phase": phase, "capture": "failed: no tip position"}
        cap = self._link.capture_stereo(
            [{"name": "tip", "xyz": list(tip)}], own_bodies=self._own,
            window_m=self._window, depth_tol_m=self._tol,
            timeout_s=self._timeout)
        received = self._clock()
        if not cap.get("ok"):
            return {"phase": phase, "capture": "failed: " + str(cap.get("error")),
                    "worker_wall_utc": confirm.get("wall_utc"),
                    "follow": confirm.get("follow")}
        images = self._write_images(seq, str(phase), cap)
        return combine(confirm, cap, images, received)

    def _write_images(self, seq: int, phase: str, cap: Dict[str, Any]) -> Dict[str, Any]:
        out: Dict[str, Any] = {}
        os.makedirs(self._dir, exist_ok=True)
        for cam, key in (("left_camera", "left"), ("right_camera", "right")):
            data = base64.b64decode(
                ((cap.get("cameras") or {}).get(cam) or {}).get("jpeg_b64") or "")
            if not data:
                out[key] = None
                continue
            stem = "head_follow_%s_%02d_%s_%s" % (self._run_id, seq, _slug(phase), key)
            path = None
            for n in range(1, 100):
                cand = os.path.join(self._dir, stem + (".jpg" if n == 1
                                                       else "_%d.jpg" % n))
                try:
                    with open(cand, "xb") as handle:
                        handle.write(data)
                    path = cand
                    break
                except FileExistsError:
                    continue
            out[key] = ({"path": path, "sha256": hashlib.sha256(data).hexdigest(),
                         "bytes": len(data)} if path else None)
        return out

    # -- the executor's side ------------------------------------------------

    def finish(self, wait_s: float = FINISH_WAIT_S) -> Dict[str, Any]:
        """Wait (bounded, ``wait_s`` in total) for outstanding captures, mark
        the rest `timed out`, stop and join the thread, and return
        ``{"phases": [...], "dropped": n, "thread_joined": bool}``."""
        deadline = time.monotonic() + max(0.0, wait_s)
        while time.monotonic() < deadline:
            with self._lock:
                if len(self._records) >= self._seq:
                    break
            time.sleep(0.02)
        with self._lock:
            self._closed = True
            records = []
            for seq in range(self._seq):
                records.append(dict(self._records.get(seq) or {
                    "phase": self._phases.get(seq), "capture": "timed out"}))
            dropped = self.dropped
        self._stop.set()
        try:
            self._q.put_nowait(None)
        except queue.Full:
            pass
        if self._thread.is_alive():
            self._thread.join(timeout=JOIN_S)
        self.joined = not self._thread.is_alive()
        return {"phases": records, "dropped": dropped,
                "thread_joined": self.joined,
                "window_m": self._window, "depth_tol_m": self._tol,
                "own_bodies": list(self._own), "input_source": "sim_truth"}
