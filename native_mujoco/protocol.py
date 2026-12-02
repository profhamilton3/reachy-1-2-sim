"""
R12-400: Versioned WebSocket protocol for the native MuJoCo server.

All messages are JSON objects with a "type" field.  The server binds on
127.0.0.1:8765 by default.  The Docker compatibility core connects as a
WebSocket client via ws://host.docker.internal:8765.

Protocol version: PROTOCOL_VERSION = 1

Handshake sequence
------------------
1. Client sends   hello
2. Server replies hello_ack  (or error if version mismatch)
3. Server begins  pushing state at ~sim_fps
4. Client may send joint_command / reset / pause at any time
5. Either side sends heartbeat; other must reply with heartbeat_ack
6. Server sends shutdown on clean exit; client sends disconnect

Message catalogue
-----------------
Client → Server:
  hello           version negotiation
  joint_command   set target joint positions (radians)
  place_object    put a free-joint object on a named grid cell (scene setup)
  scene_load      load a scene document
  reset           reset simulation state
  pause           pause or resume stepping
  acquire_control take the execution lease
  release_control give the execution lease back
  zoom_command    set the motorised zoom level
  capture_stereo  one stereo pair from ONE sim step, graded against sim truth
                  (read-only; reply goes to the requester only) (#215); with
                  grading "swept", up to MAX_SWEPT_POINTS points graded by line
                  of sight, for the recovery look (#213)
  monitor_contacts  start / read / stop the runtime contact monitor of the
                  requesting connection (#213): read-only, reply to the
                  requester only
  heartbeat       liveness check
  heartbeat_ack   reply to server's heartbeat
  disconnect      clean shutdown request

Server → Client:
  hello_ack       confirm connection and capabilities
  control_ack     result of acquire_control / release_control
  place_ack       result of place_object
  state           snapshot: joints + object poses + metadata
  camera_frame    one JPEG-encoded camera image
  scene_ack       result of scene_load
  reset_ack       result of reset
  stereo_capture  result of capture_stereo (requester only) (#215)
  contact_window  result of monitor_contacts (requester only) (#213)
  heartbeat       liveness check
  heartbeat_ack   reply to client's heartbeat
  error           non-fatal error report
  shutdown        server is stopping
"""

from __future__ import annotations

import json
import math
import time
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Mapping, Optional, Tuple

PROTOCOL_VERSION = 1
_MAX_IMAGE_BYTES = 4 * 1024 * 1024   # 4 MiB sanity limit per camera frame
_MAX_SCENE_BYTES = 256 * 1024        # 256 KiB scene payload limit


# ---------------------------------------------------------------------------
# Serialisation helpers
# ---------------------------------------------------------------------------

def _now_ns() -> int:
    return time.monotonic_ns()


def encode(msg: Dict[str, Any]) -> str:
    return json.dumps(msg, separators=(",", ":"))


def decode(raw: str) -> Dict[str, Any]:
    return json.loads(raw)


# ---------------------------------------------------------------------------
# Client → Server messages
# ---------------------------------------------------------------------------

@dataclass
class Hello:
    type: str = field(default="hello", init=False)
    protocol_version: int = PROTOCOL_VERSION
    client_id: str = ""

    def encode(self) -> str:
        return encode(asdict(self))


@dataclass
class JointCommand:
    """Full 21-element lists in MJCF joint order (from joint_map).

    Only target_rad is required.  The optional per-joint lists carry the v1 SDK
    actuator/compliance semantics (R12-501); each element may be None to leave
    that joint's current setting unchanged.
    """
    type: str = field(default="joint_command", init=False)
    seq: int = 0
    target_rad: List[float] = field(default_factory=list)
    mask: Optional[List[bool]] = None  # None = apply all; True element = apply
    compliant: Optional[List[Optional[bool]]] = None
    speed_limit_rad_s: Optional[List[Optional[float]]] = None
    torque_limit_percent: Optional[List[Optional[float]]] = None

    def encode(self) -> str:
        return encode(asdict(self))


@dataclass
class SceneLoad:
    type: str = field(default="scene_load", init=False)
    scene_document: Dict[str, Any] = field(default_factory=dict)
    request_id: str = ""

    def encode(self) -> str:
        d = asdict(self)
        payload = encode(d)
        if len(payload) > _MAX_SCENE_BYTES:
            raise ValueError(
                f"Scene payload {len(payload)} B exceeds {_MAX_SCENE_BYTES} B limit"
            )
        return payload


@dataclass
class PlaceObject:
    """Client -> server: put a free-joint object on a named grid cell.

    `cell=None` stows the object back at the pose it was compiled at.  Optional
    `reshape` sets size/colour/mass on the live model first, so one slot can
    stand in for different objects across a run without a recompile.

    Applied on the sim thread, never here — see server._sim_thread.  Writing
    qpos or geom_size from the websocket task would race a step in progress,
    the same reason zoom_command defers to the render thread.
    """
    type: str = field(default="place_object", init=False)
    object_id: str = ""
    cell: Optional[str] = None
    yaw_deg: float = 0.0
    allow_unreachable: bool = False
    allow_occupied: bool = False
    reshape: Optional[Dict[str, Any]] = None
    request_id: str = ""

    def encode(self) -> str:
        return encode(asdict(self))


@dataclass
class PlaceAck:
    """Server -> client: what the placement actually did, and when.

    `sim_step` is the point of it: a client that knows the step an object
    landed on can align the next camera frame with a placement whose position
    it already knows, which is what turns this into a perception check rather
    than a demo.
    """
    type: str = field(default="place_ack", init=False)
    request_id: str = ""
    accepted: bool = False
    placement: Optional[Dict[str, Any]] = None
    sim_step: int = 0
    error: str = ""

    def encode(self) -> str:
        return encode(asdict(self))


@dataclass
class AcquireControl:
    """Client -> server: take the execution lease (R12-810, issue #51).

    WHY THE SERVER HAS TO ARBITRATE
    -------------------------------
    While a task is driving the arm, a `place_object` from anywhere teleports
    an object mid-grasp and a `reset` restarts the world underneath it.  The
    browser panel talks to this server on its own socket, so disabling a button
    in one page cannot prevent either — the refusal has to live where every
    client's message actually arrives.

    `motion_client_id` names the ONE client allowed to send joint_command while
    the lease is held.  It is usually not the acquirer: the panel's coordinator
    holds the lease but motion reaches the simulator through the Docker core's
    SDK bridge, which is a different connection.  Naming the mover rather than
    assuming it is the acquirer is what makes that arrangement expressible.

    `ttl_s` bounds the damage from a holder that wedges or vanishes without a
    clean disconnect: an expired lease is released and the simulator is usable
    again without restarting it.
    """
    type: str = field(default="acquire_control", init=False)
    client_id: str = ""
    motion_client_id: str = ""
    reason: str = ""
    ttl_s: float = 120.0
    request_id: str = ""

    def encode(self) -> str:
        return encode(asdict(self))


@dataclass
class ReleaseControl:
    type: str = field(default="release_control", init=False)
    request_id: str = ""

    def encode(self) -> str:
        return encode(asdict(self))


@dataclass
class ControlAck:
    """Server -> client: whether the lease is yours, and who holds it if not."""
    type: str = field(default="control_ack", init=False)
    request_id: str = ""
    granted: bool = False
    held: bool = False              # is a lease held at all, by anyone
    holder: str = ""                # client_id of the holder
    motion_client_id: str = ""
    expires_in_s: float = 0.0
    error: str = ""

    def encode(self) -> str:
        return encode(asdict(self))


@dataclass
class Reset:
    type: str = field(default="reset", init=False)
    seed: Optional[int] = None
    request_id: str = ""

    def encode(self) -> str:
        return encode(asdict(self))


@dataclass
class Pause:
    type: str = field(default="pause", init=False)
    paused: bool = True

    def encode(self) -> str:
        return encode(asdict(self))


@dataclass
class ZoomCommand:
    """Set the motorised zoom level on one or both cameras (R12-605).

    level is an SDK ZoomLevelPossibilities name: in / out / inter / zero.
    camera is "left_camera", "right_camera", or "" for both.  The physical
    lens moves both eyes independently, but a stereo pair at mismatched zoom
    has no usable disparity, so "" is the normal case.
    """
    type: str = field(default="zoom_command", init=False)
    level: str = "inter"
    camera: str = ""

    def encode(self) -> str:
        return encode(asdict(self))


# Limits for capture_stereo (#215).  Validated on the server and by the client
# before it sends, so a bad request is an error reply, never a stalled render.
MAX_CAPTURE_POINTS = 16
MAX_CAPTURE_OWN_BODIES = 16
MAX_CAPTURE_NAME_LEN = 64
MAX_CAPTURE_WINDOW_M = 0.5
MAX_CAPTURE_DEPTH_TOL_M = 1.0
#: Captures one connection may have waiting for the next camera tick.  A third
#: is refused with an error reply rather than queued.
MAX_PENDING_CAPTURES_PER_CONNECTION = 2


#: Grading modes of capture_stereo.  "tip" (the default; #215) grades a few
#: points as the hand's tip, with an own-body exemption.  "swept" (#213) grades
#: many points by line of sight, with NO own-body exemption: the arm itself in
#: front of a point hides it (`swept_grading.grade_swept_points`).
GRADING_TIP = "tip"
GRADING_SWEPT = "swept"
GRADINGS = (GRADING_TIP, GRADING_SWEPT)
#: Most points a swept capture grades.  A look's swept points are a few hundred
#: to a couple of thousand; bounded, with the reply a few ints per point.
MAX_SWEPT_POINTS = 2048


@dataclass
class CaptureStereo:
    """Client -> server: one stereo pair from ONE sim step, with the given
    world points graded against the simulator's own depth and segmentation.

    READ-ONLY.  It moves nothing, edits nothing and never advances the
    simulation; it is served on the render thread at its next camera tick, from
    the same data copy as that tick's frames.  The depth and segmentation
    buffers it renders are NOT sent; the server grades with them instead, and
    the reply says so (``input_source: "sim_truth"``).  Truth like this may
    grade a result and must never feed planning or aiming.

    ``points``: [{"name": str, "xyz": [x, y, z]}], world metres, at most
    MAX_CAPTURE_POINTS.  ``own_bodies``: MJCF body names; a pixel counts as
    "the hand" when its segmentation body is in the subtree of one of them.
    ``window_m``: the grading window radius in METRES at the point's depth (the
    server converts it to pixels per point and eye).  ``depth_tol_m``: how far
    BEHIND the point a hand surface may be and still count (one-sided).
    """
    type: str = field(default="capture_stereo", init=False)
    request_id: str = ""
    points: List[Dict[str, Any]] = field(default_factory=list)
    own_bodies: List[str] = field(default_factory=list)
    window_m: float = 0.015
    depth_tol_m: float = 0.04
    #: "tip" (default) or "swept" (see GRADINGS).  A request that omits it is a
    #: tip capture, exactly as before.
    grading: str = GRADING_TIP

    def encode(self) -> str:
        return encode(asdict(self))


def validate_capture_stereo(msg: Mapping[str, Any]) -> None:
    """Raise ValueError if a decoded capture_stereo is structurally invalid.

    Sizes, finite numbers and types only; whether the body names exist is the
    server's to check against its model.
    """
    import math

    grading = msg.get("grading", GRADING_TIP)
    if grading not in GRADINGS:
        raise ValueError(f"capture_stereo.grading must be one of {GRADINGS}, "
                         f"not {grading!r}")
    swept = grading == GRADING_SWEPT
    limit = MAX_SWEPT_POINTS if swept else MAX_CAPTURE_POINTS
    pts = msg.get("points")
    if not isinstance(pts, list) or not pts:
        raise ValueError("capture_stereo.points must be a non-empty list")
    if len(pts) > limit:
        raise ValueError(
            f"capture_stereo.points has {len(pts)} entries; the most allowed "
            f"is {limit}")
    seen = set()
    for i, p in enumerate(pts):
        if not isinstance(p, dict):
            raise ValueError(f"capture_stereo.points[{i}] must be an object")
        name = p.get("name")
        if (not isinstance(name, str) or not name
                or len(name) > MAX_CAPTURE_NAME_LEN):
            raise ValueError(f"capture_stereo.points[{i}].name must be a "
                             f"non-empty string of at most "
                             f"{MAX_CAPTURE_NAME_LEN} characters")
        if name in seen:
            raise ValueError(f"capture_stereo.points[{i}].name {name!r} is "
                             "used twice")
        seen.add(name)
        xyz = p.get("xyz")
        if (not isinstance(xyz, (list, tuple)) or len(xyz) != 3
                or not all(isinstance(v, (int, float))
                           and not isinstance(v, bool) and math.isfinite(v)
                           for v in xyz)):
            raise ValueError(f"capture_stereo.points[{i}].xyz must be three "
                             "finite numbers (world metres)")
    if swept:
        # No own-body exemption: the arm in front of a point hides it.  The
        # window is a tip-grading notion; only the depth tolerance applies.
        tol = msg.get("depth_tol_m")
        if (not isinstance(tol, (int, float)) or isinstance(tol, bool)
                or not math.isfinite(tol)
                or not 0.0 <= tol <= MAX_CAPTURE_DEPTH_TOL_M):
            raise ValueError(f"capture_stereo.depth_tol_m must be a finite "
                             f"number 0..{MAX_CAPTURE_DEPTH_TOL_M}")
        return
    own = msg.get("own_bodies")
    if (not isinstance(own, list) or not own
            or len(own) > MAX_CAPTURE_OWN_BODIES
            or not all(isinstance(n, str) and n
                       and len(n) <= MAX_CAPTURE_NAME_LEN for n in own)):
        raise ValueError(
            f"capture_stereo.own_bodies must be 1..{MAX_CAPTURE_OWN_BODIES} "
            "body names")
    w = msg.get("window_m")
    if (not isinstance(w, (int, float)) or isinstance(w, bool)
            or not math.isfinite(w) or not 0.0 < w <= MAX_CAPTURE_WINDOW_M):
        raise ValueError(f"capture_stereo.window_m must be a finite number "
                         f"above 0 and at most {MAX_CAPTURE_WINDOW_M} (metres)")
    tol = msg.get("depth_tol_m")
    if (not isinstance(tol, (int, float)) or isinstance(tol, bool)
            or not math.isfinite(tol) or not 0.0 <= tol <= MAX_CAPTURE_DEPTH_TOL_M):
        raise ValueError(f"capture_stereo.depth_tol_m must be a finite number "
                         f"0..{MAX_CAPTURE_DEPTH_TOL_M}")


@dataclass
class Heartbeat:
    type: str = field(default="heartbeat", init=False)
    sent_ns: int = field(default_factory=_now_ns)

    def encode(self) -> str:
        return encode(asdict(self))


@dataclass
class HeartbeatAck:
    type: str = field(default="heartbeat_ack", init=False)
    echo_ns: int = 0   # echoes sent_ns from the peer's heartbeat

    def encode(self) -> str:
        return encode(asdict(self))


@dataclass
class Disconnect:
    type: str = field(default="disconnect", init=False)
    reason: str = ""

    def encode(self) -> str:
        return encode(asdict(self))


# ---------------------------------------------------------------------------
# Server → Client messages
# ---------------------------------------------------------------------------

@dataclass
class HelloAck:
    type: str = field(default="hello_ack", init=False)
    protocol_version: int = PROTOCOL_VERSION
    server_version: str = "0.1.0"
    sim_fps: float = 500.0
    camera_fps: float = 15.0
    num_joints: int = 21
    camera_names: List[str] = field(default_factory=lambda: ["left_camera", "right_camera"])
    capabilities: Dict[str, Any] = field(default_factory=dict)

    def encode(self) -> str:
        return encode(asdict(self))


@dataclass
class JointSample:
    position_rad: float
    velocity_rad_s: float = 0.0
    effort: float = 0.0


@dataclass
class ObjectPose:
    object_id: str
    pos_xyz: Tuple[float, float, float] = (0.0, 0.0, 0.0)
    quat_wxyz: Tuple[float, float, float, float] = (1.0, 0.0, 0.0, 0.0)


@dataclass
class State:
    """Authoritative simulation snapshot pushed to clients."""
    type: str = field(default="state", init=False)
    seq: int = 0
    sim_step: int = 0
    sim_time_s: float = 0.0
    wall_time_ns: int = field(default_factory=_now_ns)
    cmd_seq: int = 0         # last applied joint_command seq
    scene_revision: str = ""
    paused: bool = False
    # joints: list parallel to JOINT_TABLE order (21 entries)
    joints: List[Dict[str, Any]] = field(default_factory=list)
    objects: List[Dict[str, Any]] = field(default_factory=list)
    # R12-502: per-gripper grasp/force state and SDK force-sensor readings.
    grippers: List[Dict[str, Any]] = field(default_factory=list)
    force_sensors: List[Dict[str, Any]] = field(default_factory=list)
    # R12-504: interactive control on/off states ({id, type, on, value}).
    interactive: List[Dict[str, Any]] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)
    # E1 readiness (assignment 2026-09-14, work item 4): arm-link/object
    # contact pairs accumulated since the last state push -- see
    # native_mujoco/contact_accumulator.py for the shape of each dict and
    # what "steps" measures. Empty and only ever populated when the server
    # is started with --record (native_mujoco/server.py's `SimState`);
    # defaults to [] so PROTOCOL_VERSION stays 1 and a state from a server
    # without this field decodes exactly as it always has.
    contacts: List[Dict[str, Any]] = field(default_factory=list)

    def encode(self) -> str:
        return encode(asdict(self))


@dataclass
class CameraFrame:
    """One rendered camera frame.

    jpeg_b64 is always present (base64-encoded JPEG).
    depth_b64 and seg_b64 are empty strings when not enabled (R12-601).
    """
    type: str = field(default="camera_frame", init=False)
    camera: str = ""
    seq: int = 0
    sim_step: int = 0
    sim_time_s: float = 0.0
    wall_time_ns: int = field(default_factory=_now_ns)
    scene_revision: str = ""
    width: int = 640
    height: int = 480
    jpeg_b64: str = ""   # base64(JPEG bytes)
    render_us: int = 0   # render latency in microseconds
    # R12-601: optional research products ("" = not enabled for this run)
    depth_b64: str = ""  # base64(float16 H×W raw bytes), values in metres
    seg_b64: str = ""    # base64(uint16 H×W raw bytes), values are MuJoCo body IDs

    def encode(self) -> str:
        return encode(asdict(self))


@dataclass
class SceneAck:
    type: str = field(default="scene_ack", init=False)
    request_id: str = ""
    accepted: bool = False
    scene_revision: str = ""
    warnings: List[str] = field(default_factory=list)
    error: str = ""

    def encode(self) -> str:
        return encode(asdict(self))


@dataclass
class ResetAck:
    type: str = field(default="reset_ack", init=False)
    request_id: str = ""
    sim_step: int = 0
    scene_revision: str = ""

    def encode(self) -> str:
        return encode(asdict(self))


@dataclass
class StereoCapture:
    """Server -> client (the requester only): the reply to capture_stereo.

    ``cameras`` maps "left_camera" / "right_camera" to {"jpeg_b64", "width",
    "height", "points": [...]}; both come from the same ``sim_step`` and
    ``scene_revision``.  Each graded point carries the truth projection
    (``u``, ``v``), ``in_frame``, ``depth_m``, ``hidden`` (true / false / null
    when it cannot be graded), ``visible_pixels`` and ``seg_body``.  Depth and
    segmentation buffers are not sent.  ``input_source`` is always "sim_truth".
    ``error`` is set, and ``cameras`` empty, when the request was refused.
    """
    type: str = field(default="stereo_capture", init=False)
    request_id: str = ""
    sim_step: int = 0
    sim_time_s: float = 0.0
    scene_revision: str = ""
    zoom_level: str = ""
    fov_y_deg: float = 0.0
    distortion: bool = False
    #: Depth and segmentation were rendered with every site group off, so the
    #: grading sees physical geoms only (the visible `r_tip` sphere is not one).
    sites_in_grading: bool = False
    input_source: str = "sim_truth"
    cameras: Dict[str, Any] = field(default_factory=dict)
    error: str = ""
    #: "tip" or "swept" (see GRADINGS).
    grading: str = GRADING_TIP
    #: For a swept capture: the per-point grades, in the request's order, as
    #: small integer arrays (``seen``, ``left``, ``right``, ``in_frame``), the
    #: tolerance used and the block size.  Every grade belongs to this reply's
    #: ONE ``sim_step``.  Empty for a tip capture.  Unseen is not free: a point
    #: out of frame or hidden has ``seen`` 0.
    swept: Dict[str, Any] = field(default_factory=dict)

    def encode(self) -> str:
        return encode(asdict(self))


# ---------------------------------------------------------------------------
# The runtime contact monitor (#213, design note §2.5)
# ---------------------------------------------------------------------------

#: Actions of monitor_contacts.
MONITOR_ACTIONS = ("start", "read", "stop")
#: Bounds on what one reply carries and how many connections may monitor.
MAX_MONITOR_PAIRS = 64
MAX_MONITOR_OBJECTS = 64
MAX_MONITOR_CLIENTS = 4


@dataclass
class MonitorContacts:
    """Client -> server: start, read or stop THIS connection's contact monitor.

    A runtime switch for the recovery window (design note §2.5): the monitor
    does no per-step work unless some connection has started it, and the
    default sim path (and `--record`'s own accumulator) are unchanged.  ``start``
    opens this connection's window (empty); ``read`` returns the window since
    the last ``read`` or ``start`` and opens the next; ``stop`` closes it.  A
    ``read`` without a ``start`` is an error reply, never an empty window: an
    unmonitored arm is not a quiet one.

    READ-ONLY.  It moves nothing, edits nothing and never advances the
    simulation; the reply goes to this connection only.
    """
    type: str = field(default="monitor_contacts", init=False)
    request_id: str = ""
    action: str = "read"

    def encode(self) -> str:
        return encode(asdict(self))


def validate_monitor_contacts(msg: Mapping[str, Any]) -> None:
    """Raise ValueError if a decoded monitor_contacts is structurally invalid."""
    action = msg.get("action")
    if action not in MONITOR_ACTIONS:
        raise ValueError(f"monitor_contacts.action must be one of "
                         f"{MONITOR_ACTIONS}, not {action!r}")
    rid = msg.get("request_id", "")
    if not isinstance(rid, str) or len(rid) > 64:
        raise ValueError("monitor_contacts.request_id must be a string of at "
                         "most 64 characters")


@dataclass
class ContactWindow:
    """Server -> client (the requester only): the reply to monitor_contacts.

    ``pairs``: one entry per (arm body, other body) with an active contact
    (penetration or touch, ``dist <= 0``) in the window, at most
    MAX_MONITOR_PAIRS (``dropped_pairs`` counts the rest):
    ``{body1, body2, steps, deepest_m, max_force_n, min_dist_m, last_force_n,
    last_depth_m, first_sim_step, last_sim_step}`` (``last_*``: the force sum and
    deepest penetration at the pair's last contact step, capability version 2).  ``body1`` is the robot body (``r_*``),
    ``body2`` the other (the support `table_top`/`board`, a rail, an object).
    ``steps`` is PHYSICS STEPS in which the pair was in contact;
    ``deepest_m`` the deepest penetration (>= 0); ``max_force_n`` the MAXIMUM
    over the window of the per-step normal force SUMMED over the pair's
    contacts (what the flight compares with its cap).  ``window.steps`` is how
    many physics steps the window covers.  ``pad_force_n`` is the largest right
    gripper pad force seen at the state pushes of the window; ``objects`` the
    tracked objects' positions at the latest state push.  ``age_s`` is how long
    ago the simulation last stepped (a paused or stalled sim reads old, and the
    flight stops on stale feedback).  ``input_source`` is "sim_truth": it feeds
    the flight's stop decision as the monitor (§2.5) and nothing else.
    ``ok`` false with ``error`` set for a refusal.
    """
    type: str = field(default="contact_window", init=False)
    request_id: str = ""
    action: str = ""
    ok: bool = True
    error: str = ""
    monitoring: bool = False
    sim_step: int = 0
    sim_time_s: float = 0.0
    scene_revision: str = ""
    age_s: float = 0.0
    paused: bool = False
    window: Dict[str, Any] = field(default_factory=dict)
    pairs: List[Dict[str, Any]] = field(default_factory=list)
    dropped_pairs: int = 0
    pad_force_n: float = 0.0
    objects: Dict[str, Any] = field(default_factory=dict)
    input_source: str = "sim_truth"

    def encode(self) -> str:
        return encode(asdict(self))


# ---------------------------------------------------------------------------
# The physics rollout of a recovery candidate's first legs (#248)
# ---------------------------------------------------------------------------

#: Bounds on one rollout request.
MAX_ROLLOUT_CANDIDATES = 24
MAX_ROLLOUT_LEGS = 16
MAX_ROLLOUT_SIM_S = 30.0
MAX_ROLLOUT_BUDGET_S = 30.0
MAX_ROLLOUT_LEG_S = 10.0
MAX_ROLLOUT_HOLD_S = 1.0
#: The joints a rollout may command: the right arm's eight.
ROLLOUT_JOINTS = ("r_shoulder_pitch", "r_shoulder_roll", "r_arm_yaw",
                  "r_elbow_pitch", "r_forearm_yaw", "r_wrist_pitch",
                  "r_wrist_roll", "r_gripper")


@dataclass
class Rollout:
    """Client -> server: roll out the first legs of recovery candidates in a COPY
    of the simulator's current state (#248, `rollout.py`).

    ``candidates``: ``[{"id": str, "legs": [{"pose": {sdk joint: deg}, "seconds":
    float} or {"hold": true, "seconds": float}]}]``, every candidate rolled out from the SAME snapshot.  The command
    profile (``sample_period_s``, ``command_period_s``) and the flight's re-stream
    rule (``track_tol_deg``, ``gross_joints``, ``retries``, ``settle_pass_s``)
    come with the request, so the server holds no flight constant of its own.
    ``hold_s``: the start window, with the goals unchanged.  ``max_sim_s``
    (simulated) and ``budget_s`` (wall) bound each candidate.

    READ-ONLY.  The live simulation is copied between two steps and never
    stepped, edited or reset; the reply goes to this connection only.
    """
    type: str = field(default="rollout", init=False)
    request_id: str = ""
    candidates: List[Dict[str, Any]] = field(default_factory=list)
    hold_s: float = 0.1
    sample_period_s: float = 0.01
    command_period_s: float = 0.02
    track_tol_deg: float = 6.0
    gross_joints: List[str] = field(default_factory=list)
    retries: int = 5
    settle_pass_s: float = 0.8
    max_sim_s: float = 8.0
    budget_s: float = 5.0

    def encode(self) -> str:
        return encode(asdict(self))


def _finite(v: Any) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


def _bounded(msg: Mapping[str, Any], key: str, lo: float, hi: float,
             lo_open: bool = False) -> None:
    v = msg.get(key)
    if not _finite(v) or v > hi or v < lo or (lo_open and v <= lo):
        raise ValueError(f"rollout.{key} must be a number in "
                         f"{'(' if lo_open else '['}{lo}, {hi}], not {v!r}")


def validate_rollout(msg: Mapping[str, Any]) -> None:
    """Raise ValueError if a decoded rollout is structurally invalid."""
    rid = msg.get("request_id", "")
    if not isinstance(rid, str) or len(rid) > 64:
        raise ValueError("rollout.request_id must be a string of at most 64 "
                         "characters")
    cands = msg.get("candidates")
    if not isinstance(cands, list) or not 1 <= len(cands) <= MAX_ROLLOUT_CANDIDATES:
        raise ValueError(f"rollout.candidates must be a list of 1..."
                         f"{MAX_ROLLOUT_CANDIDATES}")
    for c in cands:
        if not isinstance(c, Mapping):
            raise ValueError("a rollout candidate must be an object")
        cid = c.get("id")
        if not isinstance(cid, str) or not cid or len(cid) > 128:
            raise ValueError("a rollout candidate needs an id of 1..128 characters")
        legs = c.get("legs")
        if not isinstance(legs, list) or not 1 <= len(legs) <= MAX_ROLLOUT_LEGS:
            raise ValueError(f"rollout candidate {cid!r}: legs must be a list of "
                             f"1..{MAX_ROLLOUT_LEGS}")
        for leg in legs:
            if not isinstance(leg, Mapping):
                raise ValueError(f"rollout candidate {cid!r}: a leg must be an object")
            if "hold" in leg:
                # A HOLD leg (#248b, E4): every goal stays where it is for the leg's
                # seconds; it commands nothing.  ``{"hold": true, "seconds": s}``,
                # with no pose.  (An EMPTY pose is not a hold: it is refused.)
                if leg["hold"] is not True or "pose" in leg:
                    raise ValueError(f"rollout candidate {cid!r}: a hold leg is "
                                     f'{{"hold": true, "seconds": s}} with no pose')
            else:
                pose = leg.get("pose")
                if not isinstance(pose, Mapping) or not pose:
                    raise ValueError(f"rollout candidate {cid!r}: a leg needs a pose "
                                     f"(or is a hold leg)")
                unknown = sorted(set(pose) - set(ROLLOUT_JOINTS))
                if unknown:
                    raise ValueError(f"rollout candidate {cid!r}: a rollout commands "
                                     f"only {ROLLOUT_JOINTS}, not {unknown}")
                if not all(_finite(v) for v in pose.values()):
                    raise ValueError(f"rollout candidate {cid!r}: a pose value is "
                                     f"not finite")
            _bounded(leg, "seconds", 0.0, MAX_ROLLOUT_LEG_S, lo_open=True)
    _bounded(msg, "hold_s", 0.0, MAX_ROLLOUT_HOLD_S)
    _bounded(msg, "sample_period_s", 0.0, 0.1, lo_open=True)
    _bounded(msg, "command_period_s", 0.0, 0.1, lo_open=True)
    _bounded(msg, "track_tol_deg", 0.0, 90.0, lo_open=True)
    _bounded(msg, "settle_pass_s", 0.0, 10.0, lo_open=True)
    _bounded(msg, "max_sim_s", 0.0, MAX_ROLLOUT_SIM_S, lo_open=True)
    _bounded(msg, "budget_s", 0.0, MAX_ROLLOUT_BUDGET_S, lo_open=True)
    retries = msg.get("retries")
    if not isinstance(retries, int) or isinstance(retries, bool) or not 0 <= retries <= 10:
        raise ValueError("rollout.retries must be an integer in [0, 10]")
    gross = msg.get("gross_joints")
    if (not isinstance(gross, list) or not gross
            or not all(isinstance(g, str) and g in ROLLOUT_JOINTS for g in gross)):
        raise ValueError(f"rollout.gross_joints must be a non-empty list of "
                         f"{ROLLOUT_JOINTS}")


@dataclass
class RolloutResult:
    """Server -> client (the requester only): the reply to rollout.

    ``candidates``: one entry per candidate, in request order: ``start`` (the
    window of ``hold_s`` before the first leg) and ``legs`` (one window per leg),
    each window ``{pairs, dropped_pairs, pad_force_n, steps, objects,
    joints_deg}`` with the pairs in the contact monitor's shape (`ContactWindow`);
    ``stop`` (null, or ``{reason, leg, detail}``: ``not_converged``, ``sim_bound``,
    ``timeout``), ``complete``, ``timed_out``, ``stiffened``, ``sim_s``, ``steps``,
    ``wall_s``.  ``state_sha256`` hashes the snapshot every candidate started
    from; ``request_sha256`` that and the request.  ``input_source`` is
    "sim_truth".  ``ok`` false with ``error`` set for a refusal.
    """
    type: str = field(default="rollout_result", init=False)
    request_id: str = ""
    ok: bool = True
    error: str = ""
    sim_step: int = 0
    sim_time_s: float = 0.0
    scene_revision: str = ""
    state_sha256: str = ""
    request_sha256: str = ""
    snapshot_ms: float = 0.0
    queued_s: float = 0.0
    wall_s: float = 0.0
    candidates: List[Dict[str, Any]] = field(default_factory=list)
    input_source: str = "sim_truth"

    def encode(self) -> str:
        return encode(asdict(self))


@dataclass
class Error:
    type: str = field(default="error", init=False)
    code: str = ""
    message: str = ""

    def encode(self) -> str:
        return encode(asdict(self))


@dataclass
class Shutdown:
    type: str = field(default="shutdown", init=False)
    reason: str = ""

    def encode(self) -> str:
        return encode(asdict(self))


# ---------------------------------------------------------------------------
# Dispatch helper
# ---------------------------------------------------------------------------

_CLIENT_TYPES = {
    "hello", "joint_command", "scene_load", "place_object",
    "reset", "pause", "heartbeat", "heartbeat_ack", "disconnect",
    "zoom_command", "acquire_control", "release_control", "capture_stereo",
    "monitor_contacts", "rollout",
}
_SERVER_TYPES = {
    "hello_ack", "state", "camera_frame", "scene_ack", "place_ack",
    "reset_ack", "heartbeat", "heartbeat_ack", "error", "shutdown",
    "control_ack", "stereo_capture", "contact_window", "rollout_result",
}


def message_type(raw: str) -> str:
    """Fast path: parse only the type field."""
    msg = json.loads(raw)
    return msg.get("type", "")


def validate_joint_command(msg: Mapping[str, Any], num_joints: int = 21) -> None:
    """Raise ValueError if a decoded joint_command is structurally invalid."""
    tgt = msg.get("target_rad")
    if not isinstance(tgt, list):
        raise ValueError("joint_command.target_rad must be a list")
    if len(tgt) != num_joints:
        raise ValueError(
            f"joint_command.target_rad length {len(tgt)} != {num_joints}"
        )
    mask = msg.get("mask")
    if mask is not None:
        if not isinstance(mask, list) or len(mask) != num_joints:
            raise ValueError(
                f"joint_command.mask must be null or a bool list of length {num_joints}"
            )


def validate_image_payload(b64_str: str) -> None:
    """Raise ValueError if a base64 image payload is too large."""
    estimated = len(b64_str) * 3 // 4
    if estimated > _MAX_IMAGE_BYTES:
        raise ValueError(
            f"Camera frame payload ~{estimated // 1024} KiB exceeds "
            f"{_MAX_IMAGE_BYTES // 1024} KiB limit"
        )
