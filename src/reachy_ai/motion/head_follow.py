"""Head follows the arm: the pure logic (#215, design note §7).

While the arm waves or picks and places, the head tracks the gripper tip so the
cameras watch the hand.  This module holds only what can be decided without a
robot or a simulator: where to aim, how far one update may move the neck, and
whether the wave is better held than tracked.  The thread that applies it, one
goal write at a time through the motion worker's single SDK connection, is in
`web/motion_worker.py`.

AIMING IS THROUGH `gaze` ONLY.  The tip in world coordinates goes to
`gaze.neck_angles_for` and the three neck joints are commanded directly.  Never
the SDK's head IK (`head.look_at()`), which still has the old error (#222).

TRUTH NEVER AIMS.  Everything here is computed from the arm's own measured
joints through the local FK.  Nothing from the simulator's camera, depth or
segmentation reaches this module: those only GRADE the per-phase confirmation
(`input_source: sim_truth`), downstream.

The numbers (speed, rate, deadband) are the provisional defaults of
`reachy_ai.tasks.recovery_defaults` (design note §0.1); they are imported here,
not restated.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, NamedTuple, Optional, Sequence, Tuple

import numpy as np

from ..tasks import recovery_defaults as D
from . import gaze, kinematics as K
from . import rig_routes as R

XYZ = Tuple[float, float, float]

#: What a clamped aim says (design note §7).
OUT_OF_REACH = "tip outside the gaze's reach"

#: The three neck joints, and the ONLY joints the follower ever writes.
NECK_JOINTS = ("neck_roll", "neck_pitch", "neck_yaw")

#: The follow state a confirmation records.
STATE_TRACKING = "tracking"
STATE_HOLDING = "holding"
STATE_CLAMPED = "clamped"
STATE_OFF = "off"

#: The MJCF bodies that count as "the hand" when a stereo capture grades
#: whether the tip is hidden: the subtree of the right wrist-to-hand body (the
#: hand, the thumb and the finger).  Names are the MJCF's, not the SDK's.  It
#: lives on the client side: the server only resolves the names it is given.
DEFAULT_OWN_BODIES = ("r_wrist2hand",)


# -- the aim -----------------------------------------------------------------

def aim_for_tip(tip_world_xyz: XYZ) -> Tuple[float, float, bool]:
    """Neck (pitch, yaw) in degrees that aims at the tip, and whether it clamped.

    `gaze.neck_angles_for(..., clamp=False)` first, then the clamp to
    `gaze.PITCH_LIMITS` / `gaze.YAW_LIMITS` here, so the clamp is KNOWN rather
    than silent.  A clamped aim means the tip is outside the gaze's reach
    (`OUT_OF_REACH`); the gaze holds at the limit.
    """
    pitch, yaw = gaze.neck_angles_for(tuple(tip_world_xyz), clamp=False)
    cp = min(max(pitch, gaze.PITCH_LIMITS[0]), gaze.PITCH_LIMITS[1])
    cy = min(max(yaw, gaze.YAW_LIMITS[0]), gaze.YAW_LIMITS[1])
    return cp, cy, (cp != pitch or cy != yaw)


# -- the stepper -------------------------------------------------------------

class Step(NamedTuple):
    """One stepper decision.  ``reason`` is "moved", "rate" or "deadband"."""
    pitch: float
    yaw: float
    updated: bool
    reason: str


def max_step_deg(speed_deg_s: float = D.HEAD_FOLLOW_SPEED_DEG_S,
                 rate_hz: float = D.HEAD_FOLLOW_RATE_HZ) -> float:
    """The most one update may move one neck axis: speed / rate (8 deg at the
    defaults)."""
    return speed_deg_s / rate_hz


def step_aim(current: Tuple[float, float], aim: Tuple[float, float],
             dt_since_last_update_s: float, *,
             speed_deg_s: float = D.HEAD_FOLLOW_SPEED_DEG_S,
             rate_hz: float = D.HEAD_FOLLOW_RATE_HZ,
             deadband_deg: float = D.HEAD_FOLLOW_DEADBAND_DEG) -> Step:
    """The next neck command, given the current one, the aim and the time since
    the last update.

    Three rules, in this order:

    * RATE: no more than ``rate_hz`` updates a second.  An update that comes
      sooner than 1 / rate returns the current command unchanged ("rate").
    * DEADBAND: when both axes are within ``deadband_deg`` of the aim, nothing
      is sent ("deadband").  One axis outside it moves both toward their aims.
    * SPEED: each axis moves at most ``speed_deg_s / rate_hz`` per update.

    The stepper never leaves the span between the current command and the aim,
    so an aim inside the gaze limits keeps the command inside them.
    """
    cur_p, cur_y = float(current[0]), float(current[1])
    if dt_since_last_update_s < (1.0 / rate_hz) - 1e-9:
        return Step(cur_p, cur_y, False, "rate")
    dp, dy = float(aim[0]) - cur_p, float(aim[1]) - cur_y
    if abs(dp) <= deadband_deg and abs(dy) <= deadband_deg:
        return Step(cur_p, cur_y, False, "deadband")
    limit = max_step_deg(speed_deg_s, rate_hz)
    return Step(cur_p + max(-limit, min(limit, dp)),
                cur_y + max(-limit, min(limit, dy)), True, "moved")


def interpolate(start: Tuple[float, float], target: Tuple[float, float],
                fraction: float) -> Tuple[float, float]:
    """The neck goal ``fraction`` (0..1) of the way from ``start`` to
    ``target``.  The follower streams these between the 5 Hz updates so the
    neck converges on the simulator, which needs setpoints to keep arriving."""
    f = min(max(float(fraction), 0.0), 1.0)
    return (start[0] + (target[0] - start[0]) * f,
            start[1] + (target[1] - start[1]) * f)


# -- the tip from the arm's own joints ---------------------------------------

def _joint_list(pose: Dict[str, float]) -> List[float]:
    return [float(pose[n]) for n in K.R_ARM_JOINTS]


def tip_world(joints: Sequence[float]) -> XYZ:
    """The gripper tip, world metres, from the seven right-arm joints in
    degrees.  Local FK: `kinematics.tip_pose` is in the torso frame, and world
    is that plus the mount (`ARM_BASE_IN_WORLD`)."""
    t = K.tip_pose(list(joints))[:3, 3] + np.array(gaze.ARM_BASE_IN_WORLD)
    return (float(t[0]), float(t[1]), float(t[2]))


def wrist_world(joints: Sequence[float]) -> XYZ:
    """The wrist (pitch centre), world metres: a point on the gripper above the
    tip, so the gripper and not just its tip is kept in view."""
    w = K.link_frames(list(joints))[2]
    return (float(w[0]), float(w[1]), float(w[2]))


def tip_world_from_pose(pose: Dict[str, float]) -> XYZ:
    return tip_world(_joint_list(pose))


# -- the wave: hold or track -------------------------------------------------

def wave_hold_decision(poses: Optional[Sequence[Dict[str, float]]] = None,
                       cameras=None) -> Dict[str, Any]:
    """Hold one gaze for the whole wave, or track it.

    The swing is 1.8 s, faster than a 5 Hz head follows smoothly.  So: take the
    tip and the wrist (a point above it on the gripper) at both apexes
    (`rig_routes.WAVE_A`, `WAVE_B`), search the neck's travel for the one pose
    that puts all of them in BOTH frames with the largest margin, as
    `gaze.board_view_pose` does but with the OUT cameras.  A margin of at least
    zero pixels means one view holds the whole wave: hold it.  Otherwise track.

    Returns ``{"mode": "hold"|"track", "neck_pitch", "neck_yaw", "margin_px",
    "points": [...], "zoom": "out"}``.  ``neck_*`` is the searched pose in
    either case; only a "hold" is flown.
    """
    poses = list(poses) if poses is not None else [R.WAVE_A, R.WAVE_B]
    cams = cameras if cameras is not None else gaze.cameras_for_zoom("out")
    points: List[XYZ] = []
    for pose in poses:
        q = _joint_list(pose)
        points.append(tip_world(q))
        points.append(wrist_world(q))
    best = gaze.board_view_pose(points, cameras=cams)
    margin = float(best["margin_px"])
    return {"mode": "hold" if margin >= 0.0 else "track",
            "neck_pitch": float(best["neck_pitch"]),
            "neck_yaw": float(best["neck_yaw"]),
            "margin_px": margin,
            "points": [list(map(float, p)) for p in points],
            "zoom": "out"}


# -- predicted pixels for a confirmation -------------------------------------

def predicted_pixels(point: XYZ, pitch_deg: float, yaw_deg: float,
                     zoom: str = "out") -> Dict[str, Optional[List[float]]]:
    """Where the model says ``point`` lands in each eye at this neck pose, with
    the intrinsics of ``zoom`` (``gaze.project``).  ``None`` for an eye the
    point is behind."""
    out: Dict[str, Optional[List[float]]] = {}
    for cam in gaze.cameras_for_zoom(zoom):
        u, v = gaze.project(tuple(point), pitch_deg, yaw_deg, cam)
        out[cam[0]] = (None if math.isnan(u)
                       else [round(u, 2), round(v, 2)])
    return out
