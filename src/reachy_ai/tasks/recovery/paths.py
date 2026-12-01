"""A recovery path as data, and how it is sampled (design note §2.1, §2.2).

A path is a list of `PathPoint`s: the COMMANDED arm joints (SDK degrees) and the
gripper angle at each.  Between two points the arm is flown on the joint-space
straight line (the shape a `goto` flies; `kinematics.joint_path`).

THE START.  Every path starts at the MEASURED pose.  Where the arm has a last
commanded pose, the first point is that command and the PREDICTION adds
``offset = measured - commanded`` (`grasp_alignment.joint_offset`) to every
sample, as the crane's withdrawal does: the predicted start is the measured
pose, and the commanded stream continues from where the arm was last told to go.

THE HAND'S APERTURE DURING A LEG is the WIDER of its two ends (a negative angle
opens): the conservative hand, as `point_at` and the footprint guard size it.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from reachy_ai.motion import kinematics as K
from reachy_ai.motion import rig_routes as R


@dataclass(frozen=True)
class PathPoint:
    """One commanded point: seven arm joints and the gripper, degrees."""

    joints: Tuple[float, ...]
    gripper_deg: float
    name: str = ""

    def pose(self) -> Dict[str, float]:
        """The eight-joint pose dict the SDK mover takes."""
        out = {n: float(v) for n, v in zip(R.ARM7, self.joints)}
        out["r_gripper"] = float(self.gripper_deg)
        return out


def point_from_pose(pose: Dict[str, float], name: str = "") -> PathPoint:
    return PathPoint(tuple(float(pose[n]) for n in R.ARM7),
                     float(pose["r_gripper"]), name)


def point_from_joints(joints: Sequence[float], gripper_deg: float,
                      name: str = "") -> PathPoint:
    return PathPoint(tuple(float(v) for v in list(joints)[:7]),
                     float(gripper_deg), name)


def leg_aperture(a: PathPoint, b: PathPoint) -> float:
    """The gripper angle the hand is sized to over the leg a -> b: the wider
    (smaller) of the two ends."""
    return min(a.gripper_deg, b.gripper_deg)


@dataclass(frozen=True)
class Sample:
    """One sample of a path: the PREDICTED realised joints, the aperture, the
    leg it belongs to and the commanded joints."""

    index: int
    leg: int
    joints: Tuple[float, ...]          # predicted = commanded + offset
    commanded: Tuple[float, ...]
    gripper_deg: float


def _max_delta(a: Sequence[float], b: Sequence[float]) -> float:
    return max(abs(float(y) - float(x)) for x, y in zip(a, b))


def sample_path(points: Sequence[PathPoint], offset: Sequence[float],
                step_deg: float) -> List[Sample]:
    """Samples along the joint-space lines between consecutive points, no two
    consecutive samples more than ``step_deg`` apart in any joint.

    The sampling is `grasp_alignment.densify`'s (and `check_arm_path`'s): ``n =
    max(2, ceil(widest / step) + 1)`` per leg.  A leg with no arm motion (the
    hand only opens or shuts) contributes ONE sample, at its aperture, so the
    hand it changes into is judged.
    """
    off = np.asarray(list(offset)[:7], dtype=float)
    if not points:
        return []
    out: List[Sample] = []

    def add(leg: int, q: Sequence[float], grip: float) -> None:
        cmd = tuple(float(v) for v in list(q)[:7])
        out.append(Sample(len(out), leg, tuple(float(v) for v in (np.asarray(cmd) + off)),
                          cmd, float(grip)))

    first_grip = (leg_aperture(points[0], points[1]) if len(points) > 1
                  else points[0].gripper_deg)
    add(0, points[0].joints, first_grip)
    for leg, (a, b) in enumerate(zip(points, points[1:])):
        grip = leg_aperture(a, b)
        widest = _max_delta(a.joints, b.joints)
        if widest < 1e-9:
            if abs(a.gripper_deg - b.gripper_deg) > 1e-9:
                add(leg, b.joints, grip)
            continue
        n = max(2, int(math.ceil(widest / step_deg - 1e-9)) + 1)
        for q in K.joint_path(a.joints, b.joints, n)[1:]:
            add(leg, q, grip)
    return out


#: The candidate kinds that are checked retreats (§2.1): `candidates.KIND_JOINT`,
#: `KIND_LIFT` and `KIND_REVERSE` (a test holds the two lists equal).  The
#: re-seats (`reseat`, `lift_lower`) are not.
RETREAT_KINDS = ("joint", "lift_traverse", "reverse")


@dataclass
class Candidate:
    """One way for the arm to get somewhere safe, before it is checked.

    ``kind``: ``joint``, ``lift_traverse``, ``reverse`` (retreats) or
    ``reseat``.  ``strategy`` is the record's name for it (``retreat:joint``...).
    ``target`` is what the path aims at (REST_OUT, PRESENT, REST, or the
    posture of a re-seat); ``arrival_posture`` is the named posture the arm
    stands at when the path is flown (`posture_of` must say so).
    ``contact_route`` is the `contact_rules` route whose exceptions judge the
    contacts of the flight: the re-seat onto REST declares RESEAT_REST; a path
    that ends at REST ends with the contacts LOWER_TO_REST declares; the rest
    declare none.
    """

    id: str
    kind: str
    strategy: str
    target: str
    arrival_posture: str
    points: List[PathPoint]
    offset: Tuple[float, ...] = (0.0,) * 7
    contact_route: str = ""
    parameters: Dict[str, object] = field(default_factory=dict)
    #: Index in ``points`` where the remaining MEASURED legs of a REST_OUT
    #: target begin (None when the path has none).
    tail_start: Optional[int] = None

    @property
    def swept_joint_deg(self) -> float:
        """Length of the path in joint space: the sum over legs of the
        Euclidean norm of the seven-joint change, degrees."""
        total = 0.0
        for a, b in zip(self.points, self.points[1:]):
            total += float(np.linalg.norm(np.asarray(b.joints) - np.asarray(a.joints)))
        return total

    @property
    def ends_at_rest(self) -> bool:
        return self.arrival_posture == R.POSTURE_REST

    @property
    def is_retreat(self) -> bool:
        """A checked retreat (§2.1), not a re-seat: its start exemption for the
        REST support pairs is the strictly separating one (rule 4, version 2).
        A LEARNED EDGE (#214a, kind ``learned``) is judged as a retreat too,
        whatever it was learned from: the strictest start rule, no allowance."""
        return self.kind in RETREAT_KINDS or self.kind == "learned"

    def path_summary(self) -> Dict[str, object]:
        return {
            "legs": max(0, len(self.points) - 1),
            "swept_joint_deg": round(self.swept_joint_deg, 2),
            "waypoints": [p.name or "" for p in self.points],
            "start_joints": [round(v, 3) for v in self.points[0].joints],
            "end_joints": [round(v, 3) for v in self.points[-1].joints],
            "arrival_posture": self.arrival_posture,
            "contact_route": self.contact_route,
            "offset_deg": [round(float(v), 4) for v in self.offset],
        }
