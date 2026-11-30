"""The look: unseen space is not free space (design note §2.4), the pure part.

BEFORE THE CONFIRM the arm's swept volume must be SEEN, in both frames of the
OUT-zoom stereo pair and not hidden behind anything, the arm itself included.
This module plans the neck poses and decides what the graded result means; the
stage-B code flies the neck, captures the pair at one `sim_step` and grades it
on the server (`native_mujoco/swept_grading.grade_swept_points`).

  1. SWEPT POINTS.  `link_capsules` along the path at the check's spacing: each
     capsule's two end points, plus a ring of `LOOK_RING_POINTS` points at its
     radius about its axis, at its middle.  Points already INSIDE the arm's
     start pose (the capsules the arm occupies now) are left out and counted:
     that space is the arm's own, and the arm in the render would hide every one
     of them.  Space BEHIND the start arm, hidden by it, stays in and is graded
     hidden.  There is no other own-body exemption.
  2. ZOOM OUT.  `gaze.cameras_for_zoom("out")`: the OUT intrinsics, never the
     measured INTER ones.  The distortion at OUT is approximate
     (`native_mujoco/zoom.py`) and is not modelled; the record says so.
  3. NECK POSES.  A greedy cover over neck (pitch, yaw) inside `PITCH_LIMITS` /
     `YAW_LIMITS`: the pose that puts the most remaining points in both frames
     (`gaze.point_margins >= 0`), refined locally; repeat up to
     `LOOK_MAX_POSES`.  Aim only through `gaze`; never the SDK's head IK (#222).
  4. A point no pose can frame is UNSEEN already, and forces a refusal.
  5. `look_decision` turns the graded results into proceed / next pose / refuse.

TRUTH GRADES, IT NEVER FEEDS.  The grading is simulator depth and segmentation
(`input_source: sim_truth`); nothing it returns is obstacle data.

Python 3.8 compatible.  Pure numpy: no SDK, no sockets.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from reachy_ai.motion import gaze
from reachy_ai.motion import kinematics as K
from reachy_ai.tasks import recovery_defaults as D
from reachy_ai.tasks.recovery.check import LINK_STEP_DEG
from reachy_ai.tasks.recovery.paths import Candidate, sample_path

ZOOM = "out"

#: Points on the ring about each capsule's axis.  An IMPLEMENTATION CHOICE, not
#: a §0.1 tunable: eight points put one every 45 degrees round the surface.
LOOK_RING_POINTS = 8

#: Neck search grid, degrees: the coarse grid over the whole travel, then the
#: local refinement around the pose it picked.  IMPLEMENTATION CHOICES.
COARSE_STEP_DEG = 4.0
FINE_STEP_DEG = 1.0

#: Points closer than this are one point (rounded to 0.1 mm).
_DEDUPE_DECIMALS = 4

#: Slack for "inside the start pose's capsule", metres.
_INSIDE_EPS_M = 1e-6


def point_name(i: int) -> str:
    return "s%05d" % i


@dataclass
class SweptPoints:
    """The points that must be seen, as an (N, 3) array, plus what was left out."""

    xyz: np.ndarray
    excluded_in_start_volume: int
    samples: int
    step_deg: float
    ring_points: int = LOOK_RING_POINTS

    def __len__(self) -> int:
        return int(self.xyz.shape[0])

    def named(self, indices: Optional[Sequence[int]] = None) -> List[Dict[str, Any]]:
        idx = range(len(self)) if indices is None else indices
        return [{"name": point_name(int(i)),
                 "xyz": [round(float(v), 5) for v in self.xyz[int(i)]]}
                for i in idx]


def _capsule_points(p0: np.ndarray, p1: np.ndarray, r: float, ring: int
                    ) -> List[np.ndarray]:
    pts = [p0, p1]
    axis = p1 - p0
    length = float(np.linalg.norm(axis))
    if length > 1e-9:
        u = axis / length
        helper = np.array([1.0, 0.0, 0.0]) if abs(u[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
        e1 = np.cross(u, helper)
        e1 /= np.linalg.norm(e1)
        e2 = np.cross(u, e1)
        mid = 0.5 * (p0 + p1)
    else:
        e1, e2, mid = np.array([1.0, 0, 0]), np.array([0, 1.0, 0]), p0
    for k in range(ring):
        a = 2.0 * math.pi * k / ring
        pts.append(mid + r * (math.cos(a) * e1 + math.sin(a) * e2))
    return pts


def _inside_any(point: np.ndarray, caps) -> bool:
    for _name, a, b, r in caps:
        a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
        ab = b - a
        denom = float(ab @ ab)
        t = 0.0 if denom < 1e-18 else max(0.0, min(1.0, float((point - a) @ ab) / denom))
        if float(np.linalg.norm(point - (a + t * ab))) <= r + _INSIDE_EPS_M:
            return True
    return False


def swept_points(cand: Candidate, *, step_deg: float = LINK_STEP_DEG,
                 ring: int = LOOK_RING_POINTS) -> SweptPoints:
    """The points to be seen along ``cand``'s predicted path (see the module
    doc: end points and a ring per capsule, at the check's spacing)."""
    samples = sample_path(cand.points, cand.offset, step_deg)
    start_caps = K.link_capsules(samples[0].joints, "right", samples[0].gripper_deg,
                                 hand="tube")
    seen = set()
    kept: List[np.ndarray] = []
    excluded = 0
    for s in samples:
        for _name, a, b, r in K.link_capsules(s.joints, "right", s.gripper_deg,
                                               hand="tube"):
            for p in _capsule_points(np.asarray(a, dtype=float),
                                     np.asarray(b, dtype=float), float(r), ring):
                key = tuple(np.round(p, _DEDUPE_DECIMALS))
                if key in seen:
                    continue
                seen.add(key)
                if _inside_any(p, start_caps):
                    excluded += 1
                else:
                    kept.append(p)
    xyz = np.array(kept, dtype=float).reshape(-1, 3)
    return SweptPoints(xyz, excluded, len(samples), step_deg, ring)


# -- the plan ---------------------------------------------------------------

@dataclass(frozen=True)
class LookPose:
    """One neck pose of the look and the points predicted framed at it."""

    pitch_deg: float
    yaw_deg: float
    #: Every point predicted in both frames at this pose (graded at it).
    framed: Tuple[int, ...]
    #: Those not framed by an earlier pose.
    new: Tuple[int, ...]
    margin_px: float

    def neck_goals(self) -> Dict[str, float]:
        """The three neck joint goals, degrees (roll 0; aimed through `gaze`,
        never the SDK head IK)."""
        return {"neck_roll": 0.0, "neck_pitch": round(self.pitch_deg, 2),
                "neck_yaw": round(self.yaw_deg, 2)}

    def to_dict(self) -> Dict[str, Any]:
        return {"neck": self.neck_goals(), "framed": len(self.framed),
                "new": len(self.new), "margin_px": round(self.margin_px, 1)}


@dataclass
class LookPlan:
    zoom: str
    poses: List[LookPose]
    points: SweptPoints
    #: No neck pose frames these: unseen already, a refusal.
    unframeable: Tuple[int, ...]
    #: Frameable, but not by any of the (at most `LOOK_MAX_POSES`) poses.
    unplanned: Tuple[int, ...]
    max_poses: int
    cameras: str = "out (125 deg diagonal, square pixels, distortion not modelled)"

    @property
    def total(self) -> int:
        return len(self.points)

    @property
    def coverage_fraction(self) -> float:
        """Share of the points the poses are predicted to frame."""
        if self.total == 0:
            return 1.0
        covered = set()
        for p in self.poses:
            covered.update(p.framed)
        return len(covered) / float(self.total)

    @property
    def refused(self) -> bool:
        return bool(self.unframeable or self.unplanned)

    @property
    def refusal_reason(self) -> str:
        if self.unframeable:
            return ("%d of %d swept points are outside both frames at every "
                    "neck pose" % (len(self.unframeable), self.total))
        if self.unplanned:
            return ("%d of %d swept points are not framed by the %d neck poses "
                    "allowed" % (len(self.unplanned), self.total, self.max_poses))
        return ""

    def points_to_grade(self, pose_index: int) -> List[Dict[str, Any]]:
        """The ``{"name", "xyz"}`` list to grade at pose ``pose_index``."""
        return self.points.named(self.poses[pose_index].framed)

    def to_dict(self, include_points: bool = False) -> Dict[str, Any]:
        d: Dict[str, Any] = {
            "zoom": self.zoom,
            "cameras": self.cameras,
            "poses": [p.to_dict() for p in self.poses],
            "points_total": self.total,
            "points_excluded_in_start_volume": self.points.excluded_in_start_volume,
            "coverage_fraction": round(self.coverage_fraction, 4),
            "unframeable": len(self.unframeable),
            "unplanned": len(self.unplanned),
            "refused": self.refused,
            "reason": self.refusal_reason,
            "max_poses": self.max_poses,
            "ring_points": self.points.ring_points,
            "samples": self.points.samples,
            "input_source": "sim_truth",
        }
        if include_points:
            d["unframeable_points"] = self.points.named(self.unframeable)
        return d


def _grid(lo: float, hi: float, step: float) -> np.ndarray:
    g = list(np.arange(lo, hi, step)) + [hi]
    return np.array(g, dtype=float)


def plan_look(points: SweptPoints, *, max_poses: Optional[int] = None,
              zoom: str = ZOOM) -> LookPlan:
    """The greedy neck-pose cover of ``points`` (see the module doc).
    ``max_poses`` defaults to `LOOK_MAX_POSES`, read when called."""
    max_poses = D.LOOK_MAX_POSES if max_poses is None else int(max_poses)
    cams = gaze.cameras_for_zoom(zoom)
    n = len(points)
    if n == 0:
        return LookPlan(zoom, [], points, (), (), max_poses)
    xyz = points.xyz
    pitches = _grid(gaze.PITCH_LIMITS[0], gaze.PITCH_LIMITS[1], COARSE_STEP_DEG)
    yaws = _grid(gaze.YAW_LIMITS[0], gaze.YAW_LIMITS[1], COARSE_STEP_DEG)
    grid = [(float(p), float(y)) for p in pitches for y in yaws]
    cov = np.empty((len(grid), n), dtype=bool)
    for i, (p, y) in enumerate(grid):
        cov[i] = gaze.point_margins(xyz, p, y, cams) >= 0.0
    frameable = cov.any(axis=0)
    unframeable = tuple(int(i) for i in np.nonzero(~frameable)[0])

    remaining = frameable.copy()
    poses: List[LookPose] = []
    for _ in range(max_poses):
        if not remaining.any():
            break
        counts = (cov & remaining).sum(axis=1)
        best = int(np.argmax(counts))
        if counts[best] == 0:
            break
        p0, y0 = grid[best]
        # Local refinement: most remaining points, ties to the roomiest pose.
        best_key, best_pose, best_m = None, (p0, y0), None
        for p in _grid(max(gaze.PITCH_LIMITS[0], p0 - COARSE_STEP_DEG),
                       min(gaze.PITCH_LIMITS[1], p0 + COARSE_STEP_DEG), FINE_STEP_DEG):
            for y in _grid(max(gaze.YAW_LIMITS[0], y0 - COARSE_STEP_DEG),
                           min(gaze.YAW_LIMITS[1], y0 + COARSE_STEP_DEG), FINE_STEP_DEG):
                m = gaze.point_margins(xyz, float(p), float(y), cams)
                got = (m >= 0.0) & remaining
                count = int(got.sum())
                room = float(m[got].min()) if count else -math.inf
                key = (count, room)
                if best_key is None or key > best_key:
                    best_key, best_pose, best_m = key, (float(p), float(y)), m
        framed_mask = best_m >= 0.0
        new_mask = framed_mask & remaining
        if not new_mask.any():
            break
        room = float(best_m[framed_mask].min()) if framed_mask.any() else 0.0
        poses.append(LookPose(
            best_pose[0], best_pose[1],
            tuple(int(i) for i in np.nonzero(framed_mask)[0]),
            tuple(int(i) for i in np.nonzero(new_mask)[0]), room))
        remaining &= ~framed_mask
    unplanned = tuple(int(i) for i in np.nonzero(remaining)[0])
    return LookPlan(zoom, poses, points, unframeable, unplanned, max_poses)


# -- the decision -----------------------------------------------------------

PROCEED = "proceed"
NEXT_POSE = "next_pose"
REFUSE = "refuse"


@dataclass(frozen=True)
class LookDecision:
    """What the look says to do next."""

    action: str
    seen: int
    total: int
    unseen: Tuple[int, ...]
    #: Index of the next pose to fly the neck to (``next_pose`` only).
    next_pose: Optional[int]
    reason: str

    @property
    def coverage_fraction(self) -> float:
        return 1.0 if self.total == 0 else self.seen / float(self.total)

    def to_dict(self) -> Dict[str, Any]:
        return {"action": self.action, "seen": self.seen, "total": self.total,
                "coverage_fraction": round(self.coverage_fraction, 4),
                "unseen": len(self.unseen), "next_pose": self.next_pose,
                "reason": self.reason, "input_source": "sim_truth"}


def _seen_names(graded_per_pose: Sequence[Sequence[Mapping[str, Any]]]) -> set:
    seen = set()
    for pose in graded_per_pose:
        for rec in pose:
            if rec.get("seen") is True:
                seen.add(str(rec["name"]))
    return seen


def look_decision(planned: LookPlan,
                  graded_per_pose: Sequence[Sequence[Mapping[str, Any]]]
                  ) -> LookDecision:
    """Proceed, look again or refuse.

    ``graded_per_pose``: for each neck pose flown so far, in order, the graded
    points at that pose, each ``{"name", "seen"}`` (``seen`` True only when the
    point is in BOTH frames and not hidden: `swept_grading.seen_in_both`).  A
    point seen at any pose counts as seen: the arm does not move during the look.

      * a point no neck pose can frame: REFUSE, before any look;
      * every point seen: PROCEED to the confirm;
      * some unseen and poses left: NEXT_POSE;
      * some unseen and none left: REFUSE (an unseen point is not assumed free).
    """
    total = planned.total
    if planned.unframeable:
        return LookDecision(REFUSE, 0, total, planned.unframeable, None,
                            planned.refusal_reason)
    seen_names = _seen_names(graded_per_pose)
    seen_idx = {i for i in range(total) if point_name(i) in seen_names}
    unseen = tuple(i for i in range(total) if i not in seen_idx)
    if not unseen:
        return LookDecision(PROCEED, total, total, (), None,
                            "every swept point is seen in both frames and not hidden")
    flown = len(graded_per_pose)
    if flown < len(planned.poses):
        return LookDecision(NEXT_POSE, len(seen_idx), total, unseen, flown,
                            "%d of %d swept points are not yet seen" % (len(unseen), total))
    return LookDecision(REFUSE, len(seen_idx), total, unseen, None,
                        "%d of %d swept points stay unseen after %d neck pose(s)"
                        % (len(unseen), total, flown))


def look_decision_from_summary(total: int, n_poses: int, unframeable: int,
                               unplanned: int,
                               graded_per_pose: Sequence[Sequence[Mapping[str, Any]]]
                               ) -> LookDecision:
    """`look_decision` for a look plan that crossed a process boundary (#213
    stage B): only its counts travel, not the `LookPlan` (``unplanned`` is kept
    for the record; such points are never graded and so stay unseen, as in
    `look_decision`).  Same rule: a point no pose can frame refuses; every point
    seen proceeds; some unseen with a pose left asks for the next; none left
    refuses.  A point never graded is unseen, not free."""
    if unframeable:
        return LookDecision(
            REFUSE, 0, total, tuple(range(total)), None,
            "%d of %d swept points are outside both frames at every neck pose"
            % (unframeable, total))
    seen_names = _seen_names(graded_per_pose)
    seen_idx = {i for i in range(total) if point_name(i) in seen_names}
    unseen = tuple(i for i in range(total) if i not in seen_idx)
    if not unseen:
        return LookDecision(PROCEED, total, total, (), None,
                            "every swept point is seen in both frames and not hidden")
    flown = len(graded_per_pose)
    if flown < n_poses:
        return LookDecision(NEXT_POSE, len(seen_idx), total, unseen, flown,
                            "%d of %d swept points are not yet seen"
                            % (len(unseen), total))
    return LookDecision(REFUSE, len(seen_idx), total, unseen, None,
                        "%d of %d swept points stay unseen after %d neck pose(s)"
                        % (len(unseen), total, flown))
