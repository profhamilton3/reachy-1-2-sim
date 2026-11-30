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
     `YAW_LIMITS`, up to `LOOK_MAX_POSES`.  With a `visibility.VisibilityModel` (what
     `plan_recovery` passes) the cover is by PREDICTED LINE OF SIGHT: the pose that
     puts the most remaining points in both frames AND past the robot's own bodies
     and the scene's static geometry, by the kinematic and scene MODEL (never a
     render).  Each pose still lists every point framed at it (`framed`), because
     the grade needs the hiding body of the points that stay hidden; poses left over
     frame the points no pose yet frames.  Without a model the cover is by framing
     only (`gaze.point_margins >= 0`), as before.  Aim only through `gaze`; never the
     SDK's head IK (#222).  The LOS cover keeps every predicted-seen point
     `LOOK_NECK_OFFSET_DEG` inside the frame, for the neck's steady offset.
  4. A point no pose can frame is UNSEEN already, and forces a refusal.
  4a. THE WORKSPACE (owner decisions 2026-11-30, `recovery.workspace`).  The look
     grades only the points INSIDE the workspace: the table_top footprint from the
     surface up to `LOOK_WORKSPACE_HEIGHT_M`, less a keep-out column round each of
     the robot's fixed bodies.  `plan_look(..., workspace=ws)` splits the swept
     points once: the inside points are the ones planned, graded and decided on
     (every total, fraction and denominator below counts them and only them);
     the outside points are counted and summarised (`LookPlan.outside`) and are
     never graded and never a refusal reason, the model check alone guards them.
     The poses are chosen on the inside points only: an outside point that no pose
     can frame must not refuse, and the pose budget is not spent on points that
     cannot refuse (the offline analysis found the same outcomes either way).
  5. `look_decision` turns the graded results into proceed / next pose / refuse;
     `look_exemption` applies the robot-shadow bounds (owner decision 2026-11-30).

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
from reachy_ai.tasks.recovery import workspace as W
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


def partition_swept(points: SweptPoints, workspace: "W.Workspace"
                    ) -> Tuple[SweptPoints, Dict[str, Any]]:
    """Split ``points`` by ``workspace``: the INSIDE points (a new `SweptPoints`,
    in the original order, so their names ``s00000`` ... number the inside points)
    and the summary of the OUTSIDE ones (`workspace.outside_summary`, with the
    swept total).  The start-volume exclusion count is kept as it was."""
    mask = workspace.inside_mask(points.xyz)
    inside = SweptPoints(points.xyz[mask], points.excluded_in_start_volume,
                         points.samples, points.step_deg, points.ring_points)
    summary = W.outside_summary(points.xyz[~mask], workspace)
    summary["swept_total"] = len(points)
    summary["inside"] = int(mask.sum())
    return inside, summary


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
    #: Predicted SEEN at this pose by the model (line of sight cover only): in both
    #: frames with the neck-offset margin and past every modelled occluder.
    seen_pred: Tuple[int, ...] = ()
    #: Of those, not predicted seen at an earlier pose.
    seen_new: Tuple[int, ...] = ()

    def neck_goals(self) -> Dict[str, float]:
        """The three neck joint goals, degrees (roll 0; aimed through `gaze`,
        never the SDK head IK)."""
        return {"neck_roll": 0.0, "neck_pitch": round(self.pitch_deg, 2),
                "neck_yaw": round(self.yaw_deg, 2)}

    def to_dict(self) -> Dict[str, Any]:
        return {"neck": self.neck_goals(), "framed": len(self.framed),
                "new": len(self.new), "margin_px": round(self.margin_px, 1),
                "predicted_seen": len(self.seen_pred),
                "predicted_seen_new": len(self.seen_new)}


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
    #: How the poses were chosen: "line_of_sight" (modelled) or "framing".
    cover: str = "framing"
    #: Points the model predicts are hidden at every pose of the plan (they are
    #: framed, graded, and the exemption may apply to them).  Line of sight only.
    predicted_hidden: Tuple[int, ...] = ()
    #: The framing margin the LOS cover kept, pixels (the neck-offset allowance).
    neck_margin_px: float = 0.0
    #: The workspace the swept points were split by (None: every point is graded,
    #: the strict rule) and the summary of the points OUTSIDE it.  ``points`` and
    #: every count of the plan are of the INSIDE points.
    workspace: Optional["W.Workspace"] = None
    outside: Optional[Dict[str, Any]] = None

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
    def predicted_seen_fraction(self) -> float:
        """Share of the points the MODEL predicts the poses will see (line of sight
        cover; the framed share for a framing cover)."""
        if self.total == 0:
            return 1.0
        if self.cover != "line_of_sight":
            return self.coverage_fraction
        seen = set()
        for p in self.poses:
            seen.update(p.seen_pred)
        return len(seen) / float(self.total)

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

    def workspace_record(self) -> Optional[Dict[str, Any]]:
        """What the card and the record show of the workspace: the inside and the
        outside counts, the outside points' location summary (count, bounding box,
        nearest fixed body), the region, the constants in force and the mast
        caveat.  None when the plan was made without a workspace (every point is
        graded)."""
        if self.workspace is None:
            return None
        outside = dict(self.outside or {})
        return {"inside": self.total, "outside": int(outside.get("count", 0)),
                "swept_total": int(outside.get("swept_total", self.total)),
                "excluded_in_start_volume": int(self.points.excluded_in_start_volume),
                "denominator": ("sampled swept points inside the workspace, after "
                                "the start-volume exclusion"),
                "region": self.workspace.to_dict(),
                "outside_points": outside,
                "constants": self.workspace.constants_in_force(),
                "outside_rule": ("points outside the workspace are guarded by the "
                                 "model check alone and are never graded as a "
                                 "refusal reason"),
                "caveat": W.MAST_CAVEAT}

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
            "cover": self.cover,
            "predicted_hidden": len(self.predicted_hidden),
            "predicted_seen_fraction": round(self.predicted_seen_fraction, 4),
            "neck_margin_px": round(self.neck_margin_px, 2),
            "input_source": "sim_truth",
            "workspace": self.workspace_record(),
        }
        if include_points:
            d["unframeable_points"] = self.points.named(self.unframeable)
        return d


def _grid(lo: float, hi: float, step: float) -> np.ndarray:
    g = list(np.arange(lo, hi, step)) + [hi]
    return np.array(g, dtype=float)


#: The LOS cover's grids, degrees.  IMPLEMENTATION CHOICES: a 5 deg coarse grid
#: over the whole travel and a 2 deg refinement about the pose it picked (the
#: analysis of 2026-11-30 used the same).
LOS_COARSE_STEP_DEG = 5.0
LOS_FINE_STEP_DEG = 2.0
#: Most poses the lazy line-of-sight search rays per greedy pick.
LOS_EVAL_BUDGET = 150
#: How much a pose's newly FRAMED points count against its newly predicted-seen
#: ones in the greedy score (so the cover leaves fewer points no pose frames).
LOS_FRAME_WEIGHT = 0.5


def plan_look(points: SweptPoints, *, max_poses: Optional[int] = None,
              zoom: str = ZOOM, visibility: Any = None,
              neck_offset_deg: Optional[float] = None,
              workspace: Optional["W.Workspace"] = None) -> LookPlan:
    """The greedy neck-pose cover of ``points`` (see the module doc).
    ``max_poses`` defaults to `LOOK_MAX_POSES`, read when called.  With a
    ``visibility`` model (`visibility.VisibilityModel`) the cover is by predicted
    line of sight and keeps ``neck_offset_deg`` (default `LOOK_NECK_OFFSET_DEG`)
    inside the frame; without one it is the framing cover.  With a ``workspace``
    the points are split first (`partition_swept`) and the plan is of the INSIDE
    points; the outside ones are summarised in the plan and never planned or
    graded."""
    if workspace is None:
        return _plan_look_points(points, max_poses, zoom, visibility, neck_offset_deg)
    inside, outside = partition_swept(points, workspace)
    plan = _plan_look_points(inside, max_poses, zoom, visibility, neck_offset_deg)
    plan.workspace = workspace
    plan.outside = outside
    return plan


def _plan_look_points(points: SweptPoints, max_poses: Optional[int], zoom: str,
                      visibility: Any, neck_offset_deg: Optional[float]) -> LookPlan:
    max_poses = D.LOOK_MAX_POSES if max_poses is None else int(max_poses)
    cams = gaze.cameras_for_zoom(zoom)
    n = len(points)
    if n == 0:
        return LookPlan(zoom, [], points, (), (), max_poses)
    if visibility is not None:
        return _plan_look_los(points, max_poses, zoom, cams, visibility,
                              D.LOOK_NECK_OFFSET_DEG if neck_offset_deg is None
                              else float(neck_offset_deg))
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


def _plan_look_los(points: SweptPoints, max_poses: int, zoom: str, cams, vis,
                   neck_offset_deg: float) -> LookPlan:
    """The line-of-sight cover (see `plan_look`)."""
    xyz = points.xyz
    n = len(points)
    f = float(cams[0][2])
    margin_px = f * math.tan(math.radians(neck_offset_deg))
    pitches = _grid(gaze.PITCH_LIMITS[0], gaze.PITCH_LIMITS[1], LOS_COARSE_STEP_DEG)
    yaws = _grid(gaze.YAW_LIMITS[0], gaze.YAW_LIMITS[1], LOS_COARSE_STEP_DEG)
    grid = [(float(p), float(y)) for p in pitches for y in yaws]

    # Framing at every grid pose (cheap, vectorised): which points could ever be
    # framed, and which are framed with the neck-offset margin.
    margins = np.empty((len(grid), n), dtype=np.float32)
    for i, (p, y) in enumerate(grid):
        margins[i] = gaze.point_margins(xyz, p, y, cams)
    framed_any = (margins >= 0.0).any(axis=0)
    unframeable = tuple(int(i) for i in np.nonzero(~framed_any)[0])

    cache: Dict[Tuple[float, float], np.ndarray] = {}
    if hasattr(vis, "relevant_to"):
        vis = vis.relevant_to(xyz)

    def seen_at(p: float, y: float) -> np.ndarray:
        """Predicted seen (both eyes, with the offset margin) at (p, y)."""
        key = (round(p, 3), round(y, 3))
        got = cache.get(key)
        if got is None:
            m = gaze.point_margins(xyz, p, y, cams)
            ok = m >= margin_px
            got = np.zeros(n, dtype=bool)
            idx = np.nonzero(ok)[0]
            if len(idx):
                got[idx] = vis.visible(xyz[idx], p, y)["both"]
            cache[key] = got
        return got

    # Framed with the neck-offset margin at each coarse pose: an UPPER BOUND on what
    # the pose can see, so the greedy can evaluate line of sight lazily (a pose is
    # only rayed when its bound could still win).
    ok_grid = margins >= margin_px
    framed_any_m = ok_grid.any(axis=0)

    poses: List[LookPose] = []
    seen_so_far = np.zeros(n, dtype=bool)
    framed_so_far = np.zeros(n, dtype=bool)
    framed_m_so_far = np.zeros(n, dtype=bool)

    def add_pose(p: float, y: float, seen_mask: np.ndarray) -> None:
        m = gaze.point_margins(xyz, p, y, cams)
        # the graded list is every point framed at the pose (margin >= 0): the grade
        # needs the hiding body of the ones that stay hidden.  A point inside the
        # neck-offset margin of the edge is graded too, and refuses as out of frame if
        # the neck's actual pose loses it; the CHOICE of poses (below) counts only
        # points framed with the margin.
        framed_mask = m >= 0.0
        new_mask = framed_mask & ~framed_so_far
        framed_m_so_far.__ior__(m >= margin_px)
        seen_new = seen_mask & ~seen_so_far
        room = float(m[framed_mask].min()) if framed_mask.any() else 0.0
        poses.append(LookPose(
            float(p), float(y),
            tuple(int(i) for i in np.nonzero(framed_mask)[0]),
            tuple(int(i) for i in np.nonzero(new_mask)[0]), room,
            tuple(int(i) for i in np.nonzero(seen_mask)[0]),
            tuple(int(i) for i in np.nonzero(seen_new)[0])))
        seen_so_far.__ior__(seen_mask)
        framed_so_far.__ior__(framed_mask)

    def best_of(cands, ok_rows, rem, unfr):
        """The candidate pose with the best score: the remaining points predicted
        seen there plus `LOS_FRAME_WEIGHT` times the not-yet-framed points it frames
        (so a pick does not leave points no pose frames, which the exemption could
        never grade).  Rayed lazily in order of the framed upper bound, at most
        `LOS_EVAL_BUDGET` poses per search (an IMPLEMENTATION CHOICE: it bounds the
        planning time when the points left are predicted hidden wherever framed)."""
        ub_rows = (ok_rows & rem).sum(axis=1) + LOS_FRAME_WEIGHT * (ok_rows & unfr).sum(axis=1)
        order = np.argsort(-ub_rows, kind="stable")
        best_score, best, evaluated = 0.0, None, 0
        for k in order:
            if ub_rows[k] <= best_score or evaluated >= LOS_EVAL_BUDGET:
                break
            p, y = cands[int(k)]
            evaluated += 1
            sm = seen_at(p, y)
            score = float((sm & rem).sum()) + LOS_FRAME_WEIGHT * float((ok_rows[int(k)] & unfr).sum())
            if score > best_score:
                best_score, best = score, ((p, y), sm)
        return best_score, best

    remaining = ok_grid.any(axis=0)
    for _ in range(max_poses):
        unfr = framed_any_m & ~framed_m_so_far
        if not remaining.any() and not unfr.any():
            break
        count, best = best_of(grid, ok_grid, remaining, unfr)
        if best is None:
            break                       # what is left is predicted hidden wherever framed
        (p0, y0), _sm = best
        fine = [(float(p), float(y))
                for p in _grid(max(gaze.PITCH_LIMITS[0], p0 - LOS_COARSE_STEP_DEG),
                               min(gaze.PITCH_LIMITS[1], p0 + LOS_COARSE_STEP_DEG),
                               LOS_FINE_STEP_DEG)
                for y in _grid(max(gaze.YAW_LIMITS[0], y0 - LOS_COARSE_STEP_DEG),
                               min(gaze.YAW_LIMITS[1], y0 + LOS_COARSE_STEP_DEG),
                               LOS_FINE_STEP_DEG)]
        fine_ok = np.array([gaze.point_margins(xyz, p, y, cams) >= margin_px for p, y in fine])
        count, fbest = best_of(fine, fine_ok, remaining, unfr)
        if fbest is None:
            fbest = best
        (p, y), sm = fbest
        add_pose(p, y, sm)
        remaining &= ~sm

    # Poses left over FRAME what no pose frames yet (a point predicted hidden
    # everywhere is graded where it is framed, so its hiding body is known).
    unframed = framed_any & ~framed_so_far
    while len(poses) < max_poses and unframed.any():
        cov = (margins >= margin_px) & (framed_any_m & ~framed_m_so_far)
        if not cov.any():
            cov = (margins >= 0.0) & unframed
        counts = cov.sum(axis=1)
        best = int(np.argmax(counts))
        if counts[best] == 0:
            break
        p0, y0 = grid[best]
        add_pose(p0, y0, seen_at(p0, y0))
        unframed = framed_any & ~framed_so_far

    unplanned = tuple(int(i) for i in np.nonzero(framed_any & ~framed_so_far)[0])
    hidden = tuple(int(i) for i in np.nonzero(framed_so_far & ~seen_so_far)[0])
    return LookPlan(zoom, poses, points, unframeable, unplanned, max_poses,
                    cover="line_of_sight", predicted_hidden=hidden,
                    neck_margin_px=margin_px)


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
    #: The robot-shadow exemption (owner decision 2026-11-30): the unseen points
    #: hidden SOLELY by the robot's own bodies at every pose taken.  They are still
    #: in ``unseen``; they are what a proceeding decision let through.
    exempt: Tuple[int, ...] = ()
    #: Which bound refused: "" (none), "coverage" (a point no exemption covers),
    #: "bound_a" (too many exempt points) or "bound_b" (the board read, set by the
    #: caller that evaluates it).
    refused_by: str = ""
    #: The bound a figure used: exempt points / ``total``, and its limit.
    shadow_fraction: float = 0.0
    shadow_max_fraction: Optional[float] = None
    #: Unseen points the exemption does not cover, by why: hidden by the board,
    #: the table or a part at some pose, or never framed.
    blocked_by_environment: Tuple[int, ...] = ()
    out_of_frame: Tuple[int, ...] = ()

    @property
    def coverage_fraction(self) -> float:
        return 1.0 if self.total == 0 else self.seen / float(self.total)

    def to_dict(self) -> Dict[str, Any]:
        return {"action": self.action, "seen": self.seen, "total": self.total,
                "coverage_fraction": round(self.coverage_fraction, 4),
                "unseen": len(self.unseen), "next_pose": self.next_pose,
                "reason": self.reason, "exempt": len(self.exempt),
                "shadow_fraction": round(self.shadow_fraction, 5),
                "shadow_max_fraction": self.shadow_max_fraction,
                "refused_by": self.refused_by,
                "blocked_by_environment": len(self.blocked_by_environment),
                "out_of_frame": len(self.out_of_frame),
                "input_source": "sim_truth"}


def _seen_names(graded_per_pose: Sequence[Sequence[Mapping[str, Any]]]) -> set:
    seen = set()
    for pose in graded_per_pose:
        for rec in pose:
            if rec.get("seen") is True:
                seen.add(str(rec["name"]))
    return seen


HIDER_ROBOT = "robot"
HIDER_PART = "part"
HIDER_BOARD = "board"


def hider_of(left: Optional[str], right: Optional[str]) -> Optional[str]:
    """One hiding class for a point from the two eyes' (``robot``, ``part``,
    ``board`` or None): a non-robot hider in either eye wins, as that is the one
    that keeps a point from being exempt."""
    got = [h for h in (left, right) if h]
    if not got:
        return None
    for h in (HIDER_PART, HIDER_BOARD):
        if h in got:
            return h
    return HIDER_ROBOT


def _decide(total: int, n_poses: int, unframeable: int, refusal: str,
            graded_per_pose: Sequence[Sequence[Mapping[str, Any]]],
            max_fraction: Optional[float]) -> LookDecision:
    """The look's decision (see `look_exemption` and `look_decision`).

    ``max_fraction`` None: the strict rule, every point seen.  Otherwise the
    ROBOT-SHADOW EXEMPTION (owner decision 2026-11-30): once every pose is taken, a
    point is exempt when it is unseen at every pose, hidden at one or more, and
    every hider recorded for it is a robot body.  A point hidden by the board, the
    table or a part at ANY pose, or never hidden because it is out of frame at
    every pose (or never graded), is not exempt and refuses as before.  The exempt
    count over ``total`` must be at most ``max_fraction``.
    """
    if unframeable:
        return LookDecision(REFUSE, 0, total, tuple(range(total)), None, refusal,
                            refused_by="coverage",
                            shadow_max_fraction=max_fraction)
    seen_names = _seen_names(graded_per_pose)
    seen_idx = {i for i in range(total) if point_name(i) in seen_names}
    unseen = tuple(i for i in range(total) if i not in seen_idx)
    if not unseen:
        return LookDecision(PROCEED, total, total, (), None,
                            "every swept point is seen in both frames and not hidden",
                            shadow_max_fraction=max_fraction)
    flown = len(graded_per_pose)
    if flown < n_poses:
        return LookDecision(NEXT_POSE, len(seen_idx), total, unseen, flown,
                            "%d of %d swept points are not yet seen"
                            % (len(unseen), total), shadow_max_fraction=max_fraction)
    if max_fraction is None:
        return LookDecision(REFUSE, len(seen_idx), total, unseen, None,
                            "%d of %d swept points stay unseen after %d neck pose(s)"
                            % (len(unseen), total, flown), refused_by="coverage")
    hiders: Dict[str, set] = {}
    for pose in graded_per_pose:
        for rec in pose:
            h = rec.get("hider")
            if h:
                hiders.setdefault(str(rec["name"]), set()).add(str(h))
    exempt, environment, outside = [], [], []
    for i in unseen:
        hs = hiders.get(point_name(i))
        if not hs:
            outside.append(i)
        elif hs <= {HIDER_ROBOT}:
            exempt.append(i)
        else:
            environment.append(i)
    frac = len(exempt) / float(total) if total else 0.0
    base = dict(exempt=tuple(exempt), shadow_fraction=frac,
                shadow_max_fraction=max_fraction,
                blocked_by_environment=tuple(environment),
                out_of_frame=tuple(outside))
    if environment or outside:
        why = []
        if environment:
            why.append("%d hidden by the board, the table or a part" % len(environment))
        if outside:
            why.append("%d out of frame at every pose" % len(outside))
        return LookDecision(REFUSE, len(seen_idx), total, unseen, None,
                            "%d of %d swept points stay unseen after %d neck pose(s), "
                            "and %s are not covered by the robot-shadow exemption"
                            % (len(unseen), total, flown, " and ".join(why)),
                            refused_by="coverage", **base)
    if frac > max_fraction:
        return LookDecision(REFUSE, len(seen_idx), total, unseen, None,
                            "%d of %d swept points (%.2f %%) are hidden only by the "
                            "robot's own bodies, over the %.2f %% bound"
                            % (len(exempt), total, 100 * frac, 100 * max_fraction),
                            refused_by="bound_a", **base)
    return LookDecision(PROCEED, len(seen_idx), total, unseen, None,
                        "%d of %d swept points (%.2f %%) are hidden only by the "
                        "robot's own bodies, within the %.2f %% bound"
                        % (len(exempt), total, 100 * frac, 100 * max_fraction),
                        **base)


def look_decision(planned: LookPlan,
                  graded_per_pose: Sequence[Sequence[Mapping[str, Any]]],
                  *, robot_shadow_max_fraction: Optional[float] = None
                  ) -> LookDecision:
    """Proceed, look again or refuse.

    ``graded_per_pose``: for each neck pose flown so far, in order, the graded
    points at that pose, each ``{"name", "seen"}`` (``seen`` True only when the
    point is in BOTH frames and not hidden: `swept_grading.seen_in_both`) and, for
    the exemption, ``"hider"`` (`HIDER_ROBOT`, `HIDER_PART`, `HIDER_BOARD` or None,
    `hider_of`).  A point seen at any pose counts as seen: the arm does not move
    during the look.

      * a point no neck pose can frame: REFUSE, before any look;
      * every point seen: PROCEED to the confirm;
      * some unseen and poses left: NEXT_POSE;
      * some unseen and none left: REFUSE (an unseen point is not assumed free),
        unless ``robot_shadow_max_fraction`` is given and `_decide`'s exemption
        applies (see `look_exemption`).
    """
    return _decide(planned.total, len(planned.poses), len(planned.unframeable),
                   planned.refusal_reason, graded_per_pose,
                   robot_shadow_max_fraction)


def look_decision_from_summary(total: int, n_poses: int, unframeable: int,
                               unplanned: int,
                               graded_per_pose: Sequence[Sequence[Mapping[str, Any]]],
                               *, robot_shadow_max_fraction: Optional[float] = None
                               ) -> LookDecision:
    """`look_decision` for a look plan that crossed a process boundary (#213
    stage B): only its counts travel, not the `LookPlan` (``unplanned`` is kept
    for the record; such points are never graded and so stay unseen, as in
    `look_decision`).  Same rule: a point no pose can frame refuses; every point
    seen proceeds; some unseen with a pose left asks for the next; none left
    refuses.  A point never graded is unseen, not free.  With
    ``robot_shadow_max_fraction`` the robot-shadow exemption applies (see
    `look_exemption`)."""
    refusal = ("%d of %d swept points are outside both frames at every neck pose"
               % (unframeable, total))
    return _decide(total, n_poses, unframeable, refusal, graded_per_pose,
                   robot_shadow_max_fraction)


def look_exemption(total: int, n_poses: int, unframeable: int,
                   graded_per_pose: Sequence[Sequence[Mapping[str, Any]]],
                   max_fraction: Optional[float] = None) -> LookDecision:
    """The look's decision WITH the robot-shadow exemption (owner decision
    2026-11-30; design note §2.4 item 5).  ``max_fraction`` defaults to
    `LOOK_ROBOT_SHADOW_MAX_FRACTION`, read when called.  A PROCEED with
    ``exempt`` points still needs bound (b), the board read
    (`board_bound.check_board_bound`), which the caller evaluates; ``refused_by``
    names the bound that refused."""
    mf = D.LOOK_ROBOT_SHADOW_MAX_FRACTION if max_fraction is None else float(max_fraction)
    refusal = ("%d of %d swept points are outside both frames at every neck pose"
               % (unframeable, total))
    return _decide(total, n_poses, unframeable, refusal, graded_per_pose, mf)
