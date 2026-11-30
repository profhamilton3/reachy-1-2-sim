"""A MODEL-SIDE prediction of line of sight, for the look planner (design note
§2.4 item 3, owner decision 2026-11-30).

The look has to put the cameras where the swept points can be SEEN, and the robot's
own torso and shoulder are what hide most of them (look-coverage analysis,
2026-11-30: every point no neck pose could see was hidden by the torso at some pose,
and none by the board, the table or a part).  The planner therefore predicts, for a
neck pose, which points each eye can see past:

  * the robot's own bodies: the torso box, the pedestal and the right shoulder ball
    (fixed), and the right arm's links AT ITS START POSE (`kinematics.link_capsules`,
    the elbow and wrist balls);
  * the scene model's static geometry: the table and the other colliding static
    objects, and the known parts at their live poses.

The prediction is built from the KINEMATIC AND SCENE MODEL ONLY.  It never reads a
render, a depth buffer or a segmentation: simulator truth GRADES the look (the swept
capture, `input_source: sim_truth`) and is never fed to the plan.  Its closeness to
that grade is measured offline (`docs/reviews/2026-11-29-recovery/look_coverage/`
and the offline re-run) and kept in a test.

WHAT IS LEFT OUT, and why:

  * the head box and the antennae: the eyes sit in the head, so a ray from an eye
    never passes through its own head;
  * the left arm: its geoms are in MuJoCo geom group 4, which the renderer (default
    option: groups 0 to 2) does not draw, so it hides nothing in the grade.  It IS a
    robot body for the exemption (`ROBOT_BODY_PREFIXES`), but it is not predicted as
    an occluder because the grade does not see it either.

A ray is cut `tol_m` short of its point, as the grade does: a surface within
`CONFIRM_DEPTH_TOL_M` of the point along the optical axis does not hide it.  Every
primitive is also grown by a fraction of a pixel at the point's distance, since
the grade needs the whole 3 x 3 pixel block clear (the growth, 0.4 px, is the one
that agreed best with the grade in the offline comparison: 99% of the points in both
frames agree, the few that differ are on a silhouette edge).

THE STATIC NUMBERS are the compiled model's (`native_mujoco/model/reachy_1_2.xml`,
the `torso_main`, `pedestal_geom` and `r_shoulder_ball` geoms); a host test holds
them to the MJCF (`tests/unit/test_recovery_visibility.py`).

Pure numpy; Python 3.8 compatible; no SDK, no MuJoCo, no sockets.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from reachy_ai.motion import gaze
from reachy_ai.motion import kinematics as K
from reachy_ai.tasks import recovery_defaults as D

XYZ = Tuple[float, float, float]

#: Names of the robot's own bodies, by prefix or exact name, as the server names
#: them.  The exemption of the look rule (`look.look_exemption`) is for points
#: hidden ONLY by these.
ROBOT_BODY_PREFIXES = ("r_", "l_", "head", "torso", "pedestal")

#: The compiled model's fixed robot geometry (world frame, metres).
TORSO_BOX_CENTER: XYZ = (0.206, 0.0, 1.05)
TORSO_BOX_HALF: XYZ = (0.055, 0.10, 0.16)
#: The box is pitched 0.05 rad (2.9 deg) about world y in the MJCF (`geom_xmat`).
TORSO_BOX_ROT = ((0.99875, 0.0, 0.04998), (0.0, 1.0, 0.0), (-0.04998, 0.0, 0.99875))
PEDESTAL_CENTER: XYZ = (0.206, 0.0, 0.84)
PEDESTAL_RADIUS_M = 0.05
PEDESTAL_HALF_HEIGHT_M = 0.08
R_SHOULDER_BALL_CENTER: XYZ = (0.206, -0.19, 1.15)
R_SHOULDER_BALL_RADIUS_M = 0.042
#: The right arm's joint balls, radii.
R_ELBOW_BALL_RADIUS_M = 0.032
R_WRIST_BALL_RADIUS_M = 0.028

#: How many pixels the occluders are grown by at the point's distance (see the
#: module doc; the grade's 3 x 3 block reaches a pixel past the ray).
GROW_PIXELS = 0.4

_EPS = 1e-12


@dataclass(frozen=True)
class Primitive:
    """One occluder.  ``kind``: sphere (``a`` centre, ``r``), capsule (``a``, ``b``
    the axis ends, ``r``), box (``a`` centre, ``half``, ``rot`` columns = local
    axes) or cylinder (``a`` centre, ``r``, ``h`` half height, ``rot`` column 2 =
    axis)."""

    name: str
    kind: str
    a: Tuple[float, ...]
    b: Optional[Tuple[float, ...]] = None
    r: float = 0.0
    half: Optional[Tuple[float, ...]] = None
    h: float = 0.0
    rot: Optional[Tuple[Tuple[float, ...], ...]] = None


def static_primitives() -> List[Primitive]:
    """The robot's FIXED rendered bodies."""
    return [
        Primitive("torso", "box", TORSO_BOX_CENTER, half=TORSO_BOX_HALF,
                  rot=TORSO_BOX_ROT),
        Primitive("pedestal", "cylinder", PEDESTAL_CENTER, r=PEDESTAL_RADIUS_M,
                  h=PEDESTAL_HALF_HEIGHT_M,
                  rot=((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0))),
        Primitive("r_shoulder", "sphere", R_SHOULDER_BALL_CENTER,
                  r=R_SHOULDER_BALL_RADIUS_M),
    ]


def arm_primitives(joints: Sequence[float], gripper_deg: float) -> List[Primitive]:
    """The right arm at ``joints`` (seven degrees) and ``gripper_deg``: the link
    capsules the model check uses, plus the elbow and wrist balls."""
    caps = K.link_capsules([float(v) for v in joints], "right", float(gripper_deg),
                           hand="tube")
    out: List[Primitive] = []
    for name, a, b, r in caps:
        out.append(Primitive("r_" + name, "capsule", tuple(float(v) for v in a),
                             tuple(float(v) for v in b), float(r)))
        if name == "forearm":
            out.append(Primitive("r_elbow", "sphere", tuple(float(v) for v in a),
                                 r=R_ELBOW_BALL_RADIUS_M))
            out.append(Primitive("r_wrist", "sphere", tuple(float(v) for v in b),
                                 r=R_WRIST_BALL_RADIUS_M))
    return out


def _quat_to_mat(q: Sequence[float]) -> np.ndarray:
    w, x, y, z = (float(v) for v in q)
    n = math.sqrt(w * w + x * x + y * y + z * z) or 1.0
    w, x, y, z = w / n, x / n, y / n, z / n
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def scene_primitives(scene: Any, *, skip: Sequence[str] = ()) -> List[Primitive]:
    """The scene model's colliding geometry as occluders: the table and the other
    static colliding objects, and the known parts at the poses the model holds (the
    caller applies the live poses to the model first).  Boxes and cylinders are
    kept as they are; a sphere or capsule is a sphere or capsule; a compound is its
    envelope box.  Non-colliding markings (the taped grid) are not occluders."""
    out: List[Primitive] = []
    for oid, o in sorted(scene.objects.items()):
        if oid in skip or not getattr(o, "collides", True):
            continue
        if getattr(o, "is_control", False):
            continue
        rot = tuple(tuple(float(v) for v in row) for row in _quat_to_mat(o.quat))
        c = tuple(float(v) for v in o.center)
        sx, sy, sz = (float(v) for v in o.size)
        if o.kind == "cylinder":
            out.append(Primitive(oid, "cylinder", c, r=max(sx, sy) / 2.0, h=sz / 2.0,
                                 rot=rot))
        elif o.kind == "sphere":
            out.append(Primitive(oid, "sphere", c, r=sx / 2.0))
        elif o.kind == "capsule":
            m = np.array(rot)
            axis = m[:, 2] * max(0.0, sz / 2.0 - sx / 2.0)
            out.append(Primitive(oid, "capsule", tuple(np.array(c) - axis),
                                 tuple(np.array(c) + axis), sx / 2.0))
        elif o.kind in ("box", "compound", "mesh"):
            out.append(Primitive(oid, "box", c, half=(sx / 2.0, sy / 2.0, sz / 2.0),
                                 rot=rot))
    return out


# -- the eyes ----------------------------------------------------------------

def eyes(pitch_deg: float, yaw_deg: float, cameras=None
         ) -> Tuple[List[np.ndarray], np.ndarray]:
    """Each eye's world position and the shared optical axis at neck (pitch, yaw),
    roll 0: `gaze.project`'s head frame, term for term."""
    cams = gaze.cameras_for_zoom("out") if cameras is None else cameras
    b = math.radians(gaze.BUILT_IN_PITCH_DEG + pitch_deg)
    yw = math.radians(yaw_deg)
    cy_, sy_, cb, sb = math.cos(yw), math.sin(yw), math.cos(b), math.sin(b)
    hx = np.array((cb * cy_, sy_, -sb * cy_))
    hy = np.array((-cb * sy_, cy_, sb * sy_))
    hz = np.array((sb, 0.0, cb))
    pivot = np.asarray(gaze.NECK_PIVOT_IN_WORLD, dtype=float)
    out = []
    for _name, cam_y, _fx, _fy in cams:
        out.append(pivot + gaze.CAMERA_IN_HEAD[0] * hx + cam_y * hy
                   + gaze.CAMERA_IN_HEAD[2] * hz)
    return out, hx


# -- segment tests -------------------------------------------------------------

def _seg_seg_dist2(p0: np.ndarray, d0: np.ndarray, q0: np.ndarray, d1: np.ndarray
                   ) -> np.ndarray:
    """Squared distance between segments p0 + s*d0 (s in [0,1], N of them) and the
    fixed segment q0 + t*d1 (t in [0,1])."""
    r = p0 - q0
    a = np.einsum("ij,ij->i", d0, d0)
    e = float(d1 @ d1)
    f = r @ d1
    c = np.einsum("ij,ij->i", d0, r)
    if e < _EPS:                                   # the fixed segment is a point
        s = np.where(a > _EPS, np.clip(-c / np.where(a > _EPS, a, 1.0), 0.0, 1.0), 0.0)
        diff = r + s[:, None] * d0
        return np.einsum("ij,ij->i", diff, diff)
    b = d0 @ d1
    denom = a * e - b * b
    s = np.where(denom > _EPS, np.clip((b * f - c * e) / np.where(denom > _EPS, denom, 1.0),
                                       0.0, 1.0), 0.0)
    t = (b * s + f) / e
    s = np.where(t < 0.0, np.clip(-c / np.where(a > _EPS, a, 1.0), 0.0, 1.0), s)
    s = np.where(t > 1.0, np.clip((b - c) / np.where(a > _EPS, a, 1.0), 0.0, 1.0), s)
    t = np.clip(t, 0.0, 1.0)
    diff = (r + s[:, None] * d0) - t[:, None] * d1
    return np.einsum("ij,ij->i", diff, diff)


def _hit_box(o: np.ndarray, v: np.ndarray, s_end: np.ndarray, prim: Primitive,
             grow: np.ndarray) -> np.ndarray:
    rot = np.array(prim.rot)
    c = np.array(prim.a)
    lo = (o - c) @ rot                              # eye in the box frame
    vl = v @ rot
    half = np.array(prim.half)[None, :] + grow[:, None]
    tmin = np.zeros(len(v)); tmax = s_end.copy()
    ok = np.ones(len(v), bool)
    for ax in range(3):
        vv = vl[:, ax]; oo = lo[ax]
        parallel = np.abs(vv) < 1e-12
        inv = 1.0 / np.where(parallel, 1.0, vv)
        t1 = (-half[:, ax] - oo) * inv
        t2 = (half[:, ax] - oo) * inv
        near = np.minimum(t1, t2); far = np.maximum(t1, t2)
        outside = parallel & (np.abs(oo) > half[:, ax])
        ok &= ~outside
        near = np.where(parallel, -np.inf, near); far = np.where(parallel, np.inf, far)
        tmin = np.maximum(tmin, near); tmax = np.minimum(tmax, far)
    return ok & (tmin <= tmax)


def _hit_cylinder(o: np.ndarray, v: np.ndarray, s_end: np.ndarray, prim: Primitive,
                  grow: np.ndarray) -> np.ndarray:
    rot = np.array(prim.rot)
    c = np.array(prim.a)
    lo = (o - c) @ rot
    vl = v @ rot
    r = prim.r + grow
    h = prim.h + grow
    a = vl[:, 0] ** 2 + vl[:, 1] ** 2
    b = 2.0 * (lo[0] * vl[:, 0] + lo[1] * vl[:, 1])
    cc = lo[0] ** 2 + lo[1] ** 2 - r ** 2
    # the axis-parallel case: inside the disc or not
    par = a < 1e-14
    disc = b * b - 4.0 * a * cc
    sq = np.sqrt(np.maximum(disc, 0.0))
    safe_a = np.where(par, 1.0, a)
    s1 = (-b - sq) / (2.0 * safe_a); s2 = (-b + sq) / (2.0 * safe_a)
    s1 = np.where(par, np.where(cc <= 0.0, -np.inf, np.inf), s1)
    s2 = np.where(par, np.where(cc <= 0.0, np.inf, -np.inf), s2)
    s1 = np.where((~par) & (disc < 0.0), np.inf, s1)
    s2 = np.where((~par) & (disc < 0.0), -np.inf, s2)
    # z slab
    vz = vl[:, 2]
    zpar = np.abs(vz) < 1e-12
    invz = 1.0 / np.where(zpar, 1.0, vz)
    t1 = (-h - lo[2]) * invz; t2 = (h - lo[2]) * invz
    zn = np.where(zpar, np.where(np.abs(lo[2]) <= h, -np.inf, np.inf), np.minimum(t1, t2))
    zf = np.where(zpar, np.where(np.abs(lo[2]) <= h, np.inf, -np.inf), np.maximum(t1, t2))
    tmin = np.maximum(np.maximum(s1, zn), 0.0)
    tmax = np.minimum(np.minimum(s2, zf), s_end)
    return tmin <= tmax


class VisibilityModel:
    """Predicts, for a neck pose, which swept points both eyes see past the model's
    occluders.  See the module doc for what it is built from and what it leaves out."""

    def __init__(self, primitives: Sequence[Primitive], *,
                 tol_m: Optional[float] = None, cameras=None) -> None:
        self.primitives = list(primitives)
        self.tol_m = D.CONFIRM_DEPTH_TOL_M if tol_m is None else float(tol_m)
        self.cameras = gaze.cameras_for_zoom("out") if cameras is None else cameras
        self._f = float(self.cameras[0][2])

    @classmethod
    def for_start(cls, start_joints: Sequence[float], start_gripper_deg: float,
                  scene: Any = None, **kw: Any) -> "VisibilityModel":
        prims = static_primitives() + arm_primitives(start_joints, start_gripper_deg)
        if scene is not None:
            prims += scene_primitives(scene)
        return cls(prims, **kw)

    def relevant_to(self, points: np.ndarray) -> "VisibilityModel":
        """A model keeping only the occluders that could lie on a ray between an
        eye and one of ``points``: every such segment is inside the box of the points
        and the region the eyes can reach (the neck's travel about its pivot), so an
        occluder whose bounding sphere is outside that box, grown by the pixel
        growth, cannot block anything.  Same answers, fewer primitives."""
        pts = np.asarray(points, dtype=float).reshape(-1, 3)
        pivot = np.asarray(gaze.NECK_PIVOT_IN_WORLD, dtype=float)
        reach = 0.20                                  # eye offset from the pivot, bounded
        lo = np.minimum(pts.min(axis=0), pivot - reach) - 0.03
        hi = np.maximum(pts.max(axis=0), pivot + reach) + 0.03
        keep = []
        for prim in self.primitives:
            c = np.array(prim.a)
            rad = prim.r
            if prim.kind == "capsule" and prim.b is not None:
                c = 0.5 * (c + np.array(prim.b)); rad = prim.r + 0.5 * float(np.linalg.norm(np.array(prim.b) - np.array(prim.a)))
            elif prim.kind == "box":
                rad = float(np.linalg.norm(prim.half))
            elif prim.kind == "cylinder":
                rad = float(math.hypot(prim.r, prim.h))
            if np.all(c + rad >= lo) and np.all(c - rad <= hi):
                keep.append(prim)
        return VisibilityModel(keep, tol_m=self.tol_m, cameras=self.cameras)

    def _blocked(self, eye: np.ndarray, axis: np.ndarray, pts: np.ndarray) -> np.ndarray:
        v = pts - eye[None, :]
        length = np.linalg.norm(v, axis=1)
        depth = v @ axis
        cos = np.where(length > 1e-9, depth / np.where(length > 1e-9, length, 1.0), 1.0)
        cos = np.clip(cos, 0.2, 1.0)
        s_end = np.clip(1.0 - (self.tol_m / cos) / np.where(length > 1e-9, length, 1.0), 0.0, 1.0)
        grow = GROW_PIXELS * np.maximum(depth, 0.0) / self._f
        blocked = np.zeros(len(pts), bool)
        for prim in self.primitives:
            if prim.kind in ("sphere", "capsule"):
                a = np.array(prim.a); b = np.array(prim.b if prim.b is not None else prim.a)
                d0 = v * s_end[:, None]
                dist2 = _seg_seg_dist2(np.broadcast_to(eye, v.shape), d0, a, b - a)
                blocked |= dist2 <= (prim.r + grow) ** 2
            elif prim.kind == "box":
                blocked |= _hit_box(eye, v, s_end, prim, grow)
            elif prim.kind == "cylinder":
                blocked |= _hit_cylinder(eye, v, s_end, prim, grow)
        return blocked

    def visible(self, points: np.ndarray, pitch_deg: float, yaw_deg: float
                ) -> Dict[str, np.ndarray]:
        """``{"left", "right", "both"}`` boolean arrays: the point is in that eye's
        frame (margin >= 0, `gaze.point_margins`) and not predicted hidden."""
        pts = np.asarray(points, dtype=float).reshape(-1, 3)
        positions, axis = eyes(pitch_deg, yaw_deg, self.cameras)
        out: Dict[str, np.ndarray] = {}
        for tag, cam, eye in zip(("left", "right"), self.cameras, positions):
            inframe = gaze.point_margins(pts, pitch_deg, yaw_deg, (cam,)) >= 0.0
            vis = inframe.copy()
            idx = np.nonzero(inframe)[0]
            if len(idx):
                vis[idx] = ~self._blocked(eye, axis, pts[idx])
            out[tag] = vis
        out["both"] = out["left"] & out["right"]
        return out
