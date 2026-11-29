"""Grading a stereo capture against the simulator's own depth and segmentation (#215).

Pure numpy: no MuJoCo, no sockets, so it is unit-testable on any host.  The
server renders depth and segmentation FOR ONE CAPTURE ONLY, calls `grade_point`
for each requested point and each eye, and sends the verdicts, never the
buffers.

WHAT "HIDDEN" MEANS
-------------------
The tip is a point in the OPEN JAW, not a point on a surface, so "hidden" must
mean that something other than the hand is in FRONT of it.  A pixel in the
point's window SEES the point when

  (a) its segmentation body is in the hand (the subtree of one of the requested
      own bodies), OR
  (b) its rendered depth is at least ``point_depth - depth_tol_m``: the line of
      sight reaches the point, or passes beside it to something behind.

A point in the frame is HIDDEN when NO window pixel sees it: every pixel shows a
non-hand surface nearer than the point by more than ``depth_tol_m`` (another
body, the forearm, a box).  Background behind the point, and a surface in front
of it by less than the tolerance, both let it be seen.  A point out of the
frame, or behind the camera, is not graded: ``hidden`` is None.

Per point: ``visible_pixels`` (pixels that see it, (a) or (b)), ``hand_pixels``
(a), ``clear_pixels`` (b and not a), ``seg_body`` at the centre, and
``nearest_occluder``: the most common non-hand body among window pixels nearer
than ``point_depth - depth_tol_m``, or null when there are none.

The segmentation passed in must carry BODY ids of physical geoms only (the
capture renders depth and segmentation with every site group off: a site, such
as the visible ``r_tip`` sphere, is not a surface the hand's line of sight must
get past).

THE WINDOW IS METRIC.  ``window_m`` is a radius in metres at the point's depth;
the pixel radius is ``max(1, ceil(f * window_m / depth))`` with
``f = (H/2) / tan(fovy/2)``, so a given window covers the same area at INTER and
at OUT.  The radius used is returned in each graded point as ``window_px``.

THIS IS TRUTH, AND IT ONLY GRADES.  Nothing here is fed to planning or aiming
(design note §0, rule 3).  Every reply is labelled ``input_source: sim_truth``.

CONVENTIONS
-----------
MuJoCo's camera looks down its own -Z with +X right and +Y up; ``cam_xmat``
holds the axes as columns.  Depth is the distance along the optical axis, as
`mujoco.Renderer` returns it.  Pixel (u, v) is continuous with the image centre
at (W/2, H/2), the same convention as `gaze.project`; the pixel that holds it is
(floor(u), floor(v)).  Pixels are square: f = (H/2) / tan(fovy/2).
"""

from __future__ import annotations

import math
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Set

import numpy as np

#: Why a point was not graded for "hidden".
REASON_OUT_OF_FRAME = "out of frame"
REASON_BEHIND_CAMERA = "behind the camera"


def project_point(point: Sequence[float], cam_pos: Sequence[float],
                  cam_mat: np.ndarray, fovy_deg: float,
                  width: int, height: int) -> Dict[str, Any]:
    """Truth projection of a world point through one MuJoCo camera.

    Returns ``{"u", "v", "depth_m", "in_frame"}``; ``u`` and ``v`` are None when
    the point is on or behind the camera plane.
    """
    mat = np.asarray(cam_mat, dtype=float).reshape(3, 3)
    local = mat.T @ (np.asarray(point, dtype=float) - np.asarray(cam_pos, dtype=float))
    depth = float(-local[2])
    if depth <= 1e-9:
        return {"u": None, "v": None, "depth_m": depth, "in_frame": False}
    f = (height / 2.0) / math.tan(math.radians(fovy_deg) / 2.0)
    u = width / 2.0 + f * float(local[0]) / depth
    v = height / 2.0 - f * float(local[1]) / depth
    return {"u": u, "v": v, "depth_m": depth,
            "in_frame": bool(0.0 <= u < width and 0.0 <= v < height)}


def subtree_body_ids(names: Iterable[str], name_to_id: Mapping[str, int],
                     parent_ids: Sequence[int]) -> Set[int]:
    """Body ids of the named bodies and every body below them.

    ``parent_ids[i]`` is body i's parent (``model.body_parentid``; the world is
    its own parent).  Raises KeyError naming the first unknown body.
    """
    roots = set()
    for n in names:
        if n not in name_to_id:
            raise KeyError(n)
        roots.add(int(name_to_id[n]))
    out: Set[int] = set()
    for b in range(len(parent_ids)):
        cur, hops = b, 0
        while hops <= len(parent_ids):
            if cur in roots:
                out.add(b)
                break
            nxt = int(parent_ids[cur])
            if nxt == cur:
                break
            cur, hops = nxt, hops + 1
    return out


def window_radius_px(window_m: float, depth_m: float, fovy_deg: float,
                     height: int) -> int:
    """Pixel radius covering ``window_m`` metres at ``depth_m``:
    ``max(1, ceil(f * window_m / depth))``."""
    f = (height / 2.0) / math.tan(math.radians(fovy_deg) / 2.0)
    return max(1, int(math.ceil(f * float(window_m) / max(depth_m, 1e-9) - 1e-9)))


def grade_point(depth: np.ndarray, seg: np.ndarray, point: Sequence[float],
                cam_pos: Sequence[float], cam_mat: np.ndarray, fovy_deg: float,
                own_body_ids: Set[int], window_m: float, depth_tol_m: float,
                body_names: Optional[Mapping[int, str]] = None) -> Dict[str, Any]:
    """Grade one world point in one eye.

    ``depth`` (H x W, metres along the optical axis) and ``seg`` (H x W, MuJoCo
    body ids) must be the UNDISTORTED buffers of the render the camera pose and
    ``fovy_deg`` describe.

    Returns the truth projection (``u``, ``v``), ``in_frame``, ``depth_m``,
    ``hidden`` (True / False / None), ``visible_pixels``, ``hand_pixels``,
    ``clear_pixels``, ``nearest_occluder``, ``seg_body`` (the body at (u, v)),
    ``window_px`` (the pixel radius the metric window became) and ``reason``
    when ``hidden`` is None.  See the module docstring for the rule.
    """
    h, w = depth.shape[:2]
    proj = project_point(point, cam_pos, cam_mat, fovy_deg, w, h)
    result: Dict[str, Any] = {
        "u": None if proj["u"] is None else round(proj["u"], 2),
        "v": None if proj["v"] is None else round(proj["v"], 2),
        "depth_m": round(proj["depth_m"], 4),
        "in_frame": proj["in_frame"],
        "hidden": None, "visible_pixels": None, "hand_pixels": None,
        "clear_pixels": None, "nearest_occluder": None, "seg_body": None,
        "window_px": None, "reason": None,
    }
    if proj["u"] is None:
        result["reason"] = REASON_BEHIND_CAMERA
        return result
    if not proj["in_frame"]:
        result["reason"] = REASON_OUT_OF_FRAME
        return result

    ix, iy = int(math.floor(proj["u"])), int(math.floor(proj["v"]))
    seg_id = int(seg[iy, ix])
    result["seg_body"] = (body_names.get(seg_id, str(seg_id))
                          if body_names is not None else seg_id)

    r = window_radius_px(window_m, proj["depth_m"], fovy_deg, h)
    result["window_px"] = r
    x0, x1 = max(0, ix - r), min(w, ix + r + 1)
    y0, y1 = max(0, iy - r), min(h, iy + r + 1)
    ys, xs = np.mgrid[y0:y1, x0:x1]
    in_circle = (xs - ix) ** 2 + (ys - iy) ** 2 <= r * r
    seg_w = seg[y0:y1, x0:x1]
    depth_w = depth[y0:y1, x0:x1].astype(float)
    hand = in_circle & np.isin(seg_w, list(own_body_ids))
    clear = in_circle & ~hand & (depth_w >= proj["depth_m"] - depth_tol_m)
    occluding = in_circle & ~hand & ~clear
    result["hand_pixels"] = int(np.count_nonzero(hand))
    result["clear_pixels"] = int(np.count_nonzero(clear))
    result["visible_pixels"] = result["hand_pixels"] + result["clear_pixels"]
    result["hidden"] = result["visible_pixels"] == 0
    if np.any(occluding):
        ids, counts = np.unique(seg_w[occluding], return_counts=True)
        top = int(ids[int(np.argmax(counts))])
        result["nearest_occluder"] = (body_names.get(top, str(top))
                                      if body_names is not None else top)
    return result


def grade_points(depth: np.ndarray, seg: np.ndarray,
                 points: Sequence[Mapping[str, Any]],
                 cam_pos: Sequence[float], cam_mat: np.ndarray, fovy_deg: float,
                 own_body_ids: Set[int], window_m: float, depth_tol_m: float,
                 body_names: Optional[Mapping[int, str]] = None) -> List[Dict[str, Any]]:
    """`grade_point` for each ``{"name", "xyz"}`` entry, name carried through."""
    out = []
    for p in points:
        g = grade_point(depth, seg, p["xyz"], cam_pos, cam_mat, fovy_deg,
                        own_body_ids, window_m, depth_tol_m, body_names)
        g["name"] = p["name"]
        out.append(g)
    return out


def ungraded_points(points: Sequence[Mapping[str, Any]],
                    cam_pos: Sequence[float], cam_mat: np.ndarray,
                    fovy_deg: float, width: int, height: int,
                    reason: str) -> List[Dict[str, Any]]:
    """Points with a truth projection but no verdict (``hidden`` None, with
    ``reason``), for the case the depth and segmentation buffers cannot be used
    (lens distortion is active)."""
    out = []
    for p in points:
        proj = project_point(p["xyz"], cam_pos, cam_mat, fovy_deg, width, height)
        out.append({
            "name": p["name"],
            "u": None if proj["u"] is None else round(proj["u"], 2),
            "v": None if proj["v"] is None else round(proj["v"], 2),
            "depth_m": round(proj["depth_m"], 4),
            "in_frame": proj["in_frame"],
            "hidden": None, "visible_pixels": None, "hand_pixels": None,
            "clear_pixels": None, "nearest_occluder": None, "seg_body": None,
            "window_px": None, "reason": reason})
    return out
