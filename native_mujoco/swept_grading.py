"""Grading the swept-volume look against the simulator's depth (#213, design
note §2.4).  Pure numpy, like `capture_grading`, whose projection it reuses.

THE CONTRACT STAGE B MUST IMPLEMENT.  The look (`reachy_ai.tasks.recovery.look`)
plans neck poses and lists, per pose, the swept points predicted in both frames.
At each pose the server captures ONE stereo pair (one `sim_step`, one scene
revision, zoom OUT), renders depth and segmentation of that capture only, calls
`grade_swept_points` once per eye with the points of that pose, and sends back
`seen_in_both(left, right)`: ``[{"name", "seen", "left", "right"}, ...]``.  Never
the buffers.  The client's `look_decision` turns those into proceed / next pose /
refuse.  The reply is labelled ``input_source: sim_truth``: it GRADES, it never
feeds planning or obstacle data (design note §0, rule 3).

WHAT "SEEN" MEANS FOR A SWEPT POINT, in one eye.  LINE OF SIGHT, with NO
own-body exemption (unlike `capture_grading.grade_point`, whose tip is a point in
the open jaw): the arm hides what is behind it, and that is the point.

  * the point must be in the frame (``0 <= u < W``, ``0 <= v < H``) and in front
    of the camera (`capture_grading.project_point`: depth along the optical axis,
    pixel (floor(u), floor(v)));
  * and the rendered depth at its pixel AND at each of its 8 neighbours (the
    3 x 3 block, clipped at the image edge: "1-pixel neighbourhood") must be at
    least ``point_depth - depth_tol_m``.

So a point is SEEN when nothing nearer than the point (by more than the
tolerance) is within a pixel of its line of sight.  Background is far and lets it
be seen.  The tolerance is `recovery_defaults.CONFIRM_DEPTH_TOL_M`, passed in by
the caller (this module does not import `src/`).  ALL nine pixels, not any: a
point beside a silhouette edge is partly hidden and is graded hidden, the safe
direction.  The 3 x 3 block (not `capture_grading`'s metric window) because the
swept points are many and a pixel is the finest honest statement of a line of
sight; the choice is recorded here and in the returned ``block_px``.

A point is seen in BOTH frames only if it is seen in each eye.

CONVENTIONS are `capture_grading`'s: MuJoCo's camera looks down its own -Z,
``cam_xmat`` holds its axes as columns, depth is metres along the optical axis,
pixels are square.  The buffers are the UNDISTORTED render of the camera pose
and ``fovy_deg`` given (with lens distortion active the capture is not graded:
`capture_grading.ungraded_points`).
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Mapping, Optional, Sequence

import numpy as np

from capture_grading import (REASON_BEHIND_CAMERA, REASON_OUT_OF_FRAME,
                             project_point)

#: Half-width of the neighbourhood: 1 -> the 3 x 3 block.
BLOCK_RADIUS_PX = 1


def grade_swept_points(depth: np.ndarray, seg: Optional[np.ndarray],
                       points: Sequence[Mapping[str, Any]],
                       cam_pos: Sequence[float], cam_mat: np.ndarray,
                       fovy_deg: float, depth_tol_m: float,
                       body_names: Optional[Mapping[int, str]] = None
                       ) -> List[Dict[str, Any]]:
    """Grade each ``{"name", "xyz"}`` of ``points`` in ONE eye.

    ``depth``: H x W metres along the optical axis.  ``seg``: H x W MuJoCo body
    ids (used only to NAME the nearest occluder; may be None).  Returns one dict
    per point, in order: ``name``, ``u``, ``v``, ``depth_m``, ``in_frame``,
    ``seen`` (True / False), ``hidden`` (True when in frame and not seen, else
    False), ``nearest_occluder`` (the most common body among the block's pixels
    nearer than the point by more than the tolerance, or None), ``occluded_pixels``,
    ``block_px`` and ``reason`` (why an out-of-frame point is not seen).
    """
    h, w = depth.shape[:2]
    r = BLOCK_RADIUS_PX
    out: List[Dict[str, Any]] = []
    for p in points:
        proj = project_point(p["xyz"], cam_pos, cam_mat, fovy_deg, w, h)
        rec: Dict[str, Any] = {
            "name": p["name"],
            "u": None if proj["u"] is None else round(proj["u"], 2),
            "v": None if proj["v"] is None else round(proj["v"], 2),
            "depth_m": round(proj["depth_m"], 4),
            "in_frame": proj["in_frame"], "seen": False, "hidden": False,
            "nearest_occluder": None, "occluded_pixels": None,
            "block_px": None, "reason": None}
        if proj["u"] is None:
            rec["reason"] = REASON_BEHIND_CAMERA
        elif not proj["in_frame"]:
            rec["reason"] = REASON_OUT_OF_FRAME
        else:
            ix, iy = int(math.floor(proj["u"])), int(math.floor(proj["v"]))
            x0, x1 = max(0, ix - r), min(w, ix + r + 1)
            y0, y1 = max(0, iy - r), min(h, iy + r + 1)
            block = depth[y0:y1, x0:x1].astype(float)
            occluding = ~(block >= proj["depth_m"] - depth_tol_m)   # NaN occludes
            rec["block_px"] = int(block.size)
            rec["occluded_pixels"] = int(np.count_nonzero(occluding))
            rec["seen"] = rec["occluded_pixels"] == 0
            rec["hidden"] = not rec["seen"]
            if seg is not None and np.any(occluding):
                ids, counts = np.unique(seg[y0:y1, x0:x1][occluding],
                                        return_counts=True)
                top = int(ids[int(np.argmax(counts))])
                rec["nearest_occluder"] = (body_names.get(top, str(top))
                                           if body_names is not None else top)
        out.append(rec)
    return out


def seen_in_both(left: Sequence[Mapping[str, Any]],
                 right: Sequence[Mapping[str, Any]]) -> List[Dict[str, Any]]:
    """Combine the two eyes' grades (same points, same order, matched by name):
    ``seen`` only if seen in both.  Raises ValueError if the names differ."""
    if [g["name"] for g in left] != [g["name"] for g in right]:
        raise ValueError("the two eyes graded different points")
    return [{"name": a["name"], "seen": bool(a["seen"] and b["seen"]),
             "left": bool(a["seen"]), "right": bool(b["seen"]),
             "left_hidden": bool(a["hidden"]), "right_hidden": bool(b["hidden"]),
             "left_in_frame": bool(a["in_frame"]), "right_in_frame": bool(b["in_frame"]),
             "input_source": "sim_truth"}
            for a, b in zip(left, right)]
