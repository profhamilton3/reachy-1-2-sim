"""The look's WORKSPACE: where unseen space is graded (design note §2.4, owner
decisions 2026-11-30).

The look grades the swept volume of a candidate.  Part of that volume lies where
the cameras can never see it: beside the robot's own torso, pedestal and shoulder,
which hide it from the eyes that sit in the head.  Those points cannot be seen
by ANY neck pose, and the offline analysis (2026-11-30) showed that no choice of
poses and no planner can make them seen.  So the look is graded only INSIDE the
workspace, and a swept point OUTSIDE it is guarded by the model check alone
(§2.2, §2.3), counted, recorded and shown on the card, and never a refusal reason.

THE WORKSPACE (Option 1), all from the scene and the compiled model at run time,
no number typed here:

  * the table_top footprint: the xy extent of `scene.table` (the object tagged
    ``tabletop``; a rotated table is taken at its bounding box, which only widens
    the region);
  * from the surface (`scene.table_surface_z`, exclusive) up to the surface plus
    `LOOK_WORKSPACE_HEIGHT_M` (inclusive);
  * LESS the keep-out columns: the xy extent of each of the robot's fixed bodies
    (`visibility.static_primitives()`: torso, pedestal, right shoulder), grown by
    `LOOK_WORKSPACE_KEEPOUT_M`, from the surface up to the workspace top.  The edge
    of a column is in the column (outside the workspace); the edge of the
    footprint and the top are inside.

THE MAST IS NOT MODELLED.  It is in neither the scene model nor the physics, so
"the rig there is fully modelled" does not hold for it (sim #245).  Nothing in the
simulator can collide with it, so this does not block the simulator work; it must
be modelled before the look is relied on for any robot transfer.

Pure numpy; Python 3.8 compatible.  No SDK, no MuJoCo, no sockets.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from reachy_ai.tasks import recovery_defaults as D
from reachy_ai.tasks.recovery import visibility as V

#: One line for the card and the record (design note §2.4, the mast gap).
MAST_CAVEAT = ("The mast is in neither the scene model nor the physics (sim #245): "
               "nothing in the simulator can collide with it, and it must be modelled "
               "before the look is relied on for any robot transfer.")

#: The reasons a point is outside, in the order they are tested.
OUT_BELOW = "at or below the table surface"
OUT_ABOVE = "above the workspace height"
OUT_FOOTPRINT = "beyond the table footprint"
OUT_KEEPOUT = "in a keep-out column"


@dataclass(frozen=True)
class KeepOut:
    """One fixed body's column: its xy rectangle, ALREADY grown by the margin."""

    name: str
    x0: float
    x1: float
    y0: float
    y1: float

    def to_dict(self) -> Dict[str, Any]:
        return {"name": self.name, "x_m": [round(self.x0, 4), round(self.x1, 4)],
                "y_m": [round(self.y0, 4), round(self.y1, 4)]}


def _quat_mat(q: Sequence[float]) -> np.ndarray:
    return V._quat_to_mat(q)                                     # noqa: SLF001


def primitive_xy_extent(prim: V.Primitive) -> Tuple[float, float, float, float]:
    """(x0, x1, y0, y1): the world xy bounding box of one fixed body."""
    a = np.asarray(prim.a, dtype=float)
    if prim.kind == "box":
        half = np.abs(np.array(prim.rot)) @ np.asarray(prim.half, dtype=float)
        return (a[0] - half[0], a[0] + half[0], a[1] - half[1], a[1] + half[1])
    if prim.kind == "cylinder":
        axis = np.array(prim.rot)[:, 2]
        hx = prim.r * math.sqrt(max(0.0, 1.0 - axis[0] ** 2)) + prim.h * abs(axis[0])
        hy = prim.r * math.sqrt(max(0.0, 1.0 - axis[1] ** 2)) + prim.h * abs(axis[1])
        return (a[0] - hx, a[0] + hx, a[1] - hy, a[1] + hy)
    b = np.asarray(prim.b if prim.b is not None else prim.a, dtype=float)
    return (min(a[0], b[0]) - prim.r, max(a[0], b[0]) + prim.r,
            min(a[1], b[1]) - prim.r, max(a[1], b[1]) + prim.r)


@dataclass(frozen=True)
class Workspace:
    """The region the look grades.  Metres, world frame."""

    x0: float
    x1: float
    y0: float
    y1: float
    #: The table surface: a point must be ABOVE it.
    floor_z: float
    #: The top: floor + `height_m`; a point must be AT OR BELOW it.
    top_z: float
    height_m: float
    keepout_m: float
    keepouts: Tuple[KeepOut, ...]
    table_id: str = ""

    def _in_footprint(self, p: np.ndarray) -> np.ndarray:
        return ((p[:, 0] >= self.x0) & (p[:, 0] <= self.x1)
                & (p[:, 1] >= self.y0) & (p[:, 1] <= self.y1))

    def _in_column(self, p: np.ndarray, k: KeepOut) -> np.ndarray:
        return ((p[:, 0] >= k.x0) & (p[:, 0] <= k.x1)
                & (p[:, 1] >= k.y0) & (p[:, 1] <= k.y1))

    def inside_mask(self, xyz: Any) -> np.ndarray:
        """True for the points INSIDE the workspace."""
        p = np.asarray(xyz, dtype=float).reshape(-1, 3)
        ok = (self._in_footprint(p) & (p[:, 2] > self.floor_z) & (p[:, 2] <= self.top_z))
        for k in self.keepouts:
            ok &= ~self._in_column(p, k)
        return ok

    def reasons(self, xyz: Any) -> List[str]:
        """Per point: ``"inside"`` or why it is outside (`OUT_BELOW`, `OUT_ABOVE`,
        `OUT_FOOTPRINT`, or `OUT_KEEPOUT` + ``": <body>"``), tested in that order."""
        p = np.asarray(xyz, dtype=float).reshape(-1, 3)
        foot = self._in_footprint(p)
        out: List[str] = []
        for i in range(len(p)):
            z = p[i, 2]
            if z <= self.floor_z:
                out.append(OUT_BELOW)
            elif z > self.top_z:
                out.append(OUT_ABOVE)
            elif not foot[i]:
                out.append(OUT_FOOTPRINT)
            else:
                why = "inside"
                for k in self.keepouts:
                    if (k.x0 <= p[i, 0] <= k.x1) and (k.y0 <= p[i, 1] <= k.y1):
                        why = "%s: %s" % (OUT_KEEPOUT, k.name)
                        break
                out.append(why)
        return out

    def to_dict(self) -> Dict[str, Any]:
        return {"footprint_x_m": [round(self.x0, 4), round(self.x1, 4)],
                "footprint_y_m": [round(self.y0, 4), round(self.y1, 4)],
                "surface_z_m": round(self.floor_z, 4), "top_z_m": round(self.top_z, 4),
                "height_m": self.height_m, "keepout_m": self.keepout_m,
                "keepouts": [k.to_dict() for k in self.keepouts],
                "table": self.table_id}

    def constants_in_force(self) -> Dict[str, float]:
        return {"LOOK_WORKSPACE_HEIGHT_M": self.height_m,
                "LOOK_WORKSPACE_KEEPOUT_M": self.keepout_m,
                "LOOK_ROBOT_SHADOW_MAX_FRACTION": D.LOOK_ROBOT_SHADOW_MAX_FRACTION}


def workspace_from_scene(scene: Any, *, height_m: Optional[float] = None,
                         keepout_m: Optional[float] = None,
                         primitives: Optional[Sequence[V.Primitive]] = None
                         ) -> Optional[Workspace]:
    """The workspace of ``scene`` (a `SceneModel`): the footprint and the surface
    from its table, the columns from the robot's fixed bodies.  ``height_m`` and
    ``keepout_m`` default to the constants of `recovery_defaults`, read when
    called.  None when the scene has no table: the look then grades every swept
    point (the strict rule), and the record says so."""
    table = getattr(scene, "table", None)
    if table is None:
        return None
    height = D.LOOK_WORKSPACE_HEIGHT_M if height_m is None else float(height_m)
    margin = D.LOOK_WORKSPACE_KEEPOUT_M if keepout_m is None else float(keepout_m)
    half = np.abs(_quat_mat(table.quat)) @ (np.asarray(table.size, dtype=float) / 2.0)
    cx, cy = float(table.center[0]), float(table.center[1])
    floor = float(scene.table_surface_z)
    prims = V.static_primitives() if primitives is None else list(primitives)
    columns = []
    for prim in prims:
        a, b, c, d = primitive_xy_extent(prim)
        columns.append(KeepOut(prim.name, a - margin, b + margin, c - margin, d + margin))
    return Workspace(cx - half[0], cx + half[0], cy - half[1], cy + half[1],
                     floor, floor + height, height, margin, tuple(columns),
                     table_id=str(table.id))


def outside_summary(xyz: Any, ws: Workspace) -> Dict[str, Any]:
    """What the card and the record show of the points OUTSIDE ``ws``: their count,
    the bounding box, the reasons with counts, and the fixed body nearest to them
    (the body whose column holds most of them, else the one whose column is
    nearest their centroid in xy).  Never a refusal reason."""
    p = np.asarray(xyz, dtype=float).reshape(-1, 3)
    out: Dict[str, Any] = {"count": int(len(p)), "bbox_m": None, "reasons": {},
                           "nearest_body": None}
    if not len(p):
        return out
    out["bbox_m"] = {"min": [round(float(v), 4) for v in p.min(axis=0)],
                     "max": [round(float(v), 4) for v in p.max(axis=0)]}
    reasons: Dict[str, int] = {}
    in_column: Dict[str, int] = {}
    for why in ws.reasons(p):
        base = why.split(":")[0]
        reasons[base] = reasons.get(base, 0) + 1
        if base == OUT_KEEPOUT:
            body = why.split(": ", 1)[1]
            in_column[body] = in_column.get(body, 0) + 1
    out["reasons"] = reasons
    out["in_columns"] = in_column
    if in_column:
        out["nearest_body"] = max(sorted(in_column), key=lambda n: in_column[n])
    elif ws.keepouts:
        cx, cy = float(p[:, 0].mean()), float(p[:, 1].mean())

        def gap(k: KeepOut) -> float:
            dx = max(k.x0 - cx, 0.0, cx - k.x1)
            dy = max(k.y0 - cy, 0.0, cy - k.y1)
            return math.hypot(dx, dy)
        out["nearest_body"] = min(ws.keepouts, key=gap).name
    return out
