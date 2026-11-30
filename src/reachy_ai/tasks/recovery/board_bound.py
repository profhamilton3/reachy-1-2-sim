"""Bound (b) of the robot-shadow exemption: the BOARD READ (owner decision
2026-11-30, design note §2.4 item 5).

A point of a candidate's swept volume that no neck pose can see past the robot's own
body (the shadow of the torso and shoulder) may be let through by the look (bound a,
`look.look_exemption`).  Where such a point lies ABOVE THE BOARD, something could be
standing there that nothing in the plan knows, so it is let through only if a FRESH
board read shows every cell under it EMPTY, or occupied by an object the scene model
knows.  A cell that is unread, uncertain or occupied by something unknown fails the
bound and the candidate refuses with a reason that names it.

WHAT THE BOARD READ IS.  The repository has the `perceived_scene.v1` CONTRACT
(`native_mujoco/perceived_scene.py`: nine cells, each cube / cylinder / empty /
unknown) but not the perception that produces it (that is P3, in the tabletop repo).
The board read the panel has today is its LIVE SCENE VIEW: `panel_scene.SceneView`
after `apply_snapshot`, the cells' occupants from the simulator's object poses, and
an object missing from the snapshot left UNKNOWN (never absent).  This module takes
either, as the same `BoardRead`:

  * `board_read_from_cells`: the panel's read, labelled ``input_source: sim_truth``
    (it is simulator truth, used as a guard and recorded, as the model check's live
    poses are);
  * `board_read_from_perceived`: a `perceived_scene.v1` document, its cells'
    ``unknown`` kept unknown.

FRESHNESS.  A read is fresh when it was taken AFTER THE LAST ARM MOTION and not
longer ago than `LOOK_BOARD_READ_MAX_AGE_S`.  "After the last arm motion" is the
executor's MOTION EPOCH: a counter the executor bumps when a job that moved the arm
ends; the read records the epoch it was taken at and is fresh only while the current
epoch equals it.  The read's ``sim_step`` and ``scene_revision`` are recorded too.

ABOVE THE BOARD.  A point is above the board when its xy lies inside the board's
footprint (the box of the nine cells' squares, grown by `LOOK_BOARD_CELL_MARGIN_M`)
and its z is above the board surface (the cells' top).  Each such point maps to the
cell(s) whose square, grown by the margin, contains it; a point in a gap wider than
the margin maps to the nearest cell, so none is left uncovered.  Every other exempt
point (off the board, or at or below the surface) is guarded by the model check
(`check_candidate`, the #55 rule over the scene model), not by this bound.

Pure: no SDK, no sockets, no clock of its own (the caller passes ``now``).
Python 3.8 compatible.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Dict, List, Mapping, Optional, Tuple

import numpy as np

from reachy_ai.tasks import recovery_defaults as D

STATE_EMPTY = "empty"
STATE_KNOWN = "known"
STATE_UNKNOWN = "unknown"
STATE_UNREAD = "unread"
#: What a covering cell may read for the bound to hold.
PASSING_STATES = (STATE_EMPTY, STATE_KNOWN)

SOURCE_SIM_TRUTH = "sim_truth"
SOURCE_PERCEIVED = "perceived"


@dataclass(frozen=True)
class CellRead:
    name: str
    x: float
    y: float
    half_extent: float
    top_z: float
    state: str
    #: The occupant of a ``known`` cell (an object id, or a kind for a perceived read).
    occupant: Optional[str] = None


@dataclass(frozen=True)
class BoardRead:
    read_id: str
    source: str
    cells: Tuple[CellRead, ...]
    live: bool = True
    sim_step: int = 0
    scene_revision: str = ""
    #: The executor's motion epoch when the read was taken.
    motion_epoch: int = 0
    #: The panel's monotonic clock when the read was taken.
    taken_at: float = 0.0

    @property
    def input_source(self) -> str:
        return self.source

    def verdicts(self) -> Dict[str, str]:
        return {c.name: c.state for c in self.cells}


def board_read_from_cells(cells: Mapping[str, Mapping[str, Any]], *, read_id: str,
                          live: bool, sim_step: int = 0, scene_revision: str = "",
                          motion_epoch: int = 0, taken_at: float = 0.0,
                          unreported_objects: int = 0) -> BoardRead:
    """The panel's board read.  ``cells``: name -> {x, y, half_extent, top_z,
    occupant}.  Not live: every cell UNREAD.  Live: an occupied cell is KNOWN, an
    empty one EMPTY, unless ``unreported_objects`` (objects the snapshot did not
    report) could be standing in it, in which case it is UNKNOWN: unknown stays
    unknown, never absent."""
    out: List[CellRead] = []
    for name in sorted(cells):
        c = cells[name]
        if not live:
            state = STATE_UNREAD
        elif c.get("occupant"):
            state = STATE_KNOWN
        elif unreported_objects > 0:
            state = STATE_UNKNOWN
        else:
            state = STATE_EMPTY
        out.append(CellRead(name, float(c["x"]), float(c["y"]), float(c["half_extent"]),
                            float(c["top_z"]), state, c.get("occupant")))
    return BoardRead(read_id, SOURCE_SIM_TRUTH, tuple(out), bool(live), int(sim_step),
                     str(scene_revision), int(motion_epoch), float(taken_at))


def board_read_from_perceived(doc: Mapping[str, Any],
                              geometry: Mapping[str, Mapping[str, Any]], *,
                              read_id: str, expected_kind: Mapping[str, str],
                              motion_epoch: int = 0, taken_at: float = 0.0
                              ) -> BoardRead:
    """A `perceived_scene.v1` document as a board read.  ``geometry``: cell name ->
    {x, y, half_extent, top_z} (the scene model's, since the document's board pose
    is in the torso frame).  A cell reading ``empty`` is EMPTY; ``cube`` or
    ``cylinder`` is KNOWN only when ``expected_kind`` (cell -> the kind of the object
    the scene model holds there) says the same kind, else UNKNOWN; ``unknown`` is
    UNKNOWN and a cell the document does not carry is UNREAD."""
    by = {c["name"]: c for c in (doc.get("cells") or [])}
    out: List[CellRead] = []
    for name in sorted(geometry):
        g = geometry[name]
        rep = by.get(name)
        occupant = None
        if rep is None:
            state = STATE_UNREAD
        elif rep.get("state") == "empty":
            state = STATE_EMPTY
        elif rep.get("state") in ("cube", "cylinder"):
            if expected_kind.get(name) == rep["state"]:
                state, occupant = STATE_KNOWN, rep["state"]
            else:
                state = STATE_UNKNOWN
        else:
            state = STATE_UNKNOWN
        out.append(CellRead(name, float(g["x"]), float(g["y"]), float(g["half_extent"]),
                            float(g["top_z"]), state, occupant))
    rig = doc.get("rig") or {}
    return BoardRead(read_id, SOURCE_PERCEIVED, tuple(out), True, 0,
                     str(rig.get("scene_revision") or ""), int(motion_epoch),
                     float(taken_at))


@dataclass
class BoardBound:
    """The outcome of bound (b), with everything the record and the card show."""

    ok: bool
    reason: str = ""
    refused_by: str = ""                       # "bound_b" when it refused
    on_board: int = 0                          # exempt points above the board
    off_board: int = 0                         # exempt points guarded by the model check
    cells_needed: Tuple[str, ...] = ()
    cell_verdicts: Dict[str, str] = field(default_factory=dict)
    failing_cells: Tuple[str, ...] = ()
    read_id: str = ""
    read_source: str = ""
    sim_step: int = 0
    scene_revision: str = ""
    fresh: bool = True
    age_s: Optional[float] = None
    motion_epoch_read: Optional[int] = None
    motion_epoch_now: Optional[int] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "ok": self.ok, "reason": self.reason, "refused_by": self.refused_by,
            "exempt_on_board": self.on_board, "exempt_off_board": self.off_board,
            "cells_needed": list(self.cells_needed),
            "cell_verdicts": dict(self.cell_verdicts),
            "failing_cells": list(self.failing_cells),
            "board_read_id": self.read_id, "board_read_source": self.read_source,
            "sim_step": self.sim_step, "scene_revision": self.scene_revision,
            "fresh": self.fresh,
            "age_s": None if self.age_s is None else round(self.age_s, 2),
            "motion_epoch_read": self.motion_epoch_read,
            "motion_epoch_now": self.motion_epoch_now,
        }


def cells_for_points(points_xyz: np.ndarray, read: BoardRead, *,
                     margin_m: Optional[float] = None
                     ) -> Tuple[List[Tuple[str, ...]], int]:
    """For each point, the cells it is above (empty tuple: not above the board), and
    the count of points not above it.  See the module doc for "above the board"."""
    margin = D.LOOK_BOARD_CELL_MARGIN_M if margin_m is None else float(margin_m)
    pts = np.asarray(points_xyz, dtype=float).reshape(-1, 3)
    if not read.cells or len(pts) == 0:
        return [tuple() for _ in range(len(pts))], len(pts)
    xs = [c.x - c.half_extent for c in read.cells] + [c.x + c.half_extent for c in read.cells]
    ys = [c.y - c.half_extent for c in read.cells] + [c.y + c.half_extent for c in read.cells]
    x0, x1, y0, y1 = min(xs) - margin, max(xs) + margin, min(ys) - margin, max(ys) + margin
    surface = max(c.top_z for c in read.cells)
    out: List[Tuple[str, ...]] = []
    off = 0
    for p in pts:
        if not (x0 <= p[0] <= x1 and y0 <= p[1] <= y1 and p[2] > surface):
            out.append(tuple())
            off += 1
            continue
        hit = [c.name for c in read.cells
               if abs(p[0] - c.x) <= c.half_extent + margin
               and abs(p[1] - c.y) <= c.half_extent + margin]
        if not hit:                                 # a gap wider than the margin
            nearest = min(read.cells, key=lambda c: math.hypot(p[0] - c.x, p[1] - c.y))
            hit = [nearest.name]
        out.append(tuple(sorted(hit)))
    return out, off


def check_board_bound(points_xyz: np.ndarray, read: Optional[BoardRead], *,
                      motion_epoch_now: int, now: float,
                      max_age_s: Optional[float] = None,
                      margin_m: Optional[float] = None) -> BoardBound:
    """Bound (b) for the EXEMPT points ``points_xyz`` (see the module doc).  With no
    exempt point there is nothing to cover; with a read whose cells put every exempt
    point off the board the bound holds without needing the read to be fresh;
    otherwise it needs a fresh read showing every covering cell empty or known."""
    max_age = D.LOOK_BOARD_READ_MAX_AGE_S if max_age_s is None else float(max_age_s)
    pts = np.asarray(points_xyz, dtype=float).reshape(-1, 3)
    if len(pts) == 0:
        return BoardBound(True, "no point is exempt", "", fresh=True,
                          motion_epoch_now=motion_epoch_now)
    if read is None:
        return BoardBound(False, "bound b: there is no board read, and %d exempt point(s) "
                          "may lie above the board" % len(pts), "bound_b",
                          on_board=len(pts), fresh=False,
                          motion_epoch_now=motion_epoch_now)
    per_point, off = cells_for_points(pts, read, margin_m=margin_m)
    needed = tuple(sorted({c for cells in per_point for c in cells}))
    base = dict(on_board=len(pts) - off, off_board=off, cells_needed=needed,
                read_id=read.read_id, read_source=read.source, sim_step=read.sim_step,
                scene_revision=read.scene_revision,
                age_s=max(0.0, float(now) - read.taken_at),
                motion_epoch_read=read.motion_epoch, motion_epoch_now=motion_epoch_now)
    if not needed:
        return BoardBound(True, "no exempt point is above the board: guarded by the "
                          "model check", "", **base)
    verdicts = {c.name: c.state for c in read.cells if c.name in needed}
    base["cell_verdicts"] = verdicts
    if not read.live:
        return BoardBound(False, "bound b: the board read is not live, so cells %s are "
                          "unread" % ", ".join(needed), "bound_b", fresh=False,
                          failing_cells=needed, **base)
    if read.motion_epoch != motion_epoch_now:
        return BoardBound(False, "bound b: the board read is stale, the arm moved after it "
                          "was taken (epoch %d, now %d)" % (read.motion_epoch,
                                                            motion_epoch_now),
                          "bound_b", fresh=False, failing_cells=needed, **base)
    if base["age_s"] > max_age:
        return BoardBound(False, "bound b: the board read is %.0f s old (limit %.0f s)"
                          % (base["age_s"], max_age), "bound_b", fresh=False,
                          failing_cells=needed, **base)
    failing = tuple(n for n in needed if verdicts.get(n) not in PASSING_STATES)
    if failing:
        return BoardBound(False, "bound b: cell(s) %s under the exempt points read %s, "
                          "not empty or a known object" % (
                              ", ".join(failing),
                              ", ".join(sorted({verdicts.get(n, STATE_UNREAD) for n in failing}))),
                          "bound_b", failing_cells=failing, **base)
    return BoardBound(True, "every cell under the exempt points (%s) reads empty or a "
                      "known object" % ", ".join(needed), "", **base)
