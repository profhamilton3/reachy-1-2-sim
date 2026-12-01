"""A checked candidate on the wire, between the planning job and the flight job
(#213 stage B).

The planning job (in the motion process, which owns the SDK's IK) returns the
proposal set the operator sees AND each proposal's path; the panel keeps the paths
and, when the operator confirms one, sends that one path to the flight job.  This
module is the (de)serialisation, with every number validated: a path that comes
back from a browser-facing service is input, and a flight is a motion.

THE FLIGHT NEVER TRUSTS THE WIRE'S VERDICT.  `rebuild_and_recheck` rebuilds the
candidate, re-checks it with the #55 rule against the LIVE poses it is handed and
against the arm's own pose now, and refuses if either differs from what the plan
was made on.  Nothing here writes a rating, a mode or an override.

Pure, SDK-free, bounded.  Python 3.8 compatible.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from reachy_ai.motion import rig_routes as R
from reachy_ai.tasks.recovery.paths import Candidate, PathPoint

#: Bounds on a candidate crossing the wire.
MAX_POINTS = 600
MAX_PARAMETER_BYTES = 4096

#: How far the arm may be from the plan's start pose, per joint, before the plan
#: is stale and the flight refuses, degrees.  An IMPLEMENTATION CHOICE: it is
#: well inside the 8 degree posture tolerance, and a stuck arm settles to within a
#: fraction of a degree.
START_TOLERANCE_DEG = 1.5

#: ``learned`` (a learned edge, #214a) is accepted on the wire; `jobs.run_fly`
#: refuses to fly one unless the job's mode is learning.
_ALLOWED_KINDS = ("joint", "lift_traverse", "reverse", "reseat", "lift_lower", "learned")


class WireError(ValueError):
    """The wire form of a candidate is not acceptable."""


def _finite(v: Any) -> float:
    if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v):
        raise WireError("not a finite number: %r" % (v,))
    return float(v)


def candidate_to_wire(c: Candidate) -> Dict[str, Any]:
    return {
        "id": c.id, "kind": c.kind, "strategy": c.strategy, "target": c.target,
        "arrival_posture": c.arrival_posture,
        "points": [{"joints": [round(v, 5) for v in p.joints],
                    "gripper_deg": round(p.gripper_deg, 5), "name": p.name}
                   for p in c.points],
        "offset": [round(float(v), 6) for v in c.offset],
        "contact_route": c.contact_route,
        "parameters": dict(c.parameters),
        "tail_start": c.tail_start,
    }


def candidate_from_wire(d: Mapping[str, Any]) -> Candidate:
    """Rebuild a `Candidate`, validating everything.  Raises `WireError`."""
    if not isinstance(d, Mapping):
        raise WireError("a candidate is an object")
    kind = d.get("kind")
    if kind not in _ALLOWED_KINDS:
        raise WireError("unknown candidate kind %r" % (kind,))
    pts = d.get("points")
    if not isinstance(pts, list) or len(pts) < 2 or len(pts) > MAX_POINTS:
        raise WireError("a path has 2..%d points" % MAX_POINTS)
    points: List[PathPoint] = []
    for p in pts:
        j = p.get("joints") if isinstance(p, Mapping) else None
        if not isinstance(j, (list, tuple)) or len(j) != 7:
            raise WireError("a path point has seven joints")
        points.append(PathPoint(tuple(_finite(v) for v in j),
                                _finite(p.get("gripper_deg")),
                                str(p.get("name") or "")[:32]))
    off = d.get("offset")
    if not isinstance(off, (list, tuple)) or len(off) != 7:
        raise WireError("the offset has seven values")
    arrival = d.get("arrival_posture")
    if arrival not in (R.POSTURE_REST, R.POSTURE_PRESENT):
        raise WireError("a path arrives at REST or PRESENT, not %r" % (arrival,))
    tail = d.get("tail_start")
    if tail is not None and (not isinstance(tail, int) or isinstance(tail, bool)
                             or not 0 <= tail < len(points)):
        raise WireError("tail_start is not a point index")
    params = d.get("parameters") or {}
    if not isinstance(params, Mapping) or len(repr(params)) > MAX_PARAMETER_BYTES:
        raise WireError("the parameters are not a small object")
    return Candidate(
        id=str(d.get("id") or "")[:96], kind=str(kind),
        strategy=str(d.get("strategy") or "")[:48],
        target=str(d.get("target") or "")[:32], arrival_posture=str(arrival),
        points=points, offset=tuple(_finite(v) for v in off),
        contact_route=str(d.get("contact_route") or "")[:32],
        parameters=dict(params), tail_start=tail)


def arm_matches_start(present: Mapping[str, float], cand: Candidate,
                      tol_deg: float = START_TOLERANCE_DEG) -> Tuple[bool, str]:
    """Is the arm still where the plan was made?  The measured pose is the
    predicted start (the plan's first point plus its offset)."""
    worst, worst_joint = 0.0, ""
    for n, q0, off in zip(R.ARM7, cand.points[0].joints, cand.offset):
        d = abs(float(present[n]) - (float(q0) + float(off)))
        if d > worst:
            worst, worst_joint = d, n
    if worst > tol_deg:
        return False, ("the arm is not where the plan was made: %s is %.1f deg "
                       "off (limit %.1f)" % (worst_joint, worst, tol_deg))
    return True, ""
