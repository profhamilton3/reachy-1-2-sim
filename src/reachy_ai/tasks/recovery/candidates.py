"""The retreat candidates (design note §2.1).

Targets: the nearest safe postures, REST_OUT, PRESENT and REST.  REST_OUT is a
waypoint, not a posture: a retreat that ends there FINISHES on the remaining
measured legs, and those legs are part of the path that is checked and flown:

  * REST_OUT -> REST                 the tail of `LOWER_TO_REST`;
  * REST_OUT -> PRESENT_SHUT -> PRESENT   the tail of `LIFT_TO_PRESENT`.

So the REST_OUT target gives two candidates per kind, one per finish.

Three kinds, each built for every target:

  ``joint``          straight joint-space interpolation to the target;
  ``lift_traverse``  the pad point raised straight up by each of
                     `RETREAT_LIFT_STEPS_M` through the planner's IK
                     (``maximise_clearance=True, from_joints=present``, as
                     `rig_motion.point_at` uses it), then joint interpolation;
  ``reverse``        the interrupted ability's COMMANDED path reversed back to
                     its last checked rung, then its onward route to PRESENT.
                     It needs the commanded history; without one it is absent
                     with the reason "no commanded history recorded".

THE IK IS INJECTED.  ``solve`` has `CartesianPlanner.solve`'s signature; by
default it is the ``planner``'s.  Stage A's tests give it the host IK
(`tests/unit/host_ik_arm.py`); the live server gives it the SDK's.

Pure: no SDK, no sockets.  A candidate that cannot be built is returned in the
second list with its reason, never silently dropped.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from reachy_ai.motion import grasp_alignment as G
from reachy_ai.motion import kinematics as K
from reachy_ai.motion import rig_routes as R
from reachy_ai.tasks import recovery_defaults as D
from reachy_ai.tasks.recovery.paths import (
    Candidate, PathPoint, point_from_joints, point_from_pose)
from reachy_ai.tasks.recovery.reseat import ReseatPlan

NO_HISTORY_REASON = "no commanded history recorded"

#: The contact route a path that ends at REST is judged under: the contacts at
#: the end are LOWER_TO_REST's (forearm and thumb on the support at pose rest).
ROUTE_ENDING_AT_REST = "LOWER_TO_REST"
#: The contact route of a re-seat onto REST.
ROUTE_RESEAT_REST = "RESEAT_REST"

TARGET_REST_OUT = "REST_OUT"
TARGET_PRESENT = "PRESENT"
TARGET_REST = "REST"
TARGETS = (TARGET_REST_OUT, TARGET_PRESENT, TARGET_REST)

KIND_JOINT = "joint"
KIND_LIFT = "lift_traverse"
KIND_REVERSE = "reverse"
KIND_RESEAT = "reseat"
#: Lift the arm off the board, then lower it onto REST from above (owner decision
#: 2026-11-29): a re-seat variant, offered only in a REST re-seat context.
KIND_LIFT_LOWER = "lift_lower"
STRATEGY_LIFT_LOWER = "reseat:lift_lower"


@dataclass(frozen=True)
class Unavailable:
    """A candidate that could not be built, and why."""

    candidate: str
    reason: str

    def to_dict(self) -> Dict[str, str]:
        return {"candidate": self.candidate, "reason": self.reason}


def _tail_after(route: Sequence[R.Waypoint], name: str) -> List[R.Waypoint]:
    names = [w.name for w in route]
    return list(route[names.index(name) + 1:])


def _rest_out_point() -> PathPoint:
    return point_from_pose(R.REST_OUT, "REST_OUT")


def _tail_points(finish: str) -> List[PathPoint]:
    """The measured legs after REST_OUT, as path points."""
    route = R.LOWER_TO_REST if finish == R.POSTURE_REST else R.LIFT_TO_PRESENT
    return [point_from_pose(w.pose, w.name) for w in _tail_after(route, "REST_OUT")]


def _target_points(target: str, finish: Optional[str], measured_gripper: float
                   ) -> Tuple[List[PathPoint], str, Optional[int]]:
    """The points after the start for one target; the arrival posture; and the
    index (in the whole path, start included) where the measured tail begins."""
    if target == TARGET_REST:
        return [point_from_pose(R.REST, "REST")], R.POSTURE_REST, None
    if target == TARGET_PRESENT:
        # The hand keeps the aperture it has: opening it is not part of
        # arriving, and `posture_of` does not judge the gripper.
        pose = dict(R.PRESENT, r_gripper=float(measured_gripper))
        return [point_from_pose(pose, "PRESENT")], R.POSTURE_PRESENT, None
    pts = [_rest_out_point()] + _tail_points(finish)
    return pts, finish, 2           # start is index 0, REST_OUT index 1


def _rest_out_arrival(finish: str) -> str:
    return R.POSTURE_REST if finish == R.POSTURE_REST else R.POSTURE_PRESENT


def _label(target: str, finish: Optional[str]) -> str:
    if target == TARGET_REST_OUT:
        return "%s>%s" % (TARGET_REST_OUT, finish.upper())
    return target


def _route_for(arrival: str) -> str:
    return ROUTE_ENDING_AT_REST if arrival == R.POSTURE_REST else ""


def _start(present: Dict[str, float], last_commanded: Optional[Sequence[float]],
           last_commanded_gripper: Optional[float]
           ) -> Tuple[PathPoint, Tuple[float, ...], float]:
    """The first point, the prediction offset and the measured gripper.

    With a last commanded pose the first command is that pose and the offset
    ``measured - commanded`` (`grasp_alignment.joint_offset`) turns every
    commanded sample into the predicted realised one, so the predicted start IS
    the measured pose.  Without one the path starts at the measured pose and the
    offset is zero.
    """
    measured = [float(present[n]) for n in R.ARM7]
    g = float(present["r_gripper"])
    if last_commanded is None:
        return point_from_joints(measured, g, "start"), (0.0,) * 7, g
    off = G.joint_offset(measured, last_commanded)
    cg = g if last_commanded_gripper is None else float(last_commanded_gripper)
    return (point_from_joints(list(last_commanded)[:7], cg, "start"),
            tuple(float(v) for v in off), g)


def build_candidates(
        present: Dict[str, float], *,
        planner=None,
        solve: Optional[Callable[..., Sequence[float]]] = None,
        commanded_history: Optional[Sequence[Sequence[float]]] = None,
        last_checked_index: int = 0,
        onward: Optional[Sequence[Sequence[float]]] = None,
        last_commanded: Optional[Sequence[float]] = None,
        last_commanded_gripper: Optional[float] = None,
        lift_steps_m: Optional[Sequence[float]] = None,
) -> Tuple[List[Candidate], List[Unavailable]]:
    """Every retreat candidate from the MEASURED pose ``present`` (eight SDK
    joints, degrees).  Returns ``(candidates, unavailable)``.

    ``solve``: the IK, `CartesianPlanner.solve`'s signature; default
    ``planner.solve``; with neither the ``lift_traverse`` candidates are
    unavailable ("no IK was supplied").

    ``commanded_history``: the interrupted ability's commanded joint vectors,
    oldest first, the last being the last commanded pose; ``last_checked_index``
    the index of its last checked rung; ``onward`` its route on to PRESENT (the
    crane's `_onward(plan)`; default: PRESENT's joints).  ``last_commanded``
    defaults to the history's last entry.
    """
    missing = [n for n in R.R_JOINTS if n not in present]
    if missing:
        raise ValueError("present is missing joints: %s" % ", ".join(missing))
    if lift_steps_m is None:
        lift_steps_m = D.RETREAT_LIFT_STEPS_M          # read when called
    if last_commanded is None and commanded_history:
        last_commanded = list(commanded_history[-1])
    start, offset, g_measured = _start(present, last_commanded,
                                       last_commanded_gripper)
    do_solve = solve if solve is not None else (
        planner.solve if planner is not None else None)
    measured7 = [float(present[n]) for n in R.ARM7]

    out: List[Candidate] = []
    unavailable: List[Unavailable] = []

    variants: List[Tuple[str, Optional[str]]] = [
        (TARGET_REST_OUT, R.POSTURE_REST), (TARGET_REST_OUT, R.POSTURE_PRESENT),
        (TARGET_PRESENT, None), (TARGET_REST, None)]

    for target, finish in variants:
        label = _label(target, finish)
        tail, arrival, tail_idx = _target_points(target, finish, g_measured)
        # joint ---------------------------------------------------------
        out.append(Candidate(
            id="retreat:joint:%s" % label, kind=KIND_JOINT,
            strategy="retreat:joint", target=target, arrival_posture=arrival,
            points=[start] + tail, offset=offset,
            contact_route=_route_for(arrival),
            parameters={"finish": finish} if finish else {},
            tail_start=tail_idx))
        # lift_traverse ---------------------------------------------------
        for h in lift_steps_m:
            cid = "retreat:lift_traverse:%s@%dcm" % (label, int(round(h * 100)))
            if do_solve is None:
                unavailable.append(Unavailable(cid, "no IK was supplied"))
                continue
            pad = K.pad_point(measured7)
            goal = (float(pad[0]), float(pad[1]), float(pad[2]) + float(h))
            try:
                q = do_solve(goal, seed=list(measured7), maximise_clearance=True,
                             from_joints=list(measured7), gripper_deg=g_measured,
                             include_static=True)
            except (K.UnreachableError, ValueError) as exc:
                unavailable.append(Unavailable(
                    cid, "the IK found no pose with the pad %.0f cm higher: %s"
                    % (h * 100, exc)))
                continue
            q = [float(v) for v in list(q)[:7]]
            tip_rise = float(K.tip_pose(q)[2, 3] - K.tip_pose(measured7)[2, 3])
            lift_pt = point_from_joints(q, g_measured, "LIFT")
            out.append(Candidate(
                id=cid, kind=KIND_LIFT, strategy="retreat:lift_traverse",
                target=target, arrival_posture=arrival,
                points=[start, lift_pt] + tail, offset=offset,
                contact_route=_route_for(arrival),
                parameters={"lift_m": float(h),
                            "tip_rise_m": round(tip_rise, 4),
                            **({"finish": finish} if finish else {})},
                tail_start=None if tail_idx is None else tail_idx + 1))

    # reverse -------------------------------------------------------------
    rid = "retreat:reverse:PRESENT"
    if not commanded_history:
        unavailable.append(Unavailable(rid, NO_HISTORY_REASON))
    else:
        hist = [list(h)[:7] for h in commanded_history]
        k = min(max(int(last_checked_index), 0), len(hist) - 1)
        back = list(reversed(hist[k:]))            # last commanded first
        pts = [start]
        # `start` is the last commanded pose; walk back from the one before it
        # to the last checked rung.  (When the caller named a last commanded
        # pose that is not the history's last entry, every entry is walked.)
        if np.allclose(back[0], start.joints, atol=1e-9):
            back = back[1:]
        for q in back:
            pts.append(point_from_joints(q, g_measured, "reverse"))
        route = [list(q)[:7] for q in onward] if onward else [
            [float(R.PRESENT[n]) for n in R.ARM7]]
        for q in route:
            pts.append(point_from_joints(q, g_measured, "onward"))
        pts[-1] = PathPoint(pts[-1].joints, pts[-1].gripper_deg, "PRESENT")
        out.append(Candidate(
            id=rid, kind=KIND_REVERSE, strategy="retreat:reverse",
            target=TARGET_PRESENT, arrival_posture=R.POSTURE_PRESENT,
            points=pts, offset=offset, contact_route="",
            parameters={"history_len": len(hist),
                        "last_checked_index": k,
                        "onward_points": len(route)}))
    return out, unavailable


def reseat_candidate(plan: ReseatPlan) -> Candidate:
    """The re-seat as a candidate, so it is checked, looked at and flown by the
    same code as a retreat (design note §1: steps 1-5)."""
    start = point_from_pose(plan.start, "start")
    end = point_from_pose(plan.target, plan.posture.upper())
    return Candidate(
        id="reseat:%s" % plan.posture, kind=KIND_RESEAT, strategy="reseat",
        target=plan.posture.upper(), arrival_posture=plan.posture,
        points=[start, end], offset=(0.0,) * 7,
        contact_route=(ROUTE_RESEAT_REST if plan.end_contacts_rest else ""),
        parameters={"correction_deg": {k: round(v, 3)
                                       for k, v in plan.correction.items()},
                    "worst_error_deg": round(plan.worst_error_deg, 3)})


def lift_lower_context(present: Dict[str, float]) -> bool:
    """Is this a REST re-seat context: the arm is at no posture and REST is the
    posture within `RESEAT_RADIUS_DEG` on every gross joint?  The lift-and-lower
    candidates are never offered outside it."""
    from reachy_ai.tasks.recovery.reseat import reseat_plan
    plan, _why = reseat_plan(present)
    return plan is not None and plan.posture == R.POSTURE_REST


def build_lift_lower(
        present: Dict[str, float], *, planner=None,
        solve: Optional[Callable[..., Sequence[float]]] = None,
        last_commanded: Optional[Sequence[float]] = None,
        last_commanded_gripper: Optional[float] = None,
) -> Tuple[List[Candidate], List[Unavailable]]:
    """``reseat:lift_lower``: lift the arm off the board to REST_OUT (a joint
    move), then fly the measured final approach of LOWER_TO_REST (REST_OUT ->
    REST).  A second variant, ``reseat:lift_lower@Ncm``, first raises the pad
    point straight up by `RETREAT_LIFT_STEPS_M[0]` through the IK (as the
    ``lift_traverse`` retreat does) to leave the board cleanly, then the same.

    Both arrive at REST, are judged by the same rules as the direct re-seat (the
    #55 rule with rule 4's exemptions and bound) and fly under route
    `RESEAT_REST` (the contact monitor's in-flight allowance and the whole-flight
    force cap).  Returned empty, with the reason, outside a REST re-seat context
    (`lift_lower_context`).
    """
    missing = [n for n in R.R_JOINTS if n not in present]
    if missing:
        raise ValueError("present is missing joints: %s" % ", ".join(missing))
    if not lift_lower_context(present):
        return [], [Unavailable(
            STRATEGY_LIFT_LOWER, "not a REST re-seat context: no REST re-seat "
            "applies from this pose, so there is nothing to lift and lower")]
    start, offset, g_measured = _start(present, last_commanded, last_commanded_gripper)
    rest_out = _rest_out_point()
    rest = point_from_pose(R.REST, "REST")
    out: List[Candidate] = []
    unavailable: List[Unavailable] = []
    final = {"final_approach": "LOWER_TO_REST (REST_OUT -> REST)"}
    out.append(Candidate(
        id="reseat:lift_lower", kind=KIND_LIFT_LOWER, strategy=STRATEGY_LIFT_LOWER,
        target="REST", arrival_posture=R.POSTURE_REST,
        points=[start, rest_out, rest], offset=offset,
        contact_route=ROUTE_RESEAT_REST, parameters=dict(final), tail_start=2))
    h = D.RETREAT_LIFT_STEPS_M[0]
    cid = "reseat:lift_lower@%dcm" % int(round(h * 100))
    do_solve = solve if solve is not None else (planner.solve if planner is not None else None)
    if do_solve is None:
        unavailable.append(Unavailable(cid, "no IK was supplied"))
        return out, unavailable
    measured7 = [float(present[n]) for n in R.ARM7]
    pad = K.pad_point(measured7)
    try:
        q = do_solve((float(pad[0]), float(pad[1]), float(pad[2]) + float(h)),
                     seed=list(measured7), maximise_clearance=True,
                     from_joints=list(measured7), gripper_deg=g_measured,
                     include_static=True)
    except (K.UnreachableError, ValueError) as exc:
        unavailable.append(Unavailable(
            cid, "the IK found no pose with the pad %.0f cm higher: %s" % (h * 100, exc)))
        return out, unavailable
    q = [float(v) for v in list(q)[:7]]
    out.append(Candidate(
        id=cid, kind=KIND_LIFT_LOWER, strategy=STRATEGY_LIFT_LOWER,
        target="REST", arrival_posture=R.POSTURE_REST,
        points=[start, point_from_joints(q, g_measured, "LIFT"), rest_out, rest],
        offset=offset, contact_route=ROUTE_RESEAT_REST,
        parameters=dict(final, lift_m=float(h)), tail_start=3))
    return out, unavailable


# -- a learned edge (#214a, design note §5.4) ---------------------------------------

KIND_LEARNED = "learned"
STRATEGY_LEARNED = "learned_edge"


def learned_candidate(edge: Mapping[str, Any], present: Dict[str, float]
                      ) -> Optional[Candidate]:
    """The candidate of a learned edge in force (`learning.edges_for`), from the
    MEASURED pose: the measured point, then the edge's recorded path after its
    first point (the evidence start, within the 8 deg recognition tolerance of
    this one).  None when the edge's path is malformed or its target is not REST
    or PRESENT.  Judged as a retreat (`Candidate.is_retreat`): the strictly
    separating start rule and no in-flight allowance; it ends with the contacts
    a path to its target declares."""
    target = str(edge.get("target_posture") or "")
    if target not in (R.POSTURE_REST, R.POSTURE_PRESENT):
        return None
    path = edge.get("path") or []
    pts = [point_from_joints([float(present[n]) for n in R.ARM7],
                             float(present["r_gripper"]), "start")]
    try:
        for q in list(path)[1:]:
            q = [float(v) for v in q]
            if len(q) != 8:
                return None
            pts.append(point_from_joints(q[:7], q[7], ""))
    except (TypeError, ValueError):
        return None
    if len(pts) < 2:
        return None
    rid = str(edge.get("record_id") or "")[:16]
    return Candidate(
        id="learned:%s:%s" % (rid, target.upper()), kind=KIND_LEARNED,
        strategy=STRATEGY_LEARNED, target=target, arrival_posture=target,
        points=pts, offset=(0.0,) * 7, contact_route=_route_for(target),
        parameters={"edge_id": str(edge.get("record_id") or ""),
                    "learned_from": str(edge.get("strategy_id") or ""),
                    "approver": str(edge.get("approver") or ""),
                    "approved_at_utc": str(edge.get("approved_at_utc") or "")})
