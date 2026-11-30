"""The REST re-seat: the minimum correction (design note §1).

WHEN.  `posture_of(present)` is None, but for one named posture P (REST or
PRESENT) every gross joint is within `RESEAT_RADIUS_DEG`.  More than one
qualifies: the nearest, by the largest gross-joint error.  Outside the radius
for every posture there is no re-seat: the arm goes to the checked retreat.

THE TOLERANCE IS THE POSTURE'S OWN.  `rig_routes.POSTURE_TOL_DEG` is the number
`posture_of` uses.  The re-seat lands where `posture_of` will recognise P,
inside it by `RESEAT_LANDING_MARGIN_DEG`, not merely where a route would accept
it ("a route that says it got there and a posture check that says it did not",
the lesson on `rig_routes._PRESENT_GUARD`).

THE CORRECTION.  With ``e_j = present_j - P_j``:

  * gross joint with ``|e_j| <= tol - delta``: does not move;
  * any other gross joint: to ``P_j + sign(e_j) * (tol - delta)``;
  * gripper: to P's aperture only if the hand is WIDER than that (a negative
    angle opens; shutting a hand only narrows it);
  * forearm yaw, wrist pitch and wrist roll: held.  They do not decide the
    posture.  They stay in the clearance model, which is why the plan carries
    the whole target pose.

Pure: no SDK, no sockets.  The result is plain data (`ReseatPlan.to_dict`).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

from reachy_ai.motion import rig_routes as R
from reachy_ai.tasks import recovery_defaults as D


@dataclass(frozen=True)
class ReseatPlan:
    """What the re-seat does, and where it starts and ends.

    ``target`` is the full eight-joint pose (SDK degrees) the arm is commanded
    to; ``correction`` is ``target - present`` for the joints that move.
    ``errors`` are the gross-joint errors ``present - P`` that decided it.
    """

    posture: str
    start: Dict[str, float]
    target: Dict[str, float]
    correction: Dict[str, float]
    errors: Dict[str, float]
    worst_error_deg: float
    tolerance_deg: float
    landing_margin_deg: float
    radius_deg: float

    @property
    def arrival_posture(self) -> str:
        return self.posture

    @property
    def end_contacts_rest(self) -> bool:
        """A re-seat onto REST ends with the forearm and hand on the margin,
        the contacts `contact_rules` declares for route `RESEAT_REST`."""
        return self.posture == R.POSTURE_REST

    def to_dict(self) -> Dict[str, object]:
        return {
            "posture": self.posture,
            "start": {k: round(v, 3) for k, v in self.start.items()},
            "target": {k: round(v, 3) for k, v in self.target.items()},
            "correction_deg": {k: round(v, 3)
                               for k, v in self.correction.items()},
            "gross_errors_deg": {k: round(v, 3)
                                 for k, v in self.errors.items()},
            "worst_error_deg": round(self.worst_error_deg, 3),
            "tolerance_deg": self.tolerance_deg,
            "landing_margin_deg": self.landing_margin_deg,
            "radius_deg": self.radius_deg,
        }


def gross_errors(present: Dict[str, float], posture: str) -> Dict[str, float]:
    """``present - P`` on each gross joint, degrees."""
    target = R.POSTURES[posture]
    return {n: float(present[n]) - float(target[n]) for n in R.GROSS_JOINTS}


def nearest_posture(present: Dict[str, float]) -> Tuple[str, float, Dict[str, float]]:
    """The named posture nearest by the largest gross-joint error, that error
    and the per-joint errors, however far it is (no radius)."""
    best = None
    for name in R.POSTURES:
        errs = gross_errors(present, name)
        worst = max(abs(v) for v in errs.values())
        if best is None or worst < best[1]:
            best = (name, worst, errs)
    return best


def _missing(present: Dict[str, float]) -> List[str]:
    return [n for n in R.R_JOINTS if n not in present]


def reseat_plan(present: Dict[str, float]
                ) -> Tuple[Optional[ReseatPlan], str]:
    """The minimum re-seat from ``present`` (all eight SDK joints, degrees).

    Returns ``(plan, "")``, or ``(None, reason)``.  The reasons:

      * the arm is already at a posture (nothing to re-seat);
      * no posture is within `RESEAT_RADIUS_DEG` on every gross joint: go to
        the checked retreat (§2).
    """
    missing = _missing(present)
    if missing:
        raise ValueError("present is missing joints: %s" % ", ".join(missing))
    here = R.posture_of(present)
    if here is not None:
        return None, "the arm is already at %s, so there is nothing to re-seat" % here

    name, worst, errs = nearest_posture(present)
    # "Nearest" among the postures that qualify: nearest_posture is nearest
    # overall, and if the nearest is outside the radius none qualifies.
    if worst > D.RESEAT_RADIUS_DEG:
        return None, (
            "no named posture is within %.0f degrees on every gross joint "
            "(the nearest is %s, %.1f degrees off on its worst joint), so the "
            "arm goes to the checked retreat" % (D.RESEAT_RADIUS_DEG, name, worst))

    room = R.POSTURE_TOL_DEG - D.RESEAT_LANDING_MARGIN_DEG
    posture = R.POSTURES[name]
    target = {n: float(present[n]) for n in R.R_JOINTS}      # held by default
    for n in R.GROSS_JOINTS:
        e = errs[n]
        if abs(e) <= room:
            continue
        target[n] = float(posture[n]) + (room if e > 0 else -room)
    # A negative angle OPENS the gripper: "wider" is smaller.
    if float(present["r_gripper"]) < float(posture["r_gripper"]):
        target["r_gripper"] = float(posture["r_gripper"])

    correction = {n: target[n] - float(present[n]) for n in R.R_JOINTS
                  if abs(target[n] - float(present[n])) > 1e-12}
    plan = ReseatPlan(
        posture=name,
        start={n: float(present[n]) for n in R.R_JOINTS},
        target=target, correction=correction, errors=errs,
        worst_error_deg=worst, tolerance_deg=R.POSTURE_TOL_DEG,
        landing_margin_deg=D.RESEAT_LANDING_MARGIN_DEG,
        radius_deg=D.RESEAT_RADIUS_DEG)
    return plan, ""
