"""The in-flight allowance of the REST re-seat's two declared contacts (design
note §2.5, owner decision 2026-11-29).

FOR ROUTE `RESEAT_REST` ONLY, flown from within `RESEAT_RADIUS_DEG` of REST on every
gross joint, a contact of the forearm (`r_forearm`) or the thumb frame
(`r_gripper_thumb`: the thumb pad, the palm and the back of the hand) with the
support is allowed IN FLIGHT as well as at pose rest, under two bounds, either of
which, exceeded, stops the flight like any other disallowed contact:

  (a) DEPTH: after every leg, at the MEASURED joints, the kinematic model's table
      clearance of each exempt pair (forearm; thumb pad and palm) is within its
      bound, `rule55.exempt_bound_m`: no deeper than max(its START depth, its
      declared REST depth);
  (b) FORCE: the contact's normal force (the monitor window's maximum of the
      per-step force summed over the pair's contacts) is <= `RESEAT_CONTACT_FORCE_FACTOR`
      x the pair's force with the arm settled at REST (`baseline`).

A retreat gets none of this, nor does any other body or any other route.  The
contact rules (`contact_rules`) are unchanged: this layer sits in the flight and
every contact it lets stand is recorded with its bounds.

Pure.  Python 3.8 compatible.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Dict, Mapping, Tuple

from reachy_ai.motion import rig_routes as R
from reachy_ai.tasks import recovery_defaults as D
from reachy_ai.tasks.recovery.baseline import RestContactBaseline

#: The route the allowance belongs to.
ROUTE = "RESEAT_REST"

#: Robot body -> the kinematic table links its boxes are modelled as.
EXEMPT_BODIES: Dict[str, Tuple[str, ...]] = {
    "r_forearm": ("forearm",),
    "r_gripper_thumb": ("thumb_pad", "palm"),
}

Pose = Mapping[str, float]


def within_reseat_radius(joints: Pose) -> bool:
    """Is every gross joint of ``joints`` within `RESEAT_RADIUS_DEG` of REST?"""
    return all(abs(float(joints[n]) - float(R.REST[n])) <= D.RESEAT_RADIUS_DEG
               for n in R.GROSS_JOINTS)


@dataclass
class ReseatAllowance:
    """What the flight needs to let the declared REST contacts stand in flight.

    ``depth_bounds_m``: link -> the least table clearance allowed (a negative
    number), from the checked candidate.  ``table_clearance``: measured joints
    (eight SDK degrees) -> the model's table clearance per link (forearm,
    thumb_pad, palm), metres.  ``baseline``: the settled-at-REST forces.
    """

    depth_bounds_m: Mapping[str, float]
    table_clearance: Callable[[Pose], Mapping[str, float]]
    baseline: RestContactBaseline
