"""The server's `contact_window` reply, as the flight's observation (design note
§2.5, #213 stage B).  Pure and SDK-free: the worker passes it what the parent
read from the simulator and gets a `flight.FlightObservation`.

THE MONITOR FEEDS A STOP DECISION AND NOTHING ELSE.  It is simulator truth
(``input_source: sim_truth``).  A window that is missing, refused, stale or
unreadable is reported as STALE FEEDBACK, which stops the flight: an unmonitored
arm is not a quiet one.

Mapping, one pair of the reply to one `MonitoredContact`:

  ``body1`` / ``body2``   the robot body and the other body
  ``steps``               `ContactSample.samples`
  ``deepest_m``           `ContactSample.deepest_m`
  ``max_force_n``         `MonitoredContact.max_force_n` (the window's maximum of
                          the per-step force summed over the pair)
  ``last_force_n``        `MonitoredContact.last_force_n`, and ``last_depth_m``
                          `MonitoredContact.last_depth_m`: the pair's force sum
                          and deepest penetration at its LAST contact step of the
                          window (contact_monitor version 2; None from an older
                          server, and then a retreat's start exemption cannot be
                          judged, so it does not apply)

Python 3.8 compatible.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Mapping, Optional

from reachy_ai.evaluation import contact_rules as CR
from reachy_ai.tasks.recovery.flight import FlightObservation, MonitoredContact

#: What a flight is told when the monitor gave it nothing to go on.
NO_MONITOR_REASON = "the contact monitor did not answer"


def _num(v: Any, default: float = 0.0) -> float:
    try:
        f = float(v)
    except (TypeError, ValueError):
        return default
    return f if math.isfinite(f) else default


def _opt(v: Any) -> Optional[float]:
    """A finite non-negative number, or None (missing or unreadable)."""
    if v is None:
        return None
    f = _num(v, float("nan"))
    return max(0.0, f) if math.isfinite(f) else None


def contacts_from_window(reply: Mapping[str, Any]) -> List[MonitoredContact]:
    out: List[MonitoredContact] = []
    for p in reply.get("pairs") or []:
        if not isinstance(p, Mapping):
            continue
        sample = CR.ContactSample(
            body1=str(p.get("body1", "")), body2=str(p.get("body2", "")),
            phase=CR.Phase.RECOVER, pose=None,
            samples=max(1, int(_num(p.get("steps"), 1))),
            deepest_m=max(0.0, _num(p.get("deepest_m"))), route="")
        out.append(MonitoredContact(
            sample, _num(p.get("max_force_n")),
            last_force_n=_opt(p.get("last_force_n")),
            last_depth_m=_opt(p.get("last_depth_m"))))
    return out


def observation_from_window(reply: Optional[Mapping[str, Any]],
                            *, fallback_reason: str = NO_MONITOR_REASON
                            ) -> FlightObservation:
    """The flight's observation from one `contact_window` reply (or None / an
    error reply, which is stale feedback with its reason)."""
    if not isinstance(reply, Mapping):
        return FlightObservation(stale_reason=fallback_reason, age_s=1e9)
    if reply.get("ok") is False or reply.get("monitoring") is False:
        return FlightObservation(
            stale_reason=str(reply.get("error") or fallback_reason), age_s=1e9)
    objects: Dict[str, Any] = {}
    for oid, pos in (reply.get("objects") or {}).items():
        if (isinstance(pos, (list, tuple)) and len(pos) == 3
                and all(isinstance(v, (int, float)) and math.isfinite(v) for v in pos)):
            objects[str(oid)] = tuple(float(v) for v in pos)
    stale = None
    if reply.get("paused"):
        stale = "the simulation is paused"
    return FlightObservation(
        contacts=contacts_from_window(reply),
        pad_force_n=_num(reply.get("pad_force_n")),
        object_positions=objects,
        age_s=_num(reply.get("age_s")),
        stale_reason=stale)
