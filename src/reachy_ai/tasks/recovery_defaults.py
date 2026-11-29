"""The provisional numeric defaults of docs/design/recovery-and-learning.md (§0.1).

ONE PLACE.  Every number this note introduces without a measurement lives here
as a named constant, and no other file restates it: callers import the name.
The values in force go into every run manifest and every record
(`values_in_force`).

PROVISIONAL means: not measured, chosen to be safe and to be checked against
the acceptance set A1-A10 (§8).  A value changes only in a PR that records the
A1-A10 evidence for the old and the new value.

This module holds only the constants of the issues that have landed.  #215 (head
follow) added the head-follow rows and the two grading rows below.  The re-seat,
retreat, look-poses, orientation and seeding rows (#213 and later) arrive with
their issues; they are not added here ahead of them.

Python 3.8 compatible: this file is imported by the container-side panel and
motion worker.
"""

from __future__ import annotations

from typing import Dict

# -- §7: head follows the arm (#215) -----------------------------------------

#: Neck speed limit while following the arm, degrees per second.  At the
#: update rate below this is at most 8 degrees per update.
#: PROVISIONAL.  Checked against A1-A10: the "in both frames" rate at the
#: per-phase confirmations.
HEAD_FOLLOW_SPEED_DEG_S = 40.0

#: How often the aim may be updated, Hz (no more than this many per second).
#: PROVISIONAL.  Checked against A1-A10, as above.
HEAD_FOLLOW_RATE_HZ = 5.0

#: The aim is left alone while both neck axes are within this of the new aim,
#: degrees.  PROVISIONAL.  Checked against A1-A10, as above.
HEAD_FOLLOW_DEADBAND_DEG = 2.0

# -- §7 grading of the per-phase confirmation (added by #215) ----------------

#: Radius, in METRES at the tip's depth, of the window searched for the hand
#: when grading "hidden".  The simulator converts it to pixels per point and per
#: eye (a metric window covers the same area at INTER and at OUT; about 6 px at
#: OUT at 0.54 m).  PROVISIONAL, added by #215.  Checked against A1-A10: the
#: "hidden" rate at the per-phase confirmations.
CONFIRM_WINDOW_M = 0.015

#: How far BEHIND the tip a hand surface may be and still count as the hand
#: seen at the tip, metres along the optical axis (one-sided: a hand surface in
#: front of the tip always counts; the tip is a point in the open jaw, not on a
#: surface).  PROVISIONAL, added by #215.  Checked against A1-A10, as above.
CONFIRM_DEPTH_TOL_M = 0.04


def values_in_force() -> Dict[str, object]:
    """Every constant in this module, name -> value, for run manifests and
    episode records.  Built from the module's own upper-case names, so a
    constant added above is recorded without a second edit."""
    return {name: value for name, value in sorted(globals().items())
            if name.isupper() and not name.startswith("_")}
