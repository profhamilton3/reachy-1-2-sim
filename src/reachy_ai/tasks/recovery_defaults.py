"""The provisional numeric defaults of docs/design/recovery-and-learning.md (§0.1).

ONE PLACE.  Every number this note introduces without a measurement lives here
as a named constant, and no other file restates it: callers import the name.
The values in force go into every run manifest and every record
(`values_in_force`).

PROVISIONAL means: not measured, chosen to be safe and to be checked against
the acceptance set A1-A10 (§8).  A value changes only in a PR that records the
A1-A10 evidence for the old and the new value.

This module holds only the constants of the issues that have landed.  #215 (head
follow) added the head-follow rows and the two grading rows below.  #213 (the
re-seat, the checked retreat and the look) added the recovery rows.  #214a (the
learning mode) added `PROMOTION_K`, an OWNER-SET value, not a provisional one.
The orientation and seeding rows (#214b, #214c) arrive with their issues; they
are not added here ahead of them.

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

# -- §1, §2: the re-seat, the checked retreat and the look (#213) ------------

#: How far every gross joint may be from a named posture for the re-seat to
#: apply, degrees per gross joint.  Beyond it for every posture the arm goes to
#: the checked retreat.  It also gates rule 4's start exemption (within it of
#: REST).  PROVISIONAL.  Checked against A1 (9-20 deg out must re-seat) and A2
#: (beyond the radius must go to the retreat).
#: 20 -> 25 (owner decision 2026-11-30, #213 follow-up, still PROVISIONAL): the
#: physics overshoots the seeded start, so an A1 start seeded at 20 deg settles
#: just past 20 (A1 seed 5 on 2026-11-30 settled 20.2 deg from REST and got no
#: re-seat and no start exemption).  Evidence for the old and the new value:
#: docs/reviews/2026-11-29-recovery/ (live2 at 20, followups at 25).
RESEAT_RADIUS_DEG = 25.0

#: How far INSIDE the posture tolerance (`rig_routes.POSTURE_TOL_DEG`) the
#: re-seat aims, degrees: it allows for the final tracking error that
#: `fly_route`'s re-stream passes leave, so a re-seat that arrives is also
#: recognised.  PROVISIONAL.  Checked against A1: `posture_of` recognises the
#: posture after every seeded re-seat.
RESEAT_LANDING_MARGIN_DEG = 2.0

#: Speed of a recovery flight on the gross joints, degrees per second.  Slower
#: than the measured routes (REST_OUT is about 25-40 deg in 3.0 s).
#: PROVISIONAL.  Checked against A1-A3, A9: no spurious tracking stop, and the
#: time to recover.
RECOVER_SPEED_DEG_S = 10.0

#: Longest single leg of a recovery flight, degrees on any arm joint, so that
#: a stop takes effect within one leg.  PROVISIONAL.  Checked against A1-A3,
#: A9.
RECOVER_LEG_MAX_DEG = 5.0

#: How far the tip is raised straight up before the traverse, metres, one
#: `lift_traverse` candidate per value.  0.05 is `rig_routes.POINT_LIFT_STEP`.
#: PROVISIONAL.  Checked against A2, A3: which `lift_traverse` candidates pass.
RETREAT_LIFT_STEPS_M = (0.05, 0.10, 0.15)

#: Most neck poses the look may use before the candidate is refused.
#: PROVISIONAL.  Checked against A1-A3, A9: look coverage reaches full, or the
#: candidate is refused.
LOOK_MAX_POSES = 4

#: Most of a candidate's sampled swept points that may be hidden SOLELY by the
#: robot's own bodies (torso, head, pedestal, either arm's links) for its look to
#: proceed anyway.  The denominator is every sampled swept point of the candidate
#: that lies INSIDE THE LOOK'S WORKSPACE (`recovery.workspace`), AFTER the
#: start-volume exclusion (`look.SweptPoints`, the points the look grades), and
#: the count is the points unseen at every pose taken whose every hiding body is a
#: robot body.  Above it the candidate refuses as before.  A point hidden by the
#: board, the table or a part, or out of frame at every pose, is never exempt.
#: Owner decisions 2026-11-30 (design note §2.4).
#: PROVISIONAL.  Checked against A1-A3: the best coverage observed offline was
#: 98.3 %, and the share of candidates whose look proceeds.
LOOK_ROBOT_SHADOW_MAX_FRACTION = 0.02

#: How high above the table surface the look's workspace reaches, metres.  The
#: workspace is the table_top footprint from the surface up to this height, less
#: the keep-out columns below; a swept point above it is outside.  It is the
#: highest the routes and the crane put the tip or a part:
#: max(`rig_routes.POINT_LIFT_MAX`, `CraneSpec.via_rungs` x `rung_m` + the tallest
#: manipulable part), 0.25 and 0.18 + 0.122 today.  A test holds this value to
#: that derivation, so a change in either fails loudly and does not drift.
#: Owner decision 2026-11-30 (Option 1).  PROVISIONAL.  Checked against A1-A3:
#: the share of candidates whose look proceeds, with the points above the height
#: counted and shown on the card.
LOOK_WORKSPACE_HEIGHT_M = 0.302

#: How far the keep-out columns round the robot's fixed bodies (torso, pedestal,
#: right shoulder) are grown, metres: each body's xy extent grown by this, from the
#: table surface up to the workspace height.  A swept point in a column is outside
#: the workspace, so the model check alone guards it.  Owner decision 2026-11-30
#: (Option 1).  PROVISIONAL.  Checked against A1-A3: the share of candidates whose
#: look proceeds (5, 10 and 15 cm gave the same offline).
LOOK_WORKSPACE_KEEPOUT_M = 0.05

#: How old, in seconds of the panel's monotonic clock, the board read that backs
#: the robot-shadow exemption may be.  The read must ALSO have been taken after the
#: last arm motion (the executor's motion epoch is unchanged): this bound only
#: stops a read that is merely stale in time.  PROVISIONAL.  Checked against A1-A3:
#: the read is taken during the look, seconds before the confirm.
LOOK_BOARD_READ_MAX_AGE_S = 60.0

#: How far outside a cell's footprint (its half extent about its centre), metres,
#: an exempt point still maps to that cell for the board read, so an object that
#: overhangs the taped square, or a point in the gap between two cells, is not
#: left uncovered.  PROVISIONAL.  Checked against A1-A3: the cells the exempt
#: points need.
LOOK_BOARD_CELL_MARGIN_M = 0.02

#: How far, in degrees, the neck may sit from the pose the look commands (the
#: neck holds about 1.3 deg off its goal at high pitch, measured live 2026-11-30),
#: which the look planner keeps inside the frame by this much (a framing margin of
#: `f * tan(this)` pixels).  PROVISIONAL.  Checked against A1-A3: the poses'
#: coverage by the grade, with and without the offset.
LOOK_NECK_OFFSET_DEG = 1.5

#: Width of the bins the start-pose cluster of a context key rounds each
#: gross-joint error to, degrees.  PROVISIONAL.  Checked against A10, A1, A2:
#: seeded repeats share a context key, different starts do not.
START_CLUSTER_BIN_DEG = 5.0

#: How many times its settled-at-REST normal force a declared REST contact
#: (the forearm, the thumb frame) may press on the support while a REST re-seat
#: is IN FLIGHT: the cap is this x the pair's baseline force
#: (`recovery/rest_contact_baseline.json`, measured offline by
#: `tools/rest_contact_baseline`).  A 0 N baseline gives a cap of 0 N: any force
#: stops the flight.  Added by #213, OWNER-SET 2026-11-29 (1.5); still
#: PROVISIONAL, checked against A1.  The re-seat flight only.
RESEAT_CONTACT_FORCE_FACTOR = 1.5

#: The version of the #55 rule (§2.3) a verdict was made under, recorded with
#: every verdict.  Bumped in the same change as anything that alters what the
#: rule accepts.  Not a tunable.  2 (2026-11-30): a retreat's start exemption
#: for the REST support pairs is the strictly separating one.
RETREAT_RULE_VERSION = 2

# -- §5.4, §5.5: promotion (#214a) ---------------------------------------------

#: How many clean learning-mode attempts in a row (same strategy, context key
#: and identity) make a promotion candidate.  OWNER-SET (accepted 2026-11-28),
#: NOT a provisional default and not a tunable: an evidence PR does not change
#: it (design note §0.1).  Promotion also needs the owner's approval.
PROMOTION_K = 3


# -- #248: the physics rollout of a candidate's first legs ------------------------

#: How many of a candidate's first legs (`flight.split_legs`: at most
#: `RECOVER_LEG_MAX_DEG` each at `RECOVER_SPEED_DEG_S`) are rolled out in a copy
#: of the simulator before the candidate is offered, and again before it flies.
#: Six legs are 3 s of commanded motion and up to 30 deg on the widest joint:
#: every #247 failure of a REST support pair came in leg 0, and the A3 override's
#: hand stayed on the cube from leg 0 to leg 7 (#253's live check), so the first
#: six legs see the separation and most of an early push.  PROVISIONAL (#248),
#: checked against A1-A3.  Not a threshold: it only decides how far the rollout
#: looks.
ROLLOUT_LEGS = 6

#: The rollout's start window: this long with the goals unchanged before the
#: first leg, seconds.  Its maxima are each start contact's START VALUES (the
#: contact's depth and force before anything moves).  PROVISIONAL (#248).
ROLLOUT_HOLD_S = 0.1

#: The most SIMULATED time one candidate's rollout may take, seconds (the hold,
#: the legs and the flight's re-stream passes).  Deterministic: a rollout cut
#: here is incomplete, and an incomplete rollout refuses its candidate.  Six
#: legs need 3.1 s; one re-stream pass adds 0.8 s.  PROVISIONAL (#248).
ROLLOUT_MAX_SIM_S = 8.0

#: The most WALL time one candidate's rollout may take, seconds: a guard against
#: a loaded host, not a measurement (a six-leg rollout of the pool scene takes
#: about 1.1 s on the target Mac).  A rollout cut here is incomplete and refuses
#: its candidate.  PROVISIONAL (#248).
ROLLOUT_BUDGET_S = 5.0

#: #248b (owner decision D1, 2026-12-01): how far past its ROLLOUT'S numbers a pair
#: the rollout predicted may go in an override's flight before it stops the flight.
#: A rollout-predicted pair is accepted only while its window's depth is at most the
#: rollout's `deepest_m` for the pair PLUS this, metres, and its window's normal
#: force is at most the rollout's `max_force_n` TIMES `ROLLOUT_ACCEPT_FORCE_FACTOR`.
#: The rollout is a copy flown without the live loops' jitter (§9.3 reading 10: the
#: live thumb went 0.33-0.47 mm deeper than the rollout had it), so the bound is a
#: millimetre.  PROVISIONAL (#248b), measured against A1-A3.
ROLLOUT_ACCEPT_DEPTH_M = 1.0e-3

#: The force factor of the same bound.  OWNER-SET 2026-12-01 (E1, PR #257): 2.5, from
#: 1.5 (D1), because the live thumb-cube force in A3 was 1.76-1.92 times the
#: rollout's (the copy flies without the live loops' jitter).  Its own number, not
#: `RESEAT_CONTACT_FORCE_FACTOR`'s: the two bounds are decided separately.
#: PROVISIONAL (#248b).
ROLLOUT_ACCEPT_FORCE_FACTOR = 2.5


def values_in_force() -> Dict[str, object]:
    """Every constant in this module, name -> value, for run manifests and
    episode records.  Built from the module's own upper-case names, so a
    constant added above is recorded without a second edit.  JSON-ready: a
    tuple (`RETREAT_LIFT_STEPS_M`) is a list, so what is stored reads back equal
    to what is in force."""
    return {name: (list(value) if isinstance(value, tuple) else value)
            for name, value in sorted(globals().items())
            if name.isupper() and not name.startswith("_")}
