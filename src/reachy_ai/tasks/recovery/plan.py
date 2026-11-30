"""Planning a recovery, and the proposal set (design note §1, §2, §6).

`plan_recovery` is the ONE planning entry point stage B calls.  Given the
measured pose, the live object poses, a planner (or an injected IK) and the
scene, it

  1. proposes the REST re-seat when `rig_routes.posture_of` is None and a posture
     is within `RESEAT_RADIUS_DEG` (§1);
  2. in a REST re-seat context, also proposes `reseat:lift_lower`: lift the arm
     off the board, then lower it onto REST from above (§1);
  3. builds every retreat candidate (§2.1);
  4. checks each against the live scene with the #55 rule (§2.2, §2.3);
  5. ranks the passing ones and plans the look for each (§2.4), over the swept
     points inside the look's workspace (the others are counted, not graded);
  6. returns the PROPOSAL SET (§6): one JSON shape, plus the objects stage B
     needs to fly a chosen proposal.

THE ORDER, AND THE GOAL (owner decision 2026-11-29).  ``needed_posture`` is what
the original instruction needs: PRESENT (a wave, a point), REST (stow, rest), or
None (nothing).

  * GOAL REST, or no goal (REST or None): the direct re-seat comes first, then the
    lift-and-lower re-seat, then the checked retreat to PRESENT (each group in §2.3
    order), then a retreat that lands on REST directly.  A retreat
    (or a re-seat) that ends at PRESENT carries ``then: ["LOWER_TO_REST"]``: the
    measured route is flown after it as it is, judged by its own rules (route
    LOWER_TO_REST, the footprint check), and the recovery ends at REST.
  * GOAL PRESENT: §2.3's needed-posture ranking applies as before: whatever
    arrives at PRESENT (a re-seat onto PRESENT, a retreat to PRESENT) ranks first and
    the proposal ends there: the instruction continues from PRESENT.  There is no
    ``then``.

A stage-B caller that flies a proposal that stops re-plans from where it stopped
and takes the first proposal of a kind it has not tried (direct re-seat,
lift-and-lower, then the retreat), at most three proposals.

THE PROPOSAL SET IN `normal` MODE holds only the re-seat, lift-and-lower and
checked-retreat candidates that passed every check AND whose look can frame every
swept point; a candidate that failed is listed under ``refused`` with its failing
checks.  When none pass it is today's refusal, with the reasons.  There is no
override entry (``override_available`` is false until #214a), no rating prompt,
no learned edge and no stored or unpromoted strategy anywhere in it.  Every
proposal needs its own operator confirm (``confirm_required``).

Pure: no SDK, no sockets.  Python 3.8 compatible.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

from reachy_ai.motion import rig_routes as R
from reachy_ai.scene.awareness import SceneModel
from reachy_ai.tasks import recovery_defaults as D
from reachy_ai.tasks.recovery import candidates as CA
from reachy_ai.tasks.recovery import guard
from reachy_ai.tasks.recovery.check import (CandidateCheck, check_candidate,
                                            rank_candidates)
from reachy_ai.tasks.recovery.look import LookPlan, plan_look, swept_points
from reachy_ai.tasks.recovery.visibility import VisibilityModel
from reachy_ai.tasks.recovery.workspace import workspace_from_scene
from reachy_ai.tasks.recovery.records import start_record
from reachy_ai.tasks.recovery.reseat import reseat_plan

OVERRIDE_REASON = "learning mode does not exist until #214a"

#: The only proposal kinds and strategies `normal` mode may offer.
NORMAL_KINDS = ("reseat", "retreat")
NORMAL_STRATEGIES = ("reseat", "reseat:lift_lower", "retreat:joint",
                     "retreat:lift_traverse", "retreat:reverse")

#: What follows a proposal that ends at PRESENT when the goal is REST (the
#: original instruction needs REST, or nothing): the measured route flown as it
#: is, judged by its own rules (route LOWER_TO_REST, the footprint check).
FOLLOW_ON_TO_REST = "LOWER_TO_REST"

_RESEAT_KINDS = (CA.KIND_RESEAT, CA.KIND_LIFT_LOWER)


@dataclass
class Proposal:
    """One flyable proposal: the JSON entry and what flies it."""

    id: str
    kind: str
    candidate: CA.Candidate
    check: CandidateCheck
    look: LookPlan
    rank: int
    #: Measured routes flown after this proposal arrives, when the goal is REST
    #: and it ends at PRESENT (`FOLLOW_ON_TO_REST`); empty otherwise.
    then: Tuple[str, ...] = ()

    def to_dict(self) -> Dict[str, Any]:
        c = self.candidate
        return {
            "id": self.id, "kind": self.kind, "strategy": c.strategy,
            "target": c.target, "arrival_posture": c.arrival_posture,
            "then": list(self.then),
            "parameters": dict(c.parameters),
            "path_summary": c.path_summary(),
            "checks": self.check.to_dict(),
            "look_plan": self.look.to_dict(),
            "rank": self.rank,
            "confirm_required": True,
        }


@dataclass
class RecoveryPlan:
    """The result of `plan_recovery`."""

    proposal_set: Dict[str, Any]
    proposals: List[Proposal] = field(default_factory=list)
    checks: List[CandidateCheck] = field(default_factory=list)

    def proposal(self, proposal_id: str) -> Proposal:
        for p in self.proposals:
            if p.id == proposal_id:
                return p
        raise KeyError(proposal_id)


def _refused_entry(candidate: str, failing: Sequence[Mapping[str, Any]],
                   reason: str = "") -> Dict[str, Any]:
    return {"candidate": candidate, "failing_checks": [dict(f) for f in failing],
            "reason": reason}


def build_proposal_set(trigger: Mapping[str, str], start: Mapping[str, Any],
                       proposals: Sequence[Proposal],
                       refused: Sequence[Mapping[str, Any]],
                       *, backend_reason: str = "",
                       goal: Optional[str] = None) -> Dict[str, Any]:
    """The proposal set, in the one JSON shape of §6 (`normal` mode)."""
    entries = [p.to_dict() for p in proposals]
    reasons = [r.get("reason") or "; ".join(
        f.get("detail", "") for f in r.get("failing_checks", [])) for r in refused]
    if entries:
        refusal = ""
    elif backend_reason:
        refusal = backend_reason
    else:
        refusal = ("no recovery candidate passed every check, so today's "
                   "refusal stands: " + "; ".join(r for r in reasons if r)[:600])
    return {
        "mode": guard.RECOVERY_MODE,
        "goal": goal,
        "trigger": {"code": str(trigger.get("code", "")),
                    "text": str(trigger.get("text", ""))},
        "start": dict(start),
        "proposals": entries,
        "refused": [dict(r) for r in refused],
        "refusal": refusal,
        "override_available": False,
        "override_reason": OVERRIDE_REASON,
        "input_source": "sim_truth",
        "values_in_force": D.values_in_force(),
    }


def _order(passing: List[CandidateCheck], needed_posture: Optional[str]
           ) -> List[CandidateCheck]:
    """The proposal order (see the module doc).  ``passing`` is already ranked
    by §2.3 for ``needed_posture``."""
    if needed_posture == R.POSTURE_PRESENT:
        return list(passing)
    direct = [c for c in passing if c.candidate.kind == CA.KIND_RESEAT]
    lift_lower = sorted((c for c in passing if c.candidate.kind == CA.KIND_LIFT_LOWER),
                        key=lambda c: (round(c.candidate.swept_joint_deg, 6),
                                       c.candidate.id))
    others = [c for c in passing if c.candidate.kind not in _RESEAT_KINDS]
    # The owner's order (2026-11-29): after the re-seats, the checked retreat to
    # PRESENT followed by LOWER_TO_REST (REST as the system normally reaches it);
    # a retreat that lands on REST directly, by a path nothing measured and with
    # no force cap, comes last.  Each group keeps its §2.3 rank.
    to_present = [c for c in others if c.candidate.arrival_posture == R.POSTURE_PRESENT]
    to_rest = [c for c in others if c.candidate.arrival_posture != R.POSTURE_PRESENT]
    return direct + lift_lower + to_present + to_rest


def plan_recovery(
        present: Dict[str, float], *, scene: SceneModel,
        trigger_code: str, trigger_text: str = "",
        planner=None, solve: Optional[Callable[..., Sequence[float]]] = None,
        backend: Optional[str] = None, identity: Any = None,
        env: Optional[Mapping[str, str]] = None,
        live_poses: Optional[Mapping[str, Sequence[float]]] = None,
        live_quats: Optional[Mapping[str, Sequence[float]]] = None,
        needed_posture: Optional[str] = None,
        neck: Optional[Mapping[str, float]] = None,
        commanded_history: Optional[Sequence[Sequence[float]]] = None,
        last_checked_index: int = 0,
        onward: Optional[Sequence[Sequence[float]]] = None,
        last_commanded: Optional[Sequence[float]] = None,
        last_commanded_gripper: Optional[float] = None,
        lift_steps_m: Optional[Sequence[float]] = None,
        stop_after_first: bool = False,
        line_of_sight: bool = True) -> RecoveryPlan:
    """Plan every recovery that applies from the MEASURED pose ``present``.

    ``present``: the eight SDK joints (degrees).  ``scene``: the scene model
    (never mutated; ``live_poses`` / ``live_quats`` are applied to a copy).
    ``planner`` or ``solve``: the IK for the ``lift_traverse`` candidates and the
    lifted ``reseat:lift_lower`` variant.  ``lift_steps_m``: the ``lift_traverse``
    heights; default `RETREAT_LIFT_STEPS_M` (the IK of each costs seconds on the
    host).

    ``needed_posture`` is the GOAL (owner decision 2026-11-29), and it decides the
    order and what follows:

      * REST, or None: the direct re-seat first, then ``reseat:lift_lower`` (REST
        re-seat contexts only), then the retreats that end at PRESENT, then those
        that land on REST directly (each group in §2.3 order).  A proposal that
        ends at PRESENT carries ``then: ["LOWER_TO_REST"]``: the measured route is
        flown after it, judged by its own rules, and the recovery ends at REST.
      * PRESENT (a wave): §2.3's needed-posture ranking; what arrives at PRESENT
        ranks first and the proposal ends there for the instruction to continue.

    ``stop_after_first``: plan the look only for the best passing candidate (the
    checks all run either way: the refused list is part of the answer).

    ``line_of_sight`` (default True): the look's neck poses are chosen by PREDICTED
    line of sight (`visibility.VisibilityModel`: the kinematic model's link capsules
    at the START pose, the robot's fixed bodies and the scene model's geometry with
    the live poses), not by framing alone.  A model prediction, never a render;
    False is the framing cover.

    Not a motion, but a planning call whose only use is to fly: on a
    non-simulator backend it returns a set with NO proposals and the guard's
    reason, so `normal` mode ends in today's refusal.
    """
    start = start_record(present, neck)
    trigger = {"code": trigger_code, "text": trigger_text}
    ok, why = guard.recovery_allowed(backend, identity, env)
    if not ok:
        return RecoveryPlan(build_proposal_set(trigger, start, [], [],
                                               backend_reason=why,
                                               goal=needed_posture))

    candidates: List[CA.Candidate] = []
    refused: List[Dict[str, Any]] = []

    # §1: the re-seat, when it applies, and its lift-and-lower variants.
    plan, reason = reseat_plan(present)
    if plan is not None:
        candidates.append(CA.reseat_candidate(plan))
        if plan.posture == R.POSTURE_REST:
            lifted, lost = CA.build_lift_lower(
                present, planner=planner, solve=solve,
                last_commanded=last_commanded,
                last_commanded_gripper=last_commanded_gripper)
            candidates.extend(lifted)
            for u in lost:
                refused.append(_refused_entry(u.candidate, (), u.reason))
    else:
        refused.append(_refused_entry("reseat", (), reason))

    # §2.1: the retreat candidates.
    built, unavailable = CA.build_candidates(
        present, planner=planner, solve=solve,
        commanded_history=commanded_history, last_checked_index=last_checked_index,
        onward=onward, last_commanded=last_commanded,
        last_commanded_gripper=last_commanded_gripper,
        lift_steps_m=lift_steps_m)
    candidates.extend(built)
    for u in unavailable:
        refused.append(_refused_entry(u.candidate, (), u.reason))

    # §2.2, §2.3: the model check, every candidate.
    checks: List[CandidateCheck] = []
    for cand in candidates:
        chk = check_candidate(cand, scene, live_poses=live_poses,
                              live_quats=live_quats)
        checks.append(chk)
        if not chk.passed:
            refused.append(_refused_entry(cand.id, chk.failing_checks()))

    ordered = _order(rank_candidates(checks, needed_posture), needed_posture)

    # §2.4: the look, for each that passed.  A candidate whose swept points no
    # neck pose can frame is refused here, before any motion.
    rest_goal = needed_posture in (None, R.POSTURE_REST)
    proposals: List[Proposal] = []
    vis = None
    if line_of_sight and ordered:
        from reachy_ai.tasks.recovery.check import live_scene
        vis = VisibilityModel.for_start(
            [float(present[n]) for n in R.ARM7], float(present.get("r_gripper", 0.0)),
            live_scene(scene, live_poses, live_quats))
    # The look grades the swept points INSIDE the workspace (owner decisions
    # 2026-11-30, `recovery.workspace`): the table_top footprint up to
    # `LOOK_WORKSPACE_HEIGHT_M`, less the keep-out columns round the fixed bodies,
    # all from the scene and the model.  A scene without a table has none, and then
    # every swept point is graded.
    region = workspace_from_scene(scene)
    for chk in ordered:
        cand = chk.candidate
        look = plan_look(swept_points(cand), visibility=vis, workspace=region)
        if look.refused:
            refused.append(_refused_entry(cand.id, [{
                "rule": "look", "rule_name": "the look",
                "pair": "", "sample": None, "value_m": None, "allowance_m": None,
                "detail": look.refusal_reason}]))
            continue
        then = ((FOLLOW_ON_TO_REST,)
                if rest_goal and cand.arrival_posture == R.POSTURE_PRESENT else ())
        proposals.append(Proposal(
            id=cand.id,
            kind=("reseat" if cand.kind in _RESEAT_KINDS else "retreat"),
            candidate=cand, check=chk, look=look, rank=len(proposals) + 1,
            then=then))
        if stop_after_first:
            break
    return RecoveryPlan(build_proposal_set(trigger, start, proposals, refused,
                                           goal=needed_posture),
                        proposals, checks)


def assert_normal_set(proposal_set: Mapping[str, Any]) -> None:
    """N2: nothing adaptive is in a `normal`-mode set.  Raises AssertionError
    naming what is."""
    s = proposal_set
    assert s["mode"] == "normal", "the set is not normal mode"
    assert s["override_available"] is False, "an override is offered"
    assert s["override_reason"] == OVERRIDE_REASON, s["override_reason"]
    for p in s["proposals"]:
        assert p["kind"] in NORMAL_KINDS, "kind %r" % p["kind"]
        assert p["strategy"] in NORMAL_STRATEGIES, "strategy %r" % p["strategy"]
        assert p["confirm_required"] is True
        assert set(p.get("then", ())) <= {FOLLOW_ON_TO_REST}, p.get("then")
        for banned in ("rating", "learned_edge", "promoted", "stored_strategy",
                       "override"):
            assert banned not in p, "%r in a normal proposal" % banned
    for banned in ("rating", "rating_prompt", "learned_edges", "stored_strategies"):
        assert banned not in s, "%r in a normal set" % banned
