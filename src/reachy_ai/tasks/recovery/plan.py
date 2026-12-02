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
override entry (``override_available`` is false), no rating prompt, no learned
edge and no stored or unpromoted strategy anywhere in it.  Every proposal needs
its own operator confirm (``confirm_required``).  `normal` is the default and
nothing below changes it.

THE PROPOSAL SET IN `learning` MODE (#214a, design note §3, §6) adds, on the
simulator only:

  * the LEARNED EDGES in force whose learned start is within 8 deg of the measured
    pose (``edges``; kind ``learned``), checked like every candidate and ranked
    first;
  * the caller's rule of §1 made explicit: a candidate of a KIND already flown and
    stopped in this recovery chain (``tried``: direct re-seat, lift-and-lower,
    retreat) has failed its flight check, so it is not offered again; it is listed
    under ``refused`` with that check and stays a choice for the override;
  * the OVERRIDE as the last entry (``override``): the best failing candidate to
    PRESENT or REST (`override.rank_key`), its failing checks with their numbers,
    the contacts it predicts and its look plan.  ``override_available`` is true
    when no proposal is left; the panel also makes it available once every
    proposal's look has refused.  Flying it needs a second, explicit confirm.

Stored strategies and ratings rank the learning set in the panel, which has the
store (`learning.apply_experience`).

Pure: no SDK, no sockets.  Python 3.8 compatible.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

from reachy_ai.motion import rig_routes as R
from reachy_ai.scene.awareness import SceneModel
from reachy_ai.tasks import recovery_defaults as D
from reachy_ai.tasks.recovery import candidates as CA
from reachy_ai.tasks.recovery import guard
from reachy_ai.tasks.recovery import override as OV
from reachy_ai.tasks.recovery import rollout as RO
from reachy_ai.tasks.recovery.check import (CandidateCheck, check_candidate,
                                            rank_candidates)
from reachy_ai.tasks.recovery.look import LookPlan, plan_look, swept_points
from reachy_ai.tasks.recovery.visibility import VisibilityModel
from reachy_ai.tasks.recovery.workspace import workspace_from_scene
from reachy_ai.tasks.recovery.records import start_record
from reachy_ai.tasks.recovery.reseat import reseat_plan

OVERRIDE_REASON = ("the operator override exists only in learning mode, on the "
                   "simulator")

#: The only proposal kinds and strategies `normal` mode may offer.
NORMAL_KINDS = ("reseat", "retreat")
NORMAL_STRATEGIES = ("reseat", "reseat:lift_lower", "retreat:joint",
                     "retreat:lift_traverse", "retreat:reverse")
#: What a learning-mode set may offer besides (#214a).
LEARNING_KINDS = NORMAL_KINDS + ("learned",)
LEARNING_STRATEGIES = NORMAL_STRATEGIES + (CA.STRATEGY_LEARNED,)
#: Why the override is not available while proposals are left (learning mode).
OVERRIDE_WAIT_REASON = ("the override is offered only when no proposal passes: "
                        "a proposal is still left, or its look has not been taken")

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
    #: Learning mode only: the contacts the model predicts (`override.
    #: predicted_contacts`), shown so the override can be chosen from a
    #: proposal whose look refused.  None in normal mode (not in the JSON).
    predicted: Optional[List[Dict[str, Any]]] = None
    #: #248: the physics rollout of its first legs (`rollout.RolloutVerdict`),
    #: when the plan rolled out (every live plan does); not in the JSON otherwise.
    rollout: Optional[RO.RolloutVerdict] = None

    def to_dict(self) -> Dict[str, Any]:
        c = self.candidate
        out = self._dict()
        if self.predicted is not None:
            out["predicted_contacts"] = list(self.predicted)
        if self.rollout is not None:
            out["rollout"] = self.rollout.summary()
        return out

    def _dict(self) -> Dict[str, Any]:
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
class OverrideChoice:
    """A FAILING candidate the override may fly (learning mode, §3)."""

    candidate: CA.Candidate
    check: CandidateCheck
    failing: List[Dict[str, Any]]
    worst_violation_m: float
    failed_by: Tuple[str, ...]
    predicted: List[Dict[str, Any]]
    look: Optional[LookPlan]
    then: Tuple[str, ...] = ()
    #: #248: its physics rollout (the object terms rank the choices first).
    rollout: Optional[RO.RolloutVerdict] = None

    @property
    def n_failing(self) -> int:
        return len(self.failing)

    def to_dict(self) -> Dict[str, Any]:
        c = self.candidate
        return {
            "id": c.id, "kind": ("reseat" if c.kind in _RESEAT_KINDS else
                                 "learned" if c.kind == CA.KIND_LEARNED else "retreat"),
            "strategy": c.strategy, "target": c.target,
            "arrival_posture": c.arrival_posture, "then": list(self.then),
            "path_summary": c.path_summary(),
            "failing_checks": [dict(f) for f in self.failing],
            "failing_count": self.n_failing,
            "worst_violation_mm": round(self.worst_violation_m * 1000.0, 3),
            "failed_by": list(self.failed_by),
            "signature": OV.signature(self.failing),
            "predicted_contacts": list(self.predicted),
            "checks": self.check.to_dict(),
            "look_plan": None if self.look is None else self.look.to_dict(),
            "confirm_required": True,
            "second_confirm_text": OV.SECOND_CONFIRM_TEXT,
            "rollout": None if self.rollout is None else self.rollout.summary(),
            # #248b (owner decision D1): what its flight will accept, and from where
            "accepted_pairs": RO.accepted_set(
                self.predicted, None if self.rollout is None else self.rollout.summary()),
            "acceptance": RO.acceptance_bounds(),
        }


@dataclass
class RecoveryPlan:
    """The result of `plan_recovery`."""

    proposal_set: Dict[str, Any]
    proposals: List[Proposal] = field(default_factory=list)
    checks: List[CandidateCheck] = field(default_factory=list)
    #: Learning mode: the override's choices, best first (at most `OV.KEEP`).
    override_choices: List[OverrideChoice] = field(default_factory=list)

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
                       goal: Optional[str] = None,
                       mode: str = guard.DEFAULT_MODE,
                       override_choices: Sequence[OverrideChoice] = (),
                       tried: Sequence[Mapping[str, Any]] = (),
                       rollout_meta: Optional[Mapping[str, Any]] = None) -> Dict[str, Any]:
    """The proposal set, in the one JSON shape of §6.  In `normal` mode (the
    default) it is exactly the set of #213; in `learning` mode it adds the
    override entry, the tried kinds and the rating prompt."""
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
    out = {
        "mode": guard.MODE_NORMAL,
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
    if rollout_meta is not None:                   # #248: every live plan
        out["rollout"] = dict(rollout_meta, rule_version=RO.ROLLOUT_RULE_VERSION)
    if mode != guard.MODE_LEARNING or backend_reason:
        return out
    choices = [c.to_dict() for c in override_choices]
    out.update({
        "mode": guard.MODE_LEARNING,
        "refusal": (refusal if not entries else ""),
        "override": ({"choices": choices, "candidate": choices[0]["id"]}
                     if choices else None),
        "override_available": bool(choices) and not entries,
        "override_reason": ("" if choices and not entries else
                            OVERRIDE_WAIT_REASON if choices else
                            "no failing candidate goes to PRESENT or REST, so "
                            "there is nothing to override"),
        "tried": [dict(t) for t in tried],
        "rating_required": True,
    })
    if not entries and choices:
        out["refusal"] = ("no proposal passes every check; the override is offered: "
                          + refusal)[:900]
    return out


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
        line_of_sight: bool = True,
        mode: str = guard.DEFAULT_MODE,
        tried: Sequence[Mapping[str, Any]] = (),
        edges: Sequence[Mapping[str, Any]] = (),
        rollout: Optional[RO.Rollout] = None) -> RecoveryPlan:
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

    ``mode`` (#214a): `normal` (the default) plans exactly the #213 set and
    ignores ``tried`` and ``edges``.  `learning` adds the learned ``edges`` that
    match the start, treats every candidate of a kind in ``tried`` (each
    ``{"candidate", "kind", "stop_reason", "detail", "stop_pair",
    "stop_depth_m"}``, a flight of this recovery chain that stopped) as failing
    its flight check, and keeps the best failing candidates to PRESENT or REST as
    the override's choices.  A `learning` request off the simulator is planned
    as `normal` (`guard.effective_mode`).

    ``rollout`` (#248): ``rollout(request, timeout_s) -> rollout_result`` (the
    simulator's read-only rollout, through the caller's link).  When given,
    every candidate that passed the model check, and in learning mode every
    candidate to PRESENT or REST, has its first legs rolled out before the look
    (`rollout.run`): a refused one is listed under ``refused`` with the rollout's
    checks (and stays a choice for the override), the survivors are ranked by
    the rollout first, and the override's choices by its object terms first.  A
    rollout that cannot run refuses every candidate it was for.  None (offline
    tools and tests) plans without it; every live plan passes one.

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
    mode, _why = guard.effective_mode(mode, backend, identity, env)
    learning = mode == guard.MODE_LEARNING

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

    # #214a: the learned edges in force whose start matches, learning mode only.
    if learning:
        from reachy_ai.tasks.recovery.learning import edge_matches_start
        for edge in edges:
            if not edge_matches_start(edge, present):
                continue
            lc = CA.learned_candidate(edge, present)
            if lc is not None:
                candidates.insert(0, lc)

    # §2.2, §2.3: the model check, every candidate.
    checks: List[CandidateCheck] = []
    for cand in candidates:
        chk = check_candidate(cand, scene, live_poses=live_poses,
                              live_quats=live_quats)
        checks.append(chk)
        if not chk.passed:
            refused.append(_refused_entry(cand.id, chk.failing_checks()))

    # #214a: in learning mode a candidate of a kind already flown and stopped in
    # this chain has failed its flight check (§1's caller rule, §2.5).
    tried_by_group: Dict[str, Mapping[str, Any]] = {}
    if learning:
        for t in tried:
            tried_by_group.setdefault(OV.kind_group(str(t.get("kind") or "")), t)
    flight_failed: Dict[str, Mapping[str, Any]] = {}
    if tried_by_group:
        for chk in checks:
            t = tried_by_group.get(OV.kind_group(chk.candidate.kind))
            if t is None or not chk.passed:
                continue
            flight_failed[chk.candidate.id] = t
            refused.append(_refused_entry(chk.candidate.id, [_flight_failure(t)]))

    ordered = _order(rank_candidates([c for c in checks
                                      if c.candidate.id not in flight_failed],
                                     needed_posture), needed_posture)
    if learning:                                   # learned edges first (stored)
        ordered = ([c for c in ordered if c.candidate.kind == CA.KIND_LEARNED]
                   + [c for c in ordered if c.candidate.kind != CA.KIND_LEARNED])

    # #248: the physics rollout of the first legs, before the look.
    rollouts: Dict[str, RO.RolloutVerdict] = {}
    rollout_meta: Optional[Dict[str, Any]] = None
    rollout_refused: Dict[str, RO.RolloutVerdict] = {}
    if rollout is not None:
        ordered, rollouts, rollout_meta, rollout_refused = _roll_out(
            ordered, checks, rollout, learning, refused, scene, live_poses,
            live_quats, backend, identity, env)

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
    look_refused: Dict[str, Tuple[CandidateCheck, LookPlan]] = {}
    for chk in ordered:
        cand = chk.candidate
        look = plan_look(swept_points(cand), visibility=vis, workspace=region)
        if look.refused:
            refused.append(_refused_entry(cand.id, [{
                "rule": "look", "rule_name": "the look",
                "pair": "", "sample": None, "value_m": None, "allowance_m": None,
                "detail": look.refusal_reason}]))
            look_refused[cand.id] = (chk, look)
            continue
        then = ((FOLLOW_ON_TO_REST,)
                if rest_goal and cand.arrival_posture == R.POSTURE_PRESENT else ())
        proposals.append(Proposal(
            id=cand.id,
            kind=("reseat" if cand.kind in _RESEAT_KINDS else
                  "learned" if cand.kind == CA.KIND_LEARNED else "retreat"),
            candidate=cand, check=chk, look=look, rank=len(proposals) + 1,
            then=then,
            predicted=(OV.predicted_contacts(chk) if learning else None),
            rollout=rollouts.get(cand.id)))
        if stop_after_first:
            break
    choices: List[OverrideChoice] = []
    if learning:
        choices = _override_choices(checks, flight_failed, look_refused,
                                    needed_posture, rest_goal, vis, region,
                                    rollouts=rollouts, rollout_refused=rollout_refused)
    return RecoveryPlan(build_proposal_set(trigger, start, proposals, refused,
                                           goal=needed_posture, mode=mode,
                                           override_choices=choices,
                                           tried=[dict(t) for t in tried] if learning else (),
                                           rollout_meta=rollout_meta),
                        proposals, checks, choices)


def _roll_out(ordered: List[CandidateCheck], checks: Sequence[CandidateCheck],
              rollout: RO.Rollout, learning: bool, refused: List[Dict[str, Any]],
              scene: SceneModel, live_poses, live_quats, backend, identity, env):
    """Roll out the passing candidates (and, in learning mode, every candidate to
    PRESENT or REST, for the override's ranking); refuse the passing ones their
    rollout refuses; rank the survivors by the rollout's object terms, then by their order, then
    by the start force relieved (D4).  Returns ``(ordered, verdicts, meta, refused_by_rollout)``."""
    from reachy_ai.tasks.recovery.check import reseat_allowance
    passing_ids = {c.candidate.id for c in ordered}
    to_roll = [c for c in ordered]
    if learning:
        to_roll += [c for c in checks if c.candidate.id not in passing_ids
                    and c.candidate.arrival_posture in OV.TARGETS]
    allowances: Dict[str, Any] = {}
    for chk in to_roll:
        if chk.candidate.contact_route == "RESEAT_REST" and chk.passed:
            try:
                a = reseat_allowance(chk, scene, live_poses=live_poses,
                                     live_quats=live_quats)
            except Exception:                         # noqa: BLE001 - no baseline, no allowance
                a = None
            if a is not None:
                allowances[chk.candidate.id] = a
    verdicts, meta = RO.run([c.candidate for c in to_roll], rollout,
                            allowances=allowances, backend=backend,
                            identity=identity, env=env)
    for c in to_roll:                                 # a candidate with no leg
        verdicts.setdefault(c.candidate.id, RO.unavailable(
            c.candidate.id, "its path has no leg to roll out"))
    keep: List[CandidateCheck] = []
    out_refused: Dict[str, RO.RolloutVerdict] = {}
    for chk in ordered:
        v = verdicts[chk.candidate.id]
        if v.refused:
            refused.append(_refused_entry(chk.candidate.id, v.failing_checks()))
            out_refused[chk.candidate.id] = v
        else:
            keep.append(chk)
    # Owner decision D4 (2026-12-01): objects touched, then the displacement, then
    # the EXISTING order (``keep`` is in it), and the start force relieved only as
    # the final tie-break.
    ranked = [c for _i, c in sorted(enumerate(keep), key=lambda ic: (
        verdicts[ic[1].candidate.id].survivor_key(ic[0]), ic[0]))]
    return ranked, verdicts, meta, out_refused


def _flight_failure(t: Mapping[str, Any]) -> Dict[str, Any]:
    """The flight check a tried kind failed, as a failing-check entry."""
    depth = t.get("stop_depth_m")
    return {"rule": "flight", "rule_name": "the contact monitor in flight",
            "pair": "|".join(str(b) for b in (t.get("stop_pair") or [])),
            "sample": None, "value_m": None if depth is None else -float(depth),
            "allowance_m": 0.0 if depth is not None else None,
            "detail": ("a %s was flown in this recovery and stopped (%s): %s"
                       % (OV.kind_group(str(t.get("kind") or "")),
                          t.get("stop_reason") or "stopped",
                          str(t.get("detail") or "")[:240]))}


def _override_choices(checks: Sequence[CandidateCheck],
                      flight_failed: Mapping[str, Mapping[str, Any]],
                      look_refused: Mapping[str, Tuple[CandidateCheck, LookPlan]],
                      needed_posture: Optional[str], rest_goal: bool, vis, region,
                      rollouts: Optional[Mapping[str, RO.RolloutVerdict]] = None,
                      rollout_refused: Optional[Mapping[str, RO.RolloutVerdict]] = None
                      ) -> List[OverrideChoice]:
    """The override's choices (§3): every FAILING candidate to PRESENT or REST
    (model check, look plan, flight check or, #248, physics rollout), best first,
    at most `OV.KEEP`, each with its predicted contacts and a look plan.

    The order (owner decision on #253, 2026-12-01): FIRST by the rollout's
    predicted contact with, and displacement of, movable objects (fewest objects
    touched, then the least displacement: `RolloutVerdict.object_key`; a choice
    with no rollout after every choice with one), then by `OV.rank_key` (fewest
    failing checks, smallest worst violation, §2.3's order)."""
    rollouts = rollouts or {}
    rollout_refused = rollout_refused or {}
    scored = []
    for chk in checks:
        cand = chk.candidate
        if cand.arrival_posture not in OV.TARGETS:
            continue
        failed_by: List[str] = []
        failing: List[Dict[str, Any]] = []
        worst = 0.0
        stop_pair = None
        if not chk.passed:
            n, worst, failing = OV.failing_summary(chk)
            failed_by.append("model")
        if cand.id in look_refused:
            failed_by.append("look")
            failing.append({"rule": "look", "rule_name": "the look", "pair": "",
                            "sample": None, "value_m": None, "allowance_m": None,
                            "detail": look_refused[cand.id][1].refusal_reason})
        if cand.id in rollout_refused:
            failed_by.append("rollout")
            failing.extend(rollout_refused[cand.id].failing_checks())
        if cand.id in flight_failed:
            t = flight_failed[cand.id]
            failed_by.append("flight")
            f = _flight_failure(t)
            failing.append(f)
            if t.get("stop_depth_m") is not None:
                worst = max(worst, float(t["stop_depth_m"]))
            stop_pair = t.get("stop_pair")
        if not failed_by:
            continue
        v = rollouts.get(cand.id)
        obj = v.object_key() if v is not None else (math.inf, math.inf)
        scored.append((obj + OV.rank_key(len(failing), worst, cand, needed_posture),
                       chk, failing, worst, tuple(failed_by), stop_pair))
    scored.sort(key=lambda x: x[0])
    out: List[OverrideChoice] = []
    for _key, chk, failing, worst, failed_by, stop_pair in scored[:OV.KEEP]:
        cand = chk.candidate
        look = (look_refused[cand.id][1] if cand.id in look_refused else
                plan_look(swept_points(cand), visibility=vis, workspace=region))
        then = ((FOLLOW_ON_TO_REST,)
                if rest_goal and cand.arrival_posture == R.POSTURE_PRESENT else ())
        out.append(OverrideChoice(cand, chk, failing, worst, failed_by,
                                  OV.predicted_contacts(chk, stop_pair=stop_pair),
                                  look, then, rollout=rollouts.get(cand.id)))
    return out




def assert_normal_set(proposal_set: Mapping[str, Any]) -> None:
    """N2: nothing adaptive is in a `normal`-mode set.  Raises AssertionError
    naming what is."""
    s = proposal_set
    for banned in ("override", "tried", "rating_required", "experience"):
        assert banned not in s, "%r in a normal set" % banned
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


def assert_learning_set(proposal_set: Mapping[str, Any]) -> None:
    """What a `learning`-mode set must be (#214a): every proposal a known kind and
    strategy with its own confirm; the override, when present, LAST and separate
    from the proposals, to PRESENT or REST only, with the second confirm's text;
    available only when no proposal is left.  Raises AssertionError."""
    s = proposal_set
    assert s["mode"] == guard.MODE_LEARNING, "the set is not learning mode"
    for p in s["proposals"]:
        assert p["kind"] in LEARNING_KINDS, "kind %r" % p["kind"]
        assert p["strategy"] in LEARNING_STRATEGIES, "strategy %r" % p["strategy"]
        assert p["confirm_required"] is True
        assert p["id"] != "override" and "override" not in p
    ov = s.get("override")
    if ov is not None:
        for c in ov["choices"]:
            assert c["arrival_posture"] in OV.TARGETS, c["arrival_posture"]
            assert c["second_confirm_text"] == OV.SECOND_CONFIRM_TEXT
            assert c["failing_count"] >= 1, "an override choice that fails nothing"
    if s["override_available"]:
        assert ov is not None and not s["proposals"], "override offered beside proposals"
