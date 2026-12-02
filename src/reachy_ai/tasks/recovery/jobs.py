"""The recovery jobs of the motion process, SDK-free (#213 stage B, design note
§2, §3, §6).

`web/motion_worker.py` owns the SDK connection; the LOGIC of what a recovery job
does lives here, with the SDK, the contact monitor and the clock handed in, so the
same code runs in the worker and in the tests.  Three jobs:

  ``run_plan``   measure the arm, call `plan.plan_recovery` and return the
                 proposal set and each proposal's path (wire form).  Moves nothing.
  ``run_look``   (the worker's `recovery_look` is SDK-bound; this module holds its
                 pure helpers) -- see `look_poses_for`.
  ``run_fly``    fly ONE confirmed proposal with `flight.RecoveryFlight`, fed by
                 the contact monitor; then, when the proposal says
                 ``then: ["LOWER_TO_REST"]``, the measured route as it is, judged by
                 its own rules.

THE MODE (#214a) travels in the job (``mode``), put there by the parent from the
session's switch; `normal` when absent.  The plan job plans the learning set only
in `learning` mode on the simulator; the flight job flies an OVERRIDE
(``override`` in the job) or a LEARNED EDGE (kind ``learned``) only in `learning`
mode (`guard.require_learning`), and refuses anything else before the SDK moves.

EVERY ENTRY POINT CALLS THE GUARD FIRST (N4): `guard.recovery_allowed(backend,
identity)`, with the backend and the simulator identity the PARENT put in the job
(the worker has no `SimulatorIdentity` of its own).  A non-simulator backend is a
refusal before the SDK is touched.  The motion worker also re-checks
`motion.safety.gate_check()` before every job.

THE FLIGHT RE-CHECKS WHAT IT IS ASKED TO FLY.  `run_fly` rebuilds the candidate
from the wire, requires the arm to be where the plan was made
(`wire.arm_matches_start`), re-checks the path with the #55 rule against the LIVE
object poses in the job, and only then builds the in-flight allowance
(`check.reseat_allowance`, a re-seat onto REST only).  A change in the board, or in
the arm, since the plan is a refusal that moves nothing.

Python 3.8 compatible.  No SDK, no sockets.
"""

from __future__ import annotations

import time
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

from reachy_ai.evaluation import contact_rules as CR
from reachy_ai.experience.models import SimulatorIdentity
from reachy_ai.motion import rig_routes as R
from reachy_ai.tasks.recovery import flight as FL
from reachy_ai.tasks.recovery import guard, wire
from reachy_ai.tasks.recovery import override as OV
from reachy_ai.tasks.recovery import monitor as MON
from reachy_ai.tasks.recovery import rollout as RO
from reachy_ai.tasks.recovery.check import (check_candidate, live_scene,
                                            reseat_allowance)
from reachy_ai.tasks.recovery.plan import FOLLOW_ON_TO_REST, plan_recovery

#: The most points the look is asked to grade in one capture, from `protocol`.
#: Restated rather than imported: `src/` never imports `native_mujoco`; a test
#: holds the two equal.
MAX_SWEPT_POINTS = 2048

Result = Dict[str, Any]


def identity_from_job(job: Mapping[str, Any]) -> Optional[SimulatorIdentity]:
    """The simulator identity the parent put in the job, or None."""
    raw = job.get("identity")
    if not isinstance(raw, Mapping):
        return None
    return SimulatorIdentity(model_sha256=str(raw.get("model_sha256") or ""),
                             scene_sha256=str(raw.get("scene_sha256") or ""),
                             backend_name=str(raw.get("backend_name") or ""))


def guard_job(job: Mapping[str, Any],
              env: Optional[Mapping[str, str]] = None) -> Optional[Result]:
    """N4: None when the job may run, else the refusal result.  Called FIRST by
    every recovery job."""
    ok, why = guard.recovery_allowed(job.get("backend"), identity_from_job(job), env)
    if ok:
        return None
    return {"status": "failed", "detail": why,
            "evidence": {"recovery_refused": True, "reason": why}}


def job_mode(job: Mapping[str, Any]) -> str:
    """The mode the parent put in the job: `learning` only when it says exactly
    that, else `normal`."""
    return guard.MODE_LEARNING if job.get("mode") == guard.MODE_LEARNING else guard.MODE_NORMAL


def _fail(detail: str, **evidence: Any) -> Result:
    return {"status": "failed", "detail": detail, "evidence": dict(evidence)}


# -- plan -----------------------------------------------------------------------

def run_plan(job: Mapping[str, Any], *, present: Mapping[str, float],
             neck: Optional[Mapping[str, float]], scene, solve=None, planner=None,
             env: Optional[Mapping[str, str]] = None,
             clock: Callable[[], float] = time.monotonic,
             rollout: Optional[RO.Rollout] = None) -> Result:
    """Plan every recovery that applies from the measured pose.  ``scene`` is the
    loaded `SceneModel`; ``planner`` (or ``solve``) is the SDK's IK; ``rollout``
    (#248) the simulator's physics rollout through the parent's link (the worker
    always passes one)."""
    refused = guard_job(job, env)
    if refused is not None:
        return refused
    hist = job.get("history") or {}
    joints = hist.get("joints") if isinstance(hist, Mapping) else None
    kw: Dict[str, Any] = {}
    if joints:
        kw.update(commanded_history=[list(q) for q in joints],
                  last_checked_index=int(hist.get("last_checked_index") or 0))
    if job.get("lift_steps_m"):
        kw["lift_steps_m"] = [float(v) for v in job["lift_steps_m"]]
    mode = job_mode(job)
    if mode == guard.MODE_LEARNING:
        kw.update(mode=mode, tried=[dict(t) for t in (job.get("tried") or [])][:8],
                  edges=[dict(e) for e in (job.get("edges") or [])][:32])
    t0 = clock()
    rp = plan_recovery(
        dict(present), scene=scene,
        trigger_code=str((job.get("trigger") or {}).get("code") or ""),
        trigger_text=str((job.get("trigger") or {}).get("text") or ""),
        planner=planner, solve=solve, backend=job.get("backend"),
        identity=identity_from_job(job), env=env,
        live_poses={k: list(v) for k, v in (job.get("live") or {}).items()},
        live_quats={k: list(v) for k, v in (job.get("live_quats") or {}).items()} or None,
        needed_posture=job.get("needed_posture"), neck=neck, rollout=rollout, **kw)
    seconds = clock() - t0
    wires = {p.id: wire.candidate_to_wire(p.candidate) for p in rp.proposals}
    looks = {p.id: _look_points(p) for p in rp.proposals}
    for c in rp.override_choices:                 # learning mode only
        wires[c.candidate.id] = wire.candidate_to_wire(c.candidate)
        if c.look is not None:
            looks[c.candidate.id] = _look_points(c)
    return {"status": "planned", "recovery": {
        "proposal_set": rp.proposal_set,
        "wires": wires,
        "look_points": looks,
        "plan_seconds": round(seconds, 2),
        "start_posture": R.posture_of(dict(present)),
        "history_used": bool(joints)}}


#: Most points of one pose the look grades.  A pose lists every point framed at it
#: (the grade needs the hiding body of the ones that stay hidden); a candidate with
#: more is graded in the first this many and the rest are reported as truncated
#: (unseen, so the candidate refuses).  Chunked into captures of MAX_SWEPT_POINTS.
MAX_LOOK_POINTS_PER_POSE = 6144


def _look_points(prop) -> Dict[str, Any]:
    """The look plan's neck poses and, per pose, the swept points to grade (every
    point framed at the pose, bounded by `MAX_LOOK_POINTS_PER_POSE`)."""
    plan = prop.look
    poses = []
    truncated = 0
    for k, pose in enumerate(plan.poses):
        pts = plan.points_to_grade(k)
        if len(pts) > MAX_LOOK_POINTS_PER_POSE:
            truncated += len(pts) - MAX_LOOK_POINTS_PER_POSE
        poses.append({"neck": pose.neck_goals(), "points": pts[:MAX_LOOK_POINTS_PER_POSE],
                      "points_total": len(pts),
                      "predicted_seen": len(pose.seen_pred)})
    return {"poses": poses, "total": plan.total,
            "unframeable": len(plan.unframeable), "unplanned": len(plan.unplanned),
            "cover": plan.cover, "predicted_seen_fraction": round(plan.predicted_seen_fraction, 4),
            "predicted_hidden": len(plan.predicted_hidden),
            "neck_margin_px": round(plan.neck_margin_px, 2), "truncated": truncated,
            "excluded_in_start_volume": int(plan.points.excluded_in_start_volume),
            "workspace": plan.workspace_record()}


# -- fly ------------------------------------------------------------------------------

class FlyIO:
    """What `run_fly` needs from the worker.  The worker's implementation is
    SDK-bound; tests subclass or duck-type it."""

    def present(self) -> Dict[str, float]:                       # pragma: no cover
        raise NotImplementedError

    def move(self, pose: Mapping[str, float], seconds: float) -> None:  # pragma: no cover
        raise NotImplementedError

    def monitor_read(self) -> Optional[Dict[str, Any]]:          # pragma: no cover
        raise NotImplementedError

    def turn_on(self) -> bool:                                   # pragma: no cover
        return True

    def lower_to_rest(self, should_abort, on_phase, move) -> List[str]:  # pragma: no cover
        raise NotImplementedError


def run_fly(job: Mapping[str, Any], io: FlyIO, *, scene,
            should_abort: Optional[Callable[[], bool]] = None,
            emit: Optional[Callable[[str], None]] = None,
            baseline=None, env: Optional[Mapping[str, str]] = None,
            clock: Callable[[], float] = time.monotonic,
            footprint: Optional[Callable[[Any], Optional[float]]] = None,
            route_check: Optional[Callable[[str, str], Tuple[bool, str]]] = None,
            rollout: Optional[RO.Rollout] = None) -> Result:
    """Fly one confirmed proposal.  See the module doc.

    ``rollout`` (#248): the simulator's physics rollout through the parent's link.
    A proposal (not the override) has its first legs rolled out AGAIN from the
    state it is about to fly from, after the board re-check and before the motors
    come on, and is refused, before anything moves, if that rollout refuses it or
    cannot run.  None (tests that do not exercise it) skips it; the worker always
    passes one."""
    refused = guard_job(job, env)
    if refused is not None:
        return refused
    phase = emit or (lambda _n: None)
    abort = should_abort or (lambda: False)
    try:
        cand = wire.candidate_from_wire(job.get("candidate") or {})
    except wire.WireError as exc:
        return _fail("the proposal I was given is not valid: %s" % exc,
                     recovery_refused=True)
    then = [str(t) for t in (job.get("then") or [])]
    if any(t != FOLLOW_ON_TO_REST for t in then):
        return _fail("I do not know the follow-on %r" % then, recovery_refused=True)
    mode = job_mode(job)
    ov = job.get("override")
    try:
        if ov is not None:
            guard.require_learning(mode, job.get("backend"), identity_from_job(job),
                                   env, what="the operator override")
        if cand.kind == "learned":
            guard.require_learning(mode, job.get("backend"), identity_from_job(job),
                                   env, what="a learned edge")
    except guard.RecoveryRefused as exc:
        return _fail(str(exc), recovery_refused=True)
    if ov is not None:
        return _run_override(job, io, cand, then, ov, scene=scene,
                             should_abort=should_abort, emit=emit, env=env,
                             clock=clock, footprint=footprint, route_check=route_check,
                             rollout=rollout)

    present = io.present()
    ok, why = wire.arm_matches_start(present, cand)
    if not ok:
        return _fail(why, recovery_refused=True, stale_plan=True,
                     start_posture=R.posture_of(present))

    live = {k: list(v) for k, v in (job.get("live") or {}).items()}
    quats = {k: list(v) for k, v in (job.get("live_quats") or {}).items()} or None
    phase("checking the path against the board as it is now")
    chk = check_candidate(cand, scene, live_poses=live, live_quats=quats)
    if not chk.passed:
        return _fail("the path no longer passes its checks: %s"
                     % "; ".join(f.detail for f in chk.verdict.failures[:2]),
                     recovery_refused=True, board_changed=True,
                     check=chk.to_dict(), start_posture=R.posture_of(present))
    allow = None
    if cand.contact_route == "RESEAT_REST":
        allow = reseat_allowance(chk, scene, baseline=baseline, live_poses=live,
                                 live_quats=quats)

    ident = identity_from_job(job)
    roll = None
    if rollout is not None:
        phase("rolling out the first legs in a copy of the simulator")
        verdicts, meta = RO.run([cand], rollout, allowances={cand.id: allow},
                                backend=job.get("backend"), identity=ident, env=env)
        v = verdicts.get(cand.id) or RO.unavailable(cand.id, "no verdict")
        roll = dict(v.summary(), run=meta)
        if v.refused:
            return _fail("the physics rollout refuses it now, so nothing moved: %s"
                         % "; ".join(r["detail"] for r in v.reasons[:2]),
                         recovery_refused=True, rollout_refused=True, rollout=roll,
                         check=chk.to_dict(), start_posture=R.posture_of(present))
    if not io.turn_on():
        return _fail("the arm's motors did not come on, so I will not command "
                     "a move it cannot make", motors_off=True)
    flight = FL.RecoveryFlight(
        move=io.move, read_joints=io.present,
        observe=lambda: MON.observation_from_window(io.monitor_read()),
        should_abort=abort, backend=job.get("backend"), identity=ident, env=env,
        reseat_allowance=allow, clock=clock)
    phase("flying %s" % cand.id)
    res = flight.fly_candidate(cand)
    out_flight = res.to_dict()
    evidence: Dict[str, Any] = {
        "recovery": {"candidate": cand.id, "strategy": cand.strategy,
                     "arrival_posture": cand.arrival_posture, "then": then,
                     "flight": out_flight, "check": chk.to_dict(),
                     "allowance": (None if allow is None else
                                   {"depth_bounds_mm": {k: round(v * 1000.0, 3)
                                                        for k, v in allow.depth_bounds_m.items()}}),
                     "start_posture": R.posture_of(present),
                     "rollout": roll,
                     "input_source": "sim_truth"}}
    if res.stop_reason == FL.STOP_ABORT:
        return {"status": "cancelled", "detail": "Stopped, and the arm holds where it is.",
                "evidence": evidence, "final_posture": res.final_posture}
    if not res.arrived:
        return {"status": "failed",
                "detail": res.detail or "the recovery flight did not arrive",
                "evidence": evidence, "final_posture": res.final_posture,
                "start_posture": R.posture_of(present),
                "stop_reason": res.stop_reason}
    follow = None
    if FOLLOW_ON_TO_REST in then:
        follow = _follow_on_lower_to_rest(job, io, scene, live, phase, abort,
                                          footprint, route_check, clock)
        evidence["recovery"]["follow_on"] = follow
        if not follow.get("ok"):
            return {"status": "failed",
                    "detail": "the arm arrived at PRESENT, but LOWER_TO_REST did "
                              "not complete: %s" % follow.get("detail"),
                    "evidence": evidence, "final_posture": follow.get("final_posture"),
                    "start_posture": R.posture_of(present)}
    return {"status": "moved", "evidence": evidence,
            "flown": [cand.id] + (follow.get("flown", []) if follow else []),
            "start_posture": R.posture_of(present),
            "final_posture": (follow or {}).get("final_posture") or res.final_posture}


def _follow_on_lower_to_rest(job, io: FlyIO, scene, live, phase, abort,
                             footprint, route_check, clock) -> Dict[str, Any]:
    """LOWER_TO_REST flown as the measured route, under that route's OWN rules:
    the route's validation in this scene, the #82 footprint check against the
    live poses, and `fly_route`'s own tracking guard.  The contact monitor RECORDS
    the flight; the existing rules for the route have no runtime stop, so what the
    monitor sees is judged afterwards under route LOWER_TO_REST (WITHDRAW) and
    reported, not made a new stop."""
    scene_name = str(job.get("scene") or "")
    if route_check is not None:
        ok, why = route_check("LOWER_TO_REST", scene_name)
        if not ok:
            return {"ok": False, "detail": why, "route": "LOWER_TO_REST",
                    "final_posture": R.posture_of(io.present())}
    if footprint is not None:
        worst = footprint(live)
        if worst is not None and worst < R.FOOTPRINT_MARGIN:
            return {"ok": False, "route": "LOWER_TO_REST",
                    "detail": ("the forearm footprint of LOWER_TO_REST is %.1f mm "
                               "from an object (margin %.1f mm)"
                               % (worst * 1000.0, R.FOOTPRINT_MARGIN * 1000.0)),
                    "footprint_worst_mm": round(worst * 1000.0, 1),
                    "final_posture": R.posture_of(io.present())}
    windows: List[Dict[str, Any]] = []

    def move(pose, seconds):
        io.move(pose, seconds)
        reply = io.monitor_read()
        pose_tag = R.posture_of(io.present())
        for c in MON.contacts_from_window(reply or {}):
            windows.append({"pair": [c.sample.body1, c.sample.body2],
                            "steps": c.sample.samples,
                            "depth_mm": round(c.sample.deepest_m * 1000.0, 3),
                            "max_force_n": c.max_force_n, "pose": pose_tag})

    phase("lowering to REST")
    t0 = clock()
    try:
        flown = io.lower_to_rest(abort, phase, move)
        err = None
    except Exception as exc:                              # noqa: BLE001 - a result, not a crash
        flown, err = [], "%s: %s" % (exc.__class__.__name__, exc)
    judged: List[Dict[str, Any]] = []
    for w in windows:
        s = CR.ContactSample(w["pair"][0], w["pair"][1], CR.Phase.WITHDRAW,
                             w["pose"], w["steps"], w["depth_mm"] / 1000.0,
                             "LOWER_TO_REST")
        j = CR.judge(s)
        if j is not None:
            judged.append(dict(w, allowed=j.allowed, why=j.why[:100]))
    final = R.posture_of(io.present())
    return {"ok": err is None and final == R.POSTURE_REST, "route": "LOWER_TO_REST",
            "flown": list(flown), "error": err, "final_posture": final,
            "detail": err or ("" if final == R.POSTURE_REST else
                              "posture_of says %s, not rest" % final),
            "contacts": judged,
            "disallowed": [j for j in judged if not j["allowed"]],
            "seconds": round(clock() - t0, 2), "input_source": "sim_truth"}


# -- the operator override (#214a, design note §3) -----------------------------------

def _run_override(job, io: FlyIO, cand, then, ov: Mapping[str, Any], *, scene,
                  should_abort, emit, env, clock, footprint, route_check,
                  rollout: Optional[RO.Rollout] = None) -> Result:
    """Fly the override the operator confirmed twice.  The path is re-checked
    against the board as it is NOW, and the flight refuses before anything moves
    if a check fails that the operator did not accept (a pair outside the
    accepted ``signature``) or the arm moved since the plan.  The predicted
    contacts the operator accepted are recorded rather than stopping the flight;
    any other contact, a tracking departure and stale feedback still stop it.

    ``rollout`` (#248b, owner decision D1): the override is rolled out afresh from
    the state it will fly from, after the board re-check and before the motors come
    on.  What it accepts in flight is the MODEL's predicted pairs plus that
    rollout's, a rollout-predicted pair only within its bounds
    (`rollout.accepted_set`).  If the fresh rollout predicts a pair or a moved
    object the card did not show (``override["shown"]``, what the operator saw at
    the second confirm) nothing flies: the job returns ``reconfirm`` with the new
    prediction, for a new second confirm.  A rollout that cannot run flies nothing
    either.  The rollout's own refusals (rules 1-5) do not stop the override: it is
    flown despite them."""
    phase = emit or (lambda _n: None)
    abort = should_abort or (lambda: False)
    if cand.arrival_posture not in OV.TARGETS:
        return _fail("the override goes to PRESENT or REST only", recovery_refused=True)
    present = io.present()
    ok, why = wire.arm_matches_start(present, cand)
    if not ok:
        return _fail(why, recovery_refused=True, stale_plan=True,
                     start_posture=R.posture_of(present))
    accepted_sig = set(str(x) for x in (ov.get("signature") or []))
    live = {k: list(v) for k, v in (job.get("live") or {}).items()}
    quats = {k: list(v) for k, v in (job.get("live_quats") or {}).items()} or None
    phase("checking the override's path against the board as it is now")
    chk = check_candidate(cand, scene, live_poses=live, live_quats=quats)
    now = set(OV.signature(chk.failing_checks()))
    new_checks = sorted(now - accepted_sig)
    if new_checks:
        return _fail("the override's consequences changed since it was confirmed: "
                     "%s now fails as well, so I will not fly it" % ", ".join(new_checks[:3]),
                     recovery_refused=True, board_changed=True, check=chk.to_dict(),
                     start_posture=R.posture_of(present))
    predicted = []
    for p in ov.get("predicted_contacts") or []:
        bodies = p.get("bodies") if isinstance(p, Mapping) else p
        if isinstance(bodies, (list, tuple)) and len(bodies) == 2:
            predicted.append((str(bodies[0]), str(bodies[1])))
    model_pairs = [{"bodies": [a, b]} for a, b in predicted]
    roll = None
    accepted = RO.accepted_set(model_pairs, None)
    shown = {"pairs": [list(p) for p in predicted]
             + [list(p) for p in ((ov.get("shown") or {}).get("pairs") or [])],
             "objects": list((ov.get("shown") or {}).get("objects") or [])}
    if rollout is not None:
        phase("rolling out the override's first legs in a copy of the simulator")
        verdicts, meta = RO.run([cand], rollout, backend=job.get("backend"),
                                identity=identity_from_job(job), env=env)
        v = verdicts.get(cand.id) or RO.unavailable(cand.id, "no verdict")
        roll = dict(v.summary(), run=meta)
        if not v.available:
            return _fail("the physics rollout could not run, so I will not fly the "
                         "override on a prediction I cannot check: %s"
                         % "; ".join(r["detail"] for r in v.reasons[:1]),
                         recovery_refused=True, rollout_unavailable=True, rollout=roll,
                         check=chk.to_dict(), start_posture=R.posture_of(present))
        accepted = RO.accepted_set(model_pairs, roll)
        new = RO.unshown(shown, roll)
        if new["pairs"] or new["objects"]:
            bits = ["the contact %s" % "-".join(p) for p in new["pairs"]]
            bits += ["%s moved" % o for o in new["objects"]]
            return _fail("the fresh rollout predicts what the card did not show (%s), "
                         "so nothing moved: confirm again with the new prediction"
                         % "; ".join(bits[:4]),
                         recovery_refused=True, reconfirm=True, new_prediction=new,
                         accepted_set=accepted, shown=shown, rollout=roll,
                         check=chk.to_dict(), start_posture=R.posture_of(present))
    bounds = [{"bodies": a["bodies"], "max_depth_m": a["bound_depth_m"],
               "max_force_n": a["bound_force_n"]}
              for a in accepted if a["source"] == RO.SOURCE_ROLLOUT]
    if not io.turn_on():
        return _fail("the arm's motors did not come on, so I will not command "
                     "a move it cannot make", motors_off=True)
    phase("flying the override %s" % cand.id)
    res = FL.fly_override(
        cand.points, mode=job_mode(job), arrival_posture=cand.arrival_posture,
        predicted_contacts=predicted, move=io.move, read_joints=io.present,
        observe=lambda: MON.observation_from_window(io.monitor_read()),
        should_abort=abort, backend=job.get("backend"),
        identity=identity_from_job(job), env=env,
        contact_route=cand.contact_route, candidate_id=cand.id, clock=clock,
        rollout_bounds=bounds)
    out_flight = res.to_dict()
    evidence: Dict[str, Any] = {
        "recovery": {"candidate": cand.id, "strategy": "override",
                     "overridden_strategy": cand.strategy,
                     "arrival_posture": cand.arrival_posture, "then": then,
                     "flight": out_flight, "check": chk.to_dict(),
                     "override": {"accepted_signature": sorted(accepted_sig),
                                  "predicted_contacts": [list(p) for p in predicted],
                                  "failing_now": sorted(now),
                                  # #248b (D1): what the flight accepted, from where,
                                  # and the bounds of each rollout-predicted pair
                                  "accepted_set": accepted,
                                  "acceptance": RO.acceptance_bounds(),
                                  "shown": shown},
                     "rollout": roll,
                     "consequences": OV.consequences(out_flight),
                     "start_posture": R.posture_of(present),
                     "input_source": "sim_truth"}}
    if res.stop_reason == FL.STOP_ABORT:
        return {"status": "cancelled", "detail": "Stopped, and the arm holds where it is.",
                "evidence": evidence, "final_posture": res.final_posture}
    if not res.arrived:
        return {"status": "failed",
                "detail": res.detail or "the override flight did not arrive",
                "evidence": evidence, "final_posture": res.final_posture,
                "start_posture": R.posture_of(present), "stop_reason": res.stop_reason}
    follow = None
    if FOLLOW_ON_TO_REST in then:
        follow = _follow_on_lower_to_rest(job, io, scene, live, phase, abort,
                                          footprint, route_check, clock)
        evidence["recovery"]["follow_on"] = follow
        if not follow.get("ok"):
            return {"status": "failed",
                    "detail": "the override arrived at PRESENT, but LOWER_TO_REST did "
                              "not complete: %s" % follow.get("detail"),
                    "evidence": evidence, "final_posture": follow.get("final_posture"),
                    "start_posture": R.posture_of(present)}
    return {"status": "moved", "evidence": evidence,
            "flown": [cand.id] + (follow.get("flown", []) if follow else []),
            "start_posture": R.posture_of(present),
            "final_posture": (follow or {}).get("final_posture") or res.final_posture}
