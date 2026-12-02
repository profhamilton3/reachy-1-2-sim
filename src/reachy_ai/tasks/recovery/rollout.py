"""The physics rollout of a recovery candidate's first legs: the request, the
refusal and the ranking (#248).

The model check (#55, §2.2) judges a path in the kinematic model.  The evidence of
#247 is that physics disagrees at the start: a retreat the model said was lifting
pressed its REST support pair harder in its first leg, and the flight's monitor
stopped it.  So before a candidate is offered, and again before it flies, its
first `ROLLOUT_LEGS` legs are flown in a COPY of the simulator's current state
(`native_mujoco/rollout.py`, the read-only ``rollout`` message): the same physics,
the same legs, speed, gripper and command profile as the flight, measured with
the flight's contact monitor.  The live simulation is not stepped.

THE ROLLOUT ONLY ADDS REFUSALS (owner decision 2026-12-01).  The kinematic checks
stay as they are; no threshold changes.  A candidate the model check refused is
never let through by its rollout.  A candidate is REFUSED when, in its rollout:

  1. ``rollout_start_contact``: a START CONTACT gets deeper or presses harder.  The
     start contacts are the pairs in the start window (`ROLLOUT_HOLD_S` with the
     goals unchanged); a start value is the pair's maximum there (``deepest_m``,
     ``max_force_n``: what it does before anything moves).  A leg window in which
     the pair's ``deepest_m`` or ``max_force_n`` exceeds its start value is an
     increase.  The pair has cleared at the first window it is absent from; if it
     comes back it is a new contact (rule 2);
  2. ``rollout_new_contact``: a NEW contact (not in the start window, or back
     after clearing) that the existing rules do not allow: judged by the flight's
     own judge (`flight.judge_recorded`: `contact_rules` under `Phase.RECOVER`
     with the posture and the candidate's contact route, and, for a REST re-seat,
     its in-flight allowance with the depth bound and the force cap);
  3. ``rollout_object_moved``: a tracked object moves more than
     `rig_routes.OBJECT_DRIFT_TOL` from where it was at the end of the start
     window;
  4. ``rollout_incomplete``: the rollout did not cover its legs (the simulated
     bound `ROLLOUT_MAX_SIM_S` or the wall budget `ROLLOUT_BUDGET_S`), or it could
     not run at all (no simulator link, a server without the capability, an error
     reply).  Not knowing is not passing;
  5. ``rollout_flight_stop`` (rule version 2, owner decision D2 on PR #254): the
     flight's own verdict on the same windows (``predicted_flight_stop``: the first
     stop `RecoveryFlight` would make, by any of its rules: a start exemption
     broken, the pad force cap, the 0.2 mm object-moved limit, a leg that does not
     converge) is a stop.  A flight the rollout predicts will stop is not offered.

In learning mode every refusal, this one too, leaves the candidate among the
override's choices, as one failing check (§3).

WHAT THE ROLLOUT ALSO GIVES THE OVERRIDE (owner decision D1): the pairs it predicts
(``pairs``: every pair in the start window and every leg window, with its deepest
penetration and largest force), from which the override's flight accepts a
rollout-predicted pair only within `ROLLOUT_ACCEPT_DEPTH_M` and
`ROLLOUT_ACCEPT_FORCE_FACTOR` of those numbers (`accepted_set`), and the test of
whether a fresh rollout predicts anything the card did not show (`unshown`).

THE RANKING.  Surviving candidates are ranked by fewest movable objects touched, then
the least displacement of any of them (to 0.1 mm), then the EXISTING order (§2.3 and
the owner's goal order), and only then, as the last tie-break, the largest relief of
the start contacts' force (the sum, over the start pairs, of the start force less
the pair's force in the last leg window, to 0.1 N): owner decision D4, 2026-12-01
(`RolloutVerdict.survivor_key`).  The override's choices
(learning mode, §3, decision on #253) are ranked FIRST by the same two object terms
and then by the current keys (fewest failing checks, smallest worst violation,
§2.3's order).  A movable object is a tracked object (a free body the simulator
reports a position for).

Pure: no SDK, no sockets; the request goes through a callable the caller hands
in.  Python 3.8 compatible.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

from reachy_ai.motion import rig_routes as R
from reachy_ai.tasks import recovery_defaults as D
from reachy_ai.tasks.recovery import flight as FL

#: The version of the rollout's refusal rule, recorded with every verdict.  Not a
#: tunable; bumped in the same change as anything that alters what it refuses.
ROLLOUT_RULE_VERSION = 2

#: The SDK's `goto` samples its trajectory at 100 Hz (`reachy_sdk.trajectory`,
#: ``sampling_freq=100``) and the bridge forwards the latest goal every 20 ms
#: (`mujoco_remote_backend`, ``asyncio.sleep(0.02)``).  Facts of the command path,
#: not tunables.
SDK_SAMPLE_PERIOD_S = 0.01
BRIDGE_COMMAND_PERIOD_S = 0.02

#: The flight's re-stream passes (`RecoveryFlight` defaults), restated for the
#: request; a test holds them equal.
FLIGHT_RETRIES = 5
FLIGHT_SETTLE_PASS_S = 0.8

#: Ranking resolution: displacements and force reliefs closer than these rank
#: equal (numerical noise of a resting contact must not reorder candidates).
DISPLACEMENT_RESOLUTION_M = 1e-4
RELIEF_RESOLUTION_N = 0.1

#: The comparison margin of rule 1, the flight's own (`flight._start_pair_problem`).
EPS = 1e-12

RULE_START = "rollout_start_contact"
RULE_NEW = "rollout_new_contact"
RULE_OBJECT = "rollout_object_moved"
RULE_INCOMPLETE = "rollout_incomplete"
RULE_FLIGHT_STOP = "rollout_flight_stop"

#: Where an accepted pair comes from (`accepted_set`).
SOURCE_MODEL = "model"
SOURCE_ROLLOUT = "rollout"
SOURCE_BOTH = "model+rollout"

#: The most candidates one request carries (`protocol.MAX_ROLLOUT_CANDIDATES`,
#: restated: `src/` never imports `native_mujoco`; a test holds them equal).
MAX_CANDIDATES = 24

Rollout = Callable[[Dict[str, Any], float], Optional[Mapping[str, Any]]]


def legs_of(candidate: Any, n_legs: Optional[int] = None) -> List[FL.FlightLeg]:
    """The candidate's first ``n_legs`` flight legs (default `ROLLOUT_LEGS`)."""
    n = D.ROLLOUT_LEGS if n_legs is None else int(n_legs)
    return FL.split_legs(candidate.points)[:max(0, n)]


def request_for(candidates: Sequence[Any], n_legs: Optional[int] = None
                ) -> Dict[str, Any]:
    """The ``rollout`` request for ``candidates`` (at most `MAX_CANDIDATES`; a
    candidate with no leg is left out)."""
    out = []
    for c in candidates[:MAX_CANDIDATES]:
        legs = legs_of(c, n_legs)
        if legs:
            out.append({"id": c.id, "legs": [
                {"pose": {k: round(float(v), 6) for k, v in leg.pose.items()},
                 "seconds": round(float(leg.seconds), 6)} for leg in legs]})
    return {"candidates": out, "hold_s": D.ROLLOUT_HOLD_S,
            "sample_period_s": SDK_SAMPLE_PERIOD_S,
            "command_period_s": BRIDGE_COMMAND_PERIOD_S,
            "track_tol_deg": R.TRACK_TOL, "gross_joints": list(R.GROSS_JOINTS),
            "retries": FLIGHT_RETRIES, "settle_pass_s": FLIGHT_SETTLE_PASS_S,
            "max_sim_s": D.ROLLOUT_MAX_SIM_S, "budget_s": D.ROLLOUT_BUDGET_S}


def timeout_for(request: Mapping[str, Any]) -> float:
    """How long to wait for a reply: every candidate's wall budget, plus a margin
    for the copy, the queue and the link."""
    n = len(request.get("candidates") or ())
    return n * float(request.get("budget_s") or D.ROLLOUT_BUDGET_S) + 10.0


def _pair_key(p: Mapping[str, Any]) -> str:
    return "%s|%s" % (p.get("body1"), p.get("body2"))


def _dist(a: Sequence[float], b: Sequence[float]) -> float:
    return math.sqrt(sum((float(x) - float(y)) ** 2 for x, y in zip(a, b)))


@dataclass
class RolloutVerdict:
    """One candidate's rollout, judged."""

    candidate_id: str
    available: bool = True
    refused: bool = False
    reasons: List[Dict[str, Any]] = field(default_factory=list)
    legs_requested: int = 0
    legs_rolled: int = 0
    complete: bool = False
    server_stop: Optional[Dict[str, Any]] = None
    predicted_flight_stop: Optional[Dict[str, Any]] = None
    start_contacts: List[Dict[str, Any]] = field(default_factory=list)
    new_contacts: List[Dict[str, Any]] = field(default_factory=list)
    object_contacts: List[str] = field(default_factory=list)
    displacement_m: Dict[str, float] = field(default_factory=dict)
    max_displacement_m: float = 0.0
    start_force_relief_n: float = 0.0
    windows: List[Dict[str, Any]] = field(default_factory=list)
    #: Every pair the rollout saw (start window and legs), by sorted-body key.
    pairs: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    sim_s: float = 0.0
    wall_s: float = 0.0
    state_sha256: str = ""
    request_sha256: str = ""
    sim_step: int = 0
    scene_revision: str = ""

    # -- ranking -------------------------------------------------------------

    def object_key(self) -> Tuple[float, float]:
        """(movable objects touched, their worst displacement to 0.1 mm); an
        unavailable rollout ranks after every available one."""
        if not self.available:
            return (math.inf, math.inf)
        return (float(len(self.object_contacts)),
                float(round(self.max_displacement_m / DISPLACEMENT_RESOLUTION_M)))

    def rank_key(self) -> Tuple[float, float, float]:
        """A surviving candidate's rollout key: the object terms, then the most
        start-force relief (to 0.1 N)."""
        return self.object_key() + (-float(round(self.start_force_relief_n
                                                  / RELIEF_RESOLUTION_N)),)

    def survivor_key(self, position: int) -> Tuple[float, float, int, int]:
        """A SURVIVING candidate's ranking key (owner decision D4): the object terms,
        then its position in the existing order (``position``), and only then the
        start-force relief, to 0.1 N, as the last tie-break."""
        return self.object_key() + (int(position), -int(round(
            self.start_force_relief_n / RELIEF_RESOLUTION_N)))

    # -- the plan's shape ----------------------------------------------------

    def failing_checks(self) -> List[Dict[str, Any]]:
        """The refusal reasons as failing-check entries (the plan's shape)."""
        return [{"rule": r["rule"], "rule_name": "the physics rollout",
                 "pair": r.get("pair", ""), "sample": r.get("leg"),
                 "value_m": r.get("value_m"), "allowance_m": r.get("allowance_m"),
                 "detail": r["detail"]} for r in self.reasons]

    def summary(self) -> Dict[str, Any]:
        """The record and the card: everything but the raw windows."""
        return {"rule_version": ROLLOUT_RULE_VERSION, "available": self.available,
                "refused": self.refused, "reasons": [dict(r) for r in self.reasons],
                "legs_requested": self.legs_requested, "legs_rolled": self.legs_rolled,
                "complete": self.complete, "server_stop": self.server_stop,
                "predicted_flight_stop": self.predicted_flight_stop,
                "start_contacts": [dict(c) for c in self.start_contacts],
                "new_contacts": [dict(c) for c in self.new_contacts],
                "object_contacts": list(self.object_contacts),
                "max_displacement_mm": round(self.max_displacement_m * 1000.0, 3),
                "displacement_mm": {k: round(v * 1000.0, 3)
                                    for k, v in sorted(self.displacement_m.items())
                                    if v >= DISPLACEMENT_RESOLUTION_M},
                "start_force_relief_n": round(self.start_force_relief_n, 4),
                "pairs": [dict(p) for _k, p in sorted(self.pairs.items())],
                "rank_key": (list(self.rank_key()) if self.available else None),
                "sim_s": self.sim_s, "wall_s": self.wall_s,
                "state_sha256": self.state_sha256, "request_sha256": self.request_sha256,
                "sim_step": self.sim_step, "scene_revision": self.scene_revision,
                "input_source": "sim_truth"}

    def to_dict(self) -> Dict[str, Any]:
        d = self.summary()
        d["windows"] = [dict(w) for w in self.windows]
        return d


def object_key_of(summary: Optional[Mapping[str, Any]]) -> Tuple[float, float]:
    """`RolloutVerdict.object_key` from a recorded summary (the panel ranks the
    override's choices from the set's JSON); no rollout ranks last."""
    key = (summary or {}).get("rank_key") if isinstance(summary, Mapping) else None
    if not summary or not summary.get("available") or not key:
        return (math.inf, math.inf)
    return (float(key[0]), float(key[1]))


def unavailable(candidate_id: str, why: str) -> RolloutVerdict:
    """A candidate whose rollout could not run: refused (rule 4)."""
    v = RolloutVerdict(candidate_id, available=False, refused=True)
    v.reasons.append({"rule": RULE_INCOMPLETE, "leg": None, "pair": "",
                      "detail": "the physics rollout could not run: %s" % why})
    return v


def _window_record(w: Mapping[str, Any]) -> Dict[str, Any]:
    """A window as recorded: its pairs and pad force, no object table."""
    return {"leg": w.get("leg"), "steps": w.get("steps"),
            "restreams": w.get("restreams"),
            "worst_gross_error_deg": w.get("worst_gross_error_deg"),
            "pad_force_n": w.get("pad_force_n"),
            "pairs": [{k: p.get(k) for k in ("body1", "body2", "steps", "deepest_m",
                                              "max_force_n", "last_depth_m",
                                              "last_force_n")}
                      for p in (w.get("pairs") or ())]}


def judge(candidate: Any, result: Mapping[str, Any], *,
          reply: Optional[Mapping[str, Any]] = None,
          allowance: Any = None, backend: Optional[str] = None,
          identity: Any = None, env: Optional[Mapping[str, str]] = None
          ) -> RolloutVerdict:
    """Judge one candidate's entry of a ``rollout_result`` (see the module doc).
    ``allowance``: the REST re-seat's in-flight allowance
    (`check.reseat_allowance`), when the candidate has one."""
    meta = reply or {}
    v = RolloutVerdict(candidate.id,
                       legs_requested=int(result.get("legs_requested") or 0),
                       complete=bool(result.get("complete")),
                       server_stop=(dict(result["stop"]) if result.get("stop") else None),
                       sim_s=float(result.get("sim_s") or 0.0),
                       wall_s=float(result.get("wall_s") or 0.0),
                       state_sha256=str(meta.get("state_sha256") or ""),
                       request_sha256=str(meta.get("request_sha256") or ""),
                       sim_step=int(meta.get("sim_step") or 0),
                       scene_revision=str(meta.get("scene_revision") or ""))
    start = result.get("start") or {}
    legs = list(result.get("legs") or [])
    v.legs_rolled = len(legs)
    v.windows = [_window_record(w) for w in legs]
    movable = set((start.get("objects") or {}).keys())

    # Rule 4: the rollout covered its legs (a leg that does not converge is the
    # flight's own stop, predicted below, and the rollout ends there complete).
    if not v.complete:
        stop = v.server_stop or {}
        v.reasons.append({"rule": RULE_INCOMPLETE, "leg": stop.get("leg"), "pair": "",
                          "detail": "the physics rollout did not cover its legs: %s"
                                    % (stop.get("detail") or "no reason given")})

    # Rule 1: the start contacts.
    starts: Dict[str, Dict[str, Any]] = {}
    for p in start.get("pairs") or ():
        starts[_pair_key(p)] = {"pair": _pair_key(p),
                                "start_depth_m": float(p.get("deepest_m") or 0.0),
                                "start_force_n": float(p.get("max_force_n") or 0.0),
                                "max_depth_m": 0.0, "max_force_n": 0.0,
                                "cleared_at_leg": None, "increased_at_leg": None,
                                "last_force_n": None}
    cleared: Dict[str, int] = {}
    for k, w in enumerate(legs):
        present = {_pair_key(p): p for p in (w.get("pairs") or ())}
        for key, st in starts.items():
            if key in cleared:
                continue
            p = present.get(key)
            if p is None:
                cleared[key] = k
                st["cleared_at_leg"] = k
                continue
            depth, force = float(p.get("deepest_m") or 0.0), float(p.get("max_force_n") or 0.0)
            st["max_depth_m"] = max(st["max_depth_m"], depth)
            st["max_force_n"] = max(st["max_force_n"], force)
            if st["increased_at_leg"] is None and (
                    depth > st["start_depth_m"] + EPS or force > st["start_force_n"] + EPS):
                st["increased_at_leg"] = k
                v.reasons.append({
                    "rule": RULE_START, "leg": k, "pair": key,
                    "value_m": -depth, "allowance_m": -st["start_depth_m"],
                    "detail": ("the start contact %s gets worse in leg %d of the "
                               "rollout: %.3f mm and %.3f N, from %.3f mm and %.3f N "
                               "at the start" % (key, k, depth * 1000.0, force,
                                                 st["start_depth_m"] * 1000.0,
                                                 st["start_force_n"]))})
    for key, st in starts.items():
        last = {_pair_key(p): p for p in ((legs[-1].get("pairs") or ()) if legs else ())}
        p = last.get(key) if key not in cleared else None
        st["last_force_n"] = float(p.get("max_force_n") or 0.0) if p else 0.0
        v.start_force_relief_n += st["start_force_n"] - st["last_force_n"]
    v.start_contacts = [dict(st) for st in starts.values()]
    _collect_pairs(v, start, legs)

    # Rule 2 (and the predicted flight stop): the flight's own judge.
    rec = FL.judge_recorded(
        legs, start=start, seconds=[float(w.get("seconds") or 0.0) for w in legs],
        contact_route=candidate.contact_route,
        retreat=bool(getattr(candidate, "is_retreat", False)),
        candidate_id=candidate.id, arrival_posture=candidate.arrival_posture,
        reseat_allowance=allowance, backend=backend, identity=identity, env=env)
    flagged: set = set()
    for e in rec.contacts:
        con = e.get("contact") or {}
        key = "%s|%s" % (con.get("body1"), con.get("body2"))
        leg = int(e.get("leg") or 0)
        is_new = key not in starts or (key in cleared and leg >= cleared[key])
        if not is_new or e.get("allowed") or key in flagged:
            continue
        flagged.add(key)
        entry = {"pair": key, "leg": leg, "depth_m": float(con.get("deepest_m") or 0.0),
                 "max_force_n": e.get("max_force_n"), "why": str(e.get("why") or "")[:200]}
        v.new_contacts.append(entry)
        v.reasons.append({
            "rule": RULE_NEW, "leg": leg, "pair": key,
            "value_m": -entry["depth_m"], "allowance_m": 0.0,
            "detail": ("the rollout makes a new contact %s in leg %d that the rules "
                       "do not allow (%s)" % (key, leg, entry["why"][:160]))})
    stop = None
    if rec.stopped:
        stop = {"reason": rec.stop_reason, "leg": rec.legs_flown - 1,
                "detail": rec.detail[:400]}
    if v.server_stop and v.server_stop.get("reason") == "not_converged":
        sleg = int(v.server_stop.get("leg") or 0)
        if stop is None or sleg < stop["leg"]:
            stop = {"reason": FL.STOP_NOT_CONVERGED, "leg": sleg,
                    "detail": str(v.server_stop.get("detail") or "")[:400]}
    v.predicted_flight_stop = stop
    if stop is not None:                                  # rule 5 (version 2)
        v.reasons.append({
            "rule": RULE_FLIGHT_STOP, "leg": stop.get("leg"), "pair": "",
            "detail": ("the flight would stop in leg %s of the rollout (%s): %s"
                       % (stop.get("leg"), stop.get("reason"),
                          str(stop.get("detail") or "")[:200]))})

    # Rule 3 and the ranking's object terms.
    base = {k: tuple(float(x) for x in pos)
            for k, pos in (start.get("objects") or {}).items()}
    for k, w in enumerate(legs):
        for oid, pos in (w.get("objects") or {}).items():
            if oid in base:
                d = _dist(pos, base[oid])
                if d > v.displacement_m.get(oid, 0.0):
                    v.displacement_m[oid] = d
        for p in w.get("pairs") or ():
            if p.get("body2") in movable and p.get("body2") not in v.object_contacts:
                v.object_contacts.append(str(p.get("body2")))
    v.object_contacts.sort()
    v.max_displacement_m = max(v.displacement_m.values(), default=0.0)
    for oid, d in sorted(v.displacement_m.items()):
        if d > R.OBJECT_DRIFT_TOL:
            v.reasons.append({
                "rule": RULE_OBJECT, "leg": None, "pair": oid,
                "value_m": d, "allowance_m": R.OBJECT_DRIFT_TOL,
                "detail": ("the rollout moves %s %.1f mm, beyond the %.1f mm drift "
                           "tolerance" % (oid, d * 1000.0, R.OBJECT_DRIFT_TOL * 1000.0))})
    v.refused = bool(v.reasons)
    return v


def _collect_pairs(v: RolloutVerdict, start: Mapping[str, Any],
                   legs: Sequence[Mapping[str, Any]]) -> None:
    """Every pair of the start window and the leg windows, with the largest depth
    and force it had in any of them (the numbers the override's bounds are made
    of), where it first appeared and whether it was already in contact at the start."""
    for k, w in [(-1, start)] + list(enumerate(legs)):
        for p in w.get("pairs") or ():
            bodies = sorted((str(p.get("body1")), str(p.get("body2"))))
            key = "|".join(bodies)
            e = v.pairs.setdefault(key, {
                "key": key, "bodies": bodies, "deepest_m": 0.0, "max_force_n": 0.0,
                "first_leg": k, "in_start_window": k < 0})
            e["deepest_m"] = max(e["deepest_m"], float(p.get("deepest_m") or 0.0))
            e["max_force_n"] = max(e["max_force_n"], float(p.get("max_force_n") or 0.0))


def _bodies_key(bodies: Sequence[Any]) -> Tuple[str, str]:
    a, b = sorted(str(x) for x in bodies)
    return (a, b)


def accepted_set(model_pairs: Iterable[Mapping[str, Any]],
                 rollout: Optional[Mapping[str, Any]]) -> List[Dict[str, Any]]:
    """The pairs an override's flight accepts (owner decision D1): the MODEL's
    predicted pairs (``model_pairs``: `override.predicted_contacts` entries, each
    with ``bodies``), accepted as before, plus the ROLLOUT's (``rollout``: a
    `RolloutVerdict.summary`), each accepted only within its bounds: depth at most
    its rollout depth + `ROLLOUT_ACCEPT_DEPTH_M`, force at most its rollout force x
    `ROLLOUT_ACCEPT_FORCE_FACTOR`.  A pair BOTH predict stays the model's unbounded
    acceptance (source ``model+rollout``).  A rollout that did not run adds none.
    Sorted by bodies."""
    out: Dict[Tuple[str, str], Dict[str, Any]] = {}
    for m in model_pairs or ():
        bodies = m.get("bodies") if isinstance(m, Mapping) else m
        if not isinstance(bodies, (list, tuple)) or len(bodies) != 2:
            continue
        key = _bodies_key(bodies)
        out[key] = {"bodies": list(key), "source": SOURCE_MODEL,
                    "bound_depth_m": None, "bound_force_n": None,
                    "rollout_deepest_m": None, "rollout_max_force_n": None}
    if isinstance(rollout, Mapping) and rollout.get("available"):
        for p in rollout.get("pairs") or ():
            key = _bodies_key(p.get("bodies") or ())
            if len(key) != 2:
                continue
            deepest, force = float(p.get("deepest_m") or 0.0), float(p.get("max_force_n") or 0.0)
            cur = out.get(key)
            if cur is not None:                           # both predict it
                cur["source"] = SOURCE_BOTH
                cur["rollout_deepest_m"], cur["rollout_max_force_n"] = deepest, force
                continue
            out[key] = {"bodies": list(key), "source": SOURCE_ROLLOUT,
                        "bound_depth_m": deepest + D.ROLLOUT_ACCEPT_DEPTH_M,
                        "bound_force_n": force * D.ROLLOUT_ACCEPT_FORCE_FACTOR,
                        "rollout_deepest_m": deepest, "rollout_max_force_n": force}
    return [out[k] for k in sorted(out)]


def acceptance_bounds() -> Dict[str, float]:
    """The two numbers of a rollout-predicted pair's acceptance, as the card and the
    records show them."""
    return {"depth_m": D.ROLLOUT_ACCEPT_DEPTH_M,
            "force_factor": D.ROLLOUT_ACCEPT_FORCE_FACTOR}


def unshown(shown: Optional[Mapping[str, Any]], fresh: Optional[Mapping[str, Any]]
            ) -> Dict[str, List[Any]]:
    """What a fresh rollout (a `RolloutVerdict.summary`) predicts that the card did
    not show: the pairs (``shown["pairs"]``: body pairs, the model's and the plan's
    rollout's) and the moved objects (``shown["objects"]``: ids; a displacement under
    `DISPLACEMENT_RESOLUTION_M` is not a move) it lacks.  Owner decision D1: any
    such pair or object sends the operator back to the card for a new second
    confirm."""
    shown = shown or {}
    seen_pairs = {_bodies_key(p) for p in (shown.get("pairs") or ())
                  if isinstance(p, (list, tuple)) and len(p) == 2}
    seen_objs = {str(o) for o in (shown.get("objects") or ())}
    fresh = fresh or {}
    pairs = sorted({_bodies_key(p.get("bodies") or ()) for p in (fresh.get("pairs") or ())}
                   - seen_pairs)
    objs = sorted(set(str(o) for o in (fresh.get("displacement_mm") or {})) - seen_objs)
    return {"pairs": [list(p) for p in pairs], "objects": objs}


def board_warning(rollout: Optional[Mapping[str, Any]]) -> Dict[str, Any]:
    """The override card's warning line (owner decision E2, PR #257): the objects a
    choice's rollout (a `RolloutVerdict.summary`) predicts moving MORE than
    `rig_routes.OBJECT_DRIFT_TOL`, strictly (a move of exactly the tolerance is not
    over it).  NOT a bound: a choice over the tolerance is still offered (the
    displacement ranking already prefers one within it, and a hard bound would leave
    the arm stuck where every choice exceeds it).  A rollout that did not run
    predicts nothing, and says nothing either way.

    ``{"predicted_board_disturbed": bool, "objects": [{"object", "displacement_mm"}],
    "tolerance_mm": float, "line": "predicted to disturb the board: <object> <mm>"
    (``; `` between objects, "" when none)}``."""
    tol_mm = R.OBJECT_DRIFT_TOL * 1000.0
    over: List[Dict[str, Any]] = []
    if isinstance(rollout, Mapping) and rollout.get("available"):
        for k, mm in sorted((rollout.get("displacement_mm") or {}).items()):
            if float(mm) > tol_mm:
                over.append({"object": str(k), "displacement_mm": float(mm)})
    line = ("predicted to disturb the board: "
            + "; ".join("%s %.1f mm" % (o["object"], o["displacement_mm"]) for o in over)
            if over else "")
    return {"predicted_board_disturbed": bool(over), "objects": over,
            "tolerance_mm": tol_mm, "line": line}


def judge_reply(candidates: Sequence[Any], reply: Optional[Mapping[str, Any]], *,
                allowances: Optional[Mapping[str, Any]] = None,
                backend: Optional[str] = None, identity: Any = None,
                env: Optional[Mapping[str, str]] = None) -> Dict[str, RolloutVerdict]:
    """Every candidate's verdict from one reply.  A missing or failed reply, or a
    candidate the reply does not cover, is an unavailable rollout (refused)."""
    out: Dict[str, RolloutVerdict] = {}
    if not isinstance(reply, Mapping) or reply.get("ok") is False:
        why = (str(reply.get("error") or "the simulator refused it")
               if isinstance(reply, Mapping) else "no answer from the simulator")
        return {c.id: unavailable(c.id, why) for c in candidates}
    by_id = {str(r.get("id")): r for r in (reply.get("candidates") or ())
             if isinstance(r, Mapping)}
    for c in candidates:
        r = by_id.get(c.id)
        if r is None:
            out[c.id] = unavailable(c.id, "the reply has no entry for it")
            continue
        try:
            out[c.id] = judge(c, r, reply=reply,
                              allowance=(allowances or {}).get(c.id),
                              backend=backend, identity=identity, env=env)
        except Exception as exc:                          # noqa: BLE001 - refused, said why
            out[c.id] = unavailable(c.id, "its result could not be judged: %s: %s"
                                    % (exc.__class__.__name__, exc))
    return out


def run(candidates: Sequence[Any], rollout: Optional[Rollout], *,
        allowances: Optional[Mapping[str, Any]] = None,
        backend: Optional[str] = None, identity: Any = None,
        env: Optional[Mapping[str, str]] = None,
        n_legs: Optional[int] = None) -> Tuple[Dict[str, RolloutVerdict], Dict[str, Any]]:
    """Roll out ``candidates`` with ``rollout(request, timeout_s)`` and judge them.
    Returns the verdicts by candidate id and the run's record (timing, hashes).
    Never raises: a failure is an unavailable rollout for each candidate."""
    cands = [c for c in candidates if legs_of(c, n_legs)]
    meta: Dict[str, Any] = {"candidates": len(cands), "legs": D.ROLLOUT_LEGS
                            if n_legs is None else int(n_legs),
                            "budget_s_per_candidate": D.ROLLOUT_BUDGET_S,
                            "max_sim_s_per_candidate": D.ROLLOUT_MAX_SIM_S}
    if not cands:
        return {}, meta
    over, cands = cands[MAX_CANDIDATES:], cands[:MAX_CANDIDATES]
    req = request_for(cands, n_legs)
    timeout = timeout_for(req)
    meta["timeout_s"] = timeout
    reply: Optional[Mapping[str, Any]] = None
    if rollout is None:
        verdicts = {c.id: unavailable(c.id, "no simulator link to roll it out on")
                    for c in cands}
    else:
        try:
            reply = rollout(req, timeout)
        except Exception as exc:                          # noqa: BLE001 - refused, said why
            reply = {"ok": False, "error": "%s: %s" % (exc.__class__.__name__, exc)}
        verdicts = judge_reply(cands, reply, allowances=allowances, backend=backend,
                               identity=identity, env=env)
    for c in over:
        verdicts[c.id] = unavailable(c.id, "more than %d candidates in one plan"
                                     % MAX_CANDIDATES)
    if isinstance(reply, Mapping):
        meta.update({k: reply.get(k) for k in ("ok", "error", "wall_s", "queued_s",
                                                 "snapshot_ms", "state_sha256",
                                                 "request_sha256", "sim_step",
                                                 "scene_revision")})
        meta["candidate_wall_s"] = [r.get("wall_s") for r in (reply.get("candidates") or ())
                                    if isinstance(r, Mapping)]
    return verdicts, meta
