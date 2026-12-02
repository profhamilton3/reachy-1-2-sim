"""The slow flight with the contact monitor (design note §2.5, §3), SDK-free.

`RecoveryFlight` flies a path of `PathPoint`s with INJECTED callables, so the
live server, the motion worker and the tests all drive the same logic:

  ``move(pose, seconds)``   command an eight-joint pose over ``seconds``;
                            stage B passes `rig_motion.sdk_move` bound to the arm;
  ``read_joints()``         the measured eight joints, SDK degrees;
  ``observe()``             a `FlightObservation`: the contact window since the
                            last call, the pad force, the tracked objects'
                            positions and the age of the feedback;
  ``should_abort()``        the operator's stop.

THE FLIGHT.  Legs of at most `RECOVER_LEG_MAX_DEG` on any arm joint, each at
`RECOVER_SPEED_DEG_S` or slower, so that a stop takes effect within one leg.
After each leg, `fly_route`'s re-stream passes pull out the tracking lag (the arm
only moves while setpoints stream), and then the window is checked:

  * a contact `contact_rules.judge` does not allow under `Phase.RECOVER`, with
    the posture the arm stands at and the declared route (no rule allows
    anything new in RECOVER, so only the route's exceptions apply);
  * any pad force above `CraneLimits.contact_force_n`;
  * any tracked object moved more than `CraneLimits.object_moved_m` from where
    it was when the flight began;
  * feedback older than `FEEDBACK_STALE_S` (or stale for any stated reason);
  * a waypoint that does not converge (`RouteError`).

THE REST RE-SEAT'S TWO DECLARED CONTACTS may stand IN FLIGHT (owner decision
2026-11-29, `allowance.py`): for route `RESEAT_REST` only, flown from within
`RESEAT_RADIUS_DEG` of REST, a contact of `r_forearm` or `r_gripper_thumb` with the
support is allowed while (a) the model's table depth of each exempt pair at the
measured joints is within its bound after every leg and (b) its normal force is
within `RESEAT_CONTACT_FORCE_FACTOR` x its force with the arm at REST AS NORMALLY
REACHED (the baseline file: LOWER_TO_REST flown in the same world).  (b) applies to
EVERY window, those judged at pose rest included.  Either bound exceeded stops the
flight.  A retreat gets none of it.

A RETREAT'S START CONTACTS (owner decision 2026-11-30).  For a retreat
(`Candidate.is_retreat`) flown from within `RESEAT_RADIUS_DEG` of REST, never the
override, a declared REST support pair (`r_forearm` or `r_gripper_thumb` on the
support, never another body or object) that is in contact BEFORE the first leg
may stay in contact only while, window by window, its depth and its normal force
STRICTLY DECREASE until it clears, and never exceed their start values:

  * the window's end values (`last_depth_m`, `last_force_n`: the pair's deepest
    penetration and force sum at its last contact step) are each strictly below
    the previous window's (the first is compared with the window before the
    flight);
  * the window's maxima (`deepest_m`, `max_force_n`) are no higher than the
    window before the flight's.

The pair has cleared at the first window it is absent from; from then on, and
from the first window that breaks the conditions, it is judged by the contact
rules like any other contact (a route exception at pose rest still applies, as
it did).  There is no other in-flight allowance for a retreat.  The pairs, their
start values and every window are recorded (``retreat_start_exemption``).  A
server that does not report the end values (contact_monitor version 1) gives no
exemption.

A STOP halts streaming and HOLDS the commanded pose (``held_pose``; ``hold`` is
called with it when given).  There is no automatic replan.  Arrival is `posture_of`
recognising the target after every leg was flown.

THE OVERRIDE (§3) is the same flight with one difference: contacts that were
PREDICTED for the candidate are recorded rather than stopping it, and so are the
forces and object moves they cause.  An unpredicted contact, a tracking
departure and stale feedback still stop it.  `fly_override` refuses unless the
mode it is GIVEN is "learning" (`guard.require_learning`) and the backend is the
simulator; the panel gives it the session's mode (#214a), `normal` by default.

Every entry point calls `guard.recovery_allowed` first (N4).  Python 3.8
compatible.  Bounded: a finite list of legs, `retries` re-streams per leg, and a
monotonic time budget.
"""

from __future__ import annotations

import dataclasses
import logging
import math
import time
from dataclasses import dataclass, field
from typing import (Any, Callable, Dict, FrozenSet, Iterable, List, Mapping,
                    Optional, Sequence, Tuple)

from reachy_ai.evaluation import contact_rules as CR
from reachy_ai.motion import rig_routes as R
from reachy_ai.tasks import crane_pick_live as C
from reachy_ai.tasks import recovery_defaults as D
from reachy_ai.tasks.recovery import allowance as AL
from reachy_ai.tasks.recovery import guard
from reachy_ai.tasks.recovery.paths import PathPoint
from reachy_ai.tasks.rig_motion import RouteError

log = logging.getLogger("reachy_ai.tasks.recovery.flight")

#: A leg is never commanded faster than this many seconds, however short.  An
#: IMPLEMENTATION CHOICE (`goto` needs a positive duration).
MIN_LEG_SECONDS = 0.3

STOP_CONTACT = "contact"
STOP_FORCE = "force"
STOP_OBJECT_MOVED = "object_moved"
STOP_STALE = "stale_feedback"
STOP_NOT_CONVERGED = "not_converged"
STOP_ABORT = "abort"
STOP_TIMEOUT = "timeout"
STOP_ERROR = "error"
NOT_ARRIVED = "not_arrived"

Pose = Dict[str, float]


@dataclass
class MonitoredContact:
    """A contact window entry with its normal force: ``max_force_n`` is the
    window's maximum of the per-step force summed over the pair's contacts.  A
    plain dict with the `ContactSample` keys and ``max_force_n`` is accepted too."""

    sample: CR.ContactSample
    max_force_n: Optional[float] = None
    #: The pair's force sum and deepest penetration at its LAST contact step of
    #: the window (contact_monitor version 2); None when not reported.
    last_force_n: Optional[float] = None
    last_depth_m: Optional[float] = None


@dataclass
class FlightObservation:
    """What the monitor reports between two legs."""

    contacts: Sequence[Any] = ()                 #: ContactSample or dict
    pad_force_n: float = 0.0
    object_positions: Mapping[str, Sequence[float]] = field(default_factory=dict)
    age_s: float = 0.0
    stale_reason: Optional[str] = None


@dataclass(frozen=True)
class FlightLeg:
    index: int
    pose: Pose
    seconds: float
    from_point: int            #: index of the path point the leg starts toward
    widest_deg: float


def split_legs(points: Sequence[PathPoint], *,
               max_leg_deg: Optional[float] = None,
               speed_deg_s: Optional[float] = None) -> List[FlightLeg]:
    """Cut the path into legs of at most ``max_leg_deg`` on any joint (the
    gripper included) at no more than ``speed_deg_s`` on any joint.  The
    defaults are `RECOVER_LEG_MAX_DEG` and `RECOVER_SPEED_DEG_S`, read when
    called."""
    max_leg_deg = D.RECOVER_LEG_MAX_DEG if max_leg_deg is None else float(max_leg_deg)
    speed_deg_s = D.RECOVER_SPEED_DEG_S if speed_deg_s is None else float(speed_deg_s)
    legs: List[FlightLeg] = []
    for k, (a, b) in enumerate(zip(points, points[1:])):
        da = [float(y) - float(x) for x, y in zip(a.joints, b.joints)]
        dg = float(b.gripper_deg) - float(a.gripper_deg)
        widest = max([abs(v) for v in da] + [abs(dg)])
        if widest < 1e-9:
            continue
        n = max(1, int(math.ceil(widest / max_leg_deg - 1e-9)))
        for i in range(1, n + 1):
            t = i / float(n)
            joints = tuple(float(x) + t * d for x, d in zip(a.joints, da))
            pt = PathPoint(joints, float(a.gripper_deg) + t * dg)
            seconds = max(MIN_LEG_SECONDS, (widest / n) / speed_deg_s)
            legs.append(FlightLeg(len(legs), pt.pose(), seconds, k, widest / n))
    return legs


@dataclass
class FlightResult:
    candidate_id: str
    arrival_posture: str
    arrived: bool = False
    stopped: bool = False
    stop_reason: Optional[str] = None
    detail: str = ""
    legs_flown: int = 0
    legs_total: int = 0
    final_posture: Optional[str] = None
    final_joints: Dict[str, float] = field(default_factory=dict)
    held_pose: Optional[Pose] = None
    contacts: List[Dict[str, Any]] = field(default_factory=list)
    start_contacts: List[Dict[str, Any]] = field(default_factory=list)
    max_pad_force_n: float = 0.0
    object_displacement_m: Dict[str, float] = field(default_factory=dict)
    leg_records: List[Dict[str, Any]] = field(default_factory=list)
    override: bool = False
    elapsed_s: float = 0.0
    #: The in-flight allowance of the REST re-seat's declared contacts: whether
    #: it was active (and why not), its bounds, the greatest model depth seen
    #: per exempt link and each contact it let stand.
    reseat_allowance: Dict[str, Any] = field(default_factory=dict)
    #: A retreat's start exemption for the declared REST support pairs: whether
    #: it was active (and why not), each start pair with its start values and
    #: every window judged, where it cleared or broke, and which pairs used it.
    retreat_start_exemption: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        d = dataclasses.asdict(self)
        d["input_source"] = "sim_truth"
        return d


def _sample_of(c: Any) -> CR.ContactSample:
    if isinstance(c, MonitoredContact):
        return c.sample
    return c if isinstance(c, CR.ContactSample) else CR.ContactSample.from_dict(c)


def _force_of(c: Any) -> Optional[float]:
    """The window's normal force of a contact entry, or None if not reported."""
    if isinstance(c, MonitoredContact):
        return c.max_force_n
    if isinstance(c, Mapping) and c.get("max_force_n") is not None:
        return float(c["max_force_n"])
    return None


def _end_values_of(c: Any) -> Tuple[Optional[float], Optional[float]]:
    """(last_depth_m, last_force_n) of a contact entry; None where not reported."""
    if isinstance(c, MonitoredContact):
        return c.last_depth_m, c.last_force_n
    if isinstance(c, Mapping):
        d, f = c.get("last_depth_m"), c.get("last_force_n")
        return (None if d is None else float(d)), (None if f is None else float(f))
    return None, None


def _pair_key(s: CR.ContactSample, body: str) -> str:
    """"arm body|other body" of a contact whose arm body is ``body``."""
    other = s.body2 if s.body1 == body else s.body1
    return "%s|%s" % (body, other)


def _dist(a: Sequence[float], b: Sequence[float]) -> float:
    return math.sqrt(sum((float(x) - float(y)) ** 2 for x, y in zip(a, b)))


def _pair(a: str, b: str) -> FrozenSet[str]:
    return frozenset((str(a), str(b)))


class RecoveryFlight:
    """Flies recovery paths.  Construct per flight; nothing is started until
    `fly`.  See the module doc."""

    def __init__(self, *, move: Callable[[Pose, float], None],
                 read_joints: Callable[[], Pose],
                 observe: Callable[[], Any],
                 should_abort: Optional[Callable[[], bool]] = None,
                 hold: Optional[Callable[[Pose], None]] = None,
                 backend: Optional[str] = None, identity: Any = None,
                 env: Optional[Mapping[str, str]] = None,
                 limits: Optional[C.CraneLimits] = None,
                 retries: int = 5, settle_pass_s: float = 0.8,
                 time_budget_s: Optional[float] = None,
                 clock: Callable[[], float] = time.monotonic,
                 reseat_allowance: Optional[AL.ReseatAllowance] = None) -> None:
        self._allowance = reseat_allowance
        self._allow_on = False
        self._start_on = False
        self._start_pairs: Dict[str, Dict[str, Any]] = {}
        self._move = move
        self._read = read_joints
        self._observe = observe
        self._abort = should_abort or (lambda: False)
        self._hold = hold
        self._backend = backend
        self._identity = identity
        self._env = env
        self._limits = limits or C.CraneLimits()
        self._retries = int(retries)
        self._settle = float(settle_pass_s)
        self._budget = float(self._limits.max_attempt_s if time_budget_s is None
                             else time_budget_s)
        self._clock = clock
        #: The override's rollout-predicted pairs and their bounds (#248b, owner
        #: decision D1): frozenset of the two bodies -> (max depth m, max force N).
        self._rollout_bounds: Dict[FrozenSet[str], Tuple[float, float]] = {}

    # -- the entry point ---------------------------------------------------

    def fly(self, points: Sequence[PathPoint], *, arrival_posture: str,
            contact_route: str = "", candidate_id: str = "",
            retreat: bool = False) -> FlightResult:
        """Fly ``points`` (the path's commanded points, the first being where
        the arm is) and report.  ``retreat``: the path is a checked retreat (its
        start contacts may get the strictly separating exemption).  Refuses,
        raising `guard.RecoveryRefused` before anything moves, on a
        non-simulator backend."""
        guard.require_recovery_allowed(self._backend, self._identity, self._env)
        return self._run(points, arrival_posture, contact_route, candidate_id,
                         override=False, predicted=frozenset(), retreat=retreat)

    def fly_candidate(self, candidate: Any) -> FlightResult:
        """`fly` for a checked `paths.Candidate`: its points, its arrival
        posture, the contact route its end is judged under, its id and whether
        it is a retreat."""
        return self.fly(candidate.points, arrival_posture=candidate.arrival_posture,
                        contact_route=candidate.contact_route,
                        candidate_id=candidate.id,
                        retreat=bool(getattr(candidate, "is_retreat", False)))

    # -- the core (also used by the override) -------------------------------

    def _run(self, points: Sequence[PathPoint], arrival_posture: str,
             contact_route: str, candidate_id: str, *, override: bool,
             predicted: FrozenSet[FrozenSet[str]],
             retreat: bool = False) -> FlightResult:
        legs = split_legs(points)
        res = FlightResult(candidate_id, arrival_posture, legs_total=len(legs),
                           override=override)
        t0 = self._clock()
        last_cmd: Optional[Pose] = None
        try:
            base = self._coerce(self._observe())
            baseline = {k: tuple(float(x) for x in v)
                        for k, v in base.object_positions.items()}
            # Contacts present BEFORE anything moves are reported and not
            # judged: the check before the flight has vetted the path, and
            # stopping on them would hold the arm in the very state this
            # flight exists to leave.  The same contact still present in the
            # window after the first leg IS judged.
            res.start_contacts = [c.to_dict() for c in
                                  (_sample_of(x) for x in base.contacts)]
            stop = self._stale(base)
            if stop:
                return self._stop(res, STOP_STALE, stop, last_cmd, t0)
            self._arm_allowance(res, contact_route, override)
            self._arm_start_exemption(res, base, retreat, override)
            for leg in legs:
                if self._abort():
                    return self._stop(res, STOP_ABORT, "stopped by the operator "
                                      "before leg %d" % leg.index, last_cmd, t0)
                if self._clock() - t0 > self._budget:
                    return self._stop(res, STOP_TIMEOUT, "the recovery exceeded "
                                      "its %.0f s budget" % self._budget, last_cmd, t0)
                self._move(dict(leg.pose), leg.seconds)
                last_cmd = dict(leg.pose)
                worst = self._converge(leg)          # may raise RouteError
                res.legs_flown = leg.index + 1
                stop = self._check(res, leg.index, leg.seconds, worst, contact_route,
                                   baseline, predicted, override)
                if stop:
                    return self._stop(res, stop[0], stop[1], last_cmd, t0)
            # The last leg can leave the arm just outside the posture
            # tolerance (a route that says it got there and a posture check
            # that says it did not): re-stream the last pose, bounded, until
            # `posture_of` recognises the target, as `rig_motion.wave` does for
            # PRESENT.  The window after it is judged like any other.
            if last_cmd is not None and R.posture_of(self._read()) != arrival_posture:
                for k in range(self._retries):
                    self._move(dict(last_cmd), self._settle * (1 + k))
                    if R.posture_of(self._read()) == arrival_posture:
                        break
                stop = self._check(res, len(legs) - 1, self._settle, 0.0,
                                   contact_route, baseline, predicted, override,
                                   final=True)
                if stop:
                    return self._stop(res, stop[0], stop[1], last_cmd, t0)
        except RouteError as exc:
            return self._stop(res, STOP_NOT_CONVERGED, str(exc), last_cmd, t0)
        except Exception as exc:                          # noqa: BLE001
            log.exception("the recovery flight failed")
            return self._stop(res, STOP_ERROR, "%s: %s" % (type(exc).__name__, exc),
                              last_cmd, t0)
        final = self._read()
        res.final_joints = {k: float(v) for k, v in final.items()}
        res.final_posture = R.posture_of(final)
        res.arrived = (res.legs_flown == res.legs_total
                       and res.final_posture == arrival_posture)
        if not res.arrived:
            res.stop_reason = NOT_ARRIVED
            res.detail = ("every leg was flown and posture_of says %s, not %s"
                          % (res.final_posture, arrival_posture))
        res.elapsed_s = self._clock() - t0
        return res

    # -- pieces ----------------------------------------------------------------

    def _coerce(self, obs: Any) -> FlightObservation:
        if isinstance(obs, FlightObservation):
            return obs
        if isinstance(obs, Mapping):
            return FlightObservation(
                contacts=list(obs.get("contacts") or ()),
                pad_force_n=float(obs.get("pad_force_n") or 0.0),
                object_positions=dict(obs.get("object_positions") or {}),
                age_s=float(obs.get("age_s") or 0.0),
                stale_reason=obs.get("stale_reason"))
        raise TypeError("observe() must return a FlightObservation or a dict")

    def _stale(self, obs: FlightObservation) -> str:
        if obs.stale_reason:
            return "feedback is stale: %s" % obs.stale_reason
        if float(obs.age_s) > C.FEEDBACK_STALE_S:
            return ("feedback is %.2f s old (limit %.2f s)"
                    % (obs.age_s, C.FEEDBACK_STALE_S))
        return ""

    def _converge(self, leg: FlightLeg) -> float:
        """`fly_route`'s re-stream passes: until the gross joints are within
        TRACK_TOL of the leg's pose, longer each time, at most ``retries``;
        then `RouteError`.  Returns the worst gross error.

        KNOWN LIMIT, KEPT: `TRACK_TOL` (6 deg) is larger than a leg
        (`RECOVER_LEG_MAX_DEG`, 5 deg), so an arm that did not move at all
        still passes the FIRST leg.  It is caught at the next leg, when the
        error is 10 deg against 6 (and the arrival check catches the rest).  No
        threshold is tightened or loosened here (owner decision 2026-11-29)."""
        def worst() -> float:
            now = self._read()
            return max(abs(float(now[n]) - leg.pose[n]) for n in R.GROSS_JOINTS)
        err = worst()
        for k in range(self._retries):
            if err <= R.TRACK_TOL:
                break
            self._move(dict(leg.pose), self._settle * (1 + k))
            err = worst()
        if err > R.TRACK_TOL:
            raise RouteError(
                "the arm did not reach leg %d: a gross joint is %.1f deg off, "
                "tolerance %.1f, after %d re-streamed passes. Stopping here."
                % (leg.index, err, R.TRACK_TOL, self._retries))
        return err

    def _arm_allowance(self, res: FlightResult, route: str, override: bool) -> None:
        """Decide, once, before the first leg, whether the in-flight allowance
        applies: route RESEAT_REST, an allowance supplied, never the override,
        and the arm starting within the radius of REST."""
        self._allow_on = False
        a = self._allowance
        if a is None:
            return
        why = ""
        if route != AL.ROUTE:
            why = "the route is %r, not %s" % (route, AL.ROUTE)
        elif override:
            why = "the override flies no allowance"
        elif not AL.within_reseat_radius(self._read()):
            why = "the start is not within the reseat radius of REST"
        self._allow_on = not why
        res.reseat_allowance = {
            "active": self._allow_on, "inactive_reason": why,
            "depth_bounds_mm": {k: round(v * 1000.0, 3)
                                for k, v in sorted(a.depth_bounds_m.items())},
            "force_factor": D.RESEAT_CONTACT_FORCE_FACTOR,
            "baseline_n": {b: a.baseline.mean_n(b) for b in AL.EXEMPT_BODIES},
            "caps_n": {b: a.baseline.cap_n(b) for b in AL.EXEMPT_BODIES},
            "max_model_depth_mm": {}, "contacts": []}

    def _arm_start_exemption(self, res: FlightResult, base: FlightObservation,
                             retreat: bool, override: bool) -> None:
        """Decide, once, before the first leg, whether a retreat's start contacts
        get the strictly separating exemption, and take their start values from
        the window before the flight."""
        self._start_on = False
        self._start_pairs = {}
        if not retreat:
            return
        why = ""
        if override:
            why = "the override flies no exemption"
        elif not AL.within_reseat_radius(self._read()):
            why = "the start is not within the reseat radius of REST"
        pairs: Dict[str, Dict[str, Any]] = {}
        if not why:
            for raw in base.contacts:
                s = _sample_of(raw)
                j = CR.judge(dataclasses.replace(s, phase=CR.Phase.RECOVER))
                body = None if j is None else self._exempt_body(j)
                if body is None:
                    continue
                depth, force = _end_values_of(raw)
                key = _pair_key(s, body)
                pairs[key] = {
                    "body": body, "start_last_depth_m": depth,
                    "start_last_force_n": force,
                    "start_max_depth_m": float(s.deepest_m),
                    "start_max_force_n": _force_of(raw),
                    "prev_depth_m": depth, "prev_force_n": force,
                    "cleared_at_leg": None, "broken": None, "windows": []}
                if depth is None or force is None:
                    pairs[key]["broken"] = (
                        "the monitor reported no end-of-window depth and force "
                        "(contact_monitor version 2), so the strictly separating "
                        "condition cannot be judged")
            if not pairs:
                why = "no declared REST support pair was in contact at the start"
        self._start_pairs = pairs
        self._start_on = not why
        res.retreat_start_exemption = {
            "active": self._start_on, "inactive_reason": why,
            "pairs": pairs, "used": []}

    def _start_pair_problem(self, raw: Any, s: CR.ContactSample, key: str,
                            leg: int, entry: Dict[str, Any],
                            res: FlightResult) -> Optional[str]:
        """Judge one window of a retreat's start contact.  Returns None when the
        exemption lets it stand (and marks ``entry`` allowed), or the reason it
        does not (the exemption is then broken for that pair for good)."""
        st = self._start_pairs[key]
        depth, force = _end_values_of(raw)
        win_force = _force_of(raw)
        win = {"leg": leg, "last_depth_m": depth, "last_force_n": force,
               "max_depth_m": round(float(s.deepest_m), 6), "max_force_n": win_force}
        problem = ""
        if depth is None or force is None or win_force is None:
            problem = ("the monitor reported no end-of-window depth and force for "
                       "%s" % key)
        elif not depth < st["prev_depth_m"]:
            problem = ("%s is %.3f mm deep at the end of leg %d, not shallower than "
                       "the %.3f mm before" % (key, depth * 1000.0, leg,
                                               st["prev_depth_m"] * 1000.0))
        elif not force < st["prev_force_n"]:
            problem = ("%s presses with %.3f N at the end of leg %d, not less than "
                       "the %.3f N before" % (key, force, leg, st["prev_force_n"]))
        elif float(s.deepest_m) > st["start_max_depth_m"] + 1e-12:
            problem = ("%s reached %.3f mm deep in leg %d, deeper than its %.3f mm "
                       "at the start" % (key, float(s.deepest_m) * 1000.0, leg,
                                         st["start_max_depth_m"] * 1000.0))
        elif st["start_max_force_n"] is None or win_force > st["start_max_force_n"] + 1e-12:
            problem = ("%s reached %.3f N in leg %d, more than its %s N at the start"
                       % (key, win_force, leg, st["start_max_force_n"]))
        win["ok"] = not problem
        st["windows"].append(win)
        if problem:
            st["broken"] = problem
            return ("a retreat may start in contact only while the contact's depth "
                    "and force strictly decrease until it clears: " + problem)
        st["prev_depth_m"], st["prev_force_n"] = depth, force
        used = res.retreat_start_exemption["used"]
        if key not in used:
            used.append(key)
        entry["allowed"] = True
        entry["why"] = ("retreat start contact, depth and force strictly decreasing "
                        "(judged at pose %s)" % (s.pose or "none"))
        entry["start_exemption"] = dict(win)
        return None

    def _check(self, res: FlightResult, leg: int, seconds: float, worst: float,
               route: str, baseline: Mapping[str, Sequence[float]],
               predicted: FrozenSet[FrozenSet[str]], override: bool,
               final: bool = False) -> Optional[Tuple[str, str]]:
        """Read the monitor after a leg and judge it.  Returns
        ``(stop_reason, detail)`` or None.  Records the leg on ``res``."""
        obs = self._coerce(self._observe())
        joints = self._read()
        res.leg_records.append({
            "leg": leg, "seconds": round(seconds, 3), "final_pass": final,
            "worst_gross_error_deg": round(worst, 3),
            "age_s": round(float(obs.age_s), 3),
            "pad_force_n": round(float(obs.pad_force_n), 4),
            "contacts": len(list(obs.contacts))})
        res.max_pad_force_n = max(res.max_pad_force_n, float(obs.pad_force_n))
        for k, p in obs.object_positions.items():
            if k in baseline:
                res.object_displacement_m[k] = _dist(p, baseline[k])
        reason = self._stale(obs)
        if reason:
            return STOP_STALE, reason
        clearance = None
        if self._allow_on:
            clearance = self._allowance.table_clearance(joints)
            depth = res.reseat_allowance["max_model_depth_mm"]
            for link, bound in sorted(self._allowance.depth_bounds_m.items()):
                v = float(clearance[link])
                depth[link] = max(depth.get(link, 0.0), round(-v * 1000.0, 3))
                if v < bound - 1e-9:
                    return STOP_CONTACT, (
                        "the model puts the %s %.3f mm below the table at the "
                        "measured joints, deeper than its bound of %.3f mm "
                        "(max of its start depth and its declared REST depth)"
                        % (link, -v * 1000.0, -bound * 1000.0))
        bad = self._judge(obs, joints, route, leg, predicted, override, res)
        if bad:
            return STOP_CONTACT, bad
        if override:
            return None
        if float(obs.pad_force_n) > self._limits.contact_force_n:
            return STOP_FORCE, ("a pad reads %.3f N (limit %.3f N)"
                                % (obs.pad_force_n, self._limits.contact_force_n))
        moved = {k: d for k, d in res.object_displacement_m.items()
                 if d > self._limits.object_moved_m}
        if moved:
            k = max(moved, key=moved.get)
            return STOP_OBJECT_MOVED, ("%s moved %.2f mm (limit %.2f mm)"
                                       % (k, moved[k] * 1000.0,
                                          self._limits.object_moved_m * 1000.0))
        return None

    def _judge(self, obs: FlightObservation, joints: Pose, route: str, leg: int,
               predicted: FrozenSet[FrozenSet[str]], override: bool,
               res: FlightResult) -> str:
        """Judge the window.  Records every judged contact on ``res``; returns
        the stop reason, or ""."""
        pose = R.posture_of(joints)
        stop = ""
        seen_start: set = set()
        for raw in obs.contacts:
            s = dataclasses.replace(_sample_of(raw), phase=CR.Phase.RECOVER,
                                    pose=pose, route=route)
            j = CR.judge(s)
            if j is None:
                continue                                  # not the arm's doing
            was_predicted = _pair(s.body1, s.body2) in predicted
            pair_key = _pair(s.body1, s.body2)
            bounds = self._rollout_bounds.get(pair_key) if override else None
            entry = {"leg": leg, "contact": s.to_dict(), "allowed": j.allowed,
                     "why": j.why, "predicted": was_predicted or bounds is not None,
                     "max_force_n": _force_of(raw)}
            if override and (was_predicted or bounds is not None):
                entry["predicted_by"] = ("model+rollout" if was_predicted and bounds
                                         else "model" if was_predicted else "rollout")
            if bounds is not None:
                entry["rollout_bounds"] = {"max_depth_m": bounds[0],
                                           "max_force_n": bounds[1]}
            res.contacts.append(entry)
            if self._start_on:
                body = self._exempt_body(j)
                key = None if body is None else _pair_key(s, body)
                st = self._start_pairs.get(key) if key else None
                if st is not None:
                    seen_start.add(key)
                if (st is not None and st["cleared_at_leg"] is None
                        and st["broken"] is None):
                    problem = self._start_pair_problem(raw, s, key, leg, entry, res)
                    if problem is None:
                        continue
                    entry["allowed"] = j.allowed
                    if not j.allowed and not stop:
                        stop = problem
                    continue
            if self._allow_on:
                # THE FORCE CAP APPLIES TO EVERY WINDOW of a RESEAT_REST flight,
                # those judged at pose rest included (owner decision
                # 2026-11-29): the route exception that allows the declared
                # contacts at pose rest must not short-circuit it, or the arm
                # could arrive with the thumb pressed at 3-5 N, which is not
                # the REST state the rest of the system assumes.
                body = self._exempt_body(j)
                if body is not None:
                    problem = self._allowance_problem(raw, s, body, entry, res)
                    if problem and not stop:
                        stop = problem
                    continue
            if j.allowed:
                continue
            if override and was_predicted:
                continue                  # recorded, not a stop (§3)
            if bounds is not None:
                # Predicted by the ROLLOUT only (#248b, decision D1): accepted while
                # within its bounds, a stop beyond either.
                problem = self._rollout_bound_problem(raw, s, bounds)
                if problem is None:
                    entry["within_rollout_bounds"] = True
                    continue
                entry["within_rollout_bounds"] = False
                if not stop:
                    stop = problem
                continue
            if not stop:
                stop = ("a contact the rules do not allow: " + j.describe()
                        + " (" + j.why + ")")
        if self._start_on:
            for key, st in self._start_pairs.items():
                if (key not in seen_start and st["cleared_at_leg"] is None
                        and st["broken"] is None):
                    st["cleared_at_leg"] = leg          # absent: it has cleared
        return stop

    @staticmethod
    def _rollout_bound_problem(raw: Any, s: CR.ContactSample,
                               bounds: Tuple[float, float]) -> Optional[str]:
        """The stop reason of a rollout-predicted pair past its bounds (its window's
        deepest penetration over the depth bound, or its normal force over the
        force bound, or a force the monitor did not report), else None."""
        depth, force = float(s.deepest_m), _force_of(raw)
        who = "%s on %s" % (s.body1, s.body2)
        if depth > bounds[0] + 1e-12:
            return ("%s, which the rollout predicted, is %.3f mm deep, past the "
                    "rollout's bound on depth of %.3f mm (rollout depth + %.1f mm)"
                    % (who, depth * 1000.0, bounds[0] * 1000.0,
                       D.ROLLOUT_ACCEPT_DEPTH_M * 1000.0))
        if force is None:
            return ("%s, which the rollout predicted, has no normal force reported, "
                    "so the rollout's bound on force cannot be checked" % who)
        if force > bounds[1] + 1e-12:
            return ("%s, which the rollout predicted, presses with %.3f N, past the "
                    "rollout's bound on force of %.3f N (%.2f x the rollout's force)"
                    % (who, force, bounds[1], D.ROLLOUT_ACCEPT_FORCE_FACTOR))
        return None

    @staticmethod
    def _exempt_body(j: CR.JudgedContact) -> Optional[str]:
        """The robot body of a contact if it is a declared REST contact with the
        support (the forearm or the thumb frame, on the board), else None."""
        if CR.Role.SUPPORT not in (j.role1, j.role2):
            return None
        for b in (j.sample.body1, j.sample.body2):
            if b in AL.EXEMPT_BODIES:
                return b
        return None

    def _allowance_problem(self, raw: Any, s: CR.ContactSample, body: str,
                           entry: Dict[str, Any], res: FlightResult) -> str:
        """Check a declared REST contact against the FORCE cap, in every
        window whatever pose it is judged at; the depth bound was checked for
        every leg before.  Records the allowance on the contact
        entry.  Returns the stop reason, or "" when the contact may stand."""
        a = self._allowance
        force = _force_of(raw)
        cap = a.baseline.cap_n(body)
        links = AL.EXEMPT_BODIES[body]
        info = {"in_flight": True, "steps": int(s.samples),
                "max_penetration_m": round(float(s.deepest_m), 6),
                "max_force_n": force, "cap_n": cap,
                "baseline_n": a.baseline.mean_n(body),
                "depth_bound_mm": {l: round(a.depth_bounds_m[l] * 1000.0, 3)
                                   for l in links},
                "max_model_depth_mm": {l: res.reseat_allowance["max_model_depth_mm"].get(l)
                                       for l in links}}
        entry["allowance"] = info
        res.reseat_allowance["contacts"].append({"leg": entry["leg"], "body": body,
                                                  **info})
        entry["allowed"] = False            # until both bounds hold
        if force is None:
            return ("%s is on the support and the monitor reported no normal "
                    "force for it, so the force cap cannot be checked" % body)
        if force > cap + 1e-12:
            return ("%s presses on the support with %.3f N, over its cap of "
                    "%.3f N (%.2f x its settled-at-REST force of %.3f N)"
                    % (body, force, cap, D.RESEAT_CONTACT_FORCE_FACTOR,
                       a.baseline.mean_n(body)))
        entry["allowed"] = True
        entry["why"] = ("declared REST contact allowed within its depth bound "
                        "and force cap (judged at pose %s)" % (s.pose or "none"))
        return ""

    def _stop(self, res: FlightResult, reason: str, detail: str,
              last_cmd: Optional[Pose], t0: float) -> FlightResult:
        """Halt and hold the commanded pose.  No replan."""
        res.stopped = True
        res.stop_reason = reason
        res.detail = detail
        res.held_pose = None if last_cmd is None else dict(last_cmd)
        if self._hold is not None and last_cmd is not None:
            try:
                self._hold(dict(last_cmd))
            except Exception:                              # noqa: BLE001
                log.exception("could not hold the commanded pose")
        try:
            joints = self._read()
            res.final_joints = {k: float(v) for k, v in joints.items()}
            res.final_posture = R.posture_of(joints)
        except Exception:                                  # noqa: BLE001
            pass
        res.elapsed_s = self._clock() - t0
        log.warning("recovery flight stopped (%s): %s", reason, detail)
        return res


def judge_recorded(windows: Sequence[Mapping[str, Any]], *, start: Mapping[str, Any],
                   seconds: Sequence[float], contact_route: str = "",
                   retreat: bool = False, candidate_id: str = "",
                   arrival_posture: str = "",
                   reseat_allowance: Optional[AL.ReseatAllowance] = None,
                   backend: Optional[str] = None, identity: Any = None,
                   env: Optional[Mapping[str, str]] = None,
                   limits: Optional[C.CraneLimits] = None) -> FlightResult:
    """Judge RECORDED windows exactly as a flight judges its monitor's (#248).

    ``start``: the window before the first leg; ``windows``: one per leg, in
    order.  Each window is a dict with ``pairs`` (the contact monitor's pair
    entries), ``pad_force_n``, ``objects`` (id -> position) and ``joints_deg``
    (the arm's eight joints at the end of the window).  The flight's own pieces
    run on them: the in-flight allowance and the retreat's start exemption are
    armed from ``start`` as before a first leg, and each window goes through the
    flight's per-leg check (the allowance's model depth bound, the contact rules,
    the start exemption, the pad force cap, the object-moved limit).  Nothing is
    commanded: ``move`` is never called.

    Unlike a flight it does not stop at the first stop: every window is judged
    (so every contact is recorded on ``contacts``), and the FIRST stop is the
    result's ``stop_reason``, ``detail`` and ``legs_flown`` (the leg it came in,
    plus one).  ``arrived`` is always False (a rollout covers the first legs
    only).  Refuses, like `fly`, off the simulator."""
    guard.require_recovery_allowed(backend, identity, env)
    from reachy_ai.tasks.recovery import monitor as MON   # monitor imports this module
    cur: Dict[str, Any] = {"obs": None, "joints": {}}

    def as_obs(w: Mapping[str, Any]) -> FlightObservation:
        # The same conversion a flight applies to its monitor's reply; a recorded
        # window is not stale (it was read from the copy at the step it covers).
        return MON.observation_from_window(
            {"ok": True, "monitoring": True, "age_s": 0.0, "paused": False,
             "pairs": list(w.get("pairs") or ()),
             "pad_force_n": w.get("pad_force_n") or 0.0,
             "objects": dict(w.get("objects") or {})})

    flight = RecoveryFlight(move=lambda _p, _s: None,
                            read_joints=lambda: dict(cur["joints"]),
                            observe=lambda: cur["obs"], backend=backend,
                            identity=identity, env=env, limits=limits,
                            reseat_allowance=reseat_allowance)
    res = FlightResult(candidate_id, arrival_posture, legs_total=len(windows))
    base = as_obs(start)
    cur["obs"], cur["joints"] = base, dict(start.get("joints_deg") or {})
    baseline = {k: tuple(float(x) for x in v) for k, v in base.object_positions.items()}
    res.start_contacts = [_sample_of(x).to_dict() for x in base.contacts]
    flight._arm_allowance(res, contact_route, False)
    flight._arm_start_exemption(res, base, retreat, False)
    for k, w in enumerate(windows):
        cur["obs"], cur["joints"] = as_obs(w), dict(w.get("joints_deg") or {})
        secs = float(seconds[k]) if k < len(seconds) else 0.0
        stop = flight._check(res, k, secs, float(w.get("worst_gross_error_deg") or 0.0),
                             contact_route, baseline, frozenset(), False)
        if stop and not res.stopped:
            res.stopped, res.stop_reason, res.detail = True, stop[0], stop[1]
            res.legs_flown = k + 1
    if not res.stopped:
        res.legs_flown = len(windows)
    if windows:
        res.final_joints = {k: float(v) for k, v in
                            (windows[-1].get("joints_deg") or {}).items()}
        res.final_posture = R.posture_of(res.final_joints) if res.final_joints else None
    return res


def fly_override(points: Sequence[PathPoint], *, mode: str, arrival_posture: str,
                 predicted_contacts: Iterable[Tuple[str, str]],
                 move: Callable[[Pose, float], None],
                 read_joints: Callable[[], Pose], observe: Callable[[], Any],
                 should_abort: Optional[Callable[[], bool]] = None,
                 hold: Optional[Callable[[Pose], None]] = None,
                 backend: Optional[str] = None, identity: Any = None,
                 env: Optional[Mapping[str, str]] = None,
                 contact_route: str = "", candidate_id: str = "",
                 limits: Optional[C.CraneLimits] = None, retries: int = 5,
                 settle_pass_s: float = 0.8,
                 time_budget_s: Optional[float] = None,
                 clock: Callable[[], float] = time.monotonic,
                 rollout_bounds: Optional[Iterable[Mapping[str, Any]]] = None
                 ) -> FlightResult:
    """The operator override's flight (§3).

    Refuses (raising `guard.RecoveryRefused`, before anything moves) unless
    ``mode`` is "learning" AND the backend and identity are the simulator's
    (`guard.require_learning`).  The target is PRESENT or REST only.

    ``predicted_contacts``: the body-name pairs the candidate's check predicted;
    a contact between a predicted pair is recorded rather than stopping the
    flight.  Any other contact, a tracking departure and stale feedback still
    stop it.

    ``rollout_bounds`` (#248b, owner decision D1): the pairs the fresh rollout
    predicted, each ``{"bodies": [a, b], "max_depth_m": x, "max_force_n": y}``.  A
    contact between such a pair (and not a MODEL-predicted one) is recorded while its
    window's depth and force are within the bounds, and stops the flight beyond
    either.
    """
    guard.require_learning(mode, backend, identity, env,
                           what="the operator override")
    if arrival_posture not in (R.POSTURE_PRESENT, R.POSTURE_REST):
        raise guard.RecoveryRefused(
            "the override goes to PRESENT or REST only, never %r" % arrival_posture)
    flight = RecoveryFlight(move=move, read_joints=read_joints, observe=observe,
                            should_abort=should_abort, hold=hold,
                            backend=backend, identity=identity, env=env,
                            limits=limits, retries=retries,
                            settle_pass_s=settle_pass_s,
                            time_budget_s=time_budget_s, clock=clock)
    pred = frozenset(_pair(a, b) for a, b in predicted_contacts)
    for b in rollout_bounds or ():
        bodies = b.get("bodies") or ()
        if len(bodies) == 2 and bodies[0] and bodies[1]:
            flight._rollout_bounds[_pair(bodies[0], bodies[1])] = (
                float(b["max_depth_m"]), float(b["max_force_n"]))
    return flight._run(points, arrival_posture, contact_route, candidate_id,
                       override=True, predicted=pred)
