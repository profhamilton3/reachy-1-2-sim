"""The operator override (design note §3, #214a): which candidate it offers, what
it predicts, and what it measured.

WHEN.  Learning mode, the simulator, and NO candidate of §1 or §2 passes.  A
candidate passes only if every check passes: the model check with the #55 rule,
the look, AND the contact monitor during the flight.  So a candidate whose flight
the monitor stopped earlier in the same recovery chain has failed a check, and
so has every untried candidate of the same KIND (direct re-seat, lift-and-lower,
retreat), by the caller's rule of §1: "takes the first proposal of a kind it has
not tried ... at most three proposals".  In learning mode that rule ends in the
override instead of "reports the arm stuck" (#214a reading; recorded in the
design note).

WHICH CANDIDATE.  The best FAILING candidate (§3): the fewest failing checks,
then the smallest worst violation, then the §2.3 order (the goal's posture
first, the shortest swept length, the id).  A failing check is a #55 rule
failure (one per pair and rule; its violation is how far under its allowance the
pair goes, in metres), a look the plan could not take (violation 0), or the
flight check (a kind that was flown and stopped; violation the deepest
penetration of the contact that stopped it, when recorded).  The target is
PRESENT or REST only: a candidate that arrives anywhere else is never offered.

WHAT IT PREDICTS.  The contacts the model check predicts for the path, as body
pairs the contact monitor names: every failing pair, every pair that starts
under its allowance (V), every arm link that goes below the table anywhere on
the path, and the contact that stopped an earlier flight of the same kind.  In
flight, a predicted contact is RECORDED rather than stopping the flight; an
unpredicted contact, a tracking departure and stale feedback still stop it
(`flight.fly_override`).

WHAT IT MEASURED (§3).  Every contact pair the monitor saw (steps, maximum normal
force, minimum distance), each object's displacement, whether the board was
disturbed beyond `rig_routes.OBJECT_DRIFT_TOL`, and the final posture
(`consequences`).

Pure.  Python 3.8 compatible.
"""

from __future__ import annotations

from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

from reachy_ai.evaluation import contact_rules as CR
from reachy_ai.motion import rig_routes as R

#: The words of the second, explicit confirmation (§3).  The panel refuses a
#: second confirm that does not carry them exactly.
SECOND_CONFIRM_TEXT = "move despite the consequence"

#: The override goes to these postures only (§3).
TARGETS = (R.POSTURE_PRESENT, R.POSTURE_REST)

#: How many failing candidates the plan keeps (and plans a look for) as the
#: override's choices, best first.
KEEP = 3

#: The kind groups of the caller's rule (§1): what "a kind it has not tried" means.
GROUP_RESEAT = "reseat"
GROUP_LIFT_LOWER = "lift_lower"
GROUP_RETREAT = "retreat"
GROUP_LEARNED = "learned"

#: The kinematic links of the check -> the simulator bodies that carry them
#: (`native_mujoco/model/reachy_1_2.xml`).  The hand TUBE is an envelope round the
#: wrist and both jaws.
LINK_BODIES: Dict[str, Tuple[str, ...]] = {
    "upper_arm": ("r_upper_arm",),
    "forearm": ("r_forearm",),
    "hand": ("r_wrist", "r_gripper_thumb", "r_gripper_finger"),
    "thumb_pad": ("r_gripper_thumb",),
    "palm": ("r_gripper_thumb",),
    "finger_pad": ("r_gripper_finger",),
}


def kind_group(kind: str) -> str:
    """The caller's kind group of a candidate kind."""
    if kind == "reseat":
        return GROUP_RESEAT
    if kind == "lift_lower":
        return GROUP_LIFT_LOWER
    if kind == "learned":
        return GROUP_LEARNED
    return GROUP_RETREAT


def _bodies(link: str) -> Tuple[str, ...]:
    return LINK_BODIES.get(link, ())


def predicted_contacts(check: Any, *, stop_pair: Optional[Sequence[str]] = None
                       ) -> List[Dict[str, Any]]:
    """The contacts the model predicts for a checked candidate (a
    `check.CandidateCheck`), as simulator body pairs, each with the link, the
    obstacle and the predicted depth in mm (the most negative clearance; the
    table's worst depth).  ``stop_pair``: the bodies of the contact that stopped an
    earlier flight of this kind, added as predicted."""
    out: Dict[Tuple[str, str], Dict[str, Any]] = {}

    def add(a: str, b: str, link: str, obstacle: str, depth_mm: Optional[float],
            why: str) -> None:
        key = tuple(sorted((a, b)))
        cur = out.get(key)
        if cur is None:
            out[key] = {"bodies": list(key), "link": link, "obstacle": obstacle,
                        "predicted_depth_mm": depth_mm, "why": [why]}
            return
        if why not in cur["why"]:
            cur["why"].append(why)
        if depth_mm is not None and (cur["predicted_depth_mm"] is None
                                     or depth_mm > cur["predicted_depth_mm"]):
            cur["predicted_depth_mm"] = depth_mm

    v = set(check.verdict.v_pairs)
    failing = {f.pair for f in check.verdict.failures}
    for key, info in check.pairs.items():
        link, _sep, obstacle = key.partition("|")
        if key not in v and key not in failing and info.min_m >= info.allowance_m:
            continue
        depth = round(max(0.0, -info.min_m) * 1000.0, 3)
        why = "failing check" if key in failing else (
            "starts under its allowance" if key in v else "goes under its allowance")
        for b in _bodies(link):
            add(b, obstacle, link, obstacle, depth, why)
    for f in check.verdict.failures:
        if f.pair.startswith("table|"):
            link = f.pair.split("|", 1)[1]
            for b in _bodies(link):
                for s in CR.SUPPORT_BODIES:
                    add(b, s, link, "table", round(max(0.0, -f.value_m) * 1000.0, 3),
                        "failing check")
    for link, worst in check.table_min_m.items():
        if worst < 0.0:
            for b in _bodies(link):
                for s in CR.SUPPORT_BODIES:
                    add(b, s, link, "table", round(-worst * 1000.0, 3),
                        "below the table on the path")
    if stop_pair and len(stop_pair) == 2 and all(stop_pair):
        add(str(stop_pair[0]), str(stop_pair[1]), "", "", None,
            "stopped an earlier flight of this kind")
    return sorted(out.values(), key=lambda d: d["bodies"])


def failing_summary(check: Any) -> Tuple[int, float, List[Dict[str, Any]]]:
    """``(how many checks fail, the worst violation in metres, the failures)`` of
    the model check."""
    fails = [f for f in check.verdict.failures]
    worst = 0.0
    for f in fails:
        worst = max(worst, float(f.allowance_m) - float(f.value_m))
    return len(fails), worst, [f.to_dict() for f in fails]


def rank_key(n_failing: int, worst_m: float, cand: Any,
             needed_posture: Optional[str]) -> Tuple[Any, ...]:
    """§3's order: fewest failing checks, smallest worst violation, then §2.3's."""
    return (int(n_failing), round(float(worst_m), 9),
            0 if (needed_posture and cand.arrival_posture == needed_posture) else 1,
            round(cand.swept_joint_deg, 6), cand.id)


def consequences(flight: Mapping[str, Any], *, before: Optional[Mapping[str, Sequence[float]]] = None,
                 after: Optional[Mapping[str, Sequence[float]]] = None) -> Dict[str, Any]:
    """The MEASURED consequences of an override flight (§3), from
    `FlightResult.to_dict()` and, when given, each object's pose before and after
    (the panel's live view).  Every contact pair the monitor saw, aggregated:
    its steps, maximum normal force and minimum distance (the negative of the
    deepest penetration); each object's displacement; whether the board was
    disturbed beyond `OBJECT_DRIFT_TOL`; the final posture."""
    pairs: Dict[Tuple[str, str], Dict[str, Any]] = {}
    for c in flight.get("contacts") or []:
        con = c.get("contact") or {}
        key = tuple(sorted((str(con.get("body1")), str(con.get("body2")))))
        p = pairs.setdefault(key, {"bodies": list(key), "steps": 0, "max_force_n": None,
                                   "min_distance_m": None, "predicted": False,
                                   "allowed_by_rules": True, "legs": []})
        p["steps"] += int(con.get("samples") or 0)
        f = c.get("max_force_n")
        if f is not None and (p["max_force_n"] is None or f > p["max_force_n"]):
            p["max_force_n"] = round(float(f), 4)
        d = -float(con.get("deepest_m") or 0.0)
        if p["min_distance_m"] is None or d < p["min_distance_m"]:
            p["min_distance_m"] = round(d, 6)
        p["predicted"] = p["predicted"] or bool(c.get("predicted"))
        p["allowed_by_rules"] = p["allowed_by_rules"] and bool(c.get("allowed"))
        if c.get("leg") is not None and c.get("leg") not in p["legs"]:
            p["legs"].append(c.get("leg"))
    disp = {k: float(v) for k, v in (flight.get("object_displacement_m") or {}).items()}
    if before and after:
        for k, a in before.items():
            b = after.get(k)
            if b is not None:
                d = sum((float(x) - float(y)) ** 2 for x, y in zip(a, b)) ** 0.5
                disp[k] = max(disp.get(k, 0.0), d)
    over = {k: round(v, 6) for k, v in disp.items() if v > R.OBJECT_DRIFT_TOL}
    return {"contacts": sorted(pairs.values(), key=lambda d: d["bodies"]),
            "unpredicted_contacts": [p["bodies"] for p in pairs.values()
                                     if not p["predicted"] and not p["allowed_by_rules"]],
            "object_displacement_m": {k: round(v, 6) for k, v in sorted(disp.items())},
            "board_disturbed": bool(over), "over_drift_tolerance_m": over,
            "drift_tolerance_m": R.OBJECT_DRIFT_TOL,
            "max_pad_force_n": flight.get("max_pad_force_n"),
            "final_posture": flight.get("final_posture"),
            "arrived": bool(flight.get("arrived")),
            "stop_reason": flight.get("stop_reason"),
            "input_source": "sim_truth"}


def signature(failing: Iterable[Mapping[str, Any]]) -> List[str]:
    """The failing checks as ``rule:pair`` strings: what the operator accepted.
    The flight re-checks the path and refuses if a pair fails that is not here."""
    return sorted({"%s:%s" % (f.get("rule"), f.get("pair")) for f in failing})
