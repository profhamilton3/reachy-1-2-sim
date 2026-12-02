"""The resting-contact noise of the rollout (#248b, owner decision D3a).

From a start, with the goals unchanged, a rollout of 2.0 s in consecutive 0.1 s
windows: how much do a start contact's ``deepest_m`` and ``max_force_n`` vary from
window to window when NOTHING is commanded?  Rule 1 of the rollout (`rollout.judge`)
compares a leg window with the start window; the noise is what that comparison sees
for a contact that merely rests.

The simulator's ``rollout`` takes at most `MAX_ROLLOUT_LEGS` (16) legs and a start
window of at most 1 s, so the 2.0 s are two requests from the same arm state: the
first covers 0.0-1.7 s (the start window and 16 legs), the second its legs 7-9 from a
1.0 s hold (1.7-2.0 s).  A leg of 0.08 s is a 0.1 s window (the goto runs one command
period past it) and a HOLD leg (`{"hold": true}`) holds every goal.

Pure functions and one runner; nothing here changes a rule.  Python 3.8 compatible.
"""

import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

WINDOW_S = 0.1
LEG_S = 0.08
FIRST_LEGS = 16
SECOND_HOLD_S = 1.0
SECOND_LEGS = list(range(7, 10))          # their windows start at 1.7, 1.8, 1.9 s
TOTAL_WINDOWS = 20

#: The rollout's command and tracking constants (`rollout.request_for`), restated
#: for the hold request: the same ones the plan's rollouts use.
COMMON = {"sample_period_s": 0.01, "command_period_s": 0.02, "track_tol_deg": 6.0,
          "retries": 5, "settle_pass_s": 0.8, "max_sim_s": 8.0, "budget_s": 10.0}


def hold_requests(gross_joints: Sequence[str]) -> List[Dict[str, Any]]:
    """The two requests (see the module doc)."""
    common = dict(COMMON, gross_joints=list(gross_joints))
    first = dict(common, hold_s=WINDOW_S, candidates=[
        {"id": "hold_a", "legs": [{"hold": True, "seconds": LEG_S}] * FIRST_LEGS}])
    second = dict(common, hold_s=SECOND_HOLD_S, candidates=[
        {"id": "hold_b", "legs": [{"hold": True, "seconds": LEG_S}] * (max(SECOND_LEGS) + 1)}])
    return [first, second]


def windows_of(replies: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """The 20 consecutive 0.1 s windows from the two replies (0.0-0.1 s the first
    request's start window, then its 16 legs, then the second request's legs 7-9)."""
    a = ((replies[0].get("candidates") or [{}])[0])
    b = ((replies[1].get("candidates") or [{}])[0])
    out = [a.get("start") or {}] + list(a.get("legs") or [])
    legs_b = list(b.get("legs") or [])
    out += [legs_b[i] for i in SECOND_LEGS if i < len(legs_b)]
    return out[:TOTAL_WINDOWS]


def _pairs(w: Dict[str, Any]) -> Dict[str, Dict[str, float]]:
    out: Dict[str, Dict[str, float]] = {}
    for p in w.get("pairs") or ():
        key = "|".join(sorted((str(p.get("body1")), str(p.get("body2")))))
        e = out.setdefault(key, {"deepest_m": 0.0, "max_force_n": 0.0})
        e["deepest_m"] = max(e["deepest_m"], float(p.get("deepest_m") or 0.0))
        e["max_force_n"] = max(e["max_force_n"], float(p.get("max_force_n") or 0.0))
    return out


def percentile(values: Sequence[float], q: float) -> float:
    """The ``q`` percentile (0-100) by linear interpolation; 0.0 for no values."""
    v = sorted(float(x) for x in values)
    if not v:
        return 0.0
    k = (len(v) - 1) * q / 100.0
    lo, hi = int(math.floor(k)), int(math.ceil(k))
    return v[lo] + (v[hi] - v[lo]) * (k - lo)


def _stats(values: Sequence[float]) -> Dict[str, float]:
    return {"median": percentile(values, 50), "p95": percentile(values, 95),
            "max": max(values) if values else 0.0, "n": len(values)}


def spread(windows: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """Per START-CONTACT pair (a pair in the first window): its values window by
    window and two spreads of each measure (``deepest_m``, ``max_force_n``):

    * ``exceed``: how far a later window goes ABOVE the start window (what rule 1
      sees), ``max(0, v_k - v_0)`` for k >= 1;
    * ``step``: the absolute change from the window before, ``|v_k - v_(k-1)|``.

    Each as the median, the 95th percentile and the maximum over the windows.  A pair
    absent from a later window counts as 0 there (it has cleared)."""
    if not windows:
        return {"windows": 0, "pairs": {}}
    first = _pairs(windows[0])
    out: Dict[str, Any] = {"windows": len(windows), "window_s": WINDOW_S, "pairs": {}}
    for key, v0 in sorted(first.items()):
        rec: Dict[str, Any] = {"present_in_windows": 0}
        series = {m: [] for m in ("deepest_m", "max_force_n")}
        for w in windows:
            p = _pairs(w).get(key)
            if p is not None:
                rec["present_in_windows"] += 1
            for m in series:
                series[m].append(0.0 if p is None else p[m])
        for m, vals in series.items():
            exceed = [max(0.0, v - vals[0]) for v in vals[1:]]
            step = [abs(vals[i] - vals[i - 1]) for i in range(1, len(vals))]
            rec[m] = {"start": vals[0], "values": vals, "min": min(vals), "max_value": max(vals),
                      "exceed": _stats(exceed), "step": _stats(step)}
        out["pairs"][key] = rec
    return out


def probe(sim: Any, gross_joints: Sequence[str]) -> Dict[str, Any]:
    """Run the two hold requests on ``sim`` (`SimWs.rollout`) and return the raw replies'
    windows with their spread.  ``ok: False`` and the error when a request failed."""
    replies = []
    for req in hold_requests(gross_joints):
        rep = sim.rollout(req, timeout_s=120.0)
        replies.append(rep)
        if not rep.get("ok", False):
            return {"ok": False, "error": rep.get("error"), "replies": replies}
    wins = windows_of(replies)
    cands = [(r.get("candidates") or [{}])[0] for r in replies]
    return {"ok": True, "windows": wins, "spread": spread(wins),
            "state_sha256": [r.get("state_sha256") for r in replies],
            "sim_step": [r.get("sim_step") for r in replies],
            "complete": [bool(c.get("complete")) for c in cands],
            "stops": [c.get("stop") for c in cands], "input_source": "sim_truth"}
