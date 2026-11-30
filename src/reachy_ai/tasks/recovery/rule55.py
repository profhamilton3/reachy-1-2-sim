"""The #55 rule: a checked retreat from a start that is already under an allowance
(design note §2.3).  Pure: it judges per-pair clearance series, nothing else.

WHY IT EXISTS.  The whole-arm check and the crane's way-out check both refuse a
path whose clearance is under its allowance at ANY sample.  Applied to a retreat
that starts beside a part, that rejects the start again, which is the deadlock
(2026-10-07: 0.46 mm of finger clearance against a 0.494 mm allowance).  This is
the roadmap's "Deferred under #55" rule.  It generalises ADR-0008's separating
retreat (`crane_pick_live.judge_way_out(separating=...)`,
`CraneLimits.separation_start_floor_m`) from two pads to every checked pair.

THE RULE.  ``c_i(s)`` is the clearance of pair i (an arm link or a pad against an
obstacle) at sample s, ``A_i`` its allowance, and ``V`` the pairs with
``c_i(0) < A_i``.  A candidate passes only if:

  1. NO DEEP START: every i in V has ``c_i(0) >= -floor`` (the floor is
     `CraneLimits.separation_start_floor_m`, 0.5 mm).
  2. STRICTLY SEPARATING: every i in V has ``c_i(s+1) > c_i(s)`` at every sample
     until ``c_i >= A_i``, and ``c_i >= A_i`` from then on.
  3. NOTHING ELSE GETS WORSE: every i not in V has ``c_i(s) >= A_i`` at every
     sample.
  4. THE TABLE: no arm link below the table surface (``table_clearance >= 0``),
     except the DECLARED REST SUPPORT PAIRS (forearm, thumb pad and palm against
     the table, never the finger pad and never any other object; owner decisions
     2026-11-29).  From a start within `RESEAT_RADIUS_DEG` of REST on every gross
     joint, such a pair is, at EVERY sample, no deeper than ``max(its start
     depth, its declared REST depth)``; and at the END of a path that arrives at
     REST it is no deeper than its declared REST depth (the model's own
     clearance at `rig_routes.REST`, passed in; no number is hard-coded here).
     Without the start exemption it is exempt only in the arrival phase, from
     the first sample from which the arm stays within the posture tolerance of
     REST.  The exemption used, why, the bound and each pair's depth profile are
     in the verdict.

The rule is versioned (`RETREAT_RULE_VERSION`) and the version is recorded with
every verdict.  The allowances are NOT re-derived here: the caller passes the
existing ones (`WHOLE_ARM_MARGIN_M` for links, `prediction_tolerance` for pads).

Python 3.8 compatible.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from reachy_ai.tasks import recovery_defaults as D

RULE_NAMES = {
    1: "no deep start",
    2: "strictly separating",
    3: "nothing else gets worse",
    4: "the table",
}


@dataclass(frozen=True)
class Failure:
    """The first failing pair of a rule, with the numbers."""

    rule: int
    pair: str
    sample: int
    value_m: float
    allowance_m: float
    detail: str

    def to_dict(self) -> Dict[str, object]:
        return {"rule": self.rule, "rule_name": RULE_NAMES[self.rule],
                "pair": self.pair, "sample": self.sample,
                "value_m": round(self.value_m, 6),
                "allowance_m": round(self.allowance_m, 6),
                "detail": self.detail}


#: Slack for "no deeper than the declared REST depth" and "not deeper than the
#: sample before", metres: floating-point noise, not a tolerance.
_DEPTH_EPS_M = 1e-9


@dataclass(frozen=True)
class TableExemption:
    """The REST support exemption of rule 4 (owner decision 2026-11-29).

    ``declared_clearance_m``: link -> the model's table clearance at REST (a
    negative number: the pair rests ON the table).  Its keys are the exempt
    links.  ``from_start``: the start is within `RESEAT_RADIUS_DEG` of REST on
    every gross joint.  ``arrival_from``: the first sample index from which the
    arm stays within the posture tolerance of REST to the end of a path that
    arrives at REST, else None.
    """

    declared_clearance_m: Mapping[str, float]
    from_start: bool = False
    arrival_from: Optional[int] = None

    @property
    def links(self) -> Tuple[str, ...]:
        return tuple(sorted(self.declared_clearance_m))


@dataclass(frozen=True)
class Rule55Verdict:
    """The verdict.  ``rules`` maps 1-4 to pass/fail; ``failures`` holds the
    first failing pair of each failed rule; ``min_clearance_m`` is each pair's
    minimum; ``min_after_v_m`` is the smallest clearance of any pair once V has
    cleared (the ranking's third key; None with no samples)."""

    version: int
    passed: bool
    v_pairs: Tuple[str, ...]
    rules: Dict[int, bool]
    failures: Tuple[Failure, ...]
    min_clearance_m: Dict[str, float]
    min_after_v_m: Optional[float]
    cleared_at: Dict[str, int] = field(default_factory=dict)
    #: The exempt table pairs the path actually used (below the table at a
    #: sample the exemption covered): why, and each one's depth profile.
    table_exemptions: Tuple[Dict[str, Any], ...] = ()

    def first_failure(self) -> Optional[Failure]:
        return self.failures[0] if self.failures else None

    def to_dict(self) -> Dict[str, object]:
        return {
            "retreat_rule_version": self.version,
            "passed": self.passed,
            "in_v": list(self.v_pairs),
            "rules": {str(k): {"name": RULE_NAMES[k], "passed": v}
                      for k, v in sorted(self.rules.items())},
            "failures": [f.to_dict() for f in self.failures],
            "min_after_v_m": (None if self.min_after_v_m is None
                              else round(self.min_after_v_m, 6)),
            "table_exemptions": [dict(e) for e in self.table_exemptions],
        }


def _check_rule_2(pair: str, c: Sequence[float], a: float
                  ) -> Tuple[Optional[Failure], Optional[int]]:
    """Strictly increasing while under ``a``; at or above ``a`` from then on.
    Returns (failure, index at which it cleared)."""
    n = len(c)
    cleared: Optional[int] = None
    for s in range(n):
        if cleared is not None:
            if c[s] < a:
                return Failure(2, pair, s, c[s], a,
                               "it cleared its allowance and then fell back "
                               "under it"), cleared
            continue
        if c[s] >= a:
            cleared = s
            continue
        # Still under the allowance at s: it must keep increasing and must
        # clear before the path ends.
        if s + 1 >= n:
            return Failure(2, pair, s, c[s], a,
                           "the path ends with the pair still under its "
                           "allowance"), None
        if not c[s + 1] > c[s]:
            return Failure(2, pair, s + 1, c[s + 1], a,
                           "the clearance does not increase (%.6f -> %.6f) "
                           "while the pair is under its allowance"
                           % (c[s], c[s + 1])), None
    return None, cleared


def exempt_bound_m(c0: float, declared: float) -> float:
    """The clearance floor of an exempt pair that starts within the radius of
    REST: no deeper than ``max(start depth, declared REST depth)``, i.e. a
    clearance of at least ``min(start clearance, declared clearance)``."""
    return min(float(c0), float(declared))


def _check_exempt_link(link: str, c: Sequence[float], ex: TableExemption
                       ) -> Tuple[Optional[Failure], Optional[Dict[str, Any]]]:
    """Rule 4 for one exempt link.  Returns (failure, usage record or None).

    FROM A START WITHIN THE RADIUS (``from_start``): at EVERY sample the pair is
    no deeper than ``max(its start depth, its declared REST depth)``
    (`exempt_bound_m`).  Without a start exemption it must stay at or above the
    table until the ARRIVAL phase (``arrival_from`` to the end of a path that
    arrives at REST), which is not judged sample by sample.  On arrival the END
    sample must be no deeper than the declared REST depth, whichever way the
    path began.
    """
    pair = "table|%s" % link
    n = len(c)
    declared = float(ex.declared_clearance_m[link])
    bound = exempt_bound_m(c[0], declared) if ex.from_start else None
    for t, v in enumerate(c):
        in_arrival = ex.arrival_from is not None and t >= ex.arrival_from
        if bound is not None:
            floor = bound
        elif in_arrival:
            continue
        else:
            floor = 0.0
        if v < floor - _DEPTH_EPS_M:
            if bound is not None:
                what = ("deeper than max(its start depth %.3f mm, its declared "
                        "REST depth %.3f mm)" % (-c[0] * 1000.0, -declared * 1000.0))
                return Failure(4, pair, t, v, floor,
                               "the exempt %s is %.3f mm below the table, %s"
                               % (link, -v * 1000.0, what)), None
            return Failure(
                4, pair, t, v, 0.0,
                "the %s would be %.3f mm below the table surface (it is exempt "
                "only from a start within the reseat radius of REST, and at "
                "REST)" % (link, -v * 1000.0)), None
    used_arrival = False
    if ex.arrival_from is not None:
        used_arrival = min(c[int(ex.arrival_from):]) < 0.0
        if c[-1] < declared - _DEPTH_EPS_M:
            return Failure(
                4, pair, n - 1, c[-1], declared,
                "the %s arrives %.3f mm below the table, deeper than its "
                "declared REST depth of %.3f mm"
                % (link, -c[-1] * 1000.0, -declared * 1000.0)), None
    used_start = bool(ex.from_start and min(c) < 0.0)
    if not (used_start or used_arrival):
        return None, None
    reasons = []
    if used_start:
        reasons.append("start within the reseat radius of REST")
    if used_arrival:
        reasons.append("end at REST")
    cleared = None
    if c[0] < 0.0:
        cleared = next((t for t, v in enumerate(c) if v >= 0.0), None)
    mm = lambda v: round(v * 1000.0, 3)
    rec: Dict[str, Any] = {
        "link": link, "reasons": reasons,
        "declared_rest_clearance_mm": mm(declared),
        "profile_mm": {            # clearance to the table: negative is below it
            "start": mm(c[0]), "min": mm(min(c)), "max": mm(max(c)),
            "end": mm(c[-1]), "samples": n},
        "max_depth_mm": mm(max(0.0, -min(c))),
        "cleared_at_sample": cleared,
        "arrived_at_sample": ex.arrival_from if used_arrival else None,
    }
    if bound is not None:
        rec["bound_clearance_mm"] = mm(bound)
        rec["bound_depth_mm"] = mm(-bound)
        rec["bound_is"] = ("start depth" if c[0] < declared
                           else "declared REST depth")
    return None, rec


def rule55(series: Mapping[str, Sequence[float]],
           allowances: Mapping[str, float],
           floor_m: float,
           table_series: Optional[Mapping[str, Sequence[float]]] = None,
           table_exemption: Optional[TableExemption] = None,
           version: Optional[int] = None) -> Rule55Verdict:
    """Apply the #55 rule.

    ``series``: pair -> clearance (m) at each sample, in path order; every pair
    needs an entry in ``allowances`` (m) and a non-empty series.
    ``floor_m``: how deep a pair in V may START (`separation_start_floor_m`).
    ``table_series``: arm link -> clearance (m) to the table surface at each
    sample (rule 4).
    ``table_exemption``: the REST support exemption of rule 4 (see the module
    doc); None: no exemption, every link must stay at or above the table.

    A pair missing from ``allowances`` or with an empty series raises
    ValueError: a rule that silently skipped a pair would be a rule that
    passes what it did not check.
    """
    version = D.RETREAT_RULE_VERSION if version is None else int(version)
    table_series = table_series or {}
    exempt = table_exemption
    for pair, c in series.items():
        if pair not in allowances:
            raise ValueError("no allowance for pair %r" % pair)
        if len(c) == 0:
            raise ValueError("empty clearance series for pair %r" % pair)

    pairs = sorted(series)
    v = tuple(p for p in pairs if series[p][0] < allowances[p])
    v_set = set(v)
    failures: List[Failure] = []
    ok = {1: True, 2: True, 3: True, 4: True}
    cleared_at: Dict[str, int] = {}

    # Rule 1.
    for p in v:
        c0 = series[p][0]
        if c0 < -floor_m:
            ok[1] = False
            failures.append(Failure(
                1, p, 0, c0, allowances[p],
                "it starts %.3f mm into the obstacle, deeper than the "
                "%.3f mm an arm may start from automatically"
                % (-c0 * 1000.0, floor_m * 1000.0)))
            break

    # Rule 2.
    for p in v:
        fail, cleared = _check_rule_2(p, series[p], allowances[p])
        if cleared is not None:
            cleared_at[p] = cleared
        if fail is not None and ok[2]:
            ok[2] = False
            failures.append(fail)

    # Rule 3.
    for p in pairs:
        if p in v_set:
            continue
        a = allowances[p]
        for s, val in enumerate(series[p]):
            if val < a:
                ok[3] = False
                failures.append(Failure(
                    3, p, s, val, a,
                    "a pair that started clear is %.3f mm under its "
                    "allowance" % ((a - val) * 1000.0)))
                break
        if not ok[3]:
            break

    # Rule 4.
    used: List[Dict[str, Any]] = []
    for link in sorted(table_series):
        c = table_series[link]
        if exempt is not None and link in exempt.declared_clearance_m:
            fail, rec = _check_exempt_link(link, c, exempt)
            if rec is not None:
                used.append(rec)
        else:
            fail = None
            for s_, val in enumerate(c):
                if val < 0.0:
                    fail = Failure(4, "table|%s" % link, s_, val, 0.0,
                                   "the %s would be %.3f mm below the table "
                                   "surface" % (link, -val * 1000.0))
                    break
        if fail is not None:
            ok[4] = False
            failures.append(fail)           # one per link: all are reported

    # Smallest clearance once V has cleared (pairs in V count from the sample
    # they cleared, the rest over the whole path); None if some V pair never did.
    mins = {p: min(series[p]) for p in pairs}
    after: List[float] = []
    for p in pairs:
        start = cleared_at.get(p, 0) if p in v_set else 0
        if p in v_set and p not in cleared_at:
            continue
        after.append(min(series[p][start:]))
    min_after = min(after) if after else None

    failures.sort(key=lambda f: f.rule)
    return Rule55Verdict(
        version=version, passed=all(ok.values()), v_pairs=v, rules=ok,
        failures=tuple(failures), min_clearance_m=mins,
        min_after_v_m=min_after, cleared_at=cleared_at,
        table_exemptions=tuple(used))
