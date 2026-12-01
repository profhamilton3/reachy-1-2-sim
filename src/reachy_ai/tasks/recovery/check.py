"""The model check of a candidate path, and the ranking (design note §2.2, §2.3).

WHAT IS CHECKED, per sample of the path (predicted from the measured pose, the
hand at the aperture it has during that leg):

  * every arm link (upper arm, forearm, hand tube: `link_capsules(hand="tube")`,
    the only hand model the whole-arm preflight uses) against every obstacle of
    ``scene.obstacle_ids(include_static=True)``, with the object poses updated
    from the LIVE state;
  * where the hand is BESIDE a part, the thumb pad, finger pad and palm boxes
    against the part's measured box (`grasp_alignment.obb_separation`, as the
    crane's `_pad_series` does).  For such a part the hand TUBE is replaced by
    those boxes, as the crane's withdrawal replaces it
    (`TargetContact(hand_contact=True)`): the tube is an envelope around the
    hand, so it is inside a part the open jaw is beside, by construction;
  * the table (`grasp_alignment.table_clearance`: upper arm and forearm
    capsules, the two pad boxes and the palm).

SAMPLING.  Links at <= `ARM_PATH_MAX_SAMPLE_STEP_DEG` (2 deg); pad boxes at
0.25 deg (`grasp_alignment.route_clearance`'s step) for a part the hand is
beside; the table at 0.5 deg (`judge_way_out`'s step for the table).  Each pair
is judged on its own series.

ALLOWANCES are the existing ones and nothing here re-derives them: links
`WHOLE_ARM_MARGIN_M` (0), pad boxes `crane_pick_live.prediction_tolerance` of
the distance the jaw-gap centre travels (at most 0.494 mm).

Then `rule55` judges the series.  The only table exemption is the DECLARED REST
SUPPORT PAIRS (owner decision 2026-11-29): the forearm and the thumb frame's
boxes (thumb pad, palm), never the finger pad and never another object.  They
are exempt from the START when it is within `RESEAT_RADIUS_DEG` of REST on every
gross joint, and at the END of a path that arrives at REST, from the first
sample from which the arm stays within the posture tolerance of REST (they may be
no deeper there than the model's own clearance at `rig_routes.REST`,
`declared_rest_clearances`).  The start exemption of a RE-SEAT bounds each pair
by max(its start depth, its declared REST depth); that of a RETREAT
(`Candidate.is_retreat`) lets a pair below the table at the start only get
strictly shallower until it clears (owner decision 2026-11-30, rule version 2).

Re-applying the unchanged clearance rule to the start state is NOT a check: it
rejects the start again, which is the deadlock the #55 rule fixes.

Pure: geometry only; no SDK, no sockets.
"""

from __future__ import annotations

import dataclasses
import math
from dataclasses import dataclass, field
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from reachy_ai.motion import grasp_alignment as G
from reachy_ai.motion import kinematics as K
from reachy_ai.motion import rig_routes as R
from reachy_ai.scene.awareness import SceneModel, segment_object_distance
from reachy_ai.tasks import crane_pick_live as C
from reachy_ai.tasks import recovery_defaults as D
from reachy_ai.tasks.recovery.paths import Candidate, Sample, sample_path
from reachy_ai.tasks.recovery import allowance as AL
from reachy_ai.tasks.recovery.baseline import RestContactBaseline, load_baseline
from reachy_ai.tasks.recovery.rule55 import (Rule55Verdict, TableExemption,
                                             exempt_bound_m, rule55)

#: Sample spacing, degrees: links (the whole-arm check's), pad boxes
#: (`route_clearance`'s) and the table (`judge_way_out`'s).
LINK_STEP_DEG = K.ARM_PATH_MAX_SAMPLE_STEP_DEG
PAD_STEP_DEG = 0.25
TABLE_STEP_DEG = 0.5

#: A part counts as "beside the hand" when any of the thumb pad, finger pad or
#: palm comes within this of its box at a link-spacing sample, metres.  An
#: IMPLEMENTATION CHOICE, not a §0.1 tunable: it only decides which parts get
#: the 0.25 deg pad judgement, and is wider than the hand tube's largest radius
#: (`kinematics.hand_radius`, 0.115 m) so no part the tube could reach is missed.
BESIDE_PART_M = 0.12

PAD_LINKS = ("thumb_pad", "finger_pad", "palm")
#: The table links whose contact the REST target declares: `r_forearm` and
#: `r_gripper_thumb` (the thumb frame carries the thumb pad, the palm and the
#: back of the hand).
REST_CONTACT_LINKS = ("forearm", "thumb_pad", "palm")


def pair_key(link: str, obstacle: str) -> str:
    return "%s|%s" % (link, obstacle)


@dataclass(frozen=True)
class PairInfo:
    start_m: float
    min_m: float
    allowance_m: float
    in_v: bool
    samples: int

    def to_dict(self) -> Dict[str, object]:
        return {"start_mm": round(self.start_m * 1000.0, 3),
                "min_mm": round(self.min_m * 1000.0, 3),
                "allowance_mm": round(self.allowance_m * 1000.0, 3),
                "in_v": self.in_v, "samples": self.samples}


@dataclass
class CandidateCheck:
    """A checked candidate: the #55 verdict and the numbers behind it."""

    candidate: Candidate
    verdict: Rule55Verdict
    pairs: Dict[str, PairInfo]
    table_min_m: Dict[str, float]
    beside_parts: Tuple[str, ...]
    steps_deg: Dict[str, float]
    pad_allowance_m: float
    rest_exempt_from: Optional[int]
    #: Start within `RESEAT_RADIUS_DEG` of REST on every gross joint.
    start_exempt: bool = False
    #: The start exemption is a retreat's: strictly separating, no bound.
    start_separating: bool = False
    declared_rest_clearance_m: Dict[str, float] = field(default_factory=dict)
    #: link -> the least table clearance an exempt pair may have at any sample
    #: (`rule55.exempt_bound_m`); empty without a start exemption.
    exempt_bounds_m: Dict[str, float] = field(default_factory=dict)
    live_object_ids: Tuple[str, ...] = ()

    @property
    def passed(self) -> bool:
        return self.verdict.passed

    @property
    def min_after_v_m(self) -> float:
        v = self.verdict.min_after_v_m
        return -math.inf if v is None else v

    def failing_checks(self) -> List[Dict[str, object]]:
        return [f.to_dict() for f in self.verdict.failures]

    def to_dict(self, max_pairs: int = 12) -> Dict[str, object]:
        """JSON for the record and the proposal set: the verdict, the pairs in
        V and the tightest ``max_pairs``, and what was sampled how."""
        keep = set(self.verdict.v_pairs)
        for k, _ in sorted(self.pairs.items(), key=lambda kv: kv[1].min_m)[:max_pairs]:
            keep.add(k)
        return {
            "candidate": self.candidate.id,
            "verdict": self.verdict.to_dict(),
            "pairs": {k: self.pairs[k].to_dict() for k in sorted(keep)},
            "pairs_total": len(self.pairs),
            "table_min_mm": {k: round(v * 1000.0, 3)
                             for k, v in sorted(self.table_min_m.items())},
            "beside_parts": list(self.beside_parts),
            "steps_deg": dict(self.steps_deg),
            "pad_allowance_mm": round(self.pad_allowance_m * 1000.0, 4),
            "rest_exemption_from_sample": self.rest_exempt_from,
            "rest_exemption_from_start": self.start_exempt,
            "start_exemption_kind": (None if not self.start_exempt else
                                     "separating" if self.start_separating
                                     else "bound"),
            "exempt_bounds_mm": {k: round(v * 1000.0, 3)
                                 for k, v in sorted(self.exempt_bounds_m.items())},
            "declared_rest_clearance_mm": {
                k: round(v * 1000.0, 3)
                for k, v in sorted(self.declared_rest_clearance_m.items())},
            "table_exemptions": [dict(e) for e in self.verdict.table_exemptions],
            "input_source": "sim_truth",
            "live_objects": list(self.live_object_ids),
        }


def live_scene(scene: SceneModel, poses: Optional[Mapping[str, Sequence[float]]] = None,
               quats: Optional[Mapping[str, Sequence[float]]] = None) -> SceneModel:
    """A COPY of ``scene`` with the live object centres (and orientations,
    wxyz) applied.  The caller's scene is never mutated."""
    out = scene.copy()
    if poses:
        out.update_poses(dict(poses))
    for oid, q in (quats or {}).items():
        obj = out.objects.get(oid)
        if obj is not None:
            # `SceneModel.update_poses` moves centres only; an object lying on
            # its side is a different box, so the orientation is applied too.
            out._objects[oid] = dataclasses.replace(
                obj, quat=tuple(float(v) for v in q))
    return out


def _collidable(scene: SceneModel, ids: Sequence[str]) -> List[str]:
    return [i for i in ids if scene.get(i).collides]


def _beside_parts(samples: Sequence[Sample], scene: SceneModel) -> List[str]:
    """The parts the hand comes within `BESIDE_PART_M` of anywhere on the path.

    Each pair is first screened with `grasp_alignment.separation_lower_bounds`
    (a proven LOWER bound on `obb_separation`, used by the crane's own checks to
    skip pairs that cannot matter): a pair whose bound is already at or beyond
    the radius cannot be beside, and only the rest are measured exactly.
    """
    parts = _collidable(scene, scene.manipulable_ids())
    if not parts:
        return []
    boxes = [G.object_box(scene.get(oid)) for oid in parts]
    centres, radii = G.box_bounds(boxes)
    beside = set()
    for s in samples:
        h = G.hand_frames(s.joints, s.gripper_deg)
        for hb in (h.thumb, h.finger, h.palm):
            lower = G.separation_lower_bounds(hb, centres, radii)
            for i in np.nonzero(lower < BESIDE_PART_M)[0]:
                if parts[int(i)] in beside:
                    continue
                if G.obb_separation(hb, boxes[int(i)]) < BESIDE_PART_M:
                    beside.add(parts[int(i)])
    return [p for p in parts if p in beside]


def _pad_allowance(samples: Sequence[Sample]) -> float:
    """`prediction_tolerance` of how far the jaw-gap centre travels over the
    path, at least one rung (the crane's own rule in `judge_way_out`)."""
    mids = [G.hand_frames(s.joints, s.gripper_deg).gap_mid for s in samples]
    travel = sum(float(np.linalg.norm(b - a)) for a, b in zip(mids, mids[1:]))
    return C.prediction_tolerance(max(travel, C.CraneSpec().rung_m))


def declared_rest_clearances(scene: SceneModel) -> Dict[str, float]:
    """The declared REST depth of each exempt pair: the model's own table
    clearance at `rig_routes.REST` (hand shut), for `REST_CONTACT_LINKS`.  A
    negative number: the pair rests on the table.  Computed, never typed in, so
    a geometry change (#210) moves it and a test that pins it notices."""
    q = [R.REST[n] for n in R.ARM7]
    by = G.table_clearance(scene, [q], R.REST["r_gripper"]).by_link
    return {link: float(by[link]) for link in REST_CONTACT_LINKS}


def _start_within_reseat_radius(sample: Sample) -> bool:
    """Is every gross joint of ``sample`` within `RESEAT_RADIUS_DEG` of REST?"""
    return all(abs(float(sample.joints[R.ARM7.index(n)]) - float(R.REST[n]))
               <= D.RESEAT_RADIUS_DEG for n in R.GROSS_JOINTS)


def _rest_exemption(cand: Candidate, tsamples: Sequence[Sample]) -> Optional[int]:
    """First table-sample index from which every remaining sample is at REST
    (`posture_of`), on a path that arrives at REST; else None."""
    if not cand.ends_at_rest or not tsamples:
        return None
    first = None
    for i in range(len(tsamples) - 1, -1, -1):
        pose = dict(zip(R.ARM7, tsamples[i].joints))
        if R.posture_of(pose) == R.POSTURE_REST:
            first = i
        else:
            break
    return first


def check_candidate(
        cand: Candidate, scene: SceneModel, *,
        live_poses: Optional[Mapping[str, Sequence[float]]] = None,
        live_quats: Optional[Mapping[str, Sequence[float]]] = None,
        beside_parts: Optional[Sequence[str]] = None,
        limits: Optional[C.CraneLimits] = None) -> CandidateCheck:
    """Check one candidate against ``scene`` with the live object poses.

    ``beside_parts``: the parts to judge by pad boxes; default, detected from the
    path (`BESIDE_PART_M`).  ``limits``: default `CraneLimits()`; only
    `separation_start_floor_m` is used.

    Raises ValueError if the scene has no table (rule 4 could not be judged; a
    check that skipped it would pass what it did not look at).
    """
    if scene.table is None:
        raise ValueError("the scene has no table, so rule 4 cannot be judged")
    limits = limits or C.CraneLimits()
    sc = live_scene(scene, live_poses, live_quats)
    link_samples = sample_path(cand.points, cand.offset, LINK_STEP_DEG)
    ids = _collidable(sc, sc.obstacle_ids(include_static=True))

    beside = (list(beside_parts) if beside_parts is not None
              else _beside_parts(link_samples, sc))
    beside = [b for b in beside if b in ids]
    pad_allow = _pad_allowance(link_samples)

    series: Dict[str, List[float]] = {}
    allowances: Dict[str, float] = {}

    # Links against every obstacle (the hand tube is replaced by the pad boxes
    # for a part the hand is beside).
    for s in link_samples:
        caps = K.link_capsules(s.joints, "right", s.gripper_deg, hand="tube")
        for oid in ids:
            obj = sc.get(oid)
            for link, p0, p1, radius in caps:
                if link == "hand" and oid in beside:
                    continue
                d, _at = segment_object_distance(obj, p0, p1, radius)
                key = pair_key(link, oid)
                series.setdefault(key, []).append(float(d))
                allowances[key] = K.WHOLE_ARM_MARGIN_M

    # Pad boxes against the parts the hand is beside, at the fine spacing.
    pad_steps = LINK_STEP_DEG
    if beside:
        pad_steps = PAD_STEP_DEG
        pad_samples = sample_path(cand.points, cand.offset, PAD_STEP_DEG)
        boxes = {oid: G.object_box(sc.get(oid)) for oid in beside}
        for s in pad_samples:
            h = G.hand_frames(s.joints, s.gripper_deg)
            for oid, box in boxes.items():
                for link, hb in (("thumb_pad", h.thumb), ("finger_pad", h.finger),
                                 ("palm", h.palm)):
                    key = pair_key(link, oid)
                    series.setdefault(key, []).append(float(G.obb_separation(hb, box)))
                    allowances[key] = pad_allow

    # The table.
    tsamples = sample_path(cand.points, cand.offset, TABLE_STEP_DEG)
    table_series: Dict[str, List[float]] = {}
    for s in tsamples:
        rep = G.table_clearance(sc, [list(s.joints)], s.gripper_deg)
        for link, d in rep.by_link.items():
            table_series.setdefault(link, []).append(float(d))
    first_exempt = _rest_exemption(cand, tsamples)
    start_exempt = bool(tsamples) and _start_within_reseat_radius(tsamples[0])
    declared = declared_rest_clearances(sc)
    separating = bool(cand.is_retreat)
    exempt = TableExemption(declared, from_start=start_exempt,
                            arrival_from=first_exempt, start_separating=separating)
    bounds = ({l: exempt_bound_m(table_series[l][0], declared[l])
               for l in REST_CONTACT_LINKS if l in table_series}
              if start_exempt and not separating else {})

    verdict = rule55(series, allowances, limits.separation_start_floor_m,
                     table_series, exempt, version=D.RETREAT_RULE_VERSION)
    v = set(verdict.v_pairs)
    pairs = {k: PairInfo(series[k][0], min(series[k]), allowances[k], k in v,
                         len(series[k])) for k in series}
    return CandidateCheck(
        candidate=cand, verdict=verdict, pairs=pairs,
        table_min_m={l: min(c) for l, c in table_series.items()},
        beside_parts=tuple(sorted(beside)),
        steps_deg={"links": LINK_STEP_DEG, "pads": pad_steps,
                   "table": TABLE_STEP_DEG},
        pad_allowance_m=pad_allow, rest_exempt_from=first_exempt,
        start_exempt=start_exempt, start_separating=start_exempt and separating,
        declared_rest_clearance_m=declared,
        exempt_bounds_m=bounds,
        live_object_ids=tuple(sorted((live_poses or {}).keys())))


def reseat_allowance(chk: CandidateCheck, scene: SceneModel, *,
                     baseline: Optional[RestContactBaseline] = None,
                     live_poses: Optional[Mapping[str, Sequence[float]]] = None,
                     live_quats: Optional[Mapping[str, Sequence[float]]] = None
                     ) -> Optional[AL.ReseatAllowance]:
    """The in-flight allowance for a checked REST re-seat, or None.

    Only a candidate whose contact route is `RESEAT_REST` and whose start is
    within the radius of REST (a start exemption) gets one: a retreat never does.
    ``baseline`` defaults to the stored file (`baseline.load_baseline`), which
    raises if it is missing: no baseline, no cap, no allowance.
    """
    if chk.candidate.contact_route != AL.ROUTE or not chk.start_exempt \
            or not chk.exempt_bounds_m:
        return None
    sc = live_scene(scene, live_poses, live_quats)

    def table_clearance(pose):
        q = [pose[n] for n in R.ARM7]
        by = G.table_clearance(sc, [q], pose["r_gripper"]).by_link
        return {l: float(by[l]) for l in REST_CONTACT_LINKS}

    return AL.ReseatAllowance(dict(chk.exempt_bounds_m), table_clearance,
                              baseline or load_baseline())


def check_candidates(cands: Sequence[Candidate], scene: SceneModel, **kw
                     ) -> List[CandidateCheck]:
    return [check_candidate(c, scene, **kw) for c in cands]


def rank_candidates(checks: Sequence[CandidateCheck],
                    needed_posture: Optional[str] = None) -> List[CandidateCheck]:
    """The PASSING candidates, best first (design note §2.3):

      1. the one that arrives at the posture the original instruction needs
         (PRESENT for a wave, for example), if any;
      2. then the shortest swept joint length;
      3. then the largest minimum clearance once V has cleared.

    `normal` mode ranks no stored strategy.  Ties break on the id, so the order
    is deterministic.
    """
    passing = [c for c in checks if c.passed]
    return sorted(passing, key=lambda c: (
        0 if (needed_posture and c.candidate.arrival_posture == needed_posture) else 1,
        round(c.candidate.swept_joint_deg, 6),
        -round(c.min_after_v_m, 9),
        c.candidate.id))
