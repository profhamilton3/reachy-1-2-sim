"""Learning mode's memory: clean attempts, promotion with owner approval, learned
edges and promoted strategies (#214a, design note §5.3-§5.5, §6).

WHAT COUNTS.  Only LEARNING-mode attempts count toward promotion (§5.4).  A
`normal` record is unrated: it neither adds to a count nor resets one.  An
attempt is CLEAN (`unclean_reasons` is empty) only when every one of these holds:

  * it is a learning-mode attempt and not an override (an override never counts,
    §3);
  * no contact the rules disallow (the flight's judged contacts, and no stop on a
    contact);
  * the #55 rule passed (the proposal's verdict);
  * FULL look coverage: the look proceeded with every graded point seen (a
    robot-shadow exemption is not full coverage);
  * the target posture reached (the flight arrived and the posture is the
    target);
  * no object moved beyond `rig_routes.OBJECT_DRIFT_TOL`;
  * rated ``good``.

THE COUNT (§5.4).  Per GROUP: the same strategy (the proposal id, which names the
kind, the target and the lift: ``retreat:joint:PRESENT``), the same context key
(§5.2, with the trigger and the start-pose cluster) and the same identity (every
`compatibility.IDENTITY_FIELDS` field).  The last `PROMOTION_K` learning-mode
attempts of a group must all be clean; any unclean one (an unrated one included)
resets the count.  A group whose last K are clean is a PROMOTION CANDIDATE.

PROMOTION NEEDS THE OWNER (§5.4, §5.5, owner decision 2026-11-30).  Nothing here
promotes by itself.  `approve_edge` / `approve_strategy` write a
`RecoveryPromotionSpec` record with the APPROVER (who) and the UTC time (when),
mark the evidence trials, and return the record id.  The approval is REVOCABLE:
`revoke` records who revoked it, when and why, and from then on the record is not
in force.  A record is also DEMOTED by an unclean flight of what it promoted
(`demote`): a learned edge by any unclean learning-mode flight (or a ``bad``
rating), a promoted strategy by an unclean `normal`-mode run (the §5.4 criteria
without the rating).  A demoted or revoked record needs the whole rule again,
counting from zero.

A LEARNED EDGE (§5.4) is data: the learned start posture (the gross-joint
centroid of the evidence starts; it exists only if every start lies within the
8 deg recognition tolerance of it), the path of the newest evidence attempt and
the target.  It is used in LEARNING MODE ON THE SIMULATOR ONLY, as a proposal of
kind ``learned`` ranked ahead of the defaults, and every flight of it gets the
model check, the look and the contact monitor like any candidate.  It is never
written into `ROUTE_COMPATIBILITY` or any other code.

A PROMOTED STRATEGY (§5.5) is one of the §4 strategy ids (`PROMOTABLE_STRATEGIES`;
none is built until #214b / #214c), promoted only with its acceptance runs
referenced, `PROMOTION_K` clean runs in its scope and the owner's approval.

EVIDENCE IS NEVER PRUNED.  Every trial a record references, the record itself and
a demoting trial get a promotion_state other than 'unpromoted', which
`ExperienceStore.prune_live_interactive` skips.

Pure apart from the store handed in.  Python 3.8 compatible.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

from reachy_ai.experience.compatibility import IDENTITY_FIELDS
from reachy_ai.motion import rig_routes as R
from reachy_ai.tasks import recovery_defaults as D

#: The promotion policy of §5.4 / §5.5 (a `ReusePolicy`-style version: a recorded
#: decision whose policy has since changed is not evidence).  Bump it with any
#: change to what counts as clean, a group or a candidate.
PROMOTION_POLICY_VERSION = 1

PROMOTION_STUDY_ID = "recovery-promotions"
PROMOTION_TASK_TYPE = "recovery_promotion"
RECOVERY_TASK_TYPE = "recovery"

KIND_EDGE = "learned_edge"
KIND_STRATEGY = "promoted_strategy"

STATUS_PROMOTED = "promoted"
STATUS_DEMOTED = "demoted"
STATUS_REVOKED = "revoked"

#: promotion_state values on trials (anything but 'unpromoted' is never pruned).
STATE_EVIDENCE = "promoted"           #: evidence of a record in force
STATE_RECORD = "promotion_record"     #: the record itself
STATE_DEMOTING = "demoting"           #: the trial that demoted a record
STATE_FORMER = "former_evidence"      #: evidence of a demoted or revoked record

#: The §4 strategies that may be promoted into normal mode (design note §4's
#: table).  None is built yet (#214b, #214c).
PROMOTABLE_STRATEGIES = ("repick_replace", "grasp:rotated_block",
                         "grasp:topdown_cylinder", "grasp:lying_block")

#: The recognition tolerance of a learned start posture: the posture tolerance
#: `posture_of` uses on the gross joints (8 deg), never a new number.
LEARNED_START_TOL_DEG = 8.0

#: Most records and attempts read at once (bounded).
MAX_ROWS = 2000
APPROVER_MAX = 64
REASON_MAX = 400


class PromotionError(Exception):
    """A promotion request this module refuses."""


# -- one attempt, read back -----------------------------------------------------------

@dataclass
class Attempt:
    trial_id: str
    created_at: str
    mode: str
    strategy_key: str
    strategy: str
    kind: str
    context_key: str
    identity: Tuple[Tuple[str, Any], ...]
    override: bool
    rating: Optional[str]
    unclean: List[str]
    start: Dict[str, Any]
    path: List[List[float]]
    target: str
    edge_id: str = ""

    @property
    def clean(self) -> bool:
        return not self.unclean

    @property
    def group(self) -> Tuple[str, str, Tuple[Tuple[str, Any], ...]]:
        return (self.strategy_key, self.context_key, self.identity)


def identity_key(identity: Mapping[str, Any]) -> Tuple[Tuple[str, Any], ...]:
    """Every `IDENTITY_FIELDS` field, in order: a key match is necessary and not
    sufficient, retrieval also needs every identity field (§5.2)."""
    return tuple((f, identity.get(f)) for f in IDENTITY_FIELDS)


def group_id(group: Tuple[str, str, Tuple[Tuple[str, Any], ...]]) -> str:
    """A short stable id for a group, for the panel."""
    raw = json.dumps([group[0], group[1], list(group[2])], sort_keys=True, default=str)
    return hashlib.sha256(raw.encode()).hexdigest()[:16]


def _loads(text: Optional[str]) -> Dict[str, Any]:
    try:
        out = json.loads(text or "{}")
    except (TypeError, ValueError):
        return {}
    return out if isinstance(out, dict) else {}


def _flight_contacts_bad(flight: Mapping[str, Any]) -> List[str]:
    bad = []
    for c in flight.get("contacts") or []:
        if c.get("allowed") is False:
            con = c.get("contact") or {}
            bad.append("%s|%s" % (con.get("body1"), con.get("body2")))
    return bad


def unclean_reasons(spec: Mapping[str, Any], meta: Mapping[str, Any],
                    review: Mapping[str, Any], *, need_rating: bool = True
                    ) -> List[str]:
    """Why an attempt is NOT clean (§5.4); empty when it is.  ``need_rating``
    False gives the normal-mode criteria of §5.5's demotion (everything but the
    rating, which normal mode does not collect)."""
    out: List[str] = []
    if spec.get("override") or meta.get("override"):
        out.append("an override never counts")
    flight = spec.get("flight") or {}
    bad = _flight_contacts_bad(flight)
    if bad:
        out.append("a contact the rules disallow (%s)" % ", ".join(sorted(set(bad))[:3]))
    elif flight.get("stop_reason") == "contact":
        out.append("the flight stopped on a contact")
    verdict = (spec.get("checks") or {}).get("verdict") or {}
    if verdict.get("passed") is not True:
        out.append("the #55 rule did not pass")
    look = spec.get("look") or {}
    dec = look.get("decision") or {}
    cov = dec.get("coverage_fraction", look.get("coverage_fraction"))
    if dec.get("action") != "proceed" or cov is None or float(cov) < 1.0:
        out.append("the look did not cover every point (coverage %s)" % cov)
    outcome = spec.get("outcome") or {}
    target = spec.get("target_posture") or ""
    if not outcome.get("arrived") or outcome.get("posture_reached") != target:
        out.append("the target posture was not reached")
    if outcome.get("over_drift_tolerance_m"):
        out.append("an object moved beyond %s m" % R.OBJECT_DRIFT_TOL)
    if need_rating:
        rating = review.get("rating") or meta.get("rating")
        if rating != "good":
            out.append("rated %s" % rating if rating else "unrated")
    return out


def attempt_from_row(row: Mapping[str, Any]) -> Attempt:
    spec = _loads(row.get("task_spec_json"))
    meta = _loads(row.get("optimizer_metadata_json"))
    review = _loads(row.get("review_metadata_json"))
    ident = _loads(row.get("identity_json"))
    mode = str(spec.get("mode") or meta.get("mode") or "normal")
    params = spec.get("parameters") or {}
    key = str(params.get("proposal_id") or meta.get("proposal_id") or spec.get("strategy") or "")
    unclean = (unclean_reasons(spec, meta, review) if mode == "learning"
               else ["a normal-mode record is unrated and never counts"])
    return Attempt(
        trial_id=str(row.get("trial_id")), created_at=str(row.get("created_at") or ""),
        mode=mode, strategy_key=key, strategy=str(spec.get("strategy") or ""),
        kind=str(params.get("kind") or meta.get("kind") or ""),
        context_key=str(spec.get("context_key") or meta.get("context_key") or ""),
        identity=identity_key(ident), override=bool(spec.get("override")),
        rating=review.get("rating") or meta.get("rating"), unclean=unclean,
        start=dict(spec.get("start") or {}),
        path=[list(map(float, q)) for q in params.get("path") or []],
        target=str(spec.get("target_posture") or ""),
        edge_id=str((params.get("parameters") or {}).get("edge_id") or ""))


def attempts(store, limit: int = MAX_ROWS) -> List[Attempt]:
    """Every recovery attempt in the store (oldest first, the newest ``limit``)."""
    from reachy_ai.tasks.recovery.records import RECOVERY_STUDY_ID
    rows = store.list_by_task_type(RECOVERY_TASK_TYPE, study_id=RECOVERY_STUDY_ID,
                                   limit=limit)
    return [attempt_from_row(r) for r in rows]


# -- the count, and the candidates ---------------------------------------------------------

@dataclass
class Streak:
    group: Tuple[str, str, Tuple[Tuple[str, Any], ...]]
    clean_run: List[Attempt] = field(default_factory=list)
    last_unclean: Optional[Attempt] = None
    total: int = 0

    @property
    def count(self) -> int:
        return len(self.clean_run)


def streaks(items: Iterable[Attempt], k: Optional[int] = None) -> Dict[Any, Streak]:
    """Per group, the run of clean LEARNING-mode attempts since the last unclean
    one (at most the last ``k``, default `PROMOTION_K`).  Normal-mode attempts are
    skipped: they neither add nor reset (§5.4).  Overrides are skipped too: an
    override is not an attempt of a strategy."""
    k = D.PROMOTION_K if k is None else int(k)
    out: Dict[Any, Streak] = {}
    for a in items:
        if a.mode != "learning" or a.override or not a.strategy_key:
            continue
        st = out.setdefault(a.group, Streak(a.group))
        st.total += 1
        if a.clean:
            st.clean_run.append(a)
            st.clean_run = st.clean_run[-k:]
        else:
            st.clean_run = []
            st.last_unclean = a
    return out


def learned_start(starts: Sequence[Mapping[str, Any]]) -> Tuple[Optional[Dict[str, float]], str]:
    """The learned start posture: the gross-joint centroid of ``starts``
    (each a record's ``start``), or None and why when any start is more than
    `LEARNED_START_TOL_DEG` from it ("nothing recurring to name")."""
    joints = []
    for s in starts:
        arm = s.get("arm_joints") or {}
        if not all(n in arm for n in R.GROSS_JOINTS):
            return None, "a start has no gross joints recorded"
        joints.append({n: float(arm[n]) for n in R.GROSS_JOINTS})
    if not joints:
        return None, "no starts"
    centroid = {n: sum(j[n] for j in joints) / len(joints) for n in R.GROSS_JOINTS}
    worst = max(abs(j[n] - centroid[n]) for j in joints for n in R.GROSS_JOINTS)
    if worst > LEARNED_START_TOL_DEG + 1e-9:
        return None, ("the starts are up to %.1f deg from their centroid, more than "
                      "the %.0f deg recognition tolerance: nothing recurring to name"
                      % (worst, LEARNED_START_TOL_DEG))
    return {n: round(v, 4) for n, v in centroid.items()}, ""


def records(store, limit: int = 256) -> List[Dict[str, Any]]:
    """Every promotion record (learned edges and promoted strategies), oldest
    first, as the panel lists them: the spec as approved plus the current status
    and its history."""
    rows = store.list_by_task_type(PROMOTION_TASK_TYPE, study_id=PROMOTION_STUDY_ID,
                                   limit=limit)
    out = []
    for r in rows:
        spec = _loads(r.get("task_spec_json"))
        meta = _loads(r.get("optimizer_metadata_json"))
        review = _loads(r.get("review_metadata_json"))
        out.append(dict(spec, record_id=r["trial_id"],
                        status=meta.get("status", STATUS_PROMOTED),
                        status_history=list(review.get("status_history") or []),
                        identity=_loads(r.get("identity_json"))))
    return out


def in_force(recs: Iterable[Mapping[str, Any]], kind: Optional[str] = None
             ) -> List[Mapping[str, Any]]:
    """The records whose status is `promoted` (of ``kind``, if given)."""
    return [r for r in recs if r.get("status") == STATUS_PROMOTED
            and (kind is None or r.get("record_kind") == kind)]


def candidates(store, k: Optional[int] = None) -> List[Dict[str, Any]]:
    """The learned-edge PROMOTION CANDIDATES: groups whose last ``k`` learning-
    mode attempts are clean and that no record in force already promotes.  Each
    says whether it can be approved (a recurring start) and why not."""
    k = D.PROMOTION_K if k is None else int(k)
    items = attempts(store)
    active = {(r.get("strategy_id"), r.get("context_key"),
               identity_key(r.get("identity") or {}))
              for r in in_force(records(store), KIND_EDGE)}
    out = []
    for grp, st in streaks(items, k).items():
        if st.count < k or grp in active:
            continue
        start, why = learned_start([a.start for a in st.clean_run])
        newest = st.clean_run[-1]
        out.append({
            "group_id": group_id(grp), "strategy_id": grp[0], "context_key": grp[1],
            "identity": dict(grp[2]),
            "evidence_trial_ids": [a.trial_id for a in st.clean_run],
            "target_posture": newest.target, "learned_start": start,
            "approvable": start is not None and bool(newest.path),
            "why_not": why or ("" if newest.path else "the evidence has no recorded path"),
            "k": k, "policy_version": PROMOTION_POLICY_VERSION})
    return out


def mark_candidates(store, k: Optional[int] = None) -> List[str]:
    """Mark the evidence of every current candidate so it is never pruned while it
    waits for the owner (§5.4 "trials referenced by a candidate").  Trials that were
    candidates and no longer are go back to 'unpromoted'.  Returns the marked ids."""
    marked = []
    for c in candidates(store, k):
        marked.extend(c["evidence_trial_ids"])
    current = {a.trial_id for a in attempts(store)}
    rows = [store.get_trial(t) for t in current]
    stale = [r["trial_id"] for r in rows if r and r.get("promotion_state") == "candidate"
             and r["trial_id"] not in marked]
    if stale:
        store.set_promotion_state(stale, "unpromoted")
    if marked:
        store.set_promotion_state(marked, "candidate")
    return marked


# -- approval, revocation, demotion -------------------------------------------------------

def _approver(approver: str) -> str:
    who = str(approver or "").strip()[:APPROVER_MAX]
    if not who:
        raise PromotionError("an approval names its approver")
    return who


def _write_record(store, spec, config, evidence: Sequence[str]) -> str:
    from reachy_ai.experience.models import EpisodeResult, EpisodeStatus
    meta = {"source": "recovery_promotion", "status": STATUS_PROMOTED,
            "record_kind": spec.record_kind, "strategy_id": spec.strategy_id,
            "context_key": spec.context_key, "policy_version": spec.policy_version,
            "approver": spec.approver, "approved_at_utc": spec.approved_at_utc}
    route = json.dumps({"kind": spec.record_kind, "strategy_id": spec.strategy_id})
    rid = store.create_trial(PROMOTION_STUDY_ID, spec, route, config,
                             live_interactive=True, optimizer_metadata=meta)
    store.start_trial(rid)
    store.complete_trial(rid, EpisodeResult(
        episode_id=rid, trial_id=rid, status=EpisodeStatus.SUCCEEDED,
        termination_reason="promotion record", success=False))
    store.patch_review_metadata(rid, {"status_history": [{
        "status": STATUS_PROMOTED, "who": spec.approver, "when_utc": spec.approved_at_utc,
        "why": "approved by the owner in the panel", "session": spec.approved_session}]})
    store.set_promotion_state([rid], STATE_RECORD)
    store.set_promotion_state(list(evidence), STATE_EVIDENCE)
    return rid


def approve_edge(store, group: str, *, approver: str, when_utc: str, session_id: str,
                 config, k: Optional[int] = None, scene_name: str = "") -> str:
    """The owner's approval of the learned-edge candidate ``group`` (its
    `group_id`).  Re-derives the candidate from the store NOW (a count that was
    reset since the page was drawn is not approvable), writes the record with who
    and when, marks the evidence and returns the record id."""
    from reachy_ai.experience.models import RecoveryPromotionSpec
    who = _approver(approver)
    found = [c for c in candidates(store, k) if c["group_id"] == group]
    if not found:
        raise PromotionError("there is no promotion candidate %r now: its count may "
                             "have been reset by an unclean attempt" % group)
    c = found[0]
    if not c["approvable"]:
        raise PromotionError("the candidate cannot be promoted: %s" % c["why_not"])
    newest = store.get_trial(c["evidence_trial_ids"][-1])
    path = (_loads(newest.get("task_spec_json")).get("parameters") or {}).get("path") or []
    spec = RecoveryPromotionSpec(
        task_id="promotion:%s" % c["strategy_id"], task_type=PROMOTION_TASK_TYPE,
        scene_revision="", arm_policy="right",
        success_definition="a learned edge: the recovery path flies clean from the "
                           "learned start (design note §5.4)",
        forbidden_contact_policy="fail", randomization_profile="none",
        record_kind=KIND_EDGE, strategy_id=c["strategy_id"],
        context_key=c["context_key"],
        context_scope={"context_keys": [c["context_key"]],
                       "identity_fields": list(IDENTITY_FIELDS),
                       "mount": R.CURRENT_MOUNT,
                       "geometry_scene": R.geometry_scene(scene_name) if scene_name else ""},
        evidence_trial_ids=list(c["evidence_trial_ids"]),
        learned_start=dict(c["learned_start"]),
        start_tolerance_deg=LEARNED_START_TOL_DEG, path=[list(q) for q in path],
        target_posture=c["target_posture"], approver=who, approved_at_utc=when_utc,
        approved_session=str(session_id or "")[:64],
        policy_version=PROMOTION_POLICY_VERSION, promoted_mode="learning",
        mount=R.CURRENT_MOUNT,
        geometry_scene=R.geometry_scene(scene_name) if scene_name else "")
    return _write_record(store, spec, config, c["evidence_trial_ids"])


def approve_strategy(store, strategy_id: str, *, scope: Mapping[str, Any],
                     acceptance_ref: Mapping[str, Any], approver: str, when_utc: str,
                     session_id: str, config, k: Optional[int] = None) -> str:
    """The owner's approval of a §4 strategy into NORMAL mode (§5.5).  Refuses
    unless ``strategy_id`` is one of `PROMOTABLE_STRATEGIES`, the acceptance runs
    are referenced (manifest id, scenario ids, seeds, scene and model hashes) and
    the last ``k`` learning-mode attempts of the strategy in ``scope`` (its
    context keys) are clean."""
    from reachy_ai.experience.models import RecoveryPromotionSpec
    who = _approver(approver)
    if strategy_id not in PROMOTABLE_STRATEGIES:
        raise PromotionError("%r is not a strategy that can be promoted into normal "
                             "mode (only %s; the override never can)"
                             % (strategy_id, ", ".join(PROMOTABLE_STRATEGIES)))
    need = ("manifest_id", "scenario_ids", "seeds", "scene_sha256", "model_sha256")
    missing = [n for n in need if not acceptance_ref.get(n)]
    if missing:
        raise PromotionError("the acceptance runs are not referenced: missing %s"
                             % ", ".join(missing))
    keys = [str(x) for x in scope.get("context_keys") or []]
    if not keys:
        raise PromotionError("a promoted strategy needs its context scope")
    k = D.PROMOTION_K if k is None else int(k)
    st = [s for g, s in streaks(attempts(store), k).items()
          if g[0] == strategy_id and g[1] in keys]
    good = [s for s in st if s.count >= k]
    if not good:
        raise PromotionError("the last %d learning-mode attempts of %s in its scope "
                             "are not all clean" % (k, strategy_id))
    evidence = [a.trial_id for a in good[-1].clean_run]
    spec = RecoveryPromotionSpec(
        task_id="promotion:%s" % strategy_id, task_type=PROMOTION_TASK_TYPE,
        scene_revision="", arm_policy="right",
        success_definition="a promoted strategy (design note §5.5)",
        forbidden_contact_policy="fail", randomization_profile="none",
        record_kind=KIND_STRATEGY, strategy_id=strategy_id, context_key=keys[0],
        context_scope=dict(scope, identity_fields=list(IDENTITY_FIELDS),
                           mount=R.CURRENT_MOUNT),
        evidence_trial_ids=evidence, acceptance_ref=dict(acceptance_ref),
        approver=who, approved_at_utc=when_utc,
        approved_session=str(session_id or "")[:64],
        policy_version=PROMOTION_POLICY_VERSION, promoted_mode="normal",
        mount=R.CURRENT_MOUNT)
    return _write_record(store, spec, config, evidence)


def _set_status(store, record_id: str, status: str, *, who: str, when_utc: str,
                why: str, trial_id: str = "") -> Dict[str, Any]:
    row = store.get_trial(record_id)
    if row is None or row.get("task_type") != PROMOTION_TASK_TYPE:
        raise PromotionError("no such promotion record %r" % record_id)
    meta = _loads(row.get("optimizer_metadata_json"))
    if meta.get("status") != STATUS_PROMOTED:
        raise PromotionError("the record is %s, not in force" % meta.get("status"))
    entry = {"status": status, "who": who, "when_utc": when_utc,
             "why": str(why or "")[:REASON_MAX]}
    if trial_id:
        entry["trial_id"] = trial_id
    review = _loads(row.get("review_metadata_json"))
    history = list(review.get("status_history") or []) + [entry]
    store.patch_review_metadata(record_id, {"status_history": history[-32:]})
    store.patch_optimizer_metadata(record_id, {"status": status,
                                               "status_changed_utc": when_utc})
    spec = _loads(row.get("task_spec_json"))
    store.set_promotion_state(list(spec.get("evidence_trial_ids") or []), STATE_FORMER)
    if trial_id:
        store.set_promotion_state([trial_id], STATE_DEMOTING)
    return dict(entry, record_id=record_id)


def revoke(store, record_id: str, *, who: str, when_utc: str, why: str) -> Dict[str, Any]:
    """The owner's revocation of an approval, recorded with who, when and why.
    From then on the record is not in force (a re-promotion counts from zero)."""
    return _set_status(store, record_id, STATUS_REVOKED, who=_approver(who),
                       when_utc=when_utc, why=why or "revoked by the owner")


def demote(store, record_id: str, *, trial_id: str, when_utc: str, why: str
           ) -> Dict[str, Any]:
    """Demote a record after an unclean flight of what it promoted (§5.4, §5.5).
    The one write `normal` mode makes to promotion data."""
    return _set_status(store, record_id, STATUS_DEMOTED, who="system",
                       when_utc=when_utc, why=why, trial_id=trial_id)


# -- using what is in force -------------------------------------------------------------------

def edge_matches_start(edge: Mapping[str, Any], present: Mapping[str, float]) -> bool:
    """Is ``present`` within the learned start's tolerance on every gross joint?"""
    start = edge.get("learned_start") or {}
    tol = float(edge.get("start_tolerance_deg") or LEARNED_START_TOL_DEG)
    try:
        return all(abs(float(present[n]) - float(start[n])) <= tol + 1e-9
                   for n in R.GROSS_JOINTS)
    except (KeyError, TypeError, ValueError):
        return False


def edges_for(recs: Iterable[Mapping[str, Any]], identity: Mapping[str, Any],
              geometry_scene: str = "") -> List[Dict[str, Any]]:
    """The learned edges in force for this identity (every identity field) and
    geometry scene, as the plan job takes them (bounded)."""
    want = identity_key(identity)
    out = []
    for r in in_force(recs, KIND_EDGE):
        if identity_key(r.get("identity") or {}) != want:
            continue
        if geometry_scene and r.get("geometry_scene") and r["geometry_scene"] != geometry_scene:
            continue
        if not r.get("path"):
            continue
        out.append({"record_id": r["record_id"], "strategy_id": r.get("strategy_id"),
                    "context_key": r.get("context_key"),
                    "learned_start": dict(r.get("learned_start") or {}),
                    "start_tolerance_deg": r.get("start_tolerance_deg"),
                    "path": [list(q) for q in r.get("path") or []],
                    "target_posture": r.get("target_posture"),
                    "approver": r.get("approver"),
                    "approved_at_utc": r.get("approved_at_utc")})
    return out[:32]


def experience_for(items: Iterable[Attempt], context_key: str,
                   identity: Mapping[str, Any]) -> Dict[str, Any]:
    """What the store says about this context (§5.3): the strategies rated
    ``bad`` here (taken out of the candidates) and, for the rest, the learning-
    mode tiers the ranking uses after `is_successful`: successes, then the best
    rating.  Only learning-mode, non-override, rated attempts of the SAME context
    and identity count."""
    want = identity_key(identity)
    bad, stats = set(), {}
    order = {"good": 0, "acceptable": 1, "bad": 2}
    for a in items:
        if (a.mode != "learning" or a.override or a.context_key != context_key
                or a.identity != want or not a.rating):
            continue
        if a.rating == "bad":
            bad.add(a.strategy_key)
            continue
        s = stats.setdefault(a.strategy_key, {"successes": 0, "best_rating": "acceptable",
                                              "attempts": 0})
        s["attempts"] += 1
        arrived = "the target posture was not reached" not in a.unclean
        if arrived:
            s["successes"] += 1
        if order[a.rating] < order[s["best_rating"]]:
            s["best_rating"] = a.rating
    for k in bad:
        stats.pop(k, None)
    return {"context_key": context_key, "bad": sorted(bad), "stored": stats}


def apply_experience(proposal_set: Dict[str, Any], experience: Mapping[str, Any]
                     ) -> Dict[str, Any]:
    """Rank a LEARNING-mode set with the store (§2.3, §5.3), in place: a strategy
    rated ``bad`` in this context leaves the proposals (listed as refused, with
    why); a STORED strategy (a learned edge, or one with a successful rated
    attempt here) is ranked ahead of the defaults, by successes then rating; the
    defaults keep their order.  Re-numbers ``rank``.  Never touches a normal set."""
    if proposal_set.get("mode") != "learning":
        raise ValueError("experience ranks a learning-mode set only")
    bad = set(experience.get("bad") or [])
    stored = dict(experience.get("stored") or {})
    keep, dropped = [], []
    for p in proposal_set.get("proposals") or []:
        (dropped if p["id"] in bad and p.get("kind") != "learned" else keep).append(p)
    rank_of = {"good": 0, "acceptable": 1}

    def key(ip):
        i, p = ip
        if p.get("kind") == "learned":
            return (0, 0, 0, i)
        s = stored.get(p["id"])
        if s and s.get("successes"):
            return (1, -int(s["successes"]), rank_of.get(s.get("best_rating"), 2), i)
        return (2, 0, 0, i)

    ordered = [p for _i, p in sorted(enumerate(keep), key=key)]
    for n, p in enumerate(ordered, 1):
        p["rank"] = n
        s = stored.get(p["id"])
        p["stored"] = (p.get("kind") == "learned") or bool(s and s.get("successes"))
        if s:
            p["experience"] = dict(s)
    proposal_set["proposals"] = ordered
    for p in dropped:
        proposal_set.setdefault("refused", []).append({
            "candidate": p["id"], "failing_checks": [],
            "reason": "rated bad in this context, so it is not offered here (§5.3)"})
    proposal_set["experience"] = {"context_key": experience.get("context_key"),
                                  "bad": sorted(bad), "stored": sorted(stored)}
    return proposal_set


def strategies_in_scope(recs: Iterable[Mapping[str, Any]], context_key: str,
                        identity: Mapping[str, Any]) -> List[Mapping[str, Any]]:
    """The promoted strategies in force whose scope holds ``context_key`` and whose
    identity matches (§5.5 "offered only inside its recorded scope")."""
    want = identity_key(identity)
    return [r for r in in_force(recs, KIND_STRATEGY)
            if context_key in ((r.get("context_scope") or {}).get("context_keys") or [])
            and identity_key(r.get("identity") or {}) == want]


def manifest_entry(recs: Iterable[Mapping[str, Any]]) -> List[Dict[str, Any]]:
    """What a run manifest lists (§5.5): every record with its id, kind, strategy,
    policy version and status, demoted and revoked ones included."""
    return [{"record_id": r.get("record_id"), "record_kind": r.get("record_kind"),
             "strategy_id": r.get("strategy_id"), "policy_version": r.get("policy_version"),
             "status": r.get("status"), "approver": r.get("approver"),
             "approved_at_utc": r.get("approved_at_utc")} for r in recs]
