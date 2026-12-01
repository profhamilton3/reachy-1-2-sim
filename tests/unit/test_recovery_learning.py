"""#214a: the learning mode's pure core (design note §3, §5.3-§5.5, §6).

  * what counts as a CLEAN attempt, and the count of `PROMOTION_K` (normal
    records never count; an unclean or unrated attempt resets);
  * promotion needs the OWNER: approve (who, when), revoke (who, when, why),
    demote; evidence is never pruned;
  * the override's choice, its predicted contacts and its measured consequences;
  * the learning set (`plan_recovery(mode="learning")`): the override when nothing
    passes, the tried kinds, learned edges first; the normal set unchanged.

Python 3.8 compatible.  Nothing moves.
"""

import copy
import json
import os
import sys

import pytest

_HERE = os.path.dirname(__file__)
for _p in ("../../src",):
    _abs = os.path.join(_HERE, _p)
    if _abs not in sys.path:
        sys.path.insert(0, _abs)

np = pytest.importorskip("numpy")

from reachy_ai.experience.models import (EpisodeConfig, RecoveryPromotionSpec,  # noqa: E402
                                         SimulatorIdentity)
from reachy_ai.experience.store import ExperienceStore, ExperienceStoreError  # noqa: E402
from reachy_ai.motion import rig_routes as R  # noqa: E402
from reachy_ai.scene.awareness import SceneModel  # noqa: E402
from reachy_ai.tasks import recovery_defaults as D  # noqa: E402
from reachy_ai.tasks.recovery import candidates as CA  # noqa: E402
from reachy_ai.tasks.recovery import guard  # noqa: E402
from reachy_ai.tasks.recovery import learning as LR  # noqa: E402
from reachy_ai.tasks.recovery import override as OV  # noqa: E402
from reachy_ai.tasks.recovery import plan as PL  # noqa: E402
from reachy_ai.tasks.recovery import records as RC  # noqa: E402

SCENE = os.path.join(_HERE, "../../scenes/FWDCenterLabSivaPool.yaml")
SIM = SimulatorIdentity(model_sha256="m" * 8, scene_sha256="s" * 8,
                        backend_name="native_mujoco")
OTHER = SimulatorIdentity(model_sha256="x" * 8, scene_sha256="s" * 8,
                          backend_name="native_mujoco")


def config(ident=SIM):
    return EpisodeConfig(simulator_identity=ident, seed=0, render_mode="off",
                         record_trace=False, contact_sampling="none",
                         state_sampling="none")


class IK:
    def __call__(self, xyz, **kw):
        return [R.PRESENT[n] for n in R.ARM7]


@pytest.fixture(scope="module")
def scene():
    return SceneModel.from_yaml(SCENE)


def rest_plus(**off):
    p = dict(R.REST)
    for k, v in off.items():
        p[k] += v
    return p


def rest_out_plus(**off):
    """A start the retreats leave (the panel tests' start): REST_OUT + 25 deg."""
    p = dict(R.REST_OUT)
    for k, v in off.items():
        p[k] += v
    return p


# -- writing attempts ------------------------------------------------------------------

def proposal(pid="retreat:joint:PRESENT", strategy="retreat:joint", kind="retreat",
             target="present", passed=True, extra=None):
    out = {"id": pid, "kind": kind, "strategy": strategy, "target": target,
           "arrival_posture": target,
           "path_summary": {"legs": 1}, "parameters": dict(extra or {}),
           "checks": {"verdict": {"passed": passed, "retreat_rule_version": 2}}}
    return out


GOOD_LOOK = {"decision": {"action": "proceed", "coverage_fraction": 1.0}}
GOOD_FLIGHT = {"arrived": True, "final_posture": "present", "stop_reason": None,
               "contacts": [], "object_displacement_m": {}}


def write(store, *, mode="learning", present=None, look=GOOD_LOOK, flight=GOOD_FLIGHT,
          prop=None, override=False, rating=None, ident=SIM, path=None):
    present = present or rest_plus(r_shoulder_pitch=25.0)
    spec = RC.build_recovery_spec(
        trigger_code="RecoveryNeeded", trigger_text="stuck", present=present,
        scene_name="FWDCenterLabSivaPool", scene_revision="",
        proposal=prop or proposal(), look=look, flight=flight, mode=mode,
        override=override,
        path=path if path is not None else [[0.0] * 8, [1.0] * 8])
    tid = RC.write_recovery_record(store, spec, config(ident))
    if rating:
        RC.rate_recovery_record(store, tid, rating, rated_at_utc="2026-11-30T00:00:00Z")
    return tid


@pytest.fixture
def store(tmp_path):
    with ExperienceStore.open(str(tmp_path / "e.db")) as s:
        yield s


# -- clean ---------------------------------------------------------------------------------

class TestClean:
    base_spec = {"mode": "learning", "override": False, "target_posture": "present",
                 "checks": {"verdict": {"passed": True}}, "look": GOOD_LOOK,
                 "flight": dict(GOOD_FLIGHT),
                 "outcome": {"arrived": True, "posture_reached": "present"}}

    def reasons(self, **change):
        spec = copy.deepcopy(self.base_spec)
        review = {"rating": change.pop("rating", "good")}
        spec.update(change)
        return LR.unclean_reasons(spec, {}, review)

    def test_a_clean_attempt_has_no_reasons(self):
        assert self.reasons() == []

    @pytest.mark.parametrize("change,word", [
        ({"override": True}, "override"),
        ({"flight": dict(GOOD_FLIGHT, contacts=[{"allowed": False, "contact": {
            "body1": "r_forearm", "body2": "red_cube"}}])}, "disallow"),
        ({"flight": dict(GOOD_FLIGHT, stop_reason="contact")}, "contact"),
        ({"checks": {"verdict": {"passed": False}}}, "#55"),
        ({"look": {"decision": {"action": "proceed", "coverage_fraction": 0.99}}}, "look"),
        ({"look": {"decision": {"action": "refuse", "coverage_fraction": 1.0}}}, "look"),
        ({"outcome": {"arrived": False, "posture_reached": "present"}}, "target"),
        ({"outcome": {"arrived": True, "posture_reached": "rest"}}, "target"),
        ({"outcome": {"arrived": True, "posture_reached": "present",
                      "over_drift_tolerance_m": {"red_cube": 0.03}}}, "moved"),
        ({"rating": "acceptable"}, "rated"),
        ({"rating": None}, "unrated"),
    ])
    def test_each_criterion_alone_makes_it_unclean(self, change, word):
        out = self.reasons(**change)
        assert out and any(word in r for r in out), out

    def test_the_normal_criteria_skip_only_the_rating(self):
        spec = copy.deepcopy(self.base_spec)
        assert LR.unclean_reasons(spec, {}, {}, need_rating=False) == []
        assert LR.unclean_reasons(spec, {}, {}) == ["unrated"]


# -- the count ---------------------------------------------------------------------------

class TestCount:
    def test_three_clean_rated_good_make_a_candidate(self, store):
        ids = [write(store, rating="good") for _ in range(3)]
        cands = LR.candidates(store)
        assert len(cands) == 1 and cands[0]["evidence_trial_ids"] == ids
        assert cands[0]["approvable"] and cands[0]["k"] == D.PROMOTION_K == 3

    def test_two_are_not_enough(self, store):
        for _ in range(2):
            write(store, rating="good")
        assert LR.candidates(store) == []

    def test_an_unclean_attempt_resets_the_count(self, store):
        write(store, rating="good")
        write(store, rating="good")
        write(store, rating="acceptable")
        write(store, rating="good")
        write(store, rating="good")
        assert LR.candidates(store) == []
        write(store, rating="good")
        assert len(LR.candidates(store)) == 1

    def test_an_unrated_learning_attempt_resets_it(self, store):
        write(store, rating="good")
        write(store, rating="good")
        write(store)                                  # not rated: never clean
        write(store, rating="good")
        assert LR.candidates(store) == []

    def test_normal_records_neither_add_nor_reset(self, store):
        write(store, rating="good")
        write(store, mode="normal")
        write(store, rating="good")
        write(store, mode="normal", flight=dict(GOOD_FLIGHT, arrived=False))
        assert LR.candidates(store) == []
        write(store, rating="good")
        assert len(LR.candidates(store)) == 1

    def test_overrides_never_count(self, store):
        for _ in range(3):
            write(store, override=True, rating="good",
                  prop=proposal(strategy="override"))
        assert LR.candidates(store) == []

    def test_groups_are_strategy_context_and_identity(self, store):
        write(store, rating="good")
        write(store, rating="good", prop=proposal("retreat:joint:REST", target="rest"),
              flight=dict(GOOD_FLIGHT, final_posture="rest"))
        write(store, rating="good", present=rest_plus(r_shoulder_pitch=40.0))
        write(store, rating="good", ident=OTHER)
        assert LR.candidates(store) == []

    def test_a_start_that_does_not_recur_is_not_approvable(self, store):
        # same context key (5 deg bins), starts spread over more than 8 deg
        for off in (24.0, 25.0, 26.0):
            write(store, rating="good", present=rest_plus(r_shoulder_pitch=off))
        c = LR.candidates(store)[0]
        assert c["approvable"]
        start, why = LR.learned_start([{"arm_joints": rest_plus(r_shoulder_pitch=o)}
                                       for o in (10.0, 25.0, 40.0)])
        assert start is None and "nothing recurring" in why


# -- approval, revocation, demotion, pruning ------------------------------------------------

class TestPromotion:
    def three(self, store):
        return [write(store, rating="good") for _ in range(3)]

    def test_approval_records_who_and_when_and_marks_the_evidence(self, store):
        ids = self.three(store)
        gid = LR.candidates(store)[0]["group_id"]
        rid = LR.approve_edge(store, gid, approver="owner", when_utc="2026-11-30T12:00:00Z",
                              session_id="s1", config=config(),
                              scene_name="FWDCenterLabSivaPool")
        rec = LR.records(store)[0]
        assert rec["record_id"] == rid and rec["status"] == "promoted"
        assert rec["approver"] == "owner" and rec["approved_at_utc"] == "2026-11-30T12:00:00Z"
        assert rec["record_kind"] == "learned_edge" and rec["promoted_mode"] == "learning"
        assert rec["evidence_trial_ids"] == ids and rec["path"]
        assert rec["policy_version"] == LR.PROMOTION_POLICY_VERSION
        assert rec["status_history"][0]["who"] == "owner"
        for t in ids:
            assert store.get_trial(t)["promotion_state"] == "promoted"
        assert LR.candidates(store) == []             # promoted: no longer a candidate

    def test_approval_needs_an_approver_and_a_current_candidate(self, store):
        self.three(store)
        gid = LR.candidates(store)[0]["group_id"]
        with pytest.raises(LR.PromotionError, match="approver"):
            LR.approve_edge(store, gid, approver="  ", when_utc="t", session_id="s",
                            config=config())
        write(store, rating="bad")                    # the count is reset meanwhile
        with pytest.raises(LR.PromotionError, match="no promotion candidate"):
            LR.approve_edge(store, gid, approver="owner", when_utc="t", session_id="s",
                            config=config())

    def test_a_learned_edge_is_handed_on_only_to_its_own_identity(self, store):
        self.three(store)
        rid = LR.approve_edge(store, LR.candidates(store)[0]["group_id"], approver="owner",
                              when_utc="t1", session_id="s", config=config(),
                              scene_name="FWDCenterLabSivaPool")
        recs = LR.records(store)
        mine = LR.edges_for(recs, SIM.to_dict(), "FWDCenterLabSivaPool")
        assert [e["record_id"] for e in mine] == [rid] and mine[0]["path"]
        assert LR.edges_for(recs, OTHER.to_dict(), "FWDCenterLabSivaPool") == []
        assert LR.edges_for(recs, SIM.to_dict(), "AnotherScene") == []

    def test_only_the_named_candidate_is_approved(self, store):
        self.three(store)
        with pytest.raises(LR.PromotionError, match="no promotion candidate"):
            LR.approve_edge(store, "0" * 16, approver="owner", when_utc="t",
                            session_id="s", config=config())
        assert LR.records(store) == []

    def test_revocation_records_who_when_and_why_and_takes_it_out_of_force(self, store):
        self.three(store)
        rid = LR.approve_edge(store, LR.candidates(store)[0]["group_id"], approver="owner",
                              when_utc="t1", session_id="s", config=config())
        LR.revoke(store, rid, who="owner", when_utc="t2", why="not wanted")
        rec = LR.records(store)[0]
        assert rec["status"] == "revoked"
        assert rec["status_history"][-1] == {"status": "revoked", "who": "owner",
                                             "when_utc": "t2", "why": "not wanted"}
        assert LR.in_force(LR.records(store)) == []
        with pytest.raises(LR.PromotionError, match="not in force"):
            LR.revoke(store, rid, who="owner", when_utc="t3", why="again")
        with pytest.raises(LR.PromotionError, match="who|approver"):
            LR.revoke(store, rid, who="", when_utc="t3", why="")

    def test_demotion_names_the_trial_and_counts_from_zero(self, store):
        self.three(store)
        rid = LR.approve_edge(store, LR.candidates(store)[0]["group_id"], approver="owner",
                              when_utc="t1", session_id="s", config=config())
        bad = write(store, rating="bad")
        LR.demote(store, rid, trial_id=bad, when_utc="t2", why="unclean")
        rec = LR.records(store)[0]
        assert rec["status"] == "demoted" and rec["status_history"][-1]["trial_id"] == bad
        assert store.get_trial(bad)["promotion_state"] == "demoting"
        assert LR.candidates(store) == []             # the bad one reset the count

    def test_evidence_and_records_are_never_pruned(self, store):
        ids = self.three(store)
        rid = LR.approve_edge(store, LR.candidates(store)[0]["group_id"], approver="owner",
                              when_utc="t1", session_id="s", config=config())
        others = [write(store, mode="normal") for _ in range(5)]
        store.prune_live_interactive(0)
        assert all(store.get_trial(t) for t in ids + [rid])
        assert not any(store.get_trial(t) for t in others)

    def test_candidate_evidence_is_kept_while_it_waits(self, store):
        ids = self.three(store)
        assert sorted(LR.mark_candidates(store)) == sorted(ids)
        store.prune_live_interactive(0)
        assert all(store.get_trial(t) for t in ids)
        write(store, rating="bad")                    # no longer a candidate
        LR.mark_candidates(store)
        assert all(store.get_trial(t)["promotion_state"] == "unpromoted" for t in ids)

    def test_a_strategy_needs_its_acceptance_runs_its_k_and_a_promotable_id(self, store):
        ref = {"manifest_id": "m1", "scenario_ids": ["A5"], "seeds": [1, 2, 3, 4, 5],
               "scene_sha256": "s", "model_sha256": "m"}
        with pytest.raises(LR.PromotionError, match="override never"):
            LR.approve_strategy(store, "override", scope={"context_keys": ["k"]},
                                acceptance_ref=ref, approver="o", when_utc="t",
                                session_id="s", config=config())
        with pytest.raises(LR.PromotionError, match="acceptance"):
            LR.approve_strategy(store, "grasp:rotated_block", scope={"context_keys": ["k"]},
                                acceptance_ref={}, approver="o", when_utc="t",
                                session_id="s", config=config())
        with pytest.raises(LR.PromotionError, match="not all clean"):
            LR.approve_strategy(store, "grasp:rotated_block", scope={"context_keys": ["k"]},
                                acceptance_ref=ref, approver="o", when_utc="t",
                                session_id="s", config=config())
        # three clean attempts of the strategy in scope (a fixture: none is built yet)
        p = proposal("grasp:rotated_block", strategy="retreat:joint")
        ids = [write(store, rating="good", prop=p) for _ in range(2)]
        key = LR.attempts(store)[-1].context_key
        with pytest.raises(LR.PromotionError, match="not all clean"):   # two of three
            LR.approve_strategy(store, "grasp:rotated_block", scope={"context_keys": [key]},
                                acceptance_ref=ref, approver="o", when_utc="t",
                                session_id="s", config=config())
        ids.append(write(store, rating="good", prop=p))
        rid = LR.approve_strategy(store, "grasp:rotated_block",
                                  scope={"context_keys": [key]}, acceptance_ref=ref,
                                  approver="owner", when_utc="t", session_id="s",
                                  config=config())
        rec = [r for r in LR.records(store) if r["record_id"] == rid][0]
        assert rec["promoted_mode"] == "normal" and rec["evidence_trial_ids"] == ids
        assert LR.strategies_in_scope(LR.records(store), key, SIM.to_dict())
        assert not LR.strategies_in_scope(LR.records(store), "other", SIM.to_dict())
        assert not LR.strategies_in_scope(LR.records(store), key, OTHER.to_dict())
        assert LR.manifest_entry(LR.records(store))[0]["status"] == "promoted"


# -- ratings ------------------------------------------------------------------------------------

class TestRatings:
    def test_a_learning_record_is_rated_everywhere_at_once(self, store):
        tid = write(store)
        out = RC.rate_recovery_record(store, tid, "good", "fine", rated_at_utc="t",
                                      session_id="s")
        row = store.get_trial(tid)
        assert out["rating"] == "good"
        assert json.loads(row["optimizer_metadata_json"])["rating"] == "good"
        assert json.loads(row["review_metadata_json"])["rating_note"] == "fine"
        assert json.loads(row["task_spec_json"])["rating"] == "good"
        RC.rate_recovery_record(store, tid, "bad", rated_at_utc="t2")
        hist = json.loads(store.get_trial(tid)["review_metadata_json"])["rating_history"]
        assert hist[-1]["rating"] == "good"

    def test_a_normal_record_is_never_rated(self, store):
        tid = write(store, mode="normal")
        with pytest.raises(guard.RecoveryRefused, match="never rated"):
            RC.rate_recovery_record(store, tid, "good")
        assert json.loads(store.get_trial(tid)["task_spec_json"])["rating"] is None

    def test_only_the_three_ratings(self, store):
        tid = write(store)
        with pytest.raises(ValueError):
            RC.rate_recovery_record(store, tid, "great")

    def test_patching_a_spec_adds_no_field(self, store):
        tid = write(store)
        with pytest.raises(ExperienceStoreError):
            store.patch_task_spec(tid, {"new_field": 1})

    def test_an_override_record_needs_learning_mode(self, store):
        with pytest.raises(guard.RecoveryRefused):
            write(store, mode="normal", override=True, prop=proposal(strategy="override"))
        tid = write(store, override=True, prop=proposal(strategy="override"))
        assert json.loads(store.get_trial(tid)["task_spec_json"])["override"] is True


# -- experience ranking -------------------------------------------------------------------------

class TestExperience:
    def test_bad_leaves_and_stored_comes_first(self, store):
        good = proposal("retreat:lift_traverse:PRESENT@10cm", strategy="retreat:lift_traverse")
        bad = proposal("retreat:joint:PRESENT")
        write(store, rating="good", prop=good)
        write(store, rating="bad", prop=bad)
        key = LR.attempts(store)[-1].context_key
        exp = LR.experience_for(LR.attempts(store), key, SIM.to_dict())
        assert exp["bad"] == ["retreat:joint:PRESENT"]
        assert exp["stored"]["retreat:lift_traverse:PRESENT@10cm"]["successes"] == 1
        pset = {"mode": "learning", "refused": [], "proposals": [
            {"id": "reseat:rest", "kind": "reseat", "rank": 1},
            {"id": "retreat:joint:PRESENT", "kind": "retreat", "rank": 2},
            {"id": "retreat:lift_traverse:PRESENT@10cm", "kind": "retreat", "rank": 3}]}
        LR.apply_experience(pset, exp)
        assert [p["id"] for p in pset["proposals"]] == [
            "retreat:lift_traverse:PRESENT@10cm", "reseat:rest"]
        assert [p["rank"] for p in pset["proposals"]] == [1, 2]
        assert pset["proposals"][0]["stored"] is True
        assert pset["refused"][0]["candidate"] == "retreat:joint:PRESENT"

    def test_other_contexts_identities_and_normal_records_do_not_count(self, store):
        write(store, rating="bad", ident=OTHER)
        write(store, mode="normal")
        key = LR.attempts(store)[-1].context_key
        exp = LR.experience_for(LR.attempts(store), key, SIM.to_dict())
        assert exp["bad"] == [] and exp["stored"] == {}
        exp = LR.experience_for(LR.attempts(store), "another key", OTHER.to_dict())
        assert exp["bad"] == []

    def test_a_normal_set_is_never_ranked_by_experience(self):
        with pytest.raises(ValueError):
            LR.apply_experience({"mode": "normal", "proposals": []}, {})


# -- the override's pure parts ------------------------------------------------------------------

class TestOverridePure:
    def test_consequences_aggregate_pairs_and_flag_the_board(self):
        fl = {"contacts": [
            {"leg": 0, "contact": {"body1": "r_gripper_finger", "body2": "red_cube",
                                   "samples": 3, "deepest_m": 0.0004},
             "allowed": False, "predicted": True, "max_force_n": 2.5},
            {"leg": 1, "contact": {"body1": "red_cube", "body2": "r_gripper_finger",
                                   "samples": 2, "deepest_m": 0.0009},
             "allowed": False, "predicted": True, "max_force_n": 1.0}],
            "object_displacement_m": {"red_cube": 0.025, "blue": 0.001},
            "final_posture": "rest", "arrived": True}
        c = OV.consequences(fl)
        assert len(c["contacts"]) == 1
        p = c["contacts"][0]
        assert p["steps"] == 5 and p["max_force_n"] == 2.5
        assert p["min_distance_m"] == pytest.approx(-0.0009)
        assert c["board_disturbed"] is True and "red_cube" in c["over_drift_tolerance_m"]
        assert c["unpredicted_contacts"] == []

    def test_rank_key_is_fewest_then_smallest_then_goal(self):
        a = CA.Candidate("a", "joint", "retreat:joint", "PRESENT", "present", [], ())
        b = CA.Candidate("b", "joint", "retreat:joint", "REST", "rest", [], ())
        assert OV.rank_key(1, 0.5, a, None) < OV.rank_key(2, 0.0, b, None)
        assert OV.rank_key(1, 0.1, a, None) < OV.rank_key(1, 0.2, b, None)
        assert OV.rank_key(1, 0.1, b, "rest") < OV.rank_key(1, 0.1, a, "rest")

    def test_kind_groups(self):
        assert OV.kind_group("reseat") == "reseat"
        assert OV.kind_group("lift_lower") == "lift_lower"
        for k in ("joint", "lift_traverse", "reverse"):
            assert OV.kind_group(k) == "retreat"
        assert OV.SECOND_CONFIRM_TEXT == "move despite the consequence"


# -- the learning set ----------------------------------------------------------------------------

def plan(scene, present, **kw):
    kw.setdefault("needed_posture", "rest")
    return PL.plan_recovery(present, scene=scene, trigger_code="RecoveryNeeded",
                            solve=IK(), backend=kw.pop("backend", "mujoco-remote"),
                            identity=SIM, env={}, lift_steps_m=[0.05], **kw)


@pytest.fixture(scope="module")
def stuck(scene):
    """A2 seed 2's start (pitch +35): every candidate fails rule 4 (#247)."""
    present = rest_plus(r_shoulder_pitch=35.0)
    return present, plan(scene, present, mode="learning"), plan(scene, present)


class TestLearningSet:
    def test_nothing_passes_so_the_override_is_offered_last(self, stuck):
        _present, rp, _normal = stuck
        s = rp.proposal_set
        PL.assert_learning_set(s)
        assert s["mode"] == "learning" and s["proposals"] == []
        assert s["override_available"] is True and s["rating_required"] is True
        ch = s["override"]["choices"]
        assert 1 <= len(ch) <= OV.KEEP and s["override"]["candidate"] == ch[0]["id"]
        keys = [(c["failing_count"], c["worst_violation_mm"]) for c in ch]
        assert keys == sorted(keys)
        for c in ch:
            assert c["arrival_posture"] in ("present", "rest")
            assert c["second_confirm_text"] == "move despite the consequence"
            assert c["failing_checks"] and c["signature"]
            assert c["predicted_contacts"]
        assert {c.candidate.id for c in rp.override_choices} == {c["id"] for c in ch}

    def test_the_predicted_contacts_name_the_failing_pairs_bodies(self, stuck):
        c = stuck[1].proposal_set["override"]["choices"][0]
        bodies = {tuple(p["bodies"]) for p in c["predicted_contacts"]}
        failing = [f["pair"] for f in c["failing_checks"] if f["pair"].startswith("table|")]
        for pair in failing:
            link = pair.split("|")[1]
            for b in OV.LINK_BODIES[link]:
                assert tuple(sorted((b, "table_top"))) in bodies

    def test_the_normal_set_is_todays(self, scene, stuck):
        present, _rp, normal = stuck
        s = normal.proposal_set
        PL.assert_normal_set(s)
        assert s["mode"] == "normal" and s["override_available"] is False
        for banned in ("override", "tried", "rating_required", "experience"):
            assert banned not in s
        # tried kinds and learned edges are ignored in normal mode
        again = plan(scene, present, tried=[{"kind": "joint"}],
                     edges=[{"record_id": "x", "learned_start": {}, "path": []}])
        a, b = dict(s), dict(again.proposal_set)
        assert json.dumps(a, sort_keys=True) == json.dumps(b, sort_keys=True)

    def test_learning_off_the_simulator_is_today_refusal(self, scene):
        present = rest_plus(r_shoulder_pitch=35.0)
        rp = plan(scene, present, mode="learning", backend="kinematic")
        assert rp.proposal_set["mode"] == "normal"
        assert rp.proposal_set["override_available"] is False
        assert "override" not in rp.proposal_set and rp.override_choices == []

    def test_a_tried_kind_is_not_offered_again_and_becomes_an_override_choice(self, scene):
        present = rest_out_plus(r_shoulder_pitch=25.0)
        first = plan(scene, present, mode="learning", needed_posture="present")
        kinds = {p["kind"] for p in first.proposal_set["proposals"]}
        assert "retreat" in kinds
        t = {"candidate": "retreat:joint:PRESENT", "kind": "joint", "stop_reason": "contact",
             "detail": "the forearm pressed harder", "stop_pair": ["r_forearm", "table_top"],
             "stop_depth_m": 0.0004}
        rp = plan(scene, present, mode="learning", needed_posture="present", tried=[t])
        s = rp.proposal_set
        PL.assert_learning_set(s)
        assert all(p["kind"] != "retreat" for p in s["proposals"])
        flight = [r for r in s["refused"]
                  if any(f["rule"] == "flight" for f in r["failing_checks"])]
        assert flight and "stopped" in flight[0]["failing_checks"][0]["detail"]
        assert s["tried"] == [t]
        ch = (s["override"] or {}).get("choices") or []
        assert any("flight" in c["failed_by"] for c in ch)
        stop = [c for c in ch if "flight" in c["failed_by"]][0]
        assert ["r_forearm", "table_top"] in [p["bodies"] for p in stop["predicted_contacts"]]
        if s["proposals"]:
            assert s["override_available"] is False and s["override_reason"]

    def test_a_learned_edge_that_matches_the_start_is_offered_first(self, scene):
        present = rest_out_plus(r_shoulder_pitch=25.0)
        base = plan(scene, present, mode="learning", needed_posture="present")
        top = base.proposals[0].candidate
        path = [list(p.joints) + [p.gripper_deg] for p in top.points]
        edge = {"record_id": "edge0001", "strategy_id": top.id,
                "learned_start": {n: present[n] for n in R.GROSS_JOINTS},
                "start_tolerance_deg": 8.0, "path": path,
                "target_posture": top.arrival_posture, "approver": "owner",
                "approved_at_utc": "t"}
        rp = plan(scene, present, mode="learning", needed_posture="present", edges=[edge])
        first = rp.proposal_set["proposals"][0]
        assert first["kind"] == "learned" and first["strategy"] == "learned_edge"
        assert first["parameters"]["edge_id"] == "edge0001"
        PL.assert_learning_set(rp.proposal_set)
        far = dict(edge, learned_start={n: present[n] + (9.0 if n == "r_shoulder_pitch" else 0)
                                        for n in R.GROSS_JOINTS})
        rp2 = plan(scene, present, mode="learning", needed_posture="present", edges=[far])
        assert all(p["kind"] != "learned" for p in rp2.proposal_set["proposals"])
        # judged as a retreat: the strictest start rule
        assert rp.proposals[0].candidate.is_retreat

    def test_assert_learning_set_catches_an_override_beside_proposals(self, scene, stuck):
        present = rest_out_plus(r_shoulder_pitch=25.0)
        s = copy.deepcopy(plan(scene, present, mode="learning",
                               needed_posture="present").proposal_set)
        assert s["proposals"]
        s["override"] = copy.deepcopy(stuck[1].proposal_set["override"])
        PL.assert_learning_set(s)                   # listed, not available: fine
        s["override_available"] = True
        with pytest.raises(AssertionError, match="beside proposals"):
            PL.assert_learning_set(s)

    def test_with_proposals_left_the_override_is_listed_but_not_available(self, scene, stuck):
        present = rest_out_plus(r_shoulder_pitch=25.0)
        free = plan(scene, present, mode="learning", needed_posture="present")
        assert free.proposals
        s = PL.build_proposal_set({"code": "c", "text": ""}, {}, free.proposals, [],
                                  mode="learning",
                                  override_choices=stuck[1].override_choices)
        assert s["proposals"] and s["override"]["choices"]
        assert s["override_available"] is False
        assert s["override_reason"] == PL.OVERRIDE_WAIT_REASON
        PL.assert_learning_set(s)
        s2 = PL.build_proposal_set({"code": "c", "text": ""}, {}, [], [], mode="learning",
                                   override_choices=stuck[1].override_choices)
        assert s2["override_available"] is True and s2["override_reason"] == ""

    def test_the_override_never_offers_a_candidate_to_another_posture(self, scene):
        import dataclasses
        from reachy_ai.tasks.recovery.check import check_candidate
        from reachy_ai.tasks.recovery.workspace import workspace_from_scene
        present = rest_plus(r_shoulder_pitch=35.0)
        rp = plan(scene, present, mode="learning")
        base = rp.override_choices[0].check
        odd = dataclasses.replace(base.candidate, arrival_posture="rest_out", id="odd")
        chk = check_candidate(odd, scene)
        assert not chk.passed
        assert PL._override_choices([chk], {}, {}, None, True, None,
                                    workspace_from_scene(scene)) == []
        assert len(PL._override_choices([base], {}, {}, None, True, None,
                                        workspace_from_scene(scene))) == 1

    def test_a_learned_edge_is_never_offered_in_normal_mode(self, scene):
        present = rest_out_plus(r_shoulder_pitch=25.0)
        base = plan(scene, present, mode="learning", needed_posture="present")
        top = base.proposals[0].candidate
        edge = {"record_id": "edge0001", "strategy_id": top.id,
                "learned_start": {n: present[n] for n in R.GROSS_JOINTS},
                "start_tolerance_deg": 8.0,
                "path": [list(p.joints) + [p.gripper_deg] for p in top.points],
                "target_posture": top.arrival_posture}
        rp = plan(scene, present, needed_posture="present", edges=[edge])
        assert all(p["kind"] != "learned" for p in rp.proposal_set["proposals"])
        assert all(c.candidate.kind != "learned" for c in rp.checks)

    def test_assert_normal_set_catches_learning_fields(self, stuck):
        s = copy.deepcopy(stuck[2].proposal_set)
        s["override"] = {"choices": []}
        with pytest.raises(AssertionError):
            PL.assert_normal_set(s)


# -- the promotion record spec ------------------------------------------------------------------

def test_the_promotion_spec_has_optional_fields_only():
    import dataclasses
    for f in dataclasses.fields(RecoveryPromotionSpec):
        if f.name in ("task_id", "task_type", "scene_revision", "arm_policy",
                      "success_definition", "forbidden_contact_policy",
                      "randomization_profile"):
            continue
        assert (f.default is not dataclasses.MISSING
                or f.default_factory is not dataclasses.MISSING), f.name
