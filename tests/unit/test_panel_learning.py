"""#214a: the learning mode in the command panel (design note §3, §5, §6).

  * the switch: per session, server-side, normal by default, forced normal off
    the simulator, locked while a motion runs, applied from the next proposal;
  * normal mode exactly as #213 (the job, the set, the card, the refusals);
  * the learning set, the override's two confirms and its record;
  * ratings (learning only), and the owner's approval and revocation with who
    and when.

The executor and the sim link are fakes; nothing moves.  The plans are real
(stage A planner, host IK mirror), computed once.  Python 3.8 compatible.
"""

import copy
import json
import os
import sys
import time

import pytest

_HERE = os.path.dirname(__file__)
for _p in ("../../web", "../../src", "../../native_mujoco", "."):
    _abs = os.path.join(_HERE, _p)
    if _abs not in sys.path:
        sys.path.insert(0, _abs)

np = pytest.importorskip("numpy")

import panel_recovery as PRC  # noqa: E402
from panel_routes import PanelRoutes  # noqa: E402
from reachy_ai.experience.store import ExperienceStore  # noqa: E402
from reachy_ai.motion import rig_routes as R  # noqa: E402
from reachy_ai.scene.awareness import SceneModel  # noqa: E402
from reachy_ai.tasks.recovery import jobs as J  # noqa: E402
from reachy_ai.tasks.recovery import learning as LR  # noqa: E402
from reachy_ai.tasks.recovery import override as OV  # noqa: E402
from reachy_ai.tasks.recovery import plan as PL  # noqa: E402
from reachy_ai.tasks.recovery import records as RC  # noqa: E402
from tasks import Capabilities  # noqa: E402

from tests.unit.test_panel_recovery import FakeLink, FakeTask, _config  # noqa: E402

SCENE = os.path.join(_HERE, "../../scenes/FWDCenterLabSivaPool.yaml")
IDENT = {"model_sha256": "abc", "scene_sha256": "", "backend_name": "native_mujoco"}


class FakeIK:
    def __call__(self, xyz, **kw):
        return [R.PRESENT[n] for n in R.ARM7]


def _plan(mode, present, goal):
    scene = SceneModel.from_yaml(SCENE)
    job = {"backend": "mujoco-remote", "identity": IDENT, "needed_posture": goal,
           "trigger": {"code": "RecoveryNeeded", "text": "stuck"}, "live": {},
           "lift_steps_m": [0.05], "mode": mode}
    return J.run_plan(job, present=present, neck=None, scene=scene, solve=FakeIK())


@pytest.fixture(scope="module")
def plans():
    """The A2 seed 2 start (nothing passes) and a start the retreats leave, each
    planned in both modes."""
    stuck = dict(R.REST)
    stuck["r_shoulder_pitch"] += 35.0
    free = dict(R.REST_OUT)
    free["r_shoulder_pitch"] += 25.0
    return {("stuck", "learning"): _plan("learning", stuck, "rest"),
            ("stuck", "normal"): _plan("normal", stuck, "rest"),
            ("free", "learning"): _plan("learning", free, "present"),
            ("free", "normal"): _plan("normal", free, "present")}


class Executor:
    """Answers the plan job with the precomputed plan of its start and mode."""

    def __init__(self, plans, start="stuck", backend="mujoco-remote"):
        self.plans, self.start, self.backend = plans, start, backend
        self.calls = []
        self.busy = False
        self.epoch = 0
        self.fly_result = {"status": "moved", "final_posture": "rest",
                           "start_posture": None, "flown": ["x"],
                           "evidence": {"recovery": {"flight": {
                               "arrived": True, "stopped": False, "stop_reason": None,
                               "legs_flown": 3, "legs_total": 3, "final_posture": "rest",
                               "contacts": [{"leg": 0, "contact": {
                                   "body1": "r_gripper_finger", "body2": "table_top",
                                   "samples": 4, "deepest_m": 0.002},
                                   "allowed": False, "predicted": True,
                                   "max_force_n": 12.5}],
                               "object_displacement_m": {"red_cube": 0.0001}}}}}

    def recovery_context(self):
        return {"backend": self.backend, "identity": dict(IDENT)}

    def motion_epoch(self):
        return self.epoch

    def motion_busy(self):
        return self.busy

    def available(self, proposal=None):
        return True, ""

    def commanded_history(self, plan_id):
        return None

    def run_recovery_job(self, kind, job, on_phase=None, should_cancel=None,
                         deadline_s=0, flight=False):
        self.calls.append((kind, copy.deepcopy(job), flight))
        if kind == "recovery_plan":
            return copy.deepcopy(self.plans[(self.start, job.get("mode") or "normal")])
        if kind == "recovery_look":
            if "restore_zoom" in job:
                return {"status": "looked", "look": {"restored": True}}
            return {"status": "looked", "look": {"previous_zoom": ["out", 0],
                                                  "settled": True}}
        return copy.deepcopy(self.fly_result)


def make(plans, tmp_path, start="stuck", backend="mujoco-remote"):
    ex = Executor(plans, start, backend)
    svc = PRC.RecoveryService(
        executor=ex, link=FakeLink(1.0), scene_file=SCENE,
        task_lookup=lambda sid, tid: FakeTask,
        continue_task=lambda sid, tid: (True, "resumed"),
        artifact_dir=str(tmp_path / "art"), db_path=str(tmp_path / "rec.db"),
        recorder_config=lambda: _config())
    return svc, ex


@pytest.fixture
def svc(plans, tmp_path):
    s, ex = make(plans, tmp_path)
    yield s, ex
    s.shutdown()


def plan_now(svc, session="s1", **payload):
    payload.setdefault("task_id", "t1")
    payload.setdefault("needed_posture", "rest")
    code, body = svc.plan(session, payload)
    assert code == 202
    svc.wait_idle(60.0)
    return body["recovery_id"]


def learning(svc, session="s1"):
    code, body = svc.set_mode(session, {"mode": "learning"})
    assert code == 200 and body["mode"] == "learning"


def jobs(ex, kind):
    return [c for c in ex.calls if c[0] == kind]


# -- the switch -----------------------------------------------------------------------------

class TestSwitch:
    def test_normal_is_the_default_and_the_mode_is_per_session(self, svc):
        s, _ex = svc
        assert s.get("s1")["mode"] == "normal" and s.get_mode("s1")["mode"] == "normal"
        learning(s, "s1")
        assert s.get("s1")["mode"] == "learning" and s.get("s2")["mode"] == "normal"
        assert s.get_mode("s1")["mode_changed_utc"]

    def test_only_normal_or_learning(self, svc):
        s, _ex = svc
        for bad in (None, "", "Learning", "override", 1):
            with pytest.raises(PRC.RecoveryError) as e:
                s.set_mode("s1", {"mode": bad})
            assert e.value.status == 400
        assert s.get("s1")["mode"] == "normal"

    @pytest.mark.parametrize("backend", ["kinematic", "fixture", "physical", "", None])
    def test_off_the_simulator_it_is_forced_normal(self, plans, tmp_path, backend):
        s, _ex = make(plans, tmp_path, backend=backend)
        try:
            with pytest.raises(PRC.RecoveryError) as e:
                s.set_mode("s1", {"mode": "learning"})
            assert e.value.status == 409 and e.value.code == "not_simulator"
            info = s.get_mode("s1")
            assert info["mode"] == "normal" and info["learning_available"] is False
            # and a session set to learning while on the simulator reads normal off it
            s._modes["s1"] = ("learning", "t")
            assert s.mode_of("s1") == "normal"
        finally:
            s.shutdown()

    def test_it_cannot_change_while_a_motion_runs(self, svc):
        s, ex = svc
        ex.busy = True
        with pytest.raises(PRC.RecoveryError) as e:
            s.set_mode("s1", {"mode": "learning"})
        assert e.value.status == 409 and e.value.code == "motion_running"
        assert s.get_mode("s1")["mode_locked"] is True
        ex.busy = False
        rid = plan_now(s)
        s._items[rid].state = "flying"
        with pytest.raises(PRC.RecoveryError) as e:
            s.set_mode("s1", {"mode": "learning"})
        assert e.value.code == "motion_running"
        s._items[rid].state = "looking"
        with pytest.raises(PRC.RecoveryError):
            s.set_mode("s1", {"mode": "learning"})
        s._items[rid].state = "done"
        learning(s)

    def test_a_change_applies_from_the_next_proposal(self, svc):
        s, ex = svc
        learning(s)
        rid = plan_now(s)
        assert s.get_one("s1", rid)["mode"] == "learning"
        s.set_mode("s1", {"mode": "normal"})
        # the planned recovery keeps its mode, but nothing learning-only is reachable
        assert s.get_one("s1", rid)["mode"] == "learning"
        code, body = s.override("s1", {"recovery_id": rid, "action": "select"})
        assert code == 409 and body["code"] == "override_unavailable"
        rid2 = plan_now(s)
        assert s.get_one("s1", rid2)["mode"] == "normal"

    def test_a_recovery_planned_in_normal_mode_never_offers_the_override(self, svc):
        s, _ex = svc
        rid = plan_now(s)                                 # planned in normal mode
        learning(s)                                       # switched afterwards
        s._items[rid].state = "ready"
        code, body = s.override("s1", {"recovery_id": rid, "action": "select"})
        assert code == 409 and body["code"] == "override_unavailable"
        assert "planned in normal mode" in body["error"]
        assert s.get_one("s1", rid)["override_available"] is False

    def test_the_sessions_kept_are_bounded(self, svc):
        s, _ex = svc
        for k in range(PRC.MODE_SESSIONS + 10):
            s.set_mode("s%d" % k, {"mode": "learning"})
        assert len(s._modes) == PRC.MODE_SESSIONS


# -- normal mode is #213's ------------------------------------------------------------------------

class TestNormalUnchanged:
    def test_the_plan_job_carries_nothing_new(self, svc):
        s, ex = svc
        plan_now(s)
        job = jobs(ex, "recovery_plan")[0][1]
        for key in ("mode", "tried", "edges"):
            assert key not in job

    def test_the_card_and_the_set_are_normal(self, plans, tmp_path):
        s, ex = make(plans, tmp_path, start="free")
        try:
            rid = plan_now(s, needed_posture="present")
            card = s.get_one("s1", rid)
            assert card["mode"] == "normal" and card["override_available"] is False
            for key in ("override", "tried", "rating_required", "ratings", "rating_needed",
                        "experience", "override_selected"):
                assert key not in card
            for p in card["proposals"]:
                assert "predicted_contacts" not in p and "stored" not in p
            pid = card["proposals"][0]["id"]
            s.confirm("s1", rid, pid)
            s.wait_idle(10.0)
            fly = jobs(ex, "recovery_fly")[0][1]
            assert "mode" not in fly and "override" not in fly
            row = ExperienceStore.open(str(tmp_path / "rec.db"))
            with row as store:
                t = store.get_trial(s.get_one("s1", rid)["records"][0])
            assert json.loads(t["task_spec_json"])["mode"] == "normal"
            assert json.loads(t["task_spec_json"])["rating"] is None
        finally:
            s.shutdown()

    def test_the_override_and_the_rating_refuse_in_normal_mode(self, svc):
        s, _ex = svc
        rid = plan_now(s)
        assert s.get_one("s1", rid)["state"] == "refused"       # today's refusal
        code, body = s.override("s1", {"recovery_id": rid, "action": "select"})
        assert code == 409 and body["error"] == PL.OVERRIDE_REASON
        assert body["override_available"] is False
        with pytest.raises(PRC.RecoveryError) as e:
            s.rate("s1", {"recovery_id": rid, "record_id": "x", "rating": "good"})
        assert e.value.code == "rating_unavailable"
        for fn, payload in ((s.approve, {"group_id": "g", "approver": "o", "approve": True}),
                            (s.revoke, {"record_id": "r", "who": "o"})):
            with pytest.raises(PRC.RecoveryError) as e:
                fn("s1", payload)
            assert e.value.code == "learning_only"


# -- the learning set and the override ---------------------------------------------------------------

class TestOverride:
    def ready(self, s, ex):
        learning(s)
        rid = plan_now(s)
        card = s.get_one("s1", rid)
        assert card["state"] == "ready" and card["mode"] == "learning"
        return rid, card

    def test_the_plan_job_carries_the_mode_tried_and_edges(self, svc):
        s, ex = svc
        self.ready(s, ex)
        job = jobs(ex, "recovery_plan")[0][1]
        assert job["mode"] == "learning" and job["tried"] == [] and job["edges"] == []

    def test_with_nothing_passing_the_override_is_offered_with_its_numbers(self, svc):
        s, ex = svc
        rid, card = self.ready(s, ex)
        assert card["proposals"] == [] and card["override_available"] is True
        o = card["override"]
        assert o["arrival_posture"] in ("present", "rest") and o["failing_checks"]
        assert o["predicted_contacts"] and o["second_confirm_text"] == OV.SECOND_CONFIRM_TEXT
        assert card["rating_required"] is True and card["rating_needed"] == []
        # its look was taken at once (the views are part of the consequence)
        looks = [c for c in jobs(ex, "recovery_look") if "neck" in c[1]]
        assert looks and o["look_state"] in ("proceed", "refuse")
        PL.assert_learning_set(s._items[rid].proposal_set)

    def test_two_confirms_the_second_with_the_words(self, svc):
        self.fly(svc)

    def fly(self, svc):
        s, ex = svc
        rid, card = self.ready(s, ex)
        cand = card["override"]["id"]
        with pytest.raises(PRC.RecoveryError) as e:          # no selection yet
            s.override("s1", {"recovery_id": rid, "action": "confirm",
                              "confirm_text": OV.SECOND_CONFIRM_TEXT})
        assert e.value.code == "not_selected"
        code, _b = s.override("s1", {"recovery_id": rid, "action": "select"})
        assert code == 202
        s.wait_idle(10.0)
        assert s.get_one("s1", rid)["override"]["selected"] is True
        for text in ("", "yes", "move despite the consequences", "MOVE DESPITE THE CONSEQUENCE"):
            with pytest.raises(PRC.RecoveryError) as e:
                s.override("s1", {"recovery_id": rid, "action": "confirm", "confirm_text": text})
            assert e.value.code == "not_confirmed"
        assert jobs(ex, "recovery_fly") == []
        with pytest.raises(PRC.RecoveryError) as e:
            s.override("s1", {"recovery_id": rid, "action": "confirm", "candidate": "other",
                              "confirm_text": OV.SECOND_CONFIRM_TEXT})
        assert e.value.code == "wrong_candidate"
        code, _b = s.override("s1", {"recovery_id": rid, "action": "confirm",
                                     "confirm_text": OV.SECOND_CONFIRM_TEXT})
        assert code == 202
        s.wait_idle(10.0)
        fly = jobs(ex, "recovery_fly")[0][1]
        assert fly["mode"] == "learning" and fly["candidate"]["id"] == cand
        assert fly["override"]["signature"] == card["override"]["signature"]
        assert fly["override"]["predicted_contacts"]
        done = s.get_one("s1", rid)
        assert done["state"] == "done"
        f = done["flights"][0]
        assert f["override"] is True and f["consequences"]["contacts"][0]["max_force_n"] == 12.5
        assert [c.get("override") for c in done["confirms"]] == [True]
        assert done["rating_needed"] == done["records"]
        return s, rid, done

    def test_the_second_confirm_needs_the_overrides_look(self, svc):
        s, ex = svc
        rid, card = self.ready(s, ex)
        s.override("s1", {"recovery_id": rid, "action": "select"})
        s.wait_idle(10.0)
        s._items[rid].looks.pop(card["override"]["id"])  # no look taken
        with pytest.raises(PRC.RecoveryError) as e:
            s.override("s1", {"recovery_id": rid, "action": "confirm",
                              "confirm_text": OV.SECOND_CONFIRM_TEXT})
        assert e.value.code == "not_seen"
        assert jobs(ex, "recovery_fly") == []

    def test_no_rating_once_the_session_is_back_in_normal_mode(self, svc):
        s, rid, done = self.fly(svc)
        s.set_mode("s1", {"mode": "normal"})
        with pytest.raises(PRC.RecoveryError) as e:
            s.rate("s1", {"recovery_id": rid, "record_id": done["records"][0],
                          "rating": "good"})
        assert e.value.code == "rating_unavailable"
        assert "only in learning mode" in e.value.message

    def test_a_stale_look_needs_taking_again(self, svc):
        s, ex = svc
        rid, _card = self.ready(s, ex)
        s.override("s1", {"recovery_id": rid, "action": "select"})
        s.wait_idle(10.0)
        ex.epoch += 1                                       # the arm moved since
        with pytest.raises(PRC.RecoveryError) as e:
            s.override("s1", {"recovery_id": rid, "action": "confirm",
                              "confirm_text": OV.SECOND_CONFIRM_TEXT})
        assert e.value.code == "stale_look"

    def test_the_override_record_and_its_rating(self, svc, tmp_path):
        s, rid, done = self.fly(svc)
        tid = done["records"][0]
        with ExperienceStore.open(str(tmp_path / "rec.db")) as store:
            row = store.get_trial(tid)
        spec = json.loads(row["task_spec_json"])
        assert spec["mode"] == "learning" and spec["override"] is True
        assert spec["strategy"] == "override" and spec["rating"] is None
        cons = spec["parameters"]["consequences"]
        assert cons["failing_checks"] and cons["predicted_contacts"]
        assert cons["measured"]["contacts"] and cons["second_confirm_text"] == OV.SECOND_CONFIRM_TEXT
        assert cons["selected_utc"] and cons["confirmed_utc"]
        code, card = s.rate("s1", {"recovery_id": rid, "record_id": tid, "rating": "bad",
                                   "note": "pressed the table"})
        assert code == 200 and card["ratings"][tid]["rating"] == "bad"
        assert card["rating_needed"] == []
        with ExperienceStore.open(str(tmp_path / "rec.db")) as store:
            assert json.loads(store.get_trial(tid)["task_spec_json"])["rating"] == "bad"
        with pytest.raises(PRC.RecoveryError) as e:
            s.rate("s1", {"recovery_id": rid, "record_id": "nope", "rating": "good"})
        assert e.value.status == 404
        with pytest.raises(PRC.RecoveryError) as e:
            s.rate("s1", {"recovery_id": rid, "record_id": tid, "rating": "great"})
        assert e.value.status == 400

    def test_proposals_left_mean_no_override_until_every_look_refused(self, plans, tmp_path):
        s, ex = make(plans, tmp_path, start="free")
        try:
            learning(s)
            rid = plan_now(s, needed_posture="present")
            card = s.get_one("s1", rid)
            assert card["proposals"] and card["override_available"] is False
            assert "no proposal passes" in card["override_reason"]
            with pytest.raises(PRC.RecoveryError) as e:
                s.override("s1", {"recovery_id": rid, "action": "select"})
            assert e.value.code == "override_unavailable"
            rec = s._items[rid]
            for p in card["proposals"]:                      # every look refuses
                rec.looks[p["id"]] = {"state": "refuse", "decision": {
                    "action": "refuse", "reason": "a point is hidden by the board"},
                    "motion_epoch": 0}
            card = s.get_one("s1", rid)
            assert card["override_available"] is True
            assert "look" in card["override"]["failed_by"]
        finally:
            s.shutdown()

    def test_a_stopped_flight_is_tried_in_the_next_plan(self, plans, tmp_path):
        s, ex = make(plans, tmp_path, start="free")
        try:
            learning(s)
            rid = plan_now(s, needed_posture="present")
            pid = s.get_one("s1", rid)["proposals"][0]["id"]
            ex.fly_result = {"status": "failed", "stop_reason": "contact",
                             "detail": "the forearm pressed harder",
                             "evidence": {"recovery": {"flight": {
                                 "arrived": False, "stopped": True, "stop_reason": "contact",
                                 "contacts": [{"leg": 0, "allowed": False, "contact": {
                                     "body1": "r_forearm", "body2": "table_top",
                                     "samples": 2, "deepest_m": 0.0004}}]}}}}
            s.confirm("s1", rid, pid)
            s.wait_idle(10.0)
            assert s.get_one("s1", rid)["state"] == "stopped"
            plan_now(s, needed_posture="present", previous_recovery_id=rid)
            job = jobs(ex, "recovery_plan")[-1][1]
            t = job["tried"][0]
            assert t["candidate"] == pid and t["kind"] == "joint"
            assert t["stop_pair"] == ["r_forearm", "table_top"]
            assert t["stop_depth_m"] == 0.0004 and t["stop_reason"] == "contact"
        finally:
            s.shutdown()


# -- the owner's approval and revocation ----------------------------------------------------------------

def seed_clean(db, n=3):
    present = dict(R.REST_OUT)
    present["r_shoulder_pitch"] += 25.0
    prop = {"id": "retreat:joint:PRESENT", "kind": "retreat", "strategy": "retreat:joint",
            "target": "present", "arrival_posture": "present", "path_summary": {},
            "parameters": {}, "checks": {"verdict": {"passed": True}}}
    ids = []
    with ExperienceStore.open(db) as store:
        for _ in range(n):
            spec = RC.build_recovery_spec(
                trigger_code="RecoveryNeeded", trigger_text="", present=present,
                scene_name="FWDCenterLabSivaPool", scene_revision="", proposal=prop,
                look={"decision": {"action": "proceed", "coverage_fraction": 1.0}},
                flight={"arrived": True, "final_posture": "present"}, mode="learning",
                path=[[0.0] * 8, [1.0] * 8])
            tid = RC.write_recovery_record(store, spec, _config())
            RC.rate_recovery_record(store, tid, "good")
            ids.append(tid)
    return ids


class TestApproval:
    def test_the_owner_approves_in_the_panel_with_who_and_when(self, svc, tmp_path):
        s, _ex = svc
        ids = seed_clean(str(tmp_path / "rec.db"))
        doc = s.learning("s1")
        assert doc["k"] == 3 and len(doc["candidates"]) == 1 and doc["records"] == []
        gid = doc["candidates"][0]["group_id"]
        learning(s)
        with pytest.raises(PRC.RecoveryError) as e:
            s.approve("s1", {"group_id": gid, "approve": True})
        assert e.value.code == "no_approver"
        with pytest.raises(PRC.RecoveryError) as e:
            s.approve("s1", {"group_id": gid, "approver": "owner"})
        assert e.value.code == "not_approved"
        code, doc = s.approve("s1", {"group_id": gid, "approver": "owner", "approve": True})
        assert code == 200 and doc["approved"]
        r = doc["records"][0]
        assert r["approver"] == "owner" and r["approved_at_utc"].endswith("Z")
        assert r["evidence_trial_ids"] == ids and r["status"] == "promoted"
        assert doc["in_force"][0]["record_id"] == doc["approved"]
        # the edge is handed to the next learning plan
        plan_now(s)
        edges = [c for c in s._executor.calls if c[0] == "recovery_plan"][-1][1]["edges"]
        assert edges and edges[0]["record_id"] == doc["approved"]
        # and revoked, with who, when and why
        with pytest.raises(PRC.RecoveryError) as e:
            s.revoke("s1", {"record_id": doc["approved"]})
        assert e.value.code == "no_approver"
        code, doc2 = s.revoke("s1", {"record_id": doc["approved"], "who": "owner",
                                     "reason": "not wanted"})
        r = doc2["records"][0]
        assert r["status"] == "revoked"
        last = r["status_history"][-1]
        assert last["who"] == "owner" and last["why"] == "not wanted" and last["when_utc"]
        assert doc2["in_force"] == []
        plan_now(s)
        assert [c for c in s._executor.calls if c[0] == "recovery_plan"][-1][1]["edges"] == []

    def test_a_reset_count_is_not_approvable(self, svc, tmp_path):
        s, _ex = svc
        seed_clean(str(tmp_path / "rec.db"), n=2)
        learning(s)
        with pytest.raises(PRC.RecoveryError) as e:
            s.approve("s1", {"group_id": "0" * 16, "approver": "owner", "approve": True})
        assert e.value.code == "promotion_refused"

    def test_a_bad_rating_of_a_learned_edge_flight_demotes_the_edge(self, svc, tmp_path):
        s, _ex = svc
        db = str(tmp_path / "rec.db")
        seed_clean(db)
        learning(s)
        gid = s.learning("s1")["candidates"][0]["group_id"]
        _c, doc = s.approve("s1", {"group_id": gid, "approver": "owner", "approve": True})
        edge = doc["approved"]
        present = dict(R.REST_OUT)
        present["r_shoulder_pitch"] += 25.0
        prop = {"id": "learned:%s:PRESENT" % edge[:16], "kind": "learned",
                "strategy": "learned_edge", "target": "present", "arrival_posture": "present",
                "path_summary": {}, "parameters": {"edge_id": edge},
                "checks": {"verdict": {"passed": True}}}
        with ExperienceStore.open(db) as store:
            spec = RC.build_recovery_spec(
                trigger_code="RecoveryNeeded", trigger_text="", present=present,
                scene_name="FWDCenterLabSivaPool", scene_revision="", proposal=prop,
                look={"decision": {"action": "proceed", "coverage_fraction": 1.0}},
                flight={"arrived": True, "final_posture": "present"}, mode="learning")
            tid = RC.write_recovery_record(store, spec, _config())
            rec = PRC._Recovery("r1", "s1", "")
            rec.mode = "learning"
            assert s._demote_after(store, rec, tid) is None        # a clean flight
            out = s._demote_after(store, rec, tid, rating="bad")
        assert out["record_id"] == edge and out["status"] == "demoted"
        assert s.learning("s1")["records"][0]["status"] == "demoted"


# -- the routes ------------------------------------------------------------------------------------------

class TestRoutes:
    def test_the_new_routes_reach_the_service(self, svc):
        s, _ex = svc
        routes = PanelRoutes(lambda: None, Capabilities(), recipes=None, language=None,
                             recovery=s)
        code, body = routes.handle_get("/recovery/mode", "s1")
        assert code == 200 and body["mode"] == "normal"
        code, body = routes.handle_post("/recovery/mode", "s1", {"mode": "learning"})
        assert code == 200 and body["mode"] == "learning"
        code, body = routes.handle_get("/recovery/learning", "s1")
        assert code == 200 and body["k"] == 3
        code, body = routes.handle_post("/recovery/learning/approve", "s1",
                                        {"group_id": "x", "approver": "o", "approve": True})
        assert code == 409 and body["code"] == "promotion_refused"
        code, body = routes.handle_post("/recovery/learning/revoke", "s1",
                                        {"record_id": "x", "who": "o"})
        assert code == 409 and body["code"] == "revoke_refused"
        code, body = routes.handle_post("/recovery/rate", "s1",
                                        {"recovery_id": "x", "record_id": "y", "rating": "good"})
        assert code == 404
        code, body = routes.handle_post("/recovery/mode", "s1", {"mode": "x"})
        assert code == 400


# -- the scenario tool in learning mode ------------------------------------------------------------------

import tools.recovery_scenarios.runner as RN  # noqa: E402
from tests.unit.test_recovery_scenarios import FakePanel, FakeSeeder, FakeSim  # noqa: E402


class LiveExecutor(Executor):
    """Plans each job for real from ``present`` (so a re-plan sees ``tried``)."""

    def __init__(self, present, goal, **kw):
        super().__init__({}, **kw)
        self.present, self.goal = present, goal
        self.scene = SceneModel.from_yaml(SCENE)

    def run_recovery_job(self, kind, job, **kw):
        if kind == "recovery_plan":
            self.calls.append((kind, copy.deepcopy(job), False))
            j = dict(job, backend="mujoco-remote", identity=IDENT, lift_steps_m=[0.05])
            return J.run_plan(j, present=self.present, neck=None, scene=self.scene,
                              solve=FakeIK())
        return super().run_recovery_job(kind, job, **kw)


def tool_rig(svc, ex, tmp_path, monkeypatch):
    routes = PanelRoutes(lambda: None, Capabilities(), recipes=None, language=None,
                         recovery=svc)
    sim = FakeSim()
    monkeypatch.setattr(RN, "arm_from_state", lambda st: dict(st["arm"]))
    real = ex.run_recovery_job

    def run(kind, job, **kw):
        out = real(kind, job, **kw)
        if kind == "recovery_fly" and out.get("status") == "moved":
            sim.arm.update(R.PRESENT if out.get("final_posture") == "present" else R.REST)
        return out
    ex.run_recovery_job = run
    panel = FakePanel(routes)
    runner = RN.Runner(panel, sim, FakeSeeder(sim), scene_path=SCENE,
                       out_dir=str(tmp_path / "out"), sleep=lambda s: svc.wait_idle(0.5),
                       interval_s=0.0, mode="learning")

    class Short:
        task, plan, look, flight = 20.0, 60.0, 20.0, 20.0
    runner.t = Short
    return runner, panel, sim


class TestScenarioTool:
    def test_a_stuck_run_reaches_rest_by_the_override_and_is_rated(self, plans, tmp_path,
                                                                    monkeypatch):
        s, ex = make(plans, tmp_path)
        try:
            runner, panel, sim = tool_rig(s, ex, tmp_path, monkeypatch)
            rec = runner.run_joint_start("A2", 1)
            assert rec["mode"] == "learning" and rec["mode_set"]["mode"] == "learning"
            (att,) = rec["attempts"]
            assert att["override"] is True and att["state"] == "done"
            assert att["consequences"]["contacts"][0]["predicted"] is True
            assert att["failing_checks"] and att["predicted_contacts"]
            assert rec["recovered"] is True and rec["recovered_by"] == "override"
            assert rec["final_posture"] == "rest"
            assert rec["ratings"][0]["rating"] == "acceptable" and rec["ratings"][0]["http"] == 200
            assert rec["plans"][0]["learning"]["override_available"] is True
            posts = [(p, b.get("action")) for p, b in panel.posts if p == "/recovery/override"]
            assert posts == [("/recovery/override", "select"), ("/recovery/override", "confirm")]
            confirm = [b for p, b in panel.posts
                       if p == "/recovery/override" and b.get("action") == "confirm"][0]
            assert confirm["confirm_text"] == "move despite the consequence"
        finally:
            s.shutdown()

    def test_a_stopped_proposal_is_re_planned_without_its_kind_then_overridden(
            self, tmp_path, monkeypatch):
        free = dict(R.REST_OUT)
        free["r_shoulder_pitch"] += 25.0
        ex = LiveExecutor(free, "present")
        s = PRC.RecoveryService(
            executor=ex, link=FakeLink(1.0), scene_file=SCENE,
            task_lookup=lambda sid, tid: FakeTask,
            continue_task=lambda sid, tid: (True, "resumed"),
            artifact_dir=str(tmp_path / "art"), db_path=str(tmp_path / "rec.db"),
            recorder_config=lambda: _config())
        try:
            stop = {"status": "failed", "stop_reason": "contact",
                    "detail": "the forearm pressed harder",
                    "evidence": {"recovery": {"flight": {
                        "arrived": False, "stopped": True, "stop_reason": "contact",
                        "contacts": [{"leg": 0, "allowed": False, "contact": {
                            "body1": "r_forearm", "body2": "table_top", "samples": 2,
                            "deepest_m": 0.0004}}]}}}}
            moved = ex.fly_result
            flights = []

            def fly(kind, job, **kw):
                if kind == "recovery_fly":
                    flights.append(job)
                    return copy.deepcopy(stop if len(flights) == 1 else
                                         dict(moved, final_posture="present"))
                return LiveExecutor.run_recovery_job(ex, kind, job, **kw)
            ex.run_recovery_job = fly
            runner, panel, sim = tool_rig(s, ex, tmp_path, monkeypatch)
            runner.goal = "present"
            rec = runner.run_joint_start("A1", 1)
            assert len(flights) == 2
            assert "override" not in flights[0] and flights[1]["override"]
            assert rec["plans"][1]["learning"]["tried"][0]["kind"] == "joint"
            assert [r["rating"] for r in rec["ratings"]] == ["bad", "acceptable"]
            assert rec["recovered_by"] == "override"
        finally:
            s.shutdown()
