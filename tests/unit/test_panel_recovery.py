"""#213 stage B: the recovery service of the command panel and its routes.

N1  no failure -> the panel behaves as before (nothing is planned, flown or
    recorded without a request, and the existing routes are unchanged).
N2  every proposal set the panel serves passes `assert_normal_set`.
N3  nothing adaptive is served (the set is the stage A set).
N4  every entry point is refused off the simulator.

The executor and the sim link are fakes; nothing moves.  The one real planning
result is computed once with the host IK mirror.  Python 3.8 compatible.
"""

import base64
import copy
import json
import os
import sys
import threading
import time

import pytest

_HERE = os.path.dirname(__file__)
for _p in ("../../web", "../../src", "../../native_mujoco", "."):
    _abs = os.path.join(_HERE, _p)
    if _abs not in sys.path:
        sys.path.insert(0, _abs)

np = pytest.importorskip("numpy")

import panel_recovery as PRC  # noqa: E402
import panel_recovery_page as PAGE  # noqa: E402
from panel_routes import PanelRoutes  # noqa: E402
from panel_sim_link import SimSnapshot  # noqa: E402
from reachy_ai.experience.store import ExperienceStore  # noqa: E402
from reachy_ai.motion import rig_routes as R  # noqa: E402
from reachy_ai.scene.awareness import SceneModel  # noqa: E402
from reachy_ai.tasks.recovery import jobs as J  # noqa: E402
from reachy_ai.tasks.recovery import look as L  # noqa: E402
from reachy_ai.tasks.recovery import plan as PL  # noqa: E402
from reachy_ai.tasks.recovery import records as RC  # noqa: E402
from tasks import Capabilities  # noqa: E402

SCENE = os.path.join(_HERE, "../../scenes/FWDCenterLabSivaPool.yaml")
IDENT = {"model_sha256": "abc", "scene_sha256": "", "backend_name": "native_mujoco"}
JPEG = base64.b64encode(b"\xff\xd8\xff\xd9").decode()


class FakeIK:
    def __call__(self, xyz, **kw):
        return [R.PRESENT[n] for n in R.ARM7]


@pytest.fixture(scope="module")
def planned():
    """One real planning result (stage A planner, host IK), shared."""
    scene = SceneModel.from_yaml(SCENE)
    present = dict(R.REST_OUT)
    present["r_shoulder_pitch"] += 25.0
    job = {"backend": "mujoco-remote", "identity": IDENT, "needed_posture": "present",
           "trigger": {"code": "RecoveryNeeded", "text": "stuck"}, "live": {},
           "lift_steps_m": [0.05]}
    return J.run_plan(job, present=present, neck=None, scene=scene, solve=FakeIK())


class FakeExecutor:
    def __init__(self, planned, backend="mujoco-remote", tmp=None):
        self.planned = planned
        self.backend = backend
        self.calls = []
        self.in_job = False
        self.fly_result = {"status": "moved", "final_posture": "present",
                           "start_posture": "other", "flown": ["x"],
                           "evidence": {"recovery": {"flight": {
                               "arrived": True, "stopped": False, "stop_reason": None,
                               "legs_flown": 3, "legs_total": 3}}}}
        self.fly_delay = 0.0
        self.history = None
        self.epoch = 0

    def recovery_context(self):
        return {"backend": self.backend, "identity": dict(IDENT)}

    def motion_epoch(self):
        return self.epoch

    def available(self, proposal=None):
        return True, ""

    def commanded_history(self, plan_id):
        self.calls.append(("history", plan_id))
        return self.history

    def run_recovery_job(self, kind, job, on_phase=None, should_cancel=None,
                         deadline_s=0, flight=False):
        self.calls.append((kind, job, flight))
        self.in_job = True
        try:
            if self.fly_delay and kind == "recovery_fly":
                time.sleep(self.fly_delay)
            if kind == "recovery_plan":
                return copy.deepcopy(self.planned)
            if kind == "recovery_look":
                if "restore_zoom" in job:
                    return {"status": "looked", "look": {"restored": True}}
                return {"status": "looked", "look": {"previous_zoom": ["out", 0],
                                                      "settled": True}}
            return copy.deepcopy(self.fly_result)
        finally:
            self.in_job = False


class FakeLink:
    def __init__(self, seen=1.0):
        self.seen = seen
        self.captures = []

    def snapshot(self):
        return SimSnapshot(sim_step=5, scene_revision="rev1", received_at=time.monotonic(),
                           objects={"red_cube": (0.3, 0.1, 0.8)},
                           quats={"red_cube": (1.0, 0.0, 0.0, 0.0)})

    def capture_swept(self, points, depth_tol_m, timeout_s=5.0):
        self.captures.append(len(points))
        n = len(points)
        k = int(round(n * self.seen))
        seen = [1] * k + [0] * (n - k)
        return {"ok": True, "sim_step": 11 + len(self.captures), "sim_time_s": 0.02,
                "scene_revision": "rev1", "zoom_level": "out",
                "swept": {"seen": seen, "count": n, "occluders": {}},
                "cameras": {"left_camera": {"jpeg_b64": JPEG},
                            "right_camera": {"jpeg_b64": JPEG}},
                "input_source": "sim_truth", "error": ""}


class FakeTask:
    class P:
        task_type = "wave"
        summary = "wave"
        plan_id = "plan-1"
    proposal = P()
    detail = "RecoveryNeeded"
    execution_evidence = {"recovery_needed": True}


def make(planned, tmp_path, backend="mujoco-remote", seen=1.0, task=FakeTask,
         continue_ok=True, link=None, board_reader=None):
    ex = FakeExecutor(planned, backend)
    link = link or FakeLink(seen)
    cont = []
    svc = PRC.RecoveryService(
        executor=ex, link=link, scene_file=SCENE,
        task_lookup=lambda sid, tid: task if tid == "t1" else (_ for _ in ()).throw(
            PRC.RecoveryError("No such task.", 404, "no_task")),
        continue_task=lambda sid, tid: (cont.append((sid, tid)) or (continue_ok, "resumed")),
        artifact_dir=str(tmp_path / "art"), db_path=str(tmp_path / "rec.db"),
        recorder_config=lambda: _config(), board_reader=board_reader)
    svc._cont = cont
    return svc, ex, link


def _config():
    from reachy_ai.experience.models import EpisodeConfig, SimulatorIdentity
    return EpisodeConfig(
        simulator_identity=SimulatorIdentity(model_sha256="abc", backend_name="native_mujoco"),
        seed=0, render_mode="off", record_trace=False, contact_sampling="none",
        state_sampling="none")


def plan_now(svc, session="s1", **payload):
    payload.setdefault("task_id", "t1")
    code, body = svc.plan(session, payload)
    assert code == 202
    svc.wait_idle(60.0)
    return body["recovery_id"]


@pytest.fixture
def svc3(planned, tmp_path):
    svc, ex, link = make(planned, tmp_path)
    yield svc, ex, link
    svc.shutdown()


# -- N1: a panel that was not asked does nothing -------------------------------------------

class TestN1:
    def test_nothing_is_planned_flown_or_recorded_until_asked(self, svc3, tmp_path):
        svc, ex, _link = svc3
        doc = svc.get("s1")
        assert doc["recoveries"] == [] and ex.calls == []
        assert not os.path.exists(str(tmp_path / "rec.db"))

    def test_the_existing_routes_are_untouched_when_no_service_is_installed(self):
        routes = PanelRoutes(lambda: None, Capabilities(), recipes=None, language=None)
        assert routes.recovery is None
        assert routes.handle_get("/recovery", "s")[0] == 404
        assert routes.handle_get("/capabilities", "s")[0] == 200
        assert routes.handle_post("/recovery/plan", "s", {})[0] == 404


# -- the plan --------------------------------------------------------------------------------

class TestPlan:
    def test_a_plan_is_asked_for_then_polled_and_carries_the_set(self, svc3):
        svc, ex, _l = svc3
        rid = plan_now(svc)
        card = svc.get_one("s1", rid)
        assert card["state"] == "ready" and card["goal"] == "present"   # wave -> PRESENT
        assert card["mode"] == "normal" and card["override_available"] is False
        assert card["proposals"] and card["plan_seconds"] is not None
        kinds = [c[0] for c in ex.calls]
        assert kinds[0] == "history" and kinds[1] == "recovery_plan"
        job = ex.calls[1][1]
        assert job["needed_posture"] == "present"
        assert job["live"] == {"red_cube": [0.3, 0.1, 0.8]}
        assert job["trigger"]["code"] == "RecoveryNeeded"

    def test_the_goal_comes_from_the_failed_instruction_or_the_request(self, planned, tmp_path):
        class Rest(FakeTask):
            class P:
                task_type = "rest_forearm"
                summary = "rest"
                plan_id = "p2"
            proposal = P()
        svc, ex, _l = make(planned, tmp_path, task=Rest)
        try:
            rid = plan_now(svc)
            assert svc.get_one("s1", rid)["goal"] == "rest"
            rid2 = plan_now(svc, needed_posture="present")
            assert svc.get_one("s1", rid2)["goal"] == "present"
            rid3 = plan_now(svc, needed_posture=None)
            assert svc.get_one("s1", rid3)["goal"] is None
        finally:
            svc.shutdown()

    def test_the_commanded_history_of_the_failed_plan_is_handed_to_the_planner(self, svc3):
        svc, ex, _l = svc3
        ex.history = {"joints": [[0.0] * 7, [1.0] * 7], "last_checked_index": 0}
        plan_now(svc)
        job = [c for c in ex.calls if c[0] == "recovery_plan"][0][1]
        assert job["history"] == ex.history

    def test_a_bad_request_is_refused(self, svc3):
        svc, _e, _l = svc3
        with pytest.raises(PRC.RecoveryError) as e:
            svc.plan("s1", {"task_id": "t1", "needed_posture": "sideways"})
        assert e.value.status == 400
        with pytest.raises(PRC.RecoveryError) as e:
            svc.plan("s1", {"task_id": "nope"})
        assert e.value.status == 404

    def test_n2_every_set_served_passes_assert_normal_set(self, svc3):
        svc, _e, _l = svc3
        rid = plan_now(svc)
        card = svc.get_one("s1", rid)
        PL.assert_normal_set({
            "mode": card["mode"], "override_available": card["override_available"],
            "override_reason": card["override_reason"], "start": card["start"],
            "proposals": [{k: v for k, v in p.items()
                           if k not in ("look_state", "look_decision",
                                        "confirm_enabled", "confirmed")}
                          for p in card["proposals"]],
            "refused": card["refused"], "refusal": card["refusal"],
            "trigger": card["trigger"], "input_source": "sim_truth",
            "values_in_force": {}})
        text = json.dumps(card)
        for key in ('"rating"', '"learned_edge', '"promoted', '"stored_strategy'):
            assert key not in text

    def test_n2_a_set_that_is_not_normal_is_never_served(self, planned, tmp_path):
        bad = copy.deepcopy(planned)
        bad["recovery"]["proposal_set"]["override_available"] = True
        svc, _e, _l = make(bad, tmp_path)
        try:
            rid = plan_now(svc)
            card = svc.get_one("s1", rid)
            assert card["state"] == "failed" and card["proposals"] == []
            assert "normal-mode" in card["detail"]
        finally:
            svc.shutdown()

    def test_n2_the_check_is_what_refuses_it(self, planned, tmp_path, monkeypatch):
        calls = []
        real = PL.assert_normal_set
        monkeypatch.setattr(PL, "assert_normal_set", lambda s: (calls.append(1), real(s))[1])
        svc, _e, _l = make(planned, tmp_path)
        try:
            plan_now(svc)
            assert calls
        finally:
            svc.shutdown()

    def test_an_empty_set_is_a_refusal_with_its_reason_and_flies_nothing(self, planned, tmp_path):
        empty = copy.deepcopy(planned)
        empty["recovery"]["proposal_set"]["proposals"] = []
        empty["recovery"]["proposal_set"]["refusal"] = "no recovery passed its checks"
        svc, ex, _l = make(empty, tmp_path)
        try:
            rid = plan_now(svc)
            card = svc.get_one("s1", rid)
            assert card["state"] == "refused" and card["refusal"]
            with pytest.raises(PRC.RecoveryError):
                svc.confirm("s1", rid, "anything")
            assert not [c for c in ex.calls if c[0] == "recovery_fly"]
        finally:
            svc.shutdown()

    def test_a_planning_failure_is_reported_not_raised(self, planned, tmp_path):
        svc, ex, _l = make({"status": "failed", "detail": "the IK service is down"}, tmp_path)
        try:
            rid = plan_now(svc)
            card = svc.get_one("s1", rid)
            assert card["state"] == "failed" and "IK service" in card["detail"]
        finally:
            svc.shutdown()


# -- the look and the confirm -------------------------------------------------------------------

class TestLookAndConfirm:
    def first(self, card):
        return card["proposals"][0]["id"]

    def test_the_first_proposal_is_looked_at_before_it_can_be_confirmed(self, svc3):
        svc, ex, link = svc3
        rid = plan_now(svc)
        card = svc.get_one("s1", rid)
        p = card["proposals"][0]
        assert p["look_decision"]["action"] == "proceed" and p["confirm_enabled"]
        assert link.captures and card["looks"][p["id"]]["input_source"] == "sim_truth"
        # the zoom went OUT for the look and was put back
        looks = [c for c in ex.calls if c[0] == "recovery_look"]
        assert any("neck" in c[1] for c in looks)
        assert any(c[1].get("restore_zoom") for c in looks)
        assert any(os.path.exists(a["path"]) for a in
                   svc._items[rid].looks[p["id"]]["artifacts"])

    def test_a_proposal_that_has_not_been_looked_at_cannot_be_confirmed(self, svc3):
        svc, ex, _l = svc3
        rid = plan_now(svc)
        card = svc.get_one("s1", rid)
        if len(card["proposals"]) < 2:
            pytest.fail("the planned fixture must offer more than one proposal")
        second = card["proposals"][1]
        assert second["look_state"] == "not taken" and not second["confirm_enabled"]
        with pytest.raises(PRC.RecoveryError) as e:
            svc.confirm("s1", rid, second["id"])
        assert e.value.code == "not_seen"
        assert not [c for c in ex.calls if c[0] == "recovery_fly"]

    def test_unseen_is_not_free_a_look_that_does_not_cover_refuses(self, planned, tmp_path):
        svc, ex, _l = make(planned, tmp_path, seen=0.5)
        try:
            rid = plan_now(svc)
            p = svc.get_one("s1", rid)["proposals"][0]
            assert p["look_decision"]["action"] == "refuse"
            assert p["look_decision"]["coverage_fraction"] < 1.0
            assert not p["confirm_enabled"]
            with pytest.raises(PRC.RecoveryError) as e:
                svc.confirm("s1", rid, p["id"])
            assert e.value.code == "not_seen"
            assert not [c for c in ex.calls if c[0] == "recovery_fly"]
        finally:
            svc.shutdown()

    def test_each_proposal_needs_its_own_confirm(self, svc3):
        svc, ex, _l = svc3
        rid = plan_now(svc)
        ids = [p["id"] for p in svc.get_one("s1", rid)["proposals"]]
        a, b = ids[0], ids[1]
        svc.look("s1", rid, b)
        svc.wait_idle(60.0)
        ex.fly_result = dict(ex.fly_result, status="failed", detail="stopped",
                             evidence={"recovery": {"flight": {
                                 "arrived": False, "stopped": True, "stop_reason": "contact"}}})
        code, _ = svc.confirm("s1", rid, a)
        assert code == 202
        svc.wait_idle(60.0)
        card = svc.get_one("s1", rid)
        assert card["state"] == "stopped"
        flown = [c for c in ex.calls if c[0] == "recovery_fly"]
        assert len(flown) == 1 and flown[0][1]["candidate"]["id"] == a
        # a's confirm is spent; b needs its own, and has not had it
        pa = [p for p in card["proposals"] if p["id"] == a][0]
        pb = [p for p in card["proposals"] if p["id"] == b][0]
        assert pa["confirmed"] and not pa["confirm_enabled"]
        assert not pb["confirmed"] and pb["confirm_enabled"]
        with pytest.raises(PRC.RecoveryError) as e:
            svc.confirm("s1", rid, a)
        assert e.value.code == "already_confirmed"
        svc.confirm("s1", rid, b)
        svc.wait_idle(60.0)
        flown = [c for c in ex.calls if c[0] == "recovery_fly"]
        assert [c[1]["candidate"]["id"] for c in flown] == [a, b]

    def test_a_confirm_while_flying_is_refused(self, svc3):
        svc, ex, _l = svc3
        rid = plan_now(svc)
        ex.fly_delay = 0.5
        p = svc.get_one("s1", rid)["proposals"][0]["id"]
        svc.confirm("s1", rid, p)
        time.sleep(0.1)
        with pytest.raises(PRC.RecoveryError) as e:
            svc.confirm("s1", rid, p)
        assert e.value.status == 409
        svc.wait_idle(60.0)

    def test_the_flight_is_a_lease_holding_job_with_the_proposals_own_path(self, svc3):
        svc, ex, _l = svc3
        rid = plan_now(svc)
        p = svc.get_one("s1", rid)["proposals"][0]
        svc.confirm("s1", rid, p["id"])
        svc.wait_idle(60.0)
        kind, job, flight = [c for c in ex.calls if c[0] == "recovery_fly"][0]
        assert flight is True
        assert job["candidate"] == svc._items[rid].wires[p["id"]]
        assert job["then"] == list(p["then"])
        assert job["live"] == {"red_cube": [0.3, 0.1, 0.8]}

    def test_another_session_cannot_see_look_or_confirm_it(self, svc3):
        svc, _e, _l = svc3
        rid = plan_now(svc)
        p = svc.get_one("s1", rid)["proposals"][0]["id"]
        assert svc.get("s2")["recoveries"] == []
        for call in (lambda: svc.get_one("s2", rid), lambda: svc.look("s2", rid, p),
                     lambda: svc.confirm("s2", rid, p), lambda: svc.cancel("s2", rid)):
            with pytest.raises(PRC.RecoveryError) as e:
                call()
            assert e.value.status == 404

    def test_an_unknown_proposal_is_404(self, svc3):
        svc, _e, _l = svc3
        rid = plan_now(svc)
        with pytest.raises(PRC.RecoveryError) as e:
            svc.confirm("s1", rid, "retreat:nonsense")
        assert e.value.status == 404


# -- after the flight --------------------------------------------------------------------------------

class TestAfterTheFlight:
    def records(self, tmp_path):
        with ExperienceStore.open(str(tmp_path / "rec.db")) as store:
            return store.list_trials(RC.RECOVERY_STUDY_ID)

    def fly(self, svc, rid, pid=None):
        pid = pid or svc.get_one("s1", rid)["proposals"][0]["id"]
        svc.confirm("s1", rid, pid)
        svc.wait_idle(60.0)
        return pid

    def test_an_arrival_is_recorded_unrated_in_normal_mode_after_the_lease(self, planned, tmp_path):
        svc, ex, _l = make(planned, tmp_path)
        seen = []
        real = svc._write_record

        def spy(rec, entry, flight):
            seen.append(ex.in_job)
            return real(rec, entry, flight)
        svc._write_record = spy
        try:
            rid = plan_now(svc)
            self.fly(svc, rid)
            assert seen == [False]                  # written after the job returned
            (row,) = self.records(tmp_path)
            meta = json.loads(row["optimizer_metadata_json"])
            assert meta["mode"] == "normal" and meta["rating"] is None
            assert meta["live_interactive"] is True and meta["override"] is False
            assert row["promotion_state"] == "unpromoted" and row["success"] == 1
            card = svc.get_one("s1", rid)
            assert card["state"] == "done" and card["records"]
        finally:
            svc.shutdown()

    def test_a_stop_is_recorded_as_failed_and_leaves_the_card_stopped(self, planned, tmp_path):
        svc, ex, _l = make(planned, tmp_path)
        ex.fly_result = {"status": "failed", "detail": "a contact the rules do not allow",
                         "final_posture": None,
                         "evidence": {"recovery": {"flight": {
                             "arrived": False, "stopped": True, "stop_reason": "contact"}}}}
        try:
            rid = plan_now(svc)
            self.fly(svc, rid)
            card = svc.get_one("s1", rid)
            assert card["state"] == "stopped" and "contact" in card["detail"]
            assert card["flights"][0]["stop_reason"] == "contact"
            (row,) = self.records(tmp_path)
            assert row["success"] == 0
            # nothing replans by itself
            assert len([c for c in ex.calls if c[0] == "recovery_plan"]) == 1
        finally:
            svc.shutdown()

    def test_a_record_that_cannot_be_written_never_fails_the_recovery(self, planned, tmp_path):
        svc, ex, _l = make(planned, tmp_path)
        svc._db_path = str(tmp_path / "no" / "such" / "dir" / "\0bad.db")
        try:
            rid = plan_now(svc)
            self.fly(svc, rid)
            assert svc.get_one("s1", rid)["state"] == "done"
        finally:
            svc.shutdown()

    def test_goal_present_continues_a_wave_from_present(self, svc3):
        svc, ex, _l = svc3
        rid = plan_now(svc)                      # goal present, a wave
        self.fly(svc, rid)
        assert svc._cont == [("s1", "t1")]
        assert svc.get_one("s1", rid)["flights"][0]["continued"]["continued"] is True

    def test_goal_present_does_not_resume_a_lift_blind(self, planned, tmp_path):
        class Lift(FakeTask):
            class P:
                task_type = "lift_object"
                summary = "lift"
                plan_id = "p3"
            proposal = P()
        svc, ex, _l = make(planned, tmp_path, task=Lift)
        try:
            rid = plan_now(svc)
            self.fly(svc, rid)
            assert svc._cont == []
            assert svc.get_one("s1", rid)["flights"][0]["continued"]["continued"] is False
        finally:
            svc.shutdown()

    def test_goal_rest_ends_at_rest_and_continues_nothing(self, planned, tmp_path):
        svc, ex, _l = make(planned, tmp_path)
        ex.fly_result = dict(ex.fly_result, final_posture="rest")
        try:
            rid = plan_now(svc, needed_posture="rest")
            self.fly(svc, rid)
            assert svc._cont == []
            assert svc.get_one("s1", rid)["state"] == "done"
        finally:
            svc.shutdown()

    def test_a_stop_does_not_continue_the_instruction(self, planned, tmp_path):
        svc, ex, _l = make(planned, tmp_path)
        ex.fly_result = {"status": "failed", "detail": "stopped", "evidence": {}}
        try:
            rid = plan_now(svc)
            self.fly(svc, rid)
            assert svc._cont == []
        finally:
            svc.shutdown()

    def test_plan_again_from_where_the_arm_is_links_the_previous_recovery(self, planned, tmp_path):
        svc, ex, _l = make(planned, tmp_path)
        ex.fly_result = {"status": "failed", "detail": "stopped", "evidence": {}}
        try:
            rid = plan_now(svc)
            self.fly(svc, rid)
            rid2 = plan_now(svc, previous_recovery_id=rid)
            assert svc.get_one("s1", rid2)["previous_recovery_id"] == rid
        finally:
            svc.shutdown()


# -- no override, ever -----------------------------------------------------------------------------------

class TestOverride:
    @pytest.mark.parametrize("payload", [{}, {"recovery_id": "x"}, {"mode": "learning"},
                                         {"override": True, "proposal_id": "override"},
                                         {"confirm": True}])
    def test_the_override_always_refuses_with_its_reason(self, svc3, payload):
        svc, ex, _l = svc3
        code, body = svc.override("s1", payload)
        assert code == 409 and body["error"] == PL.OVERRIDE_REASON
        assert body["code"] == "override_unavailable" and body["override_available"] is False
        assert ex.calls == []

    def test_the_route_refuses_it_too_and_no_proposal_is_an_override(self, svc3, planned):
        svc, ex, _l = svc3
        routes = PanelRoutes(lambda: None, Capabilities(), recipes=None, language=None,
                             recovery=svc)
        code, body = routes.handle_post("/recovery/override", "s1", {"x": 1})
        assert code == 409 and body["error"] == PL.OVERRIDE_REASON
        rid = plan_now(svc)
        card = svc.get_one("s1", rid)
        assert all(p["strategy"] != "override" and p["id"] != "override"
                   for p in card["proposals"])

    def test_the_override_and_rating_controls_are_drawn_only_for_a_learning_card(self):
        # #214a: a normal-mode card has no override control and no rating prompt;
        # the controls exist, and are drawn only when the card's mode is learning.
        s = PAGE.SCRIPT
        assert "override" not in PAGE.HTML.lower()
        assert s.count("appendChild(renderOverride(rec))") == 1
        assert "if (rec.mode === 'learning' && rec.override) { box.appendChild(renderOverride(rec)); }" in s
        assert "if (rec.mode === 'learning') {\n        (rec.rating_needed || []).forEach" in s
        start = s.index("function renderOverride(rec)")
        end = s.index("function renderRating(rec, tid)")
        assert s.count("/recovery/override") == s[start:end].count("/recovery/override") == 2
        assert s.count("/recovery/rate") == 1 and s.index("/recovery/rate") > end
        assert "There is no override in normal mode: " in s


# -- N4 --------------------------------------------------------------------------------------------------

class TestN4:
    @pytest.mark.parametrize("backend", ["kinematic", "fixture", "physical", "", None])
    def test_every_entry_point_is_refused_off_the_simulator(self, planned, tmp_path, backend):
        svc, ex, _l = make(planned, tmp_path, backend=backend)
        try:
            for call in (lambda: svc.plan("s1", {"task_id": "t1"}),
                         lambda: svc.look("s1", "r", "p"),
                         lambda: svc.confirm("s1", "r", "p")):
                with pytest.raises(PRC.RecoveryError) as e:
                    call()
                assert e.value.status == 409 and e.value.code == "not_simulator"
            doc = svc.get("s1")
            assert doc["available"] is False and doc["why"]
            assert [c for c in ex.calls if c[0] in ("recovery_plan", "recovery_look",
                                                    "recovery_fly")] == []
        finally:
            svc.shutdown()

    def test_the_physical_motion_flag_is_refused(self, svc3, monkeypatch):
        monkeypatch.setenv("REACHY_ENABLE_MOTION", "true")
        svc, ex, _l = svc3
        with pytest.raises(PRC.RecoveryError) as e:
            svc.plan("s1", {"task_id": "t1"})
        assert e.value.code == "not_simulator"


# -- routes -----------------------------------------------------------------------------------------------

class TestRoutes:
    def routes(self, svc):
        return PanelRoutes(lambda: None, Capabilities(), recipes=None, language=None,
                           recovery=svc)

    def test_get_post_round_trip(self, svc3):
        svc, ex, _l = svc3
        r = self.routes(svc)
        code, body = r.handle_post("/recovery/plan", "s1", {"task_id": "t1"})
        assert code == 202 and body["state"] in ("planning", "looking", "ready")
        svc.wait_idle(60.0)
        code, doc = r.handle_get("/recovery", "s1")
        assert code == 200 and doc["mode"] == "normal" and len(doc["recoveries"]) == 1
        rid = doc["recoveries"][0]["recovery_id"]
        code, one = r.handle_get("/recovery/" + rid, "s1")
        assert code == 200 and one["recovery_id"] == rid
        pid = one["proposals"][0]["id"]
        code, body = r.handle_post("/recovery/confirm", "s1",
                                   {"recovery_id": rid, "proposal_id": pid})
        assert code == 202
        svc.wait_idle(60.0)
        assert r.handle_get("/recovery/" + rid, "s1")[1]["state"] == "done"

    def test_errors_carry_their_status_and_code(self, svc3):
        svc, _e, _l = svc3
        r = self.routes(svc)
        assert r.handle_get("/recovery/nope", "s1")[0] == 404
        code, body = r.handle_post("/recovery/confirm", "s1", {})
        assert code == 400 and body["code"] == "bad_body"
        code, body = r.handle_post("/recovery/plan", "s1", {"needed_posture": "up"})
        assert code == 400
        code, body = r.handle_post("/recovery/confirm", "s2", {"recovery_id": "x",
                                                               "proposal_id": "y"})
        assert code == 404

    def test_shutdown_stops_the_service(self, planned, tmp_path):
        svc, _e, _l = make(planned, tmp_path)
        r = self.routes(svc)
        r.shutdown()
        with pytest.raises(PRC.RecoveryError):
            svc.plan("s1", {"task_id": "t1"})


# -- bounds and threads ------------------------------------------------------------------------------------

class TestBounds:
    def test_a_session_keeps_a_bounded_number_of_recoveries(self, svc3):
        svc, _e, _l = svc3
        ids = [plan_now(svc) for _ in range(PRC.PER_SESSION + 3)]
        kept = [c["recovery_id"] for c in svc.get("s1")["recoveries"]]
        assert len(kept) == PRC.PER_SESSION and ids[-1] in kept and ids[0] not in kept

    def test_a_third_concurrent_step_is_refused_busy(self, planned, tmp_path):
        svc, ex, _l = make(planned, tmp_path)
        gate = threading.Event()
        real = ex.run_recovery_job

        def slow(kind, job, **kw):
            if kind == "recovery_plan":
                gate.wait(5.0)
            return real(kind, job, **kw)
        ex.run_recovery_job = slow
        try:
            svc.plan("s1", {"task_id": "t1"})
            svc.plan("s1", {"task_id": "t1"})
            with pytest.raises(PRC.RecoveryError) as e:
                svc.plan("s1", {"task_id": "t1"})
            assert e.value.code == "busy"
        finally:
            gate.set()
            svc.shutdown()

    def test_shutdown_joins_the_worker_thread(self, planned, tmp_path):
        svc, _e, _l = make(planned, tmp_path)
        plan_now(svc)
        svc.shutdown()
        assert not [t for t in threading.enumerate() if t.name.startswith("recovery")
                    and t.is_alive()]


class TestLookRefusals:
    def test_points_no_pose_frames_refuse_without_moving_the_neck(self, planned, tmp_path):
        bad = copy.deepcopy(planned)
        for plan in bad["recovery"]["look_points"].values():
            plan["unframeable"] = 3
        svc, ex, link = make(bad, tmp_path)
        try:
            rid = plan_now(svc)
            p = svc.get_one("s1", rid)["proposals"][0]
            assert p["look_decision"]["action"] == "refuse" and not p["confirm_enabled"]
            assert link.captures == []
            assert not [c for c in ex.calls if c[0] == "recovery_look" and "neck" in c[1]]
        finally:
            svc.shutdown()

    def test_a_failed_capture_refuses_and_the_zoom_is_still_put_back(self, planned, tmp_path):
        svc, ex, link = make(planned, tmp_path)
        link.capture_swept = lambda *a, **k: {"ok": False, "error": "the simulator is busy"}
        try:
            rid = plan_now(svc)
            p = svc.get_one("s1", rid)["proposals"][0]
            assert p["look_decision"]["action"] == "refuse"
            assert "busy" in p["look_decision"]["reason"]
            assert any(c[1].get("restore_zoom") for c in ex.calls if c[0] == "recovery_look")
        finally:
            svc.shutdown()

    def test_a_neck_that_will_not_move_refuses(self, planned, tmp_path):
        svc, ex, link = make(planned, tmp_path)
        real = ex.run_recovery_job

        def run(kind, job, **kw):
            if kind == "recovery_look" and "neck" in job:
                return {"status": "failed", "detail": "the neck did not settle"}
            return real(kind, job, **kw)
        ex.run_recovery_job = run
        try:
            rid = plan_now(svc)
            p = svc.get_one("s1", rid)["proposals"][0]
            assert p["look_decision"]["action"] == "refuse" and link.captures == []
        finally:
            svc.shutdown()


class TestPage:
    def test_the_served_page_carries_the_card_once_and_before_the_scripts(self):
        import camera_server as CS
        html = CS._INDEX_HTML.decode()
        assert html.count('id="recovery"') == 1 and html.count("RECOVER THE ARM") == 1
        assert html.index('id="recovery"') < html.index("var scene = null")
        assert html.count("</body>") == 1 and html.rstrip().endswith("</html>")

    def test_server_text_is_never_put_in_as_markup(self):
        assert "innerHTML" not in PAGE.SCRIPT and "insertAdjacentHTML" not in PAGE.SCRIPT
        assert "textContent" in PAGE.SCRIPT

    def test_each_proposal_has_its_own_confirm_button_and_the_refused_list_is_shown(self):
        s = PAGE.SCRIPT
        assert "Confirm and fly this proposal" in s and "/recovery/confirm" in s
        assert "p.confirm_enabled" in s and "refused (" in s and "look_decision" in s

    def test_the_script_is_valid_javascript(self, tmp_path):
        import re
        import shutil
        import subprocess
        node = shutil.which("node")
        if node is None:
            pytest.skip("node is not installed here, so the card's script was not syntax-checked")
        path = tmp_path / "card.js"
        path.write_text(re.sub(r"</?script>", "", PAGE.SCRIPT))
        r = subprocess.run([node, "--check", str(path)], capture_output=True, text=True)
        assert r.returncode == 0, r.stderr


class TestLookGrades:
    def test_every_pose_keeps_its_per_point_grades_with_their_sim_step_for_the_record(self, svc3):
        svc, _e, link = svc3
        rid = plan_now(svc)
        pid = svc.get_one("s1", rid)["proposals"][0]["id"]
        pose = svc._items[rid].looks[pid]["poses"][0]
        grades = pose["grades"]
        assert grades["sim_step"] == pose["sim_step"] and grades["count"] == pose["points"]
        assert len(grades["seen"]) == grades["count"] and set(grades["seen"]) <= {0, 1}
        # the page is not sent the arrays; the record is
        card = svc.get_one("s1", rid)
        assert all("grades" not in p for p in card["looks"][pid]["poses"])
        assert "sim_step" in json.dumps(card["looks"][pid]["images"])


# -- the robot-shadow exemption through the service (owner decision 2026-11-30) ------------------

from reachy_ai.tasks.recovery import board_bound as BB  # noqa: E402


_CELLS_CACHE = {}


def _board_cells(occupants=None):
    if not _CELLS_CACHE:
        from placement import cells_from_scene
        from scene_io import load_scene
        for name, c in cells_from_scene(load_scene(SCENE)).items():
            _CELLS_CACHE[name] = {"x": c.x, "y": c.y, "half_extent": c.half_extent,
                                  "top_z": c.top_z}
    return {name: dict(c, occupant=(occupants or {}).get(name))
            for name, c in _CELLS_CACHE.items()}


class ShadowLink(FakeLink):
    """A swept grade that names the hiding body: ``unseen(points)`` picks the indices
    left unseen, ``hider`` is their class (robot, part, board, or None for out of
    frame).  The server's capability version-2 arrays."""

    CLASSES = {"robot": "torso", "part": "red_cube", "board": "table_top"}

    def __init__(self, unseen, hider="robot", with_hider=True):
        FakeLink.__init__(self, 1.0)
        self.unseen, self.hider, self.with_hider = unseen, hider, with_hider
        self.requests = []

    def capture_swept(self, points, depth_tol_m, timeout_s=5.0):
        self.captures.append(len(points))
        self.requests.append(points)
        n = len(points)
        bad = set(self.unseen(points))
        seen = [0 if i in bad else 1 for i in range(n)]
        sw = {"seen": seen, "count": n, "occluders": {}}
        if self.with_hider:
            names = sorted(set(self.CLASSES.values()))
            idx = {nm: k for k, nm in enumerate(names)}
            h = self.CLASSES.get(self.hider)
            hl = [idx[h] if (i in bad and h) else -1 for i in range(n)]
            sw.update(hider_left=hl, hider_right=list(hl), hider_names=names,
                      hider_classes=[{"torso": "robot", "red_cube": "part",
                                      "table_top": "board"}[nm] for nm in names])
        return {"ok": True, "sim_step": 20 + len(self.captures), "sim_time_s": 0.02,
                "scene_revision": "rev1", "zoom_level": "out", "swept": sw,
                "cameras": {"left_camera": {"jpeg_b64": JPEG}, "right_camera": {"jpeg_b64": JPEG}},
                "input_source": "sim_truth", "error": ""}


def first_n(k):
    """The first ``k`` points of each capture are the unseen ones."""
    return lambda points: range(min(k, len(points)))


_BOARD_READ = {}


def above_board(points, cells=None):
    """Indices of the points above the board's cells (a read's geometry)."""
    if "rd" not in _BOARD_READ:
        _BOARD_READ["rd"] = BB.board_read_from_cells(cells or _board_cells(), read_id="x",
                                                      live=True)
    per, _off = BB.cells_for_points(np.array([p["xyz"] for p in points], float),
                                    _BOARD_READ["rd"])
    return [i for i, c in enumerate(per) if c]


def reader(epoch_of=None, occupants=None, live=True, unreported=0, taken_epoch=None):
    def read(epoch, now):
        return BB.board_read_from_cells(
            _board_cells(occupants), read_id="rd-%d" % int(now), live=live, sim_step=77,
            scene_revision="rev1",
            motion_epoch=epoch if taken_epoch is None else taken_epoch, taken_at=now,
            unreported_objects=unreported)
    return read


def look_of(svc, rid, pid=None):
    card = svc.get_one("s1", rid)
    pid = pid or card["proposals"][0]["id"]
    return card, [p for p in card["proposals"] if p["id"] == pid][0]


class TestRobotShadow:
    def test_an_all_seen_look_needs_no_exemption_and_no_board_read(self, planned, tmp_path):
        svc, ex, _l = make(planned, tmp_path, link=ShadowLink(lambda pts: []),
                           board_reader=lambda e, n: pytest.fail("no read is needed"))
        try:
            rid = plan_now(svc)
            _c, p = look_of(svc, rid)
            assert p["look_decision"]["action"] == "proceed" and p["look_decision"]["exempt"] == 0
            assert p["confirm_enabled"] and not p["exemption"]
        finally:
            svc.shutdown()

    def test_a_small_robot_shadow_proceeds_and_the_card_shows_the_exempt_count(self, planned, tmp_path):
        svc, ex, _l = make(planned, tmp_path, link=ShadowLink(first_n(1)),
                           board_reader=reader())
        try:
            rid = plan_now(svc)
            card, p = look_of(svc, rid)
            total = card["looks"][p["id"]]["total"]
            assert total > 50
            d = p["look_decision"]
            assert d["action"] == "proceed" and d["exempt"] >= 1 and d["refused_by"] == ""
            ex_ = p["exemption"]
            assert ex_["exempt"] == d["exempt"] and ex_["total"] == total
            assert ex_["fraction"] == pytest.approx(d["exempt"] / float(total), abs=1e-4)
            assert ex_["bound_a"] == {"max_fraction": 0.02, "ok": True}
            assert ex_["nearest_body"] == "torso" and ex_["hiding_bodies"]["torso"] == d["exempt"]
            assert ex_["denominator"].startswith("sampled swept points")
            assert ex_["blocked_by_environment"] == 0 and ex_["out_of_frame"] == 0
            assert "bbox_m" in ex_ and "_xyz" not in ex_ and "_xyz" not in json.dumps(card)
            assert p["confirm_enabled"]
        finally:
            svc.shutdown()

    def test_too_large_a_shadow_refuses_by_bound_a_and_nothing_flies(self, planned, tmp_path):
        svc, ex, _l = make(planned, tmp_path,
                           link=ShadowLink(lambda pts: range(int(len(pts) * 0.5))),
                           board_reader=reader())
        try:
            rid = plan_now(svc)
            _c, p = look_of(svc, rid)
            assert p["look_decision"]["action"] == "refuse"
            assert p["look_decision"]["refused_by"] == "bound_a" and not p["confirm_enabled"]
            assert p["exemption"]["refused_by"] == "bound_a" and not p["exemption"]["bound_a"]["ok"]
            with pytest.raises(PRC.RecoveryError) as e:
                svc.confirm("s1", rid, p["id"])
            assert e.value.code == "not_seen"
        finally:
            svc.shutdown()

    def test_the_bound_is_the_constant_not_a_number_in_the_service(self, planned, tmp_path, monkeypatch):
        from reachy_ai.tasks import recovery_defaults as D
        monkeypatch.setattr(D, "LOOK_ROBOT_SHADOW_MAX_FRACTION", 0.0)
        svc, ex, _l = make(planned, tmp_path, link=ShadowLink(first_n(1)), board_reader=reader())
        try:
            rid = plan_now(svc)
            _c, p = look_of(svc, rid)
            assert p["look_decision"]["refused_by"] == "bound_a"
        finally:
            svc.shutdown()

    @pytest.mark.parametrize("hider", ["board", "part", None])
    def test_a_point_hidden_by_the_environment_or_out_of_frame_still_refuses(
            self, planned, tmp_path, hider):
        svc, ex, _l = make(planned, tmp_path, link=ShadowLink(first_n(1), hider=hider),
                           board_reader=reader())
        try:
            rid = plan_now(svc)
            _c, p = look_of(svc, rid)
            d = p["look_decision"]
            assert d["action"] == "refuse" and d["refused_by"] == "coverage"
            assert d["blocked_by_environment"] + d["out_of_frame"] >= 1 and d["exempt"] == 0
            assert not p["confirm_enabled"]
        finally:
            svc.shutdown()

    def test_an_old_server_that_names_no_hider_refuses_as_before(self, planned, tmp_path):
        svc, ex, _l = make(planned, tmp_path, link=ShadowLink(first_n(1), with_hider=False),
                           board_reader=reader())
        try:
            rid = plan_now(svc)
            _c, p = look_of(svc, rid)
            assert p["look_decision"]["action"] == "refuse" and p["look_decision"]["exempt"] == 0
        finally:
            svc.shutdown()

    def test_every_pose_grades_every_framed_point_and_chunks_past_the_capture_limit(
            self, planned, tmp_path):
        link = ShadowLink(lambda pts: [])
        svc, ex, _l = make(planned, tmp_path, link=link)
        try:
            plan_now(svc)
            assert link.captures and max(link.captures) <= PRC.CHUNK_POINTS
            assert any(c == PRC.CHUNK_POINTS for c in link.captures) or sum(link.captures) > 0
        finally:
            svc.shutdown()


def board_first(planned):
    """``planned`` with a proposal that has swept points above the board's cells
    first, so the panel's first look is of it.  The look grades only the points
    inside the workspace (owner decision 2026-11-30), and the top-ranked retreat of
    this start sweeps none of them above the board, so bound (b) has nothing to
    check there; the proposal that sweeps over the board is the one these tests need."""
    out = copy.deepcopy(planned)
    pts = out["recovery"]["look_points"]
    over = [pid for pid, plan in pts.items()
            if any(above_board(pose["points"]) for pose in plan["poses"])]
    assert over, "the fixture needs a proposal with swept points above the board"
    proposals = out["recovery"]["proposal_set"]["proposals"]
    proposals.sort(key=lambda p: (p["id"] != over[0]))
    return out


class TestSceneNameInTheJobs:
    """Live A1 seed 2 (2026-11-30): the plan and fly jobs carried the simulator's scene
    REVISION in the ``scene`` field, which `jobs._follow_on_lower_to_rest` hands to
    `rig_routes.check_route` as the scene NAME, so LOWER_TO_REST was refused as "not
    flown in initial".  ``scene`` is the scene's name, as the task path sends it;
    the revision travels as ``scene_revision``.  The fixture's revision is "rev1", so
    a revision cannot pass for the name."""

    NAME = "FWDCenterLabSivaPool"

    def jobs_of(self, ex, kind):
        return [c[1] for c in ex.calls if c[0] == kind]

    def test_the_plan_job_carries_the_scene_name_and_the_revision_apart(self, svc3):
        svc, ex, link = svc3
        assert link.snapshot().scene_revision == "rev1"
        plan_now(svc)
        (job,) = self.jobs_of(ex, "recovery_plan")
        assert job["scene"] == self.NAME and job["scene"] != "rev1"
        assert job["scene_revision"] == "rev1"

    def test_the_fly_job_carries_the_scene_name_and_the_revision_apart(self, svc3):
        svc, ex, _l = svc3
        rid = plan_now(svc)
        _c, p = look_of(svc, rid)
        svc.confirm("s1", rid, p["id"])
        svc.wait_idle(60.0)
        (job,) = self.jobs_of(ex, "recovery_fly")
        assert job["scene"] == self.NAME and job["scene"] != "rev1"
        assert job["scene_revision"] == "rev1"

    def test_the_name_is_the_one_the_task_path_sends(self, svc3):
        """`scene.name` of the executor's job is the resolved document's ``name``."""
        from scene_io import load_scene
        svc, _e, _l = svc3
        assert svc._scene_name_for_jobs() == load_scene(SCENE)["name"] == self.NAME

    def test_a_scene_file_that_cannot_be_read_falls_back_to_its_stem(self, planned, tmp_path):
        svc, _e, _l = make(planned, tmp_path)
        svc._scene_file = str(tmp_path / "Elsewhere.yaml")
        svc._scene_name = None
        try:
            assert svc._scene_name_for_jobs() == "Elsewhere"
        finally:
            svc.shutdown()

    def test_the_lower_to_rest_follow_on_passes_the_real_route_check_for_this_scene(self, svc3):
        """The job the service built, the follow-on of `run_fly`, the REAL
        `rig_routes.check_route` (not a fake)."""
        svc, ex, _l = svc3
        rid = plan_now(svc)
        _c, p = look_of(svc, rid)
        svc.confirm("s1", rid, p["id"])
        svc.wait_idle(60.0)
        (job,) = self.jobs_of(ex, "recovery_fly")

        class Io:
            def present(self):
                return dict(R.REST)

            def monitor_read(self):
                return None

            def lower_to_rest(self, abort, phase, move):
                return ["LOWER_TO_REST"]
        asked = []

        def real_check(route, scene):
            asked.append(scene)
            return R.check_route(route, scene)
        out = J._follow_on_lower_to_rest(job, Io(), None, {}, lambda n: None, lambda: False,
                                         None, real_check, time.monotonic)
        assert asked == [self.NAME]
        assert out["ok"] is True and out["route"] == "LOWER_TO_REST", out
        assert "has not been flown" not in str(out.get("detail"))

    def test_the_revision_in_the_names_place_is_what_the_live_run_refused(self):
        ok, why = R.check_route("LOWER_TO_REST", "rev1")
        assert not ok and "rev1" in why


class TestWorkspaceThroughTheService:
    """The look grades the points inside the workspace (owner decisions 2026-11-30,
    design note §2.4): the card and the record show the inside and outside counts,
    the shadow fraction of the INSIDE points, the constants in force and the mast
    caveat; bound a's denominator is the inside points."""

    def test_the_card_shows_the_counts_the_constants_and_the_mast_caveat(self, planned, tmp_path):
        svc, ex, _l = make(planned, tmp_path, link=ShadowLink(first_n(1)),
                           board_reader=reader())
        try:
            rid = plan_now(svc)
            card, p = look_of(svc, rid)
            w = p["look_plan"]["workspace"]
            lw = card["looks"][p["id"]]["workspace"]
            assert w["inside"] > 50 and w["outside"] > 0
            assert w["inside"] + w["outside"] == w["swept_total"]
            assert lw["inside"] == w["inside"] == card["looks"][p["id"]]["total"]
            assert lw["outside"] == w["outside"]
            d = p["look_decision"]
            assert lw["shadow_fraction"] == d["shadow_fraction"] > 0
            assert lw["exempt"] == d["exempt"] and lw["refused_by"] == ""
            assert lw["constants"] == {"LOOK_WORKSPACE_HEIGHT_M": 0.302,
                                       "LOOK_WORKSPACE_KEEPOUT_M": 0.05,
                                       "LOOK_ROBOT_SHADOW_MAX_FRACTION": 0.02}
            assert "#245" in lw["caveat"] and "mast" in lw["caveat"]
            assert lw["outside_points"]["nearest_body"] and lw["outside_points"]["bbox_m"]
            assert "workspace" in json.dumps(card)
        finally:
            svc.shutdown()

    def test_the_record_keeps_the_workspace(self, planned, tmp_path):
        svc, ex, _l = make(planned, tmp_path, link=ShadowLink(first_n(1)),
                           board_reader=reader())
        try:
            rid = plan_now(svc)
            _c, p = look_of(svc, rid)
            rec = PRC._look_record(svc._items[rid].looks[p["id"]])
            assert rec["workspace"]["inside"] == p["look_plan"]["workspace"]["inside"]
            assert rec["workspace"]["outside"] > 0 and rec["workspace"]["caveat"]
        finally:
            svc.shutdown()

    def test_bound_a_is_over_the_inside_points_not_every_swept_point(self, planned, tmp_path):
        """2 unseen robot-shadow points are 2.7 % of the inside points (refused) and would
        be 0.2 % of every swept point (proceed)."""
        svc, ex, _l = make(planned, tmp_path, link=ShadowLink(first_n(2)),
                           board_reader=reader())
        try:
            rid = plan_now(svc)
            card, p = look_of(svc, rid)
            w = p["look_plan"]["workspace"]
            assert w["inside"] < 100 and w["swept_total"] > 1000
            d = p["look_decision"]
            assert d["action"] == "refuse" and d["refused_by"] == "bound_a"
            assert d["shadow_fraction"] == pytest.approx(d["exempt"] / float(w["inside"]), abs=1e-4)
            assert p["exemption"]["total"] == w["inside"]
            assert "inside the workspace" in p["exemption"]["denominator"]
        finally:
            svc.shutdown()

    def test_a_point_outside_is_never_graded(self, planned, tmp_path):
        link = ShadowLink(lambda pts: [])
        svc, ex, _l = make(planned, tmp_path, link=link)
        try:
            rid = plan_now(svc)
            _c, p = look_of(svc, rid)
            w = p["look_plan"]["workspace"]
            graded = {pt["name"] for req in link.requests for pt in req}
            assert len(graded) <= w["inside"] < w["swept_total"]
        finally:
            svc.shutdown()

    def test_the_card_script_shows_the_workspace_line_and_the_caveat(self):
        s = PAGE.SCRIPT
        assert "workspace: " in s and "ws.caveat" in s and "LOOK_WORKSPACE_KEEPOUT_M" in s
        assert "of the inside points" in s


class TestBoundBThroughTheService:
    def shadow_over_board(self, planned, tmp_path, rd, **kw):
        planned = board_first(planned)
        link = ShadowLink(lambda pts: above_board(pts)[:2] or [0])
        svc, ex, _l = make(planned, tmp_path, link=link, board_reader=rd, **kw)
        return svc, ex, link

    def test_the_fixture_has_swept_points_above_the_board(self, planned):
        pts = planned["recovery"]["look_points"]
        some = False
        for plan in pts.values():
            for pose in plan["poses"]:
                some = some or bool(above_board(pose["points"]))
        assert some, "the bound b tests need exempt points above the board"

    def test_a_fresh_read_of_empty_or_known_cells_lets_the_candidate_proceed(self, planned, tmp_path):
        svc, ex, _l = self.shadow_over_board(planned, tmp_path, reader())
        try:
            rid = plan_now(svc)
            _c, p = look_of(svc, rid)
            b = p["exemption"]["bound_b"]
            assert p["look_decision"]["action"] == "proceed", p["look_decision"]
            assert b["ok"] and b["cells_needed"] and b["board_read_id"].startswith("rd-")
            assert b["sim_step"] == 77 and all(v in ("empty", "known") for v in b["cell_verdicts"].values())
            assert p["exemption"]["board_points"] >= 1
        finally:
            svc.shutdown()

    def test_an_unread_cell_refuses_by_bound_b_and_names_it(self, planned, tmp_path):
        svc, ex, _l = self.shadow_over_board(planned, tmp_path, reader(live=False))
        try:
            rid = plan_now(svc)
            _c, p = look_of(svc, rid)
            assert p["look_decision"]["action"] == "refuse"
            assert p["look_decision"]["refused_by"] == "bound_b" and not p["confirm_enabled"]
            assert p["exemption"]["bound_b"]["failing_cells"] and "unread" in p["look_decision"]["reason"]
        finally:
            svc.shutdown()

    def test_an_unknown_cell_refuses_by_bound_b(self, planned, tmp_path):
        svc, ex, _l = self.shadow_over_board(planned, tmp_path, reader(unreported=1))
        try:
            rid = plan_now(svc)
            _c, p = look_of(svc, rid)
            assert p["look_decision"]["refused_by"] == "bound_b"
            assert set(p["exemption"]["bound_b"]["cell_verdicts"].values()) == {"unknown"}
        finally:
            svc.shutdown()

    def test_a_read_taken_before_the_last_arm_motion_refuses_by_bound_b(self, planned, tmp_path):
        svc, ex, _l = self.shadow_over_board(planned, tmp_path, reader(taken_epoch=0))
        ex.epoch = 4
        try:
            rid = plan_now(svc)
            _c, p = look_of(svc, rid)
            assert p["look_decision"]["refused_by"] == "bound_b"
            assert "stale" in p["look_decision"]["reason"] and not p["exemption"]["bound_b"]["fresh"]
        finally:
            svc.shutdown()

    def test_no_board_read_at_all_refuses_by_bound_b(self, planned, tmp_path):
        svc, ex, _l = self.shadow_over_board(planned, tmp_path, lambda e, n: None)
        try:
            rid = plan_now(svc)
            _c, p = look_of(svc, rid)
            assert p["look_decision"]["refused_by"] == "bound_b"
            assert "no board read" in p["look_decision"]["reason"]
        finally:
            svc.shutdown()

    def test_an_off_board_shadow_needs_no_read(self, planned, tmp_path):
        """Exempt points off the board are guarded by the model check, not bound b:
        even a read that is not live (its geometry only) lets them through."""
        def off_board_one(pts):
            on = set(above_board(pts))
            return [i for i in range(len(pts)) if i not in on][:1]
        link = ShadowLink(off_board_one)
        svc, ex, _l = make(planned, tmp_path, link=link, board_reader=reader(live=False))
        try:
            rid = plan_now(svc)
            _c, p = look_of(svc, rid)
            assert p["exemption"] and p["exemption"]["exempt"] >= 1
            assert p["look_decision"]["action"] == "proceed", p["look_decision"]
            b = p["exemption"]["bound_b"]
            assert b["ok"] and b["exempt_on_board"] == 0 and b["exempt_off_board"] >= 1
            assert b["cells_needed"] == []
        finally:
            svc.shutdown()

    def test_the_confirm_after_the_arm_moved_is_refused_as_a_stale_look(self, planned, tmp_path):
        svc, ex, _l = self.shadow_over_board(planned, tmp_path, reader())
        try:
            rid = plan_now(svc)
            _c, p = look_of(svc, rid)
            assert p["confirm_enabled"]
            ex.epoch += 1                       # a job moved the arm after the look
            with pytest.raises(PRC.RecoveryError) as e:
                svc.confirm("s1", rid, p["id"])
            assert e.value.code == "stale_look" and e.value.status == 409
            assert not [c for c in ex.calls if c[0] == "recovery_fly"]
        finally:
            svc.shutdown()

    def test_the_confirm_takes_a_fresh_read_and_refuses_if_the_board_changed(self, planned, tmp_path):
        state = {"live": True}

        def rd(epoch, now):
            return reader(live=state["live"])(epoch, now)
        svc, ex, _l = self.shadow_over_board(planned, tmp_path, rd)
        try:
            rid = plan_now(svc)
            _c, p = look_of(svc, rid)
            state["live"] = False               # the board can no longer be read
            with pytest.raises(PRC.RecoveryError) as e:
                svc.confirm("s1", rid, p["id"])
            assert e.value.code == "board_not_read"
        finally:
            svc.shutdown()

    def test_with_the_board_read_the_confirm_flies_and_the_record_keeps_the_exemption(
            self, planned, tmp_path):
        svc, ex, _l = self.shadow_over_board(planned, tmp_path, reader())
        try:
            rid = plan_now(svc)
            _c, p = look_of(svc, rid)
            svc.confirm("s1", rid, p["id"])
            svc.wait_idle(60.0)
            assert svc.get_one("s1", rid)["state"] == "done"
            from reachy_ai.experience.store import ExperienceStore
            from reachy_ai.tasks.recovery import records as RC
            with ExperienceStore.open(str(tmp_path / "rec.db")) as store:
                (row,) = store.list_trials(RC.RECOVERY_STUDY_ID)
            text = json.dumps(row)
            assert "exempt" in text
        finally:
            svc.shutdown()


class TestN2WithTheExemption:
    def test_the_served_set_still_passes_the_normal_mode_check(self, planned, tmp_path):
        svc, ex, _l = make(planned, tmp_path, link=ShadowLink(first_n(1)), board_reader=reader())
        try:
            rid = plan_now(svc)
            card = svc.get_one("s1", rid)
            PL.assert_normal_set({
                "mode": card["mode"], "override_available": card["override_available"],
                "override_reason": card["override_reason"], "start": card["start"],
                "proposals": [{k: v for k, v in p.items()
                               if k not in ("look_state", "look_decision", "confirm_enabled",
                                            "confirmed", "exemption")}
                              for p in card["proposals"]],
                "refused": card["refused"], "refusal": card["refusal"],
                "trigger": card["trigger"], "input_source": "sim_truth", "values_in_force": {}})
            text = json.dumps(card)
            for key in ('"rating"', '"learned_edge', '"promoted', '"stored_strategy', '"override"'):
                assert key not in text.replace('"override_available"', "").replace('"override_reason"', "")
        finally:
            svc.shutdown()

    def test_the_exemption_is_not_an_override_nor_a_new_strategy(self, planned, tmp_path):
        svc, ex, _l = make(planned, tmp_path, link=ShadowLink(first_n(1)), board_reader=reader())
        try:
            rid = plan_now(svc)
            card = svc.get_one("s1", rid)
            assert card["override_available"] is False
            assert {p["strategy"] for p in card["proposals"]} <= set(PL.NORMAL_STRATEGIES)
        finally:
            svc.shutdown()
