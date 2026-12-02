"""#248b, the owner's decisions of 2026-12-01 on PR #257, as tests.

E1  ROLLOUT_ACCEPT_FORCE_FACTOR = 2.5 (the depth bound stays 1.0 mm): the bound of a
    rollout-predicted pair in an override's flight, with the numbers written out.
E2  no hard OBJECT_DRIFT_TOL bound on the override's choice; the card shows a
    warning line iff the selected choice's rollout predicts an object moving MORE
    than OBJECT_DRIFT_TOL; the recovery record keeps `predicted_board_disturbed` and
    the measured `board_disturbed`.
E4  an explicit hold leg `{"hold": true, "seconds": s}` in the rollout protocol;
    an empty pose is refused again (as in #254); an unknown joint still is.

No simulator here (the hold leg's physics is in test_rollout_server.py).  Every new
guard has a mutant in `docs/reviews/2026-12-02-rollout-followups/e_rerun/mutations/`.
Python 3.8 compatible."""

import os
import sys

import pytest

_HERE = os.path.dirname(__file__)
for _p in ("../../src", "../../native_mujoco", "../../web", "."):
    _abs = os.path.join(_HERE, _p)
    if _abs not in sys.path:
        sys.path.insert(0, _abs)

np = pytest.importorskip("numpy")

import protocol as P  # noqa: E402
from reachy_ai.motion import rig_routes as R  # noqa: E402
from reachy_ai.tasks import recovery_defaults as D  # noqa: E402
from reachy_ai.tasks.recovery import flight as FL  # noqa: E402
from reachy_ai.tasks.recovery import override as OV  # noqa: E402
from reachy_ai.tasks.recovery import rollout as RO  # noqa: E402

from test_recovery_rollout import cand, judge, moved, pair, result, win  # noqa: E402
from test_recovery_flight import ENV, FakeArm, mc, reseat_points  # noqa: E402,F401
from test_recovery_jobs import FakeIO  # noqa: E402,F401
from test_rollout_followups import THUMB_CUBE  # noqa: E402

TOL_MM = R.OBJECT_DRIFT_TOL * 1000.0


# -- E1 ----------------------------------------------------------------------------------------

class TestE1:
    def test_the_bounds_are_the_owners(self):
        assert D.ROLLOUT_ACCEPT_DEPTH_M == 1.0e-3
        assert D.ROLLOUT_ACCEPT_FORCE_FACTOR == 2.5

    def test_the_accepted_set_bound_is_two_and_a_half_times_the_rollout_force(self):
        legs = [win([pair(*THUMB_CUBE, 0.0005, 3.0)])]
        s = judge(cand(), result(win(), legs)).summary()
        (acc,) = RO.accepted_set([], s)
        assert acc["bound_force_n"] == pytest.approx(7.5)
        assert acc["bound_depth_m"] == pytest.approx(0.0015)
        assert RO.acceptance_bounds() == {"depth_m": 1.0e-3, "force_factor": 2.5}

    def fly(self, deepest, force):
        present, _plan, pts = reseat_points(20.0)
        arm = FakeArm(present, windows={2: FL.FlightObservation(
            contacts=[mc("r_gripper_thumb", force, route="", other="red_cube",
                         deepest=deepest)])})
        bounds = [{"bodies": sorted(THUMB_CUBE), "max_depth_m": 0.0015,
                   "max_force_n": 3.0 * D.ROLLOUT_ACCEPT_FORCE_FACTOR}]
        return FL.fly_override(
            pts, mode="learning", arrival_posture="rest", predicted_contacts=[],
            move=arm.move, read_joints=arm.read, observe=arm.observe,
            backend="mujoco-remote", identity=SIM_ID, env=ENV, rollout_bounds=bounds)

    def test_the_live_a3_ratio_of_1_92_is_within_the_bound(self):
        assert not self.fly(0.0005, 3.0 * 1.92).stopped        # the worst live A3 ratio

    def test_exactly_two_and_a_half_times_is_within_and_above_it_stops(self):
        assert not self.fly(0.0005, 7.5).stopped
        res = self.fly(0.0005, 7.6)
        assert res.stopped and res.stop_reason == FL.STOP_CONTACT and "force" in res.detail


from test_recovery_rollout import SIM as SIM_ID  # noqa: E402


# -- E2 ----------------------------------------------------------------------------------------

def _rollout(dx):
    return judge(cand(), result(win(), [win(objects=moved(dx))])).summary()


class TestE2Warning:
    def test_a_move_over_the_tolerance_warns_with_the_object_and_its_millimetres(self):
        w = RO.board_warning(_rollout(R.OBJECT_DRIFT_TOL + 0.005))
        assert w["predicted_board_disturbed"] is True
        assert w["objects"] == [{"object": "red_cube", "displacement_mm": pytest.approx(25.0, abs=0.01)}]
        assert w["line"] == "predicted to disturb the board: red_cube 25.0 mm"

    def test_a_move_under_the_tolerance_does_not(self):
        w = RO.board_warning(_rollout(R.OBJECT_DRIFT_TOL - 0.005))
        assert w["predicted_board_disturbed"] is False and w["objects"] == [] and w["line"] == ""

    def test_exactly_the_tolerance_is_not_over_it(self):
        s = _rollout(0.004)
        s["displacement_mm"] = {"red_cube": TOL_MM}
        assert RO.board_warning(s)["predicted_board_disturbed"] is False
        s["displacement_mm"] = {"red_cube": TOL_MM + 0.001}
        assert RO.board_warning(s)["predicted_board_disturbed"] is True

    def test_every_object_over_it_is_named_and_the_others_are_not(self):
        s = _rollout(0.004)
        s["displacement_mm"] = {"red_cube": 31.0, "soda_can": 4.0, "blue_cube": 21.5}
        w = RO.board_warning(s)
        assert [o["object"] for o in w["objects"]] == ["blue_cube", "red_cube"]
        assert w["line"] == ("predicted to disturb the board: blue_cube 21.5 mm; "
                             "red_cube 31.0 mm")

    def test_no_rollout_is_no_warning_and_not_a_claim_of_a_quiet_board(self):
        for s in (None, {}, {"available": False, "displacement_mm": {"red_cube": 40.0}}):
            w = RO.board_warning(s)
            assert w["predicted_board_disturbed"] is False and w["line"] == ""

    def test_the_tolerance_is_the_drift_tolerance_not_a_number_of_its_own(self):
        assert TOL_MM == 20.0
        assert not hasattr(D, "OVERRIDE_BOARD_BOUND_M")


from tests.unit.test_panel_learning import (jobs, learning, plan_now, plans, svc)  # noqa: E402,F401
import panel_recovery as PRC  # noqa: E402


def _set_rollout(s, rid, cid, summary):
    with s._lock:
        rec = s._owned("s1", rid)
        for c in rec.proposal_set["override"]["choices"]:
            if c["id"] == cid:
                c["rollout"] = summary


class TestE2Panel:
    def ready(self, svc):
        s, ex = svc
        learning(s)
        rid = plan_now(s)
        return s, ex, rid, s.get_one("s1", rid)

    def test_the_card_warns_when_the_selected_choice_is_predicted_over_the_tolerance(self, svc):
        s, _ex, rid, card = self.ready(svc)
        cid = card["override"]["id"]
        _set_rollout(s, rid, cid, _rollout(0.027))
        o = s.get_one("s1", rid)["override"]
        assert o["id"] == cid
        assert o["board_warning"]["predicted_board_disturbed"] is True
        assert o["board_warning"]["line"] == "predicted to disturb the board: red_cube 27.0 mm"

    def test_the_card_does_not_warn_under_the_tolerance_and_the_choice_is_still_offered(self, svc):
        s, _ex, rid, card = self.ready(svc)
        cid = card["override"]["id"]
        _set_rollout(s, rid, cid, _rollout(0.004))
        o = s.get_one("s1", rid)["override"]
        assert o["board_warning"]["predicted_board_disturbed"] is False
        assert o["board_warning"]["line"] == ""

    def test_a_choice_over_the_tolerance_is_never_withheld(self, svc):
        # no hard bound: when every choice exceeds it the arm must not be stuck
        s, _ex, rid, card = self.ready(svc)
        with s._lock:
            rec = s._owned("s1", rid)
            for c in rec.proposal_set["override"]["choices"]:
                c["rollout"] = _rollout(0.05)
        back = s.get_one("s1", rid)
        assert back["override_available"] is True
        assert back["override"]["board_warning"]["predicted_board_disturbed"] is True
        code, _b = s.override("s1", {"recovery_id": rid, "action": "select"})
        assert code in (200, 202)

    def test_the_page_draws_the_warning_line(self):
        import panel_recovery_page as PG
        assert "board_warning" in PG.SCRIPT
        assert "predicted_board_disturbed" in PG.SCRIPT or "board_warning.line" in PG.SCRIPT

    def fly_once(self, s, ex, rid, cid, measured_over):
        disp = {"red_cube": 0.027 if measured_over else 0.003}
        ex.fly_result = {"status": "moved", "final_posture": "rest", "flown": ["x"],
                         "evidence": {"recovery": {"flight": {
                             "arrived": True, "stopped": False, "legs_flown": 1,
                             "legs_total": 1, "contacts": [],
                             "object_displacement_m": disp}}}}
        s.override("s1", {"recovery_id": rid, "action": "select"})
        s.wait_idle(10.0)
        s.override("s1", {"recovery_id": rid, "action": "confirm",
                          "confirm_text": OV.SECOND_CONFIRM_TEXT})
        s.wait_idle(10.0)
        done = s.get_one("s1", rid)
        return done["records"][0]

    def record_of(self, tid, tmp_path):
        import json
        from reachy_ai.experience.store import ExperienceStore
        with ExperienceStore.open(str(tmp_path / "rec.db")) as store:
            return json.loads(store.get_trial(tid)["task_spec_json"])["parameters"]["consequences"]

    @pytest.mark.parametrize("predicted,measured", [(0.027, True), (0.027, False),
                                                    (0.004, True), (0.004, False)])
    def test_the_record_keeps_both_flags(self, svc, tmp_path, predicted, measured):
        s, ex, rid, card = self.ready(svc)
        cid = card["override"]["id"]
        _set_rollout(s, rid, cid, _rollout(predicted))
        tid = self.fly_once(s, ex, rid, cid, measured)
        cons = self.record_of(tid, tmp_path)
        assert cons["predicted_board_disturbed"] is (predicted > R.OBJECT_DRIFT_TOL)
        assert cons["board_disturbed"] is measured
        assert cons["measured"]["board_disturbed"] is measured
        if predicted > R.OBJECT_DRIFT_TOL:
            assert cons["predicted_board_objects"][0]["object"] == "red_cube"
        else:
            assert cons["predicted_board_objects"] == []


# -- E4 ----------------------------------------------------------------------------------------

def req(legs, **kw):
    out = dict(request_id="r", candidates=[{"id": "h", "legs": legs}], hold_s=0.1,
               sample_period_s=0.01, command_period_s=0.02, track_tol_deg=6.0,
               gross_joints=["r_elbow_pitch"], retries=5, settle_pass_s=0.8,
               max_sim_s=8.0, budget_s=5.0)
    out.update(kw)
    return out


class TestE4Protocol:
    def test_a_hold_leg_is_accepted(self):
        P.validate_rollout(req([{"hold": True, "seconds": 0.08}] * 16))
        P.validate_rollout(req([{"pose": {"r_elbow_pitch": 0.0}, "seconds": 0.5},
                                {"hold": True, "seconds": 0.5}]))

    def test_an_empty_pose_is_refused_again(self):
        with pytest.raises(ValueError, match="pose"):
            P.validate_rollout(req([{"pose": {}, "seconds": 0.08}]))

    @pytest.mark.parametrize("leg", [
        {"hold": True, "pose": {}, "seconds": 0.5},
        {"hold": True, "pose": {"r_elbow_pitch": 0.0}, "seconds": 0.5},
        {"hold": False, "seconds": 0.5},
        {"hold": 1, "seconds": 0.5},
        {"hold": "yes", "seconds": 0.5},
        {"hold": True},
        {"hold": True, "seconds": 0.0},
        {"hold": True, "seconds": 11.0},
        {"seconds": 0.5},
    ])
    def test_a_malformed_hold_is_refused(self, leg):
        with pytest.raises(ValueError):
            P.validate_rollout(req([leg]))

    def test_an_unknown_joint_is_still_refused(self):
        with pytest.raises(ValueError, match="only"):
            P.validate_rollout(req([{"pose": {"neck_yaw": 1.0}, "seconds": 0.08}]))

    def test_a_hold_leg_counts_toward_the_leg_limit(self):
        with pytest.raises(ValueError):
            P.validate_rollout(req([{"hold": True, "seconds": 0.08}] * 17))
