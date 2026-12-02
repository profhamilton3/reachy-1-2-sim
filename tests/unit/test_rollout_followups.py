"""#248b: the owner's decisions of 2026-12-01 on PR #254, as tests.

D1  an override's in-flight stop set: the MODEL's predicted pairs plus the ROLLOUT's,
    a rollout-predicted pair accepted only within its bounds (depth <= its rollout
    deepest + ROLLOUT_ACCEPT_DEPTH_M, force <= its rollout maximum x
    ROLLOUT_ACCEPT_FORCE_FACTOR); a fresh rollout in the flight job, before the
    motors come on; a pair or a moved object the card did not show sends the
    operator back to the card.
D2  rollout rule 5 (version 2): a rollout with a predicted flight stop refuses its
    candidate; in learning mode the candidate stays an override choice.
D4  the survivors rank by objects touched, then displacement, then the EXISTING order,
    start force relieved only as the last tie-break.

No simulator: windows are written by hand with known answers.  Every new guard has a
mutant in `docs/reviews/2026-12-02-rollout-followups/mutations/`.  Python 3.8
compatible.
"""

import math
import os
import sys
import types

import pytest

_HERE = os.path.dirname(__file__)
for _p in ("../../src", "../../native_mujoco", "../../web", "."):
    _abs = os.path.join(_HERE, _p)
    if _abs not in sys.path:
        sys.path.insert(0, _abs)

np = pytest.importorskip("numpy")

from reachy_ai.motion import rig_routes as R  # noqa: E402
from reachy_ai.tasks import recovery_defaults as D  # noqa: E402
from reachy_ai.tasks.recovery import flight as FL  # noqa: E402
from reachy_ai.tasks.recovery import jobs as J  # noqa: E402
from reachy_ai.tasks.recovery import plan as PL  # noqa: E402
from reachy_ai.tasks.recovery import rollout as RO  # noqa: E402

from test_recovery_rollout import (CUBE, KW, PRESS, SIM, cand, fake_link, judge,  # noqa: E402
                                   moved, pair, result, win)
from test_recovery_flight import ENV, FakeArm, mc, reseat_points  # noqa: E402,F401
from test_recovery_jobs import FakeIO, reseat_job, scene, window  # noqa: E402,F401

THUMB_CUBE = ("r_gripper_thumb", "red_cube")


class SpyIO(FakeIO):
    """A FakeIO that says whether the motors were turned on."""

    def __init__(self, *a, **kw):
        FakeIO.__init__(self, *a, **kw)
        self.turn_ons = 0

    def turn_on(self):
        self.turn_ons += 1
        return FakeIO.turn_on(self)


# -- the constants ---------------------------------------------------------------------------

class TestConstants:
    def test_the_acceptance_bounds_are_the_owners(self):
        assert D.ROLLOUT_ACCEPT_DEPTH_M == 1.0e-3
        assert D.ROLLOUT_ACCEPT_FORCE_FACTOR == 1.5

    def test_the_rule_version_is_two(self):
        assert RO.ROLLOUT_RULE_VERSION == 2
        v = judge(cand(), result(win(), [win()]))
        assert v.summary()["rule_version"] == 2


# -- D2: rule 5 ----------------------------------------------------------------------------------

class TestRule5:
    def test_a_predicted_flight_stop_refuses_the_candidate(self):
        v = judge(cand(), result(win(), [win(pad=50.0, leg=0)]))
        assert v.predicted_flight_stop and v.predicted_flight_stop["reason"] == FL.STOP_FORCE
        assert v.refused
        r = [x for x in v.reasons if x["rule"] == RO.RULE_FLIGHT_STOP]
        assert len(r) == 1 and "pad" in r[0]["detail"].lower()
        assert v.failing_checks()[0]["rule"] == RO.RULE_FLIGHT_STOP

    def test_no_predicted_stop_is_not_refused_by_it(self):
        v = judge(cand(), result(win(), [win(), win(leg=1)]))
        assert v.predicted_flight_stop is None and not v.refused
        assert all(r["rule"] != RO.RULE_FLIGHT_STOP for r in v.reasons)

    def test_a_leg_that_does_not_converge_is_a_predicted_stop_too(self):
        res = result(win(), [win()], stop={"reason": "not_converged", "leg": 0,
                                           "detail": "r_elbow_pitch 9 deg off"})
        v = judge(cand(), res)
        assert v.predicted_flight_stop["reason"] == FL.STOP_NOT_CONVERGED
        assert any(r["rule"] == RO.RULE_FLIGHT_STOP for r in v.reasons)

    def test_a_stop_in_a_later_leg_refuses_too(self):
        v = judge(cand(), result(win(), [win(leg=0), win(leg=1), win(pad=50.0, leg=2)]))
        assert v.predicted_flight_stop["leg"] == 2
        assert [r["rule"] for r in v.reasons] == [RO.RULE_FLIGHT_STOP]
        assert v.reasons[0]["leg"] == 2

    def test_it_refuses_alongside_the_other_rules_not_instead_of_them(self):
        # the forearm gets worse (rule 1) AND the pad force cap would stop it (rule 5)
        legs = [win([pair("r_forearm", "table_top", 0.0002, 16.0)], pad=40.0)]
        v = judge(cand(), result(PRESS[0], legs))
        rules = {r["rule"] for r in v.reasons}
        assert {RO.RULE_START, RO.RULE_FLIGHT_STOP} <= rules

    def test_the_summary_keeps_the_stop_and_the_reason_is_recorded(self):
        s = judge(cand(), result(win(), [win(pad=50.0)])).summary()
        assert s["refused"] and s["predicted_flight_stop"]["reason"] == FL.STOP_FORCE
        assert any(r["rule"] == RO.RULE_FLIGHT_STOP for r in s["reasons"])


class TestRule5InThePlan:
    """The candidate whose rollout predicts a flight stop is refused in normal mode
    and stays an override choice in learning."""

    def present(self):
        p = dict(R.REST_OUT)
        p["r_shoulder_pitch"] += 25.0
        return p

    def plan(self, scene, link, mode="normal"):
        return PL.plan_recovery(self.present(), scene=scene, trigger_code="RecoveryNeeded",
                                needed_posture="present", solve=_ik(), lift_steps_m=[0.05],
                                mode=mode, rollout=link, **KW)

    def test_normal_mode_refuses_a_proposal_whose_rollout_predicts_a_stop(self, scene):
        base = self.plan(scene, fake_link())
        first = base.proposals[0].id
        stop = (win(), [win(pad=50.0, leg=0)])
        rp = self.plan(scene, fake_link({first: stop}))
        assert first not in [p.id for p in rp.proposals]
        ref = [r for r in rp.proposal_set["refused"] if r["candidate"] == first]
        assert ref and ref[0]["failing_checks"][0]["rule"] == RO.RULE_FLIGHT_STOP
        PL.assert_normal_set(rp.proposal_set)
        assert rp.proposal_set["rollout"]["rule_version"] == 2

    def test_learning_mode_keeps_it_as_one_failing_check_of_an_override_choice(self, scene):
        base = self.plan(scene, fake_link(), mode="learning")
        first = base.proposals[0].id
        stop = (win(), [win(pad=50.0, leg=0)])
        rp = self.plan(scene, fake_link({first: stop}), mode="learning")
        assert first not in [p.id for p in rp.proposals]
        by = {c.candidate.id: c for c in rp.override_choices}
        if first in by:                         # the choice list keeps the best few
            c = by[first]
            assert "rollout" in c.failed_by
            assert [f["rule"] for f in c.failing] == [RO.RULE_FLIGHT_STOP]
            assert c.n_failing == 1
        else:
            pytest.fail("the refused candidate is not among the override's choices")
        PL.assert_learning_set(rp.proposal_set)


# -- D4: the survivors' ranking -----------------------------------------------------------------

class TestSurvivorRanking:
    def v(self, objects=(), disp=0.0, relief=0.0):
        v = RO.RolloutVerdict("x")
        v.object_contacts, v.max_displacement_m, v.start_force_relief_n = (
            list(objects), disp, relief)
        return v

    def test_the_existing_order_comes_before_the_relief(self):
        # equal object terms: a big relief at a later position does NOT jump ahead
        first, later = self.v(relief=0.0), self.v(relief=9.0)
        assert first.survivor_key(0) < later.survivor_key(1)

    def test_the_object_terms_still_come_first(self):
        touches = self.v(objects=["red_cube"], disp=0.0, relief=9.0)
        clean_later = self.v(relief=0.0)
        assert clean_later.survivor_key(5) < touches.survivor_key(0)
        a = self.v(disp=0.0030)
        b = self.v(disp=0.0010)
        assert b.survivor_key(5) < a.survivor_key(0)

    def test_displacement_resolution_is_a_tenth_of_a_millimetre(self):
        a, b = self.v(disp=0.00002), self.v(disp=0.00004)
        assert a.survivor_key(0)[:2] == b.survivor_key(0)[:2]
        assert b.survivor_key(0) < a.survivor_key(1)

    def test_relief_is_only_the_final_tie_break(self):
        a, b = self.v(relief=1.0), self.v(relief=4.0)
        assert b.survivor_key(3) < a.survivor_key(3)

    def test_a_reseat_stays_ahead_of_a_retreat_with_equal_object_terms(self, scene):
        """The plan: the re-seat the order puts first stays first although the
        retreat's rollout relieves a start contact's force."""
        p = dict(R.REST)
        p["r_shoulder_pitch"] -= 12.0
        kw = dict(scene=scene, trigger_code="RecoveryNeeded", needed_posture="rest",
                  solve=_ik(), lift_steps_m=[0.05], **KW)
        base = PL.plan_recovery(p, rollout=fake_link(), **kw)
        ids = [x.id for x in base.proposals]
        kinds = [x.kind for x in base.proposals]
        assert "reseat" in kinds and "retreat" in kinds
        first_retreat = next(x.id for x in base.proposals if x.kind == "retreat")
        # the retreat starts with the forearm pressed at 20 N and ends clear: a big relief
        relief = (win([pair("r_forearm", "table_top", 0.0003, 20.0)]), [win()])
        rp = PL.plan_recovery(p, rollout=fake_link({first_retreat: relief}), **kw)
        assert [x.id for x in rp.proposals] == ids
        # and when the re-seat moves an object a little, the object term wins at once
        moves = {ids[0]: (win(), [win(objects=moved(0.00015))])}   # 0.15 mm: under the flight's 0.2 mm stop
        rp2 = PL.plan_recovery(p, rollout=fake_link(moves), **kw)
        assert rp2.proposals[-1].id == ids[0]


def _ik():
    from test_recovery_jobs import FakeIK
    return FakeIK([R.PRESENT[n] for n in R.ARM7])


# -- D1: the pairs a rollout predicts and the set the override accepts --------------------------

class TestPredictedPairs:
    def test_the_verdict_lists_every_pair_with_its_worst_numbers(self):
        start = win([pair("r_forearm", "table_top", 0.0003, 5.0)])
        legs = [win([pair("r_forearm", "table_top", 0.0002, 4.0),
                     pair("r_gripper_thumb", "red_cube", 0.0005, 3.0)], leg=0),
                win([pair("r_gripper_thumb", "red_cube", 0.0007, 2.0)], leg=1)]
        v = judge(cand(), result(start, legs))
        p = {x["key"]: x for x in v.summary()["pairs"]}
        assert set(p) == {"r_forearm|table_top", "r_gripper_thumb|red_cube"}
        assert p["r_forearm|table_top"]["deepest_m"] == pytest.approx(0.0003)
        assert p["r_forearm|table_top"]["max_force_n"] == pytest.approx(5.0)
        assert p["r_forearm|table_top"]["in_start_window"] is True
        assert p["r_gripper_thumb|red_cube"]["deepest_m"] == pytest.approx(0.0007)
        assert p["r_gripper_thumb|red_cube"]["max_force_n"] == pytest.approx(3.0)
        assert p["r_gripper_thumb|red_cube"]["first_leg"] == 0
        assert p["r_gripper_thumb|red_cube"]["bodies"] == sorted(THUMB_CUBE)

    def test_the_accepted_set_is_the_models_pairs_plus_the_rollouts(self):
        legs = [win([pair(*THUMB_CUBE, 0.0005, 3.0)])]
        s = judge(cand(), result(win(), legs)).summary()
        model = [{"bodies": ["r_forearm", "table_top"], "predicted_depth_mm": 0.3}]
        acc = RO.accepted_set(model, s)
        by = {tuple(a["bodies"]): a for a in acc}
        assert by[("r_forearm", "table_top")]["source"] == "model"
        assert by[("r_forearm", "table_top")]["bound_depth_m"] is None
        r = by[tuple(sorted(THUMB_CUBE))]
        assert r["source"] == "rollout"
        assert r["bound_depth_m"] == pytest.approx(0.0005 + D.ROLLOUT_ACCEPT_DEPTH_M)
        assert r["bound_force_n"] == pytest.approx(3.0 * D.ROLLOUT_ACCEPT_FORCE_FACTOR)

    def test_a_pair_both_predict_stays_the_models_unbounded_acceptance(self):
        legs = [win([pair(*THUMB_CUBE, 0.0005, 3.0)])]
        s = judge(cand(), result(win(), legs)).summary()
        model = [{"bodies": sorted(THUMB_CUBE), "predicted_depth_mm": 0.5}]
        acc = RO.accepted_set(model, s)
        assert len(acc) == 1 and acc[0]["source"] == "model+rollout"
        assert acc[0]["bound_depth_m"] is None and acc[0]["bound_force_n"] is None
        assert acc[0]["rollout_deepest_m"] == pytest.approx(0.0005)

    def test_without_a_rollout_the_set_is_the_models(self):
        model = [{"bodies": ["a", "b"]}]
        assert [a["source"] for a in RO.accepted_set(model, None)] == ["model"]
        assert RO.accepted_set([], {"available": False, "pairs": [{"bodies": ["a", "b"]}]}) == []

    def test_what_the_card_did_not_show(self):
        legs = [win([pair(*THUMB_CUBE, 0.0005, 3.0)], objects=moved(0.004))]
        fresh = judge(cand(), result(win(), legs)).summary()
        shown_all = {"pairs": [sorted(THUMB_CUBE)], "objects": ["red_cube"]}
        assert RO.unshown(shown_all, fresh) == {"pairs": [], "objects": []}
        n = RO.unshown({"pairs": [], "objects": []}, fresh)
        assert n["pairs"] == [sorted(THUMB_CUBE)] and n["objects"] == ["red_cube"]
        # a moved object below the resolution is not a moved object
        tiny = judge(cand(), result(win(), [win(objects=moved(0.00002))])).summary()
        assert RO.unshown({"pairs": [], "objects": []}, tiny)["objects"] == []


# -- D1: the flight --------------------------------------------------------------------------------

def _bounds(depth=0.0005, force=3.0):
    return [{"bodies": sorted(THUMB_CUBE), "max_depth_m": depth + D.ROLLOUT_ACCEPT_DEPTH_M,
             "max_force_n": force * D.ROLLOUT_ACCEPT_FORCE_FACTOR}]


class TestFlightBounds:
    def fly(self, contacts, bounds=None, predicted=()):
        present, _plan, pts = reseat_points(20.0)
        arm = FakeArm(present, windows={2: FL.FlightObservation(contacts=contacts)})
        res = FL.fly_override(
            pts, mode="learning", arrival_posture="rest", predicted_contacts=list(predicted),
            move=arm.move, read_joints=arm.read, observe=arm.observe,
            backend="mujoco-remote", identity=SIM, env=ENV,
            rollout_bounds=bounds)
        return arm, res

    def contact(self, deepest, force):
        return mc("r_gripper_thumb", force, route="", other="red_cube", deepest=deepest)

    def test_a_rollout_predicted_pair_within_its_bounds_is_recorded_not_a_stop(self):
        _arm, res = self.fly([self.contact(0.0014, 4.4)], _bounds())
        assert not res.stopped and res.arrived
        e = res.contacts[0]
        assert e["predicted"] is True and e["predicted_by"] == "rollout"
        assert e["rollout_bounds"]["max_depth_m"] == pytest.approx(0.0015)
        assert e["rollout_bounds"]["max_force_n"] == pytest.approx(4.5)

    def test_exactly_at_the_bounds_is_within(self):
        _arm, res = self.fly([self.contact(0.0015, 4.5)], _bounds())
        assert not res.stopped

    def test_deeper_than_its_bound_stops_the_flight(self):
        _arm, res = self.fly([self.contact(0.0016, 4.0)], _bounds())
        assert res.stopped and res.stop_reason == FL.STOP_CONTACT
        assert "depth" in res.detail and "rollout" in res.detail

    def test_harder_than_its_bound_stops_the_flight(self):
        _arm, res = self.fly([self.contact(0.0005, 4.6)], _bounds())
        assert res.stopped and res.stop_reason == FL.STOP_CONTACT
        assert "force" in res.detail and "rollout" in res.detail

    def test_a_force_the_monitor_did_not_report_cannot_be_checked_and_stops(self):
        _arm, res = self.fly([self.contact(0.0005, None)], _bounds())
        assert res.stopped and "force" in res.detail

    def test_a_pair_neither_predicted_still_stops_it(self):
        other = mc("r_forearm", 1.0, route="", other="soda_can", deepest=0.0002)
        _arm, res = self.fly([other], _bounds())
        assert res.stopped and res.stop_reason == FL.STOP_CONTACT
        assert res.contacts[0]["predicted"] is False

    def test_the_models_pair_is_accepted_as_before_whatever_its_depth(self):
        c = mc("r_forearm", 30.0, route="", other="red_cube", deepest=0.01)
        _arm, res = self.fly([c], _bounds(), predicted=[("r_forearm", "red_cube")])
        assert not res.stopped
        e = res.contacts[0]
        assert e["predicted"] is True and e["predicted_by"] == "model"

    def test_a_pair_both_predict_keeps_the_models_unbounded_acceptance(self):
        # far past the rollout's bounds, but the MODEL predicted it too: as before
        _arm, res = self.fly([self.contact(0.0100, 40.0)], _bounds(),
                             predicted=[THUMB_CUBE])
        assert not res.stopped
        e = res.contacts[0]
        assert e["predicted_by"] == "model+rollout" and e["predicted"] is True

    def test_the_bounds_only_apply_to_the_override(self):
        present, _plan, pts = reseat_points(20.0)
        arm = FakeArm(present, windows={2: FL.FlightObservation(
            contacts=[self.contact(0.0005, 3.0)])})
        res = arm.flight().fly(pts, arrival_posture="rest")
        assert res.stopped and res.stop_reason == FL.STOP_CONTACT
        assert res.contacts[0]["predicted"] is False

    def test_a_bound_for_another_pair_does_not_accept_this_one(self):
        c = mc("r_gripper_finger", 1.0, route="", other="red_cube", deepest=0.0001)
        _arm, res = self.fly([c], _bounds())
        assert res.stopped


# -- D1: the flight job ------------------------------------------------------------------------------

def override_job(shown_pairs=(), shown_objects=(), predicted=()):
    present, c, job = reseat_job()
    job = dict(job, mode="learning")
    job["override"] = {"signature": [], "predicted_contacts": [list(p) for p in predicted],
                       "shown": {"pairs": [sorted(p) for p in shown_pairs],
                                 "objects": list(shown_objects)}}
    return present, c, job


THUMB_ON_CUBE = (win(), [win([pair(*THUMB_CUBE, 0.0005, 3.0)], objects=moved(0.004))])


class TestOverrideFlightJob:
    def test_a_fresh_rollout_runs_before_the_motors_come_on(self, scene):
        present, c, job = override_job(shown_pairs=[THUMB_CUBE], shown_objects=["red_cube"])
        io = SpyIO(present)
        calls = []
        order = []
        link = fake_link({c.id: THUMB_ON_CUBE}, record=calls)

        def spying(req, t):
            order.append(("rollout", io.turn_ons, len(io.moves)))
            return link(req, t)
        out = J.run_fly(job, io, scene=scene, env={}, rollout=spying)
        assert order == [("rollout", 0, 0)]               # nothing on, nothing moved yet
        assert len(calls) == 1 and [x["id"] for x in calls[0][0]["candidates"]] == [c.id]
        assert io.turn_ons == 1 and io.moves
        assert out["evidence"]["recovery"]["rollout"]["available"]

    def test_the_accepted_set_and_its_bounds_are_recorded(self, scene):
        present, c, job = override_job(shown_pairs=[THUMB_CUBE], shown_objects=["red_cube"],
                                       predicted=[("r_forearm", "table_top")])
        io = SpyIO(present)
        out = J.run_fly(job, io, scene=scene, env={},
                        rollout=fake_link({c.id: THUMB_ON_CUBE}))
        acc = out["evidence"]["recovery"]["override"]["accepted_set"]
        by = {tuple(a["bodies"]): a for a in acc}
        assert by[("r_forearm", "table_top")]["source"] == "model"
        r = by[tuple(sorted(THUMB_CUBE))]
        assert r["source"] == "rollout"
        assert r["bound_depth_m"] == pytest.approx(0.0015)
        assert r["bound_force_n"] == pytest.approx(4.5)
        assert out["evidence"]["recovery"]["override"]["acceptance"] == {
            "depth_m": D.ROLLOUT_ACCEPT_DEPTH_M,
            "force_factor": D.ROLLOUT_ACCEPT_FORCE_FACTOR}

    def test_a_rollout_predicted_contact_within_its_bounds_flies_on(self, scene):
        present, c, job = override_job(shown_pairs=[THUMB_CUBE], shown_objects=["red_cube"])
        io = SpyIO(present, windows=[window(), window([(*THUMB_CUBE, 3, 0.0014, 4.4)])])
        out = J.run_fly(job, io, scene=scene, env={}, rollout=fake_link({c.id: THUMB_ON_CUBE}))
        assert out["status"] == "moved", out.get("detail")
        cons = out["evidence"]["recovery"]["consequences"]
        assert cons["contacts"][0]["predicted"] is True

    def test_beyond_its_bound_it_stops(self, scene):
        present, c, job = override_job(shown_pairs=[THUMB_CUBE], shown_objects=["red_cube"])
        io = SpyIO(present, windows=[window(), window([(*THUMB_CUBE, 3, 0.0030, 4.4)])])
        out = J.run_fly(job, io, scene=scene, env={}, rollout=fake_link({c.id: THUMB_ON_CUBE}))
        assert out["status"] == "failed" and out["stop_reason"] == "contact"

    def test_without_the_bounds_the_same_contact_stopped_before_this_change(self, scene):
        # no rollout: the accepted set is the model's alone, as in #254
        present, _c, job = override_job()
        io = SpyIO(present, windows=[window(), window([(*THUMB_CUBE, 3, 0.0004, 3.0)])])
        out = J.run_fly(job, io, scene=scene, env={}, rollout=None)
        assert out["status"] == "failed" and out["stop_reason"] == "contact"

    def test_a_pair_the_card_did_not_show_sends_it_back_and_moves_nothing(self, scene):
        present, c, job = override_job(shown_pairs=[], shown_objects=["red_cube"])
        io = SpyIO(present)
        out = J.run_fly(job, io, scene=scene, env={}, rollout=fake_link({c.id: THUMB_ON_CUBE}))
        assert out["status"] == "failed"
        ev = out["evidence"]
        assert ev["reconfirm"] is True and ev["recovery_refused"] is True
        assert ev["new_prediction"]["pairs"] == [sorted(THUMB_CUBE)]
        assert ev["new_prediction"]["objects"] == []
        assert ev["rollout"]["available"]
        assert io.turn_ons == 0 and io.moves == [] and io.reads == 0   # the motors never came on
        assert ev["accepted_set"]                                      # the new card's pairs

    def test_a_moved_object_the_card_did_not_show_sends_it_back(self, scene):
        present, c, job = override_job(shown_pairs=[THUMB_CUBE], shown_objects=[])
        io = SpyIO(present)
        out = J.run_fly(job, io, scene=scene, env={}, rollout=fake_link({c.id: THUMB_ON_CUBE}))
        assert out["evidence"]["reconfirm"] is True
        assert out["evidence"]["new_prediction"]["objects"] == ["red_cube"]
        assert io.turn_ons == 0 and io.moves == []

    def test_a_contact_the_model_showed_is_not_new(self, scene):
        present, c, job = override_job(shown_pairs=[], shown_objects=["red_cube"],
                                       predicted=[THUMB_CUBE])
        io = SpyIO(present)
        out = J.run_fly(job, io, scene=scene, env={}, rollout=fake_link({c.id: THUMB_ON_CUBE}))
        assert not out["evidence"].get("reconfirm"), out.get("detail")
        assert io.turn_ons == 1

    def test_a_rollout_that_cannot_run_does_not_fly_the_override(self, scene):
        present, _c, job = override_job()
        io = SpyIO(present)
        out = J.run_fly(job, io, scene=scene, env={},
                        rollout=lambda req, t: {"ok": False, "error": "no link"})
        assert out["status"] == "failed" and "no link" in out["detail"]
        assert out["evidence"]["recovery_refused"] is True
        assert not out["evidence"].get("reconfirm")
        assert io.turn_ons == 0 and io.moves == []

    def test_the_overrides_own_rollout_refusals_do_not_stop_it(self, scene):
        # an override flies despite what its rollout would refuse (rules 1-3, 5):
        # it is the operator's choice; only the NEW prediction sends them back
        present, c, job = override_job(shown_pairs=[("r_forearm", "table_top")])
        io = SpyIO(present)
        out = J.run_fly(job, io, scene=scene, env={}, rollout=fake_link({c.id: PRESS}))
        assert out["status"] == "moved", out.get("detail")
        assert out["evidence"]["recovery"]["rollout"]["refused"] is True

    def test_a_proposal_flight_is_unchanged(self, scene):
        present, c, job = reseat_job()
        io = SpyIO(present)
        out = J.run_fly(job, io, scene=scene, env={},
                        rollout=fake_link({c.id: THUMB_ON_CUBE}))
        assert "reconfirm" not in out["evidence"] and "override" not in out["evidence"].get(
            "recovery", {})


# -- D1: the panel -------------------------------------------------------------------------------

from tests.unit.test_panel_learning import (jobs, learning, plan_now,  # noqa: E402,F401
                                            plans, svc)
import panel_recovery as PRC  # noqa: E402
from reachy_ai.tasks.recovery import override as OV  # noqa: E402


def _fresh_rollout(cid, pairs, displaced=()):
    """A rollout summary as a fresh rollout in the flight job would return it."""
    legs = [win([pair(*p, d, f) for p, d, f in pairs],
                objects=moved(0.004) if displaced else None)]
    return judge(cand(cid), result(win(), legs)).summary()


class TestPanelCard:
    def ready(self, svc):
        s, ex = svc
        learning(s)
        rid = plan_now(s)
        return s, ex, rid, s.get_one("s1", rid)

    def second_confirm(self, s, rid, cand_id):
        s.override("s1", {"recovery_id": rid, "action": "select"})
        s.wait_idle(10.0)
        return s.override("s1", {"recovery_id": rid, "action": "confirm",
                                 "confirm_text": OV.SECOND_CONFIRM_TEXT})

    def test_the_card_lists_the_accepted_pairs_with_their_source_and_the_bounds(self, svc):
        _s, _ex, _rid, card = self.ready(svc)
        o = card["override"]
        assert o["accepted_pairs"]
        assert {a["source"] for a in o["accepted_pairs"]} <= {"model", "rollout", "model+rollout"}
        assert o["acceptance"] == {"depth_m": D.ROLLOUT_ACCEPT_DEPTH_M,
                                   "force_factor": D.ROLLOUT_ACCEPT_FORCE_FACTOR}
        assert "reconfirms" in card and card["reconfirms"] == []

    def test_the_job_carries_what_the_card_showed(self, svc):
        s, ex, rid, card = self.ready(svc)
        code, _b = self.second_confirm(s, rid, card["override"]["id"])
        assert code == 202
        s.wait_idle(10.0)
        shown = jobs(ex, "recovery_fly")[0][1]["override"]["shown"]
        assert shown["pairs"] == [a["bodies"] for a in card["override"]["accepted_pairs"]]
        assert shown["objects"] == sorted((card["override"]["rollout"] or {})
                                          .get("displacement_mm") or {})

    def test_a_return_to_the_card_moves_nothing_records_nothing_and_asks_again(self, svc):
        s, ex, rid, card = self.ready(svc)
        cid = card["override"]["id"]
        fresh = _fresh_rollout(cid, [(THUMB_CUBE, 0.0005, 3.0)], displaced=True)
        ex.fly_result = {"status": "failed", "detail": "the fresh rollout predicts what "
                         "the card did not show, so nothing moved",
                         "evidence": {"recovery_refused": True, "reconfirm": True,
                                      "new_prediction": {"pairs": [sorted(THUMB_CUBE)],
                                                         "objects": ["red_cube"]},
                                      "accepted_set": RO.accepted_set([], fresh),
                                      "shown": {"pairs": [], "objects": []},
                                      "rollout": fresh}}
        code, _b = self.second_confirm(s, rid, cid)
        assert code == 202
        s.wait_idle(10.0)
        back = s.get_one("s1", rid)
        assert back["state"] == "ready"                       # back to the card, not "stopped"
        assert back["flights"] == [] and back["records"] == []   # no attempt was made
        assert back["override_confirmed"] is None
        assert [c for c in back["confirms"] if c.get("override")] == []
        assert len(back["reconfirms"]) == 1
        assert back["reconfirms"][0]["new_prediction"]["objects"] == ["red_cube"]
        # the card now shows the NEW prediction
        o = back["override"]
        if o["id"] == cid:
            assert o["rollout"]["state_sha256"] == fresh["state_sha256"]
            assert sorted(THUMB_CUBE) in [a["bodies"] for a in o["accepted_pairs"]]
            assert o["accepted_pairs"][-1]["source"] in ("rollout", "model+rollout", "model")
        # a new second confirm is needed, with the words, and then it carries the new card
        for text in ("", "yes"):
            with pytest.raises(PRC.RecoveryError):
                s.override("s1", {"recovery_id": rid, "action": "confirm",
                                  "confirm_text": text})
        ex.fly_result = {"status": "moved", "final_posture": "rest", "flown": ["x"],
                         "evidence": {"recovery": {"flight": {
                             "arrived": True, "stopped": False, "legs_flown": 1,
                             "legs_total": 1, "contacts": []}}}}
        if o["id"] == cid:
            code, _b = s.override("s1", {"recovery_id": rid, "action": "confirm",
                                         "confirm_text": OV.SECOND_CONFIRM_TEXT})
            assert code == 202
            s.wait_idle(10.0)
            job = jobs(ex, "recovery_fly")[-1][1]
            assert sorted(THUMB_CUBE) in job["override"]["shown"]["pairs"]
            assert "red_cube" in job["override"]["shown"]["objects"]
            assert s.get_one("s1", rid)["state"] == "done"

    def test_the_page_draws_the_accepted_pairs_and_the_return(self):
        import panel_recovery_page as PG
        assert "the flight accepts these contacts" in PG.SCRIPT
        assert "back to the card" in PG.SCRIPT


class TestPanelRecord:
    def test_the_flight_record_keeps_the_accepted_set_and_the_bounds(self, svc, tmp_path):
        import json
        from reachy_ai.experience.store import ExperienceStore
        s, ex = svc
        learning(s)
        rid = plan_now(s)
        card = s.get_one("s1", rid)
        acc = RO.accepted_set([], _fresh_rollout("x", [(THUMB_CUBE, 0.0005, 3.0)]))
        ex.fly_result["evidence"]["recovery"]["override"] = {
            "accepted_set": acc, "acceptance": RO.acceptance_bounds(),
            "shown": {"pairs": [sorted(THUMB_CUBE)], "objects": []}}
        s.override("s1", {"recovery_id": rid, "action": "select"})
        s.wait_idle(10.0)
        s.override("s1", {"recovery_id": rid, "action": "confirm",
                          "confirm_text": OV.SECOND_CONFIRM_TEXT})
        s.wait_idle(10.0)
        done = s.get_one("s1", rid)
        tid = done["records"][0]
        with ExperienceStore.open(str(tmp_path / "rec.db")) as store:
            spec = json.loads(store.get_trial(tid)["task_spec_json"])
        cons = spec["parameters"]["consequences"]
        assert cons["accepted_set"] == acc
        r = [a for a in cons["accepted_set"] if a["source"] == "rollout"][0]
        assert r["bound_depth_m"] == pytest.approx(0.0015) and r["bound_force_n"] == pytest.approx(4.5)
        assert cons["acceptance"] == {"depth_m": D.ROLLOUT_ACCEPT_DEPTH_M,
                                      "force_factor": D.ROLLOUT_ACCEPT_FORCE_FACTOR}
        assert cons["reconfirms"] == [] and card["override"]
