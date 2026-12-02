"""#248: the physics rollout of a recovery candidate's first legs, the client side.

The request (`rollout.request_for`), the refusal rules (a start contact that gets
worse, a new contact the rules do not allow, an object moved beyond
OBJECT_DRIFT_TOL, a rollout that did not cover its legs or could not run), the
flight's own verdict on the same windows (`flight.judge_recorded`), the ranking
(survivors by the rollout, then their order; the override's choices by objects
touched and moved, then the current keys), the plan (`plan_recovery`), the flight
job's second rollout before anything moves (`run_fly`), the panel, the record, and
the plumbing from the worker through the parent to the simulator link.

No simulator: windows are written by hand with known answers.  Every new guard has
a test that fails when it is switched off (`docs/reviews/2026-12-01-physics-
rollout/mutations/`).  Python 3.8 compatible.
"""

import copy
import json
import math
import os
import queue
import sys
import threading
import types

import pytest

_HERE = os.path.dirname(__file__)
for _p in ("../../src", "../../native_mujoco", "../../web", "."):
    _abs = os.path.join(_HERE, _p)
    if _abs not in sys.path:
        sys.path.insert(0, _abs)

np = pytest.importorskip("numpy")

from reachy_ai.experience.models import SimulatorIdentity  # noqa: E402
from reachy_ai.motion import rig_routes as R  # noqa: E402
from reachy_ai.tasks import recovery_defaults as D  # noqa: E402
from reachy_ai.tasks.recovery import candidates as CA  # noqa: E402
from reachy_ai.tasks.recovery import flight as FL  # noqa: E402
from reachy_ai.tasks.recovery import jobs as J  # noqa: E402
from reachy_ai.tasks.recovery import plan as PL  # noqa: E402
from reachy_ai.tasks.recovery import rollout as RO  # noqa: E402
from reachy_ai.tasks.recovery import wire as W  # noqa: E402
from reachy_ai.tasks.recovery.paths import PathPoint  # noqa: E402

from test_recovery_jobs import (FakeIK, FakeIO, IDENT, reseat_job,  # noqa: E402
                                scene)  # noqa: F401  (the fixture)

SIM = SimulatorIdentity(model_sha256="abc", backend_name="native_mujoco")
KW = dict(backend="mujoco-remote", identity=SIM, env={})


# -- hand-made windows ---------------------------------------------------------------

def pair(b1, b2, depth=0.0003, force=2.0, steps=10, last_force=None, last_depth=None):
    return {"body1": b1, "body2": b2, "steps": steps, "deepest_m": depth,
            "max_force_n": force, "min_dist_m": -depth,
            "last_force_n": force if last_force is None else last_force,
            "last_depth_m": depth if last_depth is None else last_depth}


OBJ = {"red_cube": [0.50, -0.20, 0.80], "soda_can": [0.40, 0.10, 0.80]}


def win(pairs=(), objects=None, joints=None, leg=0, pad=0.0, worst=0.4):
    return {"pairs": list(pairs), "pad_force_n": pad,
            "objects": copy.deepcopy(OBJ if objects is None else objects),
            "joints_deg": dict(R.PRESENT if joints is None else joints),
            "leg": leg, "seconds": 0.5, "worst_gross_error_deg": worst,
            "restreams": 0, "steps": 250}


def result(start, legs, *, cid="c", complete=True, stop=None):
    return {"id": cid, "start": start, "legs": legs, "complete": complete,
            "stop": stop, "legs_requested": len(legs), "sim_s": 3.1, "wall_s": 1.1,
            "steps": 1550, "timed_out": False, "stiffened": []}


def cand(cid="retreat:joint:PRESENT", *, route="", retreat=True, arrival="present"):
    return types.SimpleNamespace(id=cid, contact_route=route, is_retreat=retreat,
                                 arrival_posture=arrival, points=[])


def judge(c, res, **kw):
    return RO.judge(c, res, reply={"state_sha256": "s" * 64, "sim_step": 7}, **dict(KW, **kw))


def moved(dx):
    o = copy.deepcopy(OBJ)
    o["red_cube"] = [o["red_cube"][0] + dx, o["red_cube"][1], o["red_cube"][2]]
    return o


# -- the request -------------------------------------------------------------------

class TestRequest:
    def path(self):
        a = [float(R.REST[n]) for n in R.ARM7]
        b = list(a)
        b[0] -= 60.0                               # 60 deg: twelve 5-deg legs
        return [PathPoint(tuple(a), float(R.REST["r_gripper"])),
                PathPoint(tuple(b), float(R.REST["r_gripper"]))]

    def test_it_carries_the_first_ROLLOUT_LEGS_flight_legs_and_the_flight_rules(self):
        c = types.SimpleNamespace(id="x", points=self.path())
        req = RO.request_for([c])
        legs = FL.split_legs(c.points)
        assert len(legs) == 12 and D.ROLLOUT_LEGS == 6
        got = req["candidates"][0]["legs"]
        assert len(got) == D.ROLLOUT_LEGS
        for g, leg in zip(got, legs):
            assert g["seconds"] == pytest.approx(leg.seconds)
            assert g["pose"] == pytest.approx(leg.pose)
            assert set(g["pose"]) == set(R.R_JOINTS)
        assert req["track_tol_deg"] == R.TRACK_TOL
        assert req["gross_joints"] == list(R.GROSS_JOINTS)
        assert req["hold_s"] == D.ROLLOUT_HOLD_S
        assert req["max_sim_s"] == D.ROLLOUT_MAX_SIM_S
        assert req["budget_s"] == D.ROLLOUT_BUDGET_S
        assert (req["sample_period_s"], req["command_period_s"]) == (0.01, 0.02)

    def test_the_flight_constants_restated_here_are_the_flights(self):
        import inspect
        sig = inspect.signature(FL.RecoveryFlight.__init__).parameters
        assert sig["retries"].default == RO.FLIGHT_RETRIES
        assert sig["settle_pass_s"].default == RO.FLIGHT_SETTLE_PASS_S

    def test_the_bounds_are_the_protocols(self):
        import protocol as P
        assert RO.MAX_CANDIDATES == P.MAX_ROLLOUT_CANDIDATES
        assert D.ROLLOUT_LEGS <= P.MAX_ROLLOUT_LEGS
        assert D.ROLLOUT_MAX_SIM_S <= P.MAX_ROLLOUT_SIM_S
        assert D.ROLLOUT_BUDGET_S <= P.MAX_ROLLOUT_BUDGET_S
        P.validate_rollout(RO.request_for([types.SimpleNamespace(id="x",
                                                                 points=self.path())]))

    def test_the_timeout_covers_every_candidates_budget(self):
        c = types.SimpleNamespace(id="x", points=self.path())
        req = RO.request_for([c, c, c])
        assert RO.timeout_for(req) >= 3 * D.ROLLOUT_BUDGET_S

    def test_the_new_constants_are_recorded_in_force(self):
        v = D.values_in_force()
        for k in ("ROLLOUT_LEGS", "ROLLOUT_HOLD_S", "ROLLOUT_MAX_SIM_S", "ROLLOUT_BUDGET_S"):
            assert k in v


# -- rule 1: a start contact that gets worse -----------------------------------------

class TestStartContacts:
    def test_a_start_contact_pressed_harder_is_refused(self):
        # A1 seed 1 (#247): the forearm 5.09 N at the start, 16.6 N in leg 0
        st = win([pair("r_forearm", "table_top", 0.0002, 5.09)])
        v = judge(cand(), result(st, [win([pair("r_forearm", "table_top", 0.0002, 16.6)])]))
        assert v.refused and v.reasons[0]["rule"] == RO.RULE_START
        assert v.reasons[0]["pair"] == "r_forearm|table_top" and v.reasons[0]["leg"] == 0
        assert v.start_contacts[0]["increased_at_leg"] == 0

    def test_a_start_contact_pushed_deeper_is_refused(self):
        # A1 seed 5 (#247): the thumb 0.44 mm at the start, 1.06 mm later
        st = win([pair("r_gripper_thumb", "table_top", 0.00044, 0.5)])
        v = judge(cand(), result(st, [win([pair("r_gripper_thumb", "table_top", 0.00106, 0.4)])]))
        assert v.refused and v.reasons[0]["rule"] == RO.RULE_START

    def test_a_start_contact_that_eases_and_clears_passes(self):
        # from within the reseat radius of REST, where the flight's own strictly
        # separating start rule applies (rule 5, #248b, would refuse it otherwise)
        st = win([pair("r_forearm", "table_top", 0.0003, 5.0)], joints=R.REST)
        legs = [win([pair("r_forearm", "table_top", 0.0002, 3.0)], joints=R.REST, leg=0),
                win([], joints=R.REST, leg=1), win([], joints=R.REST, leg=2)]
        v = judge(cand(), result(st, legs))
        assert not v.refused, v.reasons
        assert v.start_contacts[0]["cleared_at_leg"] == 1
        assert v.start_force_relief_n == pytest.approx(5.0)

    def test_equal_to_the_start_is_not_an_increase(self):
        st = win([pair("r_forearm", "table_top", 0.0003, 5.0)])
        legs = [win([pair("r_forearm", "table_top", 0.0003, 5.0)], leg=0), win([], leg=1)]
        v = judge(cand(retreat=False), result(st, legs))
        assert not any(r["rule"] == RO.RULE_START for r in v.reasons)

    def test_a_start_contact_that_comes_back_after_clearing_is_a_new_contact(self):
        st = win([pair("r_gripper_thumb", "table_top", 0.0003, 1.0)])
        legs = [win([], leg=0), win([pair("r_gripper_thumb", "table_top", 0.0001, 0.5)], leg=1)]
        v = judge(cand(), result(st, legs))
        rules = [r["rule"] for r in v.reasons]
        assert RO.RULE_START not in rules and RO.RULE_NEW in rules
        assert v.new_contacts[0]["leg"] == 1


# -- rule 2: a new contact the rules do not allow ------------------------------------

class TestNewContacts:
    def test_a_new_contact_with_an_object_is_refused(self):
        legs = [win([pair("r_gripper_thumb", "red_cube", 0.0005, 3.0)], leg=0)]
        v = judge(cand(), result(win(), legs))
        assert v.refused and v.reasons[0]["rule"] == RO.RULE_NEW
        assert v.reasons[0]["pair"] == "r_gripper_thumb|red_cube"
        assert "no rule allows" in v.new_contacts[0]["why"]

    def test_a_new_contact_a_route_exception_allows_passes(self):
        # the forearm laid on the board at REST is LOWER_TO_REST's declared contact
        legs = [win([pair("r_forearm", "table_top", 0.0001, 1.0)], joints=R.REST, leg=0)]
        v = judge(cand(route="LOWER_TO_REST", arrival="rest"), result(win(joints=R.REST), legs))
        assert not v.refused, v.reasons

    def test_the_same_contact_mid_path_with_no_exception_is_refused(self):
        legs = [win([pair("r_forearm", "table_top", 0.0001, 1.0)], leg=0)]
        v = judge(cand(route="LOWER_TO_REST", arrival="rest"), result(win(), legs))
        assert v.refused and v.reasons[0]["rule"] == RO.RULE_NEW

    def test_one_reason_per_pair(self):
        legs = [win([pair("r_gripper_thumb", "red_cube")], leg=k) for k in range(3)]
        v = judge(cand(), result(win(), legs))
        assert [r["rule"] for r in v.reasons].count(RO.RULE_NEW) == 1


# -- rule 3: an object moved beyond the drift tolerance -----------------------------------

class TestObjects:
    def test_an_object_moved_beyond_the_tolerance_is_refused(self):
        legs = [win(objects=moved(R.OBJECT_DRIFT_TOL + 0.001), leg=0)]
        v = judge(cand(), result(win(), legs))
        assert any(r["rule"] == RO.RULE_OBJECT and r["pair"] == "red_cube" for r in v.reasons)
        assert v.max_displacement_m == pytest.approx(R.OBJECT_DRIFT_TOL + 0.001)

    def test_an_object_moved_within_the_tolerance_is_not_refused_by_rule_3(self):
        legs = [win(objects=moved(R.OBJECT_DRIFT_TOL - 0.001), leg=0)]
        v = judge(cand(), result(win(), legs))
        assert not any(r["rule"] == RO.RULE_OBJECT for r in v.reasons)
        # ... the flight would still stop on it (its 0.2 mm limit), and that is recorded
        assert v.predicted_flight_stop["reason"] == FL.STOP_OBJECT_MOVED

    def test_objects_touched_are_the_tracked_ones(self):
        legs = [win([pair("r_gripper_thumb", "red_cube"), pair("r_forearm", "board")], leg=0)]
        v = judge(cand(), result(win(), legs))
        assert v.object_contacts == ["red_cube"]


# -- rule 4: a rollout that did not cover its legs, or could not run ----------------------

class TestIncomplete:
    def test_a_rollout_cut_by_its_bound_is_refused(self):
        v = judge(cand(), result(win(), [win()], complete=False,
                                 stop={"reason": "sim_bound", "leg": 0, "detail": "bound"}))
        assert v.refused and v.reasons[0]["rule"] == RO.RULE_INCOMPLETE

    def test_a_leg_that_does_not_converge_is_the_flights_stop_and_rule_5_refuses_it(self):
        # #254 recorded it; since rule version 2 (#248b, decision D2) it is refused
        v = judge(cand(), result(win(), [win(worst=9.0)],
                                 stop={"reason": "not_converged", "leg": 0, "detail": "off"}))
        assert v.refused and [r["rule"] for r in v.reasons] == [RO.RULE_FLIGHT_STOP]
        assert v.predicted_flight_stop["reason"] == FL.STOP_NOT_CONVERGED

    def test_no_reply_a_failed_reply_and_a_missing_entry_refuse(self):
        c = cand()
        for reply in (None, {"ok": False, "error": "busy"}, {"ok": True, "candidates": []}):
            v = RO.judge_reply([c], reply, **KW)[c.id]
            assert v.refused and not v.available
            assert v.reasons[0]["rule"] == RO.RULE_INCOMPLETE

    def test_run_without_a_link_refuses_and_a_raising_link_refuses(self):
        c = types.SimpleNamespace(id="x", points=TestRequest().path(), contact_route="",
                                  is_retreat=True, arrival_posture="present")
        v, _m = RO.run([c], None, **KW)
        assert v["x"].refused and not v["x"].available

        def boom(_req, _t):
            raise RuntimeError("link down")
        v, _m = RO.run([c], boom, **KW)
        assert v["x"].refused and "link down" in v["x"].reasons[0]["detail"]

    def test_more_candidates_than_a_request_carries_are_refused_not_dropped(self):
        cs = [types.SimpleNamespace(id="c%d" % i, points=TestRequest().path(),
                                    contact_route="", is_retreat=True,
                                    arrival_posture="present")
              for i in range(RO.MAX_CANDIDATES + 2)]
        seen = []

        def link(req, _t):
            seen.append(len(req["candidates"]))
            return {"ok": True, "candidates": [result(win(), [win()], cid=x["id"])
                                               for x in req["candidates"]]}
        v, _m = RO.run(cs, link, **KW)
        assert seen == [RO.MAX_CANDIDATES] and len(v) == len(cs)
        assert v["c%d" % (RO.MAX_CANDIDATES + 1)].refused

    def test_a_clean_rollout_passes_and_records_its_hashes_and_times(self):
        v = judge(cand(), result(win(), [win(leg=0), win(leg=1)]))
        assert not v.refused and v.available and v.predicted_flight_stop is None
        s = v.summary()
        assert s["state_sha256"] == "s" * 64 and s["legs_rolled"] == 2
        assert s["wall_s"] == 1.1 and s["sim_s"] == 3.1
        assert s["rule_version"] == RO.ROLLOUT_RULE_VERSION
        json.dumps(v.to_dict())


# -- the flight's own verdict on recorded windows ------------------------------------------

class TestJudgeRecorded:
    def test_it_is_the_flights_verdict_and_judges_every_window(self):
        legs = [win([pair("r_gripper_thumb", "red_cube")], leg=0),
                win([pair("r_forearm", "board")], leg=1)]
        res = FL.judge_recorded(legs, start=win(), seconds=[0.5, 0.5], **KW)
        assert res.stopped and res.stop_reason == FL.STOP_CONTACT and res.legs_flown == 1
        assert len(res.contacts) == 2                  # it went on past the stop
        assert not res.arrived

    def test_the_pad_force_cap_is_the_flights(self):
        legs = [win(pad=50.0, leg=0)]
        res = FL.judge_recorded(legs, start=win(), seconds=[0.5], **KW)
        assert res.stop_reason == FL.STOP_FORCE

    def test_a_retreat_start_contact_that_does_not_strictly_fall_is_the_flights_stop(self):
        st = win([pair("r_forearm", "table_top", 0.0003, 5.0)], joints=R.REST)
        legs = [win([pair("r_forearm", "table_top", 0.0003, 5.0)], joints=R.REST, leg=0)]
        res = FL.judge_recorded(legs, start=st, seconds=[0.5], retreat=True, **KW)
        assert res.retreat_start_exemption["active"]
        assert res.stop_reason == FL.STOP_CONTACT

    def test_it_refuses_off_the_simulator(self):
        from reachy_ai.tasks.recovery import guard
        with pytest.raises(guard.RecoveryRefused):
            FL.judge_recorded([win()], start=win(), seconds=[0.5], backend="kinematic",
                              identity=SIM, env={})

    def test_it_never_moves(self):
        moves = []
        flight_cls = FL.RecoveryFlight
        orig = flight_cls.__init__

        def spy(self, **kw):
            mv = kw["move"]
            kw["move"] = lambda p, s: (moves.append(p), mv(p, s))
            orig(self, **kw)
        flight_cls.__init__ = spy
        try:
            FL.judge_recorded([win(leg=0), win(leg=1)], start=win(), seconds=[0.5, 0.5], **KW)
        finally:
            flight_cls.__init__ = orig
        assert moves == []


# -- the ranking ----------------------------------------------------------------------------

class TestRanking:
    def v(self, objects=(), disp=0.0, relief=0.0, available=True):
        v = RO.RolloutVerdict("x", available=available)
        v.object_contacts, v.max_displacement_m, v.start_force_relief_n = list(objects), disp, relief
        return v

    def test_fewest_objects_then_least_displacement_then_most_relief(self):
        a = self.v(objects=["red_cube"], disp=0.0)
        b = self.v(objects=[], disp=0.005)
        c = self.v(objects=[], disp=0.001)
        d = self.v(objects=[], disp=0.001, relief=4.0)
        order = sorted([a, b, c, d], key=lambda x: x.rank_key())
        assert order == [d, c, b, a]

    def test_noise_below_the_resolution_does_not_reorder(self):
        a = self.v(disp=0.00001, relief=0.01)
        b = self.v(disp=0.00002, relief=0.02)
        assert a.rank_key() == b.rank_key()

    def test_an_unavailable_rollout_ranks_last_and_the_summary_ranks_the_same(self):
        assert self.v(available=False).object_key() == (math.inf, math.inf)
        good = self.v(objects=["red_cube"], disp=0.0123)
        assert RO.object_key_of(good.summary()) == good.object_key()
        assert RO.object_key_of(None) == (math.inf, math.inf)
        assert RO.object_key_of(self.v(available=False).summary()) == (math.inf, math.inf)


# -- the plan -----------------------------------------------------------------------------

def fake_link(rules=None, record=None):
    """A rollout link that answers every candidate: clean, unless ``rules`` maps a
    candidate id (or a prefix) to the windows to give it."""
    rules = rules or {}

    def link(req, timeout_s):
        if record is not None:
            record.append((req, timeout_s))
        out = []
        for c in req["candidates"]:
            spec = next((v for k, v in rules.items() if c["id"].startswith(k)), None)
            start, legs = (win(), [win(leg=k) for k in range(len(c["legs"]))])
            if spec is not None:
                start, legs = spec
            out.append(result(start, legs, cid=c["id"]))
        return {"ok": True, "state_sha256": "h" * 64, "request_sha256": "r" * 64,
                "sim_step": 11, "wall_s": 0.5, "snapshot_ms": 1.9, "queued_s": 0.0,
                "candidates": out}
    return link


PRESS = (win([pair("r_forearm", "table_top", 0.0002, 5.0)]),
         [win([pair("r_forearm", "table_top", 0.0002, 16.0)])])
CUBE = (win(), [win([pair("r_gripper_thumb", "red_cube", 0.0005, 3.0)],
                    objects=moved(0.004))])


class TestPlan:
    def present(self):
        p = dict(R.REST_OUT)
        p["r_shoulder_pitch"] += 25.0
        return p

    def plan(self, scene, link, mode="normal", present=None, goal="present"):
        return PL.plan_recovery(present or self.present(), scene=scene,
                                trigger_code="RecoveryNeeded", needed_posture=goal,
                                solve=FakeIK([R.PRESENT[n] for n in R.ARM7]),
                                lift_steps_m=[0.05], mode=mode, rollout=link, **KW)

    def test_every_passing_candidate_is_rolled_out_and_carries_its_verdict(self, scene):
        calls = []
        rp = self.plan(scene, fake_link(record=calls))
        assert len(calls) == 1                      # one request, one snapshot
        rolled = {c["id"] for c in calls[0][0]["candidates"]}
        assert rp.proposals and {p.id for p in rp.proposals} <= rolled
        for p in rp.proposal_set["proposals"]:
            assert p["rollout"]["available"] and not p["rollout"]["refused"]
        assert rp.proposal_set["rollout"]["state_sha256"] == "h" * 64
        PL.assert_normal_set(rp.proposal_set)

    def test_a_refused_rollout_moves_the_candidate_to_refused_before_its_look(self, scene):
        base = self.plan(scene, fake_link())
        first = base.proposals[0].id
        rp = self.plan(scene, fake_link({first: PRESS}))
        assert first not in [p.id for p in rp.proposals]
        ref = [r for r in rp.proposal_set["refused"] if r["candidate"] == first]
        assert ref and ref[0]["failing_checks"][0]["rule"] == RO.RULE_START

    def test_without_a_link_answering_every_candidate_is_refused(self, scene):
        rp = self.plan(scene, lambda req, t: {"ok": False, "error": "no rollout here"})
        assert rp.proposals == []
        assert "rollout" in rp.proposal_set["refusal"]

    def test_survivors_are_ranked_by_the_rollout_first(self, scene):
        base = self.plan(scene, fake_link())
        ids = [p.id for p in base.proposals]
        assert len(ids) >= 2
        # the first one moves an object (within every rule), so it goes last
        rules = {ids[0]: (win(), [win(objects=moved(0.00015))])}   # under the flight's 0.2 mm stop
        rp = self.plan(scene, fake_link(rules))
        got = [p.id for p in rp.proposals]
        assert set(got) == set(ids) and got[-1] == ids[0], (ids, got)
        assert [p.rank for p in rp.proposals] == list(range(1, len(got) + 1))

    def test_without_a_rollout_the_plan_is_as_before(self, scene):
        rp = PL.plan_recovery(self.present(), scene=scene, trigger_code="RecoveryNeeded",
                              needed_posture="present",
                              solve=FakeIK([R.PRESENT[n] for n in R.ARM7]),
                              lift_steps_m=[0.05], **KW)
        assert "rollout" not in rp.proposal_set
        assert all("rollout" not in p for p in rp.proposal_set["proposals"])


class TestAllowance:
    """A REST re-seat's rollout is judged with its in-flight allowance, as its
    flight would be: the plan and the flight job hand it over."""

    def test_the_plan_hands_the_reseat_its_allowance(self, scene, monkeypatch):
        from reachy_ai.tasks.recovery import check as CK
        seen = {}
        monkeypatch.setattr(CK, "reseat_allowance", lambda chk, *a, **k: "ALLOW")
        real = RO.run

        def spy(cands, link, **kw):
            seen.update(kw.get("allowances") or {})
            return real(cands, link, **kw)
        monkeypatch.setattr(RO, "run", spy)
        present = dict(R.REST)
        present["r_shoulder_pitch"] -= 12.0          # a REST re-seat context
        PL.plan_recovery(present, scene=scene, trigger_code="RecoveryNeeded",
                         needed_posture="rest",
                         solve=FakeIK([R.PRESENT[n] for n in R.ARM7]),
                         lift_steps_m=[0.05], rollout=fake_link(), **KW)
        assert seen and all(v == "ALLOW" for v in seen.values())
        assert any(k.startswith("reseat") for k in seen)

    def test_the_flight_job_hands_it_over_too(self, scene, monkeypatch):
        seen = {}
        real = RO.run

        def spy(cands, link, **kw):
            seen.update(kw.get("allowances") or {})
            return real(cands, link, **kw)
        monkeypatch.setattr(RO, "run", spy)
        monkeypatch.setattr(J, "reseat_allowance", lambda *a, **k: "ALLOW")
        present, c, job = reseat_job()
        J.run_fly(job, FakeIO(present), scene=scene, env={}, rollout=fake_link())
        assert seen == {c.id: "ALLOW"}


class TestOverrideRanking:
    def stuck(self):
        p = dict(R.REST)
        p["r_shoulder_pitch"] += 35.0               # A2 seed 2: nothing passes
        return p

    def plan(self, scene, link):
        return PL.plan_recovery(self.stuck(), scene=scene, trigger_code="RecoveryNeeded",
                                needed_posture="rest",
                                solve=FakeIK([R.PRESENT[n] for n in R.ARM7]),
                                lift_steps_m=[0.05], mode="learning", rollout=link, **KW)

    def test_learning_mode_rolls_out_the_failing_candidates_too(self, scene):
        calls = []
        rp = self.plan(scene, fake_link(record=calls))
        rolled = {c["id"] for c in calls[0][0]["candidates"]}
        for c in rp.override_choices:
            assert c.candidate.id in rolled and c.rollout is not None
        PL.assert_learning_set(rp.proposal_set)

    def test_the_choices_rank_first_by_objects_touched_and_moved(self, scene):
        base = self.plan(scene, fake_link())
        ids = [c.candidate.id for c in base.override_choices]
        assert len(ids) >= 2
        # the current best touches and moves the cube: it drops below the others
        rp = self.plan(scene, fake_link({ids[0]: CUBE}))
        got = [c.candidate.id for c in rp.override_choices]
        assert got[0] != ids[0]
        assert ids[0] not in got[:1]
        key = [c.rollout.object_key() for c in rp.override_choices]
        assert key == sorted(key)

    def test_a_passing_candidate_refused_by_its_rollout_becomes_a_choice(self, scene):
        p = dict(R.REST_OUT)
        p["r_shoulder_pitch"] += 25.0
        base = PL.plan_recovery(p, scene=scene, trigger_code="RecoveryNeeded",
                                needed_posture="present",
                                solve=FakeIK([R.PRESENT[n] for n in R.ARM7]),
                                lift_steps_m=[0.05], mode="learning",
                                rollout=fake_link(), **KW)
        targets = [x for x in base.proposals if x.candidate.arrival_posture in ("present", "rest")]
        assert targets
        refuse_all = {x.id: PRESS for x in base.proposals}
        rp = PL.plan_recovery(p, scene=scene, trigger_code="RecoveryNeeded",
                              needed_posture="present",
                              solve=FakeIK([R.PRESENT[n] for n in R.ARM7]),
                              lift_steps_m=[0.05], mode="learning",
                              rollout=fake_link(refuse_all), **KW)
        assert rp.proposals == []
        by = {c.candidate.id: c for c in rp.override_choices}
        hit = [by[x.id] for x in targets if x.id in by]
        assert hit and all("rollout" in c.failed_by for c in hit)
        assert all(any(f["rule"] == RO.RULE_START for f in c.failing) for c in hit)
        assert rp.proposal_set["override_available"]


# -- the flight job: rolled out again before anything moves ------------------------------------

class TestRunFly:
    def test_a_refusing_rollout_stops_the_flight_before_anything_moves(self, scene):
        present, c, job = reseat_job()
        io = FakeIO(present)
        out = J.run_fly(job, io, scene=scene, rollout=fake_link({c.id: PRESS}), env={})
        assert out["status"] == "failed" and out["evidence"]["rollout_refused"]
        assert io.moves == [] and io.reads == 0
        assert out["evidence"]["rollout"]["refused"]

    def test_a_rollout_that_cannot_run_stops_it_too(self, scene):
        present, _c, job = reseat_job()
        io = FakeIO(present)
        out = J.run_fly(job, io, scene=scene, env={},
                        rollout=lambda req, t: {"ok": False, "error": "no link"})
        assert out["status"] == "failed" and io.moves == []
        assert "no link" in out["detail"]

    def test_a_passing_rollout_flies_and_is_kept_in_the_evidence(self, scene):
        present, _c, job = reseat_job()
        io = FakeIO(present)
        calls = []
        out = J.run_fly(job, io, scene=scene, env={}, rollout=fake_link(record=calls))
        assert len(calls) == 1 and len(calls[0][0]["candidates"]) == 1
        assert io.moves                                  # it flew
        assert out["evidence"]["recovery"]["rollout"]["available"]

    def test_the_rollout_runs_after_the_board_recheck(self, scene):
        present, _c, job = reseat_job()
        io = FakeIO(present)
        moved_arm = dict(present)
        moved_arm["r_elbow_pitch"] += W.START_TOLERANCE_DEG + 5
        io.joints.update(moved_arm)
        calls = []
        out = J.run_fly(job, io, scene=scene, env={}, rollout=fake_link(record=calls))
        assert out["status"] == "failed" and calls == []  # stale plan: no rollout asked


# -- the record --------------------------------------------------------------------------

class TestRecord:
    def test_the_spec_keeps_both_rollouts(self):
        from reachy_ai.tasks.recovery import records as RC
        present, c, _job = reseat_job()
        prop = {"id": c.id, "strategy": c.strategy, "target": c.target,
                "arrival_posture": c.arrival_posture, "checks": {}, "kind": "reseat"}
        v = judge(cand(), result(win(), [win()])).summary()
        spec = RC.build_recovery_spec(
            trigger_code="RecoveryNeeded", trigger_text="", present=present,
            scene_name="s", scene_revision="", proposal=prop, flight={},
            rollout={"plan": v, "before_flight": v})
        assert spec.parameters["rollout"]["plan"]["state_sha256"] == "s" * 64
        assert spec.parameters["rollout"]["before_flight"]["legs_rolled"] == 1


# -- the panel --------------------------------------------------------------------------

class TestPanel:
    def choice(self, cid, objects=(), disp_mm=0.0, failing=1, available=True):
        v = RO.RolloutVerdict(cid, available=available)
        v.object_contacts, v.max_displacement_m = list(objects), disp_mm / 1000.0
        return {"id": cid, "arrival_posture": "rest", "failing_count": failing,
                "worst_violation_mm": 0.0, "path_summary": {"swept_joint_deg": 10.0},
                "rollout": v.summary()}

    def test_the_override_choice_is_the_one_touching_the_fewest_objects(self):
        import panel_recovery as PR
        rec = types.SimpleNamespace(
            proposal_set={"override": {"choices": [
                self.choice("a", objects=["red_cube"], failing=1),
                self.choice("b", objects=[], disp_mm=0.0, failing=3),
                self.choice("c", available=False, failing=0)]}, "proposals": []},
            looks={}, wires={"a": {}, "b": {}, "c": {}}, goal="rest")
        svc = PR.RecoveryService.__new__(PR.RecoveryService)
        choice, why = svc._override_choice(rec)
        assert choice["id"] == "b", why
        ranked, _ = svc._override_ranked(rec)
        assert [c["id"] for c in ranked] == ["b", "a", "c"]

    def test_the_learning_card_shows_the_whole_ranking(self):
        import panel_recovery as PR
        src = open(PR.__file__).read()
        assert '"override_ranking": [{' in src
        assert '"rollout_rank_key": (c.get("rollout") or {}).get("rank_key")' in src

    def test_the_page_shows_the_rollout(self):
        import panel_recovery_page as PG
        assert "function rolloutLine" in PG.SCRIPT
        assert PG.SCRIPT.count("rolloutLine(") >= 4


# -- the plumbing: worker -> parent -> simulator link ------------------------------------------

class TestPlumbing:
    def test_the_worker_channel_matches_its_reply_and_times_out(self):
        import recovery_jobs as RJ
        ch = RJ.RolloutChannel()
        assert ch.request({}, 0.1)["ok"] is False          # unbound: said, not silent
        sent = []

        def send(**m):
            sent.append(m)
            seq = m["rollout"]["seq"]
            ch.put({"seq": seq - 1, "result": {"ok": True, "stale": True}})
            ch.put({"seq": seq, "result": {"ok": True, "n": seq}})
        ch.bind(send)
        out = ch.request({"candidates": []}, 1.0)
        assert out == {"ok": True, "n": 1} and sent[0]["rollout"]["timeout_s"] == 1.0
        ch.bind(lambda **m: None)                          # nobody answers
        t0 = __import__("time").monotonic()
        assert ch.request({"candidates": []}, 0.05) is None
        assert __import__("time").monotonic() - t0 < 10.0

    def test_the_worker_dispatches_a_rollout_reply_and_binds_the_channel(self):
        src = open(os.path.join(_HERE, "../../web/motion_worker.py")).read()
        assert "RJ.ROLLOUT.put(message[\"rollout_reply\"])" in src
        assert "RJ.ROLLOUT.bind(send)" in src
        rj = open(os.path.join(_HERE, "../../web/recovery_jobs.py")).read()
        assert rj.count("rollout=ROLLOUT.request") == 2      # plan and fly

    def test_the_parent_answers_a_rollout_line(self):
        import panel_executor as PE

        class Proc:
            def __init__(self):
                self.stdin = types.SimpleNamespace(lines=[], write=None, flush=lambda: None)
                self.stdin.write = self.stdin.lines.append
        w = PE.MotionWorker.__new__(PE.MotionWorker)
        w._write_lock = threading.Lock()
        w._proc = Proc()
        w._answer_rollout({"seq": 3, "request": {"x": 1}, "timeout_s": 2.0},
                          lambda r: {"ok": True, "got": r["request"]})
        reply = json.loads(w._proc.stdin.lines[0])["rollout_reply"]
        assert reply == {"seq": 3, "result": {"ok": True, "got": {"x": 1}}}
        w._proc.stdin.lines.clear()
        w._answer_rollout({"seq": 4}, None)
        reply = json.loads(w._proc.stdin.lines[0])["rollout_reply"]
        assert reply["result"]["ok"] is False

        def boom(_r):
            raise RuntimeError("x")
        w._proc.stdin.lines.clear()
        w._answer_rollout({"seq": 5}, boom)
        assert json.loads(w._proc.stdin.lines[0])["rollout_reply"]["result"]["ok"] is False

    def test_the_executor_asks_the_link_and_refuses_without_the_capability(self):
        import panel_executor as PE
        ex = PE.SimulatorExecutor.__new__(PE.SimulatorExecutor)
        asked = []
        ex._link = types.SimpleNamespace(
            supports_rollout=True,
            rollout=lambda req, timeout_s: asked.append((req, timeout_s)) or {"ok": True})
        assert ex._rollout_answer({"request": {"a": 1}, "timeout_s": 999.0}) == {"ok": True}
        assert asked[0][1] == PE.ROLLOUT_TIMEOUT_MAX_S
        ex._link = types.SimpleNamespace(supports_rollout=False)
        assert ex._rollout_answer({"request": {}})["ok"] is False
        ex._link = None
        assert ex._rollout_answer({"request": {}})["ok"] is False

    def test_the_link_sends_a_rollout_and_routes_its_reply(self):
        import panel_sim_link as SL
        link = SL.SimLink.__new__(SL.SimLink)
        link._server_capabilities = {}
        assert link.rollout({"candidates": []})["ok"] is False
        link._server_capabilities = {"rollout": {"version": 1}}
        sent = []

        def req(msg, timeout_s):
            sent.append(msg)
            return True, {"type": "rollout_result", "ok": True, "candidates": []}
        link._request_until = req
        out = link.rollout({"candidates": [], "type": "x", "request_id": "y"}, timeout_s=3.0)
        assert out["ok"] and sent[0]["type"] == "rollout" and "request_id" not in sent[0]
        link._request_until = lambda m, t: (True, {"type": "error", "error": "nope"})
        assert link.rollout({"candidates": []})["error"] == "nope"
        src = open(os.path.join(_HERE, "../../web/panel_sim_link.py")).read()
        assert '"rollout_result"' in src
