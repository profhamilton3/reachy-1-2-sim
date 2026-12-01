"""#213 stage B: the recovery jobs the motion worker runs (design note §2.4-§2.5,
§3, §8) -- the commanded-history recording, the monitor window as the flight's
observation, the wire form of a candidate, `run_plan` and `run_fly`.

No SDK, no simulator: a scripted arm and a scripted monitor.  The stop paths are
asserted to FAIL when their guard is switched off (see the mutation tests at the
end).  Python 3.8 compatible.
"""

import copy
import os
import sys

import pytest

_HERE = os.path.dirname(__file__)
for _p in ("../../src", "../../native_mujoco", "."):
    _abs = os.path.join(_HERE, _p)
    if _abs not in sys.path:
        sys.path.insert(0, _abs)

np = pytest.importorskip("numpy")

from reachy_ai.experience.models import SimulatorIdentity  # noqa: E402
from reachy_ai.motion import rig_routes as R  # noqa: E402
from reachy_ai.scene.awareness import SceneModel  # noqa: E402
from reachy_ai.tasks import recovery_defaults as D  # noqa: E402
from reachy_ai.tasks.recovery import candidates as CA  # noqa: E402
from reachy_ai.tasks.recovery import flight as FL  # noqa: E402
from reachy_ai.tasks.recovery import history as H  # noqa: E402
from reachy_ai.tasks.recovery import jobs as J  # noqa: E402
from reachy_ai.tasks.recovery import monitor as MON  # noqa: E402
from reachy_ai.tasks.recovery import reseat as RS  # noqa: E402
from reachy_ai.tasks.recovery import wire as W  # noqa: E402

SCENE = os.path.join(_HERE, "../../scenes/FWDCenterLabSivaPool.yaml")
IDENT = {"model_sha256": "abc", "scene_sha256": "", "backend_name": "native_mujoco"}


@pytest.fixture(scope="module")
def scene():
    return SceneModel.from_yaml(SCENE)


def window(pairs=(), ok=True, monitoring=True, age=0.05, paused=False, pad=0.0):
    return {"type": "contact_window", "ok": ok, "monitoring": monitoring,
            "age_s": age, "paused": paused, "pad_force_n": pad, "objects": {},
            "pairs": [{"body1": a, "body2": b, "steps": s, "deepest_m": d,
                       "max_force_n": f} for (a, b, s, d, f) in pairs],
            "input_source": "sim_truth"}


class FakeIO(J.FlyIO):
    """An arm that goes where it is told, and a scripted monitor."""

    def __init__(self, start, windows=None, motors=True):
        self.joints = {n: float(start[n]) for n in R.R_JOINTS}
        self.windows = list(windows or [])
        self.reads = 0
        self.moves = []
        self.motors = motors
        self.lowered = 0

    def present(self):
        return dict(self.joints)

    def move(self, pose, seconds):
        self.moves.append((dict(pose), seconds))
        for n, v in pose.items():
            self.joints[n] = float(v)

    def monitor_read(self):
        self.reads += 1
        return self.windows.pop(0) if self.windows else window()

    def turn_on(self):
        return self.motors

    def lower_to_rest(self, should_abort, on_phase, move):
        self.lowered += 1
        for pose in (R.REST_OUT, R.REST):
            move(dict(pose), 1.0)
        return ["LOWER_TO_REST"]


def reseat_job(delta=-12.0, **extra):
    present = dict(R.REST)
    present["r_shoulder_pitch"] += delta
    plan, _ = RS.reseat_plan(present)
    cand = CA.reseat_candidate(plan)
    job = {"backend": "mujoco-remote", "identity": IDENT,
           "candidate": W.candidate_to_wire(cand), "then": [], "live": {}}
    job.update(extra)
    return present, cand, job


# -- the commanded history ---------------------------------------------------------

class TestHistory:
    def q(self, d=0.0):
        return [float(R.REST[n]) + d for n in R.ARM7]

    def test_a_repeated_pose_is_one_point_and_small_steps_are_dropped(self):
        h = H.CommandHistory()
        h.record(self.q())
        h.record(self.q(0.1))                  # under MIN_STEP_DEG
        h.record(self.q(2.0))
        assert len(h) == 2

    def test_it_is_bounded_and_says_what_it_dropped(self):
        h = H.CommandHistory(max_points=10)
        for k in range(50):
            h.record(self.q(k * 1.0))
        assert len(h) <= 10
        assert h.as_input()["dropped"] > 0

    def test_the_checked_mark_is_where_the_arm_was_last_known_good(self):
        h = H.CommandHistory()
        h.record(self.q())
        h.record(self.q(3.0))
        h.mark_checked()
        h.record(self.q(9.0))
        out = h.as_input()
        assert out["last_checked_index"] == 1
        assert len(out["joints"]) == 3

    def test_an_empty_history_is_an_empty_input(self):
        out = H.CommandHistory().as_input()
        assert out["joints"] == [] or out["joints"] is None or len(out["joints"]) == 0


# -- the monitor window as the flight's observation ----------------------------------

class TestObservation:
    def test_a_window_becomes_contacts_with_their_forces(self):
        obs = MON.observation_from_window(window(
            [("r_forearm", "table_top", 12, 0.0004, 7.5)], pad=1.5))
        assert obs.stale_reason is None
        assert obs.pad_force_n == 1.5
        c = obs.contacts[0]
        assert (c.sample.body1, c.sample.body2) == ("r_forearm", "table_top")
        assert c.sample.samples == 12 and c.max_force_n == 7.5

    @pytest.mark.parametrize("reply", [
        None, {"ok": False, "error": "not monitoring"},
        {"ok": True, "monitoring": False}, "garbage"])
    def test_no_window_is_stale_feedback_not_silence(self, reply):
        obs = MON.observation_from_window(reply)
        assert obs.stale_reason and obs.age_s > 1e6

    def test_a_paused_simulation_is_stale(self):
        assert MON.observation_from_window(window(paused=True)).stale_reason

    def test_bad_numbers_never_become_forces(self):
        reply = window([("r_forearm", "table_top", "x", float("nan"), float("inf"))])
        c = MON.observation_from_window(reply).contacts[0]
        assert c.max_force_n == 0.0 and c.sample.deepest_m == 0.0


# -- the wire form -------------------------------------------------------------------

class TestWire:
    def test_a_candidate_round_trips(self):
        _present, cand, _job = reseat_job()
        back = W.candidate_from_wire(W.candidate_to_wire(cand))
        assert back.id == cand.id and back.contact_route == cand.contact_route
        assert len(back.points) == len(cand.points)
        assert back.points[0].joints == pytest.approx(cand.points[0].joints, abs=1e-4)

    @pytest.mark.parametrize("break_it", [
        lambda d: d.update(points=[]),
        lambda d: d.update(kind="teleport"),
        lambda d: d.update(arrival_posture="somewhere"),
        lambda d: d["points"][0].update(joints=[float("nan")] * 7),
        lambda d: d["points"][0].update(joints=[0.0] * 6),
        lambda d: d.update(offset=[0.0] * 3),
        lambda d: d.update(tail_start=99),
        lambda d: d.update(points=d["points"] * 400),
        lambda d: d.update(parameters={"x": "y" * 100000})])
    def test_a_bad_wire_is_refused(self, break_it):
        _p, cand, _j = reseat_job()
        d = copy.deepcopy(W.candidate_to_wire(cand))
        break_it(d)
        with pytest.raises(W.WireError):
            W.candidate_from_wire(d)

    def test_the_arm_must_still_be_at_the_start(self):
        present, cand, _job = reseat_job()
        assert W.arm_matches_start(present, cand)[0]
        moved = dict(present)
        moved["r_elbow_pitch"] += W.START_TOLERANCE_DEG + 3
        assert not W.arm_matches_start(moved, cand)[0]


# -- N4: every job is refused off the simulator ----------------------------------------

class TestGuard:
    @pytest.mark.parametrize("backend", ["kinematic", "physical", "", None, "fixture"])
    def test_run_fly_refuses_first(self, scene, backend):
        present, _c, job = reseat_job()
        job["backend"] = backend
        io = FakeIO(present)
        out = J.run_fly(job, io, scene=scene)
        assert out["status"] == "failed" and out["evidence"]["recovery_refused"]
        assert io.moves == [] and io.reads == 0

    def test_run_fly_refuses_a_job_with_no_identity(self, scene):
        present, _c, job = reseat_job()
        job.pop("identity")
        io = FakeIO(present)
        assert J.run_fly(job, io, scene=scene)["status"] == "failed"
        assert io.moves == []

    @pytest.mark.parametrize("backend", ["kinematic", "physical", "", None])
    def test_run_plan_refuses_first(self, scene, backend):
        called = []
        out = J.run_plan({"backend": backend, "identity": IDENT},
                         present=dict(R.REST), neck=None, scene=scene,
                         solve=lambda *a, **k: called.append(1))
        assert out["status"] == "failed" and not called

    def test_physical_motion_flag_refuses(self, scene):
        present, _c, job = reseat_job()
        io = FakeIO(present)
        out = J.run_fly(job, io, scene=scene, env={"REACHY_ENABLE_MOTION": "true"})
        assert out["status"] == "failed" and io.moves == []


# -- run_fly --------------------------------------------------------------------------

class TestRunFly:
    def test_a_checked_re_seat_arrives_at_rest(self, scene):
        present, _c, job = reseat_job()
        io = FakeIO(present)
        out = J.run_fly(job, io, scene=scene)
        assert out["status"] == "moved", out
        assert out["final_posture"] == "rest"
        assert io.reads >= len(io.moves)       # every leg is observed
        ev = out["evidence"]["recovery"]
        assert ev["input_source"] == "sim_truth"
        assert ev["allowance"] is not None     # RESEAT_REST carries its allowance
        assert ev["flight"]["arrived"]

    def test_the_motors_must_come_on(self, scene):
        present, _c, job = reseat_job()
        io = FakeIO(present, motors=False)
        out = J.run_fly(job, io, scene=scene)
        assert out["status"] == "failed" and io.moves == []

    def test_a_stale_plan_is_refused_without_moving(self, scene):
        present, _c, job = reseat_job()
        moved = dict(present)
        moved["r_elbow_pitch"] += 10.0
        io = FakeIO(moved)
        out = J.run_fly(job, io, scene=scene)
        assert out["status"] == "failed" and out["evidence"]["stale_plan"]
        assert io.moves == []

    def test_a_changed_board_is_refused_by_the_recheck(self, scene):
        """The path is checked AGAIN against the live poses at confirm time: a
        can now standing where the forearm lies refuses the flight, nothing
        moved."""
        present, _c, job = reseat_job()
        job["live"] = {"soda_can": [0.3, -0.2, 0.8]}
        io = FakeIO(present)
        out = J.run_fly(job, io, scene=scene)
        assert out["status"] == "failed" and out["evidence"]["board_changed"]
        assert io.moves == [] and "no longer passes" in out["detail"]

    def test_a_cancel_stops_and_holds(self, scene):
        present, _c, job = reseat_job(-20.0)
        io = FakeIO(present)
        out = J.run_fly(job, io, scene=scene, should_abort=lambda: len(io.moves) >= 1)
        assert out["status"] == "cancelled"
        assert out["evidence"]["recovery"]["flight"]["stop_reason"] == FL.STOP_ABORT

    def test_an_unknown_follow_on_is_refused(self, scene):
        present, _c, job = reseat_job(then=["FLY_AWAY"])
        io = FakeIO(present)
        assert J.run_fly(job, io, scene=scene)["status"] == "failed"
        assert io.moves == []

    def present_candidate(self):
        """A short path that ends at PRESENT, from a pose near it."""
        from reachy_ai.tasks.recovery import paths as P
        start = dict(R.PRESENT)
        start["r_elbow_pitch"] += 6.0
        cand = P.Candidate(
            id="retreat:joint:PRESENT", kind="joint", strategy="retreat:joint",
            target="PRESENT", arrival_posture="present", contact_route="",
            points=[P.point_from_pose(start, "start"),
                    P.point_from_pose(R.PRESENT, "PRESENT")])
        return start, cand

    def follow_job(self, cand, then):
        return {"backend": "mujoco-remote", "identity": IDENT, "scene": "x",
                "candidate": W.candidate_to_wire(cand), "then": then, "live": {}}

    def test_without_a_follow_on_the_arm_stays_at_present(self, scene):
        start, cand = self.present_candidate()
        io = FakeIO(start)
        out = J.run_fly(self.follow_job(cand, []), io, scene=scene)
        assert out["status"] == "moved", out
        assert out["final_posture"] == "present" and io.lowered == 0

    def test_the_follow_on_lowers_to_rest_and_judges_what_the_monitor_saw(self, scene):
        start, cand = self.present_candidate()
        io = FakeIO(start)
        out = J.run_fly(self.follow_job(cand, ["LOWER_TO_REST"]), io, scene=scene,
                        route_check=lambda route, name: (True, ""))
        assert out["status"] == "moved", out
        assert io.lowered == 1 and out["final_posture"] == "rest"
        follow = out["evidence"]["recovery"]["follow_on"]
        assert follow["ok"] and follow["route"] == "LOWER_TO_REST"
        assert out["flown"] == ["retreat:joint:PRESENT", "LOWER_TO_REST"]

    def test_a_refused_route_check_stops_before_lowering(self, scene):
        start, cand = self.present_candidate()
        io = FakeIO(start)
        out = J.run_fly(self.follow_job(cand, ["LOWER_TO_REST"]), io, scene=scene,
                        route_check=lambda route, name: (False, "route not valid here"))
        assert out["status"] == "failed" and io.lowered == 0
        assert "route not valid here" in out["detail"]
        assert out["final_posture"] == "present"

    def test_a_footprint_too_close_stops_before_lowering(self, scene):
        start, cand = self.present_candidate()
        io = FakeIO(start)
        out = J.run_fly(self.follow_job(cand, ["LOWER_TO_REST"]), io, scene=scene,
                        route_check=lambda r, n: (True, ""),
                        footprint=lambda live: R.FOOTPRINT_MARGIN - 0.004)
        assert out["status"] == "failed" and io.lowered == 0


# -- the stop paths of the flight, fed by the monitor window ---------------------------

class TestStops:
    def baseline_force(self):
        from reachy_ai.tasks.recovery import baseline as B
        return B.load_baseline()

    def test_a_force_over_the_cap_stops_the_flight_and_holds(self, scene):
        present, _c, job = reseat_job()
        base = self.baseline_force()
        cap = base.cap_n("r_forearm")
        io = FakeIO(present, windows=[window(), window(
            [("r_forearm", "table_top", 20, 0.0003, cap * 1.5)])])
        out = J.run_fly(job, io, scene=scene, baseline=base)
        assert out["status"] == "failed"
        fl = out["evidence"]["recovery"]["flight"]
        assert fl["stopped"] and fl["stop_reason"] == FL.STOP_CONTACT
        assert "over its cap" in out["detail"]
        assert len(io.moves) < 2 + 3          # held; no further legs

    def test_a_force_under_the_cap_flies_on(self, scene):
        present, _c, job = reseat_job()
        base = self.baseline_force()
        io = FakeIO(present, windows=[window(
            [("r_forearm", "table_top", 20, 0.0003, base.cap_n("r_forearm") * 0.9)])])
        out = J.run_fly(job, io, scene=scene, baseline=base)
        assert out["status"] == "moved", out

    def test_a_missing_window_stops_the_flight(self, scene):
        present, _c, job = reseat_job()
        io = FakeIO(present, windows=[{"ok": False, "error": "x"}])
        out = J.run_fly(job, io, scene=scene)
        assert out["status"] == "failed"
        fl = out["evidence"]["recovery"]["flight"]
        assert fl["stopped"] and fl["stop_reason"] == FL.STOP_STALE
        assert io.moves == []                    # not one leg without feedback

    def test_a_stale_window_stops_the_flight(self, scene):
        present, _c, job = reseat_job()
        io = FakeIO(present, windows=[window(age=30.0)])
        out = J.run_fly(job, io, scene=scene)
        assert out["status"] == "failed" and io.moves == []
        assert out["evidence"]["recovery"]["flight"]["stop_reason"] == FL.STOP_STALE

    def test_a_contact_that_no_route_allows_stops_the_flight(self, scene):
        present, _c, job = reseat_job()
        io = FakeIO(present, windows=[window(), window([("r_forearm", "soda_can", 4, 0.002, 1.0)])])
        out = J.run_fly(job, io, scene=scene)
        assert out["status"] == "failed"
        assert out["evidence"]["recovery"]["flight"]["stopped"]
        fl = out["evidence"]["recovery"]["flight"]
        assert fl["stopped"] and fl["stop_reason"] == FL.STOP_CONTACT


# -- run_plan ---------------------------------------------------------------------------

class FakeIK:
    def __init__(self, answer):
        self.answer = list(answer)

    def __call__(self, xyz, **kw):
        return list(self.answer)


class TestRunPlan:
    def job(self, **extra):
        j = {"backend": "mujoco-remote", "identity": IDENT,
             "trigger": {"code": "RecoveryNeeded", "text": "stuck"},
             "needed_posture": "present", "live": {}}
        j.update(extra)
        return j

    def present(self):
        p = dict(R.REST_OUT)
        p["r_shoulder_pitch"] += 25.0
        return p

    def test_a_plan_carries_the_set_the_wires_and_the_look_points(self, scene):
        out = J.run_plan(self.job(lift_steps_m=[0.05]), present=self.present(), neck=None,
                         scene=scene, solve=FakeIK([R.PRESENT[n] for n in R.ARM7]))
        assert out["status"] == "planned"
        rec = out["recovery"]
        ids = [p["id"] for p in rec["proposal_set"]["proposals"]]
        assert ids and set(ids) == set(rec["wires"]) == set(rec["look_points"])
        assert rec["history_used"] is False
        first = rec["look_points"][ids[0]]
        assert first["total"] >= 0 and "poses" in first
        for pose in first["poses"]:
            assert len(pose["points"]) <= J.MAX_SWEPT_POINTS
        # every wire a worker could be handed back decodes
        for w in rec["wires"].values():
            W.candidate_from_wire(w)
        assert rec["proposal_set"]["mode"] == "normal"

    def test_the_commanded_history_enables_the_reverse_candidate(self, scene):
        present = self.present()
        hist = H.CommandHistory()
        for d in (0.0, 5.0, 10.0, 15.0, 20.0, 25.0):
            q = [float(R.REST_OUT[n]) for n in R.ARM7]
            q[0] += d
            hist.record(q)
        hist.mark_checked()
        out = J.run_plan(self.job(history=hist.as_input(), lift_steps_m=[0.05]),
                         present=present, neck=None, scene=scene,
                         solve=FakeIK([R.PRESENT[n] for n in R.ARM7]))
        assert out["recovery"]["history_used"] is True

    def test_without_a_history_the_reverse_is_refused_with_its_reason(self, scene):
        out = J.run_plan(self.job(lift_steps_m=[0.05]), present=self.present(), neck=None,
                         scene=scene, solve=FakeIK([R.PRESENT[n] for n in R.ARM7]))
        refused = {r["candidate"]: r["reason"]
                   for r in out["recovery"]["proposal_set"]["refused"]}
        assert refused["retreat:reverse:PRESENT"] == "no commanded history recorded"


# -- the look decision across the process boundary -------------------------------------------

class TestLookDecisionFromSummary:
    from reachy_ai.tasks.recovery import look as _L

    def graded(self, seen):
        return [{"name": self._L.point_name(i), "seen": bool(v)} for i, v in enumerate(seen)]

    def test_every_point_seen_proceeds(self):
        d = self._L.look_decision_from_summary(4, 1, 0, 0, [self.graded([1, 1, 1, 1])])
        assert d.action == self._L.PROCEED and d.coverage_fraction == 1.0

    def test_unseen_with_a_pose_left_asks_for_the_next_pose(self):
        d = self._L.look_decision_from_summary(4, 2, 0, 0, [self.graded([1, 1, 0, 1])])
        assert d.action == self._L.NEXT_POSE and d.next_pose == 1 and len(d.unseen) == 1

    def test_unseen_with_no_pose_left_refuses_and_unseen_is_not_free(self):
        d = self._L.look_decision_from_summary(4, 1, 0, 0, [self.graded([1, 1, 0, 1])])
        assert d.action == self._L.REFUSE and d.coverage_fraction == 0.75

    def test_a_point_no_pose_frames_refuses_outright(self):
        d = self._L.look_decision_from_summary(4, 1, 1, 0, [self.graded([1, 1, 1, 1])])
        assert d.action == self._L.REFUSE

    def test_a_point_never_graded_is_unseen(self):
        d = self._L.look_decision_from_summary(4, 1, 0, 0, [self.graded([1, 1])])
        assert d.action == self._L.REFUSE and len(d.unseen) == 2

    @pytest.mark.parametrize("grades,n_poses", [
        ([[1, 1, 1, 1]], 1), ([[1, 1, 0, 1]], 2), ([[1, 1, 0, 1]], 1),
        ([[1, 0, 0, 0], [0, 1, 0, 0]], 3), ([[1, 0, 0, 0], [0, 1, 1, 1]], 2), ([], 2)])
    def test_it_agrees_with_the_look_plans_own_decision(self, grades, n_poses):
        L = self._L
        import numpy as np
        pts = L.SweptPoints(np.zeros((4, 3)), 0, 1, 2.0)
        poses = [L.LookPose(0.0, 0.0, (0, 1, 2, 3), (0, 1, 2, 3), 10.0)
                 for _ in range(n_poses)]
        plan = L.LookPlan("out", poses, pts, (), (), D.LOOK_MAX_POSES)
        graded = [self.graded(g) for g in grades]
        a = L.look_decision(plan, graded)
        b = L.look_decision_from_summary(4, n_poses, 0, 0, graded)
        assert (a.action, a.seen, a.total, a.unseen, a.next_pose) == \
            (b.action, b.seen, b.total, b.unseen, b.next_pose)


class TestEndOfWindowValues:
    """#213 follow-up: the monitor's end-of-window depth and force (contact_monitor
    version 2) reach the flight; an older server's reply carries none."""

    def test_they_are_mapped_when_the_server_reports_them(self):
        reply = window([("r_forearm", "table_top", 12, 0.0004, 7.5)])
        reply["pairs"][0].update(last_force_n=5.25, last_depth_m=0.00031)
        c = MON.observation_from_window(reply).contacts[0]
        assert c.last_force_n == 5.25 and c.last_depth_m == 0.00031

    def test_an_older_server_gives_none_and_bad_numbers_give_none(self):
        c = MON.observation_from_window(window(
            [("r_forearm", "table_top", 12, 0.0004, 7.5)])).contacts[0]
        assert c.last_force_n is None and c.last_depth_m is None
        reply = window([("r_forearm", "table_top", 12, 0.0004, 7.5)])
        reply["pairs"][0].update(last_force_n="x", last_depth_m=float("nan"))
        c = MON.observation_from_window(reply).contacts[0]
        assert c.last_force_n is None and c.last_depth_m is None


# -- #214a: the learning mode in the motion process ---------------------------------------

class TestLearningJobs:
    """The plan job plans the learning set only when the job says learning; the
    flight job flies an override or a learned edge only in learning mode."""

    def stuck_job(self, **extra):
        j = {"backend": "mujoco-remote", "identity": IDENT,
             "trigger": {"code": "RecoveryNeeded", "text": "stuck"},
             "needed_posture": "rest", "live": {}, "lift_steps_m": [0.05]}
        j.update(extra)
        return j

    def stuck(self):
        p = dict(R.REST)
        p["r_shoulder_pitch"] += 35.0            # A2 seed 2: nothing passes
        return p

    def planned(self, scene, mode="learning"):
        return J.run_plan(self.stuck_job(mode=mode), present=self.stuck(), neck=None,
                          scene=scene, solve=FakeIK([R.PRESENT[n] for n in R.ARM7]))

    def test_the_plan_job_carries_the_overrides_wires_and_looks(self, scene):
        rec = self.planned(scene)["recovery"]
        s = rec["proposal_set"]
        assert s["mode"] == "learning" and s["override_available"]
        for c in s["override"]["choices"]:
            assert c["id"] in rec["wires"] and c["id"] in rec["look_points"]
            W.candidate_from_wire(rec["wires"][c["id"]])

    def test_without_the_mode_the_plan_job_is_normal(self, scene):
        for mode in (None, "normal", "Learning", 1):
            rec = self.planned(scene, mode=mode)["recovery"]
            assert rec["proposal_set"]["mode"] == "normal"
            assert "override" not in rec["proposal_set"]

    def override_job(self, scene, mode="learning", signature=None, predicted=None):
        rec = self.planned(scene)["recovery"]
        c = rec["proposal_set"]["override"]["choices"][0]
        job = {"backend": "mujoco-remote", "identity": IDENT, "mode": mode,
               "candidate": rec["wires"][c["id"]], "then": list(c["then"]), "live": {},
               "override": {"signature": c["signature"] if signature is None else signature,
                            "predicted_contacts": [p["bodies"] for p in c["predicted_contacts"]]
                            if predicted is None else predicted}}
        return job, c

    def test_an_override_flies_in_learning_mode_with_its_contacts_recorded(self, scene):
        job, c = self.override_job(scene)
        bodies = c["predicted_contacts"][0]["bodies"]
        io = FakeIO(self.stuck(), windows=[window(), window([(bodies[0], bodies[1], 3, 0.004, 9.0)])])
        out = J.run_fly(job, io, scene=scene)
        assert out["status"] == "moved", out.get("detail")
        ev = out["evidence"]["recovery"]
        assert ev["strategy"] == "override" and ev["flight"]["override"] is True
        cons = ev["consequences"]
        assert cons["contacts"] and cons["contacts"][0]["predicted"] is True
        assert cons["contacts"][0]["max_force_n"] == 9.0
        assert ev["override"]["accepted_signature"] == sorted(c["signature"])

    def test_an_override_refuses_in_normal_mode_before_anything_moves(self, scene):
        for mode in ("normal", None, "LEARNING"):
            job, _c = self.override_job(scene, mode=mode)
            io = FakeIO(self.stuck())
            out = J.run_fly(job, io, scene=scene)
            assert out["status"] == "failed" and io.moves == []
            assert "learning mode" in out["detail"]

    def test_an_override_refuses_a_consequence_the_operator_did_not_accept(self, scene):
        job, c = self.override_job(scene, signature=c_first_only(scene, self))
        io = FakeIO(self.stuck())
        out = J.run_fly(job, io, scene=scene)
        assert out["status"] == "failed" and io.moves == []
        assert "consequences changed" in out["detail"]

    def test_an_unpredicted_contact_still_stops_the_override(self, scene):
        job, _c = self.override_job(scene, predicted=[])
        io = FakeIO(self.stuck(), windows=[window(), window([("r_forearm", "soda_can", 4, 0.002, 1.0)])])
        out = J.run_fly(job, io, scene=scene)
        assert out["status"] == "failed" and out["stop_reason"] == "contact"

    def test_a_learned_edge_flies_only_in_learning_mode(self, scene):
        present, cand, job = reseat_job()
        w = dict(job["candidate"], kind="learned", strategy="learned_edge",
                 id="learned:x:REST")
        for mode, ok in (("normal", False), (None, False), ("learning", True)):
            io = FakeIO(present)
            out = J.run_fly(dict(job, candidate=w, mode=mode), io, scene=scene)
            if ok:
                assert io.moves, out.get("detail")
            else:
                assert out["status"] == "failed" and io.moves == []
                assert "learned edge" in out["detail"]


def c_first_only(scene, t):
    """A signature that leaves out every failing check but the first."""
    rec = t.planned(scene)["recovery"]
    sig = rec["proposal_set"]["override"]["choices"][0]["signature"]
    return sig[:1]
