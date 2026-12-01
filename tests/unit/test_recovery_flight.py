"""#213 stage A: the slow flight with the contact monitor (design note §2.5, §3)
and the contact rules it judges under.

A scripted fake arm and fake monitor, injected into `RecoveryFlight`: nothing
moves and no SDK is imported.  Python 3.8 compatible.
"""

import os
import sys

import pytest

_HERE = os.path.dirname(__file__)
sys.path.insert(0, os.path.join(_HERE, "../../src"))

from reachy_ai.evaluation import contact_rules as CR  # noqa: E402
from reachy_ai.experience.models import SimulatorIdentity  # noqa: E402
from reachy_ai.motion import rig_routes as R  # noqa: E402
from reachy_ai.tasks import crane_pick_live as C  # noqa: E402
from reachy_ai.tasks import recovery_defaults as D  # noqa: E402
from reachy_ai.tasks.recovery import flight as F  # noqa: E402
from reachy_ai.tasks.recovery import guard  # noqa: E402
from reachy_ai.tasks.recovery import paths as P  # noqa: E402
from reachy_ai.tasks.recovery import reseat as RS  # noqa: E402

SIM = SimulatorIdentity(model_sha256="abc", backend_name="native_mujoco")
ENV = {}                    # physical motion not enabled


def sample(b1, b2, route="", pose=None, phase=CR.Phase.RECOVER, deepest=0.001):
    return CR.ContactSample(b1, b2, phase, pose, 1, deepest, route)


class FakeArm:
    """An arm that goes where it is told, optionally lagging, plus a scripted
    monitor.  ``windows`` maps the 1-based observe() call to its observation."""

    def __init__(self, start, lag=1.0, windows=None, stuck=False):
        self.joints = {n: float(start[n]) for n in R.R_JOINTS}
        self.lag = lag
        self.stuck = stuck
        self.moves = []
        self.holds = []
        self.observed = 0
        self.windows = windows or {}
        self.abort_after = None
        self.aborts = 0

    def move(self, pose, seconds):
        self.moves.append((dict(pose), seconds))
        if self.stuck:
            return
        for n, v in pose.items():
            self.joints[n] += self.lag * (v - self.joints[n])

    def read(self):
        return dict(self.joints)

    def observe(self):
        self.observed += 1
        obs = self.windows.get(self.observed)
        if callable(obs):
            obs = obs(self)
        return obs if obs is not None else F.FlightObservation()

    def should_abort(self):
        self.aborts += 1
        return self.abort_after is not None and len(self.moves) >= self.abort_after

    def flight(self, **kw):
        return F.RecoveryFlight(
            move=self.move, read_joints=self.read, observe=self.observe,
            should_abort=self.should_abort, hold=self.holds.append,
            backend=kw.pop("backend", "mujoco-remote"),
            identity=kw.pop("identity", SIM), env=ENV, **kw)


def reseat_points(delta=12.0, base=R.REST):
    present = dict(base)
    present["r_shoulder_pitch"] += delta
    plan, _ = RS.reseat_plan(present)
    return present, plan, [P.point_from_pose(plan.start, "start"),
                           P.point_from_pose(plan.target, plan.posture.upper())]


# -- the legs --------------------------------------------------------------------

class TestLegs:
    def path(self):
        return [P.point_from_pose(R.PRESENT_SHUT), P.point_from_pose(R.REST_OUT),
                P.point_from_pose(R.REST)]

    def test_no_leg_moves_any_joint_more_than_the_limit_or_faster_than_the_speed(self):
        legs = F.split_legs(self.path())
        prev = self.path()[0].pose()
        for leg in legs:
            step = max(abs(leg.pose[n] - prev[n]) for n in R.R_JOINTS)
            assert step <= D.RECOVER_LEG_MAX_DEG + 1e-9
            assert step / leg.seconds <= D.RECOVER_SPEED_DEG_S + 1e-9
            assert leg.seconds >= F.MIN_LEG_SECONDS
            prev = leg.pose

    def test_the_legs_end_on_each_waypoint(self):
        legs = F.split_legs(self.path())
        for pt in self.path()[1:]:
            assert any(all(abs(l.pose[n] - pt.pose()[n]) < 1e-9 for n in R.R_JOINTS)
                       for l in legs)
        assert legs[-1].pose == pytest.approx(R.REST)

    def test_the_numbers_come_from_the_config_at_call_time(self, monkeypatch):
        n5 = len(F.split_legs(self.path()))
        t10 = sum(l.seconds for l in F.split_legs(self.path()))
        monkeypatch.setattr(D, "RECOVER_LEG_MAX_DEG", 2.5)
        assert len(F.split_legs(self.path())) > n5
        monkeypatch.setattr(D, "RECOVER_LEG_MAX_DEG", 5.0)
        monkeypatch.setattr(D, "RECOVER_SPEED_DEG_S", 5.0)
        assert sum(l.seconds for l in F.split_legs(self.path())) > t10

    def test_a_gripper_only_change_is_flown_in_legs_too(self):
        legs = F.split_legs([P.point_from_pose(R.PRESENT_SHUT),
                             P.point_from_pose(R.PRESENT)])
        assert len(legs) == 13                    # 65 deg of gripper, 5 a leg
        assert all(l.widest_deg <= 5.0 + 1e-9 for l in legs)

    def test_a_path_that_does_not_move_has_no_legs(self):
        assert F.split_legs([P.point_from_pose(R.REST), P.point_from_pose(R.REST)]) == []


# -- the happy path ----------------------------------------------------------------

class TestArrival:
    def test_a_re_seat_is_flown_leg_by_leg_and_arrives(self):
        present, plan, pts = reseat_points(12.0)
        arm = FakeArm(present)
        res = arm.flight().fly(pts, arrival_posture="rest",
                               contact_route="RESEAT_REST", candidate_id="reseat:rest")
        assert res.arrived and not res.stopped and res.stop_reason is None
        assert res.legs_flown == res.legs_total == 2         # 6 deg of correction
        assert res.final_posture == "rest"
        assert [round(m[1], 3) for m in arm.moves] == [round(l.seconds, 3) for l in
                                                       F.split_legs(pts)]
        # never faster than the config's speed on any joint
        prev = dict(present)
        for pose, secs in arm.moves:
            assert max(abs(pose[n] - prev[n]) for n in R.R_JOINTS) / secs <= \
                D.RECOVER_SPEED_DEG_S + 1e-9
            prev = pose
        assert res.to_dict()["input_source"] == "sim_truth"

    def test_a_candidate_is_flown_with_its_own_arrival_and_route(self):
        from reachy_ai.tasks.recovery import candidates as CA
        present, plan, _pts = reseat_points(12.0)
        cand = CA.reseat_candidate(plan)
        win = F.FlightObservation(contacts=[sample("r_forearm", "table_top")])
        arm = FakeArm(present, windows={3: win})
        res = arm.flight().fly_candidate(cand)
        assert res.arrived and res.candidate_id == "reseat:rest"
        assert res.contacts[0]["allowed"]           # RESEAT_REST, at pose rest

    def test_every_leg_is_observed_before_the_next_is_commanded(self):
        present, _plan, pts = reseat_points(12.0)
        order = []
        arm = FakeArm(present)
        real_move, real_obs = arm.move, arm.observe
        arm.move = lambda p, s: (order.append("move"), real_move(p, s))[1]
        arm.observe = lambda: (order.append("observe"), real_obs())[1]
        arm.flight().fly(pts, arrival_posture="rest")
        assert order == ["observe", "move", "observe", "move", "observe"]

    def test_arrival_needs_posture_of_not_just_the_last_leg(self):
        present, _plan, pts = reseat_points(12.0)
        arm = FakeArm(present)
        res = arm.flight().fly(pts, arrival_posture="present")      # wrong posture
        assert not res.arrived and not res.stopped
        assert len(arm.moves) == res.legs_total + 5      # the arrival passes are bounded
        assert res.stop_reason == F.NOT_ARRIVED
        assert "posture_of says rest, not present" in res.detail

    def test_the_arm_lagging_is_pulled_in_by_re_stream_passes(self):
        """The last leg leaves the arm 8.25 deg off REST (inside the 6 deg
        tracking tolerance, outside the 8 deg posture tolerance): the flight
        re-streams the last pose until `posture_of` recognises it."""
        present, _plan, pts = reseat_points(12.0)
        arm = FakeArm(present, lag=0.5)
        res = arm.flight(settle_pass_s=0.8).fly(pts, arrival_posture="rest")
        assert res.arrived and res.final_posture == "rest"
        assert len(arm.moves) > res.legs_total            # extra passes streamed
        assert any(secs >= 0.8 for _pose, secs in arm.moves)
        assert res.leg_records[-1]["final_pass"] is True  # and the window was judged

    def test_an_arm_that_never_converges_stops_with_route_error_semantics(self):
        present, _plan, pts = reseat_points(20.0)        # 14 deg of correction: 3 legs
        arm = FakeArm(present, stuck=True)
        res = arm.flight(retries=3).fly(pts, arrival_posture="rest")
        # leg 0 (5 deg) is inside TRACK_TOL even for an arm that did not move;
        # leg 1 (10 deg off) is not, and the re-streamed passes do not close it
        assert res.stopped and res.stop_reason == F.STOP_NOT_CONVERGED
        assert "did not reach leg 1" in res.detail and "3 re-streamed passes" in res.detail
        assert len(arm.moves) == 2 + 3
        assert arm.holds == [arm.moves[1][0]]             # holds the commanded pose
        assert res.held_pose == arm.moves[1][0]


# -- the guard (N4) ------------------------------------------------------------------

class TestGuard:
    @pytest.mark.parametrize("backend", ["kinematic", "fixture", None, ""])
    def test_a_non_simulator_backend_refuses_before_anything_moves(self, backend):
        present, _plan, pts = reseat_points(12.0)
        arm = FakeArm(present)
        with pytest.raises(guard.RecoveryRefused):
            arm.flight(backend=backend).fly(pts, arrival_posture="rest")
        assert arm.moves == [] and arm.observed == 0

    def test_no_identity_refuses_before_anything_moves(self):
        present, _plan, pts = reseat_points(12.0)
        arm = FakeArm(present)
        with pytest.raises(guard.RecoveryRefused):
            arm.flight(identity=None).fly(pts, arrival_posture="rest")
        assert arm.moves == []


# -- what stops the flight --------------------------------------------------------------

class TestStops:
    def stopped_at(self, window, **kw):
        present, _plan, pts = reseat_points(30.0 - 10.0 + 0.0)      # 20 deg: 3+ legs
        arm = FakeArm(present, windows={2: window})
        arm.abort_after = kw.pop("abort_after", None)
        res = arm.flight(**kw).fly(pts, arrival_posture="rest",
                                   contact_route=kw.get("route", ""))
        return arm, res

    def test_a_contact_the_rules_do_not_allow_stops_the_flight_within_a_leg(self):
        win = F.FlightObservation(contacts=[sample("r_forearm", "red_cube")])
        arm, res = self.stopped_at(win)
        assert res.stopped and res.stop_reason == F.STOP_CONTACT
        assert "r_forearm" in res.detail and "red_cube" in res.detail
        # observe() call 1 is the baseline; call 2 follows leg 0 -> the stop is
        # after the FIRST leg: one leg of at most RECOVER_LEG_MAX_DEG
        assert res.legs_flown == 1 and len(arm.moves) == 1
        assert res.held_pose == arm.moves[0][0] and arm.holds == [res.held_pose]
        assert res.contacts[0]["allowed"] is False

    def test_no_replan_after_a_stop(self):
        win = F.FlightObservation(contacts=[sample("r_forearm", "red_cube")])
        arm, res = self.stopped_at(win)
        n = len(arm.moves)
        assert n == 1 and res.legs_flown < res.legs_total
        assert arm.observed == 2

    def test_a_pad_on_an_object_is_not_allowed_in_recover(self):
        for pad in ("r_gripper_thumb", "r_gripper_finger"):
            win = F.FlightObservation(contacts=[sample(pad, "red_cube")])
            _arm, res = self.stopped_at(win)
            assert res.stop_reason == F.STOP_CONTACT

    def test_the_arm_on_the_board_is_not_allowed_without_the_declared_route(self):
        win = F.FlightObservation(contacts=[sample("r_forearm", "table_top")])
        _arm, res = self.stopped_at(win)
        assert res.stop_reason == F.STOP_CONTACT

    def test_the_declared_rest_contacts_at_pose_rest_are_allowed_on_reseat_rest(self):
        present, _plan, pts = reseat_points(12.0)
        # after the last leg the arm stands at REST: forearm and thumb on the board
        win = F.FlightObservation(contacts=[
            sample("r_forearm", "table_top"), sample("r_gripper_thumb", "table_top")])
        arm = FakeArm(present, windows={3: win})
        res = arm.flight().fly(pts, arrival_posture="rest", contact_route="RESEAT_REST")
        assert res.arrived and not res.stopped
        assert [c["allowed"] for c in res.contacts] == [True, True]
        assert all(c["contact"]["pose"] == "rest" for c in res.contacts)
        assert all(c["contact"]["phase"] == "recover" for c in res.contacts)

    def test_the_finger_on_the_board_is_not_a_rest_contact(self):
        present, _plan, pts = reseat_points(12.0)
        win = F.FlightObservation(contacts=[sample("r_gripper_finger", "table_top")])
        arm = FakeArm(present, windows={3: win})
        res = arm.flight().fly(pts, arrival_posture="rest", contact_route="RESEAT_REST")
        assert res.stop_reason == F.STOP_CONTACT

    def test_a_contact_in_the_world_at_rest_is_not_the_arms_doing(self):
        win = F.FlightObservation(contacts=[sample("pool_box_1", "table_top")])
        _arm, res = self.stopped_at(win)
        assert not res.stopped or res.stop_reason != F.STOP_CONTACT
        assert res.contacts == []

    def test_any_pad_force_above_the_limit_stops_it(self):
        _arm, res = self.stopped_at(F.FlightObservation(pad_force_n=0.01))
        assert res.stop_reason == F.STOP_FORCE and res.max_pad_force_n == 0.01
        # CraneLimits.contact_force_n is 0: the reading must be ABOVE it
        _arm, ok = self.stopped_at(F.FlightObservation(pad_force_n=0.0))
        assert ok.stop_reason != F.STOP_FORCE

    def test_an_object_moving_more_than_the_limit_stops_it(self):
        limit = C.CraneLimits().object_moved_m
        base = F.FlightObservation(object_positions={"red_cube": (0.4, 0.0, 0.77)})
        moved = F.FlightObservation(
            object_positions={"red_cube": (0.4 + 2 * limit, 0.0, 0.77)})
        present, _plan, pts = reseat_points(20.0)
        arm = FakeArm(present, windows={1: base, 2: moved})
        res = arm.flight().fly(pts, arrival_posture="rest")
        assert res.stop_reason == F.STOP_OBJECT_MOVED
        assert res.object_displacement_m["red_cube"] == pytest.approx(2 * limit)
        within = F.FlightObservation(
            object_positions={"red_cube": (0.4 + 0.5 * limit, 0.0, 0.77)})
        arm = FakeArm(present, windows={1: base, 2: within, 3: within, 4: within})
        assert arm.flight().fly(pts, arrival_posture="rest").stop_reason != F.STOP_OBJECT_MOVED

    def test_feedback_older_than_the_limit_stops_it(self):
        _arm, res = self.stopped_at(F.FlightObservation(age_s=C.FEEDBACK_STALE_S + 0.01))
        assert res.stop_reason == F.STOP_STALE and "old" in res.detail
        _arm, ok = self.stopped_at(F.FlightObservation(age_s=C.FEEDBACK_STALE_S))
        assert ok.stop_reason != F.STOP_STALE

    def test_stale_feedback_for_a_stated_reason_stops_it(self):
        _arm, res = self.stopped_at(F.FlightObservation(stale_reason="the link dropped"))
        assert res.stop_reason == F.STOP_STALE and "the link dropped" in res.detail

    def test_stale_feedback_at_the_start_means_nothing_moves(self):
        present, _plan, pts = reseat_points(12.0)
        arm = FakeArm(present, windows={1: F.FlightObservation(age_s=5.0)})
        res = arm.flight().fly(pts, arrival_posture="rest")
        assert res.stop_reason == F.STOP_STALE and arm.moves == [] and res.held_pose is None

    def test_the_operators_stop_halts_and_holds(self):
        _arm, res = self.stopped_at(None, abort_after=2)
        assert res.stop_reason == F.STOP_ABORT and res.legs_flown == 2
        assert res.held_pose is not None

    def test_the_time_budget_is_monotonic_and_bounded(self):
        present, _plan, pts = reseat_points(20.0)
        now = {"t": 0.0}

        def clock():
            now["t"] += 100.0
            return now["t"]
        res = FakeArm(present).flight(clock=clock, time_budget_s=250.0).fly(
            pts, arrival_posture="rest")
        assert res.stop_reason == F.STOP_TIMEOUT

    def test_contacts_already_there_before_the_first_leg_are_reported_not_judged(self):
        present, _plan, pts = reseat_points(12.0)
        win = F.FlightObservation(contacts=[sample("r_forearm", "table_top")])
        arm = FakeArm(present, windows={1: win})
        res = arm.flight().fly(pts, arrival_posture="rest")
        assert res.start_contacts[0]["body1"] == "r_forearm"
        assert res.arrived                              # not stopped by it

    def test_a_dict_observation_is_accepted(self):
        present, _plan, pts = reseat_points(12.0)
        arm = FakeArm(present, windows={2: {"pad_force_n": 0.5}})
        res = arm.flight().fly(pts, arrival_posture="rest")
        assert res.stop_reason == F.STOP_FORCE

    def test_an_exception_in_the_monitor_stops_and_holds_rather_than_flying_blind(self):
        present, _plan, pts = reseat_points(12.0)

        def boom(_arm):
            raise RuntimeError("the monitor died")
        arm = FakeArm(present, windows={2: boom})
        res = arm.flight().fly(pts, arrival_posture="rest")
        assert res.stop_reason == F.STOP_ERROR and "monitor died" in res.detail
        assert arm.holds


# -- the override: built, unreachable --------------------------------------------------

class TestOverride:
    def run(self, arm, **kw):
        present, _plan, pts = reseat_points(20.0)
        kw.setdefault("predicted_contacts", [("r_forearm", "red_cube")])
        return F.fly_override(
            pts, arrival_posture="rest", move=arm.move, read_joints=arm.read,
            observe=arm.observe, should_abort=arm.should_abort,
            backend="mujoco-remote", identity=SIM, env=ENV, **kw)

    def test_it_refuses_in_normal_mode_before_anything_moves(self):
        present, _plan, _pts = reseat_points(20.0)
        arm = FakeArm(present)
        assert guard.RECOVERY_MODE == "normal"
        with pytest.raises(guard.RecoveryRefused, match="learning mode"):
            self.run(arm)
        assert arm.moves == [] and arm.observed == 0

    def test_the_mode_cannot_be_passed_in(self):
        import inspect
        assert "mode" not in inspect.signature(F.fly_override).parameters
        present, _plan, _pts = reseat_points(20.0)
        arm = FakeArm(present)
        with pytest.raises(TypeError):
            self.run(arm, mode="learning")
        assert arm.moves == []

    def test_it_refuses_in_learning_mode_on_a_non_simulator(self, monkeypatch):
        monkeypatch.setattr(guard, "RECOVERY_MODE", "learning")
        present, _plan, pts = reseat_points(20.0)
        arm = FakeArm(present)
        with pytest.raises(guard.RecoveryRefused, match="simulator"):
            F.fly_override(pts, arrival_posture="rest", predicted_contacts=[],
                           move=arm.move, read_joints=arm.read, observe=arm.observe,
                           backend="kinematic", identity=SIM, env=ENV)
        assert arm.moves == []

    def test_it_goes_to_present_or_rest_only(self, monkeypatch):
        monkeypatch.setattr(guard, "RECOVERY_MODE", "learning")
        present, _plan, pts = reseat_points(20.0)
        arm = FakeArm(present)
        with pytest.raises(guard.RecoveryRefused, match="PRESENT or REST only"):
            F.fly_override(pts, arrival_posture="rest_out", predicted_contacts=[],
                           move=arm.move, read_joints=arm.read, observe=arm.observe,
                           backend="mujoco-remote", identity=SIM, env=ENV)

    def test_the_flight_code_exists_and_works_when_the_mode_is_learning(self, monkeypatch):
        """Built but unreachable: only a patched module constant gets here."""
        monkeypatch.setattr(guard, "RECOVERY_MODE", "learning")
        present, _plan, _pts = reseat_points(20.0)
        win = F.FlightObservation(contacts=[sample("r_forearm", "red_cube")],
                                  pad_force_n=0.4,
                                  object_positions={"red_cube": (0.5, 0.0, 0.77)})
        arm = FakeArm(present, windows={1: F.FlightObservation(
            object_positions={"red_cube": (0.4, 0.0, 0.77)}), 2: win})
        res = self.run(arm)
        # a PREDICTED contact, a force and an object move are recorded ...
        assert not res.stopped and res.arrived and res.override
        assert res.contacts[0]["predicted"] is True and res.contacts[0]["allowed"] is False
        assert res.max_pad_force_n == 0.4
        assert res.object_displacement_m["red_cube"] == pytest.approx(0.1)

    def test_an_unpredicted_contact_still_stops_it(self, monkeypatch):
        monkeypatch.setattr(guard, "RECOVERY_MODE", "learning")
        present, _plan, _pts = reseat_points(20.0)
        win = F.FlightObservation(contacts=[sample("r_forearm", "blue_cylinder")])
        arm = FakeArm(present, windows={2: win})
        res = self.run(arm)
        assert res.stop_reason == F.STOP_CONTACT and res.override
        assert res.contacts[0]["predicted"] is False

    def test_a_tracking_departure_and_stale_feedback_still_stop_it(self, monkeypatch):
        monkeypatch.setattr(guard, "RECOVERY_MODE", "learning")
        present, _plan, _pts = reseat_points(20.0)
        res = self.run(FakeArm(present, stuck=True))
        assert res.stop_reason == F.STOP_NOT_CONVERGED
        res = self.run(FakeArm(present, windows={2: F.FlightObservation(age_s=9.0)}))
        assert res.stop_reason == F.STOP_STALE


# -- the contact rules it judges under ----------------------------------------------------

class TestContactRules:
    def judged(self, b1, b2, route="", pose=None):
        return CR.judge(sample(b1, b2, route, pose))

    def test_recover_is_a_phase_and_no_rule_allows_anything_in_it(self):
        assert CR.Phase.RECOVER.value == "recover"
        for rule in CR.RULES:
            assert CR.Phase.RECOVER not in rule.allowed_in

    @pytest.mark.parametrize("pair", [
        ("r_gripper_thumb", "red_cube"), ("r_gripper_finger", "red_cube"),
        ("red_cube", "table_top"), ("r_forearm", "table_top"),
        ("r_upper_arm", "red_cube"), ("r_forearm", "rig_rail_back"),
    ])
    def test_recover_allows_nothing_the_other_phases_do_not_(self, pair):
        j = CR.judge(sample(*pair), target_id="red_cube")
        assert j is not None and not j.allowed

    def test_reseat_rest_exempts_exactly_the_forearm_and_thumb_at_rest(self):
        rows = [e for e in CR.ROUTE_EXCEPTIONS if e.route == "RESEAT_REST"]
        assert {(e.link, e.role, e.pose) for e in rows} == {
            ("r_forearm", CR.Role.SUPPORT, "rest"),
            ("r_gripper_thumb", CR.Role.SUPPORT, "rest")}
        for e in rows:
            assert len(e.reason) > 20
        for link in ("r_forearm", "r_gripper_thumb"):
            assert self.judged(link, "table_top", "RESEAT_REST", "rest").allowed
            assert not self.judged(link, "table_top", "RESEAT_REST", None).allowed
            assert not self.judged(link, "table_top", "RESEAT_REST", "present").allowed
            assert not self.judged(link, "table_top", "", "rest").allowed
        for other in ("r_gripper_finger", "r_upper_arm"):
            assert not self.judged(other, "table_top", "RESEAT_REST", "rest").allowed
        assert not self.judged("r_forearm", "red_cube", "RESEAT_REST", "rest").allowed
        assert not self.judged("r_forearm", "rig_rail_back", "RESEAT_REST", "rest").allowed

    def test_the_rows_are_the_same_as_lower_to_rest_but_for_the_route(self):
        lower = {(e.link, e.role, e.pose) for e in CR.ROUTE_EXCEPTIONS
                 if e.route == "LOWER_TO_REST"}
        reseat = {(e.link, e.role, e.pose) for e in CR.ROUTE_EXCEPTIONS
                  if e.route == "RESEAT_REST"}
        assert lower == reseat

    def test_a_reseat_onto_present_declares_no_exception(self):
        assert CR.exceptions_for("RESEAT_PRESENT") == []
        assert not self.judged("r_forearm", "table_top", "RESEAT_PRESENT", "present").allowed

    def test_the_route_has_a_phase(self):
        assert CR.MEASURED_ROUTE_PHASES["RESEAT_REST"] is CR.Phase.RECOVER


# -- the in-flight allowance of the REST re-seat's declared contacts (decision 2) ----------

from reachy_ai.tasks.recovery import allowance as AL  # noqa: E402
from reachy_ai.tasks.recovery import baseline as BL  # noqa: E402

BASE = BL.load_baseline()
FOREARM_CAP = D.RESEAT_CONTACT_FORCE_FACTOR * BASE.mean_n("r_forearm")


def allowance(bounds=None, clearance=None):
    bounds = bounds or {"forearm": -0.010, "thumb_pad": -0.050, "palm": -0.030}
    clearance = clearance or {"forearm": -0.004, "thumb_pad": -0.020, "palm": -0.010}
    calls = []

    def table_clearance(pose):
        calls.append(dict(pose))
        return dict(clearance)
    a = AL.ReseatAllowance(bounds, table_clearance, BASE)
    a.calls = calls
    return a


def mc(body, force, route="RESEAT_REST", other="table_top", steps=7, deepest=0.0008):
    s = CR.ContactSample(body, other, CR.Phase.RECOVER, None, steps, deepest, route)
    return F.MonitoredContact(s, force)


class TestReseatAllowance:
    def fly(self, windows, allow=None, route="RESEAT_REST", delta=20.0, base=R.REST):
        present, plan, pts = reseat_points(delta, base)
        arm = FakeArm(present, windows=windows)
        flight = arm.flight(reseat_allowance=allow or allowance())
        return arm, flight.fly(pts, arrival_posture="rest", contact_route=route)

    def test_the_baseline_file_is_what_the_cap_is_made_of(self):
        assert D.RESEAT_CONTACT_FORCE_FACTOR == 1.5
        assert FOREARM_CAP == pytest.approx(1.5 * BASE.mean_n("r_forearm"))
        assert BASE.cap_n("r_gripper_thumb") == 0.0          # no contact at REST: cap 0

    def test_a_declared_contact_stands_in_flight_within_both_bounds(self):
        a = allowance()
        arm, res = self.fly({2: F.FlightObservation(
            contacts=[mc("r_forearm", 0.9 * FOREARM_CAP)])}, a)
        # leg 0 ends at pose None (14 deg of correction): not at rest
        assert res.arrived and not res.stopped
        c = res.contacts[0]
        assert c["allowed"] is True and c["contact"]["pose"] is None
        assert "force cap" in c["why"]
        assert a.calls                                         # depth read at the measured joints

    def test_the_force_cap_applies_to_windows_judged_at_pose_rest_too(self):
        """The route exception allows the declared contacts at pose rest; it must
        not short-circuit the cap (owner decision 2026-11-29): a thumb arriving at
        REST pressed at 3-5 N is not the REST state the system assumes."""
        present, _plan, pts = reseat_points(12.0)          # ends at rest, window 3
        for body, force, stops in (("r_gripper_thumb", 0.0, False),
                                   ("r_gripper_thumb", 3.0, True),
                                   ("r_forearm", 0.9 * FOREARM_CAP, False),
                                   ("r_forearm", FOREARM_CAP + 0.01, True)):
            arm = FakeArm(present, windows={3: F.FlightObservation(
                contacts=[mc(body, force)])})
            res = arm.flight(reseat_allowance=allowance()).fly(
                pts, arrival_posture="rest", contact_route="RESEAT_REST")
            assert res.stopped is stops, (body, force, res.detail)
            c = res.contacts[0]
            assert c["contact"]["pose"] == "rest"
            assert "allowance" in c and c["allowance"]["max_force_n"] == force
            if stops:
                assert res.stop_reason == F.STOP_CONTACT and "cap of" in res.detail
                assert c["allowed"] is False

    def test_at_pose_rest_without_the_allowance_the_route_exception_is_unchanged(self):
        present, _plan, pts = reseat_points(12.0)
        arm = FakeArm(present, windows={3: F.FlightObservation(
            contacts=[mc("r_gripper_thumb", 3.0)])})
        res = arm.flight().fly(pts, arrival_posture="rest", contact_route="RESEAT_REST")
        assert res.arrived and not res.stopped              # no allowance: today's rule

    def test_the_allowance_is_recorded_on_the_contact_and_the_flight(self):
        arm, res = self.fly({2: F.FlightObservation(
            contacts=[mc("r_forearm", 10.0, steps=9, deepest=0.0012)])})
        info = res.contacts[0]["allowance"]
        assert info["in_flight"] is True and info["steps"] == 9
        assert info["max_penetration_m"] == 0.0012
        assert info["max_force_n"] == 10.0
        assert info["cap_n"] == pytest.approx(FOREARM_CAP)
        assert info["baseline_n"] == pytest.approx(BASE.mean_n("r_forearm"))
        assert info["depth_bound_mm"] == {"forearm": -10.0}
        assert info["max_model_depth_mm"]["forearm"] == 4.0
        ra = res.reseat_allowance
        assert ra["active"] is True and ra["force_factor"] == 1.5
        assert ra["depth_bounds_mm"] == {"forearm": -10.0, "palm": -30.0, "thumb_pad": -50.0}
        assert ra["max_model_depth_mm"] == {"forearm": 4.0, "thumb_pad": 20.0, "palm": 10.0}
        assert ra["contacts"][0]["body"] == "r_forearm"
        import json
        json.dumps(res.to_dict())

    def test_the_thumb_frame_is_allowed_at_zero_force_and_stopped_by_any_force(self):
        _arm, ok = self.fly({2: F.FlightObservation(
            contacts=[mc("r_gripper_thumb", 0.0)])})
        assert ok.arrived and ok.contacts[0]["allowance"]["cap_n"] == 0.0
        _arm, res = self.fly({2: F.FlightObservation(
            contacts=[mc("r_gripper_thumb", 0.001)])})
        assert res.stop_reason == F.STOP_CONTACT and "cap of 0.000 N" in res.detail

    def test_a_force_over_the_cap_stops_the_flight(self):
        arm, res = self.fly({2: F.FlightObservation(
            contacts=[mc("r_forearm", FOREARM_CAP + 0.01)])})
        assert res.stop_reason == F.STOP_CONTACT
        assert "over its cap" in res.detail and res.legs_flown == 1
        assert arm.holds

    def test_a_force_the_monitor_did_not_report_stops_the_flight(self):
        s = CR.ContactSample("r_forearm", "table_top", CR.Phase.RECOVER, None, 3, 0.0, "")
        _arm, res = self.fly({2: F.FlightObservation(contacts=[s])})
        assert res.stop_reason == F.STOP_CONTACT and "no normal force" in res.detail
        # a dict window entry with the force is accepted
        d = s.to_dict()
        d["max_force_n"] = 5.0
        _arm, ok = self.fly({2: F.FlightObservation(contacts=[d])})
        assert ok.arrived

    def test_a_model_depth_beyond_the_bound_stops_the_flight_even_without_contact(self):
        a = allowance(clearance={"forearm": -0.011, "thumb_pad": -0.020, "palm": -0.010})
        arm, res = self.fly({}, a)
        assert res.stop_reason == F.STOP_CONTACT
        assert "model puts the forearm 11.000 mm below the table" in res.detail
        assert res.legs_flown == 1
        a = allowance(clearance={"forearm": -0.010, "thumb_pad": -0.0501, "palm": -0.010})
        _arm, res = self.fly({}, a)
        assert "thumb_pad" in res.detail

    def test_it_is_for_route_reseat_rest_only_not_for_a_retreat(self):
        for route in ("", "LOWER_TO_REST", "RESEAT_PRESENT"):
            arm, res = self.fly({2: F.FlightObservation(
                contacts=[mc("r_forearm", 1.0, route=route)])}, route=route)
            assert res.stop_reason == F.STOP_CONTACT, route
            assert res.reseat_allowance["active"] is False
            assert "not RESEAT_REST" in res.reseat_allowance["inactive_reason"]
            assert arm.holds                    # it stopped and held

    def test_it_needs_the_start_within_the_reseat_radius(self):
        present, _plan, _pts = reseat_points(12.0)
        far = dict(R.REST)
        far["r_shoulder_pitch"] += 26.0                    # beyond 25 deg
        pts = [P.point_from_pose(far), P.point_from_pose(R.REST)]
        arm = FakeArm(far, windows={2: F.FlightObservation(
            contacts=[mc("r_forearm", 1.0)])})
        res = arm.flight(reseat_allowance=allowance()).fly(
            pts, arrival_posture="rest", contact_route="RESEAT_REST")
        assert res.stop_reason == F.STOP_CONTACT
        assert res.reseat_allowance["active"] is False
        assert "not within the reseat radius" in res.reseat_allowance["inactive_reason"]

    @pytest.mark.parametrize("pair", [("r_gripper_finger", "table_top"),
                                      ("r_upper_arm", "table_top"),
                                      ("r_forearm", "red_cube"),
                                      ("r_gripper_thumb", "rig_rail_back"),
                                      ("r_forearm", "rig_rail_back")])
    def test_no_other_body_and_no_other_object_is_allowed(self, pair):
        _arm, res = self.fly({2: F.FlightObservation(contacts=[
            mc(pair[0], 0.0, other=pair[1])])})
        assert res.stop_reason == F.STOP_CONTACT
        assert not res.reseat_allowance["contacts"]

    def test_the_override_never_gets_the_allowance(self, monkeypatch):
        monkeypatch.setattr(guard, "RECOVERY_MODE", "learning")
        present, _plan, pts = reseat_points(20.0)
        arm = FakeArm(present, windows={2: F.FlightObservation(
            contacts=[mc("r_forearm", 0.0)])})
        res = F.fly_override(
            pts, arrival_posture="rest", predicted_contacts=[], move=arm.move,
            read_joints=arm.read, observe=arm.observe, backend="mujoco-remote",
            identity=SIM, env=ENV, contact_route="RESEAT_REST")
        assert res.stop_reason == F.STOP_CONTACT and res.reseat_allowance == {}

    def test_every_other_stop_still_applies(self):
        arm, res = self.fly({2: F.FlightObservation(
            contacts=[mc("r_forearm", 1.0)], pad_force_n=0.5)})
        assert res.stop_reason == F.STOP_FORCE
        arm, res = self.fly({2: F.FlightObservation(
            contacts=[mc("r_forearm", 1.0)], age_s=5.0)})
        assert res.stop_reason == F.STOP_STALE

    def test_the_contact_rules_themselves_are_unchanged(self):
        # at pose None the declared contacts are still not allowed by the table:
        # the allowance lives in the flight, not in the rules
        j = CR.judge(CR.ContactSample("r_forearm", "table_top", CR.Phase.RECOVER,
                                      None, 1, 0.0, "RESEAT_REST"))
        assert j is not None and not j.allowed


class TestAllowanceFromACheck:
    @pytest.fixture(scope="class")
    def scene(self):
        from reachy_ai.scene.awareness import SceneModel
        return SceneModel.from_yaml(os.path.join(_HERE, "../../scenes/FWDCenterLabSivaPool.yaml"))

    def test_a_reseat_check_from_within_the_radius_gives_an_allowance(self, scene):
        from reachy_ai.tasks.recovery import candidates as CA
        from reachy_ai.tasks.recovery import check as CK
        present = dict(R.REST)
        present["r_shoulder_pitch"] += 15.0
        plan, _ = RS.reseat_plan(present)
        chk = CK.check_candidate(CA.reseat_candidate(plan), scene)
        a = CK.reseat_allowance(chk, scene)
        assert a is not None and a.baseline.path == BL.DEFAULT_PATH
        assert a.depth_bounds_m == chk.exempt_bounds_m and len(a.depth_bounds_m) == 3
        clear = a.table_clearance(present)
        assert set(clear) == {"forearm", "thumb_pad", "palm"}
        assert clear["thumb_pad"] == pytest.approx(chk.table_min_m["thumb_pad"], abs=0.02)

    def test_a_retreat_check_gets_none(self, scene):
        from reachy_ai.tasks.recovery import candidates as CA
        from reachy_ai.tasks.recovery import check as CK
        cands, _ = CA.build_candidates(dict(R.REST))
        retreat = [c for c in cands if c.id == "retreat:joint:REST_OUT>REST"][0]
        chk = CK.check_candidate(retreat, scene)
        assert chk.start_exempt and chk.passed
        assert CK.reseat_allowance(chk, scene) is None      # a retreat has no allowance

    def test_a_reseat_onto_present_gets_none(self, scene):
        from reachy_ai.tasks.recovery import candidates as CA
        from reachy_ai.tasks.recovery import check as CK
        present = dict(R.PRESENT)
        present["r_shoulder_pitch"] += 12.0
        plan, _ = RS.reseat_plan(present)
        chk = CK.check_candidate(CA.reseat_candidate(plan), scene)
        assert CK.reseat_allowance(chk, scene) is None


# -- #213 follow-up: a retreat's start contacts (owner decision 2026-11-30) -----------

def mcl(body, last_depth, last_force, deepest=None, max_force=None,
        other="table_top", pose=None):
    """A monitored contact with its end-of-window values (contact_monitor v2)."""
    s = CR.ContactSample(body, other, CR.Phase.RECOVER, pose, 9,
                         last_depth if deepest is None else deepest, "")
    return F.MonitoredContact(s, last_force if max_force is None else max_force,
                              last_force_n=last_force, last_depth_m=last_depth)


#: The window before the flight: the forearm resting on the table.
START = F.FlightObservation(contacts=[mcl("r_forearm", 0.0003, 5.0, max_force=5.2)])


class TestRetreatStartContacts:
    def fly(self, windows, retreat=True, delta=-15.0, joint="r_shoulder_pitch",
            target=None, **kw):
        start = dict(R.REST)
        start[joint] += delta
        target = target or dict(R.REST, r_shoulder_pitch=R.REST["r_shoulder_pitch"] - 25.0)
        pts = [P.point_from_pose(start, "start"), P.point_from_pose(target, "end")]
        arm = FakeArm(start, windows=windows)
        res = arm.flight(**kw).fly(pts, arrival_posture=R.posture_of(target) or "none",
                                   retreat=retreat)
        return arm, res

    def lifting(self, body="r_forearm"):
        return {1: F.FlightObservation(contacts=[mcl(body, 0.0003, 5.0, max_force=5.2)]),
                2: F.FlightObservation(contacts=[mcl(body, 0.0002, 3.0, 0.0003, 5.0)]),
                3: F.FlightObservation(contacts=[mcl(body, 0.0001, 1.0, 0.0002, 3.0)])}

    def test_a_start_contact_that_lifts_off_strictly_is_flown_through(self):
        _arm, res = self.fly(self.lifting())
        assert not res.stopped, res.detail
        ex = res.retreat_start_exemption
        assert ex["active"] and ex["used"] == ["r_forearm|table_top"]
        st = ex["pairs"]["r_forearm|table_top"]
        assert st["cleared_at_leg"] == 1 and st["broken"] is None      # 2 legs, then gone
        assert [w["ok"] for w in st["windows"]] == [True, True]
        assert res.contacts[0]["allowed"] and "strictly decreasing" in res.contacts[0]["why"]

    def test_switched_off_the_same_flight_stops_on_the_first_leg(self):
        """The exemption is what lets it through: not a retreat, no exemption."""
        _arm, res = self.fly(self.lifting(), retreat=False)
        assert res.stop_reason == F.STOP_CONTACT and res.legs_flown == 1
        assert res.retreat_start_exemption == {}

    def test_the_thumb_frame_is_a_declared_rest_pair_too(self):
        _arm, res = self.fly(self.lifting("r_gripper_thumb"))
        assert not res.stopped, res.detail
        assert res.retreat_start_exemption["used"] == ["r_gripper_thumb|table_top"]

    @pytest.mark.parametrize("window2, what", [
        (mcl("r_forearm", 0.0003, 3.0, 0.0003, 5.0), "not shallower"),       # depth holds
        (mcl("r_forearm", 0.0002, 5.0, 0.0003, 5.0), "not less than"),        # force holds
        (mcl("r_forearm", 0.0002, 3.0, 0.0004, 5.0), "deeper than its"),      # max depth up
        (mcl("r_forearm", 0.0002, 3.0, 0.0003, 5.5), "more than its"),        # max force up
    ])
    def test_depth_and_force_must_strictly_decrease_and_never_exceed_the_start(
            self, window2, what):
        arm, res = self.fly({1: START, 2: F.FlightObservation(contacts=[window2])})
        assert res.stop_reason == F.STOP_CONTACT and res.legs_flown == 1
        assert "strictly decrease" in res.detail and what in res.detail
        st = res.retreat_start_exemption["pairs"]["r_forearm|table_top"]
        assert st["broken"] and st["windows"][-1]["ok"] is False
        assert arm.holds

    def test_once_cleared_a_new_contact_of_the_pair_stops_the_flight(self):
        w = self.lifting()
        w[3] = F.FlightObservation()                                  # cleared at leg 1
        w[4] = F.FlightObservation(contacts=[mcl("r_forearm", 0.00005, 0.5)])
        _arm, res = self.fly(w)
        assert res.stop_reason == F.STOP_CONTACT
        assert res.retreat_start_exemption["pairs"]["r_forearm|table_top"]["cleared_at_leg"] == 1
        assert "do not allow" in res.detail

    def test_a_pair_not_in_contact_at_the_start_gets_nothing(self):
        _arm, res = self.fly({1: F.FlightObservation(),
                              2: F.FlightObservation(contacts=[mcl("r_forearm", 0.0001, 1.0)])})
        assert res.stop_reason == F.STOP_CONTACT
        assert res.retreat_start_exemption["active"] is False
        assert "no declared REST support pair" in res.retreat_start_exemption["inactive_reason"]

    @pytest.mark.parametrize("pair", [("r_gripper_finger", "table_top"),
                                      ("r_upper_arm", "table_top"),
                                      ("r_forearm", "red_cube")])
    def test_no_other_body_and_no_object_is_exempt(self, pair):
        b, o = pair
        w = {1: F.FlightObservation(contacts=[mcl(b, 0.0003, 5.0, other=o)]),
             2: F.FlightObservation(contacts=[mcl(b, 0.0002, 3.0, 0.0003, 5.0, other=o)])}
        _arm, res = self.fly(w)
        assert res.stop_reason == F.STOP_CONTACT
        assert res.retreat_start_exemption["used"] == []

    def test_it_needs_the_start_within_the_reseat_radius(self):
        _arm, res = self.fly(self.lifting(), delta=-26.0)
        assert res.stop_reason == F.STOP_CONTACT
        assert "not within the reseat radius" in res.retreat_start_exemption["inactive_reason"]

    def test_an_older_monitor_without_end_values_gives_no_exemption(self):
        old = F.MonitoredContact(sample("r_forearm", "table_top", deepest=0.0003), 5.0)
        w = {1: F.FlightObservation(contacts=[old]),
             2: F.FlightObservation(contacts=[
                 F.MonitoredContact(sample("r_forearm", "table_top", deepest=0.0002), 3.0)])}
        _arm, res = self.fly(w)
        assert res.stop_reason == F.STOP_CONTACT
        assert "contact_monitor version 2" in \
            res.retreat_start_exemption["pairs"]["r_forearm|table_top"]["broken"]

    def test_the_override_flies_no_exemption(self, monkeypatch):
        monkeypatch.setattr(guard, "RECOVERY_MODE", "learning")
        start = dict(R.REST, r_shoulder_pitch=R.REST["r_shoulder_pitch"] - 15.0)
        pts = [P.point_from_pose(start), P.point_from_pose(R.REST)]
        arm = FakeArm(start, windows=self.lifting())
        res = F.fly_override(pts, arrival_posture="rest", predicted_contacts=[],
                             move=arm.move, read_joints=arm.read, observe=arm.observe,
                             backend="mujoco-remote", identity=SIM, env=ENV)
        assert res.retreat_start_exemption == {}

    def test_fly_candidate_says_whether_the_candidate_is_a_retreat(self):
        start = dict(R.REST, r_shoulder_pitch=R.REST["r_shoulder_pitch"] - 15.0)
        target = dict(R.REST, r_shoulder_pitch=R.REST["r_shoulder_pitch"] - 25.0)
        pts = [P.point_from_pose(start), P.point_from_pose(target)]
        for kind, expect in (("joint", True), ("lift_traverse", True), ("reverse", True),
                             ("reseat", False), ("lift_lower", False)):
            cand = P.Candidate(id="c", kind=kind, strategy="s", target="X",
                               arrival_posture="none", points=pts)
            arm = FakeArm(start, windows=self.lifting())
            res = arm.flight().fly_candidate(cand)
            assert bool(res.retreat_start_exemption) is expect, kind

    def test_every_other_stop_still_applies(self):
        w = self.lifting()
        w[2] = F.FlightObservation(contacts=w[2].contacts, pad_force_n=0.5)
        _arm, res = self.fly(w)
        assert res.stop_reason == F.STOP_FORCE

    def test_the_record_carries_the_pairs_and_serialises(self):
        import json
        _arm, res = self.fly(self.lifting())
        d = json.loads(json.dumps(res.to_dict()))
        st = d["retreat_start_exemption"]["pairs"]["r_forearm|table_top"]
        assert st["start_last_depth_m"] == 0.0003 and st["start_max_force_n"] == 5.2
        assert len(st["windows"]) == 2
