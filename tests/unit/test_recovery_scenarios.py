"""#213 stage B: the seeded scenario tool (tools/recovery_scenarios).

The pure parts (starts, the A3 construction, the record assembly, the summary) and
the whole run loop against a fake panel (the real `RecoveryService` and routes over
a fake executor), a fake simulator and a fake seeder.  No stack, no robot.
Python 3.8 compatible.
"""

import copy
import json
import os
import sys

import pytest

_HERE = os.path.dirname(__file__)
_REPO = os.path.abspath(os.path.join(_HERE, "../.."))
for _p in ("web", "src", "native_mujoco", "tests/unit", "."):
    _abs = os.path.join(_REPO, _p)
    if _abs not in sys.path:
        sys.path.insert(0, _abs)

np = pytest.importorskip("numpy")

from tools.recovery_scenarios import a3 as A3  # noqa: E402
from tools.recovery_scenarios import runner as RN  # noqa: E402
from tools.recovery_scenarios import starts as S  # noqa: E402
from tools.recovery_scenarios import summary as SM  # noqa: E402
from reachy_ai.motion import rig_routes as R  # noqa: E402

SCENE = os.path.join(_REPO, "scenes", "FWDCenterLabSivaPool.yaml")


# -- starts ----------------------------------------------------------------------------------

class TestStarts:
    def test_the_same_seed_gives_the_same_start(self):
        for scen in ("A1", "A2"):
            for seed in range(1, 6):
                assert S.start_for(scen, seed) == S.start_for(scen, seed)

    def test_seeds_one_to_five_cover_both_margin_starts_and_both_kinds(self):
        got = [S.start_for("A1", k) for k in range(1, 6)]
        ids = [(g["joint"], g["offset_deg"]) for g in got]
        assert ("r_arm_yaw", -9.0) in ids and ("r_arm_yaw", -20.0) in ids
        # the margin starts are exact (no jitter): the evidence for #210 is at -9 and -20
        assert [g["jitter_deg"] for g in got if (g["joint"], g["base_offset_deg"]) in S.MARGIN_STARTS] == [0.0, 0.0]
        stuck = [g for g in got if (g["joint"], g["base_offset_deg"]) in S.A1_STUCK]
        open_ = [g for g in got if (g["joint"], g["base_offset_deg"]) in S.A1_OPEN]
        assert stuck and open_ and len(stuck) + len(open_) == 5

    def test_every_a1_start_is_the_16_of_the_stage_a_evaluation_exactly_once(self):
        order = S.a1_order()
        assert len(order) == 16 and len(set(order)) == 16
        assert set(order) == set(S.A1_STUCK) | set(S.A1_OPEN)
        assert len(S.A1_STUCK) == 7 and len(S.A1_OPEN) == 9

    @pytest.mark.parametrize("scen,lo,hi", [("A1", 9.0, 20.0), ("A2", 20.5, 45.0)])
    def test_the_jitter_never_leaves_the_scenario_range(self, scen, lo, hi):
        n = len(S.a1_order() if scen == "A1" else S.a2_order())
        for seed in range(1, 4 * n):
            st = S.start_for(scen, seed)
            assert lo - 1e-9 <= abs(st["offset_deg"]) <= hi + 1e-9
            assert abs(st["jitter_deg"]) <= S.JITTER_DEG + 1e-9
            assert (st["offset_deg"] > 0) == (st["base_offset_deg"] > 0)

    def test_all_starts_carries_no_jitter(self):
        assert all(S.start_for("A1", k, all_starts=True)["jitter_deg"] == 0.0
                   for k in range(1, 17))

    def test_a2_is_more_than_20_degrees(self):
        assert all(abs(o) > 20.0 for _j, o in S.A2_STARTS)

    def test_the_target_pose_is_rest_plus_the_offset(self):
        st = S.start_for("A1", 1)
        pose = S.target_pose(R.REST, st)
        assert pose["r_arm_yaw"] == pytest.approx(R.REST["r_arm_yaw"] - 9.0)
        assert all(pose[n] == R.REST[n] for n in R.REST if n != "r_arm_yaw")

    @pytest.mark.parametrize("text,out", [("1-5", [1, 2, 3, 4, 5]), ("2,4", [2, 4]), ("3", [3])])
    def test_seeds_parse(self, text, out):
        assert S.parse_seeds(text) == out

    @pytest.mark.parametrize("bad", ["", "0", "a", "0-3"])
    def test_bad_seeds_are_refused(self, bad):
        with pytest.raises(ValueError):
            S.parse_seeds(bad)

    def test_a3_has_no_joint_offset_start(self):
        with pytest.raises(ValueError):
            S.start_for("A3", 1)


# -- A3 construction (real crane code, host IK) -----------------------------------------------------

class TestA3:
    def test_the_deltas_are_tried_up_then_down_inside_the_range(self):
        assert A3.delta_order(0.25) == [0.25, 0.3, 0.35, 0.4, 0.45, 0.2, 0.15, 0.1, 0.05]
        assert A3.delta_order(0.45)[0] == 0.45 and A3.delta_order(0.05)[-1] == 0.45
        assert all(0.05 <= d <= 0.45 for d in A3.delta_order(0.3))

    @pytest.fixture(scope="class")
    def built(self):
        pytest.importorskip("scipy")
        return A3.build_plan(SCENE, "red_cube", "cell_r3c2")

    def test_the_finger_pad_is_placed_inside_the_allowance_by_delta(self, built):
        out = A3.construct(SCENE, "red_cube", "cell_r3c2", 0.25, built=built)
        assert out["allowance_mm"] == pytest.approx(0.494)
        assert out["clearance_mm"]["finger"] == pytest.approx(0.494 - 0.25, abs=0.01)
        assert out["clearance_mm"]["finger"] > 0.0               # not touching
        assert out["gripper_deg"] > -65.0                        # the release's narrow gap
        assert 2.0 < out["clearance_mm"]["thumb"] < 5.0
        assert out["input_source"] == "sim_truth"

    def test_a_pad_inside_the_allowance_beside_a_released_part_is_refused(self, built):
        out = A3.construct(SCENE, "red_cube", "cell_r3c2", 0.25, built=built)
        assert out["refused"] is True and out["way_out"] is None
        assert [r["label"] for r in out["reports"]] == [
            " direct", " sideways", " separating"]
        assert not any(r["ok"] for r in out["reports"])

    def test_the_trigger_is_verified_not_assumed(self):
        """Where the separating retreat can withdraw, the state is NOT a refusal and
        the tool says so (and steps the delta to one that is refused)."""
        out = A3.construct_refused(SCENE, "red_cube", "cell_r3c2", 0.45)
        assert out["requested_delta_mm"] == 0.45
        assert out["deltas_tried"][0] == {"delta_mm": 0.45, "refused": False,
                                          "way_out": "separating"}
        assert out["refused"] is True and out["delta_mm"] < 0.45
        assert 0.05 <= out["delta_mm"] <= 0.45

    def test_the_live_loop_asks_for_the_correction_that_closes_the_error(self, built):
        con = A3.construct(SCENE, "red_cube", "cell_r3c2", 0.25, built=built)
        scene, planner, plan, obs = built
        # a hand 0.3 mm too far from the part along the closing axis
        n = np.asarray([1.0, 0.0, 0.0])
        from reachy_ai.tasks import crane_pick_live as C
        off, _m = C._shifted(planner, plan, con["joints"], 0.0003 * n)
        out = A3.refine(SCENE, "red_cube", "cell_r3c2", con, off, con["gripper_deg"],
                        tuple(plan.obj.center), (1.0, 0.0, 0.0, 0.0), con["joints"])
        assert not out["within_tolerance"] and abs(out["error_mm"]) > 0.2
        again = A3.refine(SCENE, "red_cube", "cell_r3c2", con, con["joints"],
                          con["gripper_deg"], tuple(plan.obj.center), (1.0, 0.0, 0.0, 0.0),
                          con["joints"])
        assert again["within_tolerance"] and abs(again["error_mm"]) <= A3.TOLERANCE_MM


# -- the record pieces ------------------------------------------------------------------------------------

class TestRecordPieces:
    def card(self, refused):
        return {"refused": refused}

    def test_the_forearm_refusal_margin_is_in_micrometres(self):
        card = self.card([{"candidate": "reseat:rest", "failing_checks": [
            {"rule": 4, "pair": "forearm|table_top", "sample": 3, "value_m": 0.000143,
             "allowance_m": 0.0002, "detail": "x"}]}])
        out = RN.reseat_refusal(card)
        (c,) = out["checks"]
        assert c["clearance_um"] == 143.0 and c["limit_um"] == 200.0 and c["margin_um"] == -57.0

    def test_no_refusal_is_none(self):
        assert RN.reseat_refusal(self.card([])) is None
        assert RN.reseat_refusal(self.card([{"candidate": "retreat:joint:PRESENT",
                                             "failing_checks": [{"rule": 1}]}])) is None

    def test_stops_carry_their_reason_and_the_forces(self):
        fl = {"stop_reason": "contact", "detail": "r_forearm presses with 11.5 N",
              "evidence": {"flight": {"stopped": True, "legs_flown": 2, "contacts": [
                  {"leg": 1, "allowed": False, "contact": {"body1": "r_forearm", "body2": "table_top",
                                                          "samples": 9, "deepest_m": 0.0003},
                   "allowance": {"max_force_n": 11.5, "cap_n": 7.68}}]}}}
        out = RN.stops_of(fl)
        assert out[0]["stop_reason"] == "contact"
        assert out[1]["pair"] == ["r_forearm", "table_top"]
        assert out[1]["max_force_n"] == 11.5 and out[1]["cap_n"] == 7.68

    @pytest.mark.parametrize("strategy,group", [("reseat", "reseat"),
                                                ("reseat:lift_lower", "lift_lower"),
                                                ("retreat:joint", "retreat"),
                                                ("retreat:reverse", "retreat")])
    def test_kind_groups(self, strategy, group):
        assert RN.kind_group(strategy) == group

    def test_the_summary_counts_stuck_kinds_stops_and_margins(self):
        recs = [
            {"scenario": "A1", "seed": 1, "stuck": False, "recovered_by": "lift_lower",
             "final_posture": "rest", "plans": [{"reseat_refusal": {"checks": [
                 {"pair": "forearm|table_top", "margin_um": -57.0}]}}],
             "start": {"start_id": "r_arm_yaw -9"},
             "attempts": [{"proposal_id": "x", "stops": [{"stop_reason": "contact", "max_force_n": 11.0}]}],
             "plan_seconds": [50.0], "flight_seconds": [40.0], "total_recovery_seconds": 95.0},
            {"scenario": "A1", "seed": 2, "stuck": True, "recovered_by": None,
             "final_posture": None, "plans": [{}], "attempts": [], "plan_seconds": [60.0],
             "flight_seconds": [], "total_recovery_seconds": 61.0},
            {"scenario": "A3", "seed": 1, "stuck": None, "plans": [], "attempts": []},
        ]
        s = SM.summarise(recs)
        assert s["A1"]["stuck_runs"] == 1 and s["A1"]["recoveries_by_kind"] == {"lift_lower": 1}
        assert s["A1"]["plan_seconds"]["max"] == 60.0 and s["A1"]["stops_with_forces"][0]["seed"] == 1
        assert s["A1"]["forearm_refusal_margins_um"][0]["margins"] == [-57.0]
        assert s["A3"]["not_reproduced"] == 1 and s["A3"]["stuck_runs"] == 0

    def test_the_summary_reports_stuck_causes_look_coverage_and_the_two_margin_starts(self):
        last = {"proposal": "x", "arrived": False, "status": "failed", "stop_reason": "contact",
                "pair": ["r_gripper_thumb", "table_top"], "max_force_n": 9.4, "cap_n": 0.0}
        recs = [
            {"scenario": "A1", "seed": 1, "stuck": True, "recovered": False, "recovered_by": None,
             "final_posture": "rest", "stuck_note": "the arm reads rest but no flown proposal arrived",
             "start": {"start_id": "r_arm_yaw -9"}, "last_flight": last,
             "plans": [{"reseat_refusal": {"checks": [{"pair": "forearm|table_top", "margin_um": -57.0}]}}],
             "attempts": [{"proposal_id": "x", "workspace": {"inside": 200, "outside": 50,
                                                              "shadow_fraction": 0.01}}]},
            {"scenario": "A1", "seed": 3, "stuck": False, "recovered": True, "recovered_by": "reseat",
             "final_posture": "rest", "start": {"start_id": "r_arm_yaw -20"},
             "plans": [{"reseat_refusal": {"checks": [{"pair": "forearm|table_top", "margin_um": -12.5}]}}],
             "attempts": [{"proposal_id": "y", "workspace": {"inside": 100, "outside": 10,
                                                              "shadow_fraction": 0.0}}]},
        ]
        a1 = SM.summarise(recs)["A1"]
        assert a1["stuck_runs"] == 1 and a1["recovered_runs"] == 1
        (cause,) = a1["stuck_detail"]
        assert cause["start"] == "r_arm_yaw -9" and cause["final_posture"] == "rest"
        assert cause["last_flight"]["pair"] == ["r_gripper_thumb", "table_top"]
        assert cause["last_flight"]["max_force_n"] == 9.4 and "no flown proposal arrived" in cause["note"]
        cov = a1["look_coverage"]
        assert cov["inside_points"]["max"] == 200 and cov["outside_points"]["total"] == 60
        assert cov["shadow_fraction_of_inside"]["max"] == 0.01
        assert a1["direct_reseat_forearm_margin_um_by_start"] == {
            "r_arm_yaw -9": [-57.0], "r_arm_yaw -20": [-12.5]}

    def test_the_manifest_records_hashes_and_the_command(self):
        m = SM.manifest(_REPO, SCENE, ["x", "run"], {"seeds": [1]})
        assert len(m["scene_sha256"]) == 64 and len(m["model_sha256"]) == 64
        assert m["argv"] == ["x", "run"] and m["settings"] == {"seeds": [1]}


# -- the run loop, against a fake panel -----------------------------------------------------------------------

import test_panel_recovery as TP  # noqa: E402  (the service fakes)
from panel_routes import PanelRoutes  # noqa: E402
from tasks import Capabilities  # noqa: E402


class FakeSim:
    def __init__(self):
        self.arm = dict(R.REST)
        self.placed = []

    def state(self):
        return {"arm": dict(self.arm), "objects": [
            {"object_id": "red_cube", "pos_xyz": [0.3, -0.1, 0.8], "quat_wxyz": [1, 0, 0, 0]}]}

    def place(self, obj, cell):
        self.placed.append((obj, cell))
        return {"ok": True}


class FakeSeeder:
    def __init__(self, sim):
        self.sim, self.calls = sim, []

    def seed(self, waypoints, hold_s=1.0, timeout_s=0):
        self.calls.append(waypoints)
        self.sim.arm.update(waypoints[-1]["pose"])
        return dict(self.sim.arm)


class FakePanel:
    """The real routes and service; `/tasks` is scripted."""

    def __init__(self, routes, task_state="failed", recovery_needed=True):
        self.routes = routes
        self.task_state = task_state
        self.recovery_needed = recovery_needed
        self.posts = []

    def get(self, path):
        if path == "/head-follow":
            return 200, {"enabled": True}
        if path.startswith("/tasks/"):
            return 200, {"task_id": "t1", "state": self.task_state, "detail": "stuck",
                         "execution_evidence": {"recovery_needed": self.recovery_needed}}
        return self.routes.handle_get(path, "s1")

    def post(self, path, body=None):
        self.posts.append((path, body))
        if path == "/tasks":
            return 202, {"task_id": "t1", "state": "planning"}
        return self.routes.handle_post(path, "s1", body or {})


@pytest.fixture
def rig(planned, tmp_path, monkeypatch):
    svc, ex, link = TP.make(planned, tmp_path)
    routes = PanelRoutes(lambda: None, Capabilities(), recipes=None, language=None,
                         recovery=svc)
    sim = FakeSim()
    monkeypatch.setattr(RN, "arm_from_state", lambda st: dict(st["arm"]))
    # a recovery that arrives moves the fake arm to its posture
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
                       interval_s=0.0)
    yield runner, panel, sim, ex, svc
    svc.shutdown()


planned = TP.planned          # the module-scoped real planning result


class TestRunLoop:
    def test_an_a1_run_triggers_plans_confirms_flies_and_records(self, rig):
        runner, panel, sim, ex, _svc = rig
        ex.fly_result = dict(ex.fly_result, final_posture="rest")
        rec = runner.run_joint_start("A1", 1)
        assert rec["start"]["start_id"] == "r_arm_yaw -9"
        assert rec["trigger"]["observed"] and rec["trigger"]["code"] == "RecoveryNeeded"
        assert rec["trigger"]["instruction"] == "rest your forearm on the table"
        assert len(rec["plans"]) == 1 and rec["plans"][0]["proposal_ids"]
        assert rec["plans"][0]["seconds"] >= 0.0
        (att,) = rec["attempts"]
        assert att["state"] == "done" and att["flight"]["status"] == "moved"
        assert rec["final_posture"] == "rest" and rec["stuck"] is False
        assert rec["recovered_by"] in ("reseat", "lift_lower", "retreat")
        assert rec["head_follow"] == {"enabled": True}
        assert rec["total_recovery_seconds"] >= 0.0 and rec["flight_seconds"]
        # the operator confirm was this proposal's own
        confirms = [b for p, b in panel.posts if p == "/recovery/confirm"]
        assert confirms == [{"recovery_id": rec["plans"][0]["recovery_id"],
                             "proposal_id": att["proposal_id"]}]

    def test_the_record_carries_each_proposals_look_and_its_exemption(self, rig):
        runner, panel, sim, ex, _svc = rig
        ex.fly_result = dict(ex.fly_result, final_posture="rest")
        rec = runner.run_joint_start("A1", 1)
        looks = rec["plans"][0]["looks"]
        assert looks and all({"proposal", "action", "refused_by", "exempt", "shadow_fraction",
                              "coverage"} <= set(x) for x in looks)
        assert looks[0]["action"] == "proceed"
        assert "exemption" in rec["attempts"][0] and "look" in rec["attempts"][0]

    def test_the_seeded_start_is_put_at_rest_plus_the_offset_and_measured(self, rig):
        runner, _p, sim, ex, _s = rig
        runner.run_joint_start("A1", 1)
        seeds = runner.seeder.calls
        starts = [c for c in seeds if c[-1]["pose"].get("r_arm_yaw") == pytest.approx(R.REST["r_arm_yaw"] - 9.0)]
        assert starts, seeds

    def test_a_stopped_flight_is_replanned_from_where_it_stopped_with_another_kind(self, rig):
        runner, panel, sim, ex, _s = rig
        ex.fly_result = {"status": "failed", "detail": "a contact the rules do not allow",
                         "final_posture": None, "evidence": {"recovery": {"flight": {
                             "arrived": False, "stopped": True, "stop_reason": "contact"}}}}
        rec = runner.run_joint_start("A1", 3)
        # the fixture's set holds only retreats: after one stopped retreat the
        # re-plan has no proposal of an UNTRIED kind, so it is reported, not flown
        assert len(rec["attempts"]) == 1 and len(rec["plans"]) == 2
        assert "untried kind" in rec["note"]
        # every later plan names the earlier recovery, and a kind is not flown twice
        plans = [b for p, b in panel.posts if p == "/recovery/plan"]
        assert "previous_recovery_id" not in plans[0]
        assert len(plans) == 2 and plans[1]["previous_recovery_id"] == rec["plans"][0]["recovery_id"]
        assert rec["stuck"] is True and rec["recovered_by"] is None
        assert all(a["flight"]["stop_reason"] == "contact" for a in rec["attempts"])
        assert all(a["stops"] for a in rec["attempts"])

    def test_a_stopped_flight_is_stuck_even_when_the_arm_reads_rest(self, rig):
        """A1 yaw -9 and pitch +15 (owner, 2026-11-30): a flight that stops short can leave
        the arm inside REST's tolerance.  Nothing arrived, so the run is STUCK."""
        runner, panel, sim, ex, _s = rig
        ex.fly_result = {"status": "failed", "detail": "r_gripper_thumb presses the table",
                         "final_posture": None, "stop_reason": "contact",
                         "evidence": {"recovery": {"flight": {
                             "arrived": False, "stopped": True, "stop_reason": "contact",
                             "contacts": [{"leg": 0, "allowed": False,
                                           "contact": {"body1": "r_gripper_thumb",
                                                       "body2": "table_top", "samples": 4,
                                                       "deepest_m": 0.0007},
                                           "allowance": {"max_force_n": 9.4, "cap_n": 0.0}}]}}}}
        real = ex.run_recovery_job

        def run(kind, job, **kw):
            out = real(kind, job, **kw)
            if kind == "recovery_fly":
                sim.arm.update(R.REST)                  # the stopped arm is within tolerance
            return out
        ex.run_recovery_job = run
        rec = runner.run_joint_start("A1", 1)
        assert rec["final_posture"] == "rest"
        assert rec["stuck"] is True and rec["recovered"] is False and rec["recovered_by"] is None
        assert "no flown proposal arrived" in rec["stuck_note"]
        lf = rec["last_flight"]
        assert lf["arrived"] is False and lf["stop_reason"] == "contact"
        assert lf["pair"] == ["r_gripper_thumb", "table_top"] and lf["max_force_n"] == 9.4

    def test_an_arrival_with_the_arm_not_at_rest_or_present_is_stuck(self, rig):
        runner, panel, sim, ex, _s = rig
        ex.fly_result = dict(ex.fly_result, final_posture="rest")
        real = ex.run_recovery_job

        def run(kind, job, **kw):
            out = real(kind, job, **kw)
            if kind == "recovery_fly":
                sim.arm["r_arm_yaw"] = R.REST["r_arm_yaw"] + 30.0    # the simulator disagrees
            return out
        ex.run_recovery_job = run
        rec = runner.run_joint_start("A1", 1)
        assert rec["attempts"][0]["arrived"] is True
        assert rec["final_posture"] is None and rec["stuck"] is True and rec["recovered_by"] is None

    def test_a_recovery_that_arrived_records_its_last_flight_and_the_workspace(self, rig):
        runner, panel, sim, ex, _s = rig
        ex.fly_result = dict(ex.fly_result, final_posture="rest")
        rec = runner.run_joint_start("A1", 1)
        assert rec["recovered"] is True and rec["stuck"] is False
        assert rec["last_flight"]["arrived"] is True and rec["last_flight"]["pair"] is None
        w = rec["attempts"][0]["workspace"]
        assert w["inside"] > 0 and w["outside"] > 0 and w["swept_total"] == w["inside"] + w["outside"]
        assert w["shadow_fraction"] is not None
        assert rec["plans"][0]["looks"][0]["workspace"]["inside"] == w["inside"]

    def test_a_trigger_that_is_not_recovery_needed_is_recorded_as_such(self, rig):
        runner, panel, sim, ex, _s = rig
        panel.recovery_needed = False
        rec = runner.run_joint_start("A2", 1)
        assert rec["trigger"]["observed"] is False and rec["trigger"]["code"] == "manual"

    def test_no_proposal_is_a_stuck_run_with_the_reason(self, rig, planned):
        runner, panel, sim, ex, svc = rig
        empty = copy.deepcopy(planned)
        empty["recovery"]["proposal_set"]["proposals"] = []
        empty["recovery"]["proposal_set"]["refusal"] = "no recovery passed its checks"
        ex.planned = empty
        sim.arm.update(R.REST)
        rec = runner.run_joint_start("A2", 2)
        assert rec["attempts"] == [] and "no proposal" in rec["note"]
        assert rec["stuck"] is True

    def test_the_record_is_written_as_json(self, rig, tmp_path):
        runner, *_ = rig
        rec = runner.run_joint_start("A1", 1)
        path = runner.write(rec)
        assert os.path.basename(path) == "A1_seed1.json"
        assert json.load(open(path))["scenario"] == "A1"

    def test_goal_present_asks_for_a_wave(self, rig, planned, tmp_path, monkeypatch):
        runner, panel, sim, ex, svc = rig
        runner.goal, runner.instruction = "present", RN.INSTRUCTIONS["present"]
        rec = runner.run_joint_start("A1", 5)
        assert rec["trigger"]["instruction"] == "wave" and rec["goal"] == "present"
        plans = [b for p, b in panel.posts if p == "/recovery/plan"]
        assert plans[0]["needed_posture"] == "present"

    def test_the_forearm_margin_of_a_refused_direct_reseat_is_in_the_plan_record(self, rig, planned):
        runner, panel, sim, ex, svc = rig
        withref = copy.deepcopy(planned)
        withref["recovery"]["proposal_set"]["refused"].append(
            {"candidate": "reseat:rest", "reason": "", "failing_checks": [
                {"rule": 4, "pair": "forearm|table_top", "sample": 2, "value_m": 0.000143,
                 "allowance_m": 0.0002, "detail": "x"}]})
        ex.planned = withref
        rec = runner.run_joint_start("A1", 1)
        (c,) = rec["plans"][0]["reseat_refusal"]["checks"]
        assert c["margin_um"] == -57.0


class TestRunA3:
    def fake_a3(self, monkeypatch, refused=True):
        con = {"object_id": "red_cube", "delta_mm": 0.25, "allowance_mm": 0.494,
               "target_finger_mm": 0.244, "clearance_mm": {"thumb": 3.3, "finger": 0.244},
               "joints": [float(R.PRESENT[n]) for n in RN._ARM7], "gripper_deg": -57.0,
               "refused": True, "way_out": None, "reports": [], "ladder": [
                   [float(R.PRESENT[n]) for n in RN._ARM7]] * 2}
        monkeypatch.setattr(A3, "construct_refused", lambda *a, **k: dict(con))
        monkeypatch.setattr(A3, "refine", lambda *a, **k: {
            "clearance_mm": {"thumb": 3.3, "finger": 0.25}, "error_mm": 0.006,
            "within_tolerance": True, "next_commanded": con["joints"],
            "way_out": None if refused else "separating", "refused": refused,
            "reports": [{"label": " direct", "ok": False}]})

    def test_an_a3_run_places_the_part_seeds_the_hand_and_recovers(self, rig, monkeypatch):
        runner, panel, sim, ex, _s = rig
        self.fake_a3(monkeypatch)
        ex.fly_result = dict(ex.fly_result, final_posture="rest")
        rec = runner.run_a3(3)
        assert sim.placed == [("red_cube", "r3c2")]
        assert rec["requested_delta_mm"] == 0.25
        assert rec["trigger"]["code"] == "withdrawal refused" and rec["trigger"]["plan_way_out_refused"]
        assert rec["measured_construction"]["refused"] is True
        assert rec["final_posture"] == "rest" and rec["stuck"] is False
        plan = [b for p, b in panel.posts if p == "/recovery/plan"][0]
        assert plan["trigger"]["code"] == "withdrawal refused" and "withdrawal refused" in plan["trigger"]["text"]

    def test_a_state_whose_way_out_is_not_refused_is_not_a_trigger(self, rig, monkeypatch):
        runner, panel, sim, ex, _s = rig
        self.fake_a3(monkeypatch, refused=False)
        rec = runner.run_a3(1)
        assert rec["stuck"] is None and "NOT refused" in rec["note"]
        assert [b for p, b in panel.posts if p == "/recovery/plan"] == []

    def test_the_a3_deltas_are_seeded_inside_the_range(self, rig, monkeypatch):
        runner, *_ = rig
        self.fake_a3(monkeypatch)
        got = [runner.run_a3(s)["requested_delta_mm"] for s in range(1, 6)]
        assert got == [0.05, 0.15, 0.25, 0.35, 0.45]


# -- the clients -------------------------------------------------------------------------------------------

class TestClients:
    def test_the_arm_is_read_from_a_state_message_in_sdk_degrees(self):
        from joint_map import by_name
        from tools.recovery_scenarios import client as CL
        rad = by_name("r_shoulder_pitch").sdk_deg_to_mjcf_rad(10.5)
        state = {"joints": [{"name": "r_shoulder_pitch", "position_rad": rad},
                            {"name": "l_shoulder_pitch", "position_rad": 1.0},
                            {"name": "r_nope", "position_rad": 0.0}]}
        out = CL.arm_from_state(state)
        assert out == {"r_shoulder_pitch": pytest.approx(10.5)}

    def test_an_object_is_read_from_a_state_message(self):
        from tools.recovery_scenarios import client as CL
        st = {"objects": [{"object_id": "a", "pos_xyz": [1, 2, 3], "quat_wxyz": [1, 0, 0, 0]}]}
        assert CL.object_from_state(st, "a") == ((1, 2, 3), (1, 0, 0, 0))
        assert CL.object_from_state(st, "b") is None

    def test_the_seeder_copies_the_helper_in_and_returns_the_measured_joints(self):
        from tools.recovery_scenarios import client as CL
        calls = []

        class Done:
            returncode = 0
            stdout = 'noise\n{"measured": {"r_arm_yaw": 1.5}}\n'
            stderr = ""

        def run(cmd, **kw):
            calls.append(cmd)
            return Done()
        sd = CL.DockerSeeder("c1", run=run)
        out = sd.seed([{"pose": {"r_arm_yaw": 1.5}, "seconds": 1.0}])
        assert out == {"r_arm_yaw": 1.5}
        assert calls[0][:2] == ["docker", "cp"] and calls[0][-1] == "c1:/tmp/rs_seed.py"
        assert calls[1][:4] == ["docker", "exec", "-e", "PYTHONPATH=/opt/src"]
        spec = json.loads(calls[1][-1])
        assert spec["port"] == 50051 and spec["waypoints"][0]["seconds"] == 1.0

    def test_a_failed_seed_raises_with_the_reason(self):
        from tools.recovery_scenarios import client as CL

        class Bad:
            returncode = 1
            stdout = ""
            stderr = "boom"
        sd = CL.DockerSeeder("c1", run=lambda cmd, **kw: Bad())
        sd._installed = True
        with pytest.raises(RuntimeError, match="boom"):
            sd.seed([{"pose": {}, "seconds": 1.0}])

    def test_the_container_helper_parses_on_python_38_and_names_the_sdk_port(self):
        import ast
        path = os.path.join(_REPO, "tools", "recovery_scenarios", "container_seed.py")
        src = open(path).read()
        ast.parse(src, feature_version=(3, 8))
        assert "camera_port=port" in src and "sdk_port=port" in src

    def test_the_list_command_prints_the_starts(self, capsys):
        from tools.recovery_scenarios.__main__ import main
        assert main(["list"]) == 0
        out = capsys.readouterr().out
        assert "A1 16 starts" in out and "A2 8 starts" in out and "A3:" in out
