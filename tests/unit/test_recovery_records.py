"""#213 stage A: the recovery record, its context key, the store writer and the
proposal set (design note §5.1, §5.2, §6; acceptance N2).

A temporary experience store; nothing moves.  Python 3.8 compatible.
"""

import json
import os
import sys

import pytest

_HERE = os.path.dirname(__file__)
for _p in ("../../src", "../../native_mujoco", "."):
    _abs = os.path.join(_HERE, _p)
    if _abs not in sys.path:
        sys.path.insert(0, _abs)

np = pytest.importorskip("numpy")

from reachy_ai.experience import compatibility as COMPAT  # noqa: E402
from reachy_ai.experience.models import (EpisodeConfig, EpisodeStatus,  # noqa: E402
                                         RecoveryTaskSpec, SimulatorIdentity,
                                         TaskSpec)
from reachy_ai.experience.store import ExperienceStore  # noqa: E402
from reachy_ai.motion import rig_routes as R  # noqa: E402
from reachy_ai.scene.awareness import SceneModel  # noqa: E402
from reachy_ai.tasks import recovery_defaults as D  # noqa: E402
from reachy_ai.tasks.recovery import candidates as CA  # noqa: E402
from reachy_ai.tasks.recovery import guard  # noqa: E402
from reachy_ai.tasks.recovery import plan as PL  # noqa: E402
from reachy_ai.tasks.recovery import records as RC  # noqa: E402
from reachy_ai.tasks.recovery.flight import FlightResult  # noqa: E402

SCENE = os.path.join(_HERE, "../../scenes/FWDCenterLabSivaPool.yaml")
IDENT = SimulatorIdentity(model_sha256="m" * 8, scene_sha256="s" * 8,
                          scene_revision="rev1", backend_name="native_mujoco",
                          working_tree_dirty=False)
SIM = dict(backend="mujoco-remote", identity=IDENT, env={})


def out(base, **delta):
    p = dict(base)
    for k, v in delta.items():
        p[k] += v
    return p


# -- the context key --------------------------------------------------------------

class TestContextKey:
    def test_the_plain_key_has_the_three_parts(self):
        k = RC.context_key("PART210", "r2c2", "upright", "FWDCenterLabSivaPool")
        assert k == "PART210@r2c2|upright|FWDCenterLabSivaPool"

    def test_a_scene_that_differs_only_in_colour_shares_the_key(self):
        a = RC.context_key("PART210", "r2c2", "upright", "FWDCenterLabSivaPool")
        b = RC.context_key("PART210", "r2c2", "upright", "FWDCenterLabSivaPoolBlack")
        c = RC.context_key("PART210", "r2c2", "upright", "FWDCenterLabSivaPoolRandom")
        assert a == b == c
        d = RC.context_key("PART210", "r2c2", "upright", "FWDCenterLabSiva")
        assert d != a                                   # different geometry

    def test_a_recovery_adds_the_trigger_and_the_start_cluster(self):
        present = out(R.REST, r_shoulder_pitch=12.0, r_elbow_pitch=-4.0)
        k = RC.context_key("arm", "-", "-", "FWDCenterLabSivaPool",
                           trigger_code="RecoveryNeeded", present=present)
        assert k == "arm@-|-|FWDCenterLabSivaPool|RecoveryNeeded|rest:+10/+0/+0/-5"

    def test_a_recovery_key_needs_the_start_pose(self):
        with pytest.raises(ValueError):
            RC.context_key("arm", "-", "-", "x", trigger_code="RecoveryNeeded")

    def test_seeded_repeats_share_a_key_and_different_starts_do_not(self):
        base = out(R.REST, r_shoulder_pitch=12.0)
        keys = set()
        for jitter in (-1.0, -0.4, 0.0, 0.7, 1.4):
            p = out(R.REST, r_shoulder_pitch=10.0 + jitter)
            keys.add(RC.context_key("arm", "-", "-", "S", trigger_code="T", present=p))
        assert len(keys) == 1
        far = out(R.REST, r_shoulder_pitch=18.0)
        assert RC.context_key("arm", "-", "-", "S", trigger_code="T", present=far) \
            not in keys
        other_joint = out(R.REST, r_elbow_pitch=12.0)
        assert RC.context_key("arm", "-", "-", "S", trigger_code="T",
                              present=other_joint) not in keys
        other_posture = out(R.PRESENT, r_shoulder_pitch=12.0)
        assert RC.start_cluster(other_posture).startswith("present:")
        assert base

    def test_the_bin_comes_from_the_config(self, monkeypatch):
        p = out(R.REST, r_shoulder_pitch=12.0)
        assert RC.start_cluster(p) == "rest:+10/+0/+0/+0"
        monkeypatch.setattr(D, "START_CLUSTER_BIN_DEG", 2.0)
        assert RC.start_cluster(p) == "rest:+12/+0/+0/+0"

    def test_bins_round_half_up_and_are_signed(self):
        assert RC._bin(2.5) == 5 and RC._bin(2.49) == 0 and RC._bin(-2.4) == 0
        assert RC._bin(-2.6) == -5 and RC._bin(-12.0) == -10 and RC._bin(12.5) == 15


# -- the spec ---------------------------------------------------------------------------

def proposal_entry(strategy="retreat:joint", target="PRESENT", **kw):
    d = {"strategy": strategy, "target": target, "arrival_posture": "present",
         "path_summary": {"legs": 2, "swept_joint_deg": 40.0},
         "parameters": {"finish": None},
         "checks": {"candidate": "x", "verdict": {"retreat_rule_version": 1,
                                                  "passed": True, "in_v": []}}}
    d.update(kw)
    return d


def spec(**kw):
    present = out(R.REST_OUT, r_shoulder_pitch=25.0)
    args = dict(trigger_code="RecoveryNeeded", trigger_text="I will not guess a path",
                present=present, neck={"neck_roll": 0.0, "neck_pitch": 30.0,
                                       "neck_yaw": -10.0},
                scene_name="FWDCenterLabSivaPool", scene_revision="rev1",
                proposal=proposal_entry())
    args.update(kw)
    return RC.build_recovery_spec(**args)


def flight_dict(**kw):
    f = FlightResult("retreat:joint:PRESENT", "present", arrived=True, legs_flown=8,
                     legs_total=8, final_posture="present",
                     final_joints=dict(R.PRESENT),
                     object_displacement_m={"red_cube": 0.0001, "soda_can": 0.05})
    d = f.to_dict()
    d.update(kw)
    return d


class TestSpec:
    def test_it_is_a_task_spec_with_optional_fields_only(self):
        s = spec()
        assert isinstance(s, TaskSpec) and isinstance(s, RecoveryTaskSpec)
        # a TaskSpec-only dict (a row from before these fields) still reads
        old = TaskSpec(task_id="t", task_type="x").to_dict()
        assert RecoveryTaskSpec.from_dict(old).trigger_code == ""
        assert RecoveryTaskSpec.from_json(s.to_json()) == s
        assert s.task_schema_version == 1

    def test_it_carries_the_fields_of_5_1(self):
        s = spec(flight=flight_dict(), look={"zoom": "out", "poses": []},
                 confirms=[{"what": "retreat", "at": "2026-11-29T10:00:00Z"}])
        assert s.trigger_code == "RecoveryNeeded"
        assert s.start["arm_joints"]["r_shoulder_pitch"] == 25.0
        assert s.start["neck"] == {"neck_roll": 0.0, "neck_pitch": 30.0, "neck_yaw": -10.0}
        assert s.start["nearest_posture"] in ("rest", "present")
        assert s.start["nearest_worst_error_deg"] > 8
        assert s.target_posture == "present" and s.strategy == "retreat:joint"
        assert s.parameters["path_summary"]["legs"] == 2
        assert s.checks["verdict"]["retreat_rule_version"] == 1
        assert s.retreat_rule_version == 1
        assert s.look["zoom"] == "out" and s.confirms[0]["what"] == "retreat"
        assert s.flight["arrived"] is True
        assert s.outcome["posture_reached"] == "present" and s.outcome["arrived"]
        assert s.outcome["object_displacement_m"]["soda_can"] == 0.05
        assert s.outcome["over_drift_tolerance_m"] == {"soda_can": 0.05}
        assert s.values_in_force["RESEAT_RADIUS_DEG"] == D.RESEAT_RADIUS_DEG
        json.dumps(s.to_dict())

    def test_it_is_unrated_normal_mode_sim_truth_and_not_an_override(self):
        s = spec()
        assert s.mode == "normal" and s.rating is None and s.override is False
        assert s.input_source == "sim_truth"

    def test_there_is_no_way_to_write_a_rating_and_the_mode_defaults_to_normal(self):
        import inspect
        params = inspect.signature(RC.build_recovery_spec).parameters
        assert "rating" not in params                       # rated afterwards, if ever
        assert params["mode"].default == "normal"           # #214a: the mode is given
        with pytest.raises(TypeError):
            spec(rating="good")
        assert spec().mode == "normal" and spec().rating is None
        assert spec(mode="learning").mode == "learning"
        assert spec(mode="learning").rating is None
        with pytest.raises(ValueError):
            spec(mode="Learning")

    def test_an_override_record_cannot_be_written_in_normal_mode(self):
        with pytest.raises(guard.RecoveryRefused):
            spec(override=True, proposal=proposal_entry("override"))

    def test_an_unknown_strategy_is_refused(self):
        with pytest.raises(ValueError):
            spec(proposal=proposal_entry("grasp:topdown_cylinder"))

    def test_the_context_key_is_on_the_record(self):
        assert spec().context_key.startswith(
            "arm@-|-|FWDCenterLabSivaPool|RecoveryNeeded|")


# -- the writer ----------------------------------------------------------------------------

@pytest.fixture
def db(tmp_path):
    return str(tmp_path / "recovery.db")


def config():
    return EpisodeConfig(simulator_identity=IDENT, seed=0, render_mode="off",
                         record_trace=False, contact_sampling="none",
                         state_sampling="none")


def write(db, s, **kw):
    with ExperienceStore.open(db) as store:
        return RC.write_recovery_record(store, s, config(), **kw)


def row_of(db, trial_id):
    with ExperienceStore.open(db) as store:
        return store.get_trial(trial_id)


class TestWriter:
    def test_one_live_interactive_unrated_normal_trial_is_written(self, db):
        s = spec(flight=flight_dict())
        tid = write(db, s, started_at=10.0, ended_at=14.5)
        row = row_of(db, tid)
        assert row["live_interactive"] == 1
        assert row["task_type"] == "recovery" and row["study_id"] == RC.RECOVERY_STUDY_ID
        assert row["status"] == EpisodeStatus.SUCCEEDED.value and row["success"] == 1
        assert row["promotion_state"] == "unpromoted"
        meta = json.loads(row["optimizer_metadata_json"])
        assert meta["mode"] == "normal" and meta["rating"] is None
        assert meta["live_interactive"] is True and meta["override"] is False
        assert meta["input_source"] == "sim_truth"
        assert meta["context_key"] == s.context_key
        assert meta["retreat_rule_version"] == 1
        spec_row = json.loads(row["task_spec_json"])
        assert spec_row["mode"] == "normal" and spec_row["rating"] is None
        assert spec_row["strategy"] == "retreat:joint"
        result = json.loads(row["result_json"])
        assert result["wall_duration_s"] == 4.5
        assert result["final_joint_positions_deg"]["r_shoulder_pitch"] == R.PRESENT["r_shoulder_pitch"]

    def test_a_failed_attempt_is_recorded_as_failed_with_its_reason(self, db):
        s = spec(flight=flight_dict(arrived=False, stopped=True, stop_reason="contact",
                                    detail="r_forearm on red_cube"))
        row = row_of(db, write(db, s))
        assert row["status"] == EpisodeStatus.FAILED.value and row["success"] == 0
        result = json.loads(row["result_json"])
        assert "forbidden_contact" in result["hard_violations"]
        assert result["warnings"] == ["r_forearm on red_cube"]

    def test_an_operator_stop_is_cancelled_not_failed(self, db):
        s = spec(flight=flight_dict(arrived=False, stopped=True, stop_reason="abort"))
        assert row_of(db, write(db, s))["status"] == EpisodeStatus.CANCELLED.value

    def test_nothing_in_the_store_counts_it_toward_anything(self, db):
        tid = write(db, spec(flight=flight_dict()))
        with ExperienceStore.open(db) as store:
            # not a search population
            assert store.query_compatible_trials(IDENT) == []
            assert store.query_compatible_trials(IDENT, task_type="recovery") == []
            # even when live-interactive rows are asked for it is unpromoted ...
            rows = store.query_compatible_trials(IDENT, include_live_interactive=True)
            assert [r["trial_id"] for r in rows] == [tid]
            cand = COMPAT.ReuseCandidate.from_row(rows[0])
        assert cand.promotion_state == "unpromoted" and cand.live_interactive
        # ... and the reuse gate refuses it, whatever it is asked
        req = COMPAT.ReuseRequest(task_type="recovery", arm="right",
                                  route="LOWER_TO_REST", route_version=1)
        for policy in (COMPAT.ReusePolicy(),
                       COMPAT.ReusePolicy(allow_live_interactive=True)):
            assert not COMPAT.check_reuse(cand, IDENT, req, policy).allowed

    def test_no_rating_is_stored_anywhere(self, db):
        tid = write(db, spec(flight=flight_dict()))
        row = row_of(db, tid)
        blob = json.dumps(row)
        assert '"rating": null' in row["task_spec_json"] + row["optimizer_metadata_json"]
        for rated in ('"rating": "good"', '"rating": "bad"', '"rating": "acceptable"'):
            assert rated not in blob

    def test_artifacts_are_attached_with_their_sim_step_in_the_name(self, db, tmp_path):
        img = tmp_path / "look_00_left_step1234.jpg"
        img.write_bytes(b"\xff\xd8jpeg")
        tid = write(db, spec(flight=flight_dict()),
                    artifacts=[("look_00_left_sim_step_1234", str(img), "image/jpeg")])
        with ExperienceStore.open(db) as store:
            arts = store.get_artifacts(tid)
        assert [a["name"] for a in arts] == ["look_00_left_sim_step_1234"]
        assert arts[0]["size_bytes"] == 6 and arts[0]["sha256"]

    def test_keep_prunes_live_interactive_records_to_the_bound(self, db):
        ids = [write(db, spec(flight=flight_dict()), keep=2) for _ in range(4)]
        with ExperienceStore.open(db) as store:
            left = store.list_trials(RC.RECOVERY_STUDY_ID)
        assert len(left) == 2
        assert {r["trial_id"] for r in left} == set(ids[-2:])

    def test_the_never_raising_form_returns_none_on_a_store_error(self, tmp_path):
        class Broken:
            def create_trial(self, *a, **k):
                raise RuntimeError("disk full")
        assert RC.record_recovery(Broken(), spec(flight=flight_dict()), config()) is None
        with ExperienceStore.open(str(tmp_path / "ok.db")) as store:
            assert RC.record_recovery(store, spec(flight=flight_dict()), config())


# -- the proposal set ------------------------------------------------------------------------

@pytest.fixture(scope="module")
def scene():
    return SceneModel.from_yaml(SCENE)


class FakeIK:
    """The IK, injected: a pose for any target, so no 6 s host IK per lift."""

    def __init__(self, answer):
        self.answer = list(answer)

    def __call__(self, xyz, **kw):
        return list(self.answer)


@pytest.fixture(scope="module")
def retreat_plan(scene):
    present = out(R.REST_OUT, r_shoulder_pitch=25.0)
    ik = FakeIK([R.PRESENT[n] for n in R.ARM7])
    return PL.plan_recovery(present, scene=scene, trigger_code="RecoveryNeeded",
                            trigger_text="I will not guess a path from here.",
                            solve=ik, needed_posture="present",
                            lift_steps_m=(0.05, 0.10), **SIM)


class TestProposalSet:
    def test_the_one_json_shape(self, retreat_plan):
        s = retreat_plan.proposal_set
        json.dumps(s)
        assert set(s) >= {"mode", "trigger", "start", "proposals", "refused",
                          "override_available", "override_reason"}
        assert s["mode"] == "normal"
        assert s["trigger"] == {"code": "RecoveryNeeded",
                                "text": "I will not guess a path from here."}
        assert s["start"]["arm_joints"]["r_shoulder_pitch"] == 25.0
        assert s["override_available"] is False
        assert s["override_reason"] == PL.OVERRIDE_REASON
        assert "learning mode" in s["override_reason"]
        assert s["input_source"] == "sim_truth"
        assert s["values_in_force"]["RETREAT_RULE_VERSION"] == 2

    def test_each_proposal_has_the_fields_of_6(self, retreat_plan):
        props = retreat_plan.proposal_set["proposals"]
        assert props
        for p in props:
            assert set(p) >= {"id", "kind", "strategy", "target", "path_summary",
                              "checks", "look_plan", "rank", "confirm_required"}
            assert p["confirm_required"] is True
            assert p["kind"] in ("reseat", "retreat")
            assert p["checks"]["verdict"]["retreat_rule_version"] == 2
            assert p["checks"]["verdict"]["passed"] is True
            assert p["look_plan"]["zoom"] == "out" and not p["look_plan"]["refused"]
        assert [p["rank"] for p in props] == list(range(1, len(props) + 1))

    def test_the_needed_posture_is_ranked_first(self, retreat_plan):
        props = retreat_plan.proposal_set["proposals"]
        assert props[0]["arrival_posture"] == "present"
        first_rest = next(i for i, p in enumerate(props) if p["arrival_posture"] == "rest")
        assert all(p["arrival_posture"] == "present" for p in props[:first_rest])

    def test_n2_nothing_adaptive_is_in_a_normal_set(self, retreat_plan):
        s = retreat_plan.proposal_set
        PL.assert_normal_set(s)
        text = json.dumps(s)
        for key in ('"rating"', '"learned_edge', '"promoted', '"stored_strategy'):
            assert key not in text
        assert '"override_available": false' in text
        assert {p["strategy"] for p in s["proposals"]} <= set(PL.NORMAL_STRATEGIES)
        assert "override" not in {p["strategy"] for p in s["proposals"]}

    def test_assert_normal_set_catches_an_adaptive_entry(self, retreat_plan):
        import copy
        s = copy.deepcopy(retreat_plan.proposal_set)
        s["proposals"][0]["strategy"] = "override"
        with pytest.raises(AssertionError):
            PL.assert_normal_set(s)
        s = copy.deepcopy(retreat_plan.proposal_set)
        s["override_available"] = True
        with pytest.raises(AssertionError):
            PL.assert_normal_set(s)
        s = copy.deepcopy(retreat_plan.proposal_set)
        s["proposals"][0]["rating"] = None
        with pytest.raises(AssertionError):
            PL.assert_normal_set(s)

    def test_a_refused_candidate_lists_its_failing_checks_and_reverse_says_why(self, scene):
        present = out(R.REST_OUT, r_shoulder_pitch=25.0)
        # a part under the forearm at the start: nothing automatic may move it
        from reachy_ai.motion import kinematics as K
        _s, elbow, wrist, _R = K.link_frames([present[n] for n in R.ARM7])
        mid = tuple(float(v) for v in 0.5 * (elbow + wrist))
        rp = PL.plan_recovery(present, scene=scene, trigger_code="RecoveryNeeded",
                              solve=FakeIK([R.PRESENT[n] for n in R.ARM7]),
                              live_poses={"red_cube": mid}, lift_steps_m=(0.05,), **SIM)
        s = rp.proposal_set
        reasons = {r["candidate"]: r for r in s["refused"]}
        assert reasons["retreat:reverse:PRESENT"]["reason"] == "no commanded history recorded"
        failing = [r for r in s["refused"] if r["failing_checks"]]
        assert failing
        f = failing[0]["failing_checks"][0]
        assert set(f) >= {"rule", "pair", "sample", "value_m", "allowance_m", "detail"}
        assert f["rule"] == 1 and f["pair"] == "forearm|red_cube"
        # when none pass it is today's refusal, with the reasons
        if not s["proposals"]:
            assert s["refusal"].startswith("no recovery candidate passed every check")
            assert "starts" in s["refusal"]

    def test_when_nothing_passes_the_set_is_empty_and_says_so(self, scene):
        present = out(R.REST_OUT, r_shoulder_pitch=25.0)
        from reachy_ai.motion import kinematics as K
        # surround the arm: a part inside every link at the start
        _s, elbow, wrist, _R = K.link_frames([present[n] for n in R.ARM7])
        mid = tuple(float(v) for v in 0.5 * (elbow + wrist))
        rp = PL.plan_recovery(present, scene=scene, trigger_code="X",
                              live_poses={"red_cube": mid}, lift_steps_m=(0.05,), **SIM)
        # no candidate separates from a 3 cm deep start
        assert rp.proposal_set["proposals"] == [] and rp.proposals == []
        assert rp.proposal_set["refusal"]
        PL.assert_normal_set(rp.proposal_set)

    def test_a_non_simulator_backend_gets_an_empty_set_with_the_reason(self, scene):
        rp = PL.plan_recovery(out(R.REST_OUT, r_shoulder_pitch=25.0), scene=scene,
                              trigger_code="X", backend="kinematic", identity=IDENT,
                              env={})
        s = rp.proposal_set
        assert s["proposals"] == [] and "simulator backend" in s["refusal"]
        assert rp.checks == []                       # nothing was even planned

    def test_the_reseat_leads_when_it_applies_and_passes(self, scene):
        present = out(R.PRESENT, r_shoulder_roll=12.0)
        rp = PL.plan_recovery(present, scene=scene, trigger_code="RecoveryNeeded",
                              solve=FakeIK([R.PRESENT[n] for n in R.ARM7]),
                              needed_posture="present", stop_after_first=True,
                              lift_steps_m=(0.05,), **SIM)
        props = rp.proposal_set["proposals"]
        assert props[0]["id"] == "reseat:present" and props[0]["kind"] == "reseat"
        assert props[0]["strategy"] == "reseat" and len(props) == 1
        assert rp.proposal("reseat:present").candidate.contact_route == ""

    def test_the_reseat_is_absent_with_its_reason_when_the_arm_is_at_a_posture(self, scene):
        rp = PL.plan_recovery(dict(R.PRESENT), scene=scene, trigger_code="W",
                              solve=FakeIK([R.PRESENT[n] for n in R.ARM7]),
                              stop_after_first=True, lift_steps_m=(0.05,), **SIM)
        gone = [r for r in rp.proposal_set["refused"] if r["candidate"] == "reseat"]
        assert gone and "already at present" in gone[0]["reason"]

    def test_the_caller_scene_and_the_inputs_are_not_mutated(self, scene):
        before = scene.get("red_cube").center
        present = out(R.REST_OUT, r_shoulder_pitch=25.0)
        keep = dict(present)
        PL.plan_recovery(present, scene=scene, trigger_code="X", stop_after_first=True,
                         live_poses={"red_cube": (0.9, 0.9, 0.77)},
                         lift_steps_m=(0.05,),
                         solve=FakeIK([R.PRESENT[n] for n in R.ARM7]), **SIM)
        assert scene.get("red_cube").center == before and present == keep

    def test_a_proposal_flies_and_its_record_round_trips(self, retreat_plan, db):
        prop = retreat_plan.proposal(retreat_plan.proposal_set["proposals"][0]["id"])
        entry = prop.to_dict()
        s = RC.build_recovery_spec(
            trigger_code="RecoveryNeeded", trigger_text="x",
            present=out(R.REST_OUT, r_shoulder_pitch=25.0),
            scene_name="FWDCenterLabSivaPool", scene_revision="rev1",
            proposal=entry, look=entry["look_plan"], flight=flight_dict())
        tid = write(db, s)
        assert json.loads(row_of(db, tid)["task_spec_json"])["strategy"] == entry["strategy"]


    def test_the_proposals_and_the_record_carry_the_exemption_and_its_profile(self, scene, db):
        """From REST the thumb pad, palm and forearm are under the table: the
        retreat is allowed by the declared REST exemption, and every proposal
        that relies on it says which pairs, why, and their depth profile."""
        rp = PL.plan_recovery(dict(R.REST), scene=scene, trigger_code="withdrawal refused",
                              solve=FakeIK([R.PRESENT[n] for n in R.ARM7]),
                              lift_steps_m=(0.05,), needed_posture="present", **SIM)
        props = rp.proposal_set["proposals"]
        assert props
        first = props[0]
        assert first["checks"]["rest_exemption_from_start"] is True
        used = {e["link"]: e for e in first["checks"]["table_exemptions"]}
        assert set(used) == {"thumb_pad", "palm", "forearm"}
        assert "finger_pad" not in used
        for e in used.values():
            assert e["reasons"][0] == "retreat start: strictly separating"    # rule v2
            assert {"start", "min", "max", "end", "samples"} == set(e["profile_mm"])
            assert e["cleared_at_sample"] is not None
        assert first["checks"]["verdict"]["table_exemptions"] == \
            first["checks"]["table_exemptions"]
        # ... and the stored record carries the same
        s = RC.build_recovery_spec(
            trigger_code="withdrawal refused", trigger_text="x", present=dict(R.REST),
            scene_name="FWDCenterLabSivaPool", scene_revision="rev1",
            proposal=first, flight=flight_dict())
        assert s.checks["verdict"]["table_exemptions"][0]["link"] in used
        row = row_of(db, write(db, s))
        stored = json.loads(row["task_spec_json"])
        assert {e["link"] for e in stored["checks"]["verdict"]["table_exemptions"]} == set(used)
        assert stored["checks"]["declared_rest_clearance_mm"]["thumb_pad"] < 0


# -- the goal: REST or PRESENT (owner decision 2026-11-29) ---------------------------------

from test_recovery_candidates import MEASURED_STUCK  # noqa: E402


class TestGoalAndOrder:
    @pytest.fixture(scope="class")
    def scene(self):
        return SceneModel.from_yaml(SCENE)

    def plan(self, scene, present, needed, **kw):
        return PL.plan_recovery(
            present, scene=scene, trigger_code="RecoveryNeeded",
            solve=FakeIK([R.PRESENT[n] for n in R.ARM7]), lift_steps_m=(0.05,),
            needed_posture=needed, **SIM, **kw)

    def test_goal_rest_direct_reseat_then_lift_lower_then_the_retreats(self, scene):
        rp = self.plan(scene, dict(MEASURED_STUCK["pitch+15"]), "rest")
        ids = [p["id"] for p in rp.proposal_set["proposals"]]
        assert ids[0] == "reseat:rest"
        assert ids[1:3] == ["reseat:lift_lower", "reseat:lift_lower@5cm"] or \
            ids[1:3] == ["reseat:lift_lower@5cm", "reseat:lift_lower"]
        assert all(i.startswith("retreat:") for i in ids[3:]) and ids[3:]
        s = rp.proposal_set
        assert s["goal"] == "rest"
        PL.assert_normal_set(s)
        for p in s["proposals"]:
            ends_at_present = p["arrival_posture"] == "present"
            assert p["then"] == (["LOWER_TO_REST"] if ends_at_present else []), p["id"]
        ll = [p for p in s["proposals"] if p["strategy"] == "reseat:lift_lower"]
        assert ll and all(p["kind"] == "reseat" and p["checks"]["verdict"]["passed"] for p in ll)
        assert all(p["target"] == "REST" and p["arrival_posture"] == "rest" for p in ll)

    def test_no_goal_is_the_rest_goal(self, scene):
        rp = self.plan(scene, dict(MEASURED_STUCK["pitch+15"]), None)
        ids = [p["id"] for p in rp.proposal_set["proposals"]]
        assert ids[0] == "reseat:rest" and ids[1].startswith("reseat:lift_lower")
        assert any(p["then"] == ["LOWER_TO_REST"] for p in rp.proposal_set["proposals"])

    def test_goal_present_ends_at_present_and_the_instruction_continues(self, scene):
        rp = self.plan(scene, dict(MEASURED_STUCK["pitch+15"]), "present")
        props = rp.proposal_set["proposals"]
        assert props[0]["arrival_posture"] == "present"
        assert all(p["then"] == [] for p in props)           # no LOWER_TO_REST follow-on
        assert rp.proposal_set["goal"] == "present"
        # the REST re-seats are still proposed, after what ends at PRESENT
        first_rest = next(i for i, p in enumerate(props) if p["arrival_posture"] == "rest")
        assert all(p["arrival_posture"] == "present" for p in props[:first_rest])

    def test_when_the_direct_reseat_is_refused_the_lift_and_lower_comes_next(self, scene):
        rp = self.plan(scene, dict(MEASURED_STUCK["yaw-9"]), "rest")
        s = rp.proposal_set
        refused = {r["candidate"]: r for r in s["refused"]}
        assert "reseat:rest" in refused and refused["reseat:rest"]["failing_checks"]
        assert refused["reseat:rest"]["failing_checks"][0]["rule"] == 4
        ids = [p["id"] for p in s["proposals"]]
        assert ids[0].startswith("reseat:lift_lower")
        assert "reseat:rest" not in ids

    def test_the_lift_and_lower_is_never_offered_outside_a_rest_reseat_context(self, scene):
        for present, needed in ((out(R.REST_OUT, r_shoulder_pitch=25.0), "rest"),
                                (out(R.PRESENT, r_shoulder_roll=12.0), "rest"),
                                (dict(R.REST), "rest")):
            rp = self.plan(scene, present, needed)
            s = rp.proposal_set
            assert not any("lift_lower" in p["id"] for p in s["proposals"])
            assert not any("lift_lower" in r["candidate"] for r in s["refused"])
            PL.assert_normal_set(s)

    def test_a_record_can_be_made_for_the_lift_and_lower(self, scene, db):
        rp = self.plan(scene, dict(MEASURED_STUCK["pitch+15"]), "rest")
        entry = [p for p in rp.proposal_set["proposals"]
                 if p["strategy"] == "reseat:lift_lower"][0]
        s = RC.build_recovery_spec(
            trigger_code="RecoveryNeeded", trigger_text="x",
            present=dict(MEASURED_STUCK["pitch+15"]), scene_name="FWDCenterLabSivaPool",
            scene_revision="rev1", proposal=entry, flight=flight_dict())
        assert s.strategy == "reseat:lift_lower"
        assert row_of(db, write(db, s)) is not None
