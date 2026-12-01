"""#213 stage A: the REST re-seat's minimum correction (design note §1), the
provisional defaults (§0.1) and the simulator-only guard (N4).

Python 3.8 compatible.  Nothing moves.
"""

import os
import sys

import pytest

_ROOT = os.path.join(os.path.dirname(__file__), "..", "..")
sys.path.insert(0, os.path.join(_ROOT, "src"))

from reachy_ai.experience.models import SimulatorIdentity  # noqa: E402
from reachy_ai.motion import rig_routes as R  # noqa: E402
from reachy_ai.tasks import recovery_defaults as D  # noqa: E402
from reachy_ai.tasks.recovery import guard  # noqa: E402
from reachy_ai.tasks.recovery import reseat as RS  # noqa: E402


def out(base, **delta):
    p = dict(base)
    for k, v in delta.items():
        p[k] += v
    return p


# -- §0.1: the one config module --------------------------------------------

class TestDefaults:
    def test_the_provisional_values_are_the_design_note_values(self):
        assert D.RESEAT_RADIUS_DEG == 25           # 20 -> 25, owner 2026-11-30
        assert D.RESEAT_LANDING_MARGIN_DEG == 2
        assert D.RECOVER_SPEED_DEG_S == 10
        assert D.RECOVER_LEG_MAX_DEG == 5
        assert D.RETREAT_LIFT_STEPS_M == (0.05, 0.10, 0.15)
        assert D.LOOK_MAX_POSES == 4
        assert D.START_CLUSTER_BIN_DEG == 5
        assert D.RETREAT_RULE_VERSION == 2         # retreat start: separating
        assert D.RESEAT_CONTACT_FORCE_FACTOR == 1.5

    def test_the_first_lift_step_is_the_existing_point_lift_step(self):
        assert D.RETREAT_LIFT_STEPS_M[0] == R.POINT_LIFT_STEP

    def test_later_issues_constants_are_not_here_yet(self):
        assert D.PROMOTION_K == 3                    # owner-set, #214a
        for name in ("ORIENTATION_UPRIGHT_MAX_DEG",
                     "ORIENTATION_LYING_MIN_DEG", "SEED_POSE_JITTER_MM",
                     "SEED_YAW_JITTER_DEG"):
            assert not hasattr(D, name)

    def test_values_in_force_names_the_new_rows(self):
        v = D.values_in_force()
        for name in ("RESEAT_RADIUS_DEG", "RESEAT_LANDING_MARGIN_DEG",
                     "RECOVER_SPEED_DEG_S", "RECOVER_LEG_MAX_DEG",
                     "RETREAT_LIFT_STEPS_M", "LOOK_MAX_POSES",
                     "START_CLUSTER_BIN_DEG", "RETREAT_RULE_VERSION",
                     "RESEAT_CONTACT_FORCE_FACTOR"):
            assert name in v

    def test_values_in_force_reads_back_equal_after_json(self):
        import json
        v = D.values_in_force()
        assert json.loads(json.dumps(v)) == v
        assert v["RETREAT_LIFT_STEPS_M"] == [0.05, 0.1, 0.15]

    def test_the_re_seat_reads_the_radius_and_margin_from_the_config(self, monkeypatch):
        """Nothing restates the numbers: change the config, the behaviour moves."""
        present = out(R.REST, r_shoulder_pitch=12.0)
        plan, _ = RS.reseat_plan(present)
        assert plan is not None
        monkeypatch.setattr(D, "RESEAT_RADIUS_DEG", 12.0)
        assert RS.reseat_plan(present)[0] is not None
        monkeypatch.setattr(D, "RESEAT_RADIUS_DEG", 11.0)
        plan, why = RS.reseat_plan(present)
        assert plan is None and "11" in why
        monkeypatch.setattr(D, "RESEAT_RADIUS_DEG", 20.0)
        monkeypatch.setattr(D, "RESEAT_LANDING_MARGIN_DEG", 1.0)
        plan, _ = RS.reseat_plan(present)
        assert plan.target["r_shoulder_pitch"] == pytest.approx(R.REST["r_shoulder_pitch"] + 7.0)


# -- the posture tolerance ----------------------------------------------------

def test_the_posture_tolerance_is_a_name_with_the_value_posture_of_always_had():
    assert R.POSTURE_TOL_DEG == 8.0
    near = out(R.REST, r_shoulder_pitch=7.9)
    far = out(R.REST, r_shoulder_pitch=8.1)
    assert R.posture_of(near) == "rest" and R.posture_of(far) is None
    import inspect
    default = inspect.signature(R.posture_of).parameters["tol"].default
    assert default == R.POSTURE_TOL_DEG


# -- when it applies ------------------------------------------------------------

class TestWhen:
    def test_at_a_posture_there_is_nothing_to_re_seat(self):
        plan, why = RS.reseat_plan(dict(R.REST))
        assert plan is None and "already at rest" in why

    @pytest.mark.parametrize("posture", ["rest", "present"])
    @pytest.mark.parametrize("joint", list(R.GROSS_JOINTS))
    @pytest.mark.parametrize("delta", [-20.0, -9.0, 9.0, 20.0])
    def test_9_to_20_degrees_out_on_any_gross_joint_is_re_seated(
            self, posture, joint, delta):
        base = R.POSTURES[posture]
        plan, why = RS.reseat_plan(out(base, **{joint: delta}))
        assert plan is not None, why
        assert plan.posture == posture

    @pytest.mark.parametrize("joint", list(R.GROSS_JOINTS))
    def test_beyond_the_radius_goes_to_the_retreat(self, joint):
        plan, why = RS.reseat_plan(out(R.REST, **{joint: 25.5}))
        assert plan is None
        assert "checked retreat" in why

    @pytest.mark.parametrize("joint", list(R.GROSS_JOINTS))
    @pytest.mark.parametrize("delta", [20.2, -20.2, 24.9, -25.0])
    def test_a_start_the_physics_carried_just_past_20_degrees_is_re_seated(
            self, joint, delta):
        """#213 follow-up (owner 2026-11-30): the radius is 25 deg because the
        physics overshoots a seeded A1 start (A1 seed 5 settled 20.2 deg from
        REST and got no re-seat).  Fails if the radius goes back to 20."""
        plan, why = RS.reseat_plan(out(R.REST, **{joint: delta}))
        assert plan is not None, why
        assert plan.posture == "rest" and plan.radius_deg == 25.0

    def test_the_nearest_posture_by_the_largest_gross_error_wins(self):
        # halfway between REST and PRESENT is outside the radius of both
        mid = {n: 0.5 * (R.REST[n] + R.PRESENT[n]) for n in R.R_JOINTS}
        plan, why = RS.reseat_plan(mid)
        assert plan is None
        # a pose 12 deg off REST and far from PRESENT is REST's
        plan, _ = RS.reseat_plan(out(R.REST, r_elbow_pitch=12.0))
        assert plan.posture == "rest"

    def test_a_missing_joint_raises(self):
        p = dict(R.REST)
        del p["r_arm_yaw"]
        with pytest.raises(ValueError):
            RS.reseat_plan(p)


# -- the minimum correction -------------------------------------------------------

class TestCorrection:
    def room(self):
        return R.POSTURE_TOL_DEG - D.RESEAT_LANDING_MARGIN_DEG       # 6

    def test_a_joint_inside_tolerance_minus_margin_does_not_move(self):
        present = out(R.REST, r_shoulder_pitch=12.0, r_elbow_pitch=5.5, r_arm_yaw=-3.0)
        plan, _ = RS.reseat_plan(present)
        for n in ("r_elbow_pitch", "r_arm_yaw", "r_shoulder_roll"):
            assert plan.target[n] == present[n]
            assert n not in plan.correction

    def test_a_joint_outside_goes_to_p_plus_sign_times_6(self):
        up = out(R.REST, r_shoulder_pitch=12.0)
        plan, _ = RS.reseat_plan(up)
        assert plan.target["r_shoulder_pitch"] == pytest.approx(R.REST["r_shoulder_pitch"] + 6.0)
        down = out(R.REST, r_shoulder_roll=-15.0)
        plan, _ = RS.reseat_plan(down)
        assert plan.target["r_shoulder_roll"] == pytest.approx(R.REST["r_shoulder_roll"] - 6.0)

    def test_a_joint_between_6_and_8_degrees_still_moves_to_6(self):
        """It is inside the posture tolerance, but not inside it with the
        margin: the correction aims 2 deg inside, not at the edge."""
        present = out(R.REST, r_shoulder_pitch=7.0, r_elbow_pitch=12.0)
        plan, _ = RS.reseat_plan(present)
        assert plan.target["r_shoulder_pitch"] == pytest.approx(R.REST["r_shoulder_pitch"] + 6.0)

    @pytest.mark.parametrize("posture", ["rest", "present"])
    @pytest.mark.parametrize("joint", list(R.GROSS_JOINTS))
    @pytest.mark.parametrize("delta", [-20.0, -9.0, 9.0, 20.0])
    def test_the_landing_is_recognised_by_posture_of_with_room_to_spare(
            self, posture, joint, delta):
        plan, _ = RS.reseat_plan(out(R.POSTURES[posture], **{joint: delta}))
        assert R.posture_of(plan.target) == posture
        err = max(abs(plan.target[n] - R.POSTURES[posture][n]) for n in R.GROSS_JOINTS)
        assert err <= R.POSTURE_TOL_DEG - D.RESEAT_LANDING_MARGIN_DEG + 1e-9

    def test_forearm_yaw_and_both_wrist_angles_are_held(self):
        present = out(R.REST, r_shoulder_pitch=15.0, r_forearm_yaw=30.0,
                      r_wrist_pitch=20.0, r_wrist_roll=25.0)
        plan, _ = RS.reseat_plan(present)
        for n in ("r_forearm_yaw", "r_wrist_pitch", "r_wrist_roll"):
            assert plan.target[n] == present[n]
            assert n not in plan.correction

    def test_a_hand_wider_than_rests_aperture_is_shut_to_it(self):
        present = out(R.REST, r_shoulder_pitch=12.0)
        present["r_gripper"] = -10.0                    # open: wider than SHUT (20)
        plan, _ = RS.reseat_plan(present)
        assert plan.target["r_gripper"] == R.SHUT
        assert plan.correction["r_gripper"] == pytest.approx(30.0)

    def test_a_hand_already_narrower_is_left_alone(self):
        present = out(R.PRESENT, r_shoulder_pitch=12.0)
        present["r_gripper"] = R.SHUT                   # shut: narrower than OPEN
        plan, _ = RS.reseat_plan(present)
        assert plan.target["r_gripper"] == R.SHUT
        assert "r_gripper" not in plan.correction

    def test_a_hand_wider_than_presents_aperture_is_narrowed_to_it(self):
        present = out(R.PRESENT, r_shoulder_pitch=12.0)
        present["r_gripper"] = -60.0
        plan, _ = RS.reseat_plan(present)
        assert plan.target["r_gripper"] == R.OPEN

    def test_the_plan_is_plain_json_and_carries_what_decided_it(self):
        import json
        plan, _ = RS.reseat_plan(out(R.REST, r_shoulder_pitch=12.0))
        d = plan.to_dict()
        json.dumps(d)
        assert d["posture"] == "rest" and d["tolerance_deg"] == 8.0
        assert d["gross_errors_deg"]["r_shoulder_pitch"] == pytest.approx(12.0)
        assert plan.end_contacts_rest
        pres, _ = RS.reseat_plan(out(R.PRESENT, r_shoulder_pitch=12.0))
        assert not pres.end_contacts_rest


# -- N4: simulator only ---------------------------------------------------------

SIM = SimulatorIdentity(model_sha256="abc123", backend_name="native_mujoco")


class TestSimOnlyGuard:
    def test_the_simulator_backend_and_identity_are_allowed(self):
        assert guard.recovery_allowed("mujoco-remote", SIM, env={}) == (True, "")

    def test_the_panels_sdk_bridge_identity_is_a_simulator_identity(self):
        ident = SimulatorIdentity(model_sha256="abc", backend_name="sdk_bridge")
        assert guard.recovery_allowed("mujoco-remote", ident, env={})[0]

    @pytest.mark.parametrize("backend", ["kinematic", "fixture", "gazebo", "", None,
                                         "robot", "reachy"])
    def test_a_non_simulator_backend_is_refused(self, backend):
        ok, why = guard.recovery_allowed(backend, SIM, env={})
        assert not ok and "simulator" in why

    def test_no_identity_or_one_without_a_model_is_refused(self):
        assert not guard.recovery_allowed("mujoco-remote", None, env={})[0]
        empty = SimulatorIdentity(model_sha256="", backend_name="native_mujoco")
        ok, why = guard.recovery_allowed("mujoco-remote", empty, env={})
        assert not ok and "does not name a simulator" in why

    def test_an_identity_that_is_not_a_simulator_is_refused(self):
        robot = SimulatorIdentity(model_sha256="abc", backend_name="reachy_robot")
        assert not guard.recovery_allowed("mujoco-remote", robot, env={})[0]

    def test_physical_motion_enabled_is_refused(self):
        ok, why = guard.recovery_allowed("mujoco-remote", SIM,
                                         env={"REACHY_ENABLE_MOTION": "true"})
        assert not ok and "REACHY_ENABLE_MOTION" in why

    def test_the_require_form_raises_with_the_reason(self):
        with pytest.raises(guard.RecoveryRefused) as exc:
            guard.require_recovery_allowed("kinematic", SIM, env={})
        assert "simulator backend" in str(exc.value)

    def test_the_default_mode_is_normal_and_learning_is_sim_only(self):
        # #214a: the mode is no module constant; it is given, normal by default
        assert not hasattr(guard, "RECOVERY_MODE")
        assert guard.DEFAULT_MODE == "normal" and guard.MODES == ("normal", "learning")
        assert guard.effective_mode("learning", "mujoco-remote", SIM, env={}) == ("learning", "")
        mode, why = guard.effective_mode("learning", "kinematic", SIM, env={})
        assert mode == "normal" and "simulator" in why
        for asked in (None, "", "LEARNING", "override", "normal"):
            assert guard.effective_mode(asked, "mujoco-remote", SIM, env={})[0] == "normal"
        with pytest.raises(guard.RecoveryRefused, match="learning mode"):
            guard.require_learning("normal", "mujoco-remote", SIM, env={})
        with pytest.raises(guard.RecoveryRefused, match="simulator"):
            guard.require_learning("learning", "kinematic", SIM, env={})
        guard.require_learning("learning", "mujoco-remote", SIM, env={})
