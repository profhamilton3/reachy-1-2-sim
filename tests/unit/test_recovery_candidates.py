"""#213 stage A: the retreat candidates, the model check and the ranking (design
note §2.1-§2.3).

The IK is the host mirror of the simulator's service (`host_ik_arm.py`) or a
recording fake; nothing moves.  Python 3.8 compatible.
"""

import math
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
from reachy_ai.motion import grasp_alignment as G  # noqa: E402
from reachy_ai.motion import kinematics as K  # noqa: E402
from reachy_ai.motion import rig_routes as R  # noqa: E402
from reachy_ai.scene.awareness import SceneModel, SceneObject  # noqa: E402
from reachy_ai.tasks import crane_pick_live as C  # noqa: E402
from reachy_ai.tasks import recovery_defaults as D  # noqa: E402
from reachy_ai.tasks.recovery import candidates as CA  # noqa: E402
from reachy_ai.tasks.recovery import check as CK  # noqa: E402
from reachy_ai.tasks.recovery import paths as P  # noqa: E402
from reachy_ai.tasks.recovery import reseat as RS  # noqa: E402
from reachy_ai.tasks.recovery.rule55 import rule55  # noqa: E402

SCENE = os.path.join(_HERE, "../../scenes/FWDCenterLabSivaPool.yaml")


@pytest.fixture(scope="module")
def scene():
    return SceneModel.from_yaml(SCENE)


def pose_at(base, **delta):
    p = dict(base)
    for k, v in delta.items():
        p[k] += v
    return p


def by_id(cands):
    return {c.id: c for c in cands}


class RecordingSolve:
    """An injected IK: records its calls and answers with a fixed pose."""

    def __init__(self, answer):
        self.answer = list(answer)
        self.calls = []

    def __call__(self, xyz, **kw):
        self.calls.append((xyz, kw))
        return list(self.answer)


# -- building the candidates ----------------------------------------------------

class TestBuild:
    def present(self):
        return pose_at(R.REST_OUT, r_shoulder_pitch=25.0)

    def test_every_kind_for_every_target_and_the_missing_history_reason(self):
        solve = RecordingSolve([R.PRESENT[n] for n in R.ARM7])
        cands, un = CA.build_candidates(self.present(), solve=solve)
        ids = {c.id for c in cands}
        for label in ("REST_OUT>REST", "REST_OUT>PRESENT", "PRESENT", "REST"):
            assert "retreat:joint:%s" % label in ids
            for cm in (5, 10, 15):
                assert "retreat:lift_traverse:%s@%dcm" % (label, cm) in ids
        assert "retreat:reverse:PRESENT" not in ids
        assert [(u.candidate, u.reason) for u in un] == [
            ("retreat:reverse:PRESENT", "no commanded history recorded")]

    def test_every_path_starts_at_the_measured_pose(self):
        present = self.present()
        cands, _ = CA.build_candidates(present, solve=RecordingSolve(
            [present[n] for n in R.ARM7]))
        for c in cands:
            assert list(c.points[0].joints) == [present[n] for n in R.ARM7], c.id
            assert c.points[0].gripper_deg == present["r_gripper"]
            assert c.offset == (0.0,) * 7

    def test_rest_out_finishes_on_the_remaining_measured_legs(self):
        cands, _ = CA.build_candidates(self.present(), solve=None)
        c = by_id(cands)
        to_rest = c["retreat:joint:REST_OUT>REST"]
        to_present = c["retreat:joint:REST_OUT>PRESENT"]
        assert [p.name for p in to_rest.points] == ["start", "REST_OUT", "REST"]
        assert [p.name for p in to_present.points] == [
            "start", "REST_OUT", "PRESENT_SHUT", "PRESENT"]
        # the tails ARE the tails of the recorded routes
        assert to_rest.points[2].pose() == R.LOWER_TO_REST[-1].pose
        assert to_present.points[2].pose() == R.LIFT_TO_PRESENT[1].pose
        assert to_present.points[3].pose() == R.LIFT_TO_PRESENT[2].pose
        assert to_rest.arrival_posture == "rest"
        assert to_present.arrival_posture == "present"
        assert to_rest.tail_start == 2 and to_present.tail_start == 2

    def test_direct_targets_arrive_at_their_posture(self):
        cands, _ = CA.build_candidates(self.present(), solve=None)
        c = by_id(cands)
        assert c["retreat:joint:REST"].arrival_posture == "rest"
        assert c["retreat:joint:REST"].points[-1].pose() == R.REST
        assert c["retreat:joint:PRESENT"].arrival_posture == "present"
        # the hand keeps the aperture it has: opening is not part of arriving
        assert c["retreat:joint:PRESENT"].points[-1].gripper_deg == \
            self.present()["r_gripper"]

    def test_the_contact_route_is_the_one_whose_exceptions_the_end_needs(self):
        cands, _ = CA.build_candidates(self.present(), solve=None)
        c = by_id(cands)
        assert c["retreat:joint:REST"].contact_route == "LOWER_TO_REST"
        assert c["retreat:joint:REST_OUT>REST"].contact_route == "LOWER_TO_REST"
        assert c["retreat:joint:PRESENT"].contact_route == ""

    def test_the_lift_goes_through_the_injected_ik_as_point_at_uses_it(self):
        present = self.present()
        q_lift = [present[n] for n in R.ARM7]
        q_lift[0] -= 10.0
        solve = RecordingSolve(q_lift)
        cands, un = CA.build_candidates(present, solve=solve)
        assert not [u for u in un if "lift" in u.candidate]
        assert len(solve.calls) == 4 * len(CA.D.RETREAT_LIFT_STEPS_M)
        xyz, kw = solve.calls[0]
        assert kw["maximise_clearance"] is True
        assert kw["from_joints"] == [present[n] for n in R.ARM7]
        assert kw["seed"] == kw["from_joints"]
        assert kw["include_static"] is True
        pad = K.pad_point([present[n] for n in R.ARM7])
        assert xyz[2] == pytest.approx(pad[2] + 0.05)
        assert xyz[0] == pytest.approx(pad[0]) and xyz[1] == pytest.approx(pad[1])
        lift = by_id(cands)["retreat:lift_traverse:REST@5cm"]
        assert [p.name for p in lift.points] == ["start", "LIFT", "REST"]
        assert list(lift.points[1].joints) == q_lift

    def test_an_unreachable_lift_is_reported_not_dropped(self):
        def solve(xyz, **kw):
            raise K.UnreachableError("no pose")
        cands, un = CA.build_candidates(self.present(), solve=solve)
        assert not [c for c in cands if c.kind == CA.KIND_LIFT]
        lifts = [u for u in un if "lift_traverse" in u.candidate]
        assert len(lifts) == 12 and all("no pose" in u.reason for u in lifts)

    def test_no_ik_means_the_lift_candidates_say_so(self):
        _, un = CA.build_candidates(self.present())
        assert any(u.reason == "no IK was supplied" for u in un)

    def test_the_planner_supplies_the_ik_by_default(self):
        class Planner:
            def solve(self, xyz, **kw):
                return [R.PRESENT[n] for n in R.ARM7]
        cands, _ = CA.build_candidates(self.present(), planner=Planner())
        assert any(c.kind == CA.KIND_LIFT for c in cands)

    def test_the_real_host_ik_lifts_the_pad_by_the_step(self, scene):
        from host_ik_arm import HostIKArm
        from reachy_ai.motion.kinematics import CartesianPlanner
        present = pose_at(R.REST_OUT, r_shoulder_pitch=25.0)
        planner = CartesianPlanner(HostIKArm(), scene=scene)
        cands, un = CA.build_candidates(present, planner=planner,
                                        lift_steps_m=(0.05,))
        lift = by_id(cands)["retreat:lift_traverse:PRESENT@5cm"]
        q_lift = lift.points[1].joints
        pad0 = K.pad_point([present[n] for n in R.ARM7])
        pad1 = K.pad_point(list(q_lift))
        assert float(pad1[2] - pad0[2]) == pytest.approx(0.05, abs=0.012)
        assert lift.parameters["lift_m"] == 0.05


# -- the reverse candidate -----------------------------------------------------

class TestReverse:
    def history(self):
        base = [R.PRESENT[n] for n in R.ARM7]
        return [[v + 0.5 * k for v in base] for k in range(6)]     # oldest first

    def test_it_walks_the_commanded_history_back_then_onward_to_present(self):
        hist = self.history()
        present = dict(zip(R.ARM7, hist[-1]))
        present["r_gripper"] = -45.0
        onward = [[v + 2.0 for v in hist[0]], [R.PRESENT[n] for n in R.ARM7]]
        cands, un = CA.build_candidates(present, commanded_history=hist,
                                        last_checked_index=2, onward=onward)
        rev = by_id(cands)["retreat:reverse:PRESENT"]
        joints = [list(p.joints) for p in rev.points]
        assert joints[0] == hist[-1]                      # the last commanded pose
        assert joints[1:4] == [hist[4], hist[3], hist[2]]  # back to the last checked rung
        assert joints[4:] == onward
        assert rev.arrival_posture == "present" and rev.points[-1].name == "PRESENT"
        assert not [u for u in un if u.candidate.startswith("retreat:reverse")]

    def test_with_a_last_commanded_pose_the_prediction_carries_the_offset(self):
        hist = self.history()
        measured = [v + 0.9 for v in hist[-1]]              # the arm lags/sags by 0.9
        present = dict(zip(R.ARM7, measured))
        present["r_gripper"] = -45.0
        cands, _ = CA.build_candidates(present, commanded_history=hist, solve=None)
        for c in cands:
            assert c.offset == pytest.approx(tuple(
                G.joint_offset(measured, hist[-1])), abs=1e-12)
            assert list(c.points[0].joints) == hist[-1]
            # the predicted start IS the measured pose
            first = P.sample_path(c.points, c.offset, 2.0)[0]
            assert list(first.joints) == pytest.approx(measured)

    def test_a_single_entry_history_still_goes_onward(self):
        present = dict(R.PRESENT)
        cands, _ = CA.build_candidates(present, commanded_history=[
            [present[n] for n in R.ARM7]])
        assert "retreat:reverse:PRESENT" in {c.id for c in cands}


# -- sampling ------------------------------------------------------------------

class TestSampling:
    def test_no_two_samples_are_more_than_the_step_apart(self):
        cands, _ = CA.build_candidates(pose_at(R.REST_OUT, r_shoulder_pitch=25.0))
        c = by_id(cands)["retreat:joint:REST_OUT>PRESENT"]
        for step in (2.0, 0.25):
            s = P.sample_path(c.points, c.offset, step)
            gaps = [max(abs(x - y) for x, y in zip(a.joints, b.joints))
                    for a, b in zip(s, s[1:])]
            assert max(gaps) <= step + 1e-9
            assert s[0].joints == c.points[0].joints
            assert s[-1].joints == pytest.approx(c.points[-1].joints)

    def test_a_gripper_only_leg_still_gets_a_sample_at_the_new_aperture(self):
        a = P.point_from_pose(R.PRESENT_SHUT)
        b = P.point_from_pose(R.PRESENT)
        s = P.sample_path([a, b], (0.0,) * 7, 2.0)
        assert len(s) == 2 and s[1].gripper_deg == min(R.SHUT, R.OPEN)

    def test_the_leg_aperture_is_the_wider_end(self):
        a = P.PathPoint((0.0,) * 7, 20.0)
        b = P.PathPoint((10.0,) + (0.0,) * 6, -45.0)
        assert P.leg_aperture(a, b) == -45.0
        assert all(x.gripper_deg == -45.0 for x in P.sample_path([a, b], (0.0,) * 7, 2.0))


# -- the model check -------------------------------------------------------------

class TestCheck:
    def cand(self, frm, to, name="x"):
        return P.Candidate(
            id="t:" + name, kind="joint", strategy="retreat:joint", target="PRESENT",
            arrival_posture="present",
            points=[P.point_from_pose(frm, "start"), P.point_from_pose(to, "end")])

    def test_a_clear_path_passes_and_names_every_pair(self, scene):
        chk = CK.check_candidate(self.cand(R.PRESENT_SHUT, R.PRESENT_SHUT, "still"),
                                 scene)
        # (a zero-length path is one sample: a pose check)
        assert chk.passed
        ids = [i for i in scene.obstacle_ids(include_static=True)
               if scene.get(i).collides]
        for oid in ids:
            for link in ("upper_arm", "forearm", "hand"):
                assert CK.pair_key(link, oid) in chk.pairs
        assert chk.beside_parts == ()
        assert chk.verdict.version == D.RETREAT_RULE_VERSION == 2

    def test_the_caller_scene_is_not_mutated_by_live_poses(self, scene):
        before = scene.get("red_cube").center
        CK.check_candidate(self.cand(R.PRESENT, R.PRESENT, "p"), scene,
                           live_poses={"red_cube": (0.9, 0.9, 0.77)})
        assert scene.get("red_cube").center == before

    def test_a_part_the_forearm_starts_inside_is_a_deep_start(self, scene):
        q = [R.PRESENT[n] for n in R.ARM7]
        _s, elbow, wrist, _R = K.link_frames(q)
        mid = tuple(float(v) for v in 0.5 * (elbow + wrist))
        chk = CK.check_candidate(self.cand(R.PRESENT, R.PRESENT, "inside"), scene,
                                 live_poses={"red_cube": mid})
        assert not chk.passed
        f = chk.verdict.first_failure()
        assert f.rule == 1 and f.pair == "forearm|red_cube" and f.sample == 0

    def test_a_part_in_the_way_later_on_the_path_fails_rule_3(self, scene):
        frm = R.PRESENT
        to = pose_at(R.PRESENT, r_shoulder_pitch=40.0)
        mid_q = P.sample_path([P.point_from_pose(frm), P.point_from_pose(to)],
                              (0.0,) * 7, 2.0)[-1].joints
        _s, elbow, wrist, _R = K.link_frames(list(mid_q))
        centre = tuple(float(v) for v in 0.5 * (elbow + wrist))
        chk = CK.check_candidate(self.cand(frm, to, "sweep"), scene,
                                 live_poses={"red_cube": centre})
        assert not chk.passed
        assert not any(f.rule == 1 for f in chk.verdict.failures)     # it started clear
        assert any(f.rule == 3 and f.pair.endswith("|red_cube")
                   for f in chk.verdict.failures)

    def test_an_arm_link_below_the_table_is_refused_even_when_nothing_else_is(self, scene):
        low = pose_at(R.REST, r_elbow_pitch=12.0)       # within the reseat radius of REST
        chk = CK.check_candidate(P.Candidate(
            id="t:low", kind="joint", strategy="retreat:joint", target="PRESENT",
            arrival_posture="present",
            points=[P.point_from_pose(low), P.point_from_pose(R.PRESENT)]), scene)
        assert chk.start_exempt
        # the exempt pairs are below the table here and may leave; the finger
        # pad is below it too and is never exempt
        f = [f for f in chk.verdict.failures if f.rule == 4]
        assert f and f[0].pair == "table|finger_pad" and f[0].sample == 0

    def test_the_declared_rest_depths_are_the_models_and_are_pinned(self, scene):
        """The exempt pairs' declared depth is the model's table clearance at
        `rig_routes.REST`, computed.  Pinned to today's geometry so a change to
        it (#210) is noticed and the exemption is looked at again."""
        d = CK.declared_rest_clearances(scene)
        assert set(d) == {"forearm", "thumb_pad", "palm"}
        assert d["thumb_pad"] == pytest.approx(-0.016782, abs=5e-6)
        assert d["palm"] == pytest.approx(-0.007158, abs=5e-6)
        assert d["forearm"] == pytest.approx(-0.000357, abs=5e-6)
        # and they ARE the model's numbers at REST
        by = G.table_clearance(scene, [[R.REST[n] for n in R.ARM7]],
                               R.REST["r_gripper"]).by_link
        for k, v in d.items():
            assert v == by[k]
        assert "finger_pad" not in d

    def test_the_rest_contacts_are_exempt_only_at_the_end_of_a_path_to_rest(self, scene):
        to_rest = P.Candidate(
            id="t:rest", kind="joint", strategy="retreat:joint", target="REST",
            arrival_posture="rest",
            points=[P.point_from_pose(R.REST_OUT), P.point_from_pose(R.REST)])
        chk = CK.check_candidate(to_rest, scene)
        assert chk.passed, [f.to_dict() for f in chk.verdict.failures]
        assert chk.rest_exempt_from is not None and not chk.start_exempt
        # the exempt links really are under the table at REST
        assert chk.table_min_m["thumb_pad"] < 0.0
        used = {e["link"]: e for e in chk.verdict.table_exemptions}
        assert set(used) == {"thumb_pad", "palm", "forearm"}
        assert all(e["reasons"] == ["end at REST"] for e in used.values())
        # the same path, not arriving at REST, gets no exemption: refused
        bad = P.Candidate(
            id="t:rest2", kind="joint", strategy="retreat:joint", target="REST_OUT",
            arrival_posture="present",
            points=[P.point_from_pose(R.REST_OUT), P.point_from_pose(R.REST)])
        chk2 = CK.check_candidate(bad, scene)
        assert chk2.rest_exempt_from is None
        assert any(f.rule == 4 for f in chk2.verdict.failures)
        # and the finger pad is never exempt
        assert "finger_pad" not in CK.REST_CONTACT_LINKS

    def test_arriving_deeper_than_rest_is_refused(self, scene):
        deeper = pose_at(R.REST, r_elbow_pitch=3.0)     # within 8 deg, into the board
        c = P.Candidate(
            id="t:deep", kind="joint", strategy="retreat:joint", target="REST",
            arrival_posture="rest",
            points=[P.point_from_pose(R.REST_OUT), P.point_from_pose(deeper)])
        assert R.posture_of(deeper) == "rest"
        chk = CK.check_candidate(c, scene)
        f = [f for f in chk.verdict.failures
             if f.rule == 4 and "deeper than its declared REST depth" in f.detail]
        assert {x.pair for x in f} == {"table|thumb_pad", "table|palm", "table|forearm"}
        assert f[0].sample == len(P.sample_path(c.points, c.offset, CK.TABLE_STEP_DEG)) - 1

    def test_a_start_within_the_radius_may_leave_the_table_without_going_deeper(self, scene):
        cands, _ = CA.build_candidates(dict(R.REST))      # the arm AT rest
        lift = by_id(cands)["retreat:joint:REST_OUT>PRESENT"]
        chk = CK.check_candidate(lift, scene)
        assert chk.start_exempt and chk.passed, [f.to_dict() for f in chk.verdict.failures]
        used = {e["link"]: e for e in chk.verdict.table_exemptions}
        assert set(used) == {"thumb_pad", "palm", "forearm"}
        t = used["thumb_pad"]
        assert t["reasons"] == ["retreat start: strictly separating"]     # rule v2
        assert t["profile_mm"]["start"] == pytest.approx(-16.782, abs=0.01)
        assert t["profile_mm"]["end"] > 0 and t["cleared_at_sample"] is not None
        assert t["declared_rest_clearance_mm"] == pytest.approx(-16.782, abs=0.01)

    def test_a_start_outside_the_radius_gets_no_exemption(self, scene, monkeypatch):
        cands, _ = CA.build_candidates(dict(R.REST))
        lift = by_id(cands)["retreat:joint:REST_OUT>PRESENT"]
        monkeypatch.setattr(CA.D, "RESEAT_RADIUS_DEG", -1.0)     # nothing is within it
        chk = CK.check_candidate(lift, scene)
        assert not chk.start_exempt and not chk.passed
        assert any(f.rule == 4 and f.sample == 0 for f in chk.verdict.failures)
        # a start 26 deg out on one gross joint is outside the radius (25) too
        far = pose_at(R.REST, r_shoulder_pitch=-26.0)
        cands, _ = CA.build_candidates(far)
        c = by_id(cands)["retreat:joint:REST_OUT>PRESENT"]
        monkeypatch.undo()
        assert not CK.check_candidate(c, scene).start_exempt

    def test_a_deepening_exempt_pair_is_refused_in_the_model(self, scene):
        """From a start within the radius and under the table, a RETREAT that takes
        the palm or the thumb deeper before clearing is refused: its depth must
        strictly decrease until it clears (rule v2)."""
        start = pose_at(R.REST, r_elbow_pitch=1.0)
        end = pose_at(R.REST, r_elbow_pitch=7.0)          # further into the board
        c = P.Candidate(
            id="t:dive", kind="joint", strategy="retreat:joint", target="PRESENT",
            arrival_posture="present",
            points=[P.point_from_pose(start), P.point_from_pose(end),
                    P.point_from_pose(R.PRESENT)])
        chk = CK.check_candidate(c, scene)
        deeper = [f for f in chk.verdict.failures if f.rule == 4 and "strictly decreases" in f.detail]
        assert {f.pair for f in deeper} <= {"table|thumb_pad", "table|palm",
                                            "table|forearm"} and deeper

    def test_the_finger_pad_below_the_table_is_never_excused_by_the_start_exemption(self, scene):
        plan, _ = RS.reseat_plan(pose_at(R.REST, r_shoulder_pitch=9.0))
        chk = CK.check_candidate(CA.reseat_candidate(plan), scene)
        assert chk.start_exempt and not chk.passed
        assert chk.verdict.failures[0].pair == "table|finger_pad"

    def test_the_bound_is_start_depth_or_declared_rest_depth_whichever_is_deeper(self, scene):
        plan, _ = RS.reseat_plan(pose_at(R.REST, r_shoulder_pitch=15.0))
        chk = CK.check_candidate(CA.reseat_candidate(plan), scene)
        declared = CK.declared_rest_clearances(scene)
        start = P.sample_path(chk.candidate.points, chk.candidate.offset, 0.5)[0]
        by = G.table_clearance(scene, [list(start.joints)], start.gripper_deg).by_link
        assert chk.exempt_bounds_m.keys() == declared.keys()
        for link, b in chk.exempt_bounds_m.items():
            assert b == pytest.approx(min(by[link], declared[link]))
        # a start above the table is bounded by REST's own depth
        up, _ = RS.reseat_plan(pose_at(R.REST, r_shoulder_pitch=-15.0))
        chk2 = CK.check_candidate(CA.reseat_candidate(up), scene)
        for link, b in chk2.exempt_bounds_m.items():
            assert b == pytest.approx(declared[link])
        assert chk2.to_dict()["exempt_bounds_mm"]["thumb_pad"] == pytest.approx(-16.782, abs=0.01)

    def test_the_check_record_carries_the_exemption_and_the_profile(self, scene):
        import json
        cands, _ = CA.build_candidates(dict(R.REST))
        chk = CK.check_candidate(by_id(cands)["retreat:joint:REST_OUT>REST"], scene)
        d = chk.to_dict()
        json.dumps(d)
        assert d["rest_exemption_from_start"] is True
        assert d["declared_rest_clearance_mm"]["thumb_pad"] == pytest.approx(-16.782, abs=0.01)
        used = {e["link"]: e for e in d["table_exemptions"]}
        assert used["thumb_pad"]["reasons"] == [
            "retreat start: strictly separating", "end at REST"]
        assert set(used["thumb_pad"]["profile_mm"]) == {"start", "min", "max", "end", "samples"}
        assert used["thumb_pad"]["arrived_at_sample"] == chk.rest_exempt_from
        assert d["verdict"]["table_exemptions"] == d["table_exemptions"]

    def test_the_exemption_starts_where_the_arm_is_within_the_posture_tolerance(self, scene):
        c = P.Candidate(
            id="t:rest3", kind="joint", strategy="retreat:joint", target="REST",
            arrival_posture="rest",
            points=[P.point_from_pose(R.REST_OUT), P.point_from_pose(R.REST)])
        chk = CK.check_candidate(c, scene)
        s = P.sample_path(c.points, c.offset, CK.TABLE_STEP_DEG)
        k = chk.rest_exempt_from
        assert R.posture_of(dict(zip(R.ARM7, s[k].joints))) == "rest"
        assert R.posture_of(dict(zip(R.ARM7, s[k - 1].joints))) is None

    def test_the_allowances_are_the_existing_ones(self, scene):
        chk = CK.check_candidate(self.cand(R.PRESENT, R.PRESENT, "a"), scene)
        for key, info in chk.pairs.items():
            assert info.allowance_m == K.WHOLE_ARM_MARGIN_M == 0.0
        assert chk.pad_allowance_m <= 0.000494 + 1e-12
        # a pose check travels no distance: one rung, the crane's own floor
        assert chk.pad_allowance_m == C.prediction_tolerance(C.CraneSpec().rung_m)
        long_move = P.Candidate(
            id="t:long", kind="joint", strategy="retreat:joint", target="PRESENT",
            arrival_posture="present",
            points=[P.point_from_pose(R.PRESENT), P.point_from_pose(R.REST_OUT)])
        assert CK.check_candidate(long_move, scene).pad_allowance_m == \
            pytest.approx(0.000494)

    def test_a_scene_without_a_table_is_refused_loudly(self, scene):
        bare = SceneModel(scene.frame_id, [scene.get("red_cube")], None)
        with pytest.raises(ValueError, match="no table"):
            CK.check_candidate(self.cand(R.PRESENT, R.PRESENT, "n"), bare)

    def test_the_check_serialises_with_what_was_sampled_how(self, scene):
        import json
        chk = CK.check_candidate(self.cand(R.PRESENT, R.PRESENT, "j"), scene)
        d = chk.to_dict()
        json.dumps(d)
        assert d["steps_deg"]["links"] == 2.0 and d["steps_deg"]["table"] == 0.5
        assert d["input_source"] == "sim_truth"
        assert d["verdict"]["retreat_rule_version"] == 2


# -- a start beside a part: the case the #55 rule exists for ---------------------

def _aligned_cube(hand, gap_m, half=None):
    """red_cube placed ``gap_m`` from the thumb pad's +y face, boxes aligned,
    so `obb_separation(thumb, cube) == gap_m`."""
    thumb = hand.thumb
    axes = thumb.axes
    half = 0.5 * _RED_CUBE_SIZE if half is None else half
    centre = thumb.center + axes[:, 1] * (thumb.half[1] + half + gap_m)
    return centre, axes


_RED_CUBE_SIZE = SceneModel.from_yaml(SCENE).get("red_cube").size[1]


def _quat_of(axes):
    return G._rot_to_quat(axes)


class TestBesideAPart:
    def scene_with(self, scene, centre, quat):
        s = scene.copy()
        s.update_poses({"red_cube": tuple(float(v) for v in centre)})
        return s, {"red_cube": tuple(float(v) for v in centre)}, {"red_cube": quat}

    def start(self):
        q = [R.PRESENT[n] for n in R.ARM7]
        return q, -45.0

    def moves_away(self, q0, g, cube_box, joint):
        """A 6 deg move of ``joint`` along which the thumb clearance strictly
        increases at every 0.25 deg sample, or None."""
        for sign in (1.0, -1.0):
            q1 = list(q0)
            q1[joint] += sign * 6.0
            pts = G.densify([q0, q1], 0.25)
            seq = [G.obb_separation(G.hand_frames(q, g).thumb, cube_box) for q in pts]
            if all(b > a for a, b in zip(seq, seq[1:])):
                return q1, seq
        return None

    def test_a_pad_under_its_allowance_that_backs_away_passes_the_55_rule(self, scene):
        q0, g = self.start()
        hand = G.hand_frames(q0, g)
        # Under the allowance, as the 2026-10-07 finger was (0.46 mm against
        # 0.494 mm).  The allowance is `prediction_tolerance` of the distance
        # the jaw-gap centre travels, which is short on this 6 deg move
        # (0.358 mm), so the start here is 0.30 mm.
        centre, axes = _aligned_cube(hand, 0.0003)
        sc, poses, quats = self.scene_with(scene, centre, _quat_of(axes))
        box = G.object_box(sc.get("red_cube"), quat=quats["red_cube"])
        assert G.obb_separation(hand.thumb, box) == pytest.approx(0.0003, abs=1e-6)
        found = None
        for joint in range(7):
            found = self.moves_away(q0, g, box, joint)
            if found:
                break
        assert found, "no single-joint move separates the pad from the cube"
        q1, _seq = found
        cand = P.Candidate(
            id="t:away", kind="joint", strategy="retreat:joint", target="PRESENT",
            arrival_posture="present",
            points=[P.point_from_joints(q0, g, "start"), P.point_from_joints(q1, g, "end")])
        chk = CK.check_candidate(cand, scene, live_poses=poses, live_quats=quats)
        assert "red_cube" in chk.beside_parts
        assert chk.steps_deg["pads"] == 0.25
        info = chk.pairs["thumb_pad|red_cube"]
        assert info.in_v and info.start_m == pytest.approx(0.0003, abs=1e-6)
        assert info.allowance_m == chk.pad_allowance_m
        # the unchanged rule applied to the start state rejects it ...
        assert info.start_m < info.allowance_m
        # ... and the #55 rule does not, for the pad pair
        v = chk.verdict
        assert all(f.pair != "thumb_pad|red_cube" for f in v.failures), \
            [f.to_dict() for f in v.failures]
        assert "thumb_pad|red_cube" in v.v_pairs
        assert "thumb_pad|red_cube" in v.cleared_at

    def test_the_same_start_moving_toward_the_part_is_refused(self, scene):
        q0, g = self.start()
        hand = G.hand_frames(q0, g)
        centre, axes = _aligned_cube(hand, 0.0003)
        sc, poses, quats = self.scene_with(scene, centre, _quat_of(axes))
        box = G.object_box(sc.get("red_cube"), quat=quats["red_cube"])
        for joint in range(7):
            for sign in (1.0, -1.0):
                q1 = list(q0)
                q1[joint] += sign * 6.0
                seq = [G.obb_separation(G.hand_frames(q, g).thumb, box)
                       for q in G.densify([q0, q1], 0.25)]
                if seq[-1] < seq[0]:
                    cand = P.Candidate(
                        id="t:into", kind="joint", strategy="retreat:joint",
                        target="PRESENT", arrival_posture="present",
                        points=[P.point_from_joints(q0, g), P.point_from_joints(q1, g)])
                    chk = CK.check_candidate(cand, scene, live_poses=poses,
                                             live_quats=quats)
                    assert not chk.passed
                    return
        pytest.fail("no joint move approaches the cube")

    def test_a_pad_starting_deeper_than_the_floor_is_refused(self, scene):
        q0, g = self.start()
        hand = G.hand_frames(q0, g)
        centre, axes = _aligned_cube(hand, -0.0008)           # 0.8 mm INTO the cube
        sc, poses, quats = self.scene_with(scene, centre, _quat_of(axes))
        cand = P.Candidate(
            id="t:deep", kind="joint", strategy="retreat:joint", target="PRESENT",
            arrival_posture="present",
            points=[P.point_from_joints(q0, g), P.point_from_joints(
                [q0[0] - 4.0] + q0[1:], g)])
        chk = CK.check_candidate(cand, scene, live_poses=poses, live_quats=quats)
        assert any(f.rule == 1 and f.pair == "thumb_pad|red_cube"
                   for f in chk.verdict.failures)

    def test_the_hand_tube_is_replaced_by_the_pad_boxes_for_that_part_only(self, scene):
        q0, g = self.start()
        centre, axes = _aligned_cube(G.hand_frames(q0, g), 0.0003)
        sc, poses, quats = self.scene_with(scene, centre, _quat_of(axes))
        cand = P.Candidate(
            id="t:b", kind="joint", strategy="retreat:joint", target="PRESENT",
            arrival_posture="present",
            points=[P.point_from_joints(q0, g), P.point_from_joints(q0, g)])
        chk = CK.check_candidate(cand, scene, live_poses=poses, live_quats=quats)
        assert "hand|red_cube" not in chk.pairs
        assert "forearm|red_cube" in chk.pairs and "upper_arm|red_cube" in chk.pairs
        assert "hand|blue_cylinder" in chk.pairs
        for link in ("thumb_pad", "finger_pad", "palm"):
            assert CK.pair_key(link, "red_cube") in chk.pairs


# -- the ranking -----------------------------------------------------------------

def fake_check(cid, arrival, swept_deg, min_after, passed=True, kind="joint"):
    cand = P.Candidate(
        id=cid, kind=kind, strategy="retreat:joint", target=arrival.upper(),
        arrival_posture=arrival,
        points=[P.PathPoint((0.0,) * 7, 20.0),
                P.PathPoint((swept_deg,) + (0.0,) * 6, 20.0)])
    series = {"forearm|a": [min_after + 0.01, min_after, min_after + 0.02]}
    if not passed:
        series = {"forearm|a": [0.01, -0.01]}
    v = rule55(series, {k: 0.0 for k in series}, 0.0005)
    return CK.CandidateCheck(cand, v, {}, {}, (), {}, 0.0, None)


class TestRanking:
    def test_the_needed_posture_comes_first_then_shortest_then_roomiest(self):
        checks = [
            fake_check("rest-short", "rest", 20.0, 0.05),
            fake_check("present-long", "present", 90.0, 0.02),
            fake_check("present-short-tight", "present", 40.0, 0.01),
            fake_check("present-short-roomy", "present", 40.0, 0.03),
            fake_check("present-failed", "present", 5.0, 0.2, passed=False),
        ]
        ranked = CK.rank_candidates(checks, needed_posture="present")
        assert [c.candidate.id for c in ranked] == [
            "present-short-roomy", "present-short-tight", "present-long", "rest-short"]

    def test_without_a_need_it_is_shortest_first(self):
        checks = [fake_check("a", "present", 90.0, 0.02),
                  fake_check("b", "rest", 20.0, 0.05)]
        assert [c.candidate.id for c in CK.rank_candidates(checks)] == ["b", "a"]

    def test_a_failing_candidate_is_never_ranked(self):
        assert CK.rank_candidates([fake_check("x", "rest", 1.0, 0.1, passed=False)]) == []

    def test_the_swept_length_is_the_euclidean_joint_length(self):
        c = P.Candidate("c", "joint", "retreat:joint", "REST", "rest",
                        [P.PathPoint((0, 0, 0, 0, 0, 0, 0), 0.0),
                         P.PathPoint((3, 4, 0, 0, 0, 0, 0), 0.0),
                         P.PathPoint((3, 4, 12, 0, 0, 0, 0), 0.0)])
        assert c.swept_joint_deg == pytest.approx(5.0 + 12.0)


# -- the re-seat as a candidate ---------------------------------------------------

def test_the_reseat_is_a_candidate_checked_like_any_other(scene):
    plan, _ = RS.reseat_plan(pose_at(R.PRESENT, r_shoulder_roll=12.0))
    cand = CA.reseat_candidate(plan)
    assert cand.kind == "reseat" and cand.strategy == "reseat"
    assert cand.arrival_posture == "present" and cand.contact_route == ""
    chk = CK.check_candidate(cand, scene)
    assert chk.passed, [f.to_dict() for f in chk.verdict.failures]
    rest, _ = RS.reseat_plan(pose_at(R.REST, r_shoulder_pitch=-12.0))
    assert CA.reseat_candidate(rest).contact_route == "RESEAT_REST"


# -- reseat:lift_lower: lift off the board, then lower onto REST from above ------------------

#: Physically reachable stuck starts, MEASURED in the offline physics world (arm
#: commanded REST + offset, settled; docs/reviews of #213 stage A): the pose the
#: arm is actually at, with the model's table clearances at it (the finger pad is
#: above the table, unlike the model-posed REST + offset).
MEASURED_STUCK = {
    "pitch+15": {"r_shoulder_pitch": 23.307, "r_shoulder_roll": 14.144,
                 "r_arm_yaw": -53.248, "r_elbow_pitch": -84.33, "r_forearm_yaw": 83.653,
                 "r_wrist_pitch": -6.218, "r_wrist_roll": -19.204, "r_gripper": 20.044},
    "yaw-9": {"r_shoulder_pitch": 10.24, "r_shoulder_roll": 15.043, "r_arm_yaw": -63.707,
              "r_elbow_pitch": -80.783, "r_forearm_yaw": 84.505, "r_wrist_pitch": -4.49,
              "r_wrist_roll": -17.424, "r_gripper": 20.045},
}


class TestLiftLower:
    def stuck(self, **delta):
        if delta:
            return pose_at(R.REST, **delta)
        return dict(MEASURED_STUCK["pitch+15"])

    def build(self, present=None, solve="fake"):
        present = present or self.stuck()
        q = [R.PRESENT[n] for n in R.ARM7]
        ik = RecordingSolve(q) if solve == "fake" else solve
        return CA.build_lift_lower(present, solve=ik), ik

    def test_both_variants_are_built_in_a_rest_reseat_context(self):
        (cands, un), ik = self.build()
        assert [c.id for c in cands] == ["reseat:lift_lower", "reseat:lift_lower@5cm"]
        assert not un
        for c in cands:
            assert c.kind == CA.KIND_LIFT_LOWER and c.strategy == "reseat:lift_lower"
            assert c.arrival_posture == "rest" and c.target == "REST"
            assert c.contact_route == "RESEAT_REST"
            assert c.parameters["final_approach"] == "LOWER_TO_REST (REST_OUT -> REST)"
            assert list(c.points[0].joints) == [self.stuck()[n] for n in R.ARM7]

    def test_the_path_is_lift_to_rest_out_then_the_measured_final_approach(self):
        (cands, _), ik = self.build()
        plain, lifted = cands
        assert [p.name for p in plain.points] == ["start", "REST_OUT", "REST"]
        assert [p.name for p in lifted.points] == ["start", "LIFT", "REST_OUT", "REST"]
        # the last two points ARE the final leg of LOWER_TO_REST
        for c in cands:
            assert c.points[-2].pose() == R.LOWER_TO_REST[1].pose
            assert c.points[-1].pose() == R.LOWER_TO_REST[2].pose
        assert lifted.parameters["lift_m"] == 0.05
        # the lift is the planner's IK, scored on whole-arm clearance, as the retreat's
        xyz, kw = ik.calls[0]
        assert kw["maximise_clearance"] is True and kw["include_static"] is True
        pad = K.pad_point([self.stuck()[n] for n in R.ARM7])
        assert xyz[2] == pytest.approx(pad[2] + D.RETREAT_LIFT_STEPS_M[0])

    def test_without_an_ik_only_the_joint_variant_is_built_and_the_other_says_why(self):
        (cands, un), _ = self.build(solve=None)
        assert [c.id for c in cands] == ["reseat:lift_lower"]
        assert [(u.candidate, u.reason) for u in un] == [
            ("reseat:lift_lower@5cm", "no IK was supplied")]

    def test_an_unreachable_lift_is_reported(self):
        def boom(xyz, **kw):
            raise K.UnreachableError("no pose")
        (cands, un), _ = self.build(solve=boom)
        assert [c.id for c in cands] == ["reseat:lift_lower"]
        assert "no pose" in un[0].reason

    @pytest.mark.parametrize("present", [
        dict(R.REST),                                         # at a posture: nothing to re-seat
        dict(R.PRESENT),
        pose_at(R.PRESENT, r_shoulder_pitch=12.0),            # a re-seat, but onto PRESENT
        pose_at(R.REST_OUT, r_shoulder_pitch=26.0),           # beyond the radius: a retreat
        pose_at(R.REST, r_shoulder_pitch=26.0),               # 26 deg out: a retreat
    ])
    def test_it_is_never_offered_outside_a_rest_reseat_context(self, present):
        assert not CA.lift_lower_context(present)
        cands, un = CA.build_lift_lower(present, solve=RecordingSolve([0.0] * 7))
        assert cands == [] and "not a REST re-seat context" in un[0].reason

    def test_the_context_is_a_rest_reseat(self):
        for d in (-20, -9, 9, 20):
            assert CA.lift_lower_context(pose_at(R.REST, r_arm_yaw=float(d)))

    def test_it_is_checked_by_the_same_rules_and_gets_the_reseat_allowance(self, scene):
        from reachy_ai.tasks.recovery import check as CK
        (cands, _), _ = self.build()
        for c in cands:
            chk = CK.check_candidate(c, scene)
            assert chk.passed, [f.to_dict() for f in chk.verdict.failures]
            assert chk.start_exempt and chk.rest_exempt_from is not None
            assert chk.verdict.version == D.RETREAT_RULE_VERSION == 2
            a = CK.reseat_allowance(chk, scene)
            assert a is not None and set(a.depth_bounds_m) == {"forearm", "thumb_pad", "palm"}

    def test_a_lift_and_lower_that_arrives_deeper_than_rest_is_refused_like_any_other(self, scene):
        from reachy_ai.tasks.recovery import check as CK
        (cands, _), _ = self.build()
        c = cands[0]
        deeper = pose_at(R.REST, r_elbow_pitch=3.0)
        c.points[-1] = P.point_from_pose(deeper, "REST")
        chk = CK.check_candidate(c, scene)
        assert not chk.passed
        assert any(f.rule == 4 and "deeper than" in f.detail and
                   f.pair in ("table|thumb_pad", "table|palm", "table|forearm")
                   for f in chk.verdict.failures)

    def test_it_can_be_flown_with_the_same_flight_and_route(self):
        from reachy_ai.tasks.recovery import flight as F
        (cands, _), _ = self.build()
        present = self.stuck()
        arm_state = {n: float(present[n]) for n in R.R_JOINTS}
        moves = []

        def move(pose, seconds):
            moves.append(seconds)
            arm_state.update(pose)
        ident = SimulatorIdentity(model_sha256="m", backend_name="native_mujoco")
        res = F.RecoveryFlight(move=move, read_joints=lambda: dict(arm_state),
                               observe=lambda: F.FlightObservation(),
                               backend="mujoco-remote", identity=ident, env={}
                               ).fly_candidate(cands[0])
        assert res.arrived and res.final_posture == "rest"


# -- the order of a proposal set ---------------------------------------------------------

class TestOrder:
    def checks(self):
        return [
            fake_check("retreat:joint:PRESENT", "present", 60.0, 0.05),
            fake_check("retreat:joint:REST", "rest", 90.0, 0.04),
            fake_check("reseat:lift_lower@5cm", "rest", 80.0, 0.02, kind="lift_lower"),
            fake_check("reseat:lift_lower", "rest", 70.0, 0.03, kind="lift_lower"),
            fake_check("reseat:rest", "rest", 15.0, 0.01, kind="reseat"),
            fake_check("retreat:joint:REST_OUT>PRESENT", "present", 100.0, 0.05),
        ]

    def order(self, needed):
        from reachy_ai.tasks.recovery import plan as PL
        ranked = CK.rank_candidates(self.checks(), needed)
        return [c.candidate.id for c in PL._order(ranked, needed)]

    @pytest.mark.parametrize("needed", ["rest", None])
    def test_goal_rest_or_none_direct_reseat_then_lift_lower_then_the_retreats(self, needed):
        ids = self.order(needed)
        assert ids[0] == "reseat:rest"
        assert ids[1:3] == ["reseat:lift_lower", "reseat:lift_lower@5cm"]   # shortest first
        # then the retreat to PRESENT (followed by LOWER_TO_REST), each group in
        # §2.3 order, and a retreat that lands on REST directly last
        assert ids[3:] == ["retreat:joint:PRESENT", "retreat:joint:REST_OUT>PRESENT",
                           "retreat:joint:REST"]

    def test_goal_present_keeps_the_needed_posture_ranking(self):
        ids = self.order("present")
        assert ids[:2] == ["retreat:joint:PRESENT", "retreat:joint:REST_OUT>PRESENT"]
        assert ids.index("reseat:rest") > 1                 # ends at PRESENT first

    def test_a_failing_candidate_is_not_in_the_order(self):
        from reachy_ai.tasks.recovery import plan as PL
        cs = self.checks() + [fake_check("reseat:lift_lower@9cm", "rest", 1.0, 0.1,
                                         passed=False, kind="lift_lower")]
        ids = [c.candidate.id for c in PL._order(CK.rank_candidates(cs, "rest"), "rest")]
        assert "reseat:lift_lower@9cm" not in ids


# -- #213 follow-up: which candidates are retreats, and their start exemption ----------

class TestRetreatStartExemption:
    def test_the_retreat_kinds_are_the_candidate_modules_own(self):
        assert P.RETREAT_KINDS == (CA.KIND_JOINT, CA.KIND_LIFT, CA.KIND_REVERSE)
        assert CA.KIND_RESEAT not in P.RETREAT_KINDS
        assert CA.KIND_LIFT_LOWER not in P.RETREAT_KINDS

    def test_a_retreat_is_checked_with_the_separating_start_exemption(self, scene):
        """From the A1 yaw -9 start (inside the radius, the forearm and thumb on the
        table): a retreat's check says 'separating', a re-seat's 'bound'.  Fails if
        `check_candidate` stops telling the rule which kind it judges."""
        start = pose_at(R.REST, r_arm_yaw=-9.0)
        cands, _ = CA.build_candidates(start)
        retreat = [c for c in cands if c.is_retreat][0]
        chk = CK.check_candidate(retreat, scene)
        assert chk.start_exempt and chk.start_separating
        assert chk.to_dict()["start_exemption_kind"] == "separating"
        assert chk.exempt_bounds_m == {}                   # no bound for a retreat
        plan, _ = RS.reseat_plan(start)
        seat = CA.reseat_candidate(plan)
        assert not seat.is_retreat
        chk2 = CK.check_candidate(seat, scene)
        assert chk2.start_exempt and not chk2.start_separating
        assert chk2.to_dict()["start_exemption_kind"] == "bound"
        assert set(chk2.exempt_bounds_m) == {"forearm", "thumb_pad", "palm"}
        for u in chk.verdict.table_exemptions:
            if "retreat start: strictly separating" in u["reasons"]:
                assert u["start_exemption"] == "separating"
