"""#248: the physics rollout, the simulator side (`native_mujoco/rollout.py`, the
``rollout`` message of `protocol.py`, and the server's queue, copy and worker).

The wire and its bounds; the rollout on the real model and scene: it copies the
live state and never writes it, it is deterministic from the same snapshot, it
measures with the flight's monitor, it flies the SDK's minimum-jerk legs from the
last commanded goal, it stiffens a compliant arm in the copy only, and it stops at
its simulated bound, its wall budget and a leg that does not converge.  The A1
evidence of #247 is reproduced: at REST on the table, a lift whose first leg
presses the forearm harder than it pressed at the start is refused by its rollout.
Python 3.8 compatible.
"""

import asyncio
import json
import math
import os
import sys
import threading
import time
import types

import pytest

_HERE = os.path.dirname(__file__)
_ROOT = os.path.abspath(os.path.join(_HERE, "..", ".."))
for _p in ("native_mujoco", "src"):
    _abs = os.path.join(_ROOT, _p)
    if _abs not in sys.path:
        sys.path.insert(0, _abs)

import protocol as P  # noqa: E402

np = pytest.importorskip("numpy")

ARM = P.ROLLOUT_JOINTS
GROSS = ["r_shoulder_pitch", "r_shoulder_roll", "r_arm_yaw", "r_elbow_pitch"]


def req(candidates, **kw):
    out = dict(candidates=candidates, hold_s=0.1, sample_period_s=0.01,
               command_period_s=0.02, track_tol_deg=6.0, gross_joints=list(GROSS),
               retries=5, settle_pass_s=0.8, max_sim_s=8.0, budget_s=10.0)
    out.update(kw)
    return out


# -- the wire ----------------------------------------------------------------------

class TestWire:
    def good(self):
        return req([{"id": "a", "legs": [{"pose": {"r_elbow_pitch": -80.0}, "seconds": 0.5}]}])

    def test_the_catalogue_has_the_new_types(self):
        assert P.PROTOCOL_VERSION == 1
        assert "rollout" in P._CLIENT_TYPES and "rollout_result" in P._SERVER_TYPES

    def test_a_good_request_validates_and_round_trips(self):
        P.validate_rollout(self.good())
        msg = P.decode(P.Rollout(request_id="r", **{k: v for k, v in self.good().items()}).encode())
        assert msg["type"] == "rollout"
        P.validate_rollout(msg)

    @pytest.mark.parametrize("change", [
        {"candidates": []},
        {"candidates": [{"id": "a", "legs": [{"pose": {"r_elbow_pitch": 0.0}, "seconds": 0.5}]}] * 25},
        {"candidates": [{"id": "a", "legs": [{"pose": {"r_elbow_pitch": 0.0}, "seconds": 0.5}] * 17}]},
        {"candidates": [{"id": "a", "legs": [{"pose": {"l_elbow_pitch": 0.0}, "seconds": 0.5}]}]},
        {"candidates": [{"id": "a", "legs": [{"pose": {"neck_yaw": 0.0}, "seconds": 0.5}]}]},
        {"candidates": [{"id": "a", "legs": [{"pose": {"r_elbow_pitch": float("inf")}, "seconds": 0.5}]}]},
        {"candidates": [{"id": "a", "legs": [{"pose": {"r_elbow_pitch": 0.0}, "seconds": 0.0}]}]},
        {"candidates": [{"id": "a", "legs": [{"pose": {"r_elbow_pitch": 0.0}, "seconds": 11.0}]}]},
        {"candidates": [{"id": "", "legs": [{"pose": {"r_elbow_pitch": 0.0}, "seconds": 0.5}]}]},
        {"candidates": [{"id": "a", "legs": [{"seconds": 0.5}]}]},
        {"candidates": [{"id": "a", "legs": [{"pose": [], "seconds": 0.5}]}]},
        {"candidates": [{"id": "a", "legs": [{"pose": {}, "seconds": 0.5}]}]},
        {"retries": True}, {"retries": 11}, {"retries": -1},
        {"gross_joints": []}, {"gross_joints": ["neck_yaw"]},
        {"hold_s": 2.0}, {"max_sim_s": 31.0}, {"max_sim_s": 0.0}, {"budget_s": 0.0},
        {"budget_s": float("nan")}, {"track_tol_deg": 0.0}, {"request_id": "x" * 65},
    ])
    def test_bad_requests_are_refused(self, change):
        bad = dict(self.good(), **change)
        with pytest.raises(ValueError):
            P.validate_rollout(bad)

    def test_a_hold_leg_is_valid_and_an_empty_pose_is_not(self):
        # #248b (E4): the hold is explicit; an empty pose is refused again as in #254
        P.validate_rollout(req([{"id": "h", "legs": [{"hold": True, "seconds": 0.08}] * 16}]))
        with pytest.raises(ValueError):
            P.validate_rollout(req([{"id": "h", "legs": [{"pose": {}, "seconds": 0.08}]}]))
        with pytest.raises(ValueError):                   # still known joints
            P.validate_rollout(req([{"id": "h", "legs": [{"pose": {"neck_yaw": 1.0},
                                                            "seconds": 0.08}]}]))

    def test_the_reply_is_labelled_truth(self):
        rep = P.decode(P.RolloutResult(request_id="r", state_sha256="a" * 64).encode())
        assert rep["type"] == "rollout_result" and rep["input_source"] == "sim_truth"
        assert rep["ok"] is True and rep["candidates"] == []


# -- the rollout on the real model and scene -----------------------------------------

@pytest.fixture(scope="module")
def srv():
    pytest.importorskip("mujoco")
    pytest.importorskip("websockets")
    from server import ReachyMujocoServer
    cwd = os.getcwd()
    os.chdir(os.path.join(_ROOT, "native_mujoco"))
    try:
        s = ReachyMujocoServer(
            os.path.join(_ROOT, "native_mujoco", "model", "reachy_1_2.xml"),
            "127.0.0.1", 0,
            scene_path=os.path.join(_ROOT, "scenes", "FWDCenterLabSivaPool.yaml"))
    finally:
        os.chdir(cwd)
    return s


def settle(srv, n=1000, stiff=True):
    import mujoco
    sim = srv._sim
    for i in range(8):
        sim.controller.set_compliant(i, not stiff)
    for _ in range(n):
        sim.control_step(sim.model.opt.timestep)
        mujoco.mj_step(sim.model, sim.data)
        sim.step += 1


@pytest.fixture(scope="module")
def at_rest(srv):
    """The arm stiff at its home keyframe, settled on the table (the forearm on
    table_top: the A1 situation)."""
    import mujoco
    import rollout as RL
    sim = srv._sim
    sim._reset_physics()
    sim.controller.sync_targets_to_current(sim.data)
    settle(srv)
    snap = RL.take_snapshot(sim)
    j0 = {n: RL._BY_NAME[n].mjcf_rad_to_sdk_deg(float(sim.data.qpos[RL._BY_NAME[n].mjcf_index]))
          for n in ARM}
    return snap, j0


def legs_from(j0, joint, step_deg, n=6, seconds=0.5):
    out = []
    for k in range(1, n + 1):
        p = dict(j0)
        p[joint] = j0[joint] + step_deg * k
        out.append({"pose": p, "seconds": seconds})
    return out


class TestRollout:
    def test_the_monitor_shape_and_what_each_window_carries(self, at_rest):
        import rollout as RL
        snap, j0 = at_rest
        out = RL.run_request(snap, req([{"id": "lift", "legs": legs_from(j0, "r_shoulder_pitch", -5.0, 2)}]))
        c = out["candidates"][0]
        assert c["complete"] and len(c["legs"]) == 2 and c["legs_requested"] == 2
        for w in [c["start"]] + c["legs"]:
            assert set(w) >= {"pairs", "pad_force_n", "steps", "objects", "joints_deg"}
            assert set(w["joints_deg"]) == set(ARM)
            for p in w["pairs"]:
                assert set(p) >= {"body1", "body2", "steps", "deepest_m", "max_force_n",
                                  "min_dist_m", "last_force_n", "last_depth_m"}
                assert p["body1"].startswith("r_")
        assert "red_cube" in c["start"]["objects"]
        assert c["start"]["steps"] == 50                  # 0.1 s at 500 Hz
        assert out["state_sha256"] == snap.state_sha256 and len(out["request_sha256"]) == 64
        assert c["sim_s"] > 1.0 and c["wall_s"] > 0.0

    def test_it_never_writes_the_live_state(self, srv, at_rest):
        import rollout as RL
        sim = srv._sim
        before = (RL.state_hash(sim.model, sim.data, sim.controller), sim.step,
                  float(sim.data.time), sim.model.actuator_gainprm.copy())
        snap = RL.take_snapshot(sim)
        _, j0 = at_rest
        RL.run_request(snap, req([{"id": "x", "legs": legs_from(j0, "r_elbow_pitch", 5.0, 2)}]))
        assert RL.state_hash(sim.model, sim.data, sim.controller) == before[0]
        assert (sim.step, float(sim.data.time)) == before[1:3]
        assert np.array_equal(sim.model.actuator_gainprm, before[3])

    def test_the_copy_is_its_own_the_live_loop_cannot_reach_it(self, srv):
        import rollout as RL
        sim = srv._sim
        snap = RL.take_snapshot(sim)
        gains = snap.model.actuator_gainprm.copy()
        qpos = snap.data.qpos.copy()
        goal0 = snap.controller.state[0].goal_position
        sim.controller.set_compliant(0, True)         # the live loop zeroes its gain
        sim.controller.set_goal_position(0, goal0 + 0.3)
        try:
            settle(srv, 5, stiff=True)
            sim.controller.set_compliant(0, True)
            sim.control_step(sim.model.opt.timestep)
            assert sim.model.actuator_gainprm[0, 0] == 0.0
            assert np.array_equal(snap.model.actuator_gainprm, gains)
            assert np.array_equal(snap.data.qpos, qpos)
            assert snap.controller.state[0].goal_position == goal0
        finally:
            settle(srv, 1, stiff=True)

    def test_it_is_deterministic_from_one_snapshot(self, at_rest):
        import rollout as RL
        snap, j0 = at_rest
        legs = legs_from(j0, "r_shoulder_pitch", -5.0, 3)
        a = RL.run_request(snap, req([{"id": "a", "legs": legs}, {"id": "b", "legs": legs}]))
        b = RL.run_request(snap, req([{"id": "a", "legs": legs}, {"id": "b", "legs": legs}]))
        strip = lambda c: json.dumps({k: v for k, v in c.items() if k not in ("wall_s", "id")},
                                     sort_keys=True)
        assert strip(a["candidates"][0]) == strip(a["candidates"][1])
        assert strip(a["candidates"][0]) == strip(b["candidates"][0])
        assert a["request_sha256"] == b["request_sha256"]

    def test_the_hash_names_the_state(self, srv, at_rest):
        import rollout as RL
        snap, _ = at_rest
        settle(srv, 5)
        assert RL.take_snapshot(srv._sim).state_sha256 != snap.state_sha256

    def test_a_hold_leg_keeps_the_goals_and_its_window_is_a_tenth_of_a_second(self, at_rest):
        """#248b (E4): a hold leg holds the goals (the D3 noise measurement).  A leg of
        0.08 s is a 0.1 s window (the goto runs one command period past it); the arm
        does not move and the resting contacts stay."""
        import rollout as RL
        snap, j0 = at_rest
        out = RL.run_request(snap, req([{"id": "hold", "legs": [{"hold": True, "seconds": 0.08}] * 6}]))
        c = out["candidates"][0]
        assert c["complete"] and c["stop"] is None and len(c["legs"]) == 6
        dt = snap.model.opt.timestep
        assert [w["steps"] for w in c["legs"]] == [int(round(0.1 / dt))] * 6
        for w in c["legs"]:
            assert w["restreams"] == 0
            for n, v in j0.items():
                assert abs(w["joints_deg"][n] - c["start"]["joints_deg"][n]) < 0.05, n
        keys = {(p["body1"], p["body2"]) for p in c["start"]["pairs"]}
        assert ("r_forearm", "table_top") in keys
        assert all(("r_forearm", "table_top") in {(p["body1"], p["body2"]) for p in w["pairs"]}
                   for w in c["legs"])

    def test_a_lift_whose_first_leg_presses_the_forearm_harder_is_refused(self, at_rest):
        """#247's A1 evidence: at REST, the first leg presses the REST support pair
        harder (the goto starts from the last commanded goal, below the table),
        then lifts.  The rollout sees it; the model check could not."""
        import rollout as RL
        from reachy_ai.experience.models import SimulatorIdentity
        from reachy_ai.tasks.recovery import rollout as RO
        snap, j0 = at_rest
        out = RL.run_request(snap, req([{"id": "lift", "legs": legs_from(j0, "r_shoulder_pitch", -5.0)}]))
        c = out["candidates"][0]
        start = {(p["body1"], p["body2"]): p for p in c["start"]["pairs"]}
        assert ("r_forearm", "table_top") in start
        leg0 = {(p["body1"], p["body2"]): p for p in c["legs"][0]["pairs"]}
        assert leg0[("r_forearm", "table_top")]["max_force_n"] > start[("r_forearm", "table_top")]["max_force_n"]
        cand = types.SimpleNamespace(id="lift", contact_route="", is_retreat=True,
                                     arrival_posture="present", points=[])
        v = RO.judge(cand, c, reply=out, backend="mujoco-remote",
                     identity=SimulatorIdentity(model_sha256="m", backend_name="native_mujoco"),
                     env={})
        assert v.refused and v.reasons[0]["rule"] == RO.RULE_START
        assert v.reasons[0]["pair"] == "r_forearm|table_top" and v.reasons[0]["leg"] == 0
        assert not any(r["rule"] == RO.RULE_INCOMPLETE for r in v.reasons)

    def test_a_move_in_the_air_passes(self, srv):
        import mujoco
        import rollout as RL
        from reachy_ai.experience.models import SimulatorIdentity
        from reachy_ai.motion import rig_routes as R
        from reachy_ai.tasks.recovery import rollout as RO
        sim = srv._sim
        for n in ARM:
            e = RL._BY_NAME[n]
            sim.data.qpos[e.mjcf_index] = e.sdk_deg_to_mjcf_rad(R.PRESENT[n])
            sim.data.qvel[e.mjcf_index] = 0.0
        mujoco.mj_forward(sim.model, sim.data)
        sim.controller.sync_targets_to_current(sim.data)
        settle(srv, 500)
        snap = RL.take_snapshot(sim)
        j0 = {n: RL._BY_NAME[n].mjcf_rad_to_sdk_deg(float(sim.data.qpos[RL._BY_NAME[n].mjcf_index]))
              for n in ARM}
        out = RL.run_request(snap, req([{"id": "air", "legs": legs_from(j0, "r_elbow_pitch", 3.0, 3)}]))
        c = out["candidates"][0]
        assert c["start"]["pairs"] == [] and all(w["pairs"] == [] for w in c["legs"])
        cand = types.SimpleNamespace(id="air", contact_route="", is_retreat=True,
                                     arrival_posture="present", points=[])
        v = RO.judge(cand, c, reply=out, backend="mujoco-remote",
                     identity=SimulatorIdentity(model_sha256="m", backend_name="native_mujoco"),
                     env={})
        assert not v.refused, v.reasons
        assert v.max_displacement_m < RO.DISPLACEMENT_RESOLUTION_M
        # each leg ends at its commanded pose (the SDK profile lands its last sample)
        last = c["legs"][-1]["joints_deg"]["r_elbow_pitch"]
        assert last == pytest.approx(j0["r_elbow_pitch"] + 9.0, abs=1.5)

    def test_a_compliant_arm_is_stiffened_in_the_copy_only(self, srv, at_rest):
        import rollout as RL
        _, j0 = at_rest
        sim = srv._sim
        for i in range(8):
            sim.controller.set_compliant(i, True)
        try:
            snap = RL.take_snapshot(sim)
            out = RL.run_request(snap, req([{"id": "x", "legs": legs_from(j0, "r_elbow_pitch", 2.0, 1)}]))
            assert sorted(out["candidates"][0]["stiffened"]) == sorted(ARM)
            assert all(sim.controller.state[i].compliant for i in range(8))
        finally:
            for i in range(8):
                sim.controller.set_compliant(i, False)

    def test_the_simulated_bound_cuts_it_and_says_so(self, at_rest):
        import rollout as RL
        snap, j0 = at_rest
        out = RL.run_request(snap, req([{"id": "x", "legs": legs_from(j0, "r_elbow_pitch", 2.0)}],
                                       max_sim_s=0.3))
        c = out["candidates"][0]
        assert c["complete"] is False and c["stop"]["reason"] == "sim_bound"
        assert c["sim_s"] <= 0.3 + 1e-9

    def test_the_wall_budget_cuts_it_and_says_so(self, at_rest):
        import rollout as RL
        snap, j0 = at_rest
        t = {"now": 0.0}

        def clock():
            t["now"] += 0.01                       # 10 ms per call: the budget runs out
            return t["now"]
        c = RL.rollout_candidate(snap, {"id": "x", "legs": legs_from(j0, "r_elbow_pitch", 2.0)},
                                 req([], budget_s=1.0), clock=clock)
        assert c["complete"] is False and c["timed_out"] and c["stop"]["reason"] == "timeout"

    def test_a_leg_that_does_not_converge_stops_it_complete(self, at_rest):
        import rollout as RL
        snap, j0 = at_rest
        legs = legs_from(j0, "r_shoulder_pitch", 40.0, 2, seconds=0.3)   # into the table
        out = RL.run_request(snap, req([{"id": "x", "legs": legs}], retries=0, track_tol_deg=0.5))
        c = out["candidates"][0]
        assert c["complete"] and c["stop"]["reason"] == "not_converged"
        assert c["stop"]["leg"] == 0 and len(c["legs"]) == 1

    def test_the_flights_re_stream_passes_are_flown_before_it_gives_up(self, at_rest):
        import rollout as RL
        snap, j0 = at_rest
        legs = legs_from(j0, "r_shoulder_pitch", 40.0, 1, seconds=0.3)   # into the table
        out = RL.run_request(snap, req([{"id": "x", "legs": legs}], retries=2,
                                       track_tol_deg=0.5, settle_pass_s=0.1))
        c = out["candidates"][0]
        assert c["legs"][0]["restreams"] == 2 and c["stop"]["reason"] == "not_converged"
        # the passes are simulated time: 0.1 s and 0.2 s (plus a command period each)
        assert c["sim_s"] > 0.1 + 0.3 + 0.1 + 0.2


class TestProfile:
    def test_min_jerk_ends_where_it_should(self):
        pytest.importorskip("mujoco")              # rollout.py imports it
        import rollout as RL
        a, b = np.array([0.0, 10.0]), np.array([10.0, -10.0])
        assert np.allclose(RL.min_jerk(a, b, 0.5, 0.0), a)
        assert np.allclose(RL.min_jerk(a, b, 0.5, 0.5), b)
        assert np.allclose(RL.min_jerk(a, b, 0.5, 0.25), (a + b) / 2)
        assert np.allclose(RL.min_jerk(a, b, 0.5, 9.0), b)

    def test_the_sdk_starts_a_goto_from_the_goal_and_so_does_the_rollout(self):
        src = open(os.path.join(_ROOT, "native_mujoco", "rollout.py")).read()
        assert "start = self.goals_deg()" in src


# -- the server: the queue, the copy and the worker ----------------------------------------

def _loop():
    loop = asyncio.new_event_loop()
    t = threading.Thread(target=loop.run_forever, daemon=True)
    t.start()
    return loop, t


class TestServer:
    def good(self, j0=None):
        pose = {"r_elbow_pitch": -80.0} if j0 is None else dict(j0)
        return dict(req([{"id": "a", "legs": [{"pose": pose, "seconds": 0.3}]}]),
                    type="rollout", request_id="q1")

    def test_hello_advertises_the_rollout(self, srv):
        caps = srv._hello_capabilities()
        assert caps["rollout"]["version"] == 1
        assert caps["rollout"]["max_candidates"] == P.MAX_ROLLOUT_CANDIDATES
        assert caps["rollout"]["max_legs"] == P.MAX_ROLLOUT_LEGS

    def test_the_lease_does_not_block_a_read_only_rollout(self, srv):
        srv._control = {"conn_id": 1, "client_id": "x", "motion_client_id": "m",
                        "expires_at": time.monotonic() + 60.0, "reason": ""}
        try:
            assert srv._blocked_by_control("rollout", "y") is None
        finally:
            srv._control = None

    def test_a_bad_request_is_refused_at_once(self, srv):
        why = srv._submit_rollout(41, dict(self.good(), candidates=[]))
        assert why and "candidates" in why
        assert 41 not in srv._rollout_pending

    def test_one_outstanding_per_connection_and_a_bounded_queue(self, srv):
        assert srv._submit_rollout(42, self.good()) == ""
        assert "already pending" in srv._submit_rollout(42, self.good())
        assert srv._submit_rollout(43, self.good()) == ""
        why = srv._submit_rollout(44, self.good())          # the queue holds two
        assert "full" in why and 44 not in srv._rollout_pending
        while not srv._rollout_requests.empty():
            srv._rollout_requests.get_nowait()
        for c in (42, 43):
            srv._rollout_done(c)

    def test_the_sim_thread_copies_once_for_every_request_and_steps_nothing(self, srv):
        step, t = srv._sim.step, float(srv._sim.data.time)
        assert srv._submit_rollout(51, self.good()) == ""
        assert srv._submit_rollout(52, self.good()) == ""
        srv._snapshot_for_rollouts()
        jobs = [srv._rollout_jobs.get_nowait(), srv._rollout_jobs.get_nowait()]
        assert jobs[0][1] is jobs[1][1]                     # one snapshot
        assert jobs[0][1].sim_step == step
        assert srv._sim.step == step and float(srv._sim.data.time) == t
        for c in (51, 52):
            srv._rollout_done(c)

    def test_the_worker_answers_the_requester_only(self, srv, at_rest):
        _, j0 = at_rest
        loop, t = _loop()
        srv._loop = loop
        q = asyncio.Queue(maxsize=2)
        srv._rollout_qs[61] = q
        try:
            assert srv._submit_rollout(61, self.good(j0)) == ""
            srv._snapshot_for_rollouts()
            r, snap = srv._rollout_jobs.get_nowait()
            srv._serve_rollout(r, snap)
            fut = asyncio.run_coroutine_threadsafe(asyncio.wait_for(q.get(), 5.0), loop)
            reply = json.loads(fut.result(10.0).encode())
            assert reply["type"] == "rollout_result" and reply["ok"] is True
            assert reply["request_id"] == "q1" and reply["input_source"] == "sim_truth"
            assert reply["candidates"][0]["id"] == "a" and reply["queued_s"] >= 0.0
            assert 61 not in srv._rollout_pending
            # a client that went away gets nothing and frees its slot
            srv._rollout_qs.pop(61)
            assert srv._submit_rollout(61, self.good(j0)) == ""
            srv._snapshot_for_rollouts()
            r, snap = srv._rollout_jobs.get_nowait()
            srv._serve_rollout(r, snap)
            assert 61 not in srv._rollout_pending
        finally:
            srv._rollout_qs.pop(61, None)
            loop.call_soon_threadsafe(loop.stop)
            t.join(timeout=2.0)
            srv._loop = None

    def test_a_failure_is_a_reply_not_a_dead_worker(self, srv):
        loop, t = _loop()
        srv._loop = loop
        q = asyncio.Queue(maxsize=2)
        srv._rollout_qs[62] = q
        try:
            srv._rollout_pending[62] = 1
            srv._serve_rollout({"_conn_id": 62, "_queued": time.monotonic(),
                                "request_id": "z", "candidates": "not a list"}, None)
            fut = asyncio.run_coroutine_threadsafe(asyncio.wait_for(q.get(), 5.0), loop)
            reply = json.loads(fut.result(10.0).encode())
            assert reply["ok"] is False and "rollout failed" in reply["error"]
            assert 62 not in srv._rollout_pending
        finally:
            srv._rollout_qs.pop(62, None)
            loop.call_soon_threadsafe(loop.stop)
            t.join(timeout=2.0)
            srv._loop = None

    def test_the_connection_handler_routes_the_message_and_cleans_up(self):
        src = open(os.path.join(_ROOT, "native_mujoco", "server.py")).read()
        assert 'elif mtype == "rollout":' in src
        assert "self._rollout_qs.pop(conn_id, None)" in src
        assert "rol = self._rollout_qs[conn_id].get_nowait()" in src
