"""#213 stage B: the runtime contact monitor (`monitor_contacts`) and the swept
capture (`capture_stereo` with grading "swept").

The wire, the monitor on a hand-made MuJoCo world with a known answer (a 1 kg box
on a table presses with m*g = 9.81 N), the server's replies in process, and the
swept grades on the real model.  Nothing moves a robot.  Python 3.8 compatible.
"""

import asyncio
import json
import math
import os
import sys
import threading
import time

import pytest

_HERE = os.path.dirname(__file__)
_ROOT = os.path.abspath(os.path.join(_HERE, "..", ".."))
for _p in ("native_mujoco", "src"):
    sys.path.insert(0, os.path.join(_ROOT, _p))

import protocol as P  # noqa: E402

np = pytest.importorskip("numpy")


# -- the wire ---------------------------------------------------------------------

class TestWire:
    def test_protocol_version_stays_one_and_the_catalogue_has_the_new_types(self):
        assert P.PROTOCOL_VERSION == 1
        assert "monitor_contacts" in P._CLIENT_TYPES
        assert "contact_window" in P._SERVER_TYPES

    @pytest.mark.parametrize("action", ["start", "read", "stop"])
    def test_a_good_request_validates_and_round_trips(self, action):
        msg = P.decode(P.MonitorContacts(request_id="r1", action=action).encode())
        assert msg["type"] == "monitor_contacts" and msg["action"] == action
        P.validate_monitor_contacts(msg)

    @pytest.mark.parametrize("bad", [
        {"action": "poll"}, {"action": ""}, {"action": None}, {},
        {"action": "read", "request_id": "x" * 65}, {"action": "read", "request_id": 7},
    ])
    def test_bad_requests_are_refused(self, bad):
        with pytest.raises(ValueError):
            P.validate_monitor_contacts(bad)

    def test_the_reply_is_labelled_truth_and_round_trips(self):
        rep = P.decode(P.ContactWindow(
            request_id="r", action="read", monitoring=True, sim_step=7,
            pairs=[{"body1": "r_forearm", "body2": "table_top", "steps": 3,
                    "deepest_m": 0.0002, "max_force_n": 5.1, "min_dist_m": -0.0002,
                    "first_sim_step": 5, "last_sim_step": 7}]).encode())
        assert rep["type"] == "contact_window"
        assert rep["input_source"] == "sim_truth" and rep["ok"] is True
        assert set(rep) >= {"sim_step", "sim_time_s", "scene_revision", "age_s",
                            "paused", "window", "pairs", "dropped_pairs",
                            "pad_force_n", "objects", "monitoring", "error"}

    def test_swept_requests_take_up_to_2048_points_and_no_own_bodies(self):
        pts = lambda n: [{"name": "p%d" % i, "xyz": [0.0, 0.0, 1.0]} for i in range(n)]
        base = {"points": pts(2048), "grading": "swept", "depth_tol_m": 0.04}
        P.validate_capture_stereo(base)
        with pytest.raises(ValueError, match="2048"):
            P.validate_capture_stereo(dict(base, points=pts(2049)))
        with pytest.raises(ValueError):
            P.validate_capture_stereo(dict(base, grading="all"))
        with pytest.raises(ValueError):
            P.validate_capture_stereo(dict(base, depth_tol_m=float("nan")))
        with pytest.raises(ValueError):
            P.validate_capture_stereo(dict(base, points=[
                {"name": "a", "xyz": [0, 0, float("inf")]}]))

    def test_a_tip_request_is_unchanged(self):
        pts = [{"name": "tip", "xyz": [0.5, -0.3, 1.2]}]
        ok = {"points": pts, "own_bodies": ["r_wrist2hand"], "window_m": 0.015,
              "depth_tol_m": 0.04}
        P.validate_capture_stereo(ok)
        with pytest.raises(ValueError, match="own_bodies"):
            P.validate_capture_stereo({k: v for k, v in ok.items() if k != "own_bodies"})
        with pytest.raises(ValueError, match="16"):
            P.validate_capture_stereo(dict(ok, points=[
                {"name": "p%d" % i, "xyz": [0, 0, 1]} for i in range(17)]))
        assert P.CaptureStereo().grading == "tip"
        assert P.StereoCapture().swept == {} and P.StereoCapture().grading == "tip"


# -- the monitor on a world with a known answer -----------------------------------------

XML = """
<mujoco>
  <option timestep="0.002" gravity="0 0 -9.81"/>
  <worldbody>
    <body name="table_top"><geom type="box" size="2 2 0.05" pos="0 0 -0.05"/></body>
    <body name="r_forearm" pos="0 0 0.0495">
      <freejoint/><geom type="box" size="0.05 0.05 0.05" mass="1.0"/></body>
    <body name="l_forearm" pos="0.5 0.5 0.0495">
      <freejoint/><geom type="box" size="0.05 0.05 0.05" mass="1.0"/></body>
    <body name="can" pos="-0.5 0 0.0495">
      <freejoint/><geom type="box" size="0.05 0.05 0.05" mass="1.0"/></body>
    <body name="r_hand" pos="0.5 -0.5 0.0495">
      <freejoint/><geom type="box" size="0.05 0.05 0.05" mass="1.0"/></body>
  </worldbody>
</mujoco>
"""


@pytest.fixture
def world():
    mujoco = pytest.importorskip("mujoco")
    model = mujoco.MjModel.from_xml_string(XML)
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    return mujoco, model, data


def run(mujoco, model, data, mon, steps, start_step=0):
    for i in range(steps):
        mujoco.mj_step(model, data)
        if mon.active:
            mon.mark_step(time.monotonic())
            mon.add_step_from_data(model, data, start_step + i + 1)


class TestMonitor:
    def test_it_is_off_until_started_and_costs_nothing_then(self, world):
        from contact_monitor import RuntimeContactMonitor
        mujoco, model, data = world
        mon = RuntimeContactMonitor()
        assert mon.active is False
        run(mujoco, model, data, mon, 50)
        assert mon.read(1) is None                      # not monitoring: None, not empty

    def test_the_normal_force_is_the_weight_summed_over_the_pairs_contacts(self, world):
        from contact_monitor import RuntimeContactMonitor
        mujoco, model, data = world
        mon = RuntimeContactMonitor()
        run(mujoco, model, data, mon, 500)              # settle on the table
        ok, why = mon.start(1, 500)
        assert ok and why == "" and mon.active
        run(mujoco, model, data, mon, 200, 500)
        mon.note_state(700, 1.4, False, "rev", 0.0, [])
        w = mon.read(1)
        pairs = {(p["body1"], p["body2"]): p for p in w["pairs"]}
        # only the right arm's boxes: not the left arm, not the "can"
        assert set(pairs) == {("r_forearm", "table_top"), ("r_hand", "table_top")}
        for p in pairs.values():
            assert p["max_force_n"] == pytest.approx(9.81, rel=0.05)
            assert p["steps"] == 200
            assert 0.0 <= p["deepest_m"] < 0.001
            assert p["first_sim_step"] == 501 and p["last_sim_step"] == 700
            # #213 follow-up (version 2): the values at the pair's LAST contact step
            assert p["last_force_n"] == pytest.approx(9.81, rel=0.05)
            assert p["last_force_n"] <= p["max_force_n"] + 1e-9
            assert 0.0 <= p["last_depth_m"] <= p["deepest_m"] + 1e-12
        assert w["window"]["steps"] == 200 and w["dropped_pairs"] == 0

    def test_the_end_values_are_the_last_contact_steps_not_the_maxima(self, world):
        """A box lifted off the table: the window's maximum is the resting force,
        its end value the force at the last step it still touched (smaller)."""
        from contact_monitor import RuntimeContactMonitor
        mujoco, model, data = world
        mon = RuntimeContactMonitor()
        run(mujoco, model, data, mon, 500)
        mon.start(1, 500)
        run(mujoco, model, data, mon, 50, 500)
        bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "r_forearm")
        for i in range(200):                       # push it up, gently, until it leaves
            data.xfrc_applied[bid, 2] = 9.81 * min(1.0, (i + 1) / 100.0) * 1.2
            mujoco.mj_step(model, data)
            mon.mark_step(time.monotonic())
            mon.add_step_from_data(model, data, 551 + i)
        mon.note_state(750, 1.5, False, "rev", 0.0, [])
        w = mon.read(1)
        p = {(q["body1"], q["body2"]): q for q in w["pairs"]}[("r_forearm", "table_top")]
        assert p["max_force_n"] == pytest.approx(9.81, rel=0.05)
        assert p["last_force_n"] < 0.5 * p["max_force_n"]
        assert p["last_sim_step"] < 750

    def test_a_read_opens_the_next_window(self, world):
        from contact_monitor import RuntimeContactMonitor
        mujoco, model, data = world
        mon = RuntimeContactMonitor()
        run(mujoco, model, data, mon, 500)
        mon.start(1, 500)
        run(mujoco, model, data, mon, 100, 500)
        first = mon.read(1)
        second = mon.read(1)                            # nothing stepped in between
        assert first["pairs"] and second["pairs"] == []
        run(mujoco, model, data, mon, 40, 600)
        third = mon.read(1)
        assert {p["steps"] for p in third["pairs"]} == {40}

    def test_each_connection_has_its_own_window(self, world):
        from contact_monitor import RuntimeContactMonitor
        mujoco, model, data = world
        mon = RuntimeContactMonitor()
        run(mujoco, model, data, mon, 500)
        mon.start(1, 500)
        run(mujoco, model, data, mon, 50, 500)
        mon.start(2, 550)
        run(mujoco, model, data, mon, 30, 550)
        a, b = mon.read(1), mon.read(2)
        assert {p["steps"] for p in a["pairs"]} == {80}
        assert {p["steps"] for p in b["pairs"]} == {30}
        assert mon.monitoring(1) and mon.monitoring(2)

    def test_stop_closes_it_and_the_switch_turns_off_with_the_last_window(self, world):
        from contact_monitor import RuntimeContactMonitor
        mon = RuntimeContactMonitor()
        mon.start(1, 0)
        mon.start(2, 0)
        assert mon.stop(1) is True and mon.active is True
        assert mon.stop(1) is False                      # already closed
        assert mon.read(1) is None
        mon.stop(2)
        assert mon.active is False

    def test_clients_and_pairs_are_bounded(self, world):
        from contact_monitor import RuntimeContactMonitor
        mujoco, model, data = world
        mon = RuntimeContactMonitor(max_pairs=1, max_clients=2)
        assert mon.start(1, 0)[0] and mon.start(2, 0)[0]
        ok, why = mon.start(3, 0)
        assert not ok and "at most 2" in why
        assert mon.start(1, 0)[0]                        # reopening your own is fine
        run(mujoco, model, data, mon, 500)
        mon.start(1, 500)
        run(mujoco, model, data, mon, 20, 500)
        w = mon.read(1)
        assert len(w["pairs"]) == 1 and w["dropped_pairs"] >= 1

    def test_objects_pad_force_age_and_pause_are_reported(self, world):
        from contact_monitor import RuntimeContactMonitor
        mon = RuntimeContactMonitor(max_objects=2)
        mon.start(1, 0)
        mon.note_state(10, 0.02, True, "revX", 0.3,
                       [{"object_id": "a", "pos_xyz": [1, 2, 3]},
                        {"object_id": "b", "pos_xyz": [4, 5, 6]},
                        {"object_id": "c", "pos_xyz": [7, 8, 9]},
                        {"object_id": 5, "pos_xyz": [0, 0, 0]}])
        mon.note_state(11, 0.022, True, "revX", 0.1, [])
        mon.mark_step(time.monotonic() - 3.0)
        w = mon.read(1)
        assert w["pad_force_n"] == 0.3                   # the window's maximum
        assert w["paused"] is True and w["scene_revision"] == "revX"
        assert w["sim_step"] == 11 and w["age_s"] >= 3.0
        assert w["objects"] == {}                        # the latest push had none

    def test_it_never_writes_the_simulation(self, world):
        from contact_monitor import RuntimeContactMonitor
        mujoco, model, data = world
        mon = RuntimeContactMonitor()
        run(mujoco, model, data, mon, 300)
        mon.start(1, 300)
        before = (data.qpos.copy(), data.qvel.copy(), data.ctrl.copy(), float(data.time))
        for _ in range(5):
            mon.add_step_from_data(model, data, 301)
            mon.read(1)
        after = (data.qpos, data.qvel, data.ctrl, float(data.time))
        assert all(np.array_equal(a, b) for a, b in zip(before[:3], after[:3]))
        assert before[3] == after[3]

    def test_the_real_arm_at_rest_presses_the_board_with_its_forearm_only(self):
        pytest.importorskip("mujoco")
        pytest.importorskip("yaml")
        from simulation_core import SimulationCore
        from joint_map import by_name
        from reachy_ai.motion import rig_routes as R
        from contact_monitor import RuntimeContactMonitor
        core = SimulationCore.from_paths(
            os.path.join(_ROOT, "native_mujoco", "model", "reachy_1_2.xml"),
            os.path.join(_ROOT, "scenes", "FWDCenterLabSivaPool.yaml"))
        for n in R.R_JOINTS:
            core.controller.set_compliant("act_" + n, False)
            core.controller.set_goal_position(
                "act_" + n, by_name(n).sdk_deg_to_mjcf_rad(R.REST[n]))
        mon = RuntimeContactMonitor()
        for _ in range(1500):
            core.advance()
        mon.start(1, core.step)
        for _ in range(250):
            core.advance()
            mon.mark_step(time.monotonic())
            mon.add_step_from_data(core.model, core.data, core.step)
        w = mon.read(1)
        got = {(p["body1"], p["body2"]): p for p in w["pairs"]}
        assert ("r_forearm", "table_top") in got
        assert got[("r_forearm", "table_top")]["max_force_n"] == pytest.approx(10.9, abs=1.5)
        assert not any(b1 == "r_gripper_thumb" for b1, _ in got)   # the thumb frame is not pressing
        assert not any(b2.startswith(("r_", "l_")) or b2 in ("torso", "head")
                       for _, b2 in got)               # no self-contact
        for f in ("MUJOCO_LOG.TXT",):
            for d in (_ROOT, os.path.join(_ROOT, "native_mujoco")):
                try:
                    os.remove(os.path.join(d, f))
                except OSError:
                    pass


# -- the server, in process -----------------------------------------------------------------

@pytest.fixture(scope="module")
def srv():
    pytest.importorskip("mujoco")
    pytest.importorskip("websockets")
    from server import ReachyMujocoServer
    return ReachyMujocoServer(
        os.path.join(_ROOT, "native_mujoco", "model", "reachy_1_2.xml"),
        "127.0.0.1", 0)


class TestServerMonitor:
    def test_hello_advertises_the_monitor_and_the_swept_capture(self, srv):
        caps = srv._hello_capabilities()
        assert caps["contact_monitor"]["version"] == 2
        assert caps["contact_monitor"]["max_pairs"] == P.MAX_MONITOR_PAIRS
        assert caps["swept_capture"]["max_points"] == P.MAX_SWEPT_POINTS
        # version 2 names the hiding body per point (#213, 2026-11-30)
        assert caps["swept_capture"]["version"] == 2 and caps["swept_capture"]["hider"] is True
        assert caps["stereo_capture"] is True and caps["execution_lease"] is True

    def test_a_read_without_a_start_is_an_error_not_an_empty_window(self, srv):
        r = srv._monitor_request(901, {"request_id": "a", "action": "read"})
        assert r.ok is False and "start" in r.error and r.monitoring is False
        assert r.request_id == "a"

    def test_start_read_stop_answer_the_requester_with_sim_truth(self, srv):
        r = srv._monitor_request(902, {"request_id": "s", "action": "start"})
        assert r.ok and r.monitoring and r.input_source == "sim_truth"
        assert srv._monitor.active
        rd = srv._monitor_request(902, {"request_id": "r", "action": "read"})
        assert rd.ok and rd.monitoring and rd.pairs == [] and rd.request_id == "r"
        json.loads(rd.encode())
        st = srv._monitor_request(902, {"request_id": "x", "action": "stop"})
        assert st.ok and not st.monitoring
        assert srv._monitor.active is False

    def test_a_bad_request_is_an_error_reply(self, srv):
        r = srv._monitor_request(903, {"request_id": "b", "action": "poll"})
        assert r.ok is False and "action" in r.error

    def test_it_does_not_advance_the_simulation(self, srv):
        step, t = srv._sim.step, float(srv._sim.data.time)
        for action in ("start", "read", "read", "stop"):
            srv._monitor_request(904, {"request_id": action, "action": action})
        assert srv._sim.step == step and float(srv._sim.data.time) == t

    def test_the_lease_does_not_block_a_read_only_monitor(self, srv):
        srv._control = {"conn_id": 1, "client_id": "x", "motion_client_id": "m",
                        "expires_at": time.monotonic() + 60.0, "reason": ""}
        try:
            assert srv._blocked_by_control("monitor_contacts", "y") is None
            assert srv._blocked_by_control("capture_stereo", "y") is None
        finally:
            srv._control = None


# -- the swept capture on the real model ----------------------------------------------------

def _loop():
    loop = asyncio.new_event_loop()
    t = threading.Thread(target=loop.run_forever, daemon=True)
    t.start()
    return loop, t


class TestSweptCapture:
    @pytest.fixture(scope="class")
    def served(self, srv):
        import mujoco
        from renderer import StereoRenderer
        from reachy_ai.motion import gaze
        from reachy_ai.motion import kinematics as K
        from reachy_ai.motion import rig_routes as R
        import numpy as _np
        loop, t = _loop()
        srv._loop = loop
        q = asyncio.Queue(maxsize=8)
        srv._capture_qs[77] = q
        m, d = srv._model, srv._sim.data
        mujoco.mj_resetData(m, d)
        d.qpos[:] = m.key("home").qpos
        for name in K.R_ARM_JOINTS + ["r_gripper"]:
            jid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, name)
            d.qpos[m.jnt_qposadr[jid]] = math.radians(R.PRESENT[name])
        # aim the head at the forearm's middle
        q7 = [R.PRESENT[n] for n in R.ARM7]
        _s, elbow, wrist, _R = K.link_frames(q7)
        mid = 0.5 * (elbow + wrist)
        pitch, yaw = gaze.neck_angles_for(tuple(mid))
        for name, deg in (("neck_pitch", pitch), ("neck_yaw", yaw)):
            jid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, name)
            d.qpos[m.jnt_qposadr[jid]] = math.radians(deg)
        mujoco.mj_forward(m, d)
        eye = _np.array(d.cam_xpos[mujoco.mj_name2id(
            m, mujoco.mjtObj.mjOBJ_CAMERA, "left_camera")])
        ray = (mid - eye) / _np.linalg.norm(mid - eye)
        beyond = mid + 0.12 * ray                       # 12 cm behind the forearm
        beside = mid + _np.cross(ray, [0, 0, 1.0]) * 0.25
        pts = [{"name": "behind_arm", "xyz": [float(v) for v in beyond]},
               {"name": "beside", "xyz": [float(v) for v in beside]},
               {"name": "in_head", "xyz": list(gaze.NECK_PIVOT_IN_WORLD)},
               {"name": "ahead_of_the_arm",
                "xyz": [float(v) for v in eye + 0.8 * (mid - eye)]}]
        why = srv._submit_capture(77, {
            "request_id": "sw", "points": pts, "grading": "swept",
            "depth_tol_m": 0.04})
        assert why == ""
        renderer = StereoRenderer(m, 640, 480)
        try:
            srv._serve_captures(renderer, srv._sim.copy_data())
        finally:
            renderer.close()
        fut = asyncio.run_coroutine_threadsafe(asyncio.wait_for(q.get(), 3.0), loop)
        reply = json.loads(fut.result(5.0).encode())
        loop.call_soon_threadsafe(loop.stop)
        t.join(timeout=2.0)
        srv._capture_qs.pop(77, None)
        return reply, [p["name"] for p in pts]

    def test_the_reply_is_one_sim_step_both_eyes_and_per_point_grades(self, served, srv):
        reply, names = served
        assert reply["error"] == "" and reply["grading"] == "swept"
        assert reply["input_source"] == "sim_truth"
        assert reply["sim_step"] == srv._sim.step
        assert set(reply["cameras"]) == {"left_camera", "right_camera"}
        for cam in reply["cameras"].values():
            assert cam["jpeg_b64"] and "points" not in cam
        sw = reply["swept"]
        assert sw["count"] == 4 and sw["block_px"] == 9
        for key in ("seen", "left", "right", "in_frame", "hidden"):
            assert len(sw[key]) == 4
        assert "depth_b64" not in json.dumps(reply)

    def test_the_arm_itself_in_front_hides_a_point_with_no_own_body_exemption(self, served):
        reply, names = served
        sw = reply["swept"]
        by = {n: (sw["seen"][i], sw["in_frame"][i], sw["hidden"][i])
              for i, n in enumerate(names)}
        # 12 cm behind the forearm, in the frame: hidden by the ARM, so unseen
        assert by["behind_arm"] == (0, 1, 1)
        assert any("r_" in o for o in sw["occluders"]) or sw["occluders"]
        # open space beside it and in front of it is seen
        assert by["beside"][0] == 1 and by["ahead_of_the_arm"][0] == 1

    def test_the_reply_names_the_hiding_body_per_point_per_eye_and_its_class(self, served):
        """#213, owner decision 2026-11-30: the robot-shadow exemption needs to know
        WHAT hid a point.  Compact: an index into a legend of body names per eye
        (-1: not hidden) and the class of each name (robot / part / board)."""
        reply, names = served
        sw = reply["swept"]
        assert len(sw["hider_left"]) == len(sw["hider_right"]) == 4
        assert len(sw["hider_names"]) == len(sw["hider_classes"])
        i = names.index("behind_arm")
        got = [sw["hider_names"][sw[k][i]] for k in ("hider_left", "hider_right") if sw[k][i] >= 0]
        assert got and all(g.startswith("r_") for g in got)             # the arm hid it
        classes = dict(zip(sw["hider_names"], sw["hider_classes"]))
        assert all(classes[g] == "robot" for g in got)
        # seen points and points behind the eyes name nobody
        for n in ("beside", "ahead_of_the_arm", "in_head"):
            j = names.index(n)
            assert sw["hider_left"][j] == -1 and sw["hider_right"][j] == -1

    def test_the_hider_classes_separate_the_robot_from_parts_and_the_board(self, srv):
        srv._tracked_names = {"red_cube"}
        assert srv._hider_class("torso") == "robot"
        assert srv._hider_class("r_forearm") == "robot"
        assert srv._hider_class("l_upper_arm") == "robot"
        assert srv._hider_class("head") == "robot" and srv._hider_class("pedestal") == "robot"
        assert srv._hider_class("red_cube") == "part"
        assert srv._hider_class("table_top") == "board"
        assert srv._hider_class("rig_rail_back") == "board" and srv._hider_class("world") == "board"

    def test_unseen_is_not_free_a_point_behind_the_eyes_is_unseen_and_not_hidden(self, served):
        reply, names = served
        sw = reply["swept"]
        i = names.index("in_head")
        assert sw["seen"][i] == 0 and sw["in_frame"][i] == 0 and sw["hidden"][i] == 0
        assert sw["seen"][0] == (sw["left"][0] and sw["right"][0])

    def test_a_tip_capture_still_works_as_before(self, srv):
        why = srv._submit_capture(78, {
            "request_id": "t", "points": [{"name": "tip", "xyz": [0.4, 0.0, 0.9]}],
            "own_bodies": ["r_wrist2hand"], "window_m": 0.015, "depth_tol_m": 0.04})
        assert why == ""
        while not srv._capture_requests.empty():
            srv._capture_requests.get_nowait()
        srv._capture_pending.clear()
