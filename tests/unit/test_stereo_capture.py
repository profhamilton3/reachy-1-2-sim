"""#215: the one-step stereo capture, server side.

Three tiers, cheapest first: the wire messages (no MuJoCo), the grading
function on synthetic depth and segmentation (numpy only), and one in-process
render of the compiled model (skips cleanly without `mujoco`).  Nothing starts
a server or a socket.
"""

import asyncio
import json
import math
import os
import sys

import numpy as np
import pytest

_ROOT = os.path.join(os.path.dirname(__file__), "..", "..")
sys.path.insert(0, os.path.join(_ROOT, "native_mujoco"))
sys.path.insert(0, os.path.join(_ROOT, "src"))

import capture_grading as G  # noqa: E402
import protocol as P  # noqa: E402


def _msg(**over):
    msg = {"type": "capture_stereo", "request_id": "r1",
           "points": [{"name": "tip", "xyz": [0.5, -0.3, 1.2]}],
           "own_bodies": ["r_wrist2hand"], "window_m": 0.015, "depth_tol_m": 0.04}
    msg.update(over)
    return msg


# -- the wire ---------------------------------------------------------------

class TestWire:
    def test_protocol_version_stays_one(self):
        assert P.PROTOCOL_VERSION == 1

    def test_both_types_are_in_the_catalogue(self):
        assert "capture_stereo" in P._CLIENT_TYPES
        assert "stereo_capture" in P._SERVER_TYPES

    def test_a_good_request_validates_and_round_trips(self):
        P.validate_capture_stereo(_msg())
        wire = P.CaptureStereo(request_id="r1", points=_msg()["points"],
                               own_bodies=["r_wrist2hand"]).encode()
        back = P.decode(wire)
        assert back["type"] == "capture_stereo"
        P.validate_capture_stereo(back)

    def test_the_reply_round_trips_and_is_labelled_truth(self):
        rep = P.decode(P.StereoCapture(request_id="r1", sim_step=7).encode())
        assert rep["type"] == "stereo_capture"
        assert rep["input_source"] == "sim_truth"
        assert rep["error"] == ""

    @pytest.mark.parametrize("bad", [
        dict(points=[]),
        dict(points="tip"),
        dict(points=[{"name": "p%d" % i, "xyz": [0, 0, 1]} for i in range(17)]),
        dict(points=[{"name": "a", "xyz": [0, 0]}]),
        dict(points=[{"name": "a", "xyz": [0, 0, float("nan")]}]),
        dict(points=[{"name": "a", "xyz": [0, 0, float("inf")]}]),
        dict(points=[{"name": "a", "xyz": [0, 0, True]}]),
        dict(points=[{"name": "", "xyz": [0, 0, 1]}]),
        dict(points=[{"name": "a", "xyz": [0, 0, 1]}, {"name": "a", "xyz": [0, 0, 1]}]),
        dict(points=[{"name": "x" * 65, "xyz": [0, 0, 1]}]),
        dict(own_bodies=[]),
        dict(own_bodies="r_wrist2hand"),
        dict(own_bodies=["a"] * 17),
        dict(window_m=-0.01),
        dict(window_m=0.0),
        dict(window_m=0.6),
        dict(window_m=float("nan")),
        dict(window_m=True),
        dict(window_m="6"),
        dict(window_px=6, window_m=None),
        dict(depth_tol_m=-0.1),
        dict(depth_tol_m=float("nan")),
        dict(depth_tol_m=5.0),
    ])
    def test_bad_requests_are_refused(self, bad):
        with pytest.raises(ValueError):
            P.validate_capture_stereo(_msg(**bad))

    def test_sixteen_points_are_allowed(self):
        P.validate_capture_stereo(_msg(points=[
            {"name": "p%d" % i, "xyz": [0, 0, 1]} for i in range(16)]))


# -- grading, on synthetic buffers -------------------------------------------

W, H, FOVY = 64, 48, 60.0
HAND, OTHER = 5, 9


def _camera():
    """A camera at the origin looking along world +X (MuJoCo: looks down -Z,
    +X right, +Y up; columns of the matrix are the camera axes in world)."""
    # camera x (right) = world -Y, camera y (up) = world +Z, camera z = -look = world -X
    mat = np.array([[0.0, 0.0, -1.0],
                    [-1.0, 0.0, 0.0],
                    [0.0, 1.0, 0.0]])
    return (0.0, 0.0, 0.0), mat


def _scene(depth_m=1.0):
    depth = np.full((H, W), 5.0, dtype=np.float32)
    seg = np.zeros((H, W), dtype=np.uint16)
    return depth, seg


class TestGrading:
    def test_project_centre_point(self):
        pos, mat = _camera()
        p = G.project_point((2.0, 0.0, 0.0), pos, mat, FOVY, W, H)
        assert p["u"] == pytest.approx(W / 2) and p["v"] == pytest.approx(H / 2)
        assert p["depth_m"] == pytest.approx(2.0) and p["in_frame"]

    def test_up_is_down_the_image_and_right_is_right(self):
        pos, mat = _camera()
        up = G.project_point((2.0, 0.0, 0.3), pos, mat, FOVY, W, H)
        right = G.project_point((2.0, -0.3, 0.0), pos, mat, FOVY, W, H)
        assert up["v"] < H / 2 and right["u"] > W / 2

    def test_the_focal_length_is_from_fovy_and_the_height(self):
        pos, mat = _camera()
        f = (H / 2) / math.tan(math.radians(FOVY) / 2)
        p = G.project_point((1.0, 0.0, 0.1), pos, mat, FOVY, W, H)
        assert p["v"] == pytest.approx(H / 2 - f * 0.1)

    # window 0.28 m at 2 m depth, f = 41.57 px -> a 6 px radius
    WIN = 0.28

    def test_the_window_is_metric_and_returns_its_pixel_radius(self):
        f = (H / 2) / math.tan(math.radians(FOVY) / 2)
        assert G.window_radius_px(0.28, 2.0, FOVY, H) == 6
        assert G.window_radius_px(0.015, 0.54, 98.1, 480) == 6    # ~6 px at OUT
        assert G.window_radius_px(1e-6, 2.0, FOVY, H) == 1        # never below 1
        # the same metres cover more pixels up close, and at a narrower fov
        assert G.window_radius_px(0.1, 1.0, FOVY, H) == math.ceil(f * 0.1 / 1.0 - 1e-9)
        assert (G.window_radius_px(0.015, 0.54, 61.1, 480)
                > G.window_radius_px(0.015, 0.54, 98.1, 480))

    def test_the_graded_point_says_which_window_it_used(self):
        pos, mat = _camera()
        depth, seg = _scene()
        g = G.grade_point(depth, seg, (2.0, 0.0, 0.0), pos, mat, FOVY, {HAND},
                          self.WIN, 0.04)
        assert g["window_px"] == 6

    def test_a_hand_pixel_sees_the_point_whatever_its_depth(self):
        pos, mat = _camera()
        depth, seg = _scene()
        depth[:, :], seg[:, :] = 1.0, OTHER                     # all nearer than the point
        depth[20:28, 28:36], seg[20:28, 28:36] = 1.5, HAND      # a hand pixel in front
        g = G.grade_point(depth, seg, (2.0, 0.0, 0.0), pos, mat, FOVY, {HAND},
                          self.WIN, 0.04, {HAND: "hand", OTHER: "box"})
        assert g["hidden"] is False and g["in_frame"] is True
        assert g["hand_pixels"] > 0 and g["clear_pixels"] == 0
        assert g["visible_pixels"] == g["hand_pixels"] + g["clear_pixels"]

    def test_the_hand_at_the_points_depth_is_seen(self):
        pos, mat = _camera()
        depth, seg = _scene()
        depth[20:28, 28:36], seg[20:28, 28:36] = 2.0, HAND
        g = G.grade_point(depth, seg, (2.0, 0.0, 0.0), pos, mat, FOVY, {HAND},
                          self.WIN, 0.04, {HAND: "hand"})
        assert g["hidden"] is False and g["seg_body"] == "hand"

    def test_background_behind_the_point_lets_it_be_seen(self):
        """The tip is a point in the open jaw: the line of sight passes beside
        the fingers to the board behind it."""
        pos, mat = _camera()
        depth, seg = _scene()                                    # 5 m of nothing
        g = G.grade_point(depth, seg, (2.0, 0.0, 0.0), pos, mat, FOVY, {HAND},
                          self.WIN, 0.04)
        assert g["hidden"] is False
        assert g["hand_pixels"] == 0 and g["clear_pixels"] > 0
        assert g["nearest_occluder"] is None

    def test_another_body_in_front_by_more_than_tol_hides_it_and_is_named(self):
        pos, mat = _camera()
        depth, seg = _scene()
        depth[16:32, 24:40], seg[16:32, 24:40] = 1.2, OTHER     # a box, well in front
        g = G.grade_point(depth, seg, (2.0, 0.0, 0.0), pos, mat, FOVY, {HAND},
                          self.WIN, 0.04, {HAND: "hand", OTHER: "box"})
        assert g["hidden"] is True and g["visible_pixels"] == 0
        assert g["hand_pixels"] == 0 and g["clear_pixels"] == 0
        assert g["nearest_occluder"] == "box" and g["seg_body"] == "box"

    def test_a_surface_in_front_by_less_than_tol_still_lets_it_be_seen(self):
        pos, mat = _camera()
        depth, seg = _scene()
        depth[16:32, 24:40], seg[16:32, 24:40] = 1.97, OTHER     # 3 cm in front < 4 cm
        g = G.grade_point(depth, seg, (2.0, 0.0, 0.0), pos, mat, FOVY, {HAND},
                          self.WIN, 0.04, {HAND: "hand", OTHER: "box"})
        assert g["hidden"] is False and g["clear_pixels"] > 0
        depth[16:32, 24:40] = 1.95                               # 5 cm in front > 4 cm
        g = G.grade_point(depth, seg, (2.0, 0.0, 0.0), pos, mat, FOVY, {HAND},
                          self.WIN, 0.04)
        assert g["hidden"] is True

    def test_one_clear_pixel_in_the_window_is_enough(self):
        pos, mat = _camera()
        depth, seg = _scene()
        depth[:, :], seg[:, :] = 1.0, OTHER
        depth[24, 33] = 4.0                                      # a gap, 1 px
        g = G.grade_point(depth, seg, (2.0, 0.0, 0.0), pos, mat, FOVY, {HAND},
                          self.WIN, 0.04)
        assert g["hidden"] is False and g["clear_pixels"] == 1

    def test_the_most_common_occluder_is_named(self):
        pos, mat = _camera()
        depth, seg = _scene()
        depth[:, :], seg[:, :] = 1.0, OTHER
        depth[24:26, 30:33], seg[24:26, 30:33] = 1.0, 7          # a few pixels of another
        g = G.grade_point(depth, seg, (2.0, 0.0, 0.0), pos, mat, FOVY, {HAND},
                          self.WIN, 0.04, {OTHER: "box", 7: "pole"})
        assert g["hidden"] is True and g["nearest_occluder"] == "box"

    def test_only_pixels_inside_the_window_count(self):
        pos, mat = _camera()
        depth, seg = _scene()
        depth[:, :], seg[:, :] = 1.0, OTHER
        depth[0:3, 0:3], seg[0:3, 0:3] = 2.0, HAND               # far from (32, 24)
        g = G.grade_point(depth, seg, (2.0, 0.0, 0.0), pos, mat, FOVY, {HAND},
                          self.WIN, 0.04)
        assert g["hidden"] is True
        g = G.grade_point(depth, seg, (2.0, 0.0, 0.0), pos, mat, FOVY, {HAND},
                          2.5, 0.04)
        assert g["hidden"] is False

    def test_the_same_metric_window_reaches_further_in_pixels_when_closer(self):
        pos, mat = _camera()
        depth, seg = _scene()
        depth[:, :], seg[:, :] = 0.5, OTHER
        depth[24:26, 40:42], seg[24:26, 40:42] = 1.0, HAND       # 8 px to the right
        near = G.grade_point(depth, seg, (1.0, 0.0, 0.0), pos, mat, FOVY, {HAND},
                             0.28, 0.04)                         # r = 12 px at 1 m
        far = G.grade_point(depth, seg, (2.0, 0.0, 0.0), pos, mat, FOVY, {HAND},
                            0.28, 0.04)                          # r = 6 px at 2 m
        assert near["window_px"] == 12 and far["window_px"] == 6
        assert near["hidden"] is False and far["hidden"] is True

    def test_out_of_frame_is_not_graded(self):
        pos, mat = _camera()
        depth, seg = _scene()
        g = G.grade_point(depth, seg, (2.0, -5.0, 0.0), pos, mat, FOVY, {HAND}, 0.28, 0.04)
        assert g["in_frame"] is False and g["hidden"] is None
        assert g["reason"] == G.REASON_OUT_OF_FRAME and g["u"] is not None

    def test_behind_the_camera_is_not_graded(self):
        pos, mat = _camera()
        depth, seg = _scene()
        g = G.grade_point(depth, seg, (-2.0, 0.0, 0.0), pos, mat, FOVY, {HAND}, 0.28, 0.04)
        assert g["in_frame"] is False and g["hidden"] is None
        assert g["u"] is None and g["reason"] == G.REASON_BEHIND_CAMERA

    def test_a_point_at_the_image_edge_clips_its_window(self):
        pos, mat = _camera()
        depth, seg = _scene()
        depth[:, :], seg[:, :] = 2.0, HAND
        # just inside the right-hand edge
        g = G.grade_point(depth, seg, (2.0, -2.0 * 0.0 - 1.14, 0.0), pos, mat, FOVY,
                          {HAND}, 0.28, 0.04)
        assert g["in_frame"] is True and g["hidden"] is False

    def test_grade_points_carries_the_names(self):
        pos, mat = _camera()
        depth, seg = _scene()
        out = G.grade_points(depth, seg, [{"name": "tip", "xyz": [2, 0, 0]},
                                          {"name": "wrist", "xyz": [2, 0, 0.1]}],
                             pos, mat, FOVY, {HAND}, 0.28, 0.04)
        assert [o["name"] for o in out] == ["tip", "wrist"]

    def test_ungraded_points_keep_the_projection_and_say_why(self):
        pos, mat = _camera()
        out = G.ungraded_points([{"name": "tip", "xyz": [2, 0, 0]}], pos, mat,
                                FOVY, W, H, "lens distortion is active")
        assert out[0]["hidden"] is None and out[0]["in_frame"] is True
        assert out[0]["reason"] == "lens distortion is active"

    def test_subtree_body_ids(self):
        # 0 world; 1 under 0; 2 under 1; 3 under 1; 4 under 0
        parents = [0, 0, 1, 1, 0]
        names = {"a": 1, "b": 4}
        assert G.subtree_body_ids(["a"], names, parents) == {1, 2, 3}
        assert G.subtree_body_ids(["a", "b"], names, parents) == {1, 2, 3, 4}
        with pytest.raises(KeyError):
            G.subtree_body_ids(["nope"], names, parents)


# -- the server, in process ---------------------------------------------------

@pytest.fixture(scope="module")
def world():
    mujoco = pytest.importorskip("mujoco", reason="native MuJoCo not available")
    pytest.importorskip("websockets")
    from server import ReachyMujocoServer
    srv = ReachyMujocoServer(
        os.path.join(_ROOT, "native_mujoco", "model", "reachy_1_2.xml"),
        "127.0.0.1", 0)
    return mujoco, srv


def _pose(mujoco, srv, pose, neck):
    from reachy_ai.motion import kinematics as K
    m, data = srv._model, srv._sim.data
    mujoco.mj_resetData(m, data)
    data.qpos[:] = m.key("home").qpos
    for name in K.R_ARM_JOINTS + ["r_gripper"]:
        jid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, name)
        data.qpos[m.jnt_qposadr[jid]] = math.radians(pose[name])
    for name, deg in zip(("neck_pitch", "neck_yaw"), neck):
        jid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, name)
        data.qpos[m.jnt_qposadr[jid]] = math.radians(deg)
    mujoco.mj_forward(m, data)


def _capture(world, loop, pose_name, zoom):
    """Aim the head at the pose's tip with `HF.aim_for_tip`, ask the server for
    a capture with the default own bodies, window and tolerance, and serve it
    from one data copy.  Returns the decoded reply."""
    mujoco, srv = world
    from reachy_ai.motion import head_follow as HF
    from reachy_ai.motion import rig_routes as R
    from reachy_ai.tasks import recovery_defaults as D
    from renderer import StereoRenderer
    from zoom import ZoomLevel
    pose = getattr(R, pose_name)
    tip = HF.tip_world_from_pose(pose)
    p, y, _ = HF.aim_for_tip(tip)
    _pose(mujoco, srv, pose, (p, y))
    srv._loop = loop
    conn = _Conn(srv, 7)
    srv._pending_zoom = ZoomLevel(zoom)
    why = srv._submit_capture(7, _msg(
        points=[{"name": "tip", "xyz": list(tip)}],
        own_bodies=list(HF.DEFAULT_OWN_BODIES),
        window_m=D.CONFIRM_WINDOW_M, depth_tol_m=D.CONFIRM_DEPTH_TOL_M))
    assert why == ""
    renderer = StereoRenderer(srv._model, 640, 480)
    try:
        srv._serve_captures(renderer, srv._sim.copy_data())
    finally:
        renderer.close()
    return json.loads(_wait_reply(loop, conn.q).encode())


class _Conn:
    """One fake connection: a capture queue on the server's loop."""

    def __init__(self, srv, conn_id):
        self.q = asyncio.Queue(maxsize=8)
        srv._capture_qs[conn_id] = self.q


@pytest.fixture
def loop_thread():
    import threading
    loop = asyncio.new_event_loop()
    t = threading.Thread(target=loop.run_forever, daemon=True)
    t.start()
    yield loop
    loop.call_soon_threadsafe(loop.stop)
    t.join(timeout=2.0)
    loop.close()


def _wait_reply(loop, q, timeout=3.0):
    fut = asyncio.run_coroutine_threadsafe(asyncio.wait_for(q.get(), timeout), loop)
    return fut.result(timeout + 1.0)


class TestServerCapture:
    def test_hello_advertises_it(self, world):
        _, srv = world
        assert srv._hello_capabilities()["stereo_capture"] is True

    def test_a_capture_renders_both_eyes_from_one_copy_and_grades_the_hand(
            self, world, loop_thread):
        """The right hand at the wave's first apex, head aimed at its tip: the
        tip is graded visible in both eyes with the default window and
        tolerance, on one sim step, and the reply carries no depth or
        segmentation buffer."""
        reply = _capture(world, loop_thread, "WAVE_A", "inter")
        assert reply["type"] == "stereo_capture" and reply["error"] == ""
        assert reply["input_source"] == "sim_truth"
        assert reply["sim_step"] == world[1]._sim.step
        assert reply["distortion"] is False and reply["zoom_level"] == "inter"
        assert reply["sites_in_grading"] is False
        assert set(reply["cameras"]) == {"left_camera", "right_camera"}
        for cam in reply["cameras"].values():
            assert cam["jpeg_b64"] and (cam["width"], cam["height"]) == (640, 480)
            (pt,) = cam["points"]
            assert pt["in_frame"] is True and pt["hidden"] is False
            assert pt["visible_pixels"] > 0 and pt["window_px"] >= 1
            assert "depth_b64" not in cam and "seg_b64" not in cam
        assert world[1]._capture_pending == {}

    @pytest.mark.parametrize("zoom", ["inter", "out"])
    @pytest.mark.parametrize("pose", ["REST", "PRESENT", "WAVE_A", "WAVE_B",
                                      "REST_OUT"])
    def test_the_tip_is_graded_visible_in_both_eyes_at_both_zooms(
            self, world, loop_thread, pose, zoom):
        """With the head aimed at the tip by `HF.aim_for_tip` and the DEFAULT
        window and tolerance, the hand is graded visible in both eyes at every
        pose the confirmations are taken at, at INTER and at OUT."""
        reply = _capture(world, loop_thread, pose, zoom)
        assert reply["error"] == "" and reply["zoom_level"] == zoom
        for name, cam in reply["cameras"].items():
            (pt,) = cam["points"]
            assert pt["in_frame"] is True, (pose, zoom, name, pt)
            assert pt["hidden"] is False, (pose, zoom, name, pt)
            assert pt["visible_pixels"] > 0

    def test_the_metric_window_is_fewer_pixels_at_out_than_at_inter(
            self, world, loop_thread):
        inter = _capture(world, loop_thread, "WAVE_A", "inter")
        out = _capture(world, loop_thread, "WAVE_A", "out")
        for cam in ("left_camera", "right_camera"):
            assert (out["cameras"][cam]["points"][0]["window_px"]
                    < inter["cameras"][cam]["points"][0]["window_px"])

    def test_the_periodic_frames_still_carry_no_depth_or_segmentation(self, world):
        mujoco, srv = world
        from renderer import StereoRenderer
        renderer = StereoRenderer(srv._model, 640, 480)
        try:
            frames = renderer.render_stereo(srv._sim.copy_data())
            assert all(f.depth_b64 == "" and f.seg_b64 == "" for f in frames.values())
            renderer.render_capture(srv._sim.copy_data())
            frames = renderer.render_stereo(srv._sim.copy_data())
            assert all(f.depth_b64 == "" and f.seg_b64 == "" for f in frames.values())
        finally:
            renderer.close()

    def test_the_reply_goes_to_the_requester_only(self, world, loop_thread):
        _, srv = world
        srv._loop = loop_thread
        mine, other = _Conn(srv, 11), _Conn(srv, 12)
        fut = asyncio.run_coroutine_threadsafe(
            srv._deliver_capture(11, P.StereoCapture(request_id="x")), loop_thread)
        fut.result(2.0)
        assert mine.q.qsize() == 1 and other.q.qsize() == 0
        # a gone connection's reply is dropped, not misrouted
        asyncio.run_coroutine_threadsafe(
            srv._deliver_capture(99, P.StereoCapture(request_id="y")),
            loop_thread).result(2.0)
        assert other.q.qsize() == 0

    def test_unknown_body_and_bad_input_are_error_replies(self, world):
        _, srv = world
        assert "unknown body name 'nope'" in srv._submit_capture(
            21, _msg(own_bodies=["nope"]))
        assert "finite" in srv._submit_capture(
            21, _msg(points=[{"name": "a", "xyz": [0, 0, float("nan")]}]))
        assert srv._capture_pending.get(21, 0) == 0

    def test_a_connection_may_have_two_pending_and_no_more(self, world):
        _, srv = world
        # drain whatever earlier tests left
        while not srv._capture_requests.empty():
            srv._capture_requests.get_nowait()
        srv._capture_pending.pop(31, None)
        assert srv._submit_capture(31, _msg()) == ""
        assert srv._submit_capture(31, _msg()) == ""
        why = srv._submit_capture(31, _msg())
        assert "too many captures pending" in why
        assert srv._capture_requests.qsize() == 2          # not queued
        # another connection is unaffected
        assert srv._submit_capture(32, _msg()) == ""
        while not srv._capture_requests.empty():
            srv._capture_requests.get_nowait()
        srv._capture_pending.clear()

    def test_the_request_queue_is_bounded(self, world):
        _, srv = world
        while not srv._capture_requests.empty():
            srv._capture_requests.get_nowait()
        srv._capture_pending.clear()
        ok = 0
        for conn in range(100, 130):
            if srv._submit_capture(conn, _msg()) == "":
                ok += 1
        assert ok == srv._capture_requests.maxsize
        while not srv._capture_requests.empty():
            srv._capture_requests.get_nowait()
        srv._capture_pending.clear()


# -- segmentation labels by object type; sites; an occluder ---------------------

def _model_path():
    return os.path.join(_ROOT, "native_mujoco", "model", "reachy_1_2.xml")


class TestSegLabels:
    def test_each_pixel_is_mapped_by_its_object_type(self):
        mujoco = pytest.importorskip("mujoco", reason="native MuJoCo not available")
        from renderer import _encode_seg, _seg_body_ids, decode_seg
        m = mujoco.MjModel.from_xml_path(_model_path())
        site = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, "r_tip")
        geom = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "r_thumb_body")
        thumb = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "r_gripper_thumb")
        assert m.site_bodyid[site] == thumb and m.geom_bodyid[geom] == thumb
        # the old (geom-only) mapping would have labelled the site pixels with
        # geom_bodyid[site], whichever body owns the geom of that number
        assert m.geom_bodyid[site] != thumb
        raw = np.zeros((2, 4, 2), dtype=np.int32)
        raw[0, 0] = (geom, int(mujoco.mjtObj.mjOBJ_GEOM))
        raw[0, 1] = (site, int(mujoco.mjtObj.mjOBJ_SITE))
        raw[0, 2] = (-1, 0)                                  # background
        raw[0, 3] = (3, int(mujoco.mjtObj.mjOBJ_BODY))       # some other object type
        raw[1, 0] = (site + 10000, int(mujoco.mjtObj.mjOBJ_SITE))   # out of range
        out = _seg_body_ids(raw, m)
        assert out.dtype == np.uint16
        assert (out[0, 0], out[0, 1], out[0, 2], out[0, 3]) == (thumb, thumb, 0, 0)
        assert out[1, 0] == 0
        enc = decode_seg(_encode_seg(raw, m), 2, 4)
        np.testing.assert_array_equal(enc, out)

    def test_the_model_free_path_is_unchanged(self):
        pytest.importorskip("mujoco", reason="native MuJoCo not available")
        from renderer import _seg_body_ids
        raw = np.zeros((2, 2, 2), dtype=np.int32)
        raw[0, 0, 0], raw[0, 1, 0] = 5, -1
        out = _seg_body_ids(raw)
        assert out[0, 0] == 5 and out[0, 1] == 0


def _aimed_data(mujoco, model, pose):
    from reachy_ai.motion import head_follow as HF
    d = mujoco.MjData(model)
    mujoco.mj_resetData(model, d)
    d.qpos[:] = model.key("home").qpos
    tip = HF.tip_world_from_pose(pose)
    p, y, _ = HF.aim_for_tip(tip)
    for name in HF.K.R_ARM_JOINTS + ["r_gripper"]:
        jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
        d.qpos[model.jnt_qposadr[jid]] = math.radians(pose[name])
    for name, deg in (("neck_pitch", p), ("neck_yaw", y)):
        jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
        d.qpos[model.jnt_qposadr[jid]] = math.radians(deg)
    mujoco.mj_forward(model, d)
    return d, tip


def _model_with_visible_tip(mujoco):
    """The robot model with `r_tip` put back in the default site group.  Since
    #243 the shipped model hides it; the site-label tests need a drawn site."""
    spec = mujoco.MjSpec.from_file(_model_path())
    spec.site("r_tip").group = 0
    return spec.compile()


class TestSitesAndOcclusion:
    def test_a_visible_sites_pixels_map_to_its_body_in_the_periodic_channel(self):
        """With `r_tip` drawn (it is hidden in the shipped model since #243) and
        the periodic segmentation on, its pixels carry the body that owns the site."""
        mujoco = pytest.importorskip("mujoco", reason="native MuJoCo not available")
        from reachy_ai.motion import rig_routes as R
        from renderer import StereoRenderer, decode_seg
        m = _model_with_visible_tip(mujoco)
        d, tip = _aimed_data(mujoco, m, R.WAVE_A)
        thumb = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "r_gripper_thumb")
        r = StereoRenderer(m, 640, 480, enable_seg=True)
        try:
            frame = r.render_stereo(d)["left_camera"]
            cap = r.render_capture(d)["left_camera"]
        finally:
            r.close()
        seg = decode_seg(frame.seg_b64, 480, 640)
        pr = G.project_point(tip, cap.cam_pos, cap.cam_mat, cap.fovy_deg, 640, 480)
        assert int(seg[int(pr["v"]), int(pr["u"])]) == thumb      # the site, labelled right
        # the CAPTURE's own segmentation was rendered with sites off: the
        # sphere is not in it, so the tip pixel is whatever is physically there
        assert cap.seg is not None and cap.depth is not None

    def test_the_capture_ignores_a_drawn_site_but_the_jpeg_keeps_it(self):
        mujoco = pytest.importorskip("mujoco", reason="native MuJoCo not available")
        from reachy_ai.motion import rig_routes as R
        from renderer import StereoRenderer
        m = _model_with_visible_tip(mujoco)
        d, tip = _aimed_data(mujoco, m, R.WAVE_A)
        site = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, "r_tip")
        r = StereoRenderer(m, 640, 480)
        try:
            cap = r.render_capture(d)["left_camera"]
            plain = r.render_stereo(d)["left_camera"]
        finally:
            r.close()
        assert cap.jpeg_bytes == plain.jpeg_bytes            # RGB as the periodic frames
        # The sphere is in a depth render made WITH sites and gone from the
        # capture's: pixels around the tip that show it (depth < 5 m) show the
        # background behind the open jaw in the capture (far clip, tens of m).
        from renderer import StereoRenderer as _SR, decode_depth
        r2 = _SR(m, 640, 480, enable_depth=True)
        try:
            with_sites = decode_depth(r2.render_stereo(d)["left_camera"].depth_b64,
                                      480, 640)
        finally:
            r2.close()
        pr = G.project_point(tip, cap.cam_pos, cap.cam_mat, cap.fovy_deg, 640, 480)
        ix, iy = int(pr["u"]), int(pr["v"])
        win = (slice(iy - 15, iy + 16), slice(ix - 15, ix + 16))
        gone = (with_sites[win] < 5.0) & (cap.depth[win] > 50.0)
        assert int(np.count_nonzero(gone)) > 20
        assert site >= 0

    def test_a_box_between_the_eye_and_the_tip_hides_it_and_is_the_occluder(self):
        """A box geom added with MjSpec at the midpoint between the left eye and
        the tip: the tip grades hidden in the left eye, with the box as its
        nearest occluder (the model has no free object to move)."""
        mujoco = pytest.importorskip("mujoco", reason="native MuJoCo not available")
        if not hasattr(mujoco, "MjSpec"):
            pytest.skip("this MuJoCo has no MjSpec")
        from reachy_ai.motion import head_follow as HF
        from reachy_ai.motion import rig_routes as R
        from renderer import StereoRenderer
        base = mujoco.MjModel.from_xml_path(_model_path())
        d0, tip = _aimed_data(mujoco, base, R.WAVE_A)
        cid = mujoco.mj_name2id(base, mujoco.mjtObj.mjOBJ_CAMERA, "left_camera")
        eye = np.array(d0.cam_xpos[cid])
        mid = (eye + np.array(tip)) / 2.0
        spec = mujoco.MjSpec.from_file(_model_path())
        body = spec.worldbody.add_body()
        body.name = "occluder_box"
        body.pos = [float(v) for v in mid]
        geom = body.add_geom()
        geom.type = mujoco.mjtGeom.mjGEOM_BOX
        geom.size = [0.08, 0.08, 0.08]
        model = spec.compile()
        d, tip = _aimed_data(mujoco, model, R.WAVE_A)
        names = {i: mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, i)
                 for i in range(model.nbody)}
        by_name = {n: i for i, n in names.items() if n}
        own = G.subtree_body_ids(HF.DEFAULT_OWN_BODIES, by_name, model.body_parentid)
        r = StereoRenderer(model, 640, 480)
        try:
            cap = r.render_capture(d)["left_camera"]
        finally:
            r.close()
        (g,) = G.grade_points(cap.depth, cap.seg, [{"name": "tip", "xyz": list(tip)}],
                              cap.cam_pos, cap.cam_mat, cap.fovy_deg, own,
                              0.015, 0.04, names)
        assert g["in_frame"] is True and g["hidden"] is True, g
        assert g["nearest_occluder"] == "occluder_box"
        assert g["visible_pixels"] == 0
