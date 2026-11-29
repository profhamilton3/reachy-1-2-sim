"""Issue #79: the process that actually moves the arm.

Nothing here moves a robot.  `run_ability` is called directly, with a fake SDK
and the route runners stubbed, because that is where the arm logic now lives —
these are the tests that used to drive it through `SimulatorExecutor.execute`
and could not follow it across a process boundary.  The supervision half (the
deadline, a child that dies, forwarding phases) is in
`test_panel_executor.py`, against the real child.
"""

import json
import os
import subprocess
import sys

import pytest

_HERE = os.path.dirname(__file__)
sys.path.insert(0, os.path.join(_HERE, "../../web"))
sys.path.insert(0, os.path.join(_HERE, "../../src"))

import motion_worker as W  # noqa: E402


@pytest.fixture(autouse=True)
def _stub_arms_take_the_offline_mover(monkeypatch):
    """`primitives._stream` uses reachy_sdk's `goto` when reachy_sdk is importable
    and falls back to `smooth_move` for stub arms only when it is not.  On the
    host it is not installed; in the container it is, and its `goto` refuses
    these stub joints ("goal_positions keys should be Joint!", #224).  Hiding
    the trajectory module gives both environments the stub-arm path."""
    monkeypatch.setitem(sys.modules, "reachy_sdk.trajectory", None)


class _FakeJoint:
    present_position = 0.0
    goal_position = 0.0
    compliant = False


class _FakeArm:
    """Enough of an arm that the liveness probe reads something real."""

    def __init__(self):
        for name in ("r_shoulder_pitch", "r_shoulder_roll", "r_arm_yaw",
                     "r_elbow_pitch", "r_forearm_yaw", "r_wrist_pitch",
                     "r_wrist_roll", "r_gripper"):
            setattr(self, name, _FakeJoint())


class _FakeRobot:
    def __init__(self, host=None, sdk_port=None):
        self.r_arm = _FakeArm()

    def turn_on(self, _part):
        pass

    def _stop(self):
        pass


@pytest.fixture(autouse=True)
def _no_settle(monkeypatch):
    """The connect settle is real time on a real SDK and dead time here."""
    monkeypatch.setattr(W, "CONNECT_SETTLE_S", 0.0)


def _conn(sdk_class=_FakeRobot):
    return W.Connection("localhost", 50051, sdk_class=sdk_class)


def _job(**kw):
    base = dict(kind="ability", task_type="stow_arm", route="LOWER_TO_REST",
                expected_start_posture="present", scene="TestScene")
    base.update(kw)
    return base


@pytest.fixture
def validated(monkeypatch):
    """Pretend the route passed validation in this scene, so the tests below
    reach the motion logic instead of the (correct) refusal."""
    from reachy_ai.motion import rig_routes as R
    monkeypatch.setattr(R, "check_route", lambda route, scene: (True, ""))


# -- the connection -------------------------------------------------------

def test_the_sdk_connection_is_made_once_and_reused():
    """`ReachySDK.__init__` opens a gRPC channel and starts sync threads, and
    connecting costs the better part of a second.  Keeping it is safe in this
    process in a way it was not in the server's: when it goes wrong the whole
    child is replaced."""
    made = {"n": 0}

    class Counting(_FakeRobot):
        def __init__(self, host=None, sdk_port=None):
            made["n"] += 1
            super().__init__(host, sdk_port)

    conn = _conn(Counting)
    for _ in range(4):
        conn.robot()
    assert made["n"] == 1


def test_a_stale_connection_is_replaced_rather_than_used():
    conn = _conn()
    first = conn.robot()

    class Dead:
        @property
        def r_arm(self):
            raise RuntimeError("channel closed")

        def _stop(self):
            pass

    conn._robot = Dead()
    second = conn.robot()
    assert second is not first
    assert not isinstance(second, Dead)


def test_an_arm_without_that_joint_is_not_taken_for_a_dead_channel():
    """A joint that is simply absent is not evidence of anything, and the
    first version of this probe reconnected on every single call."""
    class Bare(_FakeRobot):
        def __init__(self, host=None, sdk_port=None):
            self.r_arm = object()

    conn = _conn(Bare)
    assert conn.robot() is conn.robot()


# -- flying an ability ----------------------------------------------------

def test_an_arm_at_no_named_posture_reports_recovery_rather_than_guessing(
        monkeypatch, validated):
    """The nearest waypoint is the useful fact; flying to it is the one
    segment nobody measured."""
    from reachy_ai.motion import rig_routes as R
    from reachy_ai.tasks import rig_motion as M
    monkeypatch.setattr(M, "present_pose", lambda _arm: dict(R.REST_OUT))

    out = W.run_ability(_job(), _conn())
    assert out["status"] == "failed"
    assert out["evidence"]["recovery_needed"] is True
    assert "REST_OUT" in out["detail"]
    assert "will not guess" in out["detail"]


def test_the_arm_is_taken_to_the_start_rather_than_refused(monkeypatch, validated):
    """Getting there is part of doing it.

    An arm stored at REST cannot wave from where it is, and that is a fact
    about the rig rather than something the operator should have to know and
    type.
    """
    from reachy_ai.motion import rig_routes as R
    from reachy_ai.tasks import rig_motion as M
    monkeypatch.setattr(M, "present_pose", lambda _arm: dict(R.REST))
    went = []
    monkeypatch.setattr(M, "travel",
                        lambda arm, to, **kw: went.append(to) or [f"to {to}"])
    monkeypatch.setattr(M, "wave", lambda arm, **kw: 3)

    out = W.run_ability(_job(task_type="wave", route="WAVE"), _conn())
    assert went == ["present"]                    # the approach, then the wave
    assert out["status"] == "moved"
    assert out["flown"] == ["to present", "wave x3"]


def test_an_unbridgeable_posture_says_so_rather_than_inventing_a_path(
        monkeypatch, validated):
    from reachy_ai.motion import rig_routes as R
    from reachy_ai.tasks import rig_motion as M
    monkeypatch.setattr(M, "present_pose", lambda _arm: dict(R.PRESENT))

    out = W.run_ability(_job(expected_start_posture="nowhere"), _conn())
    assert out["status"] == "failed"
    assert "no measured way" in out["detail"]
    assert "invent" in out["detail"]


def test_an_approach_leg_unvalidated_in_this_scene_names_the_leg(monkeypatch):
    """The approach is checked route by route, in the scene the panel is
    showing — a leg that was never flown here blocks the ability that needs
    it, and says which leg."""
    from reachy_ai.motion import rig_routes as R
    from reachy_ai.tasks import rig_motion as M
    monkeypatch.setattr(M, "present_pose", lambda _arm: dict(R.REST))
    monkeypatch.setattr(R, "check_route",
                        lambda route, scene: (False, "it has never been flown"))

    out = W.run_ability(_job(task_type="wave", route="WAVE"), _conn())
    assert out["status"] == "failed"
    assert "never been flown" in out["detail"]
    assert out["evidence"]["blocked_on"]


def test_arriving_reports_the_waypoints_and_the_posture(monkeypatch, validated):
    from reachy_ai.motion import rig_routes as R
    from reachy_ai.tasks import rig_motion as M
    monkeypatch.setattr(M, "present_pose", lambda _arm: dict(R.PRESENT))
    monkeypatch.setattr(M, "travel",
                        lambda arm, to, **kw: [w.name for w in R.LOWER_TO_REST])

    out = W.run_ability(_job(), _conn())
    assert out["status"] == "moved"
    assert out["final_posture"] == "present"      # present_pose is stubbed
    assert out["flown"] == [w.name for w in R.LOWER_TO_REST]


def test_a_route_stopped_part_way_reports_where_it_stopped(monkeypatch, validated):
    """It reports the posture and lets the panel judge it — the arm being
    a waypoint short of REST is not something to correct from here."""
    from reachy_ai.motion import rig_routes as R
    from reachy_ai.tasks import rig_motion as M
    poses = {"at": dict(R.PRESENT)}
    monkeypatch.setattr(M, "present_pose", lambda _arm: poses["at"])

    def half(arm, to, **kw):
        poses["at"] = dict(R.REST_OUT)            # stopped part way
        return [w.name for w in R.LOWER_TO_REST][:2]

    monkeypatch.setattr(M, "travel", half)

    out = W.run_ability(_job(), _conn())
    assert out["status"] == "moved"
    assert out["final_posture"] is None


def test_the_cancel_check_reaches_the_route_runner(monkeypatch, validated):
    """A Stop has to be visible between waypoints, which is the only place a
    route can be left."""
    from reachy_ai.motion import rig_routes as R
    from reachy_ai.tasks import rig_motion as M
    monkeypatch.setattr(M, "present_pose", lambda _arm: dict(R.PRESENT))
    seen = {}

    def capture(arm, to, **kw):
        seen["abort"] = kw.get("should_abort")
        return []

    monkeypatch.setattr(M, "travel", capture)

    W.run_ability(_job(), _conn(), should_abort=lambda: True)
    assert seen["abort"] is not None
    assert seen["abort"]() is True


def test_a_route_that_stops_part_way_is_reported_not_corrected(
        monkeypatch, validated):
    from reachy_ai.motion import rig_routes as R
    from reachy_ai.tasks import rig_motion as M
    monkeypatch.setattr(M, "present_pose", lambda _arm: dict(R.PRESENT))

    def stops(arm, to, **kw):
        raise M.RouteError("REST_OUT did not track")

    monkeypatch.setattr(M, "travel", stops)

    out = W.run_ability(_job(), _conn())
    assert out["status"] == "failed"
    assert out["evidence"]["stopped_mid_route"] is True
    assert "REST_OUT" in out["detail"]


def test_motors_that_never_come_on_refuse_the_move(monkeypatch, validated):
    """The arm is parked with the motors off; asking for 40 degrees of
    shoulder before the controller has taken hold moved nothing at all."""
    from reachy_ai.motion import rig_routes as R
    from reachy_ai.tasks import rig_motion as M
    monkeypatch.setattr(M, "present_pose", lambda _arm: dict(R.PRESENT))
    monkeypatch.setattr(W, "wait_for_motors", lambda arm, **kw: False)

    out = W.run_ability(_job(), _conn())
    assert out["status"] == "failed"
    assert out["evidence"]["motors_off"] is True


# -- the gate and the job table -------------------------------------------

def test_a_failed_safety_gate_refuses_here_too(monkeypatch):
    """The parent checks it as well, and that is not a redundancy worth
    removing: this is the process that commands the joints."""
    from reachy_ai.motion import safety
    monkeypatch.setattr(safety, "gate_check", lambda *a, **kw: False)

    out = W.run_job(_job(), _conn())
    assert out["status"] == "failed"
    assert "safety gate" in out["detail"]


def test_an_unknown_job_is_named_rather_than_crashed(monkeypatch):
    from reachy_ai.motion import safety
    monkeypatch.setattr(safety, "gate_check", lambda *a, **kw: True)

    out = W.run_job({"kind": "juggle"}, _conn())
    assert out["status"] == "failed"
    assert "juggle" in out["detail"]


def test_an_unwired_ability_is_named_rather_than_crashed(monkeypatch, validated):
    """An ability the registry knows and this process has no runner for.  It
    used to be `point_object`, which is now wired; the case it covers is the
    gap between the two halves, so it needs a name that is still in it."""
    from reachy_ai.motion import rig_routes as R
    from reachy_ai.tasks import rig_motion as M
    monkeypatch.setattr(M, "present_pose", lambda _arm: dict(R.PRESENT))

    out = W.run_ability(_job(task_type="shake_hands"), _conn())
    assert out["status"] == "failed"
    assert "shake_hands" in out["detail"]


def test_a_raising_job_becomes_a_result_rather_than_a_traceback(monkeypatch):
    """The child must answer every job exactly once.  A job that raises and
    says nothing would leave the panel waiting out the whole deadline for an
    answer it already has."""
    from reachy_ai.motion import safety
    monkeypatch.setattr(safety, "gate_check", lambda *a, **kw: True)
    monkeypatch.setitem(W.JOBS, "boom",
                        lambda *a, **kw: (_ for _ in ()).throw(RuntimeError("no")))

    out = W.run_job({"kind": "boom"}, _conn())
    assert out["status"] == "failed"
    assert "RuntimeError" in out["detail"]


# -- the protocol ---------------------------------------------------------

def test_the_child_answers_a_job_and_exits_when_its_parent_goes():
    """End to end over the real pipes, with the SDK never reached: a job the
    gate refuses still gets exactly one result line, and closing stdin ends
    the process rather than leaving it behind."""
    env = dict(os.environ, REACHY_SIM_BACKEND="physical",
               REACHY_ENABLE_MOTION="false",
               PYTHONPATH=os.pathsep.join([
                   os.path.join(_HERE, "../../src"),
                   os.path.join(_HERE, "../../web")]))
    proc = subprocess.Popen(
        [sys.executable, "-u", os.path.join(_HERE, "../../web/motion_worker.py")],
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        text=True, env=env)
    proc.stdin.write(json.dumps({"job": _job()}) + "\n")
    proc.stdin.flush()
    line = proc.stdout.readline()
    proc.stdin.close()
    assert proc.wait(timeout=10) == 0
    assert json.loads(line)["result"]["status"] == "failed"


# -- pointing --------------------------------------------------------------

def test_the_hover_is_derived_from_what_is_on_the_board():
    """The notebook's rule, with "manipulable" read as "actually on the
    board": an empty board answers with the floor because there is nothing to
    clear, and every occupied case is that plus what is standing there."""
    from reachy_ai.scene.awareness import SceneModel
    from reachy_ai.tasks import rig_motion as M

    scene = os.path.join(_HERE, "../../scenes/FWDCenterLabSivaPool.yaml")
    empty = SceneModel.from_yaml(scene)
    assert M.hover_height(empty) == pytest.approx(0.12)

    # Heights are the scene's own geometry, not guesses: a 12.2 cm can wants
    # 18.2 cm, a 5 cm block is under the floor and gets 12.
    for oid, want in (("foam_block", 0.12), ("pool_cyl_1", 0.1311),   # 71.1 mm (#201)
                      ("blue_cylinder", 0.16), ("soda_can", 0.182)):
        board = SceneModel.from_yaml(scene)
        cx, cy, cz = board.cell_center("cell_r2c2")
        obj = board.get(oid)
        board.update_poses({oid: (cx, cy, cz + (obj.top_z - obj.center[2]))})
        assert M.hover_height(board) == pytest.approx(want), oid


def test_an_object_in_the_pool_does_not_raise_the_hover():
    """Ten objects exist in this scene and six of them are parked on the floor
    at y = +-0.75.  They say nothing about how high the arm must fly over the
    grid, and counting them would lift every hover for no reason."""
    from reachy_ai.scene.awareness import SceneModel
    from reachy_ai.tasks import rig_motion as M

    scene = SceneModel.from_yaml(
        os.path.join(_HERE, "../../scenes/FWDCenterLabSivaPool.yaml"))
    assert scene.get("soda_can").top_z < scene.table_surface_z   # in the pool
    assert M.hover_height(scene) == pytest.approx(0.12)


def test_the_point_runner_resolves_its_own_names(monkeypatch, validated,
                                                 tmp_path):
    """It is a module-level helper, and `M`, `R` and `P` are imported inside
    `run_ability`, not at module scope.  Live, that was a `NameError` four
    seconds into a request — invisible to every test that stubbed the worker,
    which is all of them.  So this one calls it for real.
    """
    from reachy_ai.motion import rig_routes as R
    from reachy_ai.tasks import rig_motion as M
    monkeypatch.setattr(M, "present_pose", lambda _arm: dict(R.PRESENT))

    reached = {}

    def fake_point(planner, label, xy, base_z, **kw):
        reached.update(label=label, base_z=base_z)
        return M.PointResult(True, label, (xy[0], xy[1], base_z),
                             achieved=(xy[0], xy[1], base_z), miss_m=0.01)

    monkeypatch.setattr(M, "point_at", fake_point)
    monkeypatch.setattr(W.P if hasattr(W, "P") else M, "point_at", fake_point,
                        raising=False)

    scene = os.path.join(_HERE, "../../scenes/FWDCenterLabSivaPool.yaml")
    out = W.run_ability(_job(task_type="point_cell", route="POINT",
                             expected_start_posture="present",
                             cell="cell_r2c2", scene_file=scene, live={}),
                        _conn())
    assert out["status"] == "moved", out
    assert reached["label"] == "cell_r2c2"
    # An empty board, so the floor is the hover and nothing lifts it.
    assert reached["base_z"] == pytest.approx(0.740 + 0.12, abs=1e-6)


def test_pointing_at_an_object_aims_at_its_own_top(monkeypatch, validated):
    """The notebook uses `hover_point` for objects and the board-wide hover
    for cells, and the difference is the whole point of the distinction: a
    flat block and a tall can get the same AIR UNDER THE PAD rather than the
    same height above the table.

    Measured against the scene's own geometry — the can is 12.2 cm, so its top
    sits 12.2 cm over the 0.740 m surface and the pad goes 6 cm above that.
    The board-wide rule would have answered 18.2 cm over the table, which is
    the same place; put the can somewhere shorter than the tallest thing on
    the board and the two rules separate, which is the next test.
    """
    from reachy_ai.motion import rig_routes as R
    from reachy_ai.scene.awareness import SceneModel
    from reachy_ai.tasks import rig_motion as M
    monkeypatch.setattr(M, "present_pose", lambda _arm: dict(R.PRESENT))

    scene = os.path.join(_HERE, "../../scenes/FWDCenterLabSivaPool.yaml")
    board = SceneModel.from_yaml(scene)
    cx, cy, cz = board.cell_center("cell_r2c2")
    can = board.get("soda_can")
    stood = (cx, cy, cz + (can.top_z - can.center[2]))

    seen = {}

    def fake_point(planner, label, xy, base_z, **kw):
        seen.update(label=label, xy=xy, base_z=base_z,
                    approaching=kw.get("approaching"), secs=kw.get("secs"))
        return M.PointResult(True, label, (xy[0], xy[1], base_z),
                             achieved=(xy[0], xy[1], base_z), miss_m=0.01)

    monkeypatch.setattr(M, "point_at", fake_point)
    out = W.run_ability(_job(task_type="point_object", route="POINT",
                             expected_start_posture="present",
                             object_id="soda_can", cell="", scene_file=scene,
                             live={"soda_can": list(stood)}), _conn())

    assert out["status"] == "moved", out
    assert seen["label"] == "soda_can"
    assert seen["xy"] == pytest.approx((cx, cy))
    # Its own top plus the clearance, not the board's floor.
    assert seen["base_z"] == pytest.approx(0.740 + 0.122 + R.POINT_CLEARANCE,
                                           abs=2e-3)
    # NAMED TO THE GUARD.  Dropping the target from the check is the defect
    # that let blue_cylinder be hovered to 1.6 cm and moved 0.123 m while the
    # loop reported a clean flight.
    assert seen["approaching"] == "soda_can"
    assert seen["secs"] == pytest.approx(2.2)


def test_a_short_object_is_not_given_the_tall_board_hover(monkeypatch,
                                                          validated):
    """Where the two rules separate.  A 5.08 cm box (#201) on the board gets
    6 cm of air over ITS top — 11.1 cm over the table — and not the 12 cm
    floor a cell would get, because a cell has to be crossed to and a box
    does not."""
    from reachy_ai.motion import rig_routes as R
    from reachy_ai.scene.awareness import SceneModel
    from reachy_ai.tasks import rig_motion as M
    monkeypatch.setattr(M, "present_pose", lambda _arm: dict(R.PRESENT))

    scene = os.path.join(_HERE, "../../scenes/FWDCenterLabSivaPool.yaml")
    board = SceneModel.from_yaml(scene)
    cx, cy, cz = board.cell_center("cell_r2c2")
    box = board.get("pool_box_1")
    stood = (cx, cy, cz + (box.top_z - box.center[2]))

    seen = {}
    monkeypatch.setattr(M, "point_at", lambda planner, label, xy, base_z, **kw:
                        (seen.update(base_z=base_z) or
                         M.PointResult(True, label, (xy[0], xy[1], base_z),
                                       achieved=(xy[0], xy[1], base_z),
                                       miss_m=0.01)))
    out = W.run_ability(_job(task_type="point_object", route="POINT",
                             expected_start_posture="present",
                             object_id="pool_box_1", cell="", scene_file=scene,
                             live={"pool_box_1": list(stood)}), _conn())

    assert out["status"] == "moved", out
    assert seen["base_z"] == pytest.approx(0.740 + 0.0508 + R.POINT_CLEARANCE,
                                           abs=2e-3)
    # And the board-wide rule, which is what a CELL would have been given, is
    # a different and higher number.
    board.update_poses({"pool_box_1": stood})
    assert M.hover_height(board) == pytest.approx(0.12)


def test_the_object_hover_is_reported_against_the_table(monkeypatch,
                                                        validated):
    """Both kinds of point report a hover, and they have to mean the same
    thing.  "6 cm" over a can and "12 cm" over a cell measured from different
    places would be the same sentence describing two different heights."""
    from reachy_ai.motion import rig_routes as R
    from reachy_ai.scene.awareness import SceneModel
    from reachy_ai.tasks import rig_motion as M
    monkeypatch.setattr(M, "present_pose", lambda _arm: dict(R.PRESENT))

    scene = os.path.join(_HERE, "../../scenes/FWDCenterLabSivaPool.yaml")
    board = SceneModel.from_yaml(scene)
    cx, cy, cz = board.cell_center("cell_r2c2")
    cyl = board.get("blue_cylinder")
    stood = (cx, cy, cz + (cyl.top_z - cyl.center[2]))

    monkeypatch.setattr(M, "point_at", lambda planner, label, xy, base_z, **kw:
                        M.PointResult(True, label, (xy[0], xy[1], base_z),
                                      achieved=(xy[0], xy[1], base_z),
                                      miss_m=0.014, lift_m=0.0))
    out = W.run_ability(_job(task_type="point_object", route="POINT",
                             expected_start_posture="present",
                             object_id="blue_cylinder", cell="",
                             scene_file=scene,
                             live={"blue_cylinder": list(stood)}), _conn())

    said = [f for f in out["flown"] if str(f).startswith("point: ")]
    # 10 cm of cylinder plus 6 cm of air, over the TABLE — not the 6 cm over
    # the object, which is where the pad sits relative to a different thing.
    assert "blue_cylinder at a 16 cm hover" in said[0], said
    assert "missed by 1.4 cm" in said[1]


# -- #172: what the run record needs from this process ---------------------

def test_every_job_says_whether_the_command_poll_was_fixed(monkeypatch):
    from reachy_ai.motion import safety
    monkeypatch.setattr(safety, "gate_check", lambda *a, **kw: True)
    conn = _conn()
    conn.command_poll_fixed = True
    assert W.run_job({"kind": "juggle"}, conn)["command_poll_fixed"] is True
    # A stub SDK never patches: None, not a guessed False.
    assert W.run_job({"kind": "juggle"}, _conn())["command_poll_fixed"] is None


def test_the_plan_record_is_preflight_passed_and_a_stable_hash():
    import numpy as np

    class Plan:
        def __init__(self, shift):
            self.shift = shift

        def summary(self):
            return {"object_id": "red_cube", "shift_mm": [self.shift, 0.0, 0.0],
                    "rungs": [[0.1, 0.2], [0.3, 0.4]],
                    "checks": {"margin": np.float64(0.012)}}

    a, b, c = W.plan_record(Plan(1.0)), W.plan_record(Plan(1.0)), W.plan_record(Plan(2.0))
    assert a["preflight_passed"] is True
    assert len(a["plan_sha256"]) == 64 and a["plan_sha256"] == b["plan_sha256"]
    assert c["plan_sha256"] != a["plan_sha256"]
    assert a["rungs"] == 2 and a["object_id"] == "red_cube"


def test_the_crane_phases_are_kept_for_the_contact_rules():
    kept = []
    on_event = W._crane_phases(lambda _n: None, kept)
    on_event("phase", name="hold (2 s)")
    on_event("MEASURE", label="descent rung", gap_error_mm=[0, 0, 0],
             pads={"thumb_side_mm": 1.0, "finger_side_mm": 1.0})
    assert [e["kind"] for e in kept] == ["phase"]
    assert kept[0]["name"] == "hold (2 s)" and "t" in kept[0]


def test_the_real_sdk_is_given_the_camera_port_of_the_fake_server(monkeypatch):
    """#215, found live: the SDK's default camera_port (50057) is the robot's
    separate camera server, which the sim does not run, so zoom was refused.
    The fake server serves cameras on the joints' port; the connection says
    so.  (The SDK opens no image stream until a frame is read.)"""
    import types
    seen = {}

    class _SDK(_FakeRobot):
        def __init__(self, **kwargs):
            seen.update(kwargs)
            super().__init__(host=kwargs.get("host"), sdk_port=kwargs.get("sdk_port"))

    monkeypatch.setitem(sys.modules, "reachy_sdk", types.SimpleNamespace(ReachySDK=_SDK))
    import reachy_ai.sdk_compat as compat
    monkeypatch.setattr(compat, "fix_command_poll", lambda: True)
    W.Connection("localhost", 50051).robot()
    assert seen == {"host": "localhost", "sdk_port": 50051, "camera_port": 50051}
