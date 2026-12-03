"""#269 / #268: the neck's owner per job.

A follower runs for every job that moves the arm or the gripper (decided from
what the job moves, not a list of task types); a head-only `look_at` is a job
of its own with no follower.  Nothing here moves a robot or starts a process.
Python 3.8 compatible.
"""
import os
import sys
import time
import types

import pytest

_HERE = os.path.dirname(__file__)
sys.path.insert(0, _HERE)
sys.path.insert(0, os.path.join(_HERE, "../../web"))
sys.path.insert(0, os.path.join(_HERE, "../../src"))

import head_follower as HFR  # noqa: E402
import motion_worker as W  # noqa: E402
import panel_abilities as AB  # noqa: E402
import panel_head_follow as PHF  # noqa: E402
import recovery_jobs as RJOBS  # noqa: E402
from panel_planner import DeterministicPlanner  # noqa: E402
from panel_scene import apply_snapshot, scene_view_from_doc  # noqa: E402
from panel_sim_link import SimSnapshot  # noqa: E402
from tasks import ConversationEvent, PlannerRequest  # noqa: E402
from reachy_ai.motion import gaze, rig_routes as R  # noqa: E402

# Fixtures and stubs of the #215 tests, reused (pytest collects fixtures by name).
from test_head_follow_worker import (  # noqa: E402,F401
    SIM, _Robot, _conn, _ConfirmingWorker, _ExLink, _capture_reply, _env,
    _job, _lingering, _neck_writes, _proposal, _scene, at_present,
    executor_env, validated)


# -- the rule: what the ability moves ----------------------------------------

ARM_ABILITIES = ("rest_forearm", "stow_arm", "wave", "point_cell", "point_object",
                 "lift_object", "place_on_cell")


def test_every_arm_ability_moves_the_arm_and_the_others_do_not():
    assert {n for n, a in AB.REGISTRY.items() if a.moves_arm} == set(ARM_ABILITIES)
    assert not AB.REGISTRY["look_at"].moves_arm
    assert not AB.REGISTRY["greet"].moves_arm


def test_the_guard_follows_what_the_job_moves_not_its_name():
    for task in ARM_ABILITIES + ("a_new_gripper_move",):
        assert HFR.head_follow_allowed(_job(task), SIM)[0], task
    for task in ("look_at", "greet", "question"):
        assert not HFR.head_follow_allowed(_job(task, moves_arm=False), SIM)[0]


# -- the worker: a follower per arm job, in sequence -------------------------

@pytest.fixture
def flights(at_present, monkeypatch):
    M = at_present

    def travel(arm, posture, *, on_phase=None, **kw):
        if on_phase:
            on_phase("flying to %s" % posture)
        return ["to %s" % posture]
    monkeypatch.setattr(M, "travel", travel)

    def point(job, robot, arm, phase, *, on_phase=None, **kw):
        (on_phase or phase)("hover over the target")
        return ["point"]
    monkeypatch.setattr(W, "_point_at_target", point)

    def wave(arm, *, on_apex=None, **kw):
        for label in ("a", "b"):
            on_apex(label)
        return 1
    monkeypatch.setattr(M, "wave", wave)
    return M


@pytest.mark.parametrize("task", ["point_cell", "point_object", "stow_arm",
                                  "rest_forearm"])
def test_a_follower_runs_in_track_mode_with_phase_confirmations(flights, task):
    lines = []
    out = W.run_ability(_job(task), _conn(_Robot()), emit_confirm=lines.append)
    assert out["status"] == "moved"
    hf = out["head_follow"]
    assert hf["enabled"] is True and hf["mode"] == "track"
    assert hf["thread_joined"] is True and hf["errors"] == []
    phases = [c["phase"] for c in lines]
    assert phases[-1] == "finished" and len(phases) >= 2
    assert all(c["task_type"] == task for c in lines)
    assert _lingering() == []


def test_a_new_arm_ability_is_followed_with_no_list_to_update(flights, monkeypatch):
    # The worker needs a runner for a task type, but the FOLLOWER does not:
    # only the job's moves_arm decides.
    monkeypatch.setattr(W.HF, "head_follow_allowed",
                        HFR.head_follow_allowed)
    lines = []
    session, off = HFR.start_session(_job("brand_new_ability"), _Robot(),
                                     _Robot().r_arm, emit_confirm=lines.append,
                                     env=SIM)
    try:
        assert session is not None and off is None
        session.confirm("somewhere")
    finally:
        rec = session.stop()
    assert rec["enabled"] and rec["mode"] == "track" and rec["thread_joined"]
    assert lines and lines[0]["task_type"] == "brand_new_ability"


def test_wave_then_point_then_rest_each_get_their_own_follower(flights):
    robot, records = _Robot(), []
    for task in ("wave", "point_cell", "stow_arm"):
        lines = []
        out = W.run_ability(_job(task), _conn(robot), emit_confirm=lines.append)
        assert out["status"] == "moved"
        records.append((task, out["head_follow"], lines))
        # one follower per job: joined before the next job starts
        assert out["head_follow"]["thread_joined"] is True
        assert _lingering() == []
    assert [r[0] for r in records] == ["wave", "point_cell", "stow_arm"]
    assert len({id(r[1]) for r in records}) == 3
    assert all(r[1]["enabled"] for r in records)
    assert all(r[2] for r in records)          # each job has its confirmations


def test_no_restore_at_job_end(flights):
    robot = _Robot()
    W.run_ability(_job("point_cell"), _conn(robot), emit_confirm=lambda c: None)
    log = list(robot.log)
    # the follower's own stop is the last thing it does: no neck write after
    # the job returns, and the zoom restore is the only non-neck step
    assert _lingering() == []
    time.sleep(0.2)
    assert robot.log == log
    assert not [e for e in robot.log if e[1] in HFR.NECK_JOINTS and e[0] == "goal"
                and e[2] == 0.0 and e is robot.log[-1]]


# -- recovery flights and the override ---------------------------------------

def test_a_recovery_flight_is_followed_at_the_worker(monkeypatch, executor_env):
    from reachy_ai.tasks.recovery import jobs as RJ
    monkeypatch.setattr(RJ, "guard_job", lambda job: None)

    def run_fly(job, io, *, emit=None, **kw):
        emit("leg 1")
        emit("leg 2")
        return {"status": "moved"}
    monkeypatch.setattr(RJ, "run_fly", run_fly)
    lines = []
    job = {"kind": "recovery_fly", "scene_file": "x.yaml", "live": {},
           "head_follow": {"enabled": True, "reason": "on: default",
                           "values": {}}}
    out = RJOBS.run_recovery_fly(job, _conn(_Robot()), emit=lambda n: None,
                                 emit_confirm=lines.append)
    assert out["status"] == "moved"
    assert out["head_follow"]["enabled"] and out["head_follow"]["thread_joined"]
    assert [c["phase"] for c in lines] == ["leg 1", "leg 2", "finished"]
    assert _lingering() == []


def test_an_override_flight_is_a_recovery_flight_and_is_followed(
        monkeypatch, executor_env, tmp_path):
    # The learning-mode override flies through the same recovery_fly job
    # (panel_recovery: run_recovery_job("recovery_fly", job-with-"override")).
    from panel_executor import SimulatorExecutor
    from reachy_ai.tasks.recovery import guard as G
    monkeypatch.setattr(G, "recovery_allowed", lambda *a, **k: (True, ""))

    class Link(_ExLink):
        supports_contact_monitor = True

        def monitor_start(self):
            return {"ok": True}

        def monitor_stop(self):
            return {}

    worker = _ConfirmingWorker(n=2, result={"status": "moved"})
    ex = SimulatorExecutor(Link(lambda p, **k: _capture_reply()), _scene, "s.yaml",
                           worker=worker, artifact_dir=str(tmp_path),
                           head_follow=PHF.HeadFollowSwitch(env=SIM))
    monkeypatch.setattr(ex, "available", lambda proposal=None: (True, ""))
    monkeypatch.setattr(ex, "recovery_context", lambda: {
        "backend": "mujoco-remote", "identity": {}})
    monkeypatch.setenv("REACHY_SIM_BACKEND", "mujoco-remote")
    out = ex.run_recovery_job("recovery_fly", {"override": {"signature": []}},
                              flight=True)
    sent = worker.jobs[0]
    assert sent["moves_arm"] is True and sent["head_follow"]["enabled"] is True
    assert sent["override"] == {"signature": []}
    assert worker.on_confirm_seen is not None
    assert [p["phase"] for p in out["evidence"]["phase_confirmations"]["phases"]] \
        == ["phase0", "phase1"]
    assert out["evidence"]["head_follow"]["switch"]["enabled"] is True


# -- the executor: who gets a follower ---------------------------------------

class TestExecutorFollowers:
    def _ex(self, worker, tmp_path):
        from panel_executor import SimulatorExecutor
        return SimulatorExecutor(_ExLink(lambda p, **k: _capture_reply()), _scene,
                                 "scene.yaml", worker=worker,
                                 artifact_dir=str(tmp_path),
                                 head_follow=PHF.HeadFollowSwitch(env=SIM))

    @pytest.mark.parametrize("task,route", [
        ("wave", "WAVE"), ("point_cell", "POINT"), ("point_object", "POINT"),
        ("rest_forearm", "LOWER_TO_REST"), ("stow_arm", "LOWER_TO_REST"),
        ("lift_object", "CRANE_LIFT"), ("place_on_cell", "CRANE_PLACE")])
    def test_each_arm_job_type_gets_a_collector_and_the_flag(
            self, executor_env, tmp_path, monkeypatch, task, route):
        monkeypatch.setenv("REACHY_SIM_BACKEND", "mujoco-remote")
        worker = _ConfirmingWorker(n=1)
        ex = self._ex(worker, tmp_path)
        prop = _proposal(task)
        prop.route = route
        prop.cell = "r2c2"       # place_on_cell needs a destination
        ex.execute(prop)
        assert worker.on_confirm_seen is not None, task
        assert worker.jobs[0]["moves_arm"] is True

    def test_a_new_arm_ability_added_here_is_followed(
            self, executor_env, tmp_path, monkeypatch):
        monkeypatch.setenv("REACHY_SIM_BACKEND", "mujoco-remote")
        monkeypatch.setitem(AB.REGISTRY, "open_gripper", AB.Ability(
            name="open_gripper", summary="open the gripper", patterns=(),
            route="WAVE"))
        worker = _ConfirmingWorker(n=1)
        ex = self._ex(worker, tmp_path)
        prop = _proposal("open_gripper")
        prop.route = "WAVE"
        ex.execute(prop)
        assert worker.on_confirm_seen is not None
        assert worker.jobs[0]["task_type"] == "open_gripper"
        assert worker.jobs[0]["moves_arm"] is True

    def test_look_at_gets_no_follower(self, executor_env, tmp_path, monkeypatch):
        monkeypatch.setenv("REACHY_SIM_BACKEND", "mujoco-remote")
        worker = _ConfirmingWorker(
            n=1, result={"status": "moved", "look_at": {"neck_measured": {
                "neck_pitch": 1.0, "neck_yaw": 2.0}}})
        ex = self._ex(worker, tmp_path)
        prop = _look_proposal({"kind": "board"})
        res = ex.execute(prop)
        assert res.status == "completed", res.detail
        assert worker.on_confirm_seen is None
        job = worker.jobs[0]
        assert job["kind"] == "look_at" and "moves_arm" not in job
        assert job["head_follow"]["enabled"] is False
        assert "neither the arm nor the gripper" in job["head_follow"]["reason"]


def _look_proposal(look):
    from tasks import Proposal
    return Proposal(plan_id="look-1", plan_version=0, task_type="look_at",
                    arm="right", route="HEAD_LOOK", route_version=1,
                    summary="look", state_evidence={"action": "look_at",
                                                    "look": look})


# -- look_at: planning --------------------------------------------------------

class _Cell:
    reachable, shoulder_distance_m = True, 0.4

    def __init__(self, name, x, y, reachable=True):
        self.name, self.x, self.y, self.top_z = name, x, y, 0.7405
        self.half_extent, self.reachable = 0.06, reachable


def _look_scene():
    cells = {"r%dc%d" % (r, c): _Cell("r%dc%d" % (r, c), 0.30 + 0.13 * (r - 1),
                                      0.13 * (2 - c), reachable=(r, c) != (3, 1))
             for r in (1, 2, 3) for c in (1, 2, 3)}
    doc = {"name": "T", "objects": [
        {"id": "NSF-BLK90-H", "semantic_class": "block", "tags": ["pool"]},
        {"id": "soda_can", "semantic_class": "can", "tags": ["pool"]},
        {"id": "left_tray", "semantic_class": "tray", "tags": ["destination"]}]}
    view = scene_view_from_doc(doc, cells, placeable=["NSF-BLK90-H", "soda_can"])
    apply_snapshot(view, SimSnapshot(
        scene_revision="r1", received_at=time.monotonic(),
        objects={"NSF-BLK90-H": (0.45, -0.1, 0.80), "soda_can": (0.4, 0.1, 0.8),
                 "left_tray": (0.5, 0.3, 0.75)}))
    return view


def _plan(text, scene=None):
    scene = scene or _look_scene()
    planner = DeterministicPlanner(lambda: scene)
    return planner(PlannerRequest(
        text=text, history=[ConversationEvent(role="user", text=text)]))


@pytest.mark.parametrize("text,kind,ident", [
    ("look at r3c1", "cell", "r3c1"),            # an unreachable cell: a look is not a reach
    ("look at r2c2", "cell", "r2c2"),
    ("look at NSF-BLK90-H", "object", "NSF-BLK90-H"),
    ("look at nsf blk90 h", "object", "NSF-BLK90-H"),      # hyphens, as #267
    ("look at the soda can", "object", "soda_can"),
    ("look at left_tray", "destination", "left_tray"),
    ("look at the board", "board", None)])
def test_look_at_plans_a_confirmable_head_only_move(text, kind, ident):
    out = _plan(text)
    assert out.kind == "proposal", out.message
    p = out.proposal
    assert p.task_type == "look_at" and p.requires_confirmation is True
    look = p.state_evidence["look"]
    assert look["kind"] == kind and look.get("id") == ident
    assert not AB.REGISTRY["look_at"].moves_arm


def test_look_at_is_never_a_hover():
    for text in ("look at r2c2", "look at NSF-BLK90-H", "look at the board"):
        assert _plan(text).proposal.task_type == "look_at"
    assert _plan("point to r2c2").proposal.task_type == "point_cell"


def test_look_at_an_unknown_thing_asks():
    out = _plan("look at the moon")
    assert out.kind != "proposal"


def test_the_language_model_prompt_has_look_at_and_no_hover_for_it():
    import panel_language as L
    prompt = L.build_prompt()
    assert '"look_at"' in prompt
    point = [l for l in prompt.splitlines() if l.strip().startswith('- "point_object"')][0]
    assert "never" in point and "look_at" in point


# -- look_at: execution ------------------------------------------------------

def test_look_at_moves_only_neck_joints_and_respects_limits(monkeypatch):
    robot = _Robot()
    cell = gaze.neck_angles_for((0.45, -0.1, 0.80))
    out = W.run_look_at({"kind": "look_at", "target": {
        "kind": "object", "id": "NSF-BLK90-H", "xyz": [0.45, -0.1, 0.80]}},
        _conn(robot))
    assert out["status"] == "moved"
    written = {e[1] for e in robot.log if e[0] == "goal"}
    assert written <= set(HFR.NECK_JOINTS) and written
    assert not any(e[1].startswith("r_") for e in robot.log)
    assert out["look_at"]["duration_s"] >= W.LOOK_MIN_DURATION_S
    assert out["look_at"]["neck_goal"]["neck_pitch"] == pytest.approx(cell[0])
    assert out["head_follow"]["enabled"] is False
    assert _lingering() == []


def test_look_at_refuses_a_target_outside_the_neck_travel():
    robot = _Robot()
    out = W.run_look_at({"target": {"kind": "object", "id": "x",
                                    "xyz": [-5.0, 0.0, 3.0]}}, _conn(robot))
    assert out["status"] == "failed" and not robot.log


def test_look_at_the_board_uses_the_board_view():
    robot = _Robot()
    out = W.run_look_at({"target": {"kind": "board", "id": "board"}}, _conn(robot))
    assert out["look_at"]["neck_goal"]["neck_pitch"] == gaze.BOARD_VIEW["neck_pitch"]
    assert {e[1] for e in robot.log if e[0] == "goal"} <= set(HFR.NECK_JOINTS)


def test_the_worker_job_table_has_look_at_and_the_gate_covers_it():
    assert W.JOBS["look_at"] is W.run_look_at


def test_the_executor_needs_confirm_and_gate(executor_env, tmp_path, monkeypatch):
    # Confirm is the coordinator's: the proposal says it requires one.
    assert _plan("look at r2c2").proposal.requires_confirmation is True
    # The gate: a refusing safety gate stops the executor before any worker call.
    monkeypatch.setenv("REACHY_SIM_BACKEND", "mujoco-remote")
    from reachy_ai.motion import safety
    monkeypatch.setattr(safety, "gate_check", lambda: False)
    from panel_executor import SimulatorExecutor
    worker = _ConfirmingWorker()
    ex = SimulatorExecutor(_ExLink(lambda p, **k: _capture_reply()), _scene, "s.yaml",
                           worker=worker, artifact_dir=str(tmp_path),
                           head_follow=PHF.HeadFollowSwitch(env=SIM))
    res = ex.execute(_look_proposal({"kind": "board"}))
    assert res.status == "failed" and "safety gate" in res.detail
    assert worker.jobs == []
