"""#213 stage B: the plumbing around the recovery jobs -- the worker's monitor
channel, the parent's answer to it over the real pipe, the sim link's monitor and
swept-capture requests, and the executor's recovery job (lease, monitor start and
stop, the simulator-only guard).

No simulator, no SDK: a real asyncio loop with a fake socket, a real child process
running a tiny script, a stub link.  Python 3.8 compatible.
"""

import asyncio
import json
import os
import sys
import textwrap
import threading
import time

import pytest

_HERE = os.path.dirname(__file__)
for _p in ("../../web", "../../src", "../../native_mujoco"):
    _abs = os.path.join(_HERE, _p)
    if _abs not in sys.path:
        sys.path.insert(0, _abs)

import panel_executor as PE  # noqa: E402
import recovery_jobs as RJ  # noqa: E402
from panel_sim_link import SimLink  # noqa: E402


# -- the worker's monitor channel ---------------------------------------------------

class TestMonitorChannel:
    def test_a_read_sends_a_request_and_returns_the_matching_window(self):
        ch = RJ.MonitorChannel()
        sent = []

        def send(**kw):
            sent.append(kw)
            threading.Timer(0.01, lambda: ch.put(
                {"seq": kw["monitor"]["seq"], "window": {"ok": True, "pairs": []}})).start()
        ch.bind(send)
        assert ch.read(1.0) == {"ok": True, "pairs": []}
        assert sent == [{"monitor": {"seq": 1}}]

    def test_silence_is_none_after_the_bound_not_a_hang(self):
        ch = RJ.MonitorChannel()
        ch.bind(lambda **kw: None)
        t0 = time.monotonic()
        assert ch.read(0.2) is None
        assert time.monotonic() - t0 < 1.0

    def test_no_channel_is_none(self):
        assert RJ.MonitorChannel().read(0.1) is None

    def test_a_late_answer_to_an_earlier_request_is_not_taken_for_this_one(self):
        ch = RJ.MonitorChannel()
        ch.bind(lambda **kw: None)
        assert ch.read(0.05) is None                        # request 1 goes unanswered
        # request 2 is answered, by the parent, with the LATE answer to request 1
        ch.bind(lambda **kw: ch.put({"seq": 1, "window": {"stale": True}}))
        assert ch.read(0.3) is None                         # not the stale window
        # and the right answer is still taken when it comes
        ch.bind(lambda **kw: (ch.put({"seq": 1, "window": {"stale": True}}),
                              ch.put({"seq": kw["monitor"]["seq"], "window": {"ok": 1}})))
        assert ch.read(0.5) == {"ok": 1}

    def test_the_reply_queue_is_bounded(self):
        ch = RJ.MonitorChannel()
        for k in range(50):
            ch.put({"seq": k, "window": {}})
        assert ch._replies.qsize() <= 4


# -- the parent's answer over the real pipe -------------------------------------------

CHILD = textwrap.dedent('''
    import json, sys
    job = json.loads(sys.stdin.readline())["job"]
    print(json.dumps({"phase": "asking"}), flush=True)
    got = []
    for seq in (1, 2):
        print(json.dumps({"monitor": {"seq": seq}}), flush=True)
        got.append(json.loads(sys.stdin.readline()))
    print(json.dumps({"result": {"status": "moved", "replies": got}}), flush=True)
''')


class TestMotionWorkerMonitor:
    def worker(self):
        return PE.MotionWorker(deadline_s=10.0, argv=[sys.executable, "-u", "-c", CHILD])

    def test_every_request_is_answered_with_its_seq_and_the_callback_window(self):
        w = self.worker()
        calls = []
        try:
            out = w.run({"kind": "x"}, on_monitor=lambda req: calls.append(req) or
                        {"ok": True, "n": len(calls)})
        finally:
            w.close()
        assert out["status"] == "moved"
        assert [r["monitor_reply"]["seq"] for r in out["replies"]] == [1, 2]
        assert [r["monitor_reply"]["window"]["n"] for r in out["replies"]] == [1, 2]

    def test_a_callback_that_raises_answers_with_no_window_and_the_job_ends(self):
        w = self.worker()
        try:
            out = w.run({"kind": "x"}, on_monitor=lambda req: 1 / 0)
        finally:
            w.close()
        assert out["status"] == "moved"
        assert all(r["monitor_reply"]["window"] is None for r in out["replies"])

    def test_without_a_callback_the_worker_is_told_there_is_no_window(self):
        """No `on_monitor`: the answer is an explicit empty window, which the
        worker reads as stale feedback and stops on -- never a hang."""
        w = self.worker()
        t0 = time.monotonic()
        try:
            out = w.run({"kind": "x"})
        finally:
            w.close()
        assert time.monotonic() - t0 < 5.0
        assert all(r["monitor_reply"]["window"] is None for r in out["replies"])


# -- the sim link -----------------------------------------------------------------------

class _Ws:
    def __init__(self, link, answer):
        self.link, self.answer, self.sent = link, answer, []

    async def send(self, text):
        msg = json.loads(text)
        self.sent.append(msg)
        reply = self.answer(msg)
        if reply is None:
            return
        reply["request_id"] = msg["request_id"]
        waiter = self.link._pending.pop(msg["request_id"], None)
        if waiter is not None:
            waiter.put(reply)


@pytest.fixture
def link():
    loop = asyncio.new_event_loop()
    t = threading.Thread(target=loop.run_forever, daemon=True)
    t.start()
    lk = SimLink("ws://unused")
    lk._loop = loop
    lk._server_capabilities = {"swept_capture": {"version": 1, "max_points": 2048},
                               "contact_monitor": {"version": 1}}
    yield lk
    loop.call_soon_threadsafe(loop.stop)
    t.join(timeout=2.0)
    loop.close()


class TestSimLinkMonitor:
    def test_start_read_stop_send_the_three_actions_and_nothing_else(self, link):
        link._ws = _Ws(link, lambda m: {"type": "contact_window", "ok": True,
                                         "monitoring": m["action"] != "stop",
                                         "pairs": [], "input_source": "sim_truth"})
        assert link.monitor_start()["ok"] and link.monitor_read()["ok"]
        assert link.monitor_stop()["monitoring"] is False
        assert [m["type"] for m in link._ws.sent] == ["monitor_contacts"] * 3
        assert [m["action"] for m in link._ws.sent] == ["start", "read", "stop"]
        assert link._pending == {}

    def test_a_server_that_does_not_advertise_the_monitor_is_refused_locally(self, link):
        link._server_capabilities = {}
        link._ws = _Ws(link, lambda m: pytest.fail("nothing may be sent"))
        out = link.monitor_read()
        assert out["ok"] is False and "does not advertise" in out["error"]

    def test_a_silent_server_is_a_failure_dict_within_the_bound(self, link):
        link._ws = _Ws(link, lambda m: None)
        t0 = time.monotonic()
        out = link.monitor_read(timeout_s=0.3)
        assert time.monotonic() - t0 < 1.0
        assert out["ok"] is False and link._pending == {}

    def test_an_error_reply_is_returned_as_not_ok(self, link):
        link._ws = _Ws(link, lambda m: {"type": "contact_window", "ok": False,
                                         "error": "not monitoring"})
        out = link.monitor_read()
        assert out["ok"] is False and out["error"] == "not monitoring"


class TestSimLinkSwept:
    POINTS = [{"name": "p0", "xyz": [0.4, -0.2, 0.9]}, {"name": "p1", "xyz": [0.4, -0.1, 0.9]}]

    def test_a_swept_capture_asks_for_grading_swept_and_returns_the_reply(self, link):
        link._ws = _Ws(link, lambda m: {"type": "stereo_capture", "sim_step": 7,
                                         "grading": "swept", "swept": {"seen": [1, 0]},
                                         "cameras": {}, "error": "",
                                         "input_source": "sim_truth"})
        out = link.capture_swept(self.POINTS, depth_tol_m=0.04)
        assert out["ok"] and out["sim_step"] == 7 and out["swept"]["seen"] == [1, 0]
        (sent,) = link._ws.sent
        assert sent["grading"] == "swept" and "own_bodies" not in sent
        assert sent["depth_tol_m"] == 0.04 and len(sent["points"]) == 2

    def test_too_many_or_no_points_is_refused_locally(self, link):
        link._ws = _Ws(link, lambda m: pytest.fail("nothing may be sent"))
        assert not link.capture_swept([], depth_tol_m=0.04)["ok"]
        big = [{"name": "p%d" % k, "xyz": [0, 0, 0]} for k in range(2049)]
        assert not link.capture_swept(big, depth_tol_m=0.04)["ok"]

    def test_not_advertised_is_refused_locally(self, link):
        link._server_capabilities = {}
        link._ws = _Ws(link, lambda m: pytest.fail("nothing may be sent"))
        assert "does not advertise" in link.capture_swept(self.POINTS, depth_tol_m=0.04)["error"]

    def test_a_server_error_is_a_failure_dict(self, link):
        link._ws = _Ws(link, lambda m: {"type": "stereo_capture", "error": "busy"})
        out = link.capture_swept(self.POINTS, depth_tol_m=0.04)
        assert out["ok"] is False and out["error"] == "busy"


# -- the executor's recovery job ----------------------------------------------------------

class StubLink:
    supports_lease = True
    supports_contact_monitor = True

    def __init__(self, grant=True, monitor_ok=True):
        self.events = []
        self.grant, self.monitor_ok = grant, monitor_ok

    def snapshot(self):
        return object()

    def acquire_control(self, cid, *, reason="", ttl_s=0):
        self.events.append("acquire")
        return (True, "") if self.grant else (False, "held")

    def release_control(self, timeout=5.0):
        self.events.append("release")

    def monitor_start(self):
        self.events.append("start")
        return {"ok": self.monitor_ok, "error": "" if self.monitor_ok else "no"}

    def monitor_read(self):
        self.events.append("read")
        return {"ok": True, "pairs": []}

    def monitor_stop(self):
        self.events.append("stop")
        return {"ok": True}


class StubWorker:
    def __init__(self, link, result=None, boom=False):
        self.link, self.result, self.boom = link, result or {"status": "moved"}, boom
        self.jobs = []

    def run(self, job, on_phase=None, should_cancel=None, deadline_s=None,
            on_monitor=None):
        self.jobs.append(job)
        self.link.events.append("job")
        if on_monitor is not None:
            on_monitor({"seq": 1})
        if self.boom:
            raise RuntimeError("worker exploded")
        return self.result


def executor(link, worker, backend="mujoco-remote"):
    ex = PE.SimulatorExecutor.__new__(PE.SimulatorExecutor)
    ex._link = link
    ex._worker = worker
    ex._motion_lock = threading.Lock()
    ex._motion_epoch = 0
    ex._epoch_lock = threading.Lock()
    from panel_head_follow import HeadFollowSwitch
    ex.head_follow = HeadFollowSwitch(env={})      # #269: flights read the switch
    ex._sdk_host, ex._sdk_port = "localhost", 50051
    ex.available = lambda proposal=None: (True, "")
    ex.recovery_context = lambda: {"backend": backend,
                                   "identity": {"model_sha256": "abc",
                                                "backend_name": "native_mujoco"}}
    return ex


class TestRunRecoveryJob:
    def test_a_flight_takes_the_lease_starts_the_monitor_and_undoes_both_in_order(self):
        link = StubLink()
        w = StubWorker(link)
        ex = executor(link, w)
        out = ex.run_recovery_job("recovery_fly", {"candidate": {}}, flight=True)
        assert out["status"] == "moved"
        assert link.events == ["acquire", "start", "job", "read", "stop", "release"]
        assert w.jobs[0]["kind"] == "recovery_fly"
        assert w.jobs[0]["backend"] == "mujoco-remote"
        assert ex._motion_lock.acquire(blocking=False)       # the lock was released

    def test_the_monitor_and_lease_are_undone_when_the_worker_raises(self):
        link = StubLink()
        ex = executor(link, StubWorker(link, boom=True))
        out = ex.run_recovery_job("recovery_fly", {}, flight=True)
        assert out["status"] == "failed" and "worker exploded" in out["detail"]
        assert link.events[-2:] == ["stop", "release"]
        assert ex._motion_lock.acquire(blocking=False)

    def test_planning_and_the_look_take_neither_lease_nor_monitor(self):
        link = StubLink()
        ex = executor(link, StubWorker(link))
        ex.run_recovery_job("recovery_plan", {})
        assert link.events == ["job"]

    def test_a_flight_without_the_monitor_does_not_fly(self):
        link = StubLink()
        link.supports_contact_monitor = False
        w = StubWorker(link)
        out = executor(link, w).run_recovery_job("recovery_fly", {}, flight=True)
        assert out["status"] == "failed" and "contact monitor" in out["detail"]
        assert w.jobs == [] and "acquire" not in link.events

    def test_a_monitor_that_will_not_start_releases_the_lease_and_does_not_fly(self):
        link = StubLink(monitor_ok=False)
        w = StubWorker(link)
        out = executor(link, w).run_recovery_job("recovery_fly", {}, flight=True)
        assert out["status"] == "failed" and w.jobs == []
        assert link.events[-1] == "release"

    def test_a_refused_lease_does_not_fly(self):
        link = StubLink(grant=False)
        w = StubWorker(link)
        out = executor(link, w).run_recovery_job("recovery_fly", {}, flight=True)
        assert out["status"] == "failed" and w.jobs == [] and "stop" not in link.events

    def test_another_task_holding_the_arm_is_refused_without_waiting(self):
        link = StubLink()
        ex = executor(link, StubWorker(link))
        ex._motion_lock.acquire()
        t0 = time.monotonic()
        out = ex.run_recovery_job("recovery_fly", {}, flight=True)
        assert time.monotonic() - t0 < 1.0
        assert out["status"] == "failed" and "already using the arm" in out["detail"]
        assert link.events == []

    @pytest.mark.parametrize("backend", ["kinematic", "fixture", "physical", "", None])
    @pytest.mark.parametrize("flight", [True, False])
    def test_off_the_simulator_nothing_is_taken_and_nothing_runs(self, backend, flight):
        link = StubLink()
        w = StubWorker(link)
        out = executor(link, w, backend=backend).run_recovery_job(
            "recovery_plan", {}, flight=flight)
        assert out["status"] == "failed" and out["evidence"]["recovery_refused"]
        assert w.jobs == [] and link.events == []

    def test_the_motion_worker_run_is_asked_for_a_monitor_only_by_a_flight(self):
        link = StubLink()
        w = StubWorker(link)
        executor(link, w).run_recovery_job("recovery_look", {}, flight=False)
        assert "read" not in link.events


# -- the worker-side jobs refuse off the simulator before touching the SDK (N4) ----------------

class _Untouchable:
    """A connection that fails the test if anything reads from it."""

    def __getattr__(self, name):
        raise AssertionError("the guard must refuse before the SDK is touched: " + name)


class TestWorkerJobsGuard:
    @pytest.mark.parametrize("backend", ["kinematic", "fixture", "physical", "", None])
    @pytest.mark.parametrize("fn", ["run_recovery_plan", "run_recovery_look",
                                    "run_recovery_fly"])
    def test_each_job_refuses_first(self, fn, backend):
        job = {"backend": backend, "identity": {"model_sha256": "abc",
                                                  "backend_name": "native_mujoco"}}
        out = getattr(RJ, fn)(job, _Untouchable())
        assert out["status"] == "failed" and out["evidence"]["recovery_refused"]

    def test_the_worker_registers_the_three_jobs(self):
        import motion_worker as MW
        for kind in ("recovery_plan", "recovery_look", "recovery_fly"):
            assert kind in MW.JOBS


class TestHistoriesKept:
    def test_the_executor_keeps_a_bounded_number_of_histories_by_plan_id(self):
        import collections
        ex = PE.SimulatorExecutor.__new__(PE.SimulatorExecutor)
        ex._histories = collections.OrderedDict()
        for k in range(PE.SimulatorExecutor.HISTORIES_KEPT + 5):
            ex._remember_history("plan-%d" % k, {"joints": [[0.0] * 7]})
        assert len(ex._histories) == PE.SimulatorExecutor.HISTORIES_KEPT
        assert ex.commanded_history("plan-0") is None
        assert ex.commanded_history("plan-%d" % (PE.SimulatorExecutor.HISTORIES_KEPT + 4))
        assert ex.commanded_history("never") is None


# -- the look's neck: settled means steady, inside the offset allowance (#213, 2026-11-30) -----------

class _Neck:
    """A neck joint that approaches its goal plus a steady offset, like the live one
    (about 1.3 deg off at high pitch)."""

    def __init__(self, offset=0.0, steps=6):
        self.offset, self.steps, self.compliant = offset, steps, True
        self._goal, self._now, self._reads = 0.0, 0.0, 0

    @property
    def goal_position(self):
        return self._goal

    @goal_position.setter
    def goal_position(self, v):
        self._goal = float(v)

    @property
    def present_position(self):
        self._reads += 1
        target = self._goal + (self.offset if abs(self._goal) > 1.0 else 0.0)
        step = 2.0                                   # degrees per read, then it holds
        delta = target - self._now
        self._now += max(-step, min(step, delta))
        return self._now


class _Cam:
    def __init__(self):
        self.zoom_level = "inter"


class _Robot:
    def __init__(self, pitch_offset, yaw_offset=0.0):
        self.head = type("Head", (), {})()
        self.head.neck_roll = _Neck()
        self.head.neck_pitch = _Neck(pitch_offset)
        self.head.neck_yaw = _Neck(yaw_offset)
        self.left_camera, self.right_camera = _Cam(), _Cam()
        self.turned = []

    def turn_on(self, part):
        self.turned.append(part)


class _Conn:
    def __init__(self, robot):
        self._robot = robot

    def robot(self):
        return self._robot


class TestLookNeckSettling:
    JOB = {"backend": "mujoco-remote", "identity": {"model_sha256": "abc",
                                                      "backend_name": "native_mujoco"},
           "neck": {"neck_pitch": 55.0, "neck_yaw": -20.0}}

    @pytest.fixture(autouse=True)
    def fast(self, monkeypatch):
        monkeypatch.setattr(RJ, "ZOOM_APPLY_S", 0.0)
        monkeypatch.setattr(RJ, "LOOK_SETTLE_S", 6.0)

    def run(self, offset):
        return RJ.run_recovery_look(dict(self.JOB), _Conn(_Robot(offset)))

    def test_a_neck_holding_the_measured_offset_is_settled_and_the_pose_is_reported(self):
        out = self.run(1.3)
        assert out["status"] == "looked" and out["look"]["settled"] is True
        measured = out["look"]["neck_measured"]
        assert measured["neck_pitch"] == pytest.approx(56.3, abs=0.05)
        assert out["look"]["neck_goal"]["neck_pitch"] == 55.0

    def test_a_neck_further_off_than_the_plans_allowance_is_not_settled(self):
        from reachy_ai.tasks import recovery_defaults as D
        out = self.run(D.LOOK_NECK_OFFSET_DEG + 1.5)
        assert out["status"] == "looked" and out["look"]["settled"] is False
        assert out["look"]["neck_measured"]["neck_pitch"] == pytest.approx(
            55.0 + D.LOOK_NECK_OFFSET_DEG + 1.5, abs=0.05)

    def test_off_the_simulator_it_refuses_before_touching_the_neck(self):
        job = dict(self.JOB, backend="kinematic")
        robot = _Robot(0.0)
        out = RJ.run_recovery_look(job, _Conn(robot))
        assert out["status"] == "failed" and robot.turned == []


class TestMotionEpoch:
    def executor(self):
        ex = PE.SimulatorExecutor.__new__(PE.SimulatorExecutor)
        ex._motion_epoch = 0
        ex._epoch_lock = threading.Lock()
        return ex

    def test_the_epoch_counts_arm_moving_jobs_that_have_ended(self):
        ex = self.executor()
        assert ex.motion_epoch() == 0
        ex._bump_motion_epoch()
        ex._bump_motion_epoch()
        assert ex.motion_epoch() == 2

    def test_a_recovery_flight_bumps_it_and_a_look_or_plan_does_not(self):
        link = StubLink()
        ex = executor(link, StubWorker(link))
        ex._motion_epoch = 0
        ex._epoch_lock = threading.Lock()
        ex.run_recovery_job("recovery_plan", {})
        ex.run_recovery_job("recovery_look", {})
        assert ex.motion_epoch() == 0
        ex.run_recovery_job("recovery_fly", {}, flight=True)
        assert ex.motion_epoch() == 1

    def test_even_a_flight_that_fails_counts_as_arm_motion(self):
        link = StubLink()
        ex = executor(link, StubWorker(link, boom=True))
        ex._motion_epoch = 0
        ex._epoch_lock = threading.Lock()
        out = ex.run_recovery_job("recovery_fly", {}, flight=True)
        assert out["status"] == "failed" and ex.motion_epoch() == 1
