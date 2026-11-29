"""Unit tests for MujocoRemoteBackend and KinematicBridge.

These tests run offline — no WebSocket server, no gRPC, no Docker required.

Key behaviors tested:
  - to_kinematic_snapshot() produces a properly-keyed SimulationSnapshot
  - KinematicBridge delegates correctly and returns the right types
  - Missing joints are filled in with safe defaults
  - Antenna joints default to stiff (compliant=False)
  - RemoteSnapshot → SimulationSnapshot field mapping is correct
"""

import asyncio
import json
import math
import os
import sys
import threading
import time

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

from kinematic_backend import JOINT_DEFS, JointCommand, JointSample, SimulationSnapshot
from mujoco_remote_backend import (
    ConnectionState,
    KinematicBridge,
    MujocoRemoteBackend,
    RemoteJointSample,
    RemoteSnapshot,
)


# ── Helpers ────────────────────────────────────────────────────────────────────

def _make_remote_backend() -> MujocoRemoteBackend:
    """Construct a backend without starting its WebSocket thread."""
    return MujocoRemoteBackend(url="ws://localhost:9999")


def _make_remote_snapshot(**overrides) -> RemoteSnapshot:
    return RemoteSnapshot(**{
        "seq": 1,
        "sim_step": 10,
        "sim_time_s": 0.2,
        "wall_time_ns": time.monotonic_ns(),
        "state": ConnectionState.READY,
        "joints": {},
        **overrides,
    })


def _full_remote_joints() -> dict:
    """Build RemoteJointSample entries for all 21 joints."""
    joints = {}
    for i, (name, uid) in enumerate(JOINT_DEFS):
        joints[name] = RemoteJointSample(
            name=name,
            uid=uid,
            position_rad=float(i) * 0.01,
            velocity_rad_s=0.001,
            effort=0.5,
            compliant=uid not in (33, 34),
        )
    return joints


# ── to_kinematic_snapshot: basic structure ─────────────────────────────────────

class TestToKinematicSnapshotStructure:

    def test_returns_simulation_snapshot(self):
        b = _make_remote_backend()
        snap = b.to_kinematic_snapshot()
        assert isinstance(snap, SimulationSnapshot)

    def test_joints_keyed_by_name(self):
        b = _make_remote_backend()
        b._snapshot = _make_remote_snapshot(joints=_full_remote_joints())
        snap = b.to_kinematic_snapshot()
        for name, _ in JOINT_DEFS:
            assert name in snap.joints, f"{name} missing from snapshot"

    def test_all_21_joints_present(self):
        b = _make_remote_backend()
        b._snapshot = _make_remote_snapshot(joints=_full_remote_joints())
        snap = b.to_kinematic_snapshot()
        assert len(snap.joints) == 21

    def test_joints_are_joint_sample_instances(self):
        b = _make_remote_backend()
        b._snapshot = _make_remote_snapshot(joints=_full_remote_joints())
        snap = b.to_kinematic_snapshot()
        for s in snap.joints.values():
            assert isinstance(s, JointSample)

    def test_snapshot_fields_propagated(self):
        b = _make_remote_backend()
        wt = time.monotonic_ns()
        b._snapshot = _make_remote_snapshot(
            seq=42, sim_step=100, sim_time_s=2.0,
            wall_time_ns=wt, joints=_full_remote_joints(),
        )
        snap = b.to_kinematic_snapshot()
        assert snap.sequence == 42
        assert snap.sim_step == 100
        assert snap.sim_time_s == pytest.approx(2.0)
        assert snap.wall_time_ns == wt


# ── to_kinematic_snapshot: field mapping ─────────────────────────────────────

class TestToKinematicSnapshotFieldMapping:

    def test_position_rad_maps_to_present_position(self):
        b = _make_remote_backend()
        joints = {
            "r_shoulder_pitch": RemoteJointSample(
                name="r_shoulder_pitch", uid=10,
                position_rad=1.234, velocity_rad_s=0.0, effort=0.0,
            )
        }
        b._snapshot = _make_remote_snapshot(joints=joints)
        snap = b.to_kinematic_snapshot()
        assert snap.joints["r_shoulder_pitch"].present_position == pytest.approx(1.234)

    def test_velocity_maps_to_present_speed(self):
        b = _make_remote_backend()
        joints = {
            "r_shoulder_pitch": RemoteJointSample(
                name="r_shoulder_pitch", uid=10,
                position_rad=0.0, velocity_rad_s=0.55, effort=0.0,
            )
        }
        b._snapshot = _make_remote_snapshot(joints=joints)
        snap = b.to_kinematic_snapshot()
        assert snap.joints["r_shoulder_pitch"].present_speed == pytest.approx(0.55)

    def test_effort_maps_to_present_load(self):
        b = _make_remote_backend()
        joints = {
            "r_shoulder_pitch": RemoteJointSample(
                name="r_shoulder_pitch", uid=10,
                position_rad=0.0, velocity_rad_s=0.0, effort=3.7,
            )
        }
        b._snapshot = _make_remote_snapshot(joints=joints)
        snap = b.to_kinematic_snapshot()
        assert snap.joints["r_shoulder_pitch"].present_load == pytest.approx(3.7)

    def test_uid_preserved(self):
        b = _make_remote_backend()
        b._snapshot = _make_remote_snapshot(joints=_full_remote_joints())
        snap = b.to_kinematic_snapshot()
        for name, uid in JOINT_DEFS:
            assert snap.joints[name].uid == uid

    def test_compliant_preserved_from_remote(self):
        b = _make_remote_backend()
        joints = {
            "r_shoulder_pitch": RemoteJointSample(
                name="r_shoulder_pitch", uid=10,
                position_rad=0.0, velocity_rad_s=0.0, effort=0.0,
                compliant=False,
            )
        }
        b._snapshot = _make_remote_snapshot(joints=joints)
        snap = b.to_kinematic_snapshot()
        assert snap.joints["r_shoulder_pitch"].compliant is False

    def test_name_field_set_correctly(self):
        b = _make_remote_backend()
        b._snapshot = _make_remote_snapshot(joints=_full_remote_joints())
        snap = b.to_kinematic_snapshot()
        for name in snap.joints:
            assert snap.joints[name].name == name


# ── to_kinematic_snapshot: missing joint fill-in ─────────────────────────────

class TestToKinematicSnapshotFillIn:

    def test_empty_remote_yields_all_21_defaults(self):
        b = _make_remote_backend()
        b._snapshot = _make_remote_snapshot(joints={})
        snap = b.to_kinematic_snapshot()
        assert len(snap.joints) == 21

    def test_default_positions_are_zero(self):
        b = _make_remote_backend()
        b._snapshot = _make_remote_snapshot(joints={})
        snap = b.to_kinematic_snapshot()
        for s in snap.joints.values():
            assert s.present_position == 0.0

    def test_antenna_joints_default_stiff(self):
        b = _make_remote_backend()
        b._snapshot = _make_remote_snapshot(joints={})
        snap = b.to_kinematic_snapshot()
        assert snap.joints["l_antenna"].compliant is False
        assert snap.joints["r_antenna"].compliant is False

    def test_arm_joints_default_compliant(self):
        b = _make_remote_backend()
        b._snapshot = _make_remote_snapshot(joints={})
        snap = b.to_kinematic_snapshot()
        assert snap.joints["r_shoulder_pitch"].compliant is True
        assert snap.joints["l_gripper"].compliant is True

    def test_partial_report_fills_missing(self):
        """If the server only reports some joints, the rest get safe defaults."""
        b = _make_remote_backend()
        # Only right shoulder pitch is reported
        joints = {
            "r_shoulder_pitch": RemoteJointSample(
                name="r_shoulder_pitch", uid=10,
                position_rad=0.5, velocity_rad_s=0.0, effort=0.0,
            )
        }
        b._snapshot = _make_remote_snapshot(joints=joints)
        snap = b.to_kinematic_snapshot()
        assert len(snap.joints) == 21
        assert snap.joints["r_shoulder_pitch"].present_position == pytest.approx(0.5)
        assert snap.joints["l_shoulder_pitch"].present_position == 0.0


# ── KinematicBridge ────────────────────────────────────────────────────────────

class TestKinematicBridge:

    def test_latest_snapshot_returns_simulation_snapshot(self):
        bridge = KinematicBridge(_make_remote_backend())
        snap = bridge.latest_snapshot()
        assert isinstance(snap, SimulationSnapshot)

    def test_latest_snapshot_has_all_joints(self):
        bridge = KinematicBridge(_make_remote_backend())
        snap = bridge.latest_snapshot()
        expected = {name for name, _ in JOINT_DEFS}
        assert set(snap.joints.keys()) == expected

    def test_uid_by_name_delegates(self):
        bridge = KinematicBridge(_make_remote_backend())
        assert bridge.uid_by_name("r_shoulder_pitch") == 10
        assert bridge.uid_by_name("r_gripper") == 17
        assert bridge.uid_by_name("l_antenna") == 33
        assert bridge.uid_by_name("nonexistent") is None

    def test_submit_command_accepted_without_error(self):
        bridge = KinematicBridge(_make_remote_backend())
        # submit_command must not raise even when not connected
        bridge.submit_command(JointCommand(uid=10, goal_position=1.0))

    def test_snapshot_reflects_remote_state(self):
        backend = _make_remote_backend()
        bridge = KinematicBridge(backend)
        joints = {
            "r_shoulder_pitch": RemoteJointSample(
                name="r_shoulder_pitch", uid=10,
                position_rad=0.7, velocity_rad_s=0.0, effort=0.0,
            )
        }
        backend._snapshot = _make_remote_snapshot(seq=5, joints=joints)
        snap = bridge.latest_snapshot()
        assert snap.sequence == 5
        assert snap.joints["r_shoulder_pitch"].present_position == pytest.approx(0.7)


# ── B1 regression: constructor initializes joint maps and thread ───────────────

class TestConstructorLifecycle:

    def test_constructor_initializes_joint_maps(self):
        b = _make_remote_backend()
        assert hasattr(b, "_uid_to_idx")
        assert hasattr(b, "_idx_to_uid")
        assert len(b._uid_to_idx) == len(JOINT_DEFS)
        assert len(b._idx_to_uid) == len(JOINT_DEFS)

    def test_constructor_initializes_thread_to_none(self):
        b = _make_remote_backend()
        assert b._thread is None

    def test_build_command_works_before_first_reset(self):
        b = _make_remote_backend()
        b._snapshot = _make_remote_snapshot(joints=_full_remote_joints())
        cmd = JointCommand(uid=10, goal_position=0.5)
        target, compliant, speed, torque = b._build_command([cmd])
        assert isinstance(target, list)
        assert len(target) == len(JOINT_DEFS)
        idx = b._uid_to_idx[10]
        assert target[idx] == pytest.approx(0.5)

    def test_request_reset_does_not_replace_thread_handle(self):
        """request_reset() must not overwrite _thread; start() owns that field."""
        b = _make_remote_backend()
        sentinel = object()
        b._thread = sentinel  # type: ignore[assignment]
        b.request_reset()
        assert b._thread is sentinel

    def test_request_reset_sets_pending_reset_flag(self):
        b = _make_remote_backend()
        b.request_reset()
        with b._lock:
            assert b._pending_reset is True

    def test_request_reset_clears_last_target(self):
        b = _make_remote_backend()
        b._last_target = [0.0] * len(JOINT_DEFS)
        b.request_reset()
        with b._lock:
            assert b._last_target is None


# ── Gate 8-D regression: acknowledged reset ────────────────────────────────────

class TestAcknowledgedReset:

    def test_request_reset_returns_event(self):
        import threading
        b = _make_remote_backend()
        result = b.request_reset()
        assert isinstance(result, threading.Event)

    def test_request_reset_generates_unique_id(self):
        b = _make_remote_backend()
        b.request_reset()
        id1 = b._pending_reset_id
        b.request_reset()
        id2 = b._pending_reset_id
        assert id1 is not None and id2 is not None
        assert id1 != id2, "Each reset must generate a unique request_id"

    def test_request_reset_enters_resetting_state(self):
        b = _make_remote_backend()
        b.request_reset()
        with b._lock:
            assert b._conn_state == ConnectionState.RESETTING

    def test_commands_held_during_resetting(self):
        """submit_command during RESETTING must be buffered, not lost."""
        b = _make_remote_backend()
        b.request_reset()
        b.submit_command(JointCommand(uid=10, goal_position=0.5))
        with b._lock:
            # Command should still be in _pending_cmds (not consumed).
            assert len(b._pending_cmds) == 1

    def test_turn_on_on_already_stiff_arm_is_not_deduplicated(self):
        """e1_stage1 README sec 6: an SDK turn_on() that repeats an unchanged
        compliant=False (an already-stiff joint) still queues a new pending
        command here -- submit_command never compares against a prior value,
        so cmd_seq (assigned in _send() from a non-empty _pending_cmds,
        line ~369) advances on the repeat exactly as on a genuine change."""
        b = _make_remote_backend()
        cmd = JointCommand(uid=JOINT_DEFS[0][1], compliant=False)
        b.submit_command(cmd)
        b.submit_command(cmd)
        with b._lock:
            assert len(b._pending_cmds) == 2

    def test_reset_ack_clears_resetting_state(self):
        """Simulating a reset_ack via _ingest_state-equivalent path."""
        b = _make_remote_backend()
        b.request_reset()
        rid = b._pending_reset_id
        # Simulate the _recv handler processing a reset_ack.
        with b._lock:
            if (b._conn_state == ConnectionState.RESETTING
                    and rid == b._pending_reset_id):
                b._conn_state = ConnectionState.READY
                b._pending_reset_id = None
        b._reset_ack_event.set()
        assert b._conn_state == ConnectionState.READY

    def test_wait_for_reset_returns_false_on_timeout(self):
        b = _make_remote_backend()
        b.request_reset()
        # No ack will ever arrive; timeout immediately.
        ok = b.wait_for_reset(timeout=0.01)
        assert ok is False

    def test_wait_for_reset_returns_true_when_event_set(self):
        """A genuine ack sets BOTH _reset_ok and the event -- see the real
        reset_ack handler in _session().  Setting the event alone (what a
        timeout/abort also does) must NOT read as success; see
        test_wait_for_reset_returns_false_on_a_timed_out_abort below."""
        import threading
        b = _make_remote_backend()
        event = b.request_reset()

        def _ack():
            with b._lock:
                b._reset_ok = True
            event.set()

        threading.Timer(0.05, _ack).start()
        ok = b.wait_for_reset(timeout=1.0)
        assert ok is True

    def test_wait_for_reset_returns_false_on_a_timed_out_abort(self):
        """B1: _on_reset_timeout sets the event too (so a waiter never hangs),
        but that must not read as success -- the reset was never confirmed."""
        b = _make_remote_backend()
        b.request_reset()
        threading.Timer(0.05, b._on_reset_timeout).start()
        ok = b.wait_for_reset(timeout=1.0)
        assert ok is False

    def test_ack_timeout_enters_aborted_state(self):
        """_on_reset_timeout must move from RESETTING to ABORTED and signal waiters."""
        b = _make_remote_backend()
        b.request_reset()
        b._on_reset_timeout()
        assert b._conn_state == ConnectionState.ABORTED
        assert b._reset_ok is False
        # Event must be set so callers don't hang.
        assert b._reset_ack_event.is_set()

    def test_ack_timeout_ignores_a_stale_request_id(self):
        """B1: a timer scheduled for an earlier reset (e.g. one a reconnect
        or a later reset already resolved) must not abort a different,
        still-pending reset it was never scheduled for."""
        b = _make_remote_backend()
        b.request_reset()
        stale_rid = "not-the-current-request"
        b._on_reset_timeout(stale_rid)
        assert b._conn_state == ConnectionState.RESETTING
        assert b._awaiting_reset is True
        assert not b._reset_ack_event.is_set()

    def test_ack_timeout_ignores_reset_already_settled(self):
        """B1: once a reset has already been acked (or a later one started),
        a stale timer for it must be a no-op, not a spurious abort."""
        b = _make_remote_backend()
        b.request_reset()
        rid = b._pending_reset_id
        with b._lock:
            b._pending_reset_id = None    # simulate the real ack handler
            b._awaiting_reset = False
            b._reset_ok = True
            b._conn_state = ConnectionState.READY
        b._on_reset_timeout(rid)
        assert b._conn_state == ConnectionState.READY
        assert b._reset_ok is True

    def test_second_reset_clears_previous_event(self):
        b = _make_remote_backend()
        e1 = b.request_reset()
        e1.set()    # pretend first ack arrived
        e2 = b.request_reset()
        # The second reset must return a fresh (unset) event.
        assert not e2.is_set()

    def test_request_reset_drops_already_queued_commands(self):
        """B2: a command still in _pending_cmds when a reset is requested
        belongs to the pre-reset baseline and must not survive to be
        replayed onto the post-reset one."""
        b = _make_remote_backend()
        b.submit_command(JointCommand(uid=10, goal_position=0.5))
        with b._lock:
            assert len(b._pending_cmds) == 1
        b.request_reset()
        with b._lock:
            assert b._pending_cmds == []


# ── R12-605: zoom forwarding ───────────────────────────────────────────────────

class TestRequestZoom:
    """The container-side half of zoom.

    Before this existed, FakeCameraService stored the SDK's zoom level and
    dropped it — the native renderer never heard about it, so `reachy.left_camera`
    zoom calls silently did nothing over the Docker bridge.  These cover the
    queueing contract; that the level actually changes cam_fovy is the native
    server's job and is tested in tests/unit/test_zoom.py.
    """

    def test_pending_zoom_starts_empty(self):
        b = _make_remote_backend()
        assert b._pending_zoom is None

    def test_request_zoom_queues_level(self):
        b = _make_remote_backend()
        b.request_zoom("in")
        with b._lock:
            assert b._pending_zoom == "in"

    def test_request_zoom_normalises_case_and_whitespace(self):
        """The protobuf enum names are upper-case; the native side wants lower."""
        b = _make_remote_backend()
        b.request_zoom("  OUT ")
        with b._lock:
            assert b._pending_zoom == "out"

    def test_request_zoom_keeps_only_the_last_level(self):
        """A lens has no queue — a client that flips levels wants the final one."""
        b = _make_remote_backend()
        b.request_zoom("in")
        b.request_zoom("out")
        b.request_zoom("inter")
        with b._lock:
            assert b._pending_zoom == "inter"

    def test_request_zoom_does_not_touch_joint_commands(self):
        """Zoom must not ride on the joint path: it is sent even with no motion."""
        b = _make_remote_backend()
        b.request_zoom("in")
        with b._lock:
            assert b._pending_cmds == []
            assert b._pending_reset is False

    def test_request_zoom_accepts_unknown_level_without_raising(self):
        """Validation belongs to the native server, which owns ZoomLevel.

        Rejecting here too would give two sources of truth that could disagree;
        the native side logs and ignores a level it does not recognise.
        """
        b = _make_remote_backend()
        b.request_zoom("telephoto")
        with b._lock:
            assert b._pending_zoom == "telephoto"


# ── Gate 8-A: live lifecycle test against a stub WebSocket server ──────────────

try:
    import websockets as _ws_avail
    _WEBSOCKETS_AVAILABLE = True
except ImportError:
    _WEBSOCKETS_AVAILABLE = False


@pytest.mark.skipif(not _WEBSOCKETS_AVAILABLE, reason="websockets not installed")
class TestBackendLifecycle:
    """start → reset round-trip → stop against a minimal in-process WS stub."""

    def _run_stub_server(self, host: str, port: int, stop_event: threading.Event) -> None:
        """Minimal WS server: hello_ack, emits reset_ack, handles heartbeat."""
        async def _handler(ws):
            raw = await ws.recv()
            msg = json.loads(raw)
            assert msg.get("type") == "hello"
            await ws.send(json.dumps({
                "type": "hello_ack",
                "sim_fps": 500,
                "camera_fps": 15,
                "num_joints": 21,
            }))
            # Wait for a reset request and echo it back.
            async for raw in ws:
                msg = json.loads(raw)
                mtype = msg.get("type")
                if mtype == "reset":
                    await ws.send(json.dumps({
                        "type": "reset_ack",
                        "request_id": msg.get("request_id", ""),
                        "sim_step": 1,
                        "scene_revision": "initial",
                    }))
                elif mtype in ("heartbeat", "heartbeat_ack", "joint_command"):
                    pass   # ignore during test
                else:
                    break

        import websockets as ws_mod

        async def _serve():
            async with ws_mod.serve(_handler, host, port):
                await asyncio.get_event_loop().run_in_executor(
                    None, stop_event.wait
                )

        loop = asyncio.new_event_loop()
        loop.run_until_complete(_serve())
        loop.close()

    def test_start_reset_stop(self):
        """Backend thread starts, performs an acknowledged reset, and stops cleanly."""
        import socket, random
        # Find a free port.
        port = random.randint(18000, 19999)
        host = "127.0.0.1"

        stop_event = threading.Event()
        server_thread = threading.Thread(
            target=self._run_stub_server,
            args=(host, port, stop_event),
            daemon=True,
        )
        server_thread.start()
        time.sleep(0.1)   # let server start

        backend = MujocoRemoteBackend(url=f"ws://{host}:{port}")
        backend.start()
        time.sleep(0.3)   # wait for READY

        assert backend.connection_state == ConnectionState.READY

        event = backend.request_reset()
        ok = backend.wait_for_reset(timeout=3.0)
        assert ok, "Reset ack was not received within timeout"
        assert backend.connection_state == ConnectionState.READY

        backend.stop()
        stop_event.set()
        assert backend._thread is not None
        # Thread should have joined (stop() joins with 3 s timeout).
        backend._thread.join(timeout=1.0)
        assert not backend._thread.is_alive(), "Backend thread did not stop cleanly"


@pytest.mark.skipif(not _WEBSOCKETS_AVAILABLE, reason="websockets not installed")
class TestResetRefusalUnderStateTraffic:
    """PR #141 review, B1: a real reset can be refused (`control_held`, while
    an execution lease is held) and the native server keeps streaming state
    throughout -- it does not stop just because a reset is pending. Runs
    through the real websocket session and the real reset_watcher module
    (not a fake), the same two halves probe_wedge_e2e.py exercised to find
    the bug: a timeout gated on _conn_state == RESETTING never fired (state
    traffic had already flipped it to READY), so _awaiting_reset stayed True
    forever, nothing ever re-seeded, and every later command was held in
    _pending_cmds without bound -- and reset_watcher published a success ack
    for a reset that never happened.
    """

    def _run_refusing_stub(self, host: str, port: int, stop_event: threading.Event,
                            refuse: threading.Event) -> None:
        """hello_ack, then 50 Hz `state` traffic that never stops, and a
        `reset` that is refused (error, no ack) while `refuse` is set."""
        import websockets as ws_mod

        async def _handler(ws):
            raw = await ws.recv()
            msg = json.loads(raw)
            assert msg.get("type") == "hello"
            await ws.send(json.dumps({
                "type": "hello_ack", "sim_fps": 500, "camera_fps": 15, "num_joints": 21,
            }))

            async def _stream_states():
                step = 0
                try:
                    while True:
                        await asyncio.sleep(0.02)
                        step += 1
                        await ws.send(json.dumps({
                            "type": "state", "seq": step, "sim_step": step,
                            "sim_time_s": step * 0.02,
                            "joints": [{"name": n, "uid": u, "position_rad": 0.0,
                                        "velocity_rad_s": 0.0, "effort": 0.0,
                                        "compliant": False}
                                       for n, u in JOINT_DEFS],
                        }))
                except Exception:
                    pass

            streamer = asyncio.ensure_future(_stream_states())
            try:
                async for raw in ws:
                    msg = json.loads(raw)
                    mtype = msg.get("type")
                    if mtype == "reset":
                        if refuse.is_set():
                            await ws.send(json.dumps({
                                "type": "error", "code": "control_held",
                                "message": "execution lease held",
                            }))
                        else:
                            await ws.send(json.dumps({
                                "type": "reset_ack",
                                "request_id": msg.get("request_id", ""),
                                "sim_step": 0, "scene_revision": "stub",
                            }))
                    elif mtype in ("heartbeat", "heartbeat_ack", "joint_command"):
                        pass
            finally:
                streamer.cancel()

        async def _serve():
            async with ws_mod.serve(_handler, host, port):
                await asyncio.get_event_loop().run_in_executor(None, stop_event.wait)

        loop = asyncio.new_event_loop()
        loop.run_until_complete(_serve())
        loop.close()

    def test_refused_reset_does_not_wedge_commands_or_falsely_ack(self, tmp_path):
        import random
        import reset_watcher as rw

        port = random.randint(19000, 20999)
        host = "127.0.0.1"
        stop_event = threading.Event()
        refuse = threading.Event()
        refuse.set()
        server_thread = threading.Thread(
            target=self._run_refusing_stub, args=(host, port, stop_event, refuse),
            daemon=True,
        )
        server_thread.start()
        time.sleep(0.1)

        backend = MujocoRemoteBackend(url=f"ws://{host}:{port}")
        backend._reset_timeout = 0.3   # keep the test fast
        backend.start()
        time.sleep(0.3)
        assert backend.connection_state == ConnectionState.READY
        try:
            req = tmp_path / "reset_request"
            ack = tmp_path / "reset_ack"
            req.write_text("7")

            result = rw.reset_watcher_step(backend, req, ack)

            assert result == "7"
            assert not ack.exists(), \
                "a refused reset must not publish a success ack"
            # The timeout fired and settled the reset as failed.  ABORTED
            # itself is transient here: the stub's 50 Hz state traffic sets
            # READY again on the next state (`_ingest_state`), so asserting the
            # connection state raced that state under load (#224, seen in the
            # container: READY one state after the abort).
            with backend._lock:
                assert backend._reset_ok is False
                assert backend._pending_reset_id is None

            # Commands submitted after the refusal must not be held forever:
            # the next state re-seeds the baseline once _awaiting_reset is
            # cleared, and _send drains _pending_cmds on its next tick.
            backend.submit_command(JointCommand(uid=10, goal_position=0.3))

            def _drained():
                with backend._lock:
                    return len(backend._pending_cmds) == 0 and backend._last_target is not None
            deadline = time.monotonic() + 3.0
            while time.monotonic() < deadline and not _drained():
                time.sleep(0.02)
            assert _drained(), "commands stayed queued without bound after the refused reset"

            # A subsequent, unrefused reset must succeed and publish its ack.
            refuse.clear()
            req.write_text("8")
            result2 = rw.reset_watcher_step(backend, req, ack)
            assert result2 == "8"
            assert ack.read_text() == "8"
        finally:
            backend.stop()
            stop_event.set()
            server_thread.join(timeout=2.0)


@pytest.mark.skipif(not _WEBSOCKETS_AVAILABLE, reason="websockets not installed")
class TestResetAckStateOrdering:
    """N1 (PR #141 re-review, 2026-09-24): a genuine reset_ack must confirm
    the reset whichever order it races the first post-reset state in.

    native_mujoco/server.py queues states and acks on separate queues and
    drains state first every tick, so a state can legitimately reach the
    bridge before its own reset's ack -- the two are not ordered relative
    to each other.  The B1 fix matched a genuine ack on
    `_awaiting_reset and req_id == _pending_reset_id`, but the first
    post-reset state runs `_seed_locked`, which clears `_awaiting_reset` on
    its own.  So whenever the state won the race, the genuine ack that
    followed fell into the "Unexpected reset_ack" branch, `_reset_ok`
    stayed `None` forever, and `wait_for_reset()` reported failure for a
    reset that actually succeeded.

    Each stub below sends the SAME two messages (a post-reset `state` with
    a restarted sim_step, and the matching `reset_ack`) in a different
    order/timing.  All three orderings must confirm the reset identically.
    """

    def _run_ordering_stub(self, host: str, port: int, stop_event: threading.Event,
                            order: str, ack_delay_s: float = 0.0) -> None:
        import websockets as ws_mod

        async def _handler(ws):
            raw = await ws.recv()
            msg = json.loads(raw)
            assert msg.get("type") == "hello"
            await ws.send(json.dumps({
                "type": "hello_ack", "sim_fps": 500, "camera_fps": 15, "num_joints": 21,
            }))

            def _state(step):
                return json.dumps({
                    "type": "state", "seq": step, "sim_step": step,
                    "sim_time_s": step * 0.02,
                    "joints": [{"name": n, "uid": u, "position_rad": 0.0,
                                "velocity_rad_s": 0.0, "effort": 0.0,
                                "compliant": False}
                               for n, u in JOINT_DEFS],
                })

            def _ack(req_id, step):
                return json.dumps({
                    "type": "reset_ack", "request_id": req_id,
                    "sim_step": step, "scene_revision": "stub",
                })

            # A pre-reset state with a nonzero sim_step, so the post-reset
            # state (sim_step=0) below is a genuine "restart" by
            # _track_goals_locked's own check (sim_step <= last_sim_step).
            await ws.send(_state(10))

            async for raw in ws:
                msg = json.loads(raw)
                mtype = msg.get("type")
                if mtype == "reset":
                    req_id = msg.get("request_id", "")
                    if order == "ack_before_state":
                        await ws.send(_ack(req_id, 0))
                        await ws.send(_state(0))
                    elif order == "state_before_ack":
                        await ws.send(_state(0))
                        await ws.send(_ack(req_id, 0))
                    elif order == "delayed_ack":
                        # The 50 Hz step-drop state lands first...
                        await ws.send(_state(0))
                        # ...and the genuine ack follows ~30 ms later --
                        # well inside the reset timeout, but after
                        # _seed_locked has already cleared _awaiting_reset.
                        await asyncio.sleep(ack_delay_s)
                        await ws.send(_ack(req_id, 0))
                elif mtype in ("heartbeat", "heartbeat_ack", "joint_command"):
                    pass

        async def _serve():
            async with ws_mod.serve(_handler, host, port):
                await asyncio.get_event_loop().run_in_executor(None, stop_event.wait)

        loop = asyncio.new_event_loop()
        loop.run_until_complete(_serve())
        loop.close()

    def _run(self, order: str, ack_delay_s: float = 0.0):
        import random
        port = random.randint(21000, 22999)
        host = "127.0.0.1"
        stop_event = threading.Event()
        server_thread = threading.Thread(
            target=self._run_ordering_stub,
            args=(host, port, stop_event, order, ack_delay_s),
            daemon=True,
        )
        server_thread.start()
        time.sleep(0.1)

        backend = MujocoRemoteBackend(url=f"ws://{host}:{port}")
        backend.start()
        time.sleep(0.2)
        try:
            assert backend.connection_state == ConnectionState.READY
            backend.request_reset()
            ok = backend.wait_for_reset(timeout=3.0)
            state = backend.connection_state
        finally:
            backend.stop()
            stop_event.set()
            server_thread.join(timeout=2.0)
        return ok, state

    def test_ack_before_state_confirms_reset(self):
        """Baseline ordering: the ack arrives before the post-reset state."""
        ok, state = self._run("ack_before_state")
        assert ok, "a genuine ack-before-state reset must be confirmed"
        assert state == ConnectionState.READY

    def test_state_before_ack_still_confirms_reset(self):
        """N1: the post-reset state seeds the baseline (clearing
        _awaiting_reset) before its own reset_ack arrives.  The ack must
        still confirm success -- it is matched on _pending_reset_id alone,
        not on _awaiting_reset."""
        ok, state = self._run("state_before_ack")
        assert ok, "a genuine reset must be confirmed even when its state wins the race"
        assert state == ConnectionState.READY

    def test_ack_30ms_after_the_step_drop_still_confirms_reset(self):
        """N1's exact reproduction from the PR #141 re-review's probe: the
        50 Hz step-drop state lands first, and the ack follows ~30 ms
        later."""
        ok, state = self._run("delayed_ack", ack_delay_s=0.03)
        assert ok, "a reset ack delayed 30ms behind its step-drop must still be confirmed"
        assert state == ConnectionState.READY


@pytest.mark.skipif(not _WEBSOCKETS_AVAILABLE, reason="websockets not installed")
class TestResetAckCrossRequestIsolation:
    """Issue #142 (NB1, PR #141 re-review): only a MATCHED reset_ack may wake
    a waiter (see `if matched: self._reset_ack_event.set()` in `_session()`).
    An unmatched one -- a duplicate of an earlier, already-acked request, or
    one superseded by a newer pending request -- must fall through to the
    "Unexpected reset_ack" branch and never fire the event for whichever
    reset is pending NOW. Reverting that `if matched:` guard (mutant 1: set
    the event on every reset_ack) is exactly the regression these two tests
    catch: the committed suite passed with it reverted before this file
    existed.
    """

    def _run_duplicate_ack_stub(self, host: str, port: int, stop_event: threading.Event,
                                 resend_delay_s: float) -> None:
        """hello_ack, then: 1st `reset` gets a real ack immediately; 2nd
        `reset` gets a RESEND of the 1st request's (now stale) ack first,
        and its own genuine ack only after `resend_delay_s`."""
        import websockets as ws_mod

        async def _handler(ws):
            raw = await ws.recv()
            msg = json.loads(raw)
            assert msg.get("type") == "hello"
            await ws.send(json.dumps({
                "type": "hello_ack", "sim_fps": 500, "camera_fps": 15, "num_joints": 21,
            }))

            def _ack(req_id, step):
                return json.dumps({
                    "type": "reset_ack", "request_id": req_id,
                    "sim_step": step, "scene_revision": "stub",
                })

            first_id = None
            async for raw in ws:
                msg = json.loads(raw)
                mtype = msg.get("type")
                if mtype == "reset":
                    req_id = msg.get("request_id", "")
                    if first_id is None:
                        first_id = req_id
                        await ws.send(_ack(req_id, 0))
                    else:
                        await ws.send(_ack(first_id, 0))          # duplicate, stale
                        await asyncio.sleep(resend_delay_s)
                        await ws.send(_ack(req_id, 0))             # genuine, current
                elif mtype in ("heartbeat", "heartbeat_ack", "joint_command"):
                    pass

        async def _serve():
            async with ws_mod.serve(_handler, host, port):
                await asyncio.get_event_loop().run_in_executor(None, stop_event.wait)

        loop = asyncio.new_event_loop()
        loop.run_until_complete(_serve())
        loop.close()

    def test_duplicate_ack_does_not_wake_a_later_pending_reset(self):
        import random
        port = random.randint(23000, 24999)
        host = "127.0.0.1"
        stop_event = threading.Event()
        server_thread = threading.Thread(
            target=self._run_duplicate_ack_stub, args=(host, port, stop_event, 0.15),
            daemon=True,
        )
        server_thread.start()
        time.sleep(0.1)

        backend = MujocoRemoteBackend(url=f"ws://{host}:{port}")
        backend.start()
        time.sleep(0.2)
        try:
            assert backend.connection_state == ConnectionState.READY

            backend.request_reset()                    # A
            assert backend.wait_for_reset(timeout=3.0) is True

            event_b = backend.request_reset()           # B
            time.sleep(0.05)   # well before resend_delay_s (0.15s)
            assert not event_b.is_set(), \
                "a duplicate ack for the superseded request A must not wake B's waiter"
            ok = backend.wait_for_reset(timeout=3.0)
            assert ok is True, "B's own genuine ack must still confirm the reset"
        finally:
            backend.stop()
            stop_event.set()
            server_thread.join(timeout=2.0)

    def _run_superseded_ack_stub(self, host: str, port: int, stop_event: threading.Event,
                                  a_ack_delay_s: float, b_ack_delay_s: float) -> None:
        """A pre-reset baseline state, then: the 1st `reset`'s (A) genuine
        ack is delayed; the 2nd `reset`'s (B) post-reset state is sent
        BEFORE B's own (also delayed, but sooner-scheduled-to-land-later)
        ack -- so A's stale ack lands while B is the pending request."""
        import websockets as ws_mod

        async def _handler(ws):
            raw = await ws.recv()
            msg = json.loads(raw)
            assert msg.get("type") == "hello"
            await ws.send(json.dumps({
                "type": "hello_ack", "sim_fps": 500, "camera_fps": 15, "num_joints": 21,
            }))

            def _state(step):
                return json.dumps({
                    "type": "state", "seq": step, "sim_step": step,
                    "sim_time_s": step * 0.02,
                    "joints": [{"name": n, "uid": u, "position_rad": 0.0,
                                "velocity_rad_s": 0.0, "effort": 0.0,
                                "compliant": False}
                               for n, u in JOINT_DEFS],
                })

            def _ack(req_id, step):
                return json.dumps({
                    "type": "reset_ack", "request_id": req_id,
                    "sim_step": step, "scene_revision": "stub",
                })

            async def _delayed_send(payload, delay):
                await asyncio.sleep(delay)
                await ws.send(payload)

            await ws.send(_state(10))   # pre-reset baseline: makes sim_step=0 below a restart

            pending = []
            async for raw in ws:
                msg = json.loads(raw)
                mtype = msg.get("type")
                if mtype == "reset":
                    req_id = msg.get("request_id", "")
                    if not pending:
                        pending.append(req_id)
                        asyncio.ensure_future(_delayed_send(_ack(req_id, 0), a_ack_delay_s))
                    else:
                        await ws.send(_state(0))
                        asyncio.ensure_future(_delayed_send(_ack(req_id, 0), b_ack_delay_s))
                elif mtype in ("heartbeat", "heartbeat_ack", "joint_command"):
                    pass

        async def _serve():
            async with ws_mod.serve(_handler, host, port):
                await asyncio.get_event_loop().run_in_executor(None, stop_event.wait)

        loop = asyncio.new_event_loop()
        loop.run_until_complete(_serve())
        loop.close()

    def test_superseded_ack_does_not_wake_the_newer_pending_reset(self):
        import random
        port = random.randint(25000, 26999)
        host = "127.0.0.1"
        stop_event = threading.Event()
        server_thread = threading.Thread(
            target=self._run_superseded_ack_stub,
            args=(host, port, stop_event, 0.35, 0.5),
            daemon=True,
        )
        server_thread.start()
        time.sleep(0.1)

        backend = MujocoRemoteBackend(url=f"ws://{host}:{port}")
        backend.start()
        time.sleep(0.2)
        try:
            assert backend.connection_state == ConnectionState.READY

            backend.request_reset()               # A: its genuine ack lands at ~0.35s
            time.sleep(0.05)
            event_b = backend.request_reset()      # B supersedes A before A is acked

            # By 0.5s: A's stale ack (~0.35s after A) and B's post-reset
            # state (sent immediately on receipt) have both landed; B's own
            # ack (~0.5s after B) has not.  Neither of the first two may
            # wake B's waiter.
            time.sleep(0.45)
            assert not event_b.is_set(), "A's superseded ack must not wake B's waiter"

            ok = backend.wait_for_reset(timeout=3.0)
            assert ok is True, "B's own genuine ack must still confirm the reset"
        finally:
            backend.stop()
            stop_event.set()
            server_thread.join(timeout=2.0)


@pytest.mark.skipif(not _WEBSOCKETS_AVAILABLE, reason="websockets not installed")
class TestResetTimeoutAfterLostAck:
    """Issue #142 (NB1, PR #141 re-review): a genuine reset whose post-reset
    state arrives (clearing `_awaiting_reset` via `_seed_locked`) but whose
    `reset_ack` is then lost outright must still settle to a bounded
    failure. `_on_reset_timeout` is gated on `_pending_reset_id` alone (see
    mujoco_remote_backend.py); re-adding `self._awaiting_reset and` to that
    gate (mutant 2) makes it a permanent no-op once the state has already
    cleared `_awaiting_reset` -- exactly this scenario -- so `_reset_ok`
    never settles and `_pending_reset_id` is never cleared.
    """

    def _run_lost_ack_stub(self, host: str, port: int, stop_event: threading.Event) -> None:
        """hello_ack, a pre-reset baseline state, then on `reset` sends only
        the post-reset (step-drop) state -- no reset_ack, ever."""
        import websockets as ws_mod

        async def _handler(ws):
            raw = await ws.recv()
            msg = json.loads(raw)
            assert msg.get("type") == "hello"
            await ws.send(json.dumps({
                "type": "hello_ack", "sim_fps": 500, "camera_fps": 15, "num_joints": 21,
            }))

            def _state(step):
                return json.dumps({
                    "type": "state", "seq": step, "sim_step": step,
                    "sim_time_s": step * 0.02,
                    "joints": [{"name": n, "uid": u, "position_rad": 0.0,
                                "velocity_rad_s": 0.0, "effort": 0.0,
                                "compliant": False}
                               for n, u in JOINT_DEFS],
                })

            await ws.send(_state(10))
            async for raw in ws:
                msg = json.loads(raw)
                mtype = msg.get("type")
                if mtype == "reset":
                    await ws.send(_state(0))   # genuine step drop; ack never sent
                elif mtype in ("heartbeat", "heartbeat_ack", "joint_command"):
                    pass

        async def _serve():
            async with ws_mod.serve(_handler, host, port):
                await asyncio.get_event_loop().run_in_executor(None, stop_event.wait)

        loop = asyncio.new_event_loop()
        loop.run_until_complete(_serve())
        loop.close()

    def test_post_reset_state_with_no_ack_times_out(self):
        import random
        port = random.randint(27000, 28999)
        host = "127.0.0.1"
        stop_event = threading.Event()
        server_thread = threading.Thread(
            target=self._run_lost_ack_stub, args=(host, port, stop_event),
            daemon=True,
        )
        server_thread.start()
        time.sleep(0.1)

        backend = MujocoRemoteBackend(url=f"ws://{host}:{port}")
        backend._reset_timeout = 0.3   # keep the test fast; the watcher's own bound is 6s
        backend.start()
        time.sleep(0.2)
        try:
            assert backend.connection_state == ConnectionState.READY

            backend.request_reset()
            started = time.monotonic()
            ok = backend.wait_for_reset(timeout=2.0)
            elapsed = time.monotonic() - started

            assert ok is False
            assert elapsed < 1.0, \
                "must settle within _reset_timeout (0.3s), well before the watcher's 6s bound"
            with backend._lock:
                assert backend._pending_reset_id is None
                assert backend._reset_ok is False

            # Commands keep flowing on the post-reset baseline.
            backend.submit_command(JointCommand(uid=10, goal_position=0.3))

            def _drained():
                with backend._lock:
                    return len(backend._pending_cmds) == 0 and backend._last_target is not None
            deadline = time.monotonic() + 3.0
            while time.monotonic() < deadline and not _drained():
                time.sleep(0.02)
            assert _drained(), "commands stayed queued without bound after the lost ack"
        finally:
            backend.stop()
            stop_event.set()
            server_thread.join(timeout=2.0)


# ── #40: frame-source sidecar ───────────────────────────────────────────────────

class TestCameraFrameMeta:
    """A hardcoded backend: "fixture" in /status lied whenever the active
    backend was mujoco-remote. _ingest_camera_frame must name itself in the
    shared sidecar every time it actually writes a frame, the same contract
    camera_fixture.frame_file_writer keeps for the fixture backend."""

    def test_ingesting_a_frame_writes_the_meta_sidecar(self, tmp_path, monkeypatch):
        import base64
        import mujoco_remote_backend as mrb

        left = tmp_path / "left.jpg"
        right = tmp_path / "right.jpg"
        meta = tmp_path / "meta.json"
        monkeypatch.setattr(mrb, "_LEFT_JPG", left)
        monkeypatch.setattr(mrb, "_RIGHT_JPG", right)
        monkeypatch.setattr(mrb, "_FRAME_META", meta)

        b = _make_remote_backend()
        b._ingest_camera_frame({
            "camera": "left_camera",
            "jpeg_b64": base64.b64encode(b"fake-jpeg-bytes").decode(),
        })

        assert left.read_bytes() == b"fake-jpeg-bytes"
        assert not meta.with_suffix(".tmp").exists(), "tmp file leaked"
        recorded = json.loads(meta.read_text())
        assert recorded["backend"] == "mujoco-remote"
        assert recorded["wall_time_ns"] > 0

    def test_an_unrecognised_camera_name_writes_no_meta(self, tmp_path, monkeypatch):
        """A garbled or future camera name must not claim the backend is live
        when nothing was actually written to either frame file."""
        import base64
        import mujoco_remote_backend as mrb

        meta = tmp_path / "meta.json"
        monkeypatch.setattr(mrb, "_LEFT_JPG", tmp_path / "left.jpg")
        monkeypatch.setattr(mrb, "_RIGHT_JPG", tmp_path / "right.jpg")
        monkeypatch.setattr(mrb, "_FRAME_META", meta)

        b = _make_remote_backend()
        b._ingest_camera_frame({
            "camera": "rear_camera",
            "jpeg_b64": base64.b64encode(b"fake").decode(),
        })

        assert not meta.exists()


class TestIngestStateToleratesContacts:
    """E1 readiness (assignment 2026-09-14, work item 4): the state stream
    gained a `contacts` key (native_mujoco.protocol.State). `_ingest_state`
    must ingest a state carrying it unchanged -- it only ever reads known
    keys via `msg.get(...)`, so an unrecognised key (this one, or any
    future one) is silently ignored, never a KeyError or a schema
    mismatch."""

    def test_state_with_contacts_key_ingests_without_error(self):
        b = _make_remote_backend()
        b._ingest_state({
            "seq": 5, "sim_step": 100, "sim_time_s": 0.2,
            "scene_revision": "r1", "joints": [], "force_sensors": [],
            "grippers": [], "objects": [], "interactive": [],
            "contacts": [{"arm_geom": "r_finger_col", "object_id": "foam_block",
                         "steps": 2, "max_normal_force_n": 1.0,
                         "min_dist_m": -0.001, "first_sim_step": 99,
                         "last_sim_step": 100, "pos_at_max_force": [0, 0, 0]}],
        })
        assert b._snapshot.seq == 5
        assert b._snapshot.sim_step == 100

    def test_state_without_contacts_key_still_ingests(self):
        """A state from BEFORE this field existed must still work -- the
        bridge never requires it."""
        b = _make_remote_backend()
        b._ingest_state({
            "seq": 1, "sim_step": 1, "sim_time_s": 0.0,
            "scene_revision": "r1", "joints": [],
        })
        assert b._snapshot.seq == 1
