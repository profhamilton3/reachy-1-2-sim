"""Read-only WebSocket link from the command panel to the native simulator (#50).

WHY THE PANEL NEEDS ITS OWN CLIENT
----------------------------------
`/scene` serves the scene *file*: grid cells and placeable ids, no tags and no
live poses.  A planner reading only that cannot tell a can sitting on r2c2 from
one parked on the floor in the pool, which is exactly the distinction "put the
recycle item in the bin" turns on.  The authoritative answer is in the `state`
messages the simulator pushes, so the coordinator subscribes to them.

WHY A SECOND CLIENT IS SAFE
---------------------------
`native_mujoco/server.py` keeps one state, frame, and place_ack queue PER
CONNECTION, after a measured bug where a shared queue split the stream between
clients and delivered one client's placement ack to another.  So this link
takes nothing away from the browser panel's own socket.

WHAT IT IS ALLOWED TO SEND
--------------------------
`hello`, `heartbeat_ack`, the two execution-lease messages, `capture_stereo`
(#215, also with grading "swept" for the recovery look, #213),
`monitor_contacts` (#213) and `rollout` (#248) — nothing else.

Never `place_object`: that teleports scene state, it is scene setup rather than
a grasp, and using it to report task success is the specific false claim the
design brief forbids.  No `joint_command`, no `reset`, no `pause`, no
`scene_load` either.  Nothing here moves anything or edits the scene.

`acquire_control` / `release_control` (issue #51) are the exception, and they
are not motion: they ask the SERVER to refuse everyone else's scene edits while
a task runs.  The lease names a separate `motion_client_id` — the SDK bridge —
precisely because this link does not do the moving.

`capture_stereo` (#215) is read-only too: it asks the server for one stereo pair
from a single sim step, with a few world points graded against the simulator's
own depth and segmentation.  It moves nothing, edits nothing and never advances
the simulation; the server serves it on its render thread, at the next camera
tick, and answers this connection only.  The result is truth used to GRADE a
motion (`input_source: sim_truth`), never to plan or aim one.

`monitor_contacts` (#213) is read-only as well: it starts, reads and stops THIS
connection's contact window (arm/support and arm/object pairs with per-pair
normal force), the runtime monitor of a recovery flight.  It moves nothing and
never advances the simulation; the reply is `input_source: sim_truth` and feeds
the flight's stop decision as its monitor (§2.5) and nothing else.

`rollout` (#248) is read-only too: the server copies its state between two steps
and steps the COPY on a worker thread, flying a recovery candidate's first legs
there; the live simulation is not stepped.  The reply (contact windows in the
monitor's shape) is `input_source: sim_truth` and feeds the recovery's refusal
and ranking.

HEARTBEATS ARE NOT OPTIONAL
---------------------------
The server drops any client it has not heard from within 6 s (`_HB_DEADLINE`).
A link that only listened would go silent, be dropped, and leave the planner
reading a snapshot that stopped updating — with nothing saying so.  That exact
bug already cost the browser panel its socket once.  This answers every
heartbeat, and treats a snapshot older than `stale_after_s` as not live.
"""

from __future__ import annotations

import asyncio
import json
import math
import os
import queue
import uuid
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Dict, Optional, Tuple

#: Where the simulator is.  In the compatibility container the sim runs on the
#: HOST, so this is `host.docker.internal` and never `localhost` — the same
#: variable docker-compose already hands the mujoco-remote backend.
DEFAULT_URL = os.environ.get("REACHY_SIM_MUJOCO_URL", "ws://127.0.0.1:8765")

PROTOCOL_VERSION = 1
_CLIENT_ID = "command-panel"
_RECONNECT_DELAY_S = 2.0
_HELLO_TIMEOUT_S = 5.0
#: A snapshot older than this is not "live" any more.  The server pushes state
#: at roughly 30 Hz, so two seconds is many missed frames, not a slow tick.
STALE_AFTER_S = 2.0

Vec3 = Tuple[float, float, float]


@dataclass(frozen=True)
class SimSnapshot:
    """One coherent view of the simulated world.

    Immutable, and replaced wholesale rather than mutated, so a planner that
    grabbed a snapshot reasons over one instant even while the next arrives.
    """

    sim_step: int = 0
    sim_time_s: float = 0.0
    scene_revision: str = ""
    seq: int = 0
    objects: Dict[str, Vec3] = field(default_factory=dict)
    received_at: float = 0.0            # time.monotonic() when ingested
    dropped_objects: Tuple[str, ...] = ()   # ids whose pose was not finite
    #: Orientation, [w, x, y, z], for the objects in ``objects`` that carried a
    #: finite one (#55: a grasp that closes on two faces needs to know which
    #: way the faces point).  Absent ids have no orientation, not identity.
    quats: Dict[str, Tuple[float, float, float, float]] = field(default_factory=dict)
    #: The state's gripper block by side: ``grip_force_n`` (pad normal force
    #: against anything non-robot) and ``grasping``.  Contact feedback for a
    #: grasp in progress; NOT a full contact feed -- arm links are not in it.
    grippers: Dict[str, Dict[str, Any]] = field(default_factory=dict)

    def age_s(self) -> float:
        return max(0.0, time.monotonic() - self.received_at)


class SimLink:
    """Background asyncio client that keeps the latest `state` message.

    Follows the pattern already established by `mujoco_remote_backend.py`: one
    thread owning one event loop, manual heartbeats, and reconnect on loss.
    It is deliberately much smaller — no commands, no camera frames, no file
    writes, no reset handling.
    """

    def __init__(self, url: str = "", *, stale_after_s: float = STALE_AFTER_S) -> None:
        self.url = url or DEFAULT_URL
        self._stale_after = stale_after_s
        self._lock = threading.Lock()
        #: Notified on every ingested state, so a forwarder waits instead of polling.
        self._fresh = threading.Condition(self._lock)
        self._snapshot: Optional[SimSnapshot] = None
        # never_started|connecting|connected|unavailable|stopped.  The first
        # value matters: the request that lazily builds the panel also starts
        # this link, and asking for the status in that same request must not
        # report "stopped" for a link that is about to come up.
        self._state = "never_started"
        self._detail = ""
        self._thread: Optional[threading.Thread] = None
        self._stop = threading.Event()
        self._loop: Optional[asyncio.AbstractEventLoop] = None
        # Live socket and outstanding lease requests, both owned by the link
        # thread's loop.  Requests are keyed by request_id so a control_ack
        # that arrives interleaved with state messages is matched to the caller
        # that asked for it rather than to whoever happens to be waiting.
        self._ws = None
        self._pending: Dict[str, "queue.Queue"] = {}
        self._server_capabilities: Dict[str, Any] = {}

    # -- lifecycle ---------------------------------------------------------

    def start(self) -> None:
        if self._thread is not None:
            return
        self._stop.clear()
        # Set synchronously, before the thread exists, so a status read in the
        # same request that started the link tells the truth about it.
        self._set_state("connecting", "starting up")
        self._thread = threading.Thread(
            target=self._run, name="panel-sim-link", daemon=True
        )
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        loop = self._loop
        if loop is not None:
            loop.call_soon_threadsafe(lambda: None)   # wake the loop
        thread = self._thread
        if thread is not None:
            thread.join(timeout=2.0)
        self._thread = None
        with self._lock:
            self._state = "stopped"

    # -- reads -------------------------------------------------------------

    def wait_newer(self, seq, timeout: float) -> None:
        """Return when a snapshot other than ``seq`` is held, or after
        ``timeout`` (real time; a bound, not a measurement)."""
        with self._lock:
            if self._snapshot is None or self._snapshot.seq == seq:
                self._fresh.wait(timeout)

    def snapshot(self) -> Optional[SimSnapshot]:
        """The latest snapshot, or None when there is no live one.

        A stale snapshot is reported as no snapshot rather than as data: the
        whole point of this link is to stop the planner asserting things about
        the board it cannot currently see.
        """
        with self._lock:
            snap = self._snapshot
        if snap is None or snap.age_s() > self._stale_after:
            return None
        return snap

    @property
    def status(self) -> dict:
        with self._lock:
            snap = self._snapshot
            state, detail = self._state, self._detail
            contact_model = self._server_capabilities.get("contact_model")
        live = snap is not None and snap.age_s() <= self._stale_after
        return {
            "state": state,
            "live": live,
            "detail": detail,
            "url": self.url,
            "age_s": round(snap.age_s(), 2) if snap else None,
            "scene_revision": snap.scene_revision if snap else "",
            "sim_step": snap.sim_step if snap else 0,
            # The server's effective contact model (ADR-0005), exactly as it
            # advertised it; None for an older server or before the handshake.
            "contact_model": (dict(contact_model)
                              if isinstance(contact_model, dict) else None),
        }

    # -- internals ---------------------------------------------------------

    def _set_state(self, state: str, detail: str = "") -> None:
        with self._lock:
            self._state = state
            self._detail = detail

    def _run(self) -> None:
        loop = asyncio.new_event_loop()
        self._loop = loop
        asyncio.set_event_loop(loop)
        try:
            loop.run_until_complete(self._connect_loop())
        except Exception as exc:                      # never kill the process
            self._set_state("unavailable", f"{exc.__class__.__name__}: {exc}")
        finally:
            try:
                loop.close()
            finally:
                self._loop = None

    async def _connect_loop(self) -> None:
        try:
            import websockets
        except ImportError as exc:
            # The camera page must keep serving frames without this.  Missing
            # the library degrades the panel to scene-file semantics, which is
            # stage 1's behaviour and already says what it cannot see.
            self._set_state("unavailable", f"websockets not installed: {exc}")
            return

        while not self._stop.is_set():
            self._set_state("connecting")
            try:
                async with websockets.connect(
                    self.url,
                    ping_interval=None,      # the server's own heartbeat is used
                    max_size=8 * 1024 * 1024,
                    open_timeout=_HELLO_TIMEOUT_S,
                ) as ws:
                    await self._session(ws)
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                self._set_state("connecting", f"{exc.__class__.__name__}: {exc}")
            with self._lock:
                self._snapshot = None    # never present a stale world as live
            if self._stop.is_set():
                break
            await asyncio.sleep(_RECONNECT_DELAY_S)
        self._set_state("stopped")

    async def _session(self, ws) -> None:
        await ws.send(json.dumps({
            "type": "hello",
            "protocol_version": PROTOCOL_VERSION,
            "client_id": _CLIENT_ID,
        }))
        raw = await asyncio.wait_for(ws.recv(), timeout=_HELLO_TIMEOUT_S)
        ack = json.loads(raw)
        if ack.get("type") != "hello_ack":
            raise RuntimeError(f"expected hello_ack, got {ack.get('type')!r}")
        self._set_state("connected", f"server {ack.get('server_version', '?')}")
        self._server_capabilities = dict(ack.get("capabilities") or {})
        self._ws = ws
        try:
            await self._pump(ws)
        finally:
            self._ws = None
            # A dropped socket drops the lease with it, server-side.  Fail any
            # caller still waiting rather than leaving it blocked for its full
            # timeout on an answer that can no longer come.
            self._fail_pending("the link to the simulator dropped")

    async def _pump(self, ws) -> None:
        while not self._stop.is_set():
            raw = await asyncio.wait_for(ws.recv(), timeout=30.0)
            msg = json.loads(raw)
            mtype = msg.get("type")
            if mtype in ("control_ack", "stereo_capture", "contact_window",
                         "rollout_result"):
                waiter = self._pending.pop(str(msg.get("request_id") or ""), None)
                if waiter is not None:
                    waiter.put(msg)
                continue
            if mtype == "state":
                self._ingest_state(msg)
            elif mtype == "heartbeat":
                await ws.send(json.dumps({
                    "type": "heartbeat_ack",
                    "echo_ns": msg.get("sent_ns", 0),
                }))
            elif mtype == "shutdown":
                self._set_state("connecting", "server is shutting down")
                return
            # camera_frame, place_ack, scene_ack, error: not this link's job.

    # -- execution lease ---------------------------------------------------

    @property
    def supports_lease(self) -> bool:
        """Whether the connected server advertises arbitration.

        Asked rather than assumed: against an older server `acquire_control`
        is an unknown message that is quietly ignored, and a caller that took
        silence for a grant would execute with the scene wide open.
        """
        return bool(self._server_capabilities.get("execution_lease"))

    def acquire_control(self, motion_client_id: str, *, reason: str = "",
                        ttl_s: float = 120.0,
                        timeout: float = 5.0) -> Tuple[bool, str]:
        """Ask the server to refuse everyone else's scene edits.  (granted, why_not)"""
        if not self.supports_lease:
            return False, ("this simulator does not support the execution "
                           "lease, so scene edits cannot be arbitrated")
        ok, reply = self._request({
            "type": "acquire_control",
            "client_id": _CLIENT_ID,
            "motion_client_id": motion_client_id,
            "reason": reason,
            "ttl_s": ttl_s,
        }, timeout)
        if not ok:
            return False, reply
        if reply.get("granted"):
            return True, ""
        return False, (reply.get("error")
                       or f"the lease is held by {reply.get('holder') or 'another client'}")

    def release_control(self, timeout: float = 5.0) -> None:
        """Give the lease back.  Best effort: the server also releases it when
        this socket closes and when its TTL expires, so a failure here delays
        the unfreeze rather than losing it."""
        self._request({"type": "release_control"}, timeout)

    # -- stereo capture (#215) ----------------------------------------------

    @property
    def supports_stereo_capture(self) -> bool:
        """Whether the connected server advertises `capture_stereo`.  Asked, not
        assumed: an older server ignores an unknown message, and a caller would
        wait out its whole timeout for an answer that cannot come."""
        return bool(self._server_capabilities.get("stereo_capture"))

    def capture_stereo(self, points, *, own_bodies, window_m: float,
                       depth_tol_m: float, timeout_s: float = 3.0) -> Dict[str, Any]:
        """One stereo pair from one sim step, with ``points`` graded.

        ``points``: [{"name": str, "xyz": [x, y, z]}] in world metres.  Returns
        the server's `stereo_capture` reply plus ``"ok": True``, or
        ``{"ok": False, "error": why}``.  NEVER raises and never waits longer
        than ``timeout_s`` in total (sending and waiting share one deadline).
        It runs on the caller's thread: it does not block the link's event loop
        and holds no lock while it waits.

        READ-ONLY.  The reply is simulator truth for grading
        (``input_source: sim_truth``) and must not feed planning or aiming.
        """
        try:
            pts = [{"name": str(p["name"]),
                    "xyz": [float(v) for v in p["xyz"]]} for p in points]
        except Exception as exc:                          # noqa: BLE001
            return {"ok": False, "error": f"bad points: {exc}"}
        if not pts or len(pts) > 16:
            return {"ok": False, "error": "capture needs 1..16 points"}
        if not self.supports_stereo_capture:
            return {"ok": False, "error": (
                "this simulator does not advertise stereo capture")}
        ok, reply = self._request_until({
            "type": "capture_stereo",
            "client_id": _CLIENT_ID,
            "points": pts,
            "own_bodies": list(own_bodies),
            "window_m": float(window_m),
            "depth_tol_m": float(depth_tol_m),
        }, timeout_s)
        if not ok:
            return {"ok": False, "error": str(reply)}
        if not isinstance(reply, dict) or reply.get("type") != "stereo_capture":
            err = reply.get("error") if isinstance(reply, dict) else None
            return {"ok": False, "error": str(err or "unexpected reply")}
        if reply.get("error"):
            return {"ok": False, "error": str(reply["error"])}
        return dict(reply, ok=True)

    @property
    def supports_swept_capture(self) -> bool:
        """Whether the server advertises grading "swept" (#213)."""
        return bool(self._server_capabilities.get("swept_capture"))

    def capture_swept(self, points, *, depth_tol_m: float,
                      timeout_s: float = 5.0) -> Dict[str, Any]:
        """One stereo pair from one sim step with ``points`` graded by LINE OF
        SIGHT, no own-body exemption (#213, the recovery look).  Returns the
        server's reply plus ``"ok": True``, or ``{"ok": False, "error": why}``.
        Never raises, one deadline for sending and waiting.

        READ-ONLY, and simulator truth: it GRADES what the look saw
        (``input_source: sim_truth``); it must not feed planning.  An unseen
        point is not a free one."""
        try:
            pts = [{"name": str(p["name"]),
                    "xyz": [float(v) for v in p["xyz"]]} for p in points]
        except Exception as exc:                          # noqa: BLE001
            return {"ok": False, "error": f"bad points: {exc}"}
        if not pts or len(pts) > 2048:
            return {"ok": False, "error": "a swept capture needs 1..2048 points"}
        if not self.supports_swept_capture:
            return {"ok": False, "error": ("this simulator does not advertise "
                                           "the swept capture")}
        ok, reply = self._request_until({
            "type": "capture_stereo", "client_id": _CLIENT_ID, "points": pts,
            "grading": "swept", "depth_tol_m": float(depth_tol_m)}, timeout_s)
        if not ok:
            return {"ok": False, "error": str(reply)}
        if not isinstance(reply, dict) or reply.get("type") != "stereo_capture":
            err = reply.get("error") if isinstance(reply, dict) else None
            return {"ok": False, "error": str(err or "unexpected reply")}
        if reply.get("error"):
            return {"ok": False, "error": str(reply["error"])}
        return dict(reply, ok=True)

    # -- the contact monitor (#213) -------------------------------------------

    @property
    def supports_contact_monitor(self) -> bool:
        return bool(self._server_capabilities.get("contact_monitor"))

    def _monitor(self, action: str, timeout_s: float) -> Dict[str, Any]:
        if not self.supports_contact_monitor:
            return {"ok": False, "error": ("this simulator does not advertise "
                                           "the contact monitor")}
        ok, reply = self._request_until({
            "type": "monitor_contacts", "client_id": _CLIENT_ID,
            "action": action}, timeout_s)
        if not ok:
            return {"ok": False, "error": str(reply)}
        if not isinstance(reply, dict) or reply.get("type") != "contact_window":
            err = reply.get("error") if isinstance(reply, dict) else None
            return {"ok": False, "error": str(err or "unexpected reply")}
        return dict(reply)

    def monitor_start(self, timeout_s: float = 2.0) -> Dict[str, Any]:
        """Open this connection's contact window.  Never raises."""
        return self._monitor("start", timeout_s)

    def monitor_read(self, timeout_s: float = 1.0) -> Dict[str, Any]:
        """The window since the last read, from the simulator, for the flight's
        monitor.  ``{"ok": False, ...}`` if there is none: a flight reads that as
        stale feedback and stops."""
        return self._monitor("read", timeout_s)

    def monitor_stop(self, timeout_s: float = 2.0) -> Dict[str, Any]:
        return self._monitor("stop", timeout_s)

    # -- the physics rollout (#248) ---------------------------------------------

    @property
    def supports_rollout(self) -> bool:
        return bool(self._server_capabilities.get("rollout"))

    def rollout(self, request: Dict[str, Any], *, timeout_s: float = 60.0
                ) -> Dict[str, Any]:
        """Roll out recovery candidates' first legs in a copy of the simulator
        (`reachy_ai.tasks.recovery.rollout.request_for` builds ``request``).
        Returns the server's ``rollout_result``, or ``{"ok": False, "error":
        why}``.  Never raises; one deadline for sending and waiting."""
        if not self.supports_rollout:
            return {"ok": False, "error": ("this simulator does not advertise the "
                                           "physics rollout")}
        if not isinstance(request, dict):
            return {"ok": False, "error": "the rollout request is not an object"}
        msg = {k: v for k, v in request.items() if k not in ("type", "request_id")}
        ok, reply = self._request_until(dict(msg, type="rollout"), timeout_s)
        if not ok:
            return {"ok": False, "error": str(reply)}
        if not isinstance(reply, dict) or reply.get("type") != "rollout_result":
            err = reply.get("error") if isinstance(reply, dict) else None
            return {"ok": False, "error": str(err or "unexpected reply")}
        return dict(reply)

    def _request_until(self, message: dict, timeout_s: float) -> Tuple[bool, Any]:
        """`_request` with ONE deadline for sending and waiting together."""
        deadline = time.monotonic() + max(0.0, float(timeout_s))
        loop, ws = self._loop, self._ws
        if loop is None or ws is None:
            return False, "not connected to the simulator"
        request_id = uuid.uuid4().hex
        message = dict(message, request_id=request_id)
        waiter: "queue.Queue" = queue.Queue(maxsize=1)
        self._pending[request_id] = waiter
        try:
            future = asyncio.run_coroutine_threadsafe(
                ws.send(json.dumps(message)), loop)
            future.result(timeout=max(0.001, deadline - time.monotonic()))
            return True, waiter.get(timeout=max(0.001, deadline - time.monotonic()))
        except queue.Empty:
            return False, "the simulator did not answer in time"
        except Exception as exc:                          # noqa: BLE001
            return False, f"{exc.__class__.__name__}: {exc}"
        finally:
            self._pending.pop(request_id, None)

    def _request(self, message: dict, timeout: float) -> Tuple[bool, Any]:
        loop, ws = self._loop, self._ws
        if loop is None or ws is None:
            return False, "not connected to the simulator"
        request_id = uuid.uuid4().hex
        message = dict(message, request_id=request_id)
        waiter: "queue.Queue" = queue.Queue(maxsize=1)
        self._pending[request_id] = waiter
        try:
            future = asyncio.run_coroutine_threadsafe(
                ws.send(json.dumps(message)), loop
            )
            future.result(timeout=timeout)
            return True, waiter.get(timeout=timeout)
        except queue.Empty:
            return False, "the simulator did not answer in time"
        except Exception as exc:
            return False, f"{exc.__class__.__name__}: {exc}"
        finally:
            self._pending.pop(request_id, None)

    def _fail_pending(self, why: str) -> None:
        for request_id in list(self._pending):
            waiter = self._pending.pop(request_id, None)
            if waiter is not None:
                try:
                    waiter.put_nowait({"granted": False, "error": why})
                except queue.Full:      # pragma: no cover - maxsize 1, one put
                    pass

    def _ingest_state(self, msg: dict) -> None:
        objects: Dict[str, Vec3] = {}
        quats: Dict[str, Tuple[float, float, float, float]] = {}
        dropped = []
        for entry in msg.get("objects") or []:
            oid = entry.get("object_id")
            pos = entry.get("pos_xyz")
            if not isinstance(oid, str) or not oid:
                continue
            # A NaN or inf pose must never reach the planner: it would compare
            # false against every tolerance and quietly make a proposal that
            # can never be revalidated.  Drop it and say which.
            if (not isinstance(pos, (list, tuple)) or len(pos) != 3
                    or not all(isinstance(v, (int, float)) and math.isfinite(v)
                               for v in pos)):
                dropped.append(oid)
                continue
            objects[oid] = (float(pos[0]), float(pos[1]), float(pos[2]))
            q = entry.get("quat_wxyz")
            if (isinstance(q, (list, tuple)) and len(q) == 4
                    and all(isinstance(v, (int, float)) and math.isfinite(v) for v in q)):
                quats[oid] = (float(q[0]), float(q[1]), float(q[2]), float(q[3]))

        grippers: Dict[str, Dict[str, Any]] = {}
        for g in msg.get("grippers") or []:
            side = g.get("side") if isinstance(g, dict) else None
            force = g.get("grip_force_n") if isinstance(g, dict) else None
            if (isinstance(side, str) and isinstance(force, (int, float))
                    and math.isfinite(force)):
                grippers[side] = {"grip_force_n": float(force),
                                  "grasping": bool(g.get("grasping"))}

        snap = SimSnapshot(
            sim_step=int(msg.get("sim_step") or 0),
            sim_time_s=float(msg.get("sim_time_s") or 0.0),
            scene_revision=str(msg.get("scene_revision") or ""),
            seq=int(msg.get("seq") or 0),
            objects=objects,
            received_at=time.monotonic(),
            dropped_objects=tuple(dropped),
            quats=quats,
            grippers=grippers,
        )
        with self._lock:
            self._snapshot = snap
            self._fresh.notify_all()
