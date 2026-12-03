"""Live execution adapter for the command panel (issue #51).

Turns a confirmed proposal into motion in the SAME world the page is showing,
and reports what actually happened rather than that a message was sent.

HOW COMMANDS REACH THAT WORLD
-----------------------------
Not by a new channel: the Reachy v1 SDK on gRPC 50051 → the compatibility
core's mujoco-remote backend → the native server's WebSocket on 8765 → the
physics the panel's cameras are rendering.  Every ability is flown from the
motion process over that path; the lift and the placement by the crane
(`reachy_ai.tasks.crane_pick_live`, `crane_place_live`), planned and checked
before the arm moves.  The older open-loop pick-and-place arc
(`tasks.pick_place_live`, `scripts/demo_pick_place.py`) is retired from the
panel (#174) and stays as reference.

WHAT IT REFUSES TO DO
---------------------
It never calls `place_object`.  That teleports scene state, and reporting it as
task success would be a lie the operator cannot see through — the board would
show the object arriving without the arm ever having grasped it.  It never
drives `native_mujoco/episode_runner.py` either: that owns its own
SimulationCore and resets it, so its result describes a different world.

ARBITRATION IS THE SERVER'S JOB
-------------------------------
Before moving, the panel takes the execution lease.  While it is held the
server refuses `place_object`, `scene_load` and `reset` from every client, and
accepts `joint_command` only from the SDK bridge.  Disabling browser buttons
would not do: the page has its own socket to the simulator.  The lease names
the bridge as the mover because the panel holds the lease but does not move.

THE LEASE COMES FIRST, THEN THE SNAPSHOT
----------------------------------------
Everything the motion is planned against is read AFTER the grant and from a
snapshot captured after it, then revalidated.  Reading first and locking second
leaves one window — the only one in the whole execution — where the plan is
being fixed while other clients can still move the board.  A `place_object`
landing there sends the arm to where the object was; the crane refuses to start
when the object is not where its plan was made, but the refusal reads as a
moved object rather than as a race, and that is the expensive kind of wrong.

What the lease does NOT give is exclusivity against other SDK callers.  It
names `docker-core` as the mover, and `docker-core` is one bridge that can
aggregate several callers: a notebook on gRPC 50051 arrives as that same
client_id and passes the server's check.  So the honest claim is that the scene
is locked against edits, not that the arm is locked against a second caller.

THE ARM IS MOVED FROM A DIFFERENT PROCESS
-----------------------------------------
`reachy_sdk` is grpc.aio, and grpc.aio inside this `ThreadingHTTPServer` dies:
its completion-queue poller raises `BlockingIOError` mid-move, the blocking
`goto` never returns, and the motion lock is held for the life of the process.
Two commands was all it took, and only a container restart cleared it (#79).
So `motion_worker.py` owns the SDK and this owns the leash: a wedged move
kills a child instead of the panel, and a wall-clock deadline turns "the panel
is dead until someone restarts the container" into "that command failed".

A thread could not have done it.  A wedged grpc.aio call cannot be interrupted
from outside, so a deadline in this process could only ever have abandoned the
thread — releasing the lock onto an SDK that no longer works for anyone.

COMPLETION IS PROVEN, NOT ASSUMED
---------------------------------
When the arc finishes, the object's live pose is read back and tested against
the destination cell with the same predicate the simulator uses for occupancy.
A trajectory that ran to the end without the object arriving is a failure, and
this is where that gets noticed — the arm can complete every segment while the
grasp slipped.
"""

from __future__ import annotations

import collections
import inspect
import json
import logging
import os
import queue
import subprocess
import sys
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Tuple

import panel_provenance as _P
import panel_abilities as _ABILITIES
from panel_episodes import build_recorder
from panel_head_follow import ConfirmCollector, HeadFollowSwitch

log = logging.getLogger("reachy12.panel.executor")

#: client_id the Docker compatibility core uses on its simulator socket.  It is
#: the connection SDK motion actually arrives on, so it is the lease's mover.
MOTION_CLIENT_ID = os.environ.get("REACHY_PANEL_MOTION_CLIENT", "docker-core")

SDK_HOST = os.environ.get("REACHY_SIM_SDK_HOST", "localhost")
SDK_PORT = int(os.environ.get("REACHY_SIM_SDK_PORT", "50051"))

#: How long the lease is taken for.  A pick-and-place arc is tens of seconds;
#: this leaves room for a slow one without letting a wedge freeze the scene.
LEASE_TTL_S = 240.0

#: The longest the panel waits for one physics-rollout reply (#248): 24
#: candidates at their 5 s wall budget each, plus the copy and the link.  The
#: worker's own wait is the request's timeout; this caps what a request may ask.
ROLLOUT_TIMEOUT_MAX_S = 150.0

#: How long to wait, after the lease is granted, for a snapshot captured after
#: it.  State arrives at the simulator's push rate, so this is many frames; a
#: link that cannot produce one in that time cannot be planned against, and
#: waiting indefinitely would hold the lease open over a dead socket.
FRESH_SNAPSHOT_TIMEOUT_S = 2.0

#: How long one motion may run before the panel stops waiting for it and kills
#: the process running it.  Nothing else bounds a move: the failure this exists
#: for is a `goto` that never returns at all, so any finite number is an
#: improvement on the current one.  It sits under the lease TTL on purpose —
#: the lease outliving the motion is what lets the kill be tidied up under it.
MOTION_DEADLINE_S = float(os.environ.get("REACHY_PANEL_MOTION_DEADLINE", "180"))

#: A placement's own bound (#174).  It is the lift plus a carry, the set-down
#: corrections and a re-plan from the measured hold: offline it runs ~25 %
#: longer than the lift, whose live jobs took 138-143 s against the 180 s
#: above.  A deadline that fired mid-carry would leave the arm holding the
#: object where it stopped, so the placement gets room, and its lease outlives
#: it by the same minute the default lease outlives the default deadline.
PLACE_MOTION_DEADLINE_S = float(os.environ.get("REACHY_PANEL_PLACE_DEADLINE", "300"))

#: How long a motion process is given to exit on its own before it is killed.
#: A child that has answered goes on stdin EOF; the one this bounds is the
#: child that is wedged inside grpc, which will not go at all.
WORKER_EXIT_GRACE_S = 2.0

#: Start the next job in a fresh motion worker after every lift: a backstop
#: for per-process heap growth (the reachy_sdk poll leak, `sdk_compat`).  A
#: fresh worker costs ~1.7 s at the next job's start (measured, emulated).
#:
#: OFF: with the poll fixed, one worker stayed flat over five lifts and
#: >= 23.8k command pushes (Phase 1.5 Run A, 2026-10-09: full GC 7-12 ms,
#: ~46.1k objects, 32 pending SDK waits throughout, no stale halt).  Turn it
#: on if `sdk_compat` reports the fix was not applied (another SDK release).
RESTART_WORKER_AFTER_LIFT = False

#: The abilities flown by the crane (`tasks.crane_pick_live`): they get live
#: feedback on their object, and are judged by the crane's measured criteria.
CRANE_ABILITIES = ("lift_object", "place_on_cell")

#: What the panel says to a pick_place proposal (#174: retired from the panel).
PICK_PLACE_RETIRED = (
    "the old pick-and-place arc is retired from the panel: it did not check "
    "that it had grasped anything. Ask me to \"move <object> to <cell>\" and I "
    "will plan, check and fly the placement ability instead")


@dataclass
class ExecutionResult:
    status: str                       # completed | failed | cancelled
    detail: str = ""
    evidence: Dict[str, Any] = field(default_factory=dict)


class _PhaseLog:
    """Forwards each phase onward and remembers when it happened (#88).

    The executor already announces its phases to the browser and then forgets
    them.  An episode record wants the sequence and the timings — "the wave
    spent nine seconds getting to the raised pose" is the kind of fact a later
    evaluator is built to notice — and capturing them here costs one tuple per
    phase on a path that is already doing IPC.

    Callable, because it stands exactly where the `on_phase` callback stood.
    """

    def __init__(self, on_phase: Optional[Callable[[str], None]] = None) -> None:
        self._on_phase = on_phase
        self._started = time.time()
        self._entries: List[Tuple[str, float]] = []

    def __call__(self, name: str) -> None:
        self._entries.append((name, time.time() - self._started))
        if self._on_phase is not None:
            # Last, and not guarded: a browser callback that raises is a bug
            # worth seeing, and it must not be able to lose the phase record
            # by raising before it is kept.
            self._on_phase(name)

    def entries(self) -> List[Tuple[str, float]]:
        return list(self._entries)


#: The child that owns the SDK.  Beside this file, so a checkout and /opt both
#: find it without a search path.
WORKER_SCRIPT = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                             "motion_worker.py")


class MotionWorker:
    """A motion process, and the leash on it (issue #79).

    ONE CHILD, KEPT.  Connecting costs the better part of a second and starts
    background sync threads, so the child outlives a single job and keeps its
    connection.  What it does not outlive is going wrong: a job that overruns
    the deadline, a child that dies, a pipe that will not take a job — each
    ends the process, and the next job gets a new one.  That is the whole
    reason the SDK is out here.  In the server process the same failure had no
    remedy short of a container restart, because the wedge was a blocking call
    in a thread and a thread that will never return cannot be reclaimed.

    THE DEADLINE IS THE POINT, not a safety net.  Nothing else in this design
    bounds a motion, and the observed failure was not a slow move — it was a
    `goto` that never returned.  When it fires the arm is left where it
    stopped and reported that way: no auto-retreat, because the path from an
    arbitrary point is exactly what was never measured.

    A CONSEQUENCE WORTH KNOWING WHILE DEVELOPING: because the child is kept,
    it holds whatever `motion_worker.py` said when it was spawned.  Editing
    that file under a running panel changes nothing until the child is
    replaced — `supervisorctl restart camera-web-server` in the container.
    Measured cost of not knowing that: a live run that answered "I have no
    runner wired up for point_object" from a file that plainly had one.
    """

    def __init__(self, *, deadline_s: Optional[float] = None,
                 argv: Optional[list] = None) -> None:
        self._deadline = MOTION_DEADLINE_S if deadline_s is None else deadline_s
        self._argv = argv or [sys.executable, "-u", WORKER_SCRIPT]
        self._proc = None
        self._write_lock = threading.Lock()   # job, cancel and observe lines share stdin
        self.observations_dropped = 0
        self._lines: Optional[queue.Queue] = None

    # -- the process -------------------------------------------------------

    def _start(self) -> None:
        proc = subprocess.Popen(
            self._argv, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            stderr=subprocess.PIPE, text=True, bufsize=1)
        lines: queue.Queue = queue.Queue()
        threading.Thread(target=self._pump, args=(proc.stdout, lines),
                         daemon=True).start()
        threading.Thread(target=self._log_stderr, args=(proc.stderr,),
                         daemon=True).start()
        self._proc, self._lines = proc, lines

    @staticmethod
    def _pump(stream, lines: queue.Queue) -> None:
        """Read the child's stdout into a queue, so waiting can have a timeout.

        A pipe read cannot be given one; a queue get can, and that difference
        is what makes the deadline enforceable.
        """
        try:
            for line in stream:
                lines.put(line)
        except Exception:                         # noqa: BLE001 - killed child
            pass
        lines.put(None)                           # the child's stdout closed

    @staticmethod
    def _log_stderr(stream) -> None:
        try:
            for line in stream:
                if line.strip():
                    log.info("motion worker: %s", line.rstrip())
        except Exception:                         # noqa: BLE001 - killed child
            pass

    def close(self) -> None:
        proc, self._proc, self._lines = self._proc, None, None
        if proc is None:
            return
        try:
            if proc.stdin is not None:
                proc.stdin.close()                # EOF: the child exits itself
        except Exception:                         # noqa: BLE001 - best effort
            pass
        try:
            proc.wait(timeout=WORKER_EXIT_GRACE_S)
        except Exception:                         # noqa: BLE001 - it is wedged
            proc.kill()
            try:
                proc.wait(timeout=WORKER_EXIT_GRACE_S)
            except Exception:                     # noqa: BLE001 - best effort
                pass

    # -- running a job -----------------------------------------------------

    def run(self, job: Dict[str, Any], *,
            on_phase: Optional[Callable[[str], None]] = None,
            should_cancel: Optional[Callable[[], bool]] = None,
            feed: Optional[Callable[[], Optional[Dict[str, Any]]]] = None,
            deadline_s: Optional[float] = None,
            on_confirm: Optional[Callable[[Dict[str, Any]], Any]] = None,
            on_monitor: Optional[Callable[[Dict[str, Any]], Any]] = None,
            on_rollout: Optional[Callable[[Dict[str, Any]], Any]] = None
            ) -> Dict[str, Any]:
        """Send one job, forward its phases, and always return a result.

        ``feed``, when given, is called by a forwarding thread while the job
        runs (woken by ``feed.wait`` when it has one) and whatever it returns
        (a new simulator observation, or None for nothing new) is written to
        the child as ``{"observe": ...}``, never blocking: a line that does
        not fit in a full pipe is dropped, since a newer one follows.  It is
        how a job that needs live feedback -- the crane lift watches pad
        force and the object -- gets it without a WebSocket in the motion
        process (#79).  ``deadline_s`` replaces the worker's deadline for this
        job (a placement's is longer).

        ``on_confirm`` (#215) receives each per-phase confirmation line the
        worker emits.  It is called on the result loop, which handles phases
        under the task lock, so it must hand the line over and return (the
        executor's hands it to a bounded queue); an exception from it is
        logged and swallowed, never allowed to lose the result.

        ``on_monitor`` (#213) answers the contact-monitor requests of a recovery
        flight: each ``{"monitor": {"seq": n}}`` line the worker writes is handed
        to it and what it returns (a `contact_window` reply, or None) is written
        back as ``{"monitor_reply": {"seq": n, "window": ...}}``.  The worker waits
        a bounded time for the answer and treats silence as stale feedback, which
        stops its flight.  Without one, a worker that asks gets silence.

        ``on_rollout`` (#248) answers the physics-rollout requests of a recovery
        plan or flight the same way: each ``{"rollout": {"seq": n, "request": ...,
        "timeout_s": t}}`` line is handed to it and what it returns (a
        `rollout_result`, or an ``{"ok": False, "error"}``) is written back as
        ``{"rollout_reply": {"seq": n, "result": ...}}``.  Without one the
        worker is told the rollout is unavailable, which refuses its candidates.
        """
        if self._proc is None or self._proc.poll() is not None:
            self.close()
            self._start()
        try:
            with self._write_lock:
                self._proc.stdin.write(json.dumps({"job": job}) + "\n")
                self._proc.stdin.flush()
        except Exception:                         # noqa: BLE001 - dead pipe
            self.close()
            return _worker_failure(
                "I could not reach the process that moves the arm.",
                worker_died=True)

        # Feedback is forwarded on a thread of its own, never by this loop:
        # the loop takes the task lock and handles phases, and neither may
        # delay an observation (attempt 5, 2026-10-08).
        forwarding = _Forwarder(self, feed) if feed is not None else None
        dropped_before = self.observations_dropped
        try:
            return self._wait_for_result(on_phase, should_cancel, forwarding,
                                         self._deadline if deadline_s is None else deadline_s,
                                         on_confirm, on_monitor, on_rollout)
        finally:
            if forwarding is not None:
                forwarding.stop()
                dropped = self.observations_dropped - dropped_before
                if dropped:
                    log.warning("motion worker: %d observation(s) dropped on a full pipe",
                                dropped)

    def _wait_for_result(self, on_phase, should_cancel, forwarding,
                         limit_s: float, on_confirm=None,
                         on_monitor=None, on_rollout=None) -> Dict[str, Any]:
        deadline = time.monotonic() + limit_s
        cancelled = False
        while True:
            left = deadline - time.monotonic()
            if left <= 0:
                self.close()
                return _worker_failure(
                    f"the move did not finish within {limit_s:.0f} "
                    "seconds, so I stopped it. My arm is wherever it stopped, "
                    "and I will not guess a path from there.",
                    timed_out=True, recovery_needed=True)
            if not cancelled and should_cancel is not None and should_cancel():
                cancelled = self._send_cancel()
            if forwarding is not None and forwarding.lost.is_set():
                self.close()
                return _worker_failure(
                    "I lost the pipe to the process that moves the arm "
                    "while it was relying on live feedback. My arm is "
                    "wherever it stopped.", worker_died=True,
                    recovery_needed=True)
            try:
                line = self._lines.get(timeout=min(0.02 if forwarding else 0.2, left))
            except queue.Empty:
                continue
            if line is None:
                self.close()
                return _worker_failure(
                    "the process that moves the arm stopped before it said "
                    "what happened. My arm is wherever it stopped.",
                    worker_died=True, recovery_needed=True)
            try:
                message = json.loads(line)
            except ValueError:
                log.info("motion worker: %s", line.rstrip())
                continue
            if "phase" in message and on_phase is not None:
                on_phase(message["phase"])
            if "confirm" in message and on_confirm is not None:
                try:
                    on_confirm(message["confirm"])
                except Exception:                     # noqa: BLE001 - a report only
                    log.exception("could not hand over a confirmation")
            if "monitor" in message:
                self._answer_monitor(message["monitor"], on_monitor)
            if "rollout" in message:
                self._answer_rollout(message["rollout"], on_rollout)
            if "result" in message:
                return message["result"]

    def _answer_monitor(self, request, on_monitor) -> None:
        """Answer one contact-monitor request of a recovery flight (#213).  The
        reader runs the callback on the result loop, which is blocked on this
        answer anyway; the callback has its own short timeout.  Never raises."""
        seq = request.get("seq") if isinstance(request, dict) else None
        window = None
        if on_monitor is not None:
            try:
                window = on_monitor(request)
            except Exception:                         # noqa: BLE001 - silence is the answer
                log.exception("the contact monitor read failed")
        try:
            with self._write_lock:
                if self._proc is not None:
                    self._proc.stdin.write(json.dumps(
                        {"monitor_reply": {"seq": seq, "window": window}}) + "\n")
                    self._proc.stdin.flush()
        except Exception:                             # noqa: BLE001 - dead pipe
            pass

    def _answer_rollout(self, request, on_rollout) -> None:
        """Answer one physics-rollout request (#248).  Runs on the result loop,
        which the worker's plan or flight is blocked on anyway; the callback has
        its own bounded timeout.  Never raises."""
        seq = request.get("seq") if isinstance(request, dict) else None
        result: Any = {"ok": False, "error": "this panel does not run rollouts"}
        if on_rollout is not None:
            try:
                result = on_rollout(request)
            except Exception as exc:                  # noqa: BLE001 - said in the reply
                log.exception("the rollout request failed")
                result = {"ok": False, "error": "%s: %s" % (exc.__class__.__name__, exc)}
        try:
            with self._write_lock:
                if self._proc is not None:
                    self._proc.stdin.write(json.dumps(
                        {"rollout_reply": {"seq": seq, "result": result}}) + "\n")
                    self._proc.stdin.flush()
        except Exception:                             # noqa: BLE001 - dead pipe
            pass

    def _send_observation(self, obs: Dict[str, Any]) -> bool:
        """Never blocks: if the pipe is full the line is dropped (a newer one
        follows) and counted.  False only for a dead pipe."""
        line = json.dumps({"observe": obs}) + "\n"
        with self._write_lock:
            if self._proc is None:                # closed under the forwarder
                return False
            stdin = self._proc.stdin
            try:
                fd = stdin.fileno()
            except Exception:                     # noqa: BLE001 - not a real pipe
                fd = None
            try:
                if fd is None:
                    stdin.write(line)
                    stdin.flush()
                    return True
                stdin.flush()                     # nothing of ours left buffered
                os.set_blocking(fd, False)
                try:
                    os.write(fd, line.encode())   # < PIPE_BUF: all or nothing
                except BlockingIOError:
                    self.observations_dropped += 1
                finally:
                    os.set_blocking(fd, True)
                return True
            except Exception:                     # noqa: BLE001 - dead pipe
                return False

    def _send_cancel(self) -> bool:
        """A Stop is a message, not a kill.

        Killing the child mid-corridor would leave the arm between rails at
        whatever waypoint it had reached, which is the one place it must not
        be abandoned.  The route runners stop between waypoints; this asks
        them to, and the deadline is what covers a child that will not.
        """
        try:
            with self._write_lock:
                self._proc.stdin.write(json.dumps({"cancel": True}) + "\n")
                self._proc.stdin.flush()
            return True
        except Exception:                         # noqa: BLE001 - dead pipe
            return False


class _Forwarder:
    """Forwards observations to the worker on a thread of its own (F1).

    The job loop takes the task lock (should_cancel, on_phase) and handles
    phases; none of that may delay feedback, so forwarding does not run on
    it.  Woken by SimLink on every new state; sends only the latest."""

    def __init__(self, worker: "MotionWorker", feed) -> None:
        self._worker, self._feed = worker, feed
        self._stop = threading.Event()
        self.lost = threading.Event()
        self._thread = threading.Thread(target=self._run, name="observe-forwarder",
                                        daemon=True)
        self._thread.start()

    def _run(self) -> None:
        wait = getattr(self._feed, "wait", None) or (lambda t: self._stop.wait(t))
        while not self._stop.is_set():
            obs = self._feed()
            if obs is None:
                wait(0.05)
                continue
            if not self._worker._send_observation(obs):
                self.lost.set()
                return

    def stop(self) -> None:
        self._stop.set()
        self._thread.join(timeout=1.0)


def _accepts(fn, name: str) -> bool:
    """Whether ``fn`` takes the keyword ``name`` (or any ``**kwargs``).  A
    worker that cannot deliver per-phase confirmations (a test double, an older
    one) is called exactly as before and no collector is built for it."""
    try:
        params = inspect.signature(fn).parameters.values()
    except (TypeError, ValueError):
        return False
    return any(p.name == name or p.kind is p.VAR_KEYWORD for p in params)


def _worker_failure(detail: str, **evidence) -> Dict[str, Any]:
    return {"status": "failed", "detail": detail, "evidence": evidence}


class NullExecutor:
    """Stands in when nothing can execute.  Says why, per proposal.

    A specific reason matters more than it looks: "execution unavailable" sends
    someone to check the simulator, while "this scene has no destination the arm
    can reach" is the actual answer.
    """

    def __init__(self, reason: str = "no execution adapter is installed") -> None:
        self._reason = reason

    def available(self, proposal=None) -> Tuple[bool, str]:
        return False, self._reason

    def execute(self, proposal, **_kw) -> ExecutionResult:
        return ExecutionResult(status="failed", detail=self._reason)


class SimulatorExecutor:
    """Drives the live simulation through the v1 SDK, under the server's lease."""

    def __init__(self, link, scene_provider, scene_file: str,
                 *, sdk_host: str = SDK_HOST, sdk_port: int = SDK_PORT,
                 worker: Optional[MotionWorker] = None,
                 recorder: Any = None,
                 head_follow: Optional[HeadFollowSwitch] = None,
                 artifact_dir: str = "") -> None:
        self._link = link
        self._scene_provider = scene_provider
        self._scene_file = scene_file
        self._sdk_host = sdk_host
        self._sdk_port = sdk_port
        # One task at a time reaches the arm, whatever the coordinator thinks.
        self._motion_lock = threading.Lock()
        # The MOTION EPOCH (#213): a counter bumped each time a job that may have
        # moved the arm ENDS (a task, a recovery flight, a refusal after the lease
        # was granted).  A board read records the epoch it was taken at and is fresh
        # only while the epoch is unchanged: "taken since the last arm motion".  It
        # counts the motion this panel started; an SDK client moving the arm on its
        # own is not seen (a recovery flight checks the arm is where its plan was
        # made).
        self._motion_epoch = 0
        self._epoch_lock = threading.Lock()
        # The arm is moved from a child process, not from here.  See #79 and
        # `motion_worker.py`: grpc.aio in this server's process wedges, and a
        # wedged blocking call in a thread cannot be reclaimed.
        self._worker = worker or MotionWorker()
        # Writes one durable record per ability flown (#88), or None for no
        # recording.  Supplied rather than built here, the same way live
        # execution itself is: `build_executor` is where deployment policy
        # lives, and a directly-constructed executor — every test does this —
        # must not start writing to a database nobody asked it to open.
        self._recorder = recorder
        # Head follow's own switch (#215).  Read at the start of each job, and
        # refusing a change while the motion lock is held, so a change applies
        # from the next job.
        self.head_follow = head_follow or HeadFollowSwitch()
        self.head_follow.bind_motion_busy(self._motion_lock.locked)
        self._artifact_dir = artifact_dir
        # The crane's commanded history, by plan id, for the checked retreat's
        # `reverse` candidate (#213).  Bounded: the last few lifts only.
        self._histories: "collections.OrderedDict" = collections.OrderedDict()

    # -- the crane's commanded history (#213) --------------------------------

    HISTORIES_KEPT = 8

    def _remember_history(self, plan_id: str, history: Dict[str, Any]) -> None:
        self._histories[plan_id] = history
        while len(self._histories) > self.HISTORIES_KEPT:
            self._histories.popitem(last=False)

    def commanded_history(self, plan_id: str) -> Optional[Dict[str, Any]]:
        """The commanded history of the lift or placement ``plan_id`` flew (the
        input of `retreat:reverse`), or None."""
        return self._histories.get(plan_id)

    # -- recovery jobs (#213) --------------------------------------------------

    def recovery_context(self) -> Dict[str, Any]:
        """The backend and simulator identity every recovery job carries, for
        the simulator-only guard (N4): the backend from the deployment's own
        variable, the identity the panel's recorder would stamp (a compiled
        model hash, backend `sdk_bridge`)."""
        _ensure_paths()
        backend = os.environ.get("REACHY_SIM_BACKEND", "").strip().lower()
        identity: Dict[str, Any] = {}
        try:
            ident = _P.IdentityCache(self._scene_file,
                                     backend_name="sdk_bridge").for_scene("")
            identity = {"model_sha256": ident.model_sha256,
                        "scene_sha256": ident.scene_sha256,
                        "backend_name": ident.backend_name}
        except Exception:                             # noqa: BLE001 - guard refuses it
            log.exception("could not build the simulator identity")
        return {"backend": backend, "identity": identity}

    def run_recovery_job(self, kind: str, job: Dict[str, Any], *,
                         on_phase: Optional[Callable[[str], None]] = None,
                         should_cancel: Optional[Callable[[], bool]] = None,
                         deadline_s: float = MOTION_DEADLINE_S,
                         flight: bool = False) -> Dict[str, Any]:
        """Run one recovery job in the motion process, under the motion lock.

        ``flight`` takes the execution lease for the job (a flight moves the arm;
        planning and the look do not) and runs the contact monitor around it:
        `monitor_start` before, `monitor_read` for every window the worker asks
        for, `monitor_stop` after, always.  Returns the worker's result, or a
        failed result saying why nothing ran.  Never raises."""
        ok, why = self.available()
        if not ok:
            return {"status": "failed", "detail": why}
        # N4: simulator only, before the lock, the lease or the worker.
        context = self.recovery_context()
        from reachy_ai.experience.models import SimulatorIdentity
        from reachy_ai.tasks.recovery import guard as _guard
        ident = context.get("identity") or {}
        allowed, refusal = _guard.recovery_allowed(
            context.get("backend"),
            SimulatorIdentity(model_sha256=str(ident.get("model_sha256") or ""),
                              backend_name=str(ident.get("backend_name") or "")))
        if not allowed:
            return {"status": "failed", "detail": refusal,
                    "evidence": {"recovery_refused": True}}
        if not self._motion_lock.acquire(blocking=False):
            return {"status": "failed",
                    "detail": "another task is already using the arm"}
        granted = False
        monitoring = False
        try:
            if flight:
                if not getattr(self._link, "supports_contact_monitor", False):
                    return {"status": "failed", "detail": (
                        "this simulator does not advertise the contact monitor, "
                        "so I will not fly a recovery without one")}
                granted, why = self._link.acquire_control(
                    MOTION_CLIENT_ID, reason="recovery", ttl_s=LEASE_TTL_S)
                if not granted:
                    return {"status": "failed", "detail":
                            "I could not take control of the scene: %s" % why}
                started = self._link.monitor_start()
                monitoring = bool(started.get("ok"))
                if not monitoring:
                    return {"status": "failed", "detail": (
                        "the contact monitor did not start: %s"
                        % started.get("error", "no answer"))}
            msg = dict(job, kind=kind, backend=context["backend"],
                       identity=context["identity"],
                       sdk={"host": self._sdk_host, "port": self._sdk_port})
            extra: Dict[str, Any] = {}
            if flight and _accepts(self._worker.run, "on_monitor"):
                extra["on_monitor"] = lambda _req: self._link.monitor_read()
            if (kind in ("recovery_plan", "recovery_fly")
                    and _accepts(self._worker.run, "on_rollout")):
                extra["on_rollout"] = self._rollout_answer
            # #269: a recovery flight (the learning-mode override is one too)
            # moves the arm, so it is followed like any arm job: the switch is
            # read once, the job says it moves the arm, phase confirmations are
            # collected and recorded.  Planning and the look move no arm.
            collector = None
            if kind == "recovery_fly":
                hf_block = self.head_follow.job_block()
                msg["moves_arm"] = True
                msg["head_follow"] = dict(hf_block)
                if hf_block["enabled"] and _accepts(self._worker.run, "on_confirm"):
                    collector = ConfirmCollector(self._link,
                                                 artifact_dir=self._artifact_dir)
                    collector.start()
                    extra["on_confirm"] = collector.submit
            try:
                out = self._worker.run(msg, on_phase=on_phase,
                                       should_cancel=should_cancel,
                                       deadline_s=deadline_s, **extra)
            finally:
                confirmations = collector.finish() if collector is not None else None
            if kind == "recovery_fly" and isinstance(out, dict):
                out = dict(out)
                ev = dict(out.get("evidence") or {})
                ev["head_follow"] = {"switch": hf_block,
                                     "worker": out.get("head_follow")}
                if confirmations is not None:
                    ev["phase_confirmations"] = confirmations
                out["evidence"] = ev
            return out
        except Exception as exc:                      # noqa: BLE001 - reported
            log.exception("a recovery job failed")
            return {"status": "failed",
                    "detail": "the recovery job failed: %s: %s"
                              % (exc.__class__.__name__, exc)}
        finally:
            if monitoring:
                try:
                    self._link.monitor_stop()
                except Exception:                     # noqa: BLE001
                    log.exception("could not stop the contact monitor")
            if granted:
                try:
                    self._link.release_control()
                except Exception:                     # noqa: BLE001
                    log.exception("could not release the lease")
            if flight:
                self._bump_motion_epoch()
            self._motion_lock.release()

    def _rollout_answer(self, request: Dict[str, Any]) -> Dict[str, Any]:
        """A worker's rollout request, sent to the simulator on the panel's link
        (#248).  Never raises."""
        link = self._link
        if link is None or not getattr(link, "supports_rollout", False):
            return {"ok": False, "error": ("this simulator does not advertise the "
                                           "physics rollout")}
        req = request.get("request") if isinstance(request, dict) else None
        if not isinstance(req, dict):
            return {"ok": False, "error": "the rollout request is not an object"}
        timeout = float(request.get("timeout_s") or 30.0)
        return link.rollout(req, timeout_s=min(timeout, ROLLOUT_TIMEOUT_MAX_S))

    def motion_busy(self) -> bool:
        """Is a job holding the motion lock now (a task, a look or a flight)?
        The learning-mode switch cannot change while it is (#214a)."""
        return self._motion_lock.locked()

    def motion_epoch(self) -> int:
        """How many arm-moving jobs have ended (see `__init__`)."""
        with self._epoch_lock:
            return self._motion_epoch

    def _bump_motion_epoch(self) -> None:
        with self._epoch_lock:
            self._motion_epoch += 1

    # -- availability ------------------------------------------------------

    def available(self, proposal=None) -> Tuple[bool, str]:
        """Whether this proposal could be executed right now, and why not.

        Answered PER ABILITY.  One reason for the whole executor was fine while
        there was one ability; with six it turns "I cannot rest my forearm in
        this scene" into "the arm is unavailable", which sends whoever reads it
        to the robot instead of to the compatibility record.
        """
        # Same path setup as execute(): without it the motion layer is
        # unimportable here and every proposal is refused for the wrong reason,
        # which would read as "the arm is broken" rather than "look at sys.path".
        _ensure_paths()
        try:
            import reachy_sdk  # noqa: F401
        except ImportError:
            return False, ("the Reachy SDK is not installed here, so nothing "
                           "can command the arm (this panel is outside the "
                           "simulator container)")

        try:
            from reachy_ai.motion.safety import gate_check
        except ImportError as exc:
            return False, f"the motion layer is not importable: {exc}"
        if not gate_check():
            # The gate is the project's standing rule, not a formality.
            return False, "the safety gate refused motion"

        if self._link is None or self._link.snapshot() is None:
            return False, ("I have no live link to the simulator, so I cannot "
                           "see what I would be moving")
        if not self._link.supports_lease:
            return False, ("this simulator cannot arbitrate scene edits, so I "
                           "will not move while other clients can change the "
                           "board underneath me")

        if proposal is None:
            return True, ""

        if proposal.task_type == "pick_place":
            # RETIRED FROM THE PANEL (#174, owner decision).  The open-loop arc
            # did not check that it had grasped anything, was not recorded,
            # and was seen on 2026-10-09 missing a cube and a cylinder and
            # releasing anyway.  Placement is the `place_on_cell` ability; the
            # arc's offline runner (`tasks.pick_place_live`,
            # `scripts/demo_pick_place.py`) stays, as reference.
            return False, PICK_PLACE_RETIRED
        return self._ability_available(proposal)

    def _ability_available(self, proposal) -> Tuple[bool, str]:
        """Can this ability be flown, in this scene, on this arm?

        Three questions, and each is a different answer to give:  the ability
        may have no motion at all; the route may not be validated in the scene
        the panel is showing; or the arm may be somewhere the route cannot be
        entered from.  Collapsing them loses the one piece of information the
        operator can act on.
        """
        _ensure_paths()
        from reachy_ai.motion import rig_routes as R

        if proposal.task_type == "look_at":
            return self._look_available(proposal)
        if not proposal.route:
            return False, (f"I have no motion for {proposal.task_type} — it is "
                           "recognised, planned and not yet built")
        if proposal.recipe_parameters:
            # THE LAST LINE AGAINST A SILENT SUBSTITUTION (#90).  The planner
            # only accepts a recipe whose parameters the ability declares it
            # can apply, and no ability declares any yet — so a plan reaching
            # here with parameters on it means something applied them without
            # a way to fly them.  Refuse rather than fly the default route
            # while the card claims a promoted recipe.
            varies = ", ".join(sorted(proposal.recipe_parameters))
            return False, (f"the plan names a recipe that varies {varies}, "
                           f"and I have no way to apply that to {proposal.route}")
        if proposal.arm != "right":
            return False, ("I can only do that with my right arm; the route "
                           "was measured for that arm through a rig that is "
                           "not symmetric")

        scene = self._scene_provider()
        if scene.error:
            return False, f"I cannot read the scene: {scene.error}"

        # POINTING IS MEASURED UP TO ONE OBJECT ON THE BOARD.
        #
        # Empty, and every one of the six object types alone on the centre
        # cell — which is the harshest single-object case, because everything
        # standing in the middle of the grid is crossed by every reach.  All
        # six left the board undisturbed.  Two or more has NOT been flown, and
        # section 4.7 is a catalogue of what an occupied board does to this
        # manoeuvre when it goes wrong: a can moved 0.189 m by an arm
        # reporting +5.5 cm, a cylinder hovered to 1.6 cm and moved 0.123 m.
        #
        # The limit is the number of objects rather than which ones, because
        # what has not been measured is objects INTERACTING — a reach that
        # clears the thing it is aimed at by threading past a second one.
        if proposal.task_type in ("lift_object", "place_on_cell"):
            # THE OBJECT HAS TO BE ON THE BOARD, under the lease, for the same
            # reason as pointing below.  Whether it is a shape the crane grasp
            # can close on, and whether the whole arc clears everything else
            # standing there, is the crane plan's to answer: it is checked
            # before the arm moves and refused with the reason if not.
            obj = scene.objects.get(proposal.object_id or "")
            if obj is None:
                return False, f"{proposal.object_id} is not in this scene any more"
            if obj.on_board is not True:
                return False, (f"{proposal.object_id} is not on the board, so "
                               "there is nothing on the table for me to lift")
            if self._link.snapshot() is not None and \
                    proposal.object_id not in self._link.snapshot().quats:
                return False, (f"the simulator is not reporting which way "
                               f"{proposal.object_id} is turned, and the grasp "
                               "closes on two of its faces")
        if proposal.task_type == "place_on_cell":
            # WHERE IT GOES: a grid cell that exists, is within reach, and is
            # free -- or holds the object itself.  Whether the arm can set it
            # down there, and leave by a validated exit afterwards, is the
            # placement plan's to answer, before the arm moves.
            cell = scene.cells.get(_ref_id(proposal.cell or ""))
            if cell is None:
                return False, (f"{proposal.cell or 'that destination'} is not a "
                               "grid cell in this scene; I place onto grid cells only")
            if not cell.reachable:
                return False, f"{cell.name} is out of the arm's reach"
            if cell.occupant and cell.occupant != proposal.object_id:
                return False, f"{cell.name} is not free: {cell.occupant} is on it"

        if proposal.task_type in ("point_cell", "point_object"):
            # THE OBJECT HAS TO BE ON THE BOARD, checked here and not only in
            # the planner.  The planner refuses a pool object when the plan is
            # made and again when it is confirmed; this is the check that runs
            # under the lease, against the scene as it is at the moment the arm
            # is about to move.  An object can be lifted off the board between
            # a confirmation and its execution, and the failure it would cause
            # is a tabletop reach aimed at the floor.
            if proposal.object_id:
                obj = scene.objects.get(proposal.object_id)
                if obj is None:
                    return False, (f"{proposal.object_id} is not in this "
                                   "scene any more")
                if obj.on_board is not True:
                    return False, (f"{proposal.object_id} is not on the board, "
                                   "so there is nothing on the table for me to "
                                   "point at")

            standing = sorted(oid for oid, o in scene.objects.items()
                              if o.on_board is True)
            if len(standing) > 1:
                return False, (
                    "I have measured pointing over an empty board and over "
                    "one object at a time, and there are "
                    f"{len(standing)} on it: {', '.join(standing)}. What I "
                    "have not flown is a reach threading past a second "
                    "object, and that is how a can was moved 0.189 m in the "
                    "runs this caution comes from.")

        # An ability is FOR a posture, not for one route.  "Store your arm"
        # means end at REST, and which measured routes get there depends on
        # where the arm is standing.
        # So availability asks whether ANY validated route leads where the
        # ability is going; the executor checks the ACTUAL path once it can
        # see the arm, and refuses there if a leg of it is not validated.
        if proposal.end_posture:
            into = [route for (_a, b), route in R.POSTURE_TRANSITIONS.items()
                    if b == proposal.end_posture]
            usable = [r for r in into if R.check_route(r, scene.name)[0]]
            if not usable:
                blocked = [R.check_route(r, scene.name)[1] for r in into]
                return False, (blocked[0] if blocked else
                               f"nothing measured reaches {proposal.end_posture}")
            refusal = self._footprint_refusal(scene, usable)
            if refusal is not None:
                return False, refusal
            return True, ""

        ok, why = R.check_route(proposal.route, scene.name)
        if not ok:
            # Named in the scene's own terms.  This is the refusal the
            # FWDCenterLabSivaPool validation run produced, and it is the
            # correct answer there, not a placeholder for one.
            return False, why

        refusal = self._footprint_refusal(scene, [proposal.route])
        if refusal is not None:
            return False, refusal

        return True, ""

    def _footprint_refusal(self, scene, route_names) -> Optional[str]:
        """#82: refuse rather than command, if a live object is where one of
        `route_names` would land the arm on (or depart it from) REST.

        Checked against ALL routes that could resolve the ability's posture
        transition, not only the one that will actually fly — `available()`
        has no live joint telemetry, so it cannot tell which posture the arm
        is standing at, and refusing on the superset can only be more
        cautious than strictly necessary, never less.  See
        `reachy_ai.motion.rig_routes.FOOTPRINT_LEGS` for which routes this
        applies to and why.
        """
        _ensure_paths()
        from reachy_ai.motion import rig_routes as R
        from reachy_ai.motion.footprint import route_footprint_clearances
        from reachy_ai.scene.awareness import SceneModel

        if not any(r in R.FOOTPRINT_LEGS for r in route_names):
            return None

        model = SceneModel.from_yaml(self._scene_file)
        model.update_poses({oid: o.position for oid, o in scene.objects.items()
                            if o.position is not None})
        # The pure computation lives in `reachy_ai.motion.footprint`, shared
        # with the pick/place job preflight (#56).
        worst = {oid: c.distance for oid, c in
                 route_footprint_clearances(model, route_names).items()}

        blocking = sorted((d, oid) for oid, d in worst.items()
                          if d < R.FOOTPRINT_MARGIN)
        if not blocking:
            return None
        d, oid = blocking[0]
        cell = scene.objects[oid].cell or "off the grid"
        return (f"I will not do that — {oid} is on {cell}, inside where my "
                f"arm would land ({-d * 100:.1f} cm into it)")

    # -- execution ---------------------------------------------------------

    def execute(self, proposal, *, should_cancel: Optional[Callable[[], bool]] = None,
                on_phase: Optional[Callable[[str], None]] = None) -> ExecutionResult:
        ok, why = self.available(proposal)
        if not ok:
            return ExecutionResult(status="failed", detail=why)

        if not self._motion_lock.acquire(blocking=False):
            return ExecutionResult(
                status="failed",
                detail="another task is already using the arm",
            )
        phases = _PhaseLog(on_phase)
        started = time.time()
        try:
            result = self._execute_locked(proposal, should_cancel, phases)
        finally:
            self._bump_motion_epoch()
            self._motion_lock.release()

        # AFTER BOTH LOCKS.  The lease is released in the inner `finally` and
        # the motion mutex just above, so a slow or broken disk delays nobody's
        # next movement — and a refusal taken after the lease was granted is
        # still an episode that happened, so it is recorded like any other.
        self._record_episode(proposal, result, phases, started)
        return result

    def _record_episode(self, proposal, result, phases, started) -> None:
        """Hand the episode to the recorder.  Abilities only, for now.

        Pick-and-place has its own offline task runner and its own recipe in
        `recipes/pick_place/`; what it does not have is a definition of
        success measured the way this path measures one.  Recording it here
        would put two different judgements under one task_type.  One line to
        add once #91 settles that.
        """
        if self._recorder is None or proposal.task_type in ("pick_place", "look_at"):
            # look_at is a head-only look, not an arm episode: nothing for the
            # arm's recipes to learn from (#268).
            return
        try:
            # INSIDE THE WALL.  `record` swallows its own failures, but the
            # scene read that feeds it is this method's, and the scene
            # provider raises on a scene that will not load.  Recording must
            # not be able to fail a movement that already succeeded.
            scene = self._scene_provider()
            self._recorder.record(
                proposal, result,
                phases=phases.entries(),
                started_at=started,
                ended_at=time.time(),
                scene_name=getattr(scene, "name", "") or proposal.scene_name,
                # The revision moves when the board is edited; the name does
                # not.  The record wants the one that moves.
                scene_revision=getattr(scene, "scene_revision", ""),
                # THE BOARD THAT WAS OBSERVED, or None for "nobody looked".
                # `scene.objects` is the declared pool: it includes objects
                # parked off the board, it is empty on a scene that failed to
                # load, and `on_board` is None everywhere until a snapshot
                # arrives.  Recording any of those as a board would certify a
                # route against a board that was never seen — the inversion
                # the gate's "not recorded is not empty" rule exists to stop.
                obstacles=_observed_board(scene),
            )
        except Exception:
            log.exception("could not record the episode for plan %s",
                          proposal.plan_id)

    def _execute_locked(self, proposal, should_cancel, on_phase) -> ExecutionResult:
        if proposal.task_type == "look_at":
            return self._execute_look_locked(proposal, should_cancel, on_phase)
        return self._execute_ability_locked(proposal, should_cancel, on_phase)

    # -- look_at (#268) ----------------------------------------------------

    def _look_target(self, proposal, scene) -> Tuple[Optional[Dict[str, Any]], str]:
        """(target, why-not).  The point or pose the head turns to, from the
        scene as it is NOW: a cell's centre on its surface, an object's or
        destination's live position, or the board view.  The neck's own travel
        decides whether the head can face it (`gaze.can_look_at`)."""
        _ensure_paths()
        from reachy_ai.motion import gaze
        look = (proposal.state_evidence or {}).get("look") or {}
        kind = look.get("kind")
        if kind == "board":
            return {"kind": "board", "id": "board",
                    "neck": dict(gaze.BOARD_VIEW)}, ""
        if kind == "cell":
            cell = scene.cells.get(look.get("id") or "")
            if cell is None:
                return None, f"{look.get('id')} is not in this scene any more"
            xyz = (cell.x, cell.y, cell.top_z)
        elif kind in ("object", "destination"):
            oid = look.get("id") or ""
            item = (scene.objects.get(oid) if kind == "object"
                    else scene.destinations.get(oid))
            if item is None:
                return None, f"{oid} is not in this scene any more"
            if item.position is None:
                return None, f"I cannot see where {oid} is, so I will not guess"
            xyz = tuple(item.position)
        else:
            return None, "the plan does not say what to look at"
        if not gaze.can_look_at(xyz):
            return None, (f"{look.get('id')} is outside what my neck can face "
                          "(its pitch or yaw would pass the neck's limits)")
        return {"kind": kind, "id": look.get("id"),
                "xyz": [round(float(v), 4) for v in xyz]}, ""

    def _look_available(self, proposal) -> Tuple[bool, str]:
        scene = self._scene_provider()
        if scene.error:
            return False, f"I cannot read the scene: {scene.error}"
        target, why = self._look_target(proposal, scene)
        return (target is not None), why

    def _execute_look_locked(self, proposal, should_cancel, on_phase):
        """Turn the head and nothing else.  No lease (the board is not touched),
        no follower (the arm does not move), and the arm and gripper are not
        written by the worker's `look_at` job, which only has neck joints."""
        scene = self._scene_provider()
        target, why = self._look_target(proposal, scene)
        if target is None:
            return ExecutionResult(status="failed", detail=why)
        if on_phase is not None:
            on_phase(f"looking at {target['id']}")
        out = self._worker.run(
            {"kind": "look_at", "target": target,
             "head_follow": {"enabled": False,
                             "reason": "off: the job moves neither the arm nor "
                                       "the gripper"},
             "sdk": {"host": self._sdk_host, "port": self._sdk_port}},
            on_phase=on_phase, should_cancel=should_cancel)
        evidence = {"look_at": out.get("look_at"), "head_follow": out.get("head_follow"),
                    "target": target}
        if out.get("status") != "moved":
            return ExecutionResult(status=out.get("status", "failed"),
                                   detail=out.get("detail", "the look failed"),
                                   evidence=dict(out.get("evidence") or {}, **evidence))
        neck = (out.get("look_at") or {}).get("neck_measured") or {}
        return ExecutionResult(
            status="completed",
            detail=(f"I turned my head to {target['id']} (pitch "
                    f"{neck.get('neck_pitch')}, yaw {neck.get('neck_yaw')}); my arm "
                    "did not move."),
            evidence=evidence)

    # -- abilities ---------------------------------------------------------

    def _execute_ability_locked(self, proposal, should_cancel, on_phase):
        """Fly one ability's route, under the lease, and prove where it ended.

        CANCELLATION IS PER STAGE, and the stages are not interchangeable.
        Entry and exit are corridors: mid-corridor the arm is between rails and
        cannot stop where it is, so a Stop finishes the waypoint it is flying
        and holds.  The action itself — a wave — can stop between cycles.  None
        of these is an emergency stop, and the panel must not word them as one.

        NO UNVERIFIED AUTO-RETREAT.  A route stopped half way leaves the arm at
        a waypoint, and the transition from that waypoint to anywhere else is
        the thing that was never measured.  It is reported, not corrected.

        The flying itself happens in the motion process; what is left here is
        everything that needs the simulator link — the lease, a fresh view of
        the board, and the before-and-after that decides whether the route
        arrived without disturbing anything.
        """
        placing = proposal.task_type == "place_on_cell"
        granted, why = self._link.acquire_control(
            MOTION_CLIENT_ID, reason=f"plan {proposal.plan_id}",
            ttl_s=(PLACE_MOTION_DEADLINE_S + (LEASE_TTL_S - MOTION_DEADLINE_S)
                   if placing else LEASE_TTL_S))
        if not granted:
            return ExecutionResult(
                status="failed",
                detail=f"I could not take control of the scene: {why}")

        def phase(name: str) -> None:
            log.info("ability phase: %s", name)
            if on_phase is not None:
                on_phase(name)

        try:
            scene = self._fresh_scene()
            if scene is None:
                return ExecutionResult(
                    status="failed",
                    detail=("I took control of the scene but no fresh view of "
                            "it arrived, so I will not move."))
            ok, why = self.available(proposal)
            if not ok:
                return ExecutionResult(
                    status="failed",
                    detail=f"the board changed while I was taking control: {why}",
                    evidence={"scene_changed": True})

            # Read BEFORE the job, so the approach is judged too.  An arm
            # that swept something off the table on its way to the route's
            # start has disturbed the board, and reading after the approach
            # was the one way for that to go unnoticed.
            before = {oid: o.position for oid, o in scene.objects.items()
                      if o.position is not None}
            start_step = getattr(scene, "sim_step", None)

            # Only the lift needs live feedback; every other job is sent
            # exactly as before.
            extra = ({"feed": self._observation_feed(proposal.object_id)}
                     if proposal.task_type in CRANE_ABILITIES else {})
            if placing:
                extra["deadline_s"] = PLACE_MOTION_DEADLINE_S
            # HEAD FOLLOW (#215).  The switch is read once, here, so the whole
            # job runs under one value.  Only an enabled job gets a capture
            # collector and the `on_confirm` hook, so with it off the worker is
            # called exactly as before.
            hf_block = self.head_follow.job_block()
            collector = None
            # #269: every job that moves the arm or the gripper, decided from
            # what the ability moves (`Ability.moves_arm`), not from a list.
            moves_arm = _moves_arm(proposal.task_type)
            if (hf_block["enabled"] and moves_arm
                    and _accepts(self._worker.run, "on_confirm")):
                collector = ConfirmCollector(self._link,
                                             artifact_dir=self._artifact_dir)
                collector.start()
                extra["on_confirm"] = collector.submit
            hf_info = {"block": hf_block, "confirmations": None}
            try:
                out = self._run_worker(proposal, scene, placing,
                                       dict(hf_block), moves_arm,
                                       on_phase=phase, should_cancel=should_cancel,
                                       extra=extra)
            finally:
                # Always joined, and a bounded wait for what is outstanding.
                if collector is not None:
                    hf_info["confirmations"] = collector.finish()
            # The crane's commanded history is the recovery's input, not evidence
            # for the task card: kept here, by plan id, and out of the record.
            crane_out = out.get("crane")
            if isinstance(crane_out, dict) and "commanded_history" in crane_out:
                recorded = crane_out.pop("commanded_history")
                if recorded:
                    self._remember_history(proposal.plan_id, recorded)
            if proposal.task_type in CRANE_ABILITIES and RESTART_WORKER_AFTER_LIFT:
                # Backstop: a lift streams thousands of commands, and a
                # process kept between lifts carries whatever any of them
                # leaked into the next (the SDK poll leak, sdk_compat).  A
                # fresh worker per lift bounds that to one lift; it costs
                # ~1.7 s at the next job's start (measured, emulated).
                close = getattr(self._worker, "close", None)
                if close is not None:
                    close()
            if out.get("status") != "moved":
                # The motion process already knows the answer: a posture it
                # has no route out of, a path it will not invent, a deadline.
                return ExecutionResult(
                    status=out.get("status", "failed"),
                    detail=out.get("detail", "the motion failed"),
                    evidence=self._run_record(
                        out, start_step, before, self._with_contact_model(
                            proposal, out.get("evidence") or {}),
                        head_follow=hf_info))

            result = self._verify_posture(proposal, out.get("flown") or [],
                                          out.get("final_posture"), before,
                                          out.get("start_posture") or "",
                                          crane=out.get("crane"))
            result.evidence = self._run_record(out, start_step, before,
                                               result.evidence,
                                               head_follow=hf_info)
            return result

        except Exception as exc:
            log.exception("ability execution failed")
            return ExecutionResult(
                status="failed",
                detail=f"the motion failed: {exc.__class__.__name__}: {exc}")
        finally:
            self._link.release_control()

    def _run_worker(self, proposal, scene, placing, hf_block, moves_arm, *, on_phase,
                    should_cancel, extra):
        return self._worker.run(
                {"kind": "ability",
                 "task_type": proposal.task_type,
                 "route": proposal.route,
                 "expected_start_posture": proposal.expected_start_posture,
                 "scene": scene.name,
                 # Pointing plans against the board, so the board travels with
                 # the job: the motion process has no link to the simulator.
                 # `object_id` is the scene's own id by the time it gets here
                 # — the planner resolves "soda can" to `soda_can` and writes
                 # it back — so the worker looks it up rather than guessing.
                 "cell": _cell_id(proposal.cell),
                 "object_id": proposal.object_id or "",
                 "scene_file": self._scene_file,
                 "live": {oid: list(o.position)
                          for oid, o in scene.objects.items()
                          if o.position is not None},
                 "moves_arm": moves_arm,
                 "head_follow": hf_block,
                 "sdk": {"host": self._sdk_host, "port": self._sdk_port}},
                on_phase=on_phase, should_cancel=should_cancel, **extra)

    def _run_record(self, out: Dict[str, Any], start_step, before,
                    evidence: Dict[str, Any],
                    head_follow: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        """The fields an episode record needs and the evidence lacked (#172).

        * ``sim_step_start``/``sim_step_end``: the simulator step either side
          of the job, from the board views taken under the lease.  Records
          before this read 0 for both.
        * ``object_displacement_m``: how far EVERY object moved, measured, not
          thresholded and not excluding the lift's target.  ``object_drift``
          keeps its meaning (moved past the tolerance, the lift's target
          excused); a record built from it alone said 0.0 for a cube put back
          4 mm away.
        * ``command_poll_fixed``: whether the motion process's SDK connection
          runs with `sdk_compat.fix_command_poll` (None: never patched).
        * ``head_follow`` and ``phase_confirmations`` (#215): the switch's state
          and the values in force (every record carries them), what the motion
          process reports it did, and the per-phase confirmations with their
          graded captures.  The images are files; the records name them by path
          and sha256, and the episode recorder attaches them to the trial.

        Never raises: a field it cannot read is None, because a record must
        not be able to fail a movement that already happened.
        """
        record: Dict[str, Any] = {"sim_step_start": start_step,
                                  "sim_step_end": None,
                                  "object_displacement_m": None,
                                  "command_poll_fixed": out.get("command_poll_fixed")}
        try:
            scene = self._scene_provider()
            record["sim_step_end"] = getattr(scene, "sim_step", None)
            moved = {}
            for oid, was in before.items():
                now = scene.objects.get(oid)
                if now is not None and now.position is not None:
                    moved[oid] = round(_euclid(now.position, was), 5)
            record["object_displacement_m"] = moved
        except Exception:                         # noqa: BLE001 - see above
            log.exception("could not read the board for the run record")
        if head_follow is not None:
            record["head_follow"] = {"switch": head_follow.get("block"),
                                     "worker": out.get("head_follow")}
            if head_follow.get("confirmations") is not None:
                record["phase_confirmations"] = head_follow["confirmations"]
        return dict(evidence, **record)

    def _with_contact_model(self, proposal, evidence: Dict[str, Any]) -> Dict[str, Any]:
        """A lift's evidence names the simulator's contact model (ADR-0005).

        Slip and release behaviour depend on it, so every answer a lift gives,
        completed or failed, says which one it was measured under.  ``None``
        when the server did not advertise one -- never a guessed value.
        """
        if proposal.task_type not in CRANE_ABILITIES:
            return evidence
        try:
            contact_model = self._link.status.get("contact_model")
        except Exception:   # a link without a status must not break a result
            contact_model = None
        return dict(evidence, contact_model=contact_model)

    def _observation_feed(self, object_id: str):
        """New simulator observations of ``object_id`` and the right gripper,
        for the motion process, once per state the link receives."""
        last = {"seq": None}

        def feed():
            snap = self._link.snapshot()
            if snap is None or snap.seq == last["seq"]:
                return None
            last["seq"] = snap.seq
            pos = snap.objects.get(object_id)
            if pos is None:
                return None
            return {"seq": snap.seq, "age_s": round(snap.age_s(), 4),
                    # SimLink's ingest stamp: the worker shares this
                    # container's CLOCK_MONOTONIC, so its age is end to end.
                    "ingest_mono": snap.received_at,
                    "object_id": object_id, "position": list(pos),
                    "quat_wxyz": list(snap.quats.get(object_id) or ()),
                    "grippers": snap.grippers}
        feed.wait = lambda timeout: self._link.wait_newer(last["seq"], timeout)
        return feed

    def _verify_posture(self, proposal, flown, posture, before,
                        start_posture="", crane=None) -> ExecutionResult:
        """Judge where the arm ended up, and check the board is where it was.

        Both, because they fail independently: the arm can arrive at HOME
        having swept an object off the table on the way, and it can leave the
        board untouched while stopping three waypoints short.

        The posture is read in the motion process, because that is where the
        arm is; the board is read here, because that is where the link is.
        """
        _ensure_paths()
        from reachy_ai.motion import rig_routes as R

        # Where the ability said it would leave the arm.  The wave ends raised,
        # on purpose and out loud: stowing afterwards is a separate request,
        # not something appended so the arm looks tidy.
        wanted = proposal.route
        end = proposal.end_posture or {
            "LOWER_TO_REST": R.POSTURE_REST,
            "LIFT_TO_PRESENT": R.POSTURE_PRESENT,
            "WAVE": R.POSTURE_PRESENT}.get(wanted, "")
        drift = {}
        scene = self._scene_provider()
        for oid, was in before.items():
            if proposal.task_type in CRANE_ABILITIES and oid == proposal.object_id:
                # Picked up and put back -- or put somewhere else -- on purpose:
                # judged by the crane's own measured criteria below, not by
                # the board-drift tolerance.
                continue
            now = scene.objects.get(oid)
            if now is not None and now.position is not None:
                moved = _euclid(now.position, was)
                if moved > R.OBJECT_DRIFT_TOL:
                    drift[oid] = round(moved, 4)

        evidence = {"route": wanted, "waypoints_flown": list(flown),
                    "start_posture": start_posture,
                    "final_posture": posture, "object_drift": drift}
        if proposal.task_type == "place_on_cell":
            # D6: every OTHER object, measured, not thresholded at the drift
            # tolerance (that is 2 cm; D6's bound is 1 mm).
            moved = {}
            for oid, was in before.items():
                now = scene.objects.get(oid)
                if oid != proposal.object_id and now is not None and now.position is not None:
                    moved[oid] = round(_euclid(now.position, was), 5)
            evidence["others_moved_m"] = moved
        if crane is not None:
            # The lift's measurements travel with every answer, including a
            # failed one: where it stopped and why is the useful part.
            evidence["crane"] = crane
        evidence = self._with_contact_model(proposal, evidence)
        if posture != end:
            if proposal.task_type in CRANE_ABILITIES and crane:
                detail = _lift_stopped_detail(proposal.object_id, crane, posture, end)
            else:
                detail = (f"the route stopped before {end}: my arm is at "
                          f"{posture or 'no posture I recognise'}.")
            return ExecutionResult(status="failed", detail=detail, evidence=evidence)
        if drift:
            names = ", ".join(f"{k} by {v * 100:.0f} cm" for k, v in drift.items())
            return ExecutionResult(
                status="failed",
                detail=(f"I reached {end}, but I moved something on the way: "
                        f"{names}."),
                evidence=evidence)
        if proposal.task_type == "lift_object":
            return _judge_lift(proposal, crane or {}, end, evidence)
        if proposal.task_type == "place_on_cell":
            return _judge_place(proposal, crane or {}, end, evidence)
        if proposal.task_type.startswith("point"):
            # "The trajectory finished" is not "it pointed accurately", and the
            # brief is explicit that this is a HOVER POINTER rather than a
            # calibrated ray.  The miss is 2-9 cm over an empty board, so
            # saying so is the difference between a claim and a measurement.
            said = ", ".join(str(f)[len("point: "):] for f in flown
                             if str(f).startswith("point: "))
            return ExecutionResult(
                status="completed",
                detail=(f"I hovered over it — {said}. That is a hover, not a "
                        "calibrated ray. My arm is back at "
                        f"{end}, and the board is as it was."),
                evidence=evidence)
        return ExecutionResult(
            status="completed",
            detail=f"My arm is at {end}, and the board is as it was.",
            evidence=evidence)

    # -- reading the board under the lease ---------------------------------

    def _fresh_scene(self):
        """A scene view built from a snapshot captured after the lease.

        Moving the read below `acquire_control` is not on its own enough.  The
        link hands back whatever the simulator last pushed, and that push may
        predate the grant by most of a frame interval — so the "post-lease"
        read can still describe the board as it was while other clients could
        edit it.  Waiting for a snapshot whose `received_at` is later than the
        grant is what closes that.

        Returns None rather than a stale view if none arrives.  A link that
        cannot produce a current picture of the board is a link this must not
        plan a half-metre arm movement against.
        """
        granted_at = time.monotonic()
        deadline = granted_at + FRESH_SNAPSHOT_TIMEOUT_S
        while time.monotonic() < deadline:
            snap = self._link.snapshot()
            if snap is not None and snap.received_at >= granted_at:
                scene = self._scene_provider()
                # The provider builds from the link's current snapshot, which
                # is this one or a newer one.  Newer is fine; older is not, and
                # `live` false means it fell back to the scene file.
                if scene.live and not scene.error:
                    return scene
            time.sleep(0.05)
        return None


#: Which objects were on the board, or None if that was not observed.  One
#: implementation, in `panel_provenance`, shared with the planner — the gate
#: compares the two for exact set equality, so they cannot be two functions.
_observed_board = _P.observed_board


#: The lift's success criteria, in the order they are reported (#55; fixed
#: before motion, each judged from measurements by tasks.crane_pick_live).
LIFT_CRITERIA = (
    ("retained_height", "keep it at least 4 cm up through the hold"),
    ("slip_within_resolution", "keep it from slipping more than 0.1 mm in my hand during the hold"),
    ("clean_placement", "set it down without a pad touching the table"),
    ("clean_withdrawal", "withdraw without a pad touching anything"),
    ("returned_to_present", "come back to the raised pose"),
)

#: The placement's criteria are D6 (#174), and only D6: on the cell (within
#: 1 cm of its centre, upright), nothing else on the board moved more than
#: 1 mm, and the hand let go cleanly (no pad on it or on the table once open).
#: The hold's slip and height are the lift's criteria, not the placement's:
#: they are reported in the sentence, never judged here.  The withdrawal is
#: reported separately -- a stopped one leaves the arm off PRESENT, which is
#: said as such (`_lift_stopped_detail`).
PLACE_CRITERIA = (
    ("placed_on_target", "set it down within 1 cm of the cell's centre, upright"),
    ("others_still", "leave everything else on the board where it was (within 1 mm)"),
    ("clean_placement", "let go without a pad touching it or the table"),
)
#: D6's bound on the other objects (`evaluation.panel_routes.PanelRoutePolicy`).
PLACE_OTHERS_MOVED_MAX_M = 0.001


def _judge_lift(proposal, crane: Dict[str, Any], end: str,
                evidence: Dict[str, Any]) -> ExecutionResult:
    """Completed only if every criterion held; otherwise say which did not,
    with the numbers that decided it."""
    evidence = dict(evidence, crane=crane)
    criteria = crane.get("criteria") or {}
    if not criteria:
        why = crane.get("halt") or crane.get("refusal") or "it stopped before the lift"
        return ExecutionResult(status="failed",
                               detail=f"I did not complete the lift: {why}. "
                                      f"My arm is at {end}.", evidence=evidence)
    held = crane.get("lifted_and_held") or {}
    rep = crane.get("replaced") or {}
    numbers = (f"It rose {held.get('rise_start_mm', 0) / 10:.1f} cm and was "
               f"{held.get('rise_end_mm', 0) / 10:.1f} cm up after the hold "
               f"(slip in the hand {held.get('in_hand_slip_mm', 0):.2f} mm); it "
               f"is back on the table {rep.get('offset_from_start_mm', 0):.1f} mm "
               "from where I picked it up" + _drag_clause(rep) + ".")
    failed = [text for key, text in LIFT_CRITERIA if not criteria.get(key)]
    if failed:
        return ExecutionResult(
            status="failed",
            detail=("I lifted and put back " + proposal.object_id + ", but I did "
                    "not " + "; and did not ".join(failed) + ". " + numbers),
            evidence=evidence)
    return ExecutionResult(
        status="completed",
        detail=(f"I lifted {proposal.object_id}, held it, and put it back. "
                + numbers + f" My arm is at {end}."),
        evidence=evidence)


def _judge_place(proposal, crane: Dict[str, Any], end: str,
                 evidence: Dict[str, Any]) -> ExecutionResult:
    """A placement is completed only if every criterion held -- the object
    set down on the cell (D6: within 1 cm of its centre, upright) among them;
    otherwise say which did not, with the numbers."""
    evidence = dict(evidence, crane=crane)
    criteria = crane.get("criteria") or {}
    place = crane.get("place") or {}
    cell = str(proposal.cell or place.get("target_cell", "")).replace("cell_", "")
    if not criteria:
        why = crane.get("halt") or crane.get("refusal") or "it stopped before the pick"
        return ExecutionResult(status="failed",
                               detail=f"I did not place {proposal.object_id}: {why}. "
                                      f"My arm is at {end}.", evidence=evidence)
    rep = crane.get("replaced") or {}
    if place.get("aborted"):
        return ExecutionResult(
            status="failed",
            detail=(f"I did not place {proposal.object_id} on {cell}: {place['aborted']}. "
                    "I carried it back and set it down where I picked it up"
                    + _drag_clause(rep) + f". My arm is at {end}."),
            evidence=evidence)
    held = crane.get("lifted_and_held") or {}
    others = evidence.get("others_moved_m") or {}
    worst = max(others.values(), default=0.0)
    criteria = dict(criteria, others_still=worst <= PLACE_OTHERS_MOVED_MAX_M)
    numbers = (f"It is {place.get('error_from_target_mm', float('nan')):.1f} mm from "
               f"the centre of {cell}, tilted {place.get('tilt_deg', 0.0):.1f} degrees"
               + _drag_clause(rep) + "; nothing else moved more than "
               f"{1000 * worst:.1f} mm, and it slipped {held.get('in_hand_slip_mm', 0):.2f} mm "
               "in my hand during the hold (reported, not judged).")
    failed = [text for key, text in PLACE_CRITERIA if not criteria.get(key)]
    if failed:
        return ExecutionResult(
            status="failed",
            detail=(f"I moved {proposal.object_id} toward {cell}, but I did not "
                    + "; and did not ".join(failed) + ". " + numbers),
            evidence=evidence)
    return ExecutionResult(
        status="completed",
        detail=(f"I moved {proposal.object_id} to {cell}. " + numbers
                + f" My arm is at {end}."),
        evidence=evidence)


def _lift_stopped_detail(object_id: str, crane: Dict[str, Any],
                         posture: Optional[str], end: str) -> str:
    """A lift that did not get back to ``end``: what DID happen, phase by
    phase, then where the arm actually is (measured) and what is needed.

    Pickup, hold and placement are reported as achieved when they were; a
    refused withdrawal is a refusal, not a failed pickup.  The arm's state
    comes from the motion process's measured read (``arm_state``).  A reset is
    called for only when the arm is at no named posture, because from there
    the next request is refused rather than guessed.
    """
    held = crane.get("lifted_and_held") or {}
    rep = crane.get("replaced") or {}
    wd = crane.get("withdrawal") or {}
    arm = crane.get("arm_state") or {}
    said = []
    if held.get("rise_start_mm"):
        said.append(f"I picked up {object_id}: it rose {held['rise_start_mm'] / 10:.1f} cm and "
                    f"was {held.get('rise_end_mm', 0) / 10:.1f} cm up after the hold "
                    f"(slip in the hand {held.get('in_hand_slip_mm', 0):.2f} mm).")
    else:
        said.append(f"I did not lift {object_id}.")
    place = crane.get("place") or {}
    if rep.get("supported_before_open") and place.get("at_destination"):
        cell = str(place.get("target_cell", "")).replace("cell_", "")
        said.append(f"I set it down on {cell}, {place.get('error_from_target_mm', 0):.1f} mm "
                    "from its centre" + _drag_clause(rep) + ".")
    elif rep.get("supported_before_open"):
        said.append(f"I put it back on the table, {rep.get('offset_from_start_mm', 0):.1f} mm "
                    "from where I picked it up" + _drag_clause(rep) + ".")
    why = wd.get("reason") if wd and not wd.get("clean") else None
    why = why or crane.get("halt") or crane.get("refusal")
    if wd and not wd.get("clean"):
        reason = str(why or "the way out was not clear")
        if reason.startswith("withdrawal refused before opening: "):
            reason = reason.split(": ", 1)[1]
            said.append(f"Then, with my grip let go, I did not open my hand further: {reason}.")
        else:
            reason = reason.split("withdrawal refused: ", 1)[-1]
            said.append(f"Then I refused to withdraw my hand, before moving it: {reason}.")
    elif why:
        said.append(f"Then I stopped: {why}.")
    if "joints_deg" in arm:
        g = arm.get("gripper_deg")
        state = ("on, holding it where it is" if arm.get("motors_on") else "off")
        said.append(f"My arm is not at {end}: it is {'at ' + posture if posture else 'stopped beside the object, at no posture I have a route from'}; "
                    f"the gripper is at {g:.0f} degrees and the arm's motors are {state}.")
    else:
        said.append(f"My arm is not at {end}, and I could not read its state.")
    if not posture:
        said.append("I will not guess a way out from here: the simulator needs a reset "
                    "before the next request.")
    return " ".join(said)


def _drag_clause(rep: Dict[str, Any]) -> str:
    """How far the release moved the object (#173), when the lift measured it."""
    drag = rep.get("release_drag_mm")
    if drag is None:
        return ""
    return f"; letting go moved it {float(drag):.1f} mm"


def _euclid(a, b) -> float:
    return sum((x - y) ** 2 for x, y in zip(a, b)) ** 0.5


def _moves_arm(task_type: str) -> bool:
    """Whether a job of this ability moves the arm or the gripper (#269)."""
    ability = _ABILITIES.REGISTRY.get(task_type)
    return bool(ability is not None and ability.moves_arm)


def _cell_id(cell) -> str:
    """The scene's own id for a cell the planner named, or "" for no cell.

    The panel says `r2c2`; `SceneModel` calls it `cell_r2c2`.  One place that
    conversion happens, rather than wherever it is next needed.
    """
    if not cell:
        return ""
    name = _ref_id(str(cell))
    return name if name.startswith("cell_") else f"cell_{name}"


def _ref_id(destination: str) -> str:
    return destination.split(":", 1)[1] if ":" in destination else destination


def _ensure_paths() -> None:
    """Put the repo's src/ on the path, whether running from a checkout or /opt."""
    here = os.path.dirname(os.path.abspath(__file__))
    for candidate in (os.path.join(here, "..", "src"), "/opt/src"):
        if os.path.isdir(candidate) and candidate not in sys.path:
            sys.path.insert(0, candidate)


def build_executor(link, scene_provider, scene_file: str):
    """The executor for this deployment, or a NullExecutor explaining itself.

    Enabled by REACHY_PANEL_EXECUTOR, default off.  Live motion is opt-in
    because turning it on changes what pressing Confirm does to the world, and
    that should be a deliberate act by whoever runs the container rather than a
    side effect of upgrading the page.
    """
    if os.environ.get("REACHY_PANEL_EXECUTOR", "").lower() not in ("1", "true", "yes"):
        return NullExecutor(
            "live execution is switched off on this server "
            "(set REACHY_PANEL_EXECUTOR=1 to enable it)"
        )
    return SimulatorExecutor(link, scene_provider, scene_file,
                            recorder=build_recorder(scene_file))
