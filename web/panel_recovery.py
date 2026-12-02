"""The recovery service of the command panel (#213 stage B, #214a; design note
§2.4-§2.5, §3, §5, §6, §8).

THE MODE (#214a, §6).  Each session has a learning-mode switch kept HERE, in the
panel server's state, never in browser storage: `normal` (the default) or
`learning`.  It is forced to `normal` and cannot be set off the simulator; it
cannot change while a motion runs (a task, a look or a flight holds the arm); and
a change applies from the NEXT proposal: each recovery carries the mode it was
planned in, and an override or a rating also needs the session to be in
`learning` now.  `GET /recovery/mode`, `POST /recovery/mode`.

NORMAL MODE: re-seat, lift-and-lower and the checked retreat, each with its own
operator confirm, every check passing.  There is NO override control and no
rating prompt: `POST /recovery/override` refuses with `OVERRIDE_REASON`, and every
normal set served is checked by `plan.assert_normal_set` first (N2).  Normal-mode
records are written unrated.

LEARNING MODE adds, on the simulator only: the learned edges in force; the
proposal set ranked by the store (`learning.apply_experience`: a strategy rated
bad here is not offered, a stored one is ranked first); after a stop, a re-plan
that treats the kinds already flown in the chain as failed; and the OPERATOR
OVERRIDE as the last entry (§3), available when no proposal is left (none passed,
or every proposal's look refused).  The override needs TWO confirms: the first
selects the candidate and takes its look (the views are shown with the unseen
points), the second carries the words "move despite the consequence".  Every
learning-mode outcome asks for a rating (`POST /recovery/rate`), and the owner
approves or revokes promotions in the panel (`/recovery/learning/...`), recorded
with who and when.  Every learning set served passes `plan.assert_learning_set`.

WHAT THE PANEL OFFERS.  After a refusal that leaves the arm stuck (the arm is at no
posture it has a measured route out of, or a withdrawal was refused beside a
part), `POST /recovery/plan` plans every recovery that applies
(`recovery.plan.plan_recovery`, in the motion process: it needs the SDK's IK).  The
card shows the proposal set, the refused list with the reason of each, and for each
proposal the look and a confirm button.

THE LOOK COMES BEFORE THE CONFIRM (§2.4).  For a proposal, the service flies the
neck through the look plan's poses (zoom OUT, through `gaze`'s own angles), takes
one stereo pair per pose from one `sim_step` and has the SERVER grade the swept
points by line of sight (`capture_stereo`, grading "swept": the arm itself in front
of a point hides it).  `look_decision_from_summary` turns the grades into proceed /
next pose / refuse.  A confirm is accepted only after a look that proceeded.  The
grades are simulator truth that GRADES and never feeds a plan (`input_source:
sim_truth`).  Unseen is not free.

EACH PROPOSAL NEEDS ITS OWN CONFIRM, taken after its own look; a confirm for one
proposal is not a confirm for another, and a spent confirm is not reusable.

THE FLIGHT is `recovery_fly` in the motion process, under the motion lock and the
execution lease, with the contact monitor around it (`panel_executor.
SimulatorExecutor.run_recovery_job`).  It re-checks the path against the board as it
is when the operator confirms.  A stop leaves the arm where it is: the card says why
and offers to PLAN AGAIN from there; nothing replans by itself.

THE GOAL (§1, §2.3).  The planning request carries the posture the failed
instruction needs.  Goal PRESENT: the proposal ends at PRESENT and the instruction
CONTINUES from there (a wave or a point; a lift or a placement is not resumed
blind: its object may have moved).  Goal REST: it ends at REST, with LOWER_TO_REST
flown after a proposal that ends at PRESENT.

RECORDS.  Every attempt that flew is written to the experience store AFTER the
lease and the motion lock are released (`recovery.records`), with its mode: normal
records unrated, learning records rated afterwards.  Unrated records never count
toward promotion.

SIMULATOR ONLY (N4): every entry point calls `guard.recovery_allowed` first.

Bounded: one worker thread, a bounded number of recoveries and sessions kept,
bodies and strings limited.  Python 3.8 compatible.
"""

from __future__ import annotations

import base64
import copy
import dataclasses
import hashlib
import logging
import os
import threading
import time
import uuid
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Callable, Dict, List, Mapping, Optional, Tuple

import panel_provenance as _P

log = logging.getLogger("reachy12.panel.recovery")

#: How many recoveries one session keeps, and how many are kept in all.
PER_SESSION = 8
TOTAL = 48
#: Longest a planning job, a look pose and a flight may take, seconds.
PLAN_DEADLINE_S = 420.0
LOOK_DEADLINE_S = 60.0
FLIGHT_DEADLINE_S = 420.0
#: Longest a capture of a look pose waits, seconds.
CAPTURE_TIMEOUT_S = 6.0
#: Points per swept capture (the server's `MAX_SWEPT_POINTS`).
CHUNK_POINTS = 2048
#: Trigger codes the panel names.
TRIGGER_RECOVERY_NEEDED = "RecoveryNeeded"
TRIGGER_WITHDRAWAL_REFUSED = "withdrawal refused"
TRIGGER_MANUAL = "manual"
#: What each instruction needs the arm to be at, for the goal.
NEEDED_POSTURE = {"wave": "present", "point_cell": "present",
                  "point_object": "present", "lift_object": "present",
                  "place_on_cell": "present", "rest_forearm": "rest",
                  "stow_arm": "rest"}
#: The instructions that are resumed after a recovery that ends at PRESENT.
CONTINUABLE = ("wave", "point_cell", "point_object")

STATES = ("planning", "ready", "refused", "looking", "flying", "done", "stopped",
          "failed", "cancelled")
#: How many sessions' mode switches are kept.
MODE_SESSIONS = 64
#: Most kinds a re-plan is told were tried (the chain's stopped flights).
MAX_TRIED = 8
#: How far back a chain of re-plans is followed.
MAX_CHAIN = 8


class RecoveryError(Exception):
    """A request the service refuses.  Carries the HTTP status and a code."""

    def __init__(self, message: str, status: int = 400, code: str = "bad_request"):
        super().__init__(message)
        self.message, self.status, self.code = message, status, code


def _ensure_paths() -> None:
    import sys
    here = os.path.dirname(os.path.abspath(__file__))
    for candidate in (os.path.join(here, "..", "src"), "/opt/src"):
        if os.path.isdir(candidate) and candidate not in sys.path:
            sys.path.insert(0, candidate)


class _Recovery:
    def __init__(self, recovery_id: str, session_id: str, task_id: str) -> None:
        self.recovery_id = recovery_id
        self.session_id = session_id
        self.task_id = task_id
        self.state = "planning"
        self.detail = ""
        self.phase = ""
        self.trigger: Dict[str, str] = {}
        self.goal: Optional[str] = None
        self.original: Dict[str, Any] = {}
        self.plan_seconds: Optional[float] = None
        self.proposal_set: Dict[str, Any] = {}
        self.wires: Dict[str, Any] = {}
        self.look_points: Dict[str, Any] = {}
        self.looks: Dict[str, Dict[str, Any]] = {}
        self.confirms: List[Dict[str, Any]] = []
        self.flights: List[Dict[str, Any]] = []
        self.present: Dict[str, float] = {}
        self.neck: Optional[Dict[str, float]] = None
        self.previous: str = ""
        self.record_ids: List[str] = []
        #: The mode this recovery was planned in (#214a); a change of the
        #: session's switch applies from the next recovery.
        self.mode = "normal"
        #: Learning mode: the override's first confirm (selection), its second
        #: confirm, the record ids still to be rated and the ratings given.
        self.override_selected: Optional[Dict[str, Any]] = None
        self.override_confirmed: Optional[Dict[str, Any]] = None
        #: #248b (owner decision D1): the fresh rollout of an override whose flight
        #: job sent the operator back to the card (candidate id -> its summary),
        #: and each such return.  The card shows the fresh prediction.
        self.override_fresh: Dict[str, Dict[str, Any]] = {}
        self.reconfirms: List[Dict[str, Any]] = []
        self.ratings: Dict[str, Dict[str, Any]] = {}
        self.tried: List[Dict[str, Any]] = []
        self.demotions: List[Dict[str, Any]] = []
        self.cancel = False
        self.created = time.monotonic()
        self.updated = time.monotonic()


class RecoveryService:
    """See the module doc.  Thread-safe; one background worker."""

    def __init__(self, *, executor: Any, link: Any, scene_file: str,
                 task_lookup: Optional[Callable[[str, str], Any]] = None,
                 continue_task: Optional[Callable[[str, Any], Tuple[bool, str]]] = None,
                 artifact_dir: str = "", db_path: str = "",
                 recorder_config: Optional[Callable[[], Any]] = None,
                 board_reader: Optional[Callable[[int, float], Any]] = None,
                 clock: Callable[[], float] = time.monotonic,
                 wall: Callable[[], float] = time.time) -> None:
        _ensure_paths()
        self._executor = executor
        self._link = link
        self._scene_file = scene_file
        self._scene_name = None                          # read once, on first use
        self._task_lookup = task_lookup
        self._continue_task = continue_task
        self._artifact_dir = artifact_dir
        self._db_path = db_path
        self._recorder_config = recorder_config
        # bound (b) of the look rule: `board_reader(motion_epoch, now)` takes a fresh
        # board read (`board_bound.BoardRead`) from the panel's live scene view, or
        # returns None when there is none to take.
        self._board_reader = board_reader
        self._clock = clock
        self._wall = wall
        self._lock = threading.Lock()
        self._items: Dict[str, _Recovery] = {}
        # the learning-mode switch, per session (#214a): session -> (mode, utc)
        self._modes: "OrderedDict[str, Tuple[str, str]]" = OrderedDict()
        self._mode_log: List[Dict[str, Any]] = []
        self._pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="recovery")
        self._pending = 0
        self._closed = False

    # -- lifecycle -----------------------------------------------------------------

    def shutdown(self) -> None:
        with self._lock:
            self._closed = True
            for r in self._items.values():
                r.cancel = True
        self._pool.shutdown(wait=True)

    def wait_idle(self, timeout_s: float = 5.0) -> None:
        deadline = time.monotonic() + timeout_s
        while time.monotonic() < deadline:
            with self._lock:
                if self._pending == 0:
                    return
            time.sleep(0.01)

    def _spawn(self, fn: Callable[[], None]) -> None:
        with self._lock:
            if self._closed:
                raise RecoveryError("the recovery service is shutting down", 503, "closed")
            if self._pending >= 2:
                raise RecoveryError("a recovery step is already running", 409, "busy")
            self._pending += 1

        def run() -> None:
            try:
                fn()
            except Exception:                           # noqa: BLE001 - never kill the pool
                log.exception("a recovery step raised")
            finally:
                with self._lock:
                    self._pending -= 1
        self._pool.submit(run)

    # -- the guard (N4) -------------------------------------------------------------

    def _guard(self) -> None:
        """Refuse off the simulator, before anything else (N4)."""
        from reachy_ai.experience.models import SimulatorIdentity
        from reachy_ai.tasks.recovery import guard
        try:
            ctx = self._executor.recovery_context()
        except Exception as exc:                        # noqa: BLE001
            raise RecoveryError("recovery needs a simulator executor: %s" % exc,
                                409, "not_simulator")
        ident = ctx.get("identity") or {}
        ok, why = guard.recovery_allowed(
            ctx.get("backend"), SimulatorIdentity(
                model_sha256=str(ident.get("model_sha256") or ""),
                backend_name=str(ident.get("backend_name") or "")))
        if not ok:
            raise RecoveryError(why, 409, "not_simulator")

    def available(self) -> Tuple[bool, str]:
        try:
            self._guard()
        except RecoveryError as exc:
            return False, exc.message
        try:
            ok, why = self._executor.available()
        except Exception as exc:                        # noqa: BLE001
            return False, str(exc)
        return bool(ok), why

    # -- GET -----------------------------------------------------------------------

    def get(self, session_id: str) -> Dict[str, Any]:
        from reachy_ai.tasks.recovery.plan import OVERRIDE_REASON
        ok, why = self.available()
        mode = self.mode_of(session_id)
        with self._lock:
            mine = sorted((r for r in self._items.values() if r.session_id == session_id),
                          key=lambda r: r.created)
            cards = [self._card(r) for r in mine]
        out = {"mode": mode, "available": ok, "why": why,
               "override_available": any(c.get("override_available") for c in cards),
               "override_reason": OVERRIDE_REASON if mode == "normal" else "",
               "recoveries": cards}
        out.update(self._mode_info(session_id))
        return out

    # -- the learning-mode switch (#214a, design note §6) -------------------------------

    def _sim_ok(self) -> Tuple[bool, str]:
        try:
            self._guard()
        except RecoveryError as exc:
            return False, exc.message
        return True, ""

    def mode_of(self, session_id: str) -> str:
        """The mode in force for the session: `normal` unless the session set
        `learning` AND this is the simulator (`guard.effective_mode`)."""
        with self._lock:
            want = (self._modes.get(session_id) or ("normal", ""))[0]
        if want != "learning":
            return "normal"
        ok, _why = self._sim_ok()
        return "learning" if ok else "normal"

    def _motion_running(self) -> Tuple[bool, str]:
        """Is a motion running (a task, a look or a flight holds the arm)?"""
        with self._lock:
            busy = [r for r in self._items.values() if r.state in ("looking", "flying")]
        if busy:
            return True, "a recovery is %s" % busy[0].state
        fn = getattr(self._executor, "motion_busy", None)
        try:
            if fn is not None and fn():
                return True, "the arm is moving"
        except Exception:                               # noqa: BLE001 - assume busy
            return True, "could not tell whether the arm is moving"
        return False, ""

    def _mode_info(self, session_id: str) -> Dict[str, Any]:
        ok, why = self._sim_ok()
        running, what = self._motion_running()
        with self._lock:
            changed = (self._modes.get(session_id) or ("normal", ""))[1]
        return {"learning_available": ok,
                "learning_unavailable_reason": "" if ok else
                ("learning mode runs only on the simulator: " + why),
                "mode_locked": running, "mode_locked_reason": what,
                "mode_changed_utc": changed,
                "mode_applies": "from the next proposal"}

    def get_mode(self, session_id: str) -> Dict[str, Any]:
        out = {"mode": self.mode_of(session_id)}
        out.update(self._mode_info(session_id))
        return out

    def set_mode(self, session_id: str, payload: Mapping[str, Any]
                 ) -> Tuple[int, Dict[str, Any]]:
        """Set the session's mode.  Refused off the simulator (forced `normal`),
        while a motion runs, and for any value but `normal` or `learning`."""
        mode = payload.get("mode")
        if mode not in ("normal", "learning"):
            raise RecoveryError("mode is normal or learning", 400, "bad_body")
        if mode == "learning":
            ok, why = self._sim_ok()
            if not ok:
                raise RecoveryError("learning mode runs only on the simulator: " + why,
                                    409, "not_simulator")
        running, what = self._motion_running()
        if running:
            raise RecoveryError("the mode cannot change while a motion runs (%s)" % what,
                                409, "motion_running")
        now = _utc(self._wall())
        with self._lock:
            before = (self._modes.get(session_id) or ("normal", ""))[0]
            self._modes[session_id] = (mode, now)
            self._modes.move_to_end(session_id)
            while len(self._modes) > MODE_SESSIONS:
                self._modes.popitem(last=False)
            self._mode_log.append({"session": session_id[:16], "from": before,
                                   "to": mode, "utc": now})
            del self._mode_log[:-64]
        log.info("recovery mode %s -> %s (session %s)", before, mode, session_id[:8])
        return 200, self.get_mode(session_id)

    def get_one(self, session_id: str, recovery_id: str) -> Dict[str, Any]:
        with self._lock:
            return self._card(self._owned(session_id, recovery_id))

    # -- plan ------------------------------------------------------------------------

    def plan(self, session_id: str, payload: Mapping[str, Any]) -> Tuple[int, Dict[str, Any]]:
        """Start planning every recovery that applies.  ``payload``: ``task_id``
        (the failed task, whose instruction decides the goal), optional
        ``trigger`` ({code, text}) and ``needed_posture`` (present | rest | null)."""
        self._guard()
        task_id = str(payload.get("task_id") or "")[:64]
        trigger = payload.get("trigger") or {}
        if not isinstance(trigger, Mapping):
            raise RecoveryError("trigger must be an object", 400, "bad_body")
        needed = payload.get("needed_posture", "__from_task__")
        if needed not in ("__from_task__", None, "present", "rest"):
            raise RecoveryError("needed_posture must be present, rest or null",
                                400, "bad_body")
        task = None
        if task_id and self._task_lookup is not None:
            try:
                task = self._task_lookup(session_id, task_id)
            except Exception as exc:                    # TaskError: not this session's
                raise RecoveryError(getattr(exc, "message", str(exc)),
                                    getattr(exc, "status", 404), "no_task")
        proposal = getattr(task, "proposal", None)
        task_type = getattr(proposal, "task_type", "") or ""
        if needed == "__from_task__":
            needed = NEEDED_POSTURE.get(task_type)
        evidence = dict(getattr(task, "execution_evidence", None) or {})
        code = str(trigger.get("code") or "")[:64] or (
            TRIGGER_RECOVERY_NEEDED if evidence.get("recovery_needed")
            else TRIGGER_MANUAL)
        text = str(trigger.get("text") or getattr(task, "detail", "") or "")[:400]
        snap = self._link.snapshot() if self._link is not None else None
        if snap is None:
            raise RecoveryError("I have no live view of the board, so I cannot "
                                "plan a recovery", 409, "no_live_scene")
        rec = _Recovery(uuid.uuid4().hex[:16], session_id, task_id)
        rec.trigger = {"code": code, "text": text}
        rec.goal = needed
        rec.previous = str(payload.get("previous_recovery_id") or "")[:32]
        rec.mode = self.mode_of(session_id)
        rec.original = {"task_type": task_type,
                        "text": str(getattr(proposal, "summary", "") or "")[:200],
                        "plan_id": str(getattr(proposal, "plan_id", "") or "")}
        history = None
        if rec.original["plan_id"] and hasattr(self._executor, "commanded_history"):
            history = self._executor.commanded_history(rec.original["plan_id"])
        job = {"trigger": rec.trigger, "needed_posture": needed,
               "scene_file": self._scene_file,
               "live": {k: list(v) for k, v in snap.objects.items()},
               "live_quats": {k: list(v) for k, v in snap.quats.items()},
               "history": history, "scene": self._scene_name_for_jobs(),
               "scene_revision": str(getattr(snap, "scene_revision", "") or "")}
        if rec.mode == "learning":
            with self._lock:
                rec.tried = self._tried_in_chain(session_id, rec.previous)
            job.update(mode="learning", tried=list(rec.tried), edges=self._edges())
        with self._lock:
            self._remember(rec)
        self._spawn(lambda: self._run_plan(rec, job))
        return 202, self.get_one(session_id, rec.recovery_id)

    def _remember(self, rec: _Recovery) -> None:
        self._items[rec.recovery_id] = rec
        mine = sorted((r for r in self._items.values() if r.session_id == rec.session_id),
                      key=lambda r: r.created)
        for old in mine[:-PER_SESSION]:
            self._items.pop(old.recovery_id, None)
        while len(self._items) > TOTAL:
            oldest = min(self._items.values(), key=lambda r: r.created)
            self._items.pop(oldest.recovery_id, None)

    def _set(self, rec: _Recovery, **kw: Any) -> None:
        with self._lock:
            for k, v in kw.items():
                setattr(rec, k, v)
            rec.updated = self._clock()

    def _run_plan(self, rec: _Recovery, job: Dict[str, Any]) -> None:
        from reachy_ai.tasks.recovery.plan import assert_learning_set, assert_normal_set
        t0 = self._clock()
        out = self._executor.run_recovery_job(
            "recovery_plan", job, on_phase=lambda n: self._set(rec, phase=n),
            should_cancel=lambda: rec.cancel, deadline_s=PLAN_DEADLINE_S)
        seconds = round(self._clock() - t0, 2)
        data = (out or {}).get("recovery") if (out or {}).get("status") == "planned" else None
        if not data:
            self._set(rec, state="failed", plan_seconds=seconds,
                      detail=str((out or {}).get("detail") or "planning failed"))
            return
        pset = data["proposal_set"]
        try:
            if pset.get("mode") != rec.mode:
                raise AssertionError("the set is %s mode, the recovery %s"
                                     % (pset.get("mode"), rec.mode))
            if rec.mode == "learning":
                assert_learning_set(pset)
                self._rank_with_experience(rec, pset)
                assert_learning_set(pset)
            else:
                assert_normal_set(pset)                # N2, on every set served
        except AssertionError as exc:
            log.error("a recovery set failed the %s-mode check: %s", rec.mode, exc)
            self._set(rec, state="failed", plan_seconds=seconds,
                      detail="the proposal set failed the %s-mode check: %s"
                             % (rec.mode, exc))
            return
        with self._lock:
            rec.proposal_set = pset
            rec.wires = dict(data.get("wires") or {})
            rec.look_points = dict(data.get("look_points") or {})
            rec.plan_seconds = seconds
            rec.present = dict(pset.get("start", {}).get("arm_joints") or {})
            offered = bool(pset.get("proposals")) or bool(pset.get("override_available"))
            rec.state = "ready" if offered else "refused"
            rec.detail = ("" if pset.get("proposals") else
                          str(pset.get("refusal") or "no recovery passed its checks"))
            rec.updated = self._clock()
        if rec.state == "refused":
            return                                     # today's refusal stands; nothing flew
        # the top proposal's look is taken at once; the others on request.  In
        # learning mode with no proposal, the override's look (its views are
        # what the operator confirms against).
        if pset.get("proposals"):
            first = pset["proposals"][0]["id"]
        else:
            with self._lock:
                choice, _why = self._override_choice(rec)
            first = choice["id"] if choice else None
        if not first:
            return
        try:
            self._look(rec, first)
        except Exception:                               # noqa: BLE001
            log.exception("the first look failed")

    def _scene_name_for_jobs(self) -> str:
        """The scene's NAME, as the task path sends it (`scene.name` in the executor's
        job): the ``name`` of the resolved scene document, read with the loader the
        panel's scene view uses (`scene_io.load_scene`), falling back to the file's
        stem.  It is what `rig_routes.check_route` looks a route up by.  It is NOT the
        simulator's scene REVISION (``initial``, ``rev1``...), which travels as its own
        field, ``scene_revision``: a revision in the name's place made a route flown in
        FWDCenterLabSivaPool read as "not flown in initial"."""
        if self._scene_name is None:
            name = ""
            try:
                from scene_io import load_scene
                name = str((load_scene(self._scene_file) or {}).get("name") or "")
            except Exception:                           # noqa: BLE001 - the stem stands in
                log.warning("could not read the scene name from %s", self._scene_file)
            self._scene_name = name or _scene_name(self._scene_file)
        return self._scene_name

    # -- look ------------------------------------------------------------------------

    def look(self, session_id: str, recovery_id: str, proposal_id: str
             ) -> Tuple[int, Dict[str, Any]]:
        self._guard()
        with self._lock:
            rec = self._owned(session_id, recovery_id)
            self._entry_any(rec, proposal_id)
            if rec.state not in ("ready", "stopped"):
                raise RecoveryError("this recovery is %s" % rec.state, 409, "busy")
        self._spawn(lambda: self._look(rec, proposal_id))
        return 202, self.get_one(session_id, recovery_id)

    def _motion_epoch(self) -> int:
        fn = getattr(self._executor, "motion_epoch", None)
        try:
            return int(fn()) if fn is not None else 0
        except Exception:                               # noqa: BLE001
            return 0

    def _grade_pose(self, rec: _Recovery, points: List[Dict[str, Any]]
                    ) -> Tuple[List[Dict[str, Any]], Dict[str, Any], bool]:
        """Grade ``points`` at the pose the neck is at: one swept capture per
        `MAX_SWEPT_POINTS` points (the arm is still, so the chunks agree), merged.
        Returns the graded records ``{"name", "seen", "hider", "hider_body"}``, the
        FIRST capture (its images and header) and whether the server named the
        hiding bodies (capability version 2)."""
        from reachy_ai.tasks import recovery_defaults as D
        from reachy_ai.tasks.recovery import look as L
        graded: List[Dict[str, Any]] = []
        first: Dict[str, Any] = {}
        steps: List[Any] = []
        has_hider = True
        for off in range(0, len(points), CHUNK_POINTS):
            chunk = points[off:off + CHUNK_POINTS]
            cap = self._link.capture_swept(chunk, depth_tol_m=D.CONFIRM_DEPTH_TOL_M,
                                           timeout_s=CAPTURE_TIMEOUT_S)
            if not cap.get("ok"):
                raise RuntimeError("the capture failed: %s" % cap.get("error"))
            if not first:
                first = cap
            steps.append(cap.get("sim_step"))
            sw = cap.get("swept") or {}
            seen = sw.get("seen") or []
            hl, hr = sw.get("hider_left"), sw.get("hider_right")
            names, classes = sw.get("hider_names") or [], sw.get("hider_classes") or []
            if hl is None or hr is None:
                has_hider = False
            for i, pt in enumerate(chunk):
                rec_i: Dict[str, Any] = {"name": pt["name"],
                                         "seen": bool(seen[i]) if i < len(seen) else False,
                                         "hider": None, "hider_body": None}
                if hl is not None and hr is not None and i < len(hl) and i < len(hr):
                    cls_l = classes[hl[i]] if 0 <= hl[i] < len(classes) else None
                    cls_r = classes[hr[i]] if 0 <= hr[i] < len(classes) else None
                    rec_i["hider"] = L.hider_of(cls_l, cls_r)
                    body = hl[i] if hl[i] >= 0 else hr[i]
                    rec_i["hider_body"] = names[body] if 0 <= body < len(names) else None
                graded.append(rec_i)
        first = dict(first, sim_steps=steps)
        return graded, first, has_hider

    def _exemption_record(self, decision: Any, pts_by_name: Mapping[str, List[float]],
                          graded_last: Mapping[str, Mapping[str, Any]], bound: Any,
                          total: int) -> Dict[str, Any]:
        """What the card and the record show of the robot-shadow exemption: the
        exempt count and fraction, the bound values, where the points are, the board
        read used and which bound refused."""
        from reachy_ai.tasks import recovery_defaults as D
        from reachy_ai.tasks.recovery import look as L
        names = [L.point_name(i) for i in decision.exempt]
        xyz = [pts_by_name[n] for n in names if n in pts_by_name]
        bodies: Dict[str, int] = {}
        for n in names:
            b = (graded_last.get(n) or {}).get("hider_body")
            if b:
                bodies[b] = bodies.get(b, 0) + 1
        rec: Dict[str, Any] = {
            "exempt": len(decision.exempt), "total": total,
            "denominator": ("sampled swept points inside the workspace, after the "
                            "start-volume exclusion"),
            "fraction": round(decision.shadow_fraction, 5),
            "bound_a": {"max_fraction": D.LOOK_ROBOT_SHADOW_MAX_FRACTION,
                        "ok": decision.shadow_fraction <= D.LOOK_ROBOT_SHADOW_MAX_FRACTION},
            "bound_b": bound.to_dict() if bound is not None else None,
            "blocked_by_environment": len(decision.blocked_by_environment),
            "out_of_frame": len(decision.out_of_frame),
            "nearest_body": max(bodies, key=bodies.get) if bodies else None,
            "hiding_bodies": bodies,
            "refused_by": decision.refused_by,
            "input_source": "sim_truth"}
        if xyz:
            arr = [list(map(float, p)) for p in xyz]
            lo = [min(p[k] for p in arr) for k in range(3)]
            hi = [max(p[k] for p in arr) for k in range(3)]
            rec["bbox_m"] = {"min": [round(v, 4) for v in lo], "max": [round(v, 4) for v in hi]}
            if bound is not None:
                rec["board_points"], rec["off_board_points"] = bound.on_board, bound.off_board
        rec["_xyz"] = [list(map(float, p)) for p in xyz]          # internal: not served
        return rec

    def _board_check(self, exempt_xyz: List[List[float]], epoch: int) -> Tuple[Any, Any]:
        """Bound (b): take a board read now (after the last arm motion, so at the
        current epoch) and check the exempt points against it."""
        import numpy as _np
        from reachy_ai.tasks.recovery import board_bound as BB
        now = self._clock()
        read = None
        if self._board_reader is not None:
            try:
                read = self._board_reader(epoch, now)
            except Exception:                           # noqa: BLE001
                log.exception("could not take a board read")
        bound = BB.check_board_bound(_np.array(exempt_xyz, dtype=float).reshape(-1, 3),
                                     read, motion_epoch_now=epoch, now=now)
        return read, bound

    def _look(self, rec: _Recovery, proposal_id: str) -> None:
        from reachy_ai.tasks import recovery_defaults as D
        from reachy_ai.tasks.recovery import look as L
        plan = rec.look_points.get(proposal_id) or {}
        poses = plan.get("poses") or []
        epoch = self._motion_epoch()
        state: Dict[str, Any] = {"proposal_id": proposal_id, "state": "looking",
                                 "poses": [], "decision": None, "artifacts": [],
                                 "total": int(plan.get("total") or 0),
                                 "cover": plan.get("cover"),
                                 "predicted_seen_fraction": plan.get("predicted_seen_fraction"),
                                 "workspace": copy.deepcopy(plan.get("workspace")),
                                 "motion_epoch": epoch,
                                 "input_source": "sim_truth", "zoom": "out",
                                 "note": ("the look grades simulator truth by line "
                                          "of sight; it never feeds the plan")}
        with self._lock:
            rec.looks[proposal_id] = state
            rec.state = "looking"
        graded: List[List[Dict[str, Any]]] = []
        pts_by_name: Dict[str, List[float]] = {}
        previous_zoom: Optional[List[Any]] = None
        decision = None
        has_hider = True
        unframeable = int(plan.get("unframeable") or 0)
        unplanned = int(plan.get("unplanned") or 0) + int(plan.get("truncated") or 0)
        try:
            if unframeable:
                poses = []                  # no neck pose frames them: refuse, no motion
            for k, pose in enumerate(poses):
                if rec.cancel:
                    raise RuntimeError("cancelled")
                res = self._executor.run_recovery_job(
                    "recovery_look", {"neck": pose["neck"]},
                    on_phase=lambda n: self._set(rec, phase=n),
                    should_cancel=lambda: rec.cancel, deadline_s=LOOK_DEADLINE_S)
                if res.get("status") != "looked":
                    raise RuntimeError(res.get("detail") or "the neck did not move")
                look = res.get("look") or {}
                if previous_zoom is None:
                    previous_zoom = look.get("previous_zoom")
                recs, cap, got_hider = self._grade_pose(rec, pose["points"])
                has_hider = has_hider and got_hider
                for pt in pose["points"]:
                    pts_by_name[pt["name"]] = pt["xyz"]
                graded.append(recs)
                files = self._save_images(rec, proposal_id, k, cap)
                sw = cap.get("swept") or {}
                names = [p["name"] for p in pose["points"]]
                seen = [1 if r["seen"] else 0 for r in recs]
                hid = {}
                for r in recs:
                    if r["hider"]:
                        hid[r["hider"]] = hid.get(r["hider"], 0) + 1
                entry = {"pose": k, "neck": pose["neck"],
                         "sim_step": cap.get("sim_step"), "sim_steps": cap.get("sim_steps"),
                         "sim_time_s": cap.get("sim_time_s"),
                         "scene_revision": cap.get("scene_revision"),
                         "zoom_level": cap.get("zoom_level"),
                         "points": len(names), "seen": int(sum(seen)),
                         "unseen": len(names) - int(sum(seen)),
                         "predicted_seen": pose.get("predicted_seen"),
                         "occluders": sw.get("occluders") or {}, "hiders": hid,
                         # the per-point grades, each carrying this capture's sim_step:
                         # kept for the record, not served to the page
                         "grades": {"sim_step": cap.get("sim_step"),
                                    "first_point": names[0] if names else None,
                                    "seen": seen, "count": len(names)},
                         "neck_settled": look.get("settled"),
                         "neck_measured": look.get("neck_measured"), "images": files,
                         "input_source": "sim_truth"}
                with self._lock:
                    state["poses"].append(entry)
                    state["artifacts"].extend(
                        f for f in files.values() if f)
                max_f = D.LOOK_ROBOT_SHADOW_MAX_FRACTION if has_hider else None
                decision = L.look_decision_from_summary(
                    state["total"], len(poses), unframeable, unplanned, graded,
                    robot_shadow_max_fraction=max_f)
                if decision.action != L.NEXT_POSE:
                    break
            if decision is None:
                decision = L.look_decision_from_summary(
                    state["total"], len(poses), unframeable, unplanned, graded,
                    robot_shadow_max_fraction=(D.LOOK_ROBOT_SHADOW_MAX_FRACTION
                                               if has_hider else None))
                if state["total"] == 0 and not poses:
                    decision = L.LookDecision(L.PROCEED, 0, 0, (), None,
                                              "there is nothing to see")
            ddict = decision.to_dict()
            if decision.exempt or decision.refused_by in ("bound_a",):
                last = {r["name"]: r for pose_recs in graded for r in pose_recs}
                bound = None
                if decision.action == L.PROCEED and decision.exempt:
                    names_ex = [L.point_name(i) for i in decision.exempt]
                    read, bound = self._board_check(
                        [pts_by_name[n] for n in names_ex if n in pts_by_name], epoch)
                    if read is not None:
                        state["_board_read"] = read
                    if not bound.ok:
                        decision = dataclasses.replace(
                            decision, action=L.REFUSE, refused_by="bound_b",
                            reason=bound.reason)
                        ddict = decision.to_dict()
                state["exemption"] = self._exemption_record(
                    decision, pts_by_name, last, bound, state["total"])
            elif unplanned or unframeable:
                pass
            if state.get("workspace"):
                # the look's own figures beside the counts: the shadow fraction of
                # the INSIDE points (the bound a denominator is `inside`)
                state["workspace"]["shadow_fraction"] = round(decision.shadow_fraction, 5)
                state["workspace"]["exempt"] = len(decision.exempt)
                state["workspace"]["refused_by"] = decision.refused_by
            state["decision"] = ddict
            state["state"] = decision.action
        except Exception as exc:                        # noqa: BLE001 - the look refuses
            state["decision"] = {"action": "refuse", "reason": "the look failed: %s" % exc,
                                 "coverage_fraction": 0.0, "input_source": "sim_truth",
                                 "refused_by": "coverage"}
            state["state"] = "refuse"
        finally:
            if previous_zoom:
                try:
                    self._executor.run_recovery_job(
                        "recovery_look", {"restore_zoom": previous_zoom},
                        deadline_s=LOOK_DEADLINE_S)
                except Exception:                       # noqa: BLE001
                    log.exception("could not restore the zoom")
            with self._lock:
                if rec.state == "looking":
                    pset = rec.proposal_set
                    rec.state = ("ready" if pset.get("proposals") or pset.get("override")
                                 else rec.state)

    def _save_images(self, rec: _Recovery, proposal_id: str, k: int,
                     cap: Mapping[str, Any]) -> Dict[str, Any]:
        out: Dict[str, Any] = {}
        directory = self._artifact_dir or _P_artifact_dir()
        step = cap.get("sim_step")
        try:
            os.makedirs(directory, exist_ok=True)
        except OSError:
            return out
        for cam, key in (("left_camera", "left"), ("right_camera", "right")):
            data = base64.b64decode(((cap.get("cameras") or {}).get(cam) or {})
                                    .get("jpeg_b64") or "")
            if not data:
                out[key] = None
                continue
            stem = "recovery_%s_%s_pose%d_step%s_%s" % (
                rec.recovery_id, _slug(proposal_id), k, step, key)
            path = os.path.join(directory, stem + ".jpg")
            try:
                with open(path, "wb") as handle:
                    handle.write(data)
                out[key] = {"path": path, "sha256": hashlib.sha256(data).hexdigest(),
                            "bytes": len(data), "sim_step": step}
            except OSError:
                out[key] = None
        return out

    # -- confirm ---------------------------------------------------------------------

    def confirm(self, session_id: str, recovery_id: str, proposal_id: str
                ) -> Tuple[int, Dict[str, Any]]:
        """The operator's confirm of ONE proposal, after its look.  Starts the
        flight (202).  A confirm is for this proposal only and is spent by use."""
        self._guard()
        with self._lock:
            rec = self._owned(session_id, recovery_id)
            entry = self._proposal_entry(rec, proposal_id)
            if rec.state in ("flying", "looking", "planning"):
                raise RecoveryError("this recovery is %s" % rec.state, 409, "busy")
            if rec.state not in ("ready", "stopped"):
                raise RecoveryError("this recovery is %s" % rec.state, 409, "not_ready")
            if any(c["proposal_id"] == proposal_id for c in rec.confirms):
                raise RecoveryError("this proposal was already confirmed", 409,
                                    "already_confirmed")
            look = rec.looks.get(proposal_id)
            if not look or (look.get("decision") or {}).get("action") != "proceed":
                raise RecoveryError(
                    "I will not fly a proposal I have not seen the whole of: "
                    "its look has not proceeded (%s)"
                    % ((look or {}).get("decision") or {}).get("reason", "no look yet"),
                    409, "not_seen")
            epoch = self._motion_epoch()
            if look.get("motion_epoch") is not None and look["motion_epoch"] != epoch:
                raise RecoveryError(
                    "the arm moved after this proposal's look was taken, so what it "
                    "saw may be out of date: take the look again", 409, "stale_look")
            ex = look.get("exemption") or {}
            if ex.get("exempt") and ex.get("_xyz"):
                # bound (b) again at the confirm: a read older than its limit is
                # replaced by a fresh one, taken now at the same epoch
                read, bound = self._board_check(ex["_xyz"], epoch)
                if not bound.ok:
                    raise RecoveryError(bound.reason, 409, "board_not_read")
                ex["bound_b"] = bound.to_dict()
            rec.confirms.append({"proposal_id": proposal_id,
                                 "wall_utc": _utc(self._wall()),
                                 "mono": self._clock()})
            rec.state = "flying"
            rec.cancel = False
            rec.updated = self._clock()
        try:
            self._spawn(lambda: self._fly(rec, proposal_id, entry))
        except RecoveryError:
            self._set(rec, state="ready")
            with self._lock:
                rec.confirms = [c for c in rec.confirms if c["proposal_id"] != proposal_id]
            raise
        return 202, self.get_one(session_id, recovery_id)

    def _fly(self, rec: _Recovery, proposal_id: str, entry: Dict[str, Any],
             override: Optional[Mapping[str, Any]] = None) -> None:
        snap = self._link.snapshot() if self._link is not None else None
        started = self._clock()
        if snap is None:
            self._finish(rec, proposal_id, entry, {
                "status": "failed", "detail": "I lost the live view of the board, "
                "so I will not fly"}, started, None)
            return
        job = {"candidate": rec.wires[proposal_id], "then": list(entry.get("then") or []),
               "scene_file": self._scene_file,
               "scene": self._scene_name_for_jobs(),
               "scene_revision": str(getattr(snap, "scene_revision", "") or ""),
               "live": {k: list(v) for k, v in snap.objects.items()},
               "live_quats": {k: list(v) for k, v in snap.quats.items()}}
        if rec.mode == "learning":
            job["mode"] = "learning"
            if override is not None:
                job["override"] = {
                    "signature": list(override.get("signature") or []),
                    "predicted_contacts": [list(p.get("bodies") or [])
                                           for p in override.get("predicted_contacts") or []],
                    # what the card showed at the second confirm (#248b): the flight
                    # job's fresh rollout may predict nothing beyond it
                    "shown": {"pairs": [list(a.get("bodies") or [])
                                        for a in override.get("accepted_pairs") or []],
                              "objects": sorted(((override.get("rollout") or {})
                                                 .get("displacement_mm") or {}))}}
        out = self._executor.run_recovery_job(
            "recovery_fly", job, on_phase=lambda n: self._set(rec, phase=n),
            should_cancel=lambda: rec.cancel, deadline_s=FLIGHT_DEADLINE_S, flight=True)
        self._finish(rec, proposal_id, entry, out or {}, started, snap)

    def _back_to_the_card(self, rec: _Recovery, proposal_id: str, out: Dict[str, Any]
                          ) -> None:
        """#248b (owner decision D1): the override's fresh rollout predicted a pair
        or a moved object the card did not show.  Nothing moved and no attempt is
        recorded; the card shows the NEW prediction and asks for a new second
        confirm (the first confirm stands if the choice is still the best)."""
        ev = out.get("evidence") or {}
        with self._lock:
            if ev.get("rollout"):
                rec.override_fresh[proposal_id] = dict(ev["rollout"])
            rec.reconfirms.append({
                "candidate": proposal_id, "wall_utc": _utc(self._wall()),
                "new_prediction": ev.get("new_prediction"),
                "accepted_set": ev.get("accepted_set"),
                "shown": ev.get("shown"),
                "rollout_state_sha256": (ev.get("rollout") or {}).get("state_sha256"),
                "detail": str(out.get("detail") or "")})
            rec.override_confirmed = None
            rec.confirms = [c for c in rec.confirms if not c.get("override")]
            rec.state = "ready"
            rec.detail = str(out.get("detail") or "")
            rec.cancel = False
            rec.updated = self._clock()

    def _finish(self, rec: _Recovery, proposal_id: str, entry: Dict[str, Any],
                out: Dict[str, Any], started: float, before: Any) -> None:
        if entry.get("override") and (out.get("evidence") or {}).get("reconfirm"):
            self._back_to_the_card(rec, proposal_id, out)
            return
        seconds = round(self._clock() - started, 2)
        evidence = (out.get("evidence") or {}).get("recovery") or {}
        status = str(out.get("status") or "failed")
        flight = {"proposal_id": proposal_id, "status": status,
                  "detail": str(out.get("detail") or ""), "seconds": seconds,
                  "final_posture": out.get("final_posture"),
                  "start_posture": out.get("start_posture"),
                  "stop_reason": out.get("stop_reason") or
                  (evidence.get("flight") or {}).get("stop_reason"),
                  "evidence": evidence,
                  # #248: the rollout from the state it was about to fly from
                  # (in the evidence when it flew, beside it when it refused)
                  "rollout": (evidence.get("rollout")
                              or (out.get("evidence") or {}).get("rollout"))}
        if entry.get("override"):
            after = self._link.snapshot() if self._link is not None else None
            from reachy_ai.tasks.recovery import override as OV
            flight["override"] = True
            flight["consequences"] = OV.consequences(
                evidence.get("flight") or {},
                before=dict(getattr(before, "objects", None) or {}),
                after=dict(getattr(after, "objects", None) or {}))
            flight["consequences"]["final_posture"] = out.get("final_posture")
            flight["predicted"] = {"failing_checks": entry.get("failing_checks"),
                                   "predicted_board_disturbed": bool(
                                       (entry.get("board_warning") or {})
                                       .get("predicted_board_disturbed")),
                                   "predicted_contacts": entry.get("predicted_contacts"),
                                   "signature": entry.get("signature")}
        arrived = status == "moved"
        # the instruction resumes from PRESENT (goal PRESENT), never a blind lift
        continued: Optional[Dict[str, Any]] = None
        if (arrived and rec.goal == "present"
                and out.get("final_posture") == "present"):
            continued = self._continue(rec)
            flight["continued"] = continued
        with self._lock:
            rec.flights.append(flight)
        # AFTER the lease and the motion lock are released (they were, in the
        # executor's `finally`): the durable record, written BEFORE the card says
        # the flight is over, so a reader that sees the end also sees its record
        # (and, in learning mode, the rating it asks for).
        tid = self._write_record(rec, entry, flight)
        if tid and (rec.mode == "learning" or entry.get("kind") == "promoted_strategy"):
            self._after_record(rec, tid)
        with self._lock:
            if arrived:
                rec.state = "done"
                rec.detail = ("the arm is at %s" % out.get("final_posture")
                              + ((". " + continued["detail"]) if continued else ""))
            elif status == "cancelled":
                rec.state = "cancelled"
                rec.detail = flight["detail"] or "stopped"
            else:
                rec.state = "stopped"
                rec.detail = flight["detail"] or "the recovery stopped"
            rec.updated = self._clock()

    def _after_record(self, rec: _Recovery, trial_id: str) -> None:
        """After a record: demote what an unclean flight flew (a learned edge in
        learning mode; a promoted strategy in normal mode), and keep the
        candidates' evidence from pruning.  Never raises."""
        try:
            from reachy_ai.experience.store import ExperienceStore
            from reachy_ai.tasks.recovery import learning as LR
            with ExperienceStore.open(self._db()) as store:
                demoted = self._demote_after(store, rec, trial_id)
                if rec.mode == "learning":
                    LR.mark_candidates(store)
            if demoted:
                with self._lock:
                    rec.demotions.append(demoted)
        except Exception:                               # noqa: BLE001
            log.exception("could not update promotions after %s", trial_id)

    def _continue(self, rec: _Recovery) -> Dict[str, Any]:
        """Resume the original instruction from PRESENT, when it is one that can
        be resumed.  A lift or a placement is not resumed blind."""
        task_type = rec.original.get("task_type")
        if task_type not in CONTINUABLE or self._continue_task is None:
            return {"continued": False, "detail": (
                "the arm is at PRESENT; %s is not resumed automatically, say it "
                "again when the board is as you want it" % (task_type or "the instruction"))}
        try:
            ok, detail = self._continue_task(rec.session_id, rec.task_id)
        except Exception as exc:                        # noqa: BLE001
            return {"continued": False, "detail": "could not resume: %s" % exc}
        return {"continued": bool(ok), "detail": detail}

    # -- the operator override (#214a, design note §3) --------------------------------

    def override(self, session_id: str, payload: Mapping[str, Any]
                 ) -> Tuple[int, Dict[str, Any]]:
        """The operator override: LEARNING MODE AND THE SIMULATOR ONLY.

        ``action`` "select" is the FIRST confirm: it selects the override's
        candidate (the best failing one) and takes its look, whose views and
        unseen points the card shows.  ``action`` "confirm" is the SECOND,
        explicit confirm: it must carry ``confirm_text`` equal to "move despite the
        consequence", come after the selection and the look, with the arm where
        the look saw it; it flies.  In normal mode, or with the session switched
        to normal since the plan, it refuses with `OVERRIDE_REASON`."""
        from reachy_ai.tasks.recovery import override as OV
        from reachy_ai.tasks.recovery.plan import OVERRIDE_REASON
        mode = self.mode_of(session_id)
        if mode != "learning":
            return 409, {"error": OVERRIDE_REASON, "code": "override_unavailable",
                         "mode": mode, "override_available": False}
        self._guard()
        action = str(payload.get("action") or "")
        if action not in ("select", "confirm"):
            raise RecoveryError("action is select or confirm", 400, "bad_body")
        rid = str(payload.get("recovery_id") or "")
        with self._lock:
            rec = self._owned(session_id, rid)
            if rec.mode != "learning":
                return 409, {"error": OVERRIDE_REASON + " (this recovery was planned in "
                             "normal mode; plan again)", "code": "override_unavailable",
                             "mode": rec.mode, "override_available": False}
            if rec.state not in ("ready",):
                raise RecoveryError("this recovery is %s" % rec.state, 409, "not_ready")
            choice, why = self._override_choice(rec)
            if choice is None:
                raise RecoveryError(why, 409, "override_unavailable")
            asked = str(payload.get("candidate") or choice["id"])
            if asked != choice["id"]:
                raise RecoveryError("the override's candidate is %s, not %s"
                                    % (choice["id"], asked), 409, "wrong_candidate")
            if action == "select":
                rec.override_selected = {"candidate": choice["id"],
                                         "wall_utc": _utc(self._wall()),
                                         "mono": self._clock(), "confirm": "first"}
                rec.updated = self._clock()
                need_look = choice["id"] not in rec.looks
            else:
                sel = rec.override_selected
                if not sel or sel.get("candidate") != choice["id"]:
                    raise RecoveryError("select the override's candidate first (the first "
                                        "confirm)", 409, "not_selected")
                if str(payload.get("confirm_text") or "") != OV.SECOND_CONFIRM_TEXT:
                    raise RecoveryError('the second confirm must say "%s"'
                                        % OV.SECOND_CONFIRM_TEXT, 409, "not_confirmed")
                look = rec.looks.get(choice["id"]) or {}
                if (look.get("decision") or {}).get("action") not in ("proceed", "refuse"):
                    raise RecoveryError("the override's look has not been taken: its "
                                        "views are part of what you confirm", 409,
                                        "not_seen")
                epoch = self._motion_epoch()
                if look.get("motion_epoch") is not None and look["motion_epoch"] != epoch:
                    raise RecoveryError("the arm moved after the override's look was "
                                        "taken: take the look again", 409, "stale_look")
                rec.override_confirmed = {"candidate": choice["id"],
                                          "wall_utc": _utc(self._wall()),
                                          "mono": self._clock(), "confirm": "second",
                                          "text": OV.SECOND_CONFIRM_TEXT}
                rec.confirms.append({"proposal_id": choice["id"], "override": True,
                                     "first_utc": sel.get("wall_utc"),
                                     "wall_utc": rec.override_confirmed["wall_utc"],
                                     "mono": self._clock(),
                                     "text": OV.SECOND_CONFIRM_TEXT})
                rec.state = "flying"
                rec.cancel = False
                rec.updated = self._clock()
                need_look = False
        if action == "select":
            if need_look:
                self._spawn(lambda: self._look(rec, choice["id"]))
            return 202, self.get_one(session_id, rid)
        entry = dict(choice, strategy="override", override=True)
        try:
            self._spawn(lambda: self._fly(rec, choice["id"], entry, override=choice))
        except RecoveryError:
            with self._lock:
                rec.state = "ready"
                rec.override_confirmed = None
                rec.confirms = [c for c in rec.confirms if not c.get("override")]
            raise
        return 202, self.get_one(session_id, rid)

    def _override_choice(self, rec: _Recovery) -> Tuple[Optional[Dict[str, Any]], str]:
        """The override's candidate now (the first of `_override_ranked`), or None
        and why.  Under the lock."""
        ranked, why = self._override_ranked(rec)
        return (ranked[0] if ranked else None), why

    def _override_ranked(self, rec: _Recovery) -> Tuple[List[Dict[str, Any]], str]:
        """Every override choice in rank order (empty, and why, when none is
        available).  Under the lock.

        Available when the set has no proposal (none passed), or once every
        proposal's look has refused; the candidate is then the best of the plan's
        failing choices and the look-refused proposals: FIRST by the physics
        rollout's movable objects touched and their displacement (#248, the owner's
        decision on #253; no rollout ranks last), then `override.rank_key`'s order
        (fewest failing checks, smallest worst violation, the goal's posture, the
        shortest path)."""
        from reachy_ai.tasks.recovery import override as OV
        from reachy_ai.tasks.recovery import rollout as RO
        pset = rec.proposal_set or {}
        ov = pset.get("override") or {}
        choices = list(ov.get("choices") or [])
        props = list(pset.get("proposals") or [])
        if props:
            pending = [p["id"] for p in props
                       if ((rec.looks.get(p["id"]) or {}).get("decision") or {}).get("action")
                       != "refuse"]
            if pending:
                return [], ("the override is offered only when no proposal passes: "
                            "%d proposal(s) are left (%s)" % (len(pending), pending[0]))
            for p in props:                    # every look refused: they fail the look
                look = rec.looks.get(p["id"]) or {}
                choices.append(dict(
                    p, failing_checks=[{"rule": "look", "rule_name": "the look",
                                        "pair": "", "detail": (look.get("decision") or {})
                                        .get("reason", "")}],
                    failing_count=1, worst_violation_mm=0.0, failed_by=["look"],
                    signature=OV.signature([{"rule": "look", "pair": ""}]),
                    predicted_contacts=list(p.get("predicted_contacts") or []),
                    second_confirm_text=OV.SECOND_CONFIRM_TEXT))
        choices = [c for c in choices if c.get("arrival_posture") in OV.TARGETS
                   and c["id"] in rec.wires]
        # #248b (decision D1): a choice whose flight job sent the operator back to
        # the card carries its FRESH rollout; every choice lists what its flight
        # would accept (the model's pairs and the rollout's, with the bounds).
        fresh = getattr(rec, "override_fresh", {}) or {}
        choices = [dict(c, rollout=fresh.get(c["id"], c.get("rollout")),
                        accepted_pairs=RO.accepted_set(
                            c.get("predicted_contacts"),
                            fresh.get(c["id"], c.get("rollout"))),
                        acceptance=RO.acceptance_bounds(),
                        board_warning=RO.board_warning(
                            fresh.get(c["id"], c.get("rollout")))) for c in choices]
        if not choices:
            return [], ("no failing candidate goes to PRESENT or REST, so there is "
                        "nothing to override")
        goal = rec.goal

        def key(c):
            return RO.object_key_of(c.get("rollout")) + (
                    int(c.get("failing_count") or 0),
                    float(c.get("worst_violation_mm") or 0.0),
                    0 if goal and c.get("arrival_posture") == goal else 1,
                    float((c.get("path_summary") or {}).get("swept_joint_deg") or 0.0),
                    c["id"])
        return sorted(choices, key=key), ""

    # -- ratings (#214a, design note §5.3) ------------------------------------------------

    def rate(self, session_id: str, payload: Mapping[str, Any]) -> Tuple[int, Dict[str, Any]]:
        """The operator's rating of one learning-mode attempt: ``recovery_id``,
        ``record_id`` (one of the recovery's records), ``rating`` (good,
        acceptable, bad) and an optional ``note``.  Learning mode only: a normal
        record is never rated, and no rating is taken while the session is in
        normal mode."""
        from reachy_ai.tasks.recovery import records as RC
        if self.mode_of(session_id) != "learning":
            raise RecoveryError("ratings exist only in learning mode", 409,
                                "rating_unavailable")
        rid = str(payload.get("recovery_id") or "")
        tid = str(payload.get("record_id") or "")
        rating = str(payload.get("rating") or "")
        if rating not in RC.RATINGS:
            raise RecoveryError("rating is one of %s" % ", ".join(RC.RATINGS), 400, "bad_body")
        with self._lock:
            rec = self._owned(session_id, rid)
            if rec.mode != "learning":
                raise RecoveryError("a normal-mode record is never rated", 409,
                                    "rating_unavailable")
            if tid not in rec.record_ids:
                raise RecoveryError("no such record in this recovery", 404, "no_record")
        from reachy_ai.experience.store import ExperienceStore
        from reachy_ai.tasks.recovery import guard as G, learning as LR
        try:
            with ExperienceStore.open(self._db()) as store:
                out = RC.rate_recovery_record(store, tid, rating,
                                              str(payload.get("note") or ""),
                                              rated_at_utc=_utc(self._wall()),
                                              session_id=session_id[:16])
                demoted = self._demote_after(store, rec, tid, rating=rating)
                LR.mark_candidates(store)
        except (ValueError, G.RecoveryRefused) as exc:
            raise RecoveryError(str(exc), 409, "rating_refused")
        with self._lock:
            rec.ratings[tid] = {k: out[k] for k in ("rating", "rating_note", "rated_at_utc")}
            if demoted:
                rec.demotions.append(demoted)
        return 200, self.get_one(session_id, rid)

    # -- promotion: the owner's approval and revocation (#214a, §5.4, §5.5) ------------------

    def learning(self, session_id: str) -> Dict[str, Any]:
        """The promotion records (in force, demoted and revoked), the candidates
        waiting for the owner, the policy version and K.  The list is the same in
        both modes (§6); approving and revoking need learning mode."""
        from reachy_ai.experience.store import ExperienceStore
        from reachy_ai.tasks import recovery_defaults as D
        from reachy_ai.tasks.recovery import learning as LR
        recs: List[Dict[str, Any]] = []
        cands: List[Dict[str, Any]] = []
        error = ""
        try:
            with ExperienceStore.open(self._db()) as store:
                recs = LR.records(store)
                cands = LR.candidates(store)
        except Exception as exc:                        # noqa: BLE001 - shown, not raised
            log.exception("could not read the promotion records")
            error = "could not read the experience store: %s" % exc
        return {"mode": self.mode_of(session_id), "k": D.PROMOTION_K,
                "policy_version": LR.PROMOTION_POLICY_VERSION,
                "records": [_public_record(r) for r in recs],
                "in_force": LR.manifest_entry(LR.in_force(recs)),
                "manifest": LR.manifest_entry(recs),
                "candidates": cands, "promotable_strategies": list(LR.PROMOTABLE_STRATEGIES),
                "error": error}

    def approve(self, session_id: str, payload: Mapping[str, Any]
                ) -> Tuple[int, Dict[str, Any]]:
        """The OWNER's approval, in the panel, recorded with who (``approver``) and
        when.  ``group_id``: a learned-edge candidate; or ``strategy_id`` with
        ``scope`` and ``acceptance_ref``: a §4 strategy into normal mode.  Learning
        mode only; never the operator's confirm or rating."""
        from reachy_ai.experience.store import ExperienceStore
        from reachy_ai.tasks.recovery import learning as LR
        self._learning_only(session_id, "promotion")
        approver = str(payload.get("approver") or "").strip()
        if not approver:
            raise RecoveryError("an approval names its approver", 400, "no_approver")
        if payload.get("approve") is not True:
            raise RecoveryError("an approval says approve: true", 400, "not_approved")
        config = self._config()
        try:
            with ExperienceStore.open(self._db()) as store:
                if payload.get("group_id"):
                    rid = LR.approve_edge(store, str(payload["group_id"])[:32],
                                          approver=approver, when_utc=_utc(self._wall()),
                                          session_id=session_id[:16], config=config,
                                          scene_name=self._scene_name_for_jobs())
                else:
                    rid = LR.approve_strategy(
                        store, str(payload.get("strategy_id") or ""),
                        scope=dict(payload.get("scope") or {}),
                        acceptance_ref=dict(payload.get("acceptance_ref") or {}),
                        approver=approver, when_utc=_utc(self._wall()),
                        session_id=session_id[:16], config=config)
        except LR.PromotionError as exc:
            raise RecoveryError(str(exc), 409, "promotion_refused")
        log.info("promotion %s approved by %s", rid, approver[:32])
        return 200, dict(self.learning(session_id), approved=rid)

    def revoke(self, session_id: str, payload: Mapping[str, Any]
               ) -> Tuple[int, Dict[str, Any]]:
        """The owner's revocation of an approval: ``record_id``, ``who`` and
        ``reason``, recorded with the time.  Learning mode only."""
        from reachy_ai.experience.store import ExperienceStore
        from reachy_ai.tasks.recovery import learning as LR
        self._learning_only(session_id, "revoking a promotion")
        who = str(payload.get("who") or payload.get("approver") or "").strip()
        if not who:
            raise RecoveryError("a revocation names who revokes it", 400, "no_approver")
        try:
            with ExperienceStore.open(self._db()) as store:
                LR.revoke(store, str(payload.get("record_id") or "")[:64], who=who,
                          when_utc=_utc(self._wall()), why=str(payload.get("reason") or ""))
        except LR.PromotionError as exc:
            raise RecoveryError(str(exc), 409, "revoke_refused")
        return 200, self.learning(session_id)

    def _learning_only(self, session_id: str, what: str) -> None:
        if self.mode_of(session_id) != "learning":
            raise RecoveryError("%s exists only in learning mode" % what, 409,
                                "learning_only")
        self._guard()

    # -- what learning mode reads from the store -------------------------------------------

    def _tried_in_chain(self, session_id: str, previous: str) -> List[Dict[str, Any]]:
        """The flights of this recovery's chain (``previous_recovery_id`` back) that
        stopped, newest first: what a learning-mode re-plan treats as failed.
        Under the lock."""
        out: List[Dict[str, Any]] = []
        seen = set()
        rid = previous
        while rid and rid not in seen and len(seen) < MAX_CHAIN:
            seen.add(rid)
            prev = self._items.get(rid)
            if prev is None or prev.session_id != session_id:
                break
            for f in reversed(prev.flights):
                if f.get("status") == "moved":
                    continue
                entry = _proposal_of(prev, f["proposal_id"])
                if entry is None:
                    continue
                stop = _stop_contact(f)
                out.append({"candidate": f["proposal_id"],
                            "kind": str((prev.wires.get(f["proposal_id"]) or {}).get("kind")
                                        or entry.get("kind") or ""),
                            "stop_reason": f.get("stop_reason") or f.get("status"),
                            "detail": str(f.get("detail") or "")[:240],
                            "stop_pair": stop.get("pair"),
                            "stop_depth_m": stop.get("depth_m"),
                            "recovery_id": rid})
            rid = prev.previous
        return out[:MAX_TRIED]

    def _edges(self) -> List[Dict[str, Any]]:
        """The learned edges in force for this identity and scene (bounded)."""
        try:
            from reachy_ai.experience.store import ExperienceStore
            from reachy_ai.motion import rig_routes as R
            from reachy_ai.tasks.recovery import learning as LR
            config = self._config()
            with ExperienceStore.open(self._db()) as store:
                recs = LR.records(store)
            return LR.edges_for(recs, config.simulator_identity.to_dict(),
                                R.geometry_scene(self._scene_name_for_jobs()))
        except Exception:                               # noqa: BLE001 - no edges, not a crash
            log.exception("could not read the learned edges")
            return []

    def _rank_with_experience(self, rec: _Recovery, pset: Dict[str, Any]) -> None:
        """Rank a learning set with the store (§2.3, §5.3), in place."""
        try:
            from reachy_ai.experience.store import ExperienceStore
            from reachy_ai.tasks.recovery import learning as LR
            from reachy_ai.tasks.recovery import records as RC
            config = self._config()
            start = pset.get("start") or {}
            present = dict(start.get("arm_joints") or {})
            present["r_gripper"] = float(start.get("gripper_deg") or 0.0)
            key = RC.context_key("arm", "-", "-", self._scene_name_for_jobs(),
                                 trigger_code=rec.trigger.get("code", ""),
                                 present=present)
            with ExperienceStore.open(self._db()) as store:
                items = LR.attempts(store)
            LR.apply_experience(pset, LR.experience_for(
                items, key, config.simulator_identity.to_dict()))
        except AssertionError:
            raise
        except Exception:                               # noqa: BLE001 - unranked, not a crash
            log.exception("could not rank the learning set with the store")

    def _demote_after(self, store, rec: _Recovery, trial_id: str, *,
                      rating: Optional[str] = None,
                      spec: Optional[Mapping[str, Any]] = None) -> Optional[Dict[str, Any]]:
        """Demote what a flight flew, when it was unclean (§5.4, §5.5): a learned
        edge after an unclean learning-mode flight or a ``bad`` rating; a
        promoted strategy after an unclean normal-mode run."""
        import json as _json
        from reachy_ai.tasks.recovery import learning as LR
        row = store.get_trial(trial_id)
        if row is None:
            return None
        spec = spec or _json.loads(row.get("task_spec_json") or "{}")
        params = spec.get("parameters") or {}
        kind = params.get("kind")
        record_id = ""
        if kind == "learned":
            record_id = str((params.get("parameters") or {}).get("edge_id") or "")
        elif kind == "promoted_strategy":
            record_id = str((params.get("parameters") or {}).get("record_id") or "")
        if not record_id:
            return None
        if kind == "learned":
            why = ["rated bad"] if rating == "bad" else LR.unclean_reasons(
                spec, {}, {}, need_rating=False)
        else:
            if spec.get("mode") != "normal":
                return None
            why = LR.unclean_reasons(spec, {}, {}, need_rating=False)
        if not why:
            return None
        try:
            return LR.demote(store, record_id, trial_id=trial_id,
                             when_utc=_utc(self._wall()), why="; ".join(why)[:400])
        except LR.PromotionError:
            return None                               # already demoted or revoked

    # -- cancel ------------------------------------------------------------------------

    def cancel(self, session_id: str, recovery_id: str) -> Tuple[int, Dict[str, Any]]:
        with self._lock:
            rec = self._owned(session_id, recovery_id)
            rec.cancel = True
            if rec.state in ("ready", "refused", "stopped"):
                rec.state = "cancelled"
        return 200, self.get_one(session_id, recovery_id)

    # -- the record --------------------------------------------------------------------

    def _write_record(self, rec: _Recovery, entry: Optional[Dict[str, Any]],
                      flight: Optional[Dict[str, Any]]) -> Optional[str]:
        """One TrialRecord in the recovery's mode, written unrated, never raising.
        Returns its trial id, or None."""
        try:
            _ensure_paths()
            from reachy_ai.experience.models import EpisodeConfig
            from reachy_ai.experience.store import ExperienceStore
            from reachy_ai.tasks.recovery import records as RC
            pset = rec.proposal_set
            if entry is None or flight is None:
                return None                            # nothing flew: no attempt to record
            ev = (flight or {}).get("evidence") or {}
            fl = dict(ev.get("flight") or {})
            fl.setdefault("arrived", flight["status"] == "moved")
            fl["follow_on"] = ev.get("follow_on")
            fl["service_status"] = flight["status"]
            fl["service_seconds"] = flight["seconds"]
            fl["detail"] = fl.get("detail") or flight.get("detail")
            look = (rec.looks.get(entry.get("id") or "") or {}) if entry else {}
            spec = RC.build_recovery_spec(
                trigger_code=rec.trigger.get("code", ""),
                trigger_text=rec.trigger.get("text", ""),
                present=_present8(rec),
                neck=(pset.get("start") or {}).get("neck"),
                scene_name=self._scene_name_for_jobs(), scene_revision="",
                proposal=entry, look=_look_record(look),
                confirms=[c for c in rec.confirms
                          if c["proposal_id"] == entry.get("id")],
                flight=fl, mode=rec.mode, override=bool(entry.get("override")),
                consequences=({"failing_checks": entry.get("failing_checks"),
                               "failed_by": entry.get("failed_by"),
                               "signature": entry.get("signature"),
                               "predicted_contacts": entry.get("predicted_contacts"),
                               "measured": flight.get("consequences"),
                               "selected_utc": (rec.override_selected or {}).get("wall_utc"),
                               "confirmed_utc": (rec.override_confirmed or {}).get("wall_utc"),
                               "second_confirm_text": (rec.override_confirmed or {}).get("text"),
                               # #248b (D1): what the flight accepted, from where, with
                               # the bounds, and every return to the card before it
                               "accepted_set": ((ev.get("override") or {}).get("accepted_set")),
                               "acceptance": ((ev.get("override") or {}).get("acceptance")),
                               "shown": ((ev.get("override") or {}).get("shown")),
                               "reconfirms": list(rec.reconfirms),
                               # #248b (E2): what the card predicted of the board
                               # and what the flight measured
                               "predicted_board_disturbed": bool(
                                   (entry.get("board_warning") or {})
                                   .get("predicted_board_disturbed")),
                               "predicted_board_objects": list(
                                   (entry.get("board_warning") or {}).get("objects") or []),
                               "board_disturbed": bool(
                                   (flight.get("consequences") or {}).get("board_disturbed")),
                               "overridden_strategy": (entry.get("checks") or {}).get("candidate")}
                              if entry.get("override") else None),
                path=_wire_path(rec.wires.get(entry.get("id") or "")),
                rollout={"plan": entry.get("rollout"),
                         "before_flight": flight.get("rollout")})
            config = self._config()
            if config is None:
                return None
            artifacts = [("recovery_look_%d" % i, a["path"], "image/jpeg")
                         for i, a in enumerate(look.get("artifacts") or []) if a]
            with ExperienceStore.open(self._db()) as store:
                ended = self._wall()
                tid = RC.write_recovery_record(
                    store, spec, config, artifacts=artifacts, keep=2000,
                    started_at=ended - float(flight.get("seconds") or 0.0),
                    ended_at=ended)
            with self._lock:
                rec.record_ids.append(tid)
            return tid
        except Exception:                               # noqa: BLE001 - a record must not fail a motion
            log.exception("could not record the recovery attempt %s", rec.recovery_id)
            return None

    def _config(self):
        if self._recorder_config is not None:
            return self._recorder_config()
        from reachy_ai.experience.models import EpisodeConfig
        ident = _P.IdentityCache(self._scene_file, label_paths=True).for_scene("")
        return EpisodeConfig(simulator_identity=ident, seed=0, render_mode="off",
                             record_trace=False, contact_sampling="none",
                             state_sampling="none")

    def _db(self) -> str:
        if self._db_path:
            return self._db_path
        env = os.environ.get("REACHY_PANEL_EPISODE_DB", "")
        if env:
            return env
        return str(_P.repo_root() / "runs" / "panel_episodes.db")

    # -- helpers --------------------------------------------------------------------------

    def _owned(self, session_id: str, recovery_id: str) -> _Recovery:
        rec = self._items.get(recovery_id)
        if rec is None or rec.session_id != session_id:
            raise RecoveryError("No such recovery.", 404, "not_found")
        return rec

    @staticmethod
    def _proposal_entry(rec: _Recovery, proposal_id: str) -> Dict[str, Any]:
        for p in rec.proposal_set.get("proposals") or []:
            if p["id"] == proposal_id:
                return p
        raise RecoveryError("No such proposal in this recovery.", 404, "no_proposal")

    @staticmethod
    def _entry_any(rec: _Recovery, proposal_id: str) -> Dict[str, Any]:
        """A proposal, or (learning mode) one of the override's choices: what a
        look may be taken of.  A confirm takes proposals only."""
        for p in rec.proposal_set.get("proposals") or []:
            if p["id"] == proposal_id:
                return p
        for c in ((rec.proposal_set.get("override") or {}).get("choices") or []):
            if c["id"] == proposal_id:
                return c
        raise RecoveryError("No such proposal in this recovery.", 404, "no_proposal")

    def _card(self, rec: _Recovery) -> Dict[str, Any]:
        """The recovery as the page reads it.  Under the lock."""
        pset = rec.proposal_set or {}
        proposals = []
        for p in pset.get("proposals") or []:
            look = rec.looks.get(p["id"])
            confirmed = any(c["proposal_id"] == p["id"] for c in rec.confirms)
            decision = (look or {}).get("decision") or {}
            proposals.append(dict(
                p, look_state=(look or {}).get("state", "not taken"),
                look_decision=decision,
                exemption=_public((look or {}).get("exemption")),
                confirm_enabled=(decision.get("action") == "proceed" and not confirmed
                                 and rec.state in ("ready", "stopped")),
                confirmed=confirmed))
        card = {
            "recovery_id": rec.recovery_id, "task_id": rec.task_id, "state": rec.state,
            "detail": rec.detail, "phase": rec.phase, "trigger": dict(rec.trigger),
            "goal": rec.goal, "plan_seconds": rec.plan_seconds,
            "previous_recovery_id": rec.previous,
            "mode": rec.mode if pset else rec.mode,
            "override_available": False,
            "override_reason": pset.get("override_reason", ""),
            "start": pset.get("start"), "proposals": proposals,
            "refused": pset.get("refused") or [], "refusal": pset.get("refusal", ""),
            "looks": {k: _look_card(v) for k, v in rec.looks.items()},
            "confirms": list(rec.confirms), "flights": list(rec.flights),
            "records": list(rec.record_ids), "input_source": "sim_truth",
            "rollout": pset.get("rollout"),
        }
        if rec.mode != "learning":
            return card
        ranked, why = (self._override_ranked(rec) if rec.state == "ready"
                       else ([], "the recovery is %s" % rec.state))
        choice = ranked[0] if ranked else None
        look = rec.looks.get(choice["id"]) if choice else None
        card.update({
            "override_available": choice is not None,
            "override_reason": why,
            "override": None if choice is None else dict(
                choice, look_state=(look or {}).get("state", "not taken"),
                look_decision=(look or {}).get("decision") or {},
                selected=bool(rec.override_selected
                              and rec.override_selected.get("candidate") == choice["id"]),
                second_confirm_enabled=bool(
                    rec.override_selected
                    and rec.override_selected.get("candidate") == choice["id"]
                    and ((look or {}).get("decision") or {}).get("action")
                    in ("proceed", "refuse"))),
            # #248: why this choice: every choice in rank order with its keys
            "override_ranking": [{
                "id": c["id"], "rollout_rank_key": (c.get("rollout") or {}).get("rank_key"),
                "rollout_refused": (c.get("rollout") or {}).get("refused"),
                "objects_touched": (c.get("rollout") or {}).get("object_contacts"),
                "max_displacement_mm": (c.get("rollout") or {}).get("max_displacement_mm"),
                "failing_count": c.get("failing_count"),
                "worst_violation_mm": c.get("worst_violation_mm")} for c in ranked],
            "override_selected": rec.override_selected,
            "override_confirmed": rec.override_confirmed,
            "reconfirms": list(rec.reconfirms),
            "tried": list(rec.tried),
            "experience": pset.get("experience"),
            "rating_required": True,
            "ratings": dict(rec.ratings),
            "rating_needed": [t for t in rec.record_ids if t not in rec.ratings],
            "demotions": list(rec.demotions),
        })
        return card


# -- module helpers ------------------------------------------------------------------------

def board_read_from_view(view: Any, motion_epoch: int, now: float) -> Any:
    """The panel's board read (`board_bound.BoardRead`) from its live scene view
    (`panel_scene.SceneView` after `apply_snapshot`): each cell's occupant from the
    simulator's object poses (labelled ``sim_truth``), an object the snapshot did not
    report left UNKNOWN, a view with no live snapshot UNREAD.  The existing board
    read; nothing new is perceived."""
    _ensure_paths()
    from reachy_ai.tasks.recovery import board_bound as BB
    cells = {name: {"x": c.x, "y": c.y, "half_extent": c.half_extent, "top_z": c.top_z,
                    "occupant": c.occupant}
             for name, c in (getattr(view, "cells", None) or {}).items()}
    objects = getattr(view, "objects", None) or {}
    unreported = sum(1 for o in objects.values() if getattr(o, "on_board", None) is None)
    return BB.board_read_from_cells(
        cells, read_id=uuid.uuid4().hex[:12], live=bool(getattr(view, "live", False)),
        sim_step=int(getattr(view, "sim_step", 0) or 0),
        scene_revision=str(getattr(view, "scene_revision", "") or ""),
        motion_epoch=motion_epoch, taken_at=now, unreported_objects=unreported)



def _proposal_of(rec: _Recovery, pid: str) -> Optional[Dict[str, Any]]:
    for p in (rec.proposal_set or {}).get("proposals") or []:
        if p["id"] == pid:
            return p
    for c in (((rec.proposal_set or {}).get("override") or {}).get("choices") or []):
        if c["id"] == pid:
            return c
    return None


def _stop_contact(flight: Mapping[str, Any]) -> Dict[str, Any]:
    """The contact that stopped a flight: its body pair and deepest penetration
    (the last judged contact that was not allowed), or {}."""
    fl = ((flight.get("evidence") or {}).get("flight")) or {}
    bad = [c for c in fl.get("contacts") or [] if c.get("allowed") is False]
    if not bad:
        return {}
    con = bad[-1].get("contact") or {}
    return {"pair": [con.get("body1"), con.get("body2")],
            "depth_m": con.get("deepest_m")}


def _wire_path(wire: Optional[Mapping[str, Any]]) -> List[List[float]]:
    """A candidate wire's commanded points, eight joints each (seven arm joints
    and the gripper), for the record."""
    out: List[List[float]] = []
    for p in (wire or {}).get("points") or []:
        j = list(p.get("joints") or [])
        if len(j) == 7:
            out.append([float(v) for v in j] + [float(p.get("gripper_deg") or 0.0)])
    return out


def _public_record(r: Mapping[str, Any]) -> Dict[str, Any]:
    """A promotion record as the panel lists it (the path summarised)."""
    out = {k: v for k, v in r.items() if k not in ("path",)}
    out["path_points"] = len(r.get("path") or [])
    return out


def _slug(text: str) -> str:
    return "".join(c if c.isalnum() else "-" for c in str(text))[:48].strip("-")


def _utc(ts: float) -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(ts))


def _scene_name(path: str) -> str:
    return os.path.splitext(os.path.basename(path or ""))[0]


def _P_artifact_dir() -> str:
    explicit = os.environ.get("REACHY_PANEL_ARTIFACT_DIR", "")
    if explicit:
        return explicit
    if os.path.isdir("/opt/artifacts"):
        return "/opt/artifacts"
    return os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "artifacts")


def _present8(rec: _Recovery) -> Dict[str, float]:
    start = (rec.proposal_set or {}).get("start") or {}
    joints = dict(start.get("arm_joints") or {})
    joints["r_gripper"] = float(start.get("gripper_deg") or 0.0)
    return {k: float(v) for k, v in joints.items()}


def _look_record(look: Mapping[str, Any]) -> Dict[str, Any]:
    """The look as the record keeps it: poses, zoom, coverage, unseen points and
    the stereo artifacts with their sim_step (§5.1)."""
    if not look:
        return {}
    dec = look.get("decision") or {}
    return {"zoom": look.get("zoom"), "poses": look.get("poses"),
            "cover": look.get("cover"),
            "coverage_fraction": dec.get("coverage_fraction"),
            "unseen": dec.get("unseen"), "decision": dec,
            "exemption": _public(look.get("exemption")),
            "workspace": look.get("workspace"),
            "artifacts": [a for a in look.get("artifacts") or [] if a],
            "input_source": "sim_truth"}


def _public(d: Optional[Mapping[str, Any]]) -> Optional[Dict[str, Any]]:
    """A dict without its internal (underscore) keys."""
    if d is None:
        return None
    return {k: v for k, v in d.items() if not str(k).startswith("_")}


def _look_card(look: Mapping[str, Any]) -> Dict[str, Any]:
    return {"proposal_id": look.get("proposal_id"), "state": look.get("state"),
            "decision": look.get("decision"), "total": look.get("total"),
            "cover": look.get("cover"),
            "predicted_seen_fraction": look.get("predicted_seen_fraction"),
            "exemption": _public(look.get("exemption")),
            "workspace": look.get("workspace"),
            "poses": [{k: v for k, v in p.items() if k not in ("images", "grades")}
                      for p in look.get("poses") or []],
            "images": [{"pose": p["pose"], "sim_step": p["sim_step"],
                        "left": bool((p.get("images") or {}).get("left")),
                        "right": bool((p.get("images") or {}).get("right"))}
                       for p in look.get("poses") or []],
            "zoom": look.get("zoom"), "input_source": "sim_truth",
            "note": look.get("note")}
