"""The recovery service of the command panel (#213 stage B, design note §2.4-§2.5,
§3, §5, §6, §8).  NORMAL MODE: re-seat, lift-and-lower and the checked retreat,
each with its own operator confirm, every check passing.

WHAT THE PANEL OFFERS.  After a refusal that leaves the arm stuck (the arm is at no
posture it has a measured route out of, or a withdrawal was refused beside a
part), `POST /recovery/plan` plans every recovery that applies
(`recovery.plan.plan_recovery`, in the motion process: it needs the SDK's IK).  The
card shows the proposal set, the refused list with the reason of each, and for each
proposal the look and a confirm button.  There is NO override control and no rating
prompt: `POST /recovery/override` always refuses with `OVERRIDE_REASON` (the
learning mode does not exist until #214a), and every set served is checked by
`plan.assert_normal_set` first (N2).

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

RECORDS.  Every attempt that flew, and every refusal that stopped before a flight,
is written to the experience store AFTER the lease and the motion lock are released
(`recovery.records`): mode normal, unrated, with the table exemptions and the
allowance record.  Unrated records never count toward promotion.

SIMULATOR ONLY (N4): every entry point calls `guard.recovery_allowed` first.

Bounded: one worker thread, a bounded number of recoveries kept, bodies and
strings limited.  Python 3.8 compatible.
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
        from reachy_ai.tasks.recovery import guard
        from reachy_ai.tasks.recovery.plan import OVERRIDE_REASON
        ok, why = self.available()
        with self._lock:
            mine = sorted((r for r in self._items.values() if r.session_id == session_id),
                          key=lambda r: r.created)
            cards = [self._card(r) for r in mine]
        return {"mode": guard.RECOVERY_MODE, "available": ok, "why": why,
                "override_available": False, "override_reason": OVERRIDE_REASON,
                "recoveries": cards}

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
        from reachy_ai.tasks.recovery.plan import assert_normal_set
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
            assert_normal_set(pset)                    # N2, on every set served
        except AssertionError as exc:
            log.error("a recovery set failed the normal-mode check: %s", exc)
            self._set(rec, state="failed", plan_seconds=seconds,
                      detail="the proposal set failed the normal-mode check: %s" % exc)
            return
        with self._lock:
            rec.proposal_set = pset
            rec.wires = dict(data.get("wires") or {})
            rec.look_points = dict(data.get("look_points") or {})
            rec.plan_seconds = seconds
            rec.present = dict(pset.get("start", {}).get("arm_joints") or {})
            rec.state = "ready" if pset.get("proposals") else "refused"
            rec.detail = ("" if pset.get("proposals") else
                          str(pset.get("refusal") or "no recovery passed its checks"))
            rec.updated = self._clock()
        if rec.state == "refused":
            return                                     # today's refusal stands; nothing flew
        # the top proposal's look is taken at once; the others on request
        first = pset["proposals"][0]["id"]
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
            self._proposal_entry(rec, proposal_id)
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
                    rec.state = "ready" if rec.proposal_set.get("proposals") else rec.state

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

    def _fly(self, rec: _Recovery, proposal_id: str, entry: Dict[str, Any]) -> None:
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
        out = self._executor.run_recovery_job(
            "recovery_fly", job, on_phase=lambda n: self._set(rec, phase=n),
            should_cancel=lambda: rec.cancel, deadline_s=FLIGHT_DEADLINE_S, flight=True)
        self._finish(rec, proposal_id, entry, out or {}, started, snap)

    def _finish(self, rec: _Recovery, proposal_id: str, entry: Dict[str, Any],
                out: Dict[str, Any], started: float, before: Any) -> None:
        seconds = round(self._clock() - started, 2)
        evidence = (out.get("evidence") or {}).get("recovery") or {}
        status = str(out.get("status") or "failed")
        flight = {"proposal_id": proposal_id, "status": status,
                  "detail": str(out.get("detail") or ""), "seconds": seconds,
                  "final_posture": out.get("final_posture"),
                  "start_posture": out.get("start_posture"),
                  "stop_reason": out.get("stop_reason") or
                  (evidence.get("flight") or {}).get("stop_reason"),
                  "evidence": evidence}
        arrived = status == "moved"
        # the instruction resumes from PRESENT (goal PRESENT), never a blind lift
        continued: Optional[Dict[str, Any]] = None
        if (arrived and rec.goal == "present"
                and out.get("final_posture") == "present"):
            continued = self._continue(rec)
            flight["continued"] = continued
        with self._lock:
            rec.flights.append(flight)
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
        # AFTER the lease and the motion lock are released (they were, in the
        # executor's `finally`): the durable record.
        self._write_record(rec, entry, flight)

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

    # -- override: never, in normal mode ----------------------------------------------

    def override(self, session_id: str, payload: Mapping[str, Any]
                 ) -> Tuple[int, Dict[str, Any]]:
        """ALWAYS REFUSES.  The operator override exists only in learning mode
        (§3), and the mode is fixed at normal until #214a: there is nothing behind
        this endpoint to reach."""
        from reachy_ai.tasks.recovery import guard
        from reachy_ai.tasks.recovery.plan import OVERRIDE_REASON
        return 409, {"error": OVERRIDE_REASON, "code": "override_unavailable",
                     "mode": guard.RECOVERY_MODE, "override_available": False}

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
                      flight: Optional[Dict[str, Any]]) -> None:
        """One unrated `mode: normal` TrialRecord, never raising."""
        try:
            _ensure_paths()
            from reachy_ai.experience.models import EpisodeConfig
            from reachy_ai.experience.store import ExperienceStore
            from reachy_ai.tasks.recovery import records as RC
            pset = rec.proposal_set
            if entry is None or flight is None:
                return                                 # nothing flew: no attempt to record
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
                flight=fl)
            config = self._config()
            if config is None:
                return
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
        except Exception:                               # noqa: BLE001 - a record must not fail a motion
            log.exception("could not record the recovery attempt %s", rec.recovery_id)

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
        return {
            "recovery_id": rec.recovery_id, "task_id": rec.task_id, "state": rec.state,
            "detail": rec.detail, "phase": rec.phase, "trigger": dict(rec.trigger),
            "goal": rec.goal, "plan_seconds": rec.plan_seconds,
            "previous_recovery_id": rec.previous,
            "mode": pset.get("mode", "normal"),
            "override_available": False,
            "override_reason": pset.get("override_reason", ""),
            "start": pset.get("start"), "proposals": proposals,
            "refused": pset.get("refused") or [], "refusal": pset.get("refusal", ""),
            "looks": {k: _look_card(v) for k, v in rec.looks.items()},
            "confirms": list(rec.confirms), "flights": list(rec.flights),
            "records": list(rec.record_ids), "input_source": "sim_truth",
        }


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
