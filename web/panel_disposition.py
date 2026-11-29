"""The twin's consumer of disposition_decision.v1: act in the sim, grade against truth (#216).

WHAT IT DOES
------------
Three routes on the command panel, same origin, same session cookie, same Origin check as `/tasks`:

  POST /disposition/twin            {"instance_id": "PART221-A"}  ->  the request's `twin` block for that part
  POST /disposition/plan            {"request": {...}, "decision": {...}}  ->  a plan card (no motion)
  POST /disposition/<id>/confirm    {"plan_id": ..., "mode": "arm" | "operator_sim"}  ->  act, then the outcome
  GET  /disposition/<id>            the plan's state, and its outcomes once there are any
  POST /disposition/<id>/cancel     stop an arm flight at the executor's next stage

The request and the decision are validated by the VENDORED contract (native_mujoco/disposition_contract.py): any
error refuses the whole action. A decision names a destination; accept / reject / rework put the part in that bin's
grid cell (`disposition_twin.BIN_CELLS`); a remeasure or a refusal asks for NO motion, and its outcome says
`placed: false`, `placed_by: null`.

HOW A PART GETS TO ITS BIN (owner decisions O1 to O3 on #216)
-----------------------------------------------------------
* The arm where it works. `reachy_ai.tasks.part_capability` is the ONE table of which designs the arm can pick
  (derived from the #227 flight evidence); no design name is in this file. If the design is arm-pickable AND the
  twin's path feasibility for the decision's bin is true, the plan is `mode: arm`. The arm flight is the EXISTING
  `place_on_cell` ability: the planner builds its proposal, `LiveProposalValidator` revalidates it, and
  `SimulatorExecutor.execute` flies it (execution lease, motion lock, motion worker, deadlines, the crane's own
  criteria). Nothing here moves a joint or changes a threshold or a limit.
* Otherwise an OPERATOR MOVE: the simulator's own `place_object` (what the page's scene control sends), recorded as
  `placed_by: operator_sim`. This is the one place the panel sends `place_object`: the executor and the link never do.
* NO SILENT FALLBACK. If the arm flight is refused or fails, the outcome says so (`placed: false`, `arm_feasible` as
  computed, `arm_attempt` with the executor's own detail) and the operator move is OFFERED as a separate step that
  must be confirmed on its own (`mode: operator_sim`). It is never taken for the operator.
* CONFIRMATION. The plan card is what the operator sees; `confirm` names the mode the operator chose and is spent
  once per mode, bound to the plan id, like `TaskCoordinator.confirm`. Nothing moves before it.

WHAT IT RECORDS
---------------
Every outcome is a `disposition_twin_outcome.v1` document (native_mujoco/disposition_twin.py), validated and written
under the artifact directory (`REACHY_PANEL_ARTIFACT_DIR`, default `/opt/artifacts` in the container, else the
checkout's `artifacts/`), one file per outcome, never overwritten. `placed` is PROVEN, not assumed: after the arm or
the move, the part's pose is read again from the simulator's truth and tested against the bin cell with the same
predicate the sim uses for occupancy.

THREADS
-------
One arm flight at a time, on one worker thread this service owns (and the executor's own motion lock behind it).
The operator move runs inline. Plans are bounded (`MAX_PLANS`) and expire (`PLAN_TTL_S`). Nothing here holds a lock
while it flies or talks to the simulator.

PYTHON 3.8: this runs in the Docker compatibility container.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import re
import sys
import threading
import time
import uuid
from collections import OrderedDict
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Callable, Dict, List, Mapping, Optional, Tuple

from tasks import PlannerRequest

log = logging.getLogger("reachy12.panel.disposition")


def _ensure_paths() -> None:
    """Put native_mujoco's flat modules and the repo's src/ on the path: a checkout, or /opt in the container."""
    here = os.path.dirname(os.path.abspath(__file__))
    for candidate in (os.path.join(here, "..", "native_mujoco"), "/opt",
                      os.path.join(here, "..", "src"), "/opt/src"):
        if os.path.isdir(candidate) and candidate not in sys.path:
            sys.path.append(candidate)


_ensure_paths()

import disposition_contract as DC  # noqa: E402
import disposition_grade as DG  # noqa: E402
import disposition_twin as TW  # noqa: E402
import truth_export as TE  # noqa: E402

#: Plans kept per service, and how long an unfinished one stays confirmable.
MAX_PLANS = 16
PLAN_TTL_S = 30 * 60
#: How long to wait for a simulator state newer than the move, to read the part's pose after it.
FRESH_TRUTH_TIMEOUT_S = 2.0
#: The operator move is one scene edit: a few seconds is many round trips.
PLACE_TIMEOUT_S = 8.0
#: Largest outcome document written, and the longest id used in a file name.
MAX_OUTCOME_BYTES = 64 * 1024
MAX_FILE_ID = 64

#: What the disposition client may put on the simulator socket: nothing that moves the arm.
ALLOWED_SEND_TYPES = frozenset({"hello", "heartbeat_ack", "place_object"})
PROTOCOL_VERSION = 1
CLIENT_ID = "disposition-twin"

MODES = ("arm", "operator_sim")


class DispositionError(Exception):
    """A refusal, with the HTTP status and a stable code the page can branch on."""

    def __init__(self, message: str, status: int = 400, code: str = "bad_request") -> None:
        super().__init__(message)
        self.message = message
        self.status = status
        self.code = code


# ---------------------------------------------------------------------------
# The operator move: the simulator's own place_object, on its own short-lived socket
# ---------------------------------------------------------------------------

@dataclass
class PlaceResult:
    accepted: bool
    error: str = ""
    sim_step: int = 0
    placement: Dict[str, Any] = field(default_factory=dict)


async def place_over(ws: Any, message: Mapping[str, Any], *, timeout_s: float) -> PlaceResult:
    """hello -> hello_ack -> place_object -> the matching place_ack, answering heartbeats on the way.

    The only things written to `ws` are in ALLOWED_SEND_TYPES, and `place_object` only from here."""
    async def send(msg: Mapping[str, Any]) -> None:
        if msg.get("type") not in ALLOWED_SEND_TYPES:
            raise DispositionError("refusing to send %r: this client only places" % (msg.get("type"),), 500, "internal")
        await ws.send(json.dumps(msg))

    async def run() -> PlaceResult:
        await send({"type": "hello", "protocol_version": PROTOCOL_VERSION, "client_id": CLIENT_ID})
        ack = json.loads(await ws.recv())
        if ack.get("type") != "hello_ack":
            return PlaceResult(False, "expected hello_ack, got %r" % (ack.get("type"),))
        if ack.get("protocol_version") != PROTOCOL_VERSION:
            return PlaceResult(False, "the simulator speaks protocol %r, this client %r"
                               % (ack.get("protocol_version"), PROTOCOL_VERSION))
        await send(dict(message))
        while True:
            msg = json.loads(await ws.recv())
            kind = msg.get("type")
            if kind == "heartbeat":
                await send({"type": "heartbeat_ack", "echo_ns": msg.get("sent_ns", 0)})
            elif kind == "place_ack" and msg.get("request_id") == message.get("request_id"):
                return PlaceResult(bool(msg.get("accepted")), str(msg.get("error") or ""),
                                   int(msg.get("sim_step") or 0), dict(msg.get("placement") or {}))
            elif kind == "shutdown":
                return PlaceResult(False, "the simulator is shutting down")
            # state, camera_frame, scene_ack, error: not this client's job.

    try:
        return await asyncio.wait_for(run(), timeout=timeout_s)
    except asyncio.TimeoutError:
        return PlaceResult(False, "no place_ack from the simulator within %g s" % timeout_s)


class SimPlaceClient:
    """Places one object on a grid cell through the simulator's `place_object`, and nothing else.

    A fresh connection per call, like the read-only truth client: the simulator keeps per-connection queues, so this
    takes nothing from the page's own socket or the panel link. The server refuses it while another client holds the
    execution lease, and says so in the ack. NOT exercised against a live server by the offline tests."""

    def __init__(self, url: str = "") -> None:
        self.url = url or os.environ.get("REACHY_SIM_MUJOCO_URL", "ws://127.0.0.1:8765")

    def place(self, object_id: str, cell: str, *, allow_unreachable: bool = False) -> PlaceResult:
        message = {"type": "place_object", "object_id": object_id, "cell": cell, "yaw_deg": 0.0,
                   "allow_unreachable": bool(allow_unreachable), "allow_occupied": False, "reshape": None,
                   "request_id": "disposition-%s" % uuid.uuid4().hex[:12]}

        async def go() -> PlaceResult:
            import websockets
            async with websockets.connect(self.url, ping_interval=None, max_size=8 * 1024 * 1024,
                                          open_timeout=PLACE_TIMEOUT_S) as ws:
                return await place_over(ws, message, timeout_s=PLACE_TIMEOUT_S)

        try:
            return asyncio.run(go())
        except Exception as exc:                       # refused, closed, bad JSON: a failed move, not a crash
            return PlaceResult(False, "%s: %s" % (exc.__class__.__name__, exc))


# ---------------------------------------------------------------------------
# Truth from the panel link's snapshot
# ---------------------------------------------------------------------------

def truth_from_snapshot(snapshot: Any, scene_doc: Mapping[str, Any], *, scene_file: str = "") -> Optional[Dict[str, Any]]:
    """A truth.v1 document from the panel link's latest SimSnapshot and the scene file; None with no live snapshot.

    Objects the snapshot reports without an orientation, or that the scene file does not know, are left out: truth
    has no field for an unknown pose, and an id the file lacks would be refused by `build_truth`."""
    if snapshot is None:
        return None
    known = {o.get("id") for o in scene_doc.get("objects") or [] if isinstance(o, Mapping)}
    objects = [{"object_id": oid, "pos_xyz": list(pos), "quat_wxyz": list(snapshot.quats[oid])}
               for oid, pos in sorted(snapshot.objects.items()) if oid in snapshot.quats and oid in known]
    state = {"type": "state", "sim_step": snapshot.sim_step, "sim_time_s": snapshot.sim_time_s,
             "scene_revision": snapshot.scene_revision, "objects": objects}
    return TE.build_truth(state, scene_doc, scene_file=scene_file)


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def default_artifact_dir() -> str:
    explicit = os.environ.get("REACHY_PANEL_ARTIFACT_DIR", "")
    if explicit:
        return explicit
    if os.path.isdir("/opt/artifacts"):
        return "/opt/artifacts"
    return os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "artifacts")


def write_artifact(doc: Mapping[str, Any], directory: str) -> str:
    """Write one validated outcome beside the other run artifacts; never overwrite, never leave `directory`."""
    text = TW.dumps_outcome(doc)
    if len(text.encode("utf-8")) > MAX_OUTCOME_BYTES:
        raise DispositionError("the outcome document is too large", 500, "internal")
    os.makedirs(directory, exist_ok=True)
    rid = re.sub(r"[^A-Za-z0-9_.-]", "_", doc["request_id"]).strip(".")[:MAX_FILE_ID] or "request"
    stem = "disposition_outcome_%s_%s" % (rid, doc["placed_by"] or "none")
    for n in range(1, 1000):
        name = "%s.json" % stem if n == 1 else "%s_%d.json" % (stem, n)
        path = os.path.join(directory, name)
        try:
            with open(path, "x") as handle:
                handle.write(text)
            return path
        except FileExistsError:
            continue
    raise DispositionError("too many outcomes for request %s" % rid, 500, "internal")


# ---------------------------------------------------------------------------
# The service
# ---------------------------------------------------------------------------

@dataclass
class _Plan:
    plan_id: str
    session_id: str
    request: Any
    decision: Any
    object_id: str
    design: str
    destination: str
    bin_cell: Optional[str]
    build: Any
    grade: Dict[str, Any]
    mode: str                                   # arm | arm_blocked | operator_sim | none
    created: float
    state: str = "planned"                      # planned | executing | arm_failed | done
    proposal: Any = None
    arm_blocked: str = ""
    arm_available: Optional[Tuple[bool, str]] = None
    arm_attempt: Optional[Dict[str, str]] = None
    cancel: bool = False
    phase: str = ""
    spent: List[str] = field(default_factory=list)
    outcomes: List[Dict[str, Any]] = field(default_factory=list)
    artifacts: List[str] = field(default_factory=list)


class DispositionService:
    """Consumes a request and a decision; acts in the twin; grades against truth. See the module docstring.

    Everything it touches is injected, so the whole of it runs offline against fakes:
    `truth_provider() -> truth.v1 dict or None`, `scene_provider() -> SceneView`, `planner(PlannerRequest)`,
    `validator(proposal) -> (ok, why)`, `executor` (`available`/`execute`), `mover.place(object_id, cell, ...)`."""

    def __init__(self, *, link: Any, scene_provider: Callable[[], Any],
                 truth_provider: Callable[[], Optional[Dict[str, Any]]], planner: Callable[..., Any],
                 validator: Callable[[Any], Tuple[bool, str]], executor: Any, mover: Any,
                 artifact_dir: Optional[str] = None, table: Any = None, evidence: Any = None,
                 preflight: Optional[TW.Preflight] = None,
                 contacts_provider: Optional[Callable[[Any], Optional[List[Dict[str, Any]]]]] = None,
                 utc_now: Callable[[], str] = _utc_now, monotonic: Callable[[], float] = time.monotonic,
                 sleep: Callable[[float], None] = time.sleep,
                 spawn: Optional[Callable[[Callable[[], None]], None]] = None) -> None:
        self._link = link
        self._scene_provider = scene_provider
        self._truth_provider = truth_provider
        self._planner = planner
        self._validator = validator
        self._executor = executor
        self._mover = mover
        self._artifact_dir = artifact_dir or default_artifact_dir()
        self._table = table
        self._evidence = evidence
        self._preflight = preflight
        self._contacts_provider = contacts_provider
        self._utc_now = utc_now
        self._monotonic = monotonic
        self._sleep = sleep
        self._spawn = spawn or self._spawn_thread
        self._lock = threading.Lock()
        self._plans = OrderedDict()  # type: OrderedDict
        self._thread = None  # type: Optional[threading.Thread]

    # -- plumbing ----------------------------------------------------------

    def _spawn_thread(self, fn: Callable[[], None]) -> None:
        thread = threading.Thread(target=fn, name="disposition-arm", daemon=True)
        self._thread = thread
        thread.start()

    def shutdown(self) -> None:
        thread = self._thread
        if thread is not None:
            thread.join(timeout=2.0)

    def wait_idle(self, timeout_s: float = 5.0) -> None:
        """Join the arm worker (for tests and shutdown)."""
        thread = self._thread
        if thread is not None:
            thread.join(timeout=timeout_s)

    def _require_simulator(self) -> None:
        status = getattr(self._link, "status", None) if self._link is not None else None
        if not isinstance(status, dict) or status.get("live") is not True:
            raise DispositionError(
                "the backend is not the live simulator, so I will not act on a disposition (there is no view of "
                "the simulator to place a part in or to grade against)", 409, "backend_not_simulator")

    def _truth(self) -> Dict[str, Any]:
        try:
            truth = self._truth_provider()
        except Exception as exc:
            raise DispositionError("I cannot read the simulator's truth: %s: %s" % (exc.__class__.__name__, exc),
                                   503, "no_truth")
        if truth is None:
            raise DispositionError("I have no live view of the simulator's truth right now", 503, "no_truth")
        return truth

    def _fresh_truth(self, after_step: int) -> Optional[Dict[str, Any]]:
        """The first truth whose sim step is past `after_step`, or the last one read (or None) after the bound."""
        deadline = self._monotonic() + FRESH_TRUTH_TIMEOUT_S
        last = None
        while True:
            try:
                truth = self._truth_provider()
            except Exception:
                truth = None
            if truth is not None:
                last = truth
                if truth["sim_step"] > after_step:
                    return truth
            if self._monotonic() >= deadline:
                return last
            self._sleep(0.05)

    @staticmethod
    def _parse(kind: str, value: Any) -> Any:
        loader = DC.loads_request if kind == "request" else DC.loads_decision
        cls = DC.Request if kind == "request" else DC.Decision
        try:
            if isinstance(value, str):
                return loader(value)
            return cls.from_dict(value)
        except DC.DispositionContractError as exc:
            raise DispositionError("the %s is not a valid disposition_decision.v1: %s" % (kind, exc), 400,
                                   "invalid_%s" % kind)

    def _reachable(self) -> Dict[str, bool]:
        scene = self._scene_provider()
        if getattr(scene, "error", ""):
            raise DispositionError("I cannot read the scene: %s" % scene.error, 503, "no_scene")
        return {name: bool(c.reachable) for name, c in scene.cells.items()}

    def _build(self, truth: Dict[str, Any], object_id: str, reachable: Dict[str, bool]) -> TW.TwinBuild:
        try:
            return TW.build_twin(truth, object_id, table=self._table, evidence=self._evidence,
                                 reachable=reachable, preflight=self._preflight)
        except TW.TwinError as exc:
            raise DispositionError(str(exc), 400, "no_twin")

    def _locate(self, instance_id: str, truth: Dict[str, Any]) -> Tuple[str, str]:
        try:
            object_id = TW.object_id_of_instance(instance_id)
        except TW.TwinError as exc:
            raise DispositionError(str(exc), 400, "bad_instance")
        design = TW.design_of_object(object_id)
        if design is None or not any(o["id"] == object_id for o in truth["objects"]):
            raise DispositionError("%s (%s) is not in the scene" % (instance_id, object_id), 404, "not_in_scene")
        return object_id, design

    # -- the twin block ----------------------------------------------------

    def twin_for(self, instance_id: str) -> Dict[str, Any]:
        """The request's `twin` block for one part: null for a design the arm cannot pick, a real Twin otherwise.

        A read only: it advances nothing and moves nothing."""
        self._require_simulator()
        truth = self._truth()
        object_id, _design = self._locate(instance_id, truth)
        build = self._build(truth, object_id, self._reachable())
        return {"instance_id": instance_id, "object_id": object_id, "design": build.design,
                "twin": None if build.twin is None else build.twin.to_dict(),
                "arm_pickable": build.arm_pickable, "grasp": build.grasp, "origin_cell": build.origin_cell,
                "capability_reason": build.capability_reason, "capability_evidence": build.capability_evidence,
                "feasibility": dict(build.feasibility), "feasibility_sources": dict(build.sources),
                "bin_cells": dict(TW.BIN_CELLS), "sim_step": truth["sim_step"],
                "scene_revision": truth["scene_revision"]}

    # -- plan --------------------------------------------------------------

    def plan(self, session_id: str, request: Any, decision: Any) -> Dict[str, Any]:
        """Validate, decide how the part would get to its bin, and say so. Moves nothing.

        A decision that asks for no motion (remeasure, refusal), or whose part is already in the bin cell, is
        recorded here as its own outcome."""
        req = self._parse("request", request)
        dec = self._parse("decision", decision)
        if dec.request_id != req.request_id:
            raise DispositionError("the decision is for request %r, not %r" % (dec.request_id, req.request_id),
                                   400, "request_mismatch")
        if req.source != "sim":
            raise DispositionError("this is a %s request: the twin acts only on a sim case" % req.source,
                                   409, "not_a_sim_request")
        self._require_simulator()
        truth = self._truth()
        object_id, design = self._locate(req.case.instance_id, truth)
        try:
            grade = DG.grade(req, dec, design)
        except DG.GradeError as exc:
            raise DispositionError("I cannot grade this decision, so I will not act on it: %s" % exc, 400,
                                   "cannot_grade")
        reachable = self._reachable()
        build = self._build(truth, object_id, reachable)
        placing = dec.disposition in TW.PLACING_DISPOSITIONS
        bin_cell = TW.bin_cell_for(dec.destination) if placing else None

        plan = _Plan(plan_id=uuid.uuid4().hex, session_id=session_id, request=req, decision=dec,
                     object_id=object_id, design=design, destination=dec.destination, bin_cell=bin_cell,
                     build=build, grade=grade, mode="none", created=self._monotonic())
        immediate = None
        if not placing:
            immediate = (False, "%s asks for no motion" % (dec.disposition or "a refusal"))
        elif build.origin_cell == bin_cell:
            immediate = (True, "%s is already on %s" % (object_id, bin_cell))
        elif build.arm_pickable and build.feasibility.get(dec.destination) is True:
            plan.mode = "arm"
            self._plan_arm(plan)
        else:
            plan.mode = "operator_sim"
        if immediate is not None:
            plan.state = "done"
            self._finish(plan, truth, placed_by=None, placed=immediate[0], arm_attempt=None, offered=False,
                         contacts=TW.operator_move_contacts())
        self._remember(plan)
        card = self._card(plan)
        card["note"] = immediate[1] if immediate else ""
        return card

    def _plan_arm(self, plan: _Plan) -> None:
        """Build the real place_on_cell proposal, or say why the arm cannot be planned right now."""
        text = "move %s to %s" % (plan.object_id, plan.bin_cell)
        try:
            outcome = self._planner(PlannerRequest(text=text, history=[]))
        except Exception as exc:
            log.exception("planning the arm placement failed")
            outcome = None
            plan.arm_blocked = "the planner raised %s: %s" % (exc.__class__.__name__, exc)
        if outcome is not None:
            proposal = getattr(outcome, "proposal", None)
            if getattr(outcome, "kind", "") == "proposal" and proposal is not None:
                if proposal.task_type == "place_on_cell" and proposal.object_id == plan.object_id \
                        and proposal.cell == plan.bin_cell:
                    plan.proposal = proposal
                else:
                    plan.arm_blocked = "the planner proposed something other than %r" % text
            else:
                plan.arm_blocked = getattr(outcome, "message", "") or "the planner refused"
        if plan.proposal is None:
            plan.mode = "arm_blocked"
            plan.arm_attempt = {"status": "failed", "detail": "not attempted: " + plan.arm_blocked}
            return
        try:
            plan.arm_available = tuple(self._executor.available(plan.proposal))  # type: ignore[assignment]
        except Exception as exc:
            plan.arm_available = (False, "%s: %s" % (exc.__class__.__name__, exc))

    # -- confirm -----------------------------------------------------------

    def confirm(self, session_id: str, plan_id: str, mode: str) -> Tuple[int, Dict[str, Any]]:
        """Act on a plan, in the mode the operator named. (200, card) when done; (202, card) when an arm flight
        has started and the page should poll `get`."""
        if mode not in MODES:
            raise DispositionError("mode must be one of %s: it is what you are confirming" % ", ".join(MODES),
                                   400, "bad_mode")
        with self._lock:
            plan = self._owned(session_id, plan_id)
            if mode in plan.spent:
                raise DispositionError("this plan's %s step was already confirmed" % mode, 409, "already_confirmed")
            if plan.state == "executing":
                raise DispositionError("an arm flight for this plan is already running", 409, "busy")
            if plan.state == "done":
                raise DispositionError("this plan is finished", 409, "plan_finished")
            if mode == "arm" and plan.mode != "arm":
                raise DispositionError("this plan does not fly the arm (mode %s)" % plan.mode, 409, "mode_mismatch")
            if mode == "operator_sim" and not (plan.mode in ("operator_sim", "arm_blocked")
                                               or plan.state == "arm_failed"):
                raise DispositionError("the operator move is offered only for a part the arm cannot pick, or "
                                       "after an arm flight failed or was refused", 409, "mode_mismatch")
            plan.spent.append(mode)
            if mode == "arm":
                plan.state = "executing"
                plan.cancel = False
        if mode == "operator_sim":
            try:
                self._operator_move(plan)
            except DispositionError:
                with self._lock:
                    if mode in plan.spent:            # nothing was attempted: the confirmation is not spent
                        plan.spent.remove(mode)
                raise
            return 200, self._card(plan)
        self._spawn(lambda: self._fly(plan))
        return (200 if plan.state != "executing" else 202), self._card(plan)

    def _fly(self, plan: _Plan) -> None:
        """The arm flight, on the worker: availability, revalidation, the existing executor, then the proof."""
        started = self._truth_provider()
        before_step = started["sim_step"] if started else 0
        status, detail, evidence = "failed", "", {}  # type: Tuple[str, str, Dict[str, Any]]
        try:
            ok, why = self._executor.available(plan.proposal)
            if not ok:
                detail = "the arm cannot fly this now: %s" % why
            else:
                ok, why = self._validator(plan.proposal)
                if not ok:
                    detail = "the plan no longer matches the board: %s" % why
                else:
                    result = self._executor.execute(
                        plan.proposal, should_cancel=lambda: plan.cancel,
                        on_phase=lambda name: setattr(plan, "phase", name))
                    status = getattr(result, "status", "failed")
                    detail = getattr(result, "detail", "") or status
                    evidence = dict(getattr(result, "evidence", None) or {})
        except Exception as exc:                        # never leave a plan "executing"
            log.exception("the arm flight raised")
            status, detail = "failed", "the executor raised %s: %s" % (exc.__class__.__name__, exc)
        if status not in TW.ARM_STATUSES:
            status = "failed"
        after = self._fresh_truth(before_step) or started
        cell = self._cell_of(after, plan.object_id)
        proven = status == "completed" and cell == plan.bin_cell
        if status == "completed" and not proven:
            detail += " (but the simulator's truth does not show %s on %s: it is on %s)" % (
                plan.object_id, plan.bin_cell, cell or "no grid cell")
        records = evidence.get("contacts") if isinstance(evidence.get("contacts"), list) else None
        if records is None and self._contacts_provider is not None:
            try:
                records = self._contacts_provider(plan)
            except Exception:
                records = None
        plan.arm_attempt = {"status": status, "detail": detail}
        with self._lock:
            plan.state = "done" if proven else "arm_failed"
        self._finish(plan, after, placed_by="arm" if proven else None, placed=proven, arm_attempt=plan.arm_attempt,
                     offered=not proven, contacts=TW.summarise_contacts(records))

    def _operator_move(self, plan: _Plan) -> None:
        """The operator move: the simulator's place_object, then the proof from truth."""
        started = self._truth()
        try:
            reachable = self._reachable().get(plan.bin_cell, True)
            result = self._mover.place(plan.object_id, plan.bin_cell, allow_unreachable=not reachable)
        except Exception as exc:
            result = PlaceResult(False, "%s: %s" % (exc.__class__.__name__, exc))
        after = self._fresh_truth(max(result.sim_step, started["sim_step"])) or started
        cell = self._cell_of(after, plan.object_id)
        proven = bool(result.accepted) and cell == plan.bin_cell
        if not proven:
            log.warning("operator move of %s to %s did not land: %s", plan.object_id, plan.bin_cell,
                        result.error or "the truth shows it on %s" % cell)
        with self._lock:
            if proven:
                plan.state = "done"
            else:
                plan.spent.remove("operator_sim")     # it did not land: the operator may confirm it again
        self._finish(plan, after, placed_by="operator_sim" if proven else None, placed=proven,
                     arm_attempt=plan.arm_attempt, offered=False, contacts=TW.operator_move_contacts(),
                     note="" if proven else (result.error or "the simulator's truth does not show it on the bin"))

    @staticmethod
    def _cell_of(truth: Optional[Mapping[str, Any]], object_id: str) -> Optional[str]:
        if truth is None:
            return None
        for o in truth["objects"]:
            if o["id"] == object_id:
                return o["cell"]
        return None

    # -- outcome -----------------------------------------------------------

    def _finish(self, plan: _Plan, truth: Optional[Mapping[str, Any]], *, placed_by: Optional[str], placed: bool,
                arm_attempt: Optional[Dict[str, str]], offered: bool, contacts: Dict[str, Any],
                note: str = "") -> None:
        """Build, validate and write the outcome for what just happened, and keep it on the plan."""
        truth = truth or self._truth()
        try:
            final = TW.pose_in_torso(truth, plan.object_id)
        except TW.TwinError:
            final = None
        try:
            doc = self._make_outcome(plan, truth, final, placed_by, placed, arm_attempt, offered, contacts)
        except TW.TwinError as exc:
            raise DispositionError("the outcome document did not validate: %s" % exc, 500, "internal")
        path = write_artifact(doc, self._artifact_dir)
        plan.outcomes.append(doc)
        plan.artifacts.append(path)
        log.info("disposition outcome: request=%s part=%s dest=%s placed=%s by=%s arm_feasible=%s cost_key=%s",
                 doc["request_id"], plan.object_id, plan.destination, placed, placed_by, doc["arm_feasible"],
                 plan.grade.get("cost_key"))
        if note:
            plan.phase = note

    def _make_outcome(self, plan: _Plan, truth: Mapping[str, Any], final: Optional[Dict[str, Any]],
                      placed_by: Optional[str], placed: bool, arm_attempt: Optional[Dict[str, str]], offered: bool,
                      contacts: Dict[str, Any]) -> Dict[str, Any]:
        placing = plan.bin_cell is not None
        return TW.make_outcome(
            request=plan.request, decision=plan.decision, object_id=plan.object_id, truth_design=plan.design,
            bin_cell=plan.bin_cell, twin_block=plan.request.twin,
            capability={"arm_pickable": plan.build.arm_pickable, "grasp": plan.build.grasp,
                        "evidence": plan.build.capability_evidence},
            arm_feasible=(plan.build.feasibility.get(plan.destination) is True) if placing else None,
            feasibility_sources=plan.build.sources, placed_by=placed_by, placed=placed, arm_attempt=arm_attempt,
            operator_move_offered=offered, final_pose=final, contacts=contacts, grade=plan.grade,
            sim={"sim_step": truth["sim_step"], "sim_time_s": truth["sim_time_s"],
                 "scene_revision": truth["scene_revision"]},
            recorded_utc=self._utc_now())

    # -- reads -------------------------------------------------------------

    def get(self, session_id: str, plan_id: str) -> Dict[str, Any]:
        with self._lock:
            plan = self._owned(session_id, plan_id)
            return self._card(plan)

    def cancel(self, session_id: str, plan_id: str) -> Dict[str, Any]:
        with self._lock:
            plan = self._owned(session_id, plan_id)
            plan.cancel = True
            return self._card(plan)

    def _owned(self, session_id: str, plan_id: str) -> _Plan:
        self._sweep()
        plan = self._plans.get(plan_id)
        if plan is None or plan.session_id != session_id:
            raise DispositionError("There is no such plan.", 404, "unknown_plan")
        return plan

    def _remember(self, plan: _Plan) -> None:
        with self._lock:
            self._plans[plan.plan_id] = plan
            while len(self._plans) > MAX_PLANS:
                # drop the oldest plan that is not mid-flight; if every one is, refuse to grow past the bound
                victim = next((pid for pid, p in self._plans.items() if p.state != "executing"), None)
                if victim is None:
                    del self._plans[plan.plan_id]
                    raise DispositionError("too many plans in flight", 429, "busy")
                del self._plans[victim]

    def _sweep(self) -> None:
        now = self._monotonic()
        for pid in [pid for pid, p in self._plans.items()
                    if p.state != "executing" and now - p.created > PLAN_TTL_S]:
            del self._plans[pid]

    def _card(self, plan: _Plan) -> Dict[str, Any]:
        build = plan.build
        arm_ok = None if plan.arm_available is None else {"ok": bool(plan.arm_available[0]),
                                                           "why": plan.arm_available[1]}
        operator_move = (plan.mode in ("operator_sim", "arm_blocked") or plan.state == "arm_failed") \
            and plan.state != "done" and "operator_sim" not in plan.spent
        card = {
            "plan_id": plan.plan_id, "state": plan.state, "mode": plan.mode, "phase": plan.phase,
            "request_id": plan.request.request_id, "object_id": plan.object_id, "design": plan.design,
            "destination": plan.destination, "bin_cell": plan.bin_cell, "origin_cell": build.origin_cell,
            "arm_pickable": build.arm_pickable, "grasp": build.grasp, "capability_reason": build.capability_reason,
            "feasibility": dict(build.feasibility), "feasibility_sources": dict(build.sources),
            "twin": None if build.twin is None else build.twin.to_dict(),
            "arm_available": arm_ok, "arm_blocked": plan.arm_blocked, "arm_attempt": plan.arm_attempt,
            "can_confirm": [m for m in MODES if m not in plan.spent and self._would_allow(plan, m)],
            "operator_move_available": bool(operator_move), "grade": dict(plan.grade),
            "outcomes": [dict(o) for o in plan.outcomes], "artifacts": list(plan.artifacts),
            "summary": self._summary(plan)}
        return card

    @staticmethod
    def _would_allow(plan: _Plan, mode: str) -> bool:
        if plan.state in ("executing", "done"):
            return False
        if mode == "arm":
            return plan.mode == "arm"
        return plan.mode in ("operator_sim", "arm_blocked") or plan.state == "arm_failed"

    @staticmethod
    def _summary(plan: _Plan) -> str:
        what = "put %s on %s (the %s)" % (plan.object_id, plan.bin_cell, plan.destination)
        if plan.mode == "arm":
            return "Fly the arm to %s. If it is refused or fails I will say so and offer an operator move." % what
        if plan.mode == "arm_blocked":
            return "The arm cannot be planned now (%s). Operator move offered: %s." % (plan.arm_blocked, what)
        if plan.mode == "operator_sim":
            why = ("the arm has not completed a pick-and-place of %s" % plan.design if not plan.build.arm_pickable
                   else "no evidence the arm can take it from %s to %s" % (plan.build.origin_cell, plan.bin_cell))
            return "Operator move (%s): %s." % (why, what)
        return "No motion."
