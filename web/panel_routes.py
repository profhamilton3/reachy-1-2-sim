"""Same-origin HTTP task routes for the command panel (issue #49).

Thin on purpose.  Everything here is request shape — routing, ownership,
origin, body limits — and everything about what a task *means* lives in
tasks.TaskCoordinator.  Handlers do no planning: `POST /tasks` returns as soon
as the task is queued, so a slow planner never occupies the HTTP thread that
the MJPEG streams and `/status` polling share.

WHY ORIGIN IS CHECKED AND NOT CORS
----------------------------------
These routes are mutating and unauthenticated beyond a session cookie, and the
server is reachable from the browser on localhost.  There is no CORS header to
relax, so the only thing a cross-site page needs is for the POST to be
processed at all; a `fetch` from another origin still sends `Origin`, so
rejecting a mismatched one closes it.  A missing `Origin` on a mutating route
is rejected too rather than trusted.

WHY THE SESSION COOKIE IS HttpOnly
----------------------------------
The panel's JavaScript never needs to read it — the browser attaches it on its
own — and the brief asks that no credential be exposed to page script.
"""

from __future__ import annotations

import json
from dataclasses import replace
from typing import Any, Callable, Dict, Optional, Tuple

import panel_abilities
from panel_planner import DeterministicPlanner, LiveProposalValidator
from tasks import Capabilities, TaskCoordinator, TaskError

#: Cookie the panel is identified by.  Not a security boundary against a user
#: who controls the browser — it separates concurrent panels, and stops one
#: session confirming another's plan.
SESSION_COOKIE = "reachy_panel_session"

#: Largest task request body accepted.  A command is ~2 KB of text at most.
MAX_BODY_BYTES = 8 * 1024

#: The disposition routes (#216) carry a whole request AND a whole decision (reasons, an adjudication record), so
#: they get their own bound.  Still bounded: the contract validator reads all of it.
DISPOSITION_MAX_BODY_BYTES = 64 * 1024

Response = Tuple[int, Dict[str, Any]]


#: "Build the deployment's own library."  Distinct from None, which means
#: "look nothing up" and is what a test wanting no database passes.
DEFAULT_RECIPES = object()

#: "Build the deployment's own language adapter."  Distinct from None, which
#: means "registry only" — the default behaviour and what every existing test
#: gets, since `build_adapter` returns None unless it is switched on.
DEFAULT_LANGUAGE = object()


class PanelRoutes:
    """Routing table for `/capabilities` and `/tasks...`."""

    def __init__(self, scene_provider: Callable[[], Any],
                 capabilities: Optional[Capabilities] = None,
                 link: Any = None, executor: Any = None,
                 scene_file: str = "", recipes: Any = DEFAULT_RECIPES,
                 language: Any = DEFAULT_LANGUAGE, disposition: Any = None,
                 recovery: Any = None) -> None:
        self.capabilities = capabilities or Capabilities()
        self.link = link
        self.executor = executor
        # The disposition consumer (#216), or None when this deployment has none.  Built by the caller, because it
        # needs the truth provider and the simulator mover, which are deployment wiring, not routing.
        self.disposition = disposition
        # The recovery service (#213), or None when this deployment has none: the
        # re-seat, the lift-and-lower and the checked retreat, normal mode only.
        self.recovery = recovery
        # Promoted recipes, if this deployment has any (#90).  Built here
        # rather than inside the planner so a planner under test opens no
        # database, and passed at construction so retrieval happens while the
        # plan is being drawn — the card has to describe the motion that will
        # actually run.
        #
        # DEFAULT_RECIPES, not None: None is what the planner means by "do not
        # look", and overloading it here left no way to construct a PanelRoutes
        # that opens no database.  Every test then read whatever store happened
        # to be on the developer's machine while CI, which has none, took the
        # early return — green in both places for different reasons, which is
        # the asymmetry worth spending a sentinel to avoid.
        if recipes is DEFAULT_RECIPES:
            from panel_recipes import build_library
            recipes = build_library(scene_file)
        # The optional language adapter (#92).  Same sentinel arrangement, and
        # the same reason: None must keep meaning "do not look", so a test can
        # build a panel that reaches no model.
        if language is DEFAULT_LANGUAGE:
            from panel_language import build_adapter
            language = build_adapter()
        planner = DeterministicPlanner(scene_provider, recipes=recipes,
                                       language=language)
        self.coordinator = TaskCoordinator(
            planner,
            capabilities=self.capabilities,
            # The validator reads the scene fresh, so it sees the board as it
            # is at the moment Confirm is pressed rather than as it was when
            # the plan was drawn.
            revalidate=LiveProposalValidator(scene_provider),
            executor=executor,
            # A greeting is answered without becoming the session's one active
            # task, so typing "Hello" while a plan waits for confirmation
            # neither replaces the plan nor is refused as a second task.
            aside=planner.aside,
        )

    def _effective_capabilities(self) -> Tuple[Capabilities, bool, str]:
        """Capabilities as they are RIGHT NOW, not as configured at startup.

        The stored `Capabilities` is a static default.  Whether anything can
        move depends on the SDK, the safety gate and the simulator, all of
        which can change under a running page — so it is asked per request.

        Every response that carries a mode goes through here.  `/capabilities`
        computing the live answer while `GET /tasks/{id}` reported the stored
        one had the two disagreeing: the badge read "live execution" while the
        task said "planning_only" in the same second.
        """
        can_execute, why_not = (
            self.executor.available() if self.executor is not None
            else (False, "no execution adapter is installed")
        )
        caps = replace(
            self.capabilities,
            live_execution=bool(can_execute),
            execution_mode="live_simulation" if can_execute else "planning_only",
        )
        return caps, bool(can_execute), why_not

    def _capabilities_payload(self) -> dict:
        caps, can_execute, why_not = self._effective_capabilities()
        payload = {"capabilities": caps.as_dict()}
        # The link's state is read per request, not frozen at construction:
        # the simulator can be started, stopped, or restarted under a running
        # page, and a badge that lied about that would be worse than none.
        payload["sim_link"] = (
            self.link.status if self.link is not None
            else {"state": "absent", "live": False,
                  "detail": "no simulator link configured"}
        )
        payload["capabilities"]["live_scene"] = bool(payload["sim_link"]["live"])
        payload["execution"] = {"available": can_execute, "detail": why_not}
        # Served rather than duplicated in the page's JavaScript (#61).  A
        # browser holding its own copy of the alias list eventually offers an
        # ability this server has never heard of, which is worse than offering
        # nothing: the operator types it, waits, and is told it was not
        # understood by the one component that was supposed to know.
        payload["abilities"] = panel_abilities.describe_all()
        payload["head_follow"] = self._head_follow_status()
        return payload

    # -- head follow's switch (#215) ---------------------------------------

    def _head_follow_switch(self):
        return getattr(self.executor, "head_follow", None)

    def _head_follow_status(self) -> dict:
        switch = self._head_follow_switch()
        if switch is None:
            return {"enabled": False, "value": False, "forced_off": True,
                    "changeable": False, "locked_by_motion": False,
                    "backend": "", "reason": "forced off: no execution adapter"}
        return switch.status()

    # -- helpers -----------------------------------------------------------

    @staticmethod
    def _task_id(path: str, suffix: str = "") -> Optional[str]:
        """Extract the id from /tasks/<id> or /tasks/<id>/<suffix>."""
        parts = [p for p in path.strip("/").split("/") if p]
        if not parts or parts[0] != "tasks":
            return None
        if suffix:
            if len(parts) != 3 or parts[2] != suffix:
                return None
        elif len(parts) != 2:
            return None
        return parts[1]

    # -- GET ---------------------------------------------------------------

    def handle_get(self, path: str, session_id: str) -> Optional[Response]:
        if path == "/capabilities":
            return 200, self._capabilities_payload()

        if path == "/head-follow":
            return 200, self._head_follow_status()

        if path.startswith("/disposition"):
            return self._disposition_get(path, session_id)

        if path == "/recovery" or path.startswith("/recovery/"):
            return self._recovery_get(path, session_id)

        task_id = self._task_id(path)
        if task_id is None:
            return None
        try:
            task = self.coordinator.get(session_id, task_id)
        except TaskError as exc:
            return _error(exc)
        return 200, task.as_dict(self._effective_capabilities()[0])

    # -- POST --------------------------------------------------------------

    def handle_post(self, path: str, session_id: str,
                    payload: Any) -> Optional[Response]:
        if not isinstance(payload, dict):
            return 400, {"error": "Expected a JSON object.", "code": "bad_body"}

        if path.startswith("/disposition"):
            return self._disposition_post(path, session_id, payload)

        if path.startswith("/recovery/"):
            return self._recovery_post(path, session_id, payload)

        if path == "/head-follow":
            switch = self._head_follow_switch()
            if switch is None:
                return 409, {"error": "Head follow is forced off: no execution "
                             "adapter.", "code": "forced_off"}
            ok, body = switch.set(payload.get("enabled"))
            if ok:
                return 200, body
            code = body.get("code")
            return (400 if code == "bad_body" else 409), body

        try:
            if path == "/tasks":
                task = self.coordinator.submit(
                    session_id,
                    payload.get("text", ""),
                    str(payload.get("client_request_id", ""))[:64],
                )
                return 202, task.as_dict(self._effective_capabilities()[0])

            task_id = self._task_id(path, "reply")
            if task_id:
                task = self.coordinator.reply(
                    session_id, task_id,
                    str(payload.get("question_id", "")),
                    payload.get("text", ""),
                )
                return 202, task.as_dict(self._effective_capabilities()[0])

            task_id = self._task_id(path, "confirm")
            if task_id:
                version = payload.get("plan_version")
                if not isinstance(version, int) or isinstance(version, bool):
                    return 400, {"error": "plan_version must be an integer.",
                                 "code": "bad_body"}
                task = self.coordinator.confirm(
                    session_id, task_id, str(payload.get("plan_id", "")), version
                )
                return 200, task.as_dict(self._effective_capabilities()[0])

            task_id = self._task_id(path, "cancel")
            if task_id:
                task = self.coordinator.cancel(session_id, task_id)
                return 200, task.as_dict(self._effective_capabilities()[0])
        except TaskError as exc:
            return _error(exc)

        return None

    # -- disposition (#216) -------------------------------------------------

    @staticmethod
    def _disposition_id(path: str, suffix: str = "") -> Optional[str]:
        """The plan id in /disposition/<id> or /disposition/<id>/<suffix>."""
        parts = [p for p in path.strip("/").split("/") if p]
        if not parts or parts[0] != "disposition":
            return None
        if suffix:
            return parts[1] if len(parts) == 3 and parts[2] == suffix else None
        return parts[1] if len(parts) == 2 else None

    def _disposition_get(self, path: str, session_id: str) -> Optional[Response]:
        if self.disposition is None:
            return 404, {"error": "No disposition consumer is installed here.", "code": "not_installed"}
        plan_id = self._disposition_id(path)
        if plan_id is None or plan_id in ("twin", "plan"):
            return None
        try:
            return 200, self.disposition.get(session_id, plan_id)
        except Exception as exc:
            return _disposition_error(exc)

    def _disposition_post(self, path: str, session_id: str, payload: dict) -> Optional[Response]:
        if self.disposition is None:
            return 404, {"error": "No disposition consumer is installed here.", "code": "not_installed"}
        try:
            if path == "/disposition/twin":
                return 200, self.disposition.twin_for(str(payload.get("instance_id", "")))
            if path == "/disposition/plan":
                if "request" not in payload or "decision" not in payload:
                    return 400, {"error": "Expected a request and a decision.", "code": "bad_body"}
                return 200, self.disposition.plan(session_id, payload["request"], payload["decision"])
            plan_id = self._disposition_id(path, "confirm")
            if plan_id:
                if str(payload.get("plan_id", "")) != plan_id:
                    return 409, {"error": "That confirmation is for a different plan.", "code": "plan_mismatch"}
                status, card = self.disposition.confirm(session_id, plan_id, str(payload.get("mode", "")))
                return status, card
            plan_id = self._disposition_id(path, "cancel")
            if plan_id:
                return 200, self.disposition.cancel(session_id, plan_id)
        except Exception as exc:
            return _disposition_error(exc)
        return None

    # -- recovery (#213) ----------------------------------------------------

    def _recovery_get(self, path: str, session_id: str) -> Optional[Response]:
        if self.recovery is None:
            return 404, {"error": "No recovery service is installed here.",
                         "code": "not_installed"}
        parts = [p for p in path.strip("/").split("/") if p]
        try:
            if len(parts) == 1:
                return 200, self.recovery.get(session_id)
            if parts[1:] == ["mode"]:
                return 200, self.recovery.get_mode(session_id)
            if parts[1:] == ["learning"]:
                return 200, self.recovery.learning(session_id)
            if len(parts) == 2:
                return 200, self.recovery.get_one(session_id, parts[1])
        except Exception as exc:
            return _recovery_error(exc)
        return None

    def _recovery_post(self, path: str, session_id: str, payload: dict) -> Optional[Response]:
        if self.recovery is None:
            return 404, {"error": "No recovery service is installed here.",
                         "code": "not_installed"}
        parts = [p for p in path.strip("/").split("/") if p]
        action = parts[1] if len(parts) == 2 else ""
        try:
            if parts[1:] == ["learning", "approve"]:
                return self.recovery.approve(session_id, payload)
            if parts[1:] == ["learning", "revoke"]:
                return self.recovery.revoke(session_id, payload)
            if action == "mode":
                return self.recovery.set_mode(session_id, payload)
            if action == "rate":
                return self.recovery.rate(session_id, payload)
            if action == "plan":
                return self.recovery.plan(session_id, payload)
            if action == "override":
                return self.recovery.override(session_id, payload)
            if action in ("look", "confirm"):
                rid, pid = str(payload.get("recovery_id", "")), str(payload.get("proposal_id", ""))
                if not rid or not pid:
                    return 400, {"error": "Expected a recovery_id and a proposal_id.",
                                 "code": "bad_body"}
                fn = self.recovery.look if action == "look" else self.recovery.confirm
                return fn(session_id, rid, pid)
            if action == "cancel":
                return self.recovery.cancel(session_id, str(payload.get("recovery_id", "")))
        except Exception as exc:
            return _recovery_error(exc)
        return None

    def shutdown(self) -> None:
        if self.recovery is not None:
            self.recovery.shutdown()
        if self.disposition is not None:
            self.disposition.shutdown()
        self.coordinator.shutdown()
        if self.link is not None:
            self.link.stop()


def _error(exc: TaskError) -> Response:
    return exc.status, {"error": exc.message, "code": exc.code}


def _recovery_error(exc: Exception) -> Response:
    """A RecoveryError carries its own status and code; anything else is a 500
    that names no internals."""
    status, code, message = (getattr(exc, "status", None), getattr(exc, "code", None),
                             getattr(exc, "message", None))
    if isinstance(status, int) and isinstance(code, str) and isinstance(message, str):
        return status, {"error": message, "code": code}
    import logging
    logging.getLogger("reachy12.panel.routes").exception("a recovery route failed")
    return 500, {"error": "The recovery action failed.", "code": "internal"}


def _disposition_error(exc: Exception) -> Response:
    """A DispositionError carries its own status and code; anything else is a 500 that names no internals."""
    status, code, message = getattr(exc, "status", None), getattr(exc, "code", None), getattr(exc, "message", None)
    if isinstance(status, int) and isinstance(code, str) and isinstance(message, str):
        return status, {"error": message, "code": code}
    import logging
    logging.getLogger("reachy12.panel.routes").exception("a disposition route failed")
    return 500, {"error": "The disposition action failed.", "code": "internal"}


def parse_body(raw: bytes, limit: int = MAX_BODY_BYTES) -> Any:
    """Decode a request body, or raise TaskError with a readable message."""
    if len(raw) > limit:
        raise TaskError("That request is too large.", 413, "body_too_large")
    if not raw:
        raise TaskError("Expected a JSON body.", 400, "bad_body")
    try:
        return json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError):
        raise TaskError("That request body is not valid JSON.", 400, "bad_body")


def origin_allowed(origin: str, host: str) -> bool:
    """True when a mutating request came from this very page.

    Compared against the request's own Host header rather than a configured
    allowlist: the page is served on whatever host:port the operator published
    the container on, and hard-coding localhost would break the documented
    "page and sim on different machines" case for no gain.
    """
    if not origin or not host:
        return False
    for scheme in ("http://", "https://"):
        if origin.startswith(scheme):
            return origin[len(scheme):] == host
    return False


def session_from_cookie(cookie_header: str) -> str:
    """Read our session cookie out of a Cookie header, ignoring the rest."""
    if not cookie_header:
        return ""
    for part in cookie_header.split(";"):
        name, _, value = part.strip().partition("=")
        if name == SESSION_COOKIE:
            # Only our own opaque token shape is accepted; anything else is
            # treated as no session rather than trusted as an id.
            value = value.strip()
            if value and len(value) <= 128 and all(
                c.isalnum() or c in "-_" for c in value
            ):
                return value
    return ""
