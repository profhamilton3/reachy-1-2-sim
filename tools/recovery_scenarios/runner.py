"""One scenario run, end to end, through the panel's own endpoints, and the record
of it.  The clients are injected (`client.py`), so the whole loop is tested with
fakes (`tests/unit/test_recovery_scenarios.py`).

PER RUN, in order:
  1. put the arm at REST (the previous run's end), then at the scenario's start
     (A1/A2: REST + a joint offset; A3: the hand beside the part), measured;
  2. the TRIGGER.  A1/A2: a typed instruction through ``/tasks``; the panel
     refuses it from an arm that is at no named posture (`recovery_needed`).  A3:
     the constructed state's `plan_way_out` refusal, then ``/recovery/plan`` with
     the "withdrawal refused" trigger;
  3. ``/recovery/plan`` (polled), its proposal set and look;
  4. the top proposal (of a kind not yet tried) is confirmed once its look has
     proceeded; ``/recovery/confirm`` (polled);
  5. a stopped flight is re-planned from where the arm is, at most `MAX_PROPOSALS`
     proposals, then the arm is reported stuck;
  6. the final posture is read from the simulator, not from the panel.

RECOVERED, STUCK.  A run is RECOVERED only when a flown proposal ARRIVED (the
panel's flight ended `moved`, its recovery `done`) AND the final posture, read from
the simulator, is REST or PRESENT.  Anything else is STUCK, whatever `posture_of`
reads: a flight that stopped short can leave the arm within the posture's tolerance
(A1 yaw -9 and pitch +15 do), and that arm was not recovered.  Every run records the
final posture and the last flight's stop reason, pair and force (design note §8).

The operator confirm is the tool's, as the lead's live runs are: it clicks nothing
the page does not.  Nothing here loosens a check.

LEARNING MODE (#214a, ``mode="learning"``).  The tool sets the panel session's
switch to learning before each run (the arm is still then), and the loop becomes:
the first proposal of an untried kind whose look proceeds is flown, as in normal
mode; when no proposal is left (none passed, or every look refused) the panel's
OVERRIDE is taken: its first confirm (select, which takes its look), then the
second with the words "move despite the consequence".  After EVERY flight the tool
rates the outcome as the operator would, by one fixed rule (`RATING_RULE`, recorded
in the run): an arrival with no unpredicted contact and the board undisturbed is
``good`` (``acceptable`` for an override, which never counts toward promotion),
anything else ``bad``.  At most `MAX_LEARNING_FLIGHTS` flights per run.
"""

import json
import os
import time
from typing import Any, Callable, Dict, List, Optional

from . import a3 as A3
from . import starts as S
from .client import arm_from_state, now_utc, object_from_state
from .summary import scrub_paths

MAX_PROPOSALS = 3
#: Learning mode: at most this many flights per run (three kinds and the override,
#: and one more override after a stopped one).
#: #248b: the most times the tool, as the operator, confirms an override again after
#: the flight job's fresh rollout sent it back to the card.
MAX_RECONFIRMS = 3
MAX_LEARNING_FLIGHTS = 5
SECOND_CONFIRM_TEXT = "move despite the consequence"
RATING_RULE = ("good: the flight arrived at REST or PRESENT with no contact the panel "
               "did not predict and the board undisturbed (acceptable for an override); "
               "bad: anything else")
TERMINAL_RECOVERY = ("done", "stopped", "failed", "cancelled", "refused")
TASK_ACTIVE = ("planning", "awaiting_confirmation", "executing", "needs_clarification")
INSTRUCTIONS = {"rest": "rest your forearm on the table", "present": "wave"}
#: Proposal kinds, for "the first proposal of a kind not yet tried".
KIND_OF = {"reseat": "reseat", "reseat:lift_lower": "lift_lower"}


def kind_group(strategy: str, proposal_id: str = "") -> str:
    if strategy in KIND_OF:
        return KIND_OF[strategy]
    return "retreat"


class Timeouts:
    task = 240.0
    plan = 600.0
    look = 180.0
    flight = 600.0


class Runner:
    def __init__(self, panel, sim, seeder, *, scene_path: str, out_dir: str,
                 goal: str = "rest", instruction: Optional[str] = None,
                 object_id: str = "red_cube", cell: str = "r3c2",
                 clock: Callable[[], float] = time.monotonic,
                 sleep: Callable[[float], None] = time.sleep,
                 timeouts: Any = Timeouts, log: Callable[[str], None] = print,
                 interval_s: float = 1.0, mode: str = "normal",
                 noise_probe: bool = False) -> None:
        if goal not in ("rest", "present"):
            raise ValueError("goal is rest or present")
        if mode not in ("normal", "learning"):
            raise ValueError("mode is normal or learning")
        self.mode = mode
        #: #248b (D3a): hold rollouts from each start, before any recovery is planned.
        self.noise_probe = bool(noise_probe)
        self.panel, self.sim, self.seeder = panel, sim, seeder
        self.scene_path, self.out_dir = scene_path, out_dir
        self.goal = goal
        self.instruction = instruction or INSTRUCTIONS[goal]
        self.object_id, self.cell = object_id, cell
        self._clock, self._sleep, self.t, self._log = clock, sleep, timeouts, log
        self._interval = interval_s

    # -- small helpers -----------------------------------------------------------------

    def _wait(self, fetch, done, timeout_s: float):
        deadline = self._clock() + timeout_s
        while True:
            value = fetch()
            if done(value) or self._clock() >= deadline:
                return value
            self._sleep(self._interval)

    def arm(self) -> Dict[str, float]:
        return arm_from_state(self.sim.state())

    def probe_noise(self, rec: Dict[str, Any]) -> None:
        """#248b (D3a): the resting-contact noise from the arm's present state, goals
        unchanged, 2.0 s in 0.1 s windows (`noise.probe`).  Read-only; recorded under
        ``noise_probe``; a failure is recorded, never raised."""
        if not self.noise_probe:
            return
        from reachy_ai.motion import rig_routes as R
        from . import noise
        try:
            rec["noise_probe"] = noise.probe(self.sim, list(R.GROSS_JOINTS))
        except Exception as exc:                          # noqa: BLE001 - recorded
            rec["noise_probe"] = {"ok": False, "error": "%s: %s" % (type(exc).__name__, exc)}

    def posture(self, joints: Dict[str, float]) -> Optional[str]:
        from reachy_ai.motion import rig_routes as R
        return R.posture_of(joints)

    # -- putting the arm somewhere -----------------------------------------------------------

    def to_rest(self) -> Dict[str, float]:
        """Between runs: the arm back at REST by the measured routes' own poses."""
        from reachy_ai.motion import rig_routes as R
        now = self.arm()
        here = self.posture(now)
        if here == "rest":
            return now
        if here == "present":
            wps = [{"pose": dict(w.pose), "seconds": float(w.seconds)}
                   for w in R.LOWER_TO_REST]
        else:
            wps = [{"pose": dict(R.REST_OUT), "seconds": 4.0},
                   {"pose": dict(R.REST), "seconds": 4.0}]
        self.seeder.seed(wps, hold_s=1.0)
        return self.arm()

    def to_present(self) -> Dict[str, float]:
        from reachy_ai.motion import rig_routes as R
        here = self.posture(self.arm())
        if here == "present":
            return self.arm()
        if here != "rest":
            self.to_rest()
        wps = [{"pose": dict(w.pose), "seconds": float(w.seconds)}
               for w in R.LIFT_TO_PRESENT]
        self.seeder.seed(wps, hold_s=1.0)
        return self.arm()

    # -- the trigger (A1, A2) ------------------------------------------------------------------

    def trigger_task(self, label: str) -> Dict[str, Any]:
        """Type the instruction; the panel refuses it from a non-posture arm.
        Returns what the panel said."""
        out: Dict[str, Any] = {"instruction": self.instruction, "observed": False}
        code, task = self.panel.post("/tasks", {"text": self.instruction,
                                                "client_request_id": label[:60]})
        out["submit_http"] = code
        if code >= 400 or "task_id" not in task:
            out["detail"] = task.get("error", "no task")
            return out
        tid = task["task_id"]
        out["task_id"] = tid

        def fetch():
            return self.panel.get("/tasks/" + tid)[1]
        task = self._wait(fetch, lambda t: t.get("state") != "planning", self.t.plan)
        if task.get("state") == "awaiting_confirmation":
            p = task.get("proposal") or {}
            self.panel.post("/tasks/%s/confirm" % tid,
                            {"plan_id": p.get("plan_id"), "plan_version": p.get("plan_version")})
            task = self._wait(fetch, lambda t: t.get("state") not in TASK_ACTIVE,
                              self.t.task)
        ev = task.get("execution_evidence") or {}
        out.update({"task_state": task.get("state"), "detail": task.get("detail"),
                    "recovery_needed": bool(ev.get("recovery_needed")),
                    "observed": bool(ev.get("recovery_needed")),
                    "code": "RecoveryNeeded" if ev.get("recovery_needed") else "manual"})
        return out

    # -- plan / look / confirm / fly ---------------------------------------------------------------

    def plan(self, task_id: str, trigger: Dict[str, str], previous: str = "") -> Dict[str, Any]:
        t0 = self._clock()
        body = {"task_id": task_id, "trigger": trigger, "needed_posture": self.goal}
        if previous:
            body["previous_recovery_id"] = previous
        code, card = self.panel.post("/recovery/plan", body)
        rec: Dict[str, Any] = {"http": code, "requested_utc": now_utc()}
        if code >= 400 or "recovery_id" not in card:
            rec["error"] = card.get("error", "refused")
            return rec
        rid = card["recovery_id"]
        card = self._wait(lambda: self.panel.get("/recovery/" + rid)[1],
                          lambda c: c.get("state") not in ("planning",), self.t.plan)
        rec["seconds"] = round(self._clock() - t0, 2)
        card = self._wait(lambda: self.panel.get("/recovery/" + rid)[1],
                          lambda c: c.get("state") not in ("planning", "looking"), self.t.look)
        rec.update(recovery_id=rid, state=card.get("state"), goal=card.get("goal"),
                   plan_seconds_server=card.get("plan_seconds"), card=card)
        rec["proposal_ids"] = [p["id"] for p in card.get("proposals") or []]
        rec["refused"] = [{"candidate": r.get("candidate"), "reason": r.get("reason"),
                           "failing": [{"rule": f.get("rule"), "pair": f.get("pair"),
                                        "detail": f.get("detail")}
                                       for f in (r.get("failing_checks") or [])[:3]]}
                          for r in card.get("refused") or []]
        rec["reseat_refusal"] = reseat_refusal(card)
        rec["looks"] = looks_of(card)
        rec["rollout"] = rollouts_of(card)
        return rec

    def pick(self, rid: str, card: Dict[str, Any], tried: List[str]) -> Optional[Dict[str, Any]]:
        """The first proposal of a kind not yet tried whose look has proceeded;
        looks the others over on request (each look is the panel's)."""
        for p in card.get("proposals") or []:
            if kind_group(p.get("strategy", ""), p["id"]) in tried:
                continue
            if p.get("look_state") == "not taken":
                self.panel.post("/recovery/look", {"recovery_id": rid, "proposal_id": p["id"]})
                card = self._wait(lambda: self.panel.get("/recovery/" + rid)[1],
                                  lambda c: c.get("state") not in ("looking",), self.t.look)
                p = next(q for q in card["proposals"] if q["id"] == p["id"])
            if p.get("confirm_enabled"):
                return p
        return None

    def fly(self, rid: str, p: Dict[str, Any]) -> Dict[str, Any]:
        t0 = self._clock()
        code, body = self.panel.post("/recovery/confirm",
                                     {"recovery_id": rid, "proposal_id": p["id"]})
        att: Dict[str, Any] = {"proposal_id": p["id"], "strategy": p.get("strategy"),
                               "kind": p.get("kind"), "confirm_http": code,
                               "confirmed_utc": now_utc(),
                               "look": p.get("look_decision"),
                               "exemption": p.get("exemption")}
        if code >= 400:
            att["error"] = body.get("error")
            return att
        card = self._wait(lambda: self.panel.get("/recovery/" + rid)[1],
                          lambda c: c.get("state") in TERMINAL_RECOVERY, self.t.flight)
        att["seconds_wall"] = round(self._clock() - t0, 2)
        att["state"] = card.get("state")
        fl = (card.get("flights") or [{}])[-1]
        att["flight"] = {"status": fl.get("status"), "detail": fl.get("detail"),
                         "stop_reason": fl.get("stop_reason"), "seconds": fl.get("seconds"),
                         "final_posture": fl.get("final_posture"),
                         "continued": fl.get("continued")}
        att["stops"] = stops_of(fl)
        att["retreat_start_exemption"] = retreat_start_of(fl)
        att["arrived"] = bool(att.get("state") == "done" and fl.get("status") == "moved")
        att["workspace"] = workspace_of(p)
        att["rollout_plan"] = rollout_brief(p.get("rollout"))
        att["rollout_before_flight"] = rollout_brief(fl.get("rollout"))
        att["records"] = card.get("records")
        att["card"] = card
        return att

    # -- the common recovery loop ----------------------------------------------------------------------

    def set_mode(self) -> Dict[str, Any]:
        """Put the panel session in this runner's mode (between runs, the arm still)."""
        code, body = self.panel.post("/recovery/mode", {"mode": self.mode})
        out = {"http": code, "mode": body.get("mode"), "error": body.get("error")}
        if code >= 400 or body.get("mode") != self.mode:
            raise RuntimeError("could not set the panel to %s mode: %s"
                               % (self.mode, body.get("error") or body))
        return out

    def recover(self, rec: Dict[str, Any], task_id: str, trigger: Dict[str, str]) -> None:
        if self.mode == "learning":
            return self.recover_learning(rec, task_id, trigger)
        t0 = self._clock()
        tried: List[str] = []
        previous = ""
        rec["plans"], rec["attempts"] = [], []
        for _ in range(MAX_PROPOSALS):
            plan = self.plan(task_id, trigger, previous)
            rec["plans"].append({k: v for k, v in plan.items() if k != "card"})
            card = plan.get("card") or {}
            if plan.get("state") != "ready":
                rec["note"] = plan.get("error") or "no proposal: %s" % (card.get("refusal") or plan.get("state"))
                break
            prop = self.pick(plan["recovery_id"], card, tried)
            if prop is None:
                rec["note"] = "no proposal of an untried kind passed its look"
                break
            tried.append(kind_group(prop.get("strategy", ""), prop["id"]))
            att = self.fly(plan["recovery_id"], prop)
            rec["attempts"].append({k: v for k, v in att.items() if k != "card"})
            previous = plan["recovery_id"]
            if att.get("state") == "done":
                break
            trigger = {"code": "RecoveryNeeded",
                       "text": "re-plan after a stopped recovery: %s" % (att.get("flight") or {}).get("detail")}
        rec["total_recovery_seconds"] = round(self._clock() - t0, 2)

    def recover_learning(self, rec: Dict[str, Any], task_id: str,
                         trigger: Dict[str, str]) -> None:
        """The learning-mode loop (see the module doc)."""
        t0 = self._clock()
        tried: List[str] = []
        previous = ""
        rec["plans"], rec["attempts"], rec["ratings"] = [], [], []
        rec["rating_rule"] = RATING_RULE
        for _ in range(MAX_LEARNING_FLIGHTS):
            plan = self.plan(task_id, trigger, previous)
            rec["plans"].append({k: v for k, v in plan.items() if k != "card"})
            card = plan.get("card") or {}
            rec["plans"][-1]["learning"] = learning_of(card)
            if plan.get("state") != "ready":
                rec["note"] = plan.get("error") or "no proposal and no override: %s" % (
                    card.get("refusal") or plan.get("state"))
                break
            rid = plan["recovery_id"]
            prop = self.pick(rid, card, tried) if card.get("proposals") else None
            if prop is not None:
                tried.append(kind_group(prop.get("strategy", ""), prop["id"]))
                att = self.fly(rid, prop)
            else:
                card = self.panel.get("/recovery/" + rid)[1]
                if not card.get("override_available"):
                    rec["note"] = ("no proposal passed its look and the override is not "
                                   "offered: %s" % card.get("override_reason"))
                    break
                att = self.fly_override(rid, card)
            att["rating"] = self.rate(rid, att)
            rec["ratings"].append(att["rating"])
            rec["attempts"].append({k: v for k, v in att.items() if k != "card"})
            previous = rid
            if att.get("state") == "done":
                break
            trigger = {"code": "RecoveryNeeded",
                       "text": "re-plan after a stopped recovery: %s"
                               % (att.get("flight") or {}).get("detail")}
        rec["total_recovery_seconds"] = round(self._clock() - t0, 2)

    def fly_override(self, rid: str, card: Dict[str, Any]) -> Dict[str, Any]:
        """The override: the first confirm (select; the panel takes its look),
        then the second, with the words."""
        t0 = self._clock()
        o = card.get("override") or {}
        att: Dict[str, Any] = {"proposal_id": o.get("id"), "strategy": "override",
                               "overridden_strategy": o.get("strategy"),
                               "kind": "override", "override": True,
                               "failing_checks": o.get("failing_checks"),
                               "failed_by": o.get("failed_by"),
                               "worst_violation_mm": o.get("worst_violation_mm"),
                               "predicted_contacts": o.get("predicted_contacts"),
                               "arrival_posture": o.get("arrival_posture"),
                               "rollout": rollout_brief(o.get("rollout")),
                               # #248b (E2): the warning line the card showed
                               "board_warning": o.get("board_warning")}
        code, body = self.panel.post("/recovery/override", {
            "recovery_id": rid, "action": "select", "candidate": o.get("id")})
        att["select_http"] = code
        if code >= 400:
            att["error"] = body.get("error")
            return att
        card = self._wait(lambda: self.panel.get("/recovery/" + rid)[1],
                          lambda c: (c.get("override") or {}).get("look_state")
                          in ("proceed", "refuse") and c.get("state") != "looking",
                          self.t.look)
        o = card.get("override") or {}
        att["look"] = o.get("look_decision")
        att["selected_utc"] = (card.get("override_selected") or {}).get("wall_utc")
        # #248b (owner decision D1): the flight job's fresh rollout may send the operator
        # back to the card with a prediction it did not show; the tool, playing the
        # operator, reads the new card and confirms again (at most MAX_RECONFIRMS times).
        att["returns_to_card"] = []
        for attempt in range(MAX_RECONFIRMS + 1):
            before = len(card.get("reconfirms") or [])
            code, body = self.panel.post("/recovery/override", {
                "recovery_id": rid, "action": "confirm", "candidate": o.get("id"),
                "confirm_text": SECOND_CONFIRM_TEXT})
            att["confirm_http"] = code
            att["confirmed_utc"] = now_utc()
            if code >= 400:
                att["error"] = body.get("error")
                return att
            card = self._wait(
                lambda: self.panel.get("/recovery/" + rid)[1],
                lambda c, b=before: (c.get("state") in TERMINAL_RECOVERY
                                     or (c.get("state") == "ready"
                                         and len(c.get("reconfirms") or []) > b)),
                self.t.flight)
            if card.get("state") != "ready":
                break
            back = (card.get("reconfirms") or [])[-1]
            att["returns_to_card"].append({
                "new_prediction": back.get("new_prediction"),
                "rollout_state_sha256": back.get("rollout_state_sha256"),
                "detail": back.get("detail"), "wall_utc": back.get("wall_utc")})
            o = card.get("override") or {}
            if not card.get("override_available") or attempt >= MAX_RECONFIRMS:
                att["error"] = "sent back to the card %d time(s); not flown" % (attempt + 1)
                att["state"] = card.get("state")
                att["card"] = card
                return att
            if not o.get("selected"):                  # the best choice changed: first confirm again
                code, body = self.panel.post("/recovery/override", {
                    "recovery_id": rid, "action": "select", "candidate": o.get("id")})
                if code >= 400:
                    att["error"] = body.get("error")
                    return att
                card = self._wait(lambda: self.panel.get("/recovery/" + rid)[1],
                                  lambda c: (c.get("override") or {}).get("look_state")
                                  in ("proceed", "refuse") and c.get("state") != "looking",
                                  self.t.look)
                o = card.get("override") or {}
        att["accepted_pairs"] = (card.get("override") or o).get("accepted_pairs")
        att["seconds_wall"] = round(self._clock() - t0, 2)
        att["state"] = card.get("state")
        fl = (card.get("flights") or [{}])[-1]
        att["flight"] = {"status": fl.get("status"), "detail": fl.get("detail"),
                         "stop_reason": fl.get("stop_reason"), "seconds": fl.get("seconds"),
                         "final_posture": fl.get("final_posture"),
                         "continued": fl.get("continued")}
        att["consequences"] = fl.get("consequences")
        att["stops"] = stops_of(fl)
        att["arrived"] = bool(att.get("state") == "done" and fl.get("status") == "moved")
        att["records"] = card.get("records")
        att["card"] = card
        return att

    def rate(self, rid: str, att: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        """The operator's rating of the newest unrated record, by `RATING_RULE`."""
        card = self._wait(lambda: self.panel.get("/recovery/" + rid)[1],
                          lambda c: bool(c.get("rating_needed")), 10.0)
        need = list(card.get("rating_needed") or [])
        if not need:
            return {"record_id": None, "rating": None, "http": None,
                    "error": "no unrated record to rate", "rule": RATING_RULE}
        cons = att.get("consequences") or {}
        clean = (att.get("arrived")
                 and (att.get("flight") or {}).get("final_posture") in ("rest", "present")
                 and not cons.get("unpredicted_contacts") and not cons.get("board_disturbed"))
        rating = ("acceptable" if att.get("override") else "good") if clean else "bad"
        note = "scenario tool: %s" % RATING_RULE[:120]
        code, body = self.panel.post("/recovery/rate", {
            "recovery_id": rid, "record_id": need[-1], "rating": rating, "note": note})
        return {"record_id": need[-1], "rating": rating, "http": code,
                "error": body.get("error") if code >= 400 else None, "rule": RATING_RULE}

    def finish(self, rec: Dict[str, Any]) -> Dict[str, Any]:
        joints = self.arm()
        post = self.posture(joints)
        rec["final_posture"] = post
        rec["final_joints_deg"] = {k: round(v, 2) for k, v in joints.items()}
        last = rec["attempts"][-1] if rec["attempts"] else None
        arrived = bool(last and last.get("arrived"))
        recovered = arrived and post in ("rest", "present")
        rec["recovered"] = recovered
        rec["recovered_by"] = ((("override" if last.get("override") else
                                 kind_group(last.get("strategy", ""))))
                               if recovered else None)
        rec["mode"] = self.mode
        if last and last.get("override"):
            rec["override_consequences"] = last.get("consequences")
        rec["stuck"] = not recovered
        rec["last_flight"] = last_flight_of(last)
        if rec["stuck"] and post in ("rest", "present"):
            rec["stuck_note"] = ("the arm reads %s but no flown proposal arrived, so it "
                                 "is not counted as recovered" % post)
        rec["plan_seconds"] = [p.get("seconds") for p in rec["plans"]]
        rec["flight_seconds"] = [(a.get("flight") or {}).get("seconds") for a in rec["attempts"]]
        rec["finished_utc"] = now_utc()
        return rec

    # -- the scenarios ------------------------------------------------------------------------------------

    def run_joint_start(self, scenario: str, seed: int, all_starts: bool = False) -> Dict[str, Any]:
        from reachy_ai.motion import rig_routes as R
        start = S.start_for(scenario, seed, all_starts=all_starts)
        rec: Dict[str, Any] = {"scenario": scenario, "seed": seed, "start": start,
                               "goal": self.goal, "started_utc": now_utc(),
                               "head_follow": self.panel.get("/head-follow")[1]}
        self.to_rest()
        rec["mode_set"] = self.set_mode()
        target = S.target_pose(R.REST, start)
        self.seeder.seed([{"pose": target, "seconds": 3.0}], hold_s=2.0)
        measured = self.arm()
        rec["start_measured_deg"] = {k: round(v, 2) for k, v in measured.items()}
        rec["start_posture"] = self.posture(measured)
        trig = self.trigger_task("%s-s%d" % (scenario, seed))
        rec["trigger"] = trig
        trigger = {"code": trig.get("code") or "manual",
                   "text": str(trig.get("detail") or "seeded %s" % start["start_id"])[:300]}
        self.probe_noise(rec)
        self.recover(rec, trig.get("task_id", ""), trigger)
        return self.finish(rec)

    def run_a3(self, seed: int) -> Dict[str, Any]:
        """A3 (design note §8): the 2026-10-07 case, a withdrawal refused beside the
        part with nothing in it.  The setup is `a3`'s (offset-compensated, from a
        standoff, aborting before it pushes the part) and is VERIFIED in the record
        before any recovery is planned; an unverified setup plans nothing."""
        delta = round(0.05 + 0.1 * ((seed - 1) % 5), 2)
        rec: Dict[str, Any] = {"scenario": "A3", "seed": seed, "goal": self.goal,
                               "requested_delta_mm": delta, "started_utc": now_utc(),
                               "head_follow": self.panel.get("/head-follow")[1]}
        self.to_rest()
        rec["mode_set"] = self.set_mode()
        self.sim.place(self.object_id, self.cell)
        self._sleep(1.0)
        live = object_from_state(self.sim.state(), self.object_id)
        if live is None:
            rec.update(note="the part is not on the board", stuck=None)
            return rec
        pos, quat = live
        rec["part_placed"] = {"pos_xyz": list(pos), "quat_wxyz": list(quat)}
        scene_cell = "cell_" + self.cell
        con = A3.construct_refused(self.scene_path, self.object_id, scene_cell, delta,
                                   live_pos=pos, live_quat=quat)
        rec["construction"] = {k: v for k, v in con.items() if k not in ("ladder",)}
        ctx = A3.setup_context(self.scene_path, self.object_id, scene_cell, con, pos, quat)
        rec["setup_target"] = {k: ctx[k] for k in ("finger_target_mm", "palm_target_mm",
                                                   "allowance_mm", "standoff_m")}
        rec["setup_target"]["ladder_rungs_flown"] = len(ctx.get("rungs") or [])
        if ctx.get("standoff") is None:
            rec.update(note="A3 setup not verified: the IK found no standoff pose",
                       setup_failed=True, stuck=None, attempts=[], plans=[])
            return rec
        # The hand is brought to the construction with the part STOWED (nothing
        # there to push), against the pose the part was placed at; then the part
        # is placed on its cell again, beside the measured hand.
        self.sim.place(self.object_id, None)
        commanded, gm, aborted = self._a3_setup(rec, con, ctx)
        rec["setup_retargets"] = []
        while True:
            if aborted is None:
                self.sim.place(self.object_id, self.cell)
                self._sleep(1.0)
            now = self.arm()
            joints = [now[n] for n in _ARM7]
            gripper = now.get("r_gripper", gm)
            live = object_from_state(self.sim.state(), self.object_id) or live
            window = self.sim.contacts(1.0) if hasattr(self.sim, "contacts") else None
            ver = A3.verify(ctx, commanded, joints, gripper, live[0], live[1], window,
                            self.object_id, aborted=aborted)
            # The trigger is verified, not assumed (as `construct_refused` does for
            # the commanded state): a measured state that is NOT refused takes the
            # finger one `DELTA_STEP_MM` further inside the allowance, never past
            # `DELTA_RANGE_MM`, and only when nothing else failed.
            nxt = round(ctx["finger_target_mm"] - A3.DELTA_STEP_MM, 4)
            if (ver["verified"] or ver["failed"] != ["withdrawal_refused"]
                    or nxt < ctx["allowance_mm"] - A3.DELTA_RANGE_MM[1] - 1e-9):
                break
            rec["setup_retargets"].append({"from_finger_mm": ctx["finger_target_mm"],
                                           "to_finger_mm": nxt,
                                           "clearance_mm": ver["clearance_mm"]})
            ctx["finger_target_mm"] = nxt
            self.sim.place(self.object_id, None)
            commanded, aborted = self._a3_steps(rec, ctx, commanded, gm,
                                                len(A3.DESCENT_FRACTIONS))
        rec["setup_verification"] = ver
        rec["start_measured_deg"] = {k: round(v, 2) for k, v in now.items()}
        rec["start_posture"] = self.posture(now)
        rec["trigger"] = {"code": "withdrawal refused", "observed": bool(ver["refused"]),
                          "plan_way_out_refused": bool(ver["refused"]),
                          "reports": ver.get("reports")}
        if not ver["verified"]:
            rec.update(note="A3 setup not verified (%s): no recovery was planned"
                            % ", ".join(ver["failed"]),
                       setup_failed=True, attempts=[], plans=[], stuck=None)
            return rec
        text = ("withdrawal refused: no clear way out of the hand beside %s (finger %.3f mm "
                "from the part, allowance %s mm)" % (self.object_id,
                                                      ver["clearance_mm"]["finger"],
                                                      ver["allowance_mm"]))
        self.probe_noise(rec)
        self.recover(rec, "", {"code": "withdrawal refused", "text": text})
        return self.finish(rec)

    def _a3_setup(self, rec: Dict[str, Any], con: Dict[str, Any], ctx: Dict[str, Any]):
        """Bring the hand to the construction from a standoff, step by step (`a3.step`).
        Returns (the last commanded pose, the release angle, the abort reason or None)."""
        self.to_present()
        gm = float(ctx["gripper_deg"])
        path = [{"pose": _pose(q, -65.0), "seconds": 3.0} for q in ctx.get("rungs") or []]
        path.append({"pose": _pose(ctx["standoff"], -65.0), "seconds": 3.0})
        path.append({"pose": _pose(ctx["standoff"], gm), "seconds": 1.5})
        self.seeder.seed(path, hold_s=2.0)
        rec["setup_steps"] = []
        commanded, aborted = self._a3_steps(rec, ctx, list(ctx["standoff"]), gm, 0)
        return commanded, gm, aborted

    def _a3_steps(self, rec: Dict[str, Any], ctx: Dict[str, Any], commanded: List[float],
                  gm: float, k0: int):
        """`a3.step` from step ``k0`` until it is done, aborts or runs out of steps,
        with the part STOWED (judged against the pose it will be placed at).
        Returns (the last commanded pose, the abort reason or None)."""
        steps = rec.setdefault("setup_steps", [])
        for k in range(k0, len(A3.DESCENT_FRACTIONS) + A3.MAX_FINE_STEPS + 1):
            now = self.arm()
            joints = [now[j] for j in _ARM7]
            # the part is stowed: the hand is judged against where it WILL be
            st = A3.step(ctx, k, commanded, joints, now.get("r_gripper", gm),
                         ctx["part_start"], ctx["part_quat"])
            steps.append({k2: v for k2, v in st.items() if k2 != "next_commanded"})
            if st.get("abort"):
                return commanded, st["abort"]
            if st.get("done") or st.get("next_commanded") is None:
                return commanded, None
            commanded = list(st["next_commanded"])
            self.seeder.seed([{"pose": _pose(commanded, gm), "seconds": 2.0}], hold_s=2.0)
        return commanded, None

    # -- writing --------------------------------------------------------------------------------------------

    def write(self, rec: Dict[str, Any]) -> str:
        os.makedirs(self.out_dir, exist_ok=True)
        path = os.path.join(self.out_dir, "%s_seed%s.json" % (rec["scenario"], rec["seed"]))
        repo = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
        clean = scrub_paths(json.loads(json.dumps(rec, default=str)), repo)
        with open(path, "w") as handle:
            json.dump(clean, handle, indent=1, sort_keys=True)
        return path


_ARM7 = ("r_shoulder_pitch", "r_shoulder_roll", "r_arm_yaw", "r_elbow_pitch",
         "r_forearm_yaw", "r_wrist_pitch", "r_wrist_roll")


def _pose(joints, gripper_deg: float) -> Dict[str, float]:
    pose = {n: float(v) for n, v in zip(_ARM7, joints)}
    pose["r_gripper"] = float(gripper_deg)
    return pose


def learning_of(card: Dict[str, Any]) -> Dict[str, Any]:
    """What a learning-mode plan said: the mode, the tried kinds, the experience
    ranking, and the override (its candidate, failing checks and predicted
    contacts) with whether it was available and why not."""
    o = card.get("override") or {}
    return {"mode": card.get("mode"), "tried": card.get("tried"),
            "experience": card.get("experience"),
            "override_ranking": card.get("override_ranking"),
            "override_available": card.get("override_available"),
            "override_reason": card.get("override_reason"),
            "override": ({"candidate": o.get("id"), "arrival_posture": o.get("arrival_posture"),
                          "failing_count": o.get("failing_count"),
                          "worst_violation_mm": o.get("worst_violation_mm"),
                          "failed_by": o.get("failed_by"),
                          "failing_checks": [{"rule": f.get("rule"), "pair": f.get("pair"),
                                              "detail": f.get("detail")}
                                             for f in (o.get("failing_checks") or [])[:6]],
                          "predicted_contacts": [p.get("bodies") for p in
                                                 o.get("predicted_contacts") or []],
                          "rollout": rollout_brief(o.get("rollout"))}
                         if o else None)}


def rollout_brief(r: Optional[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    """One rollout verdict (#248), compact: refused and why, the start contacts
    (start force, the leg it cleared or got worse), the new contacts, the objects
    touched and moved, the flight's predicted stop, the times and the state hash."""
    if not isinstance(r, dict):
        return None
    return {"available": r.get("available"), "refused": r.get("refused"),
            "reasons": [{"rule": x.get("rule"), "pair": x.get("pair"), "leg": x.get("leg"),
                         "detail": (x.get("detail") or "")[:240]}
                        for x in (r.get("reasons") or [])[:6]],
            "legs_rolled": r.get("legs_rolled"), "legs_requested": r.get("legs_requested"),
            "complete": r.get("complete"),
            "start_contacts": [{"pair": c.get("pair"),
                                "start_force_n": c.get("start_force_n"),
                                "start_depth_mm": round(1000.0 * float(c.get("start_depth_m") or 0.0), 4),
                                "max_force_n": c.get("max_force_n"),
                                "max_depth_mm": round(1000.0 * float(c.get("max_depth_m") or 0.0), 4),
                                "cleared_at_leg": c.get("cleared_at_leg"),
                                "increased_at_leg": c.get("increased_at_leg")}
                               for c in r.get("start_contacts") or []],
            "new_contacts": [c.get("pair") for c in r.get("new_contacts") or []],
            "object_contacts": r.get("object_contacts"),
            "max_displacement_mm": r.get("max_displacement_mm"),
            "start_force_relief_n": r.get("start_force_relief_n"),
            "predicted_flight_stop": r.get("predicted_flight_stop"),
            "rank_key": r.get("rank_key"),
            "sim_s": r.get("sim_s"), "wall_s": r.get("wall_s"),
            "state_sha256": r.get("state_sha256"), "sim_step": r.get("sim_step")}


def rollouts_of(card: Dict[str, Any]) -> Dict[str, Any]:
    """A plan's rollouts (#248): the run (timing, hashes), each proposal's and each
    refused candidate's verdict, and the override choice's."""
    by_id: Dict[str, Any] = {}
    for p in card.get("proposals") or []:
        by_id[p["id"]] = rollout_brief(p.get("rollout"))
    refused = []
    for r in card.get("refused") or []:
        rules = [f.get("rule") for f in r.get("failing_checks") or []]
        if any(str(x).startswith("rollout") for x in rules):
            refused.append({"candidate": r.get("candidate"), "rules": rules,
                            "details": [(f.get("detail") or "")[:240]
                                        for f in (r.get("failing_checks") or [])[:3]]})
    o = card.get("override") or {}
    return {"run": card.get("rollout"), "proposals": by_id, "refused_by_rollout": refused,
            "override_choice": ({"candidate": o.get("id"),
                                 "rollout": rollout_brief(o.get("rollout"))} if o else None)}


def workspace_of(p: Dict[str, Any]) -> Dict[str, Any]:
    """The look's workspace figures of a proposal as the card shows them: the inside
    and outside counts, the shadow fraction of the INSIDE points (bound a's own
    figure), the exempt count and the fixed body nearest the outside points."""
    ws = (p.get("look_plan") or {}).get("workspace") or {}
    d = p.get("look_decision") or {}
    return {"inside": ws.get("inside"), "outside": ws.get("outside"),
            "swept_total": ws.get("swept_total"),
            "shadow_fraction": d.get("shadow_fraction"), "exempt": d.get("exempt"),
            "nearest_outside_body": (ws.get("outside_points") or {}).get("nearest_body")}


def last_flight_of(att: Optional[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    """What stopped the last flown proposal: the stop reason, the pair and the force
    of the contact that stopped it (the last judged contact that was NOT allowed,
    else the last with a force).  None when nothing was flown."""
    if not att:
        return None
    fl = att.get("flight") or {}
    contacts = [s for s in att.get("stops") or [] if "pair" in s]
    bad = [s for s in contacts if s.get("allowed") is False]
    pick = (bad or [s for s in contacts if s.get("max_force_n") is not None] or [None])[-1]
    return {"proposal": att.get("proposal_id"), "arrived": bool(att.get("arrived")),
            "status": fl.get("status"), "stop_reason": fl.get("stop_reason"),
            "detail": fl.get("detail"), "pair": (pick or {}).get("pair"),
            "max_force_n": (pick or {}).get("max_force_n"),
            "cap_n": (pick or {}).get("cap_n")}


def looks_of(card: Dict[str, Any]) -> List[Dict[str, Any]]:
    """What each proposal's look said (design note 2.4, the robot-shadow rule): the
    action, which bound refused, the exempt count and fraction, coverage and the poses
    taken, and the board read behind bound b."""
    out: List[Dict[str, Any]] = []
    for p in card.get("proposals") or []:
        d = p.get("look_decision") or {}
        ex = p.get("exemption") or {}
        out.append({"proposal": p.get("id"), "look_state": p.get("look_state"),
                    "action": d.get("action"), "refused_by": d.get("refused_by"),
                    "coverage": d.get("coverage_fraction"), "exempt": d.get("exempt"),
                    "shadow_fraction": d.get("shadow_fraction"),
                    "blocked_by_environment": d.get("blocked_by_environment"),
                    "out_of_frame": d.get("out_of_frame"),
                    "workspace": workspace_of(p),
                    "bound_b": (ex.get("bound_b") or {}).get("reason") if ex else None,
                    "board_read": (ex.get("bound_b") or {}).get("board_read_id") if ex else None})
    return out


def reseat_refusal(card: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """The direct re-seat's refusal: for each failing check the clearance, the
    limit and the margin in micrometres (the forearm's is the evidence for #210).
    None when the direct re-seat was not refused (or was not built)."""
    for r in card.get("refused") or []:
        if r.get("candidate") == "reseat:rest" and r.get("failing_checks"):
            return {"checks": [
                {"rule": f.get("rule"), "pair": f.get("pair"), "sample": f.get("sample"),
                 "clearance_um": _um(f.get("value_m")), "limit_um": _um(f.get("allowance_m")),
                 "margin_um": (None if f.get("value_m") is None or f.get("allowance_m") is None
                               else round((f["value_m"] - f["allowance_m"]) * 1e6, 1)),
                 "detail": f.get("detail")} for f in r["failing_checks"]]}
    return None


def _um(v) -> Optional[float]:
    return None if v is None else round(float(v) * 1e6, 1)


def retreat_start_of(flight: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """A retreat's start exemption as the flight recorded it (#213 follow-up):
    active or why not, the pairs that used it, and per pair its start values,
    every window judged, where it cleared and what broke it.  None when the
    flight recorded none (not a retreat)."""
    fl = ((flight.get("evidence") or {}).get("flight")) or {}
    ex = fl.get("retreat_start_exemption")
    if not ex:
        return None
    return {"active": ex.get("active"), "inactive_reason": ex.get("inactive_reason"),
            "used": ex.get("used"),
            "pairs": {k: {"start_last_depth_m": v.get("start_last_depth_m"),
                          "start_last_force_n": v.get("start_last_force_n"),
                          "start_max_force_n": v.get("start_max_force_n"),
                          "cleared_at_leg": v.get("cleared_at_leg"),
                          "broken": v.get("broken"), "windows": v.get("windows")}
                      for k, v in (ex.get("pairs") or {}).items()}}


def stops_of(flight: Dict[str, Any]) -> List[Dict[str, Any]]:
    """What stopped a flight, with the forces: the stop reason and detail, and
    every judged contact that carried a force."""
    ev = (flight.get("evidence") or {})
    fl = ev.get("flight") or {}
    out: List[Dict[str, Any]] = []
    if fl.get("stopped") or flight.get("stop_reason"):
        out.append({"stop_reason": flight.get("stop_reason") or fl.get("stop_reason"),
                    "detail": flight.get("detail") or fl.get("detail"),
                    "leg": fl.get("legs_flown")})
    for c in fl.get("contacts") or []:
        a = c.get("allowance") or {}
        contact = c.get("contact") or {}
        out.append({"leg": c.get("leg"), "pair": [contact.get("body1"), contact.get("body2")],
                    "allowed": c.get("allowed"), "steps": contact.get("samples"),
                    "depth_m": contact.get("deepest_m"),
                    "max_force_n": a.get("max_force_n"), "cap_n": a.get("cap_n")})
    return out
