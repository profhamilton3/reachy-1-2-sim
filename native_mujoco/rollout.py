"""The physics rollout of a recovery candidate's first legs (#248).

The model check (#55) passes paths whose first leg presses a REST support pair
harder in PHYSICS (the evidence of #247: the forearm going from 5 N to 16 N in
the first window of a retreat the model said was lifting).  Before a recovery
candidate is offered, and again before it flies, its first legs are flown HERE,
in a COPY of the simulator's current state, with the same physics and the same
command profile as the flight, and the contacts are measured exactly as the
flight's contact monitor measures them.

WHAT IS COPIED (on the sim thread, between two steps, by `take_snapshot`):

  * the MODEL (`copy.deepcopy`): the actuator controller writes the model's gain,
    bias and force-range arrays every step, and a placement reshapes geoms, so a
    shared model would let the live loop and the rollout write each other's arrays;
  * the DATA (`mj_copyData`): positions, velocities, warm start, contacts, the
    applied forces (an interactive control's last detent torque is held as it was);
  * the ACTUATOR CONTROLLER's state (per joint goal, compliance, speed and torque
    limits, the rate-limited effective target) and its nominal gains;
  * the tracked objects' qpos addresses.

The live `SimState` is read and never written: nothing here steps, edits or resets
it (CLAUDE.md rules 7 and 8).  The rollout steps its copy on its own worker thread;
`mj_step` releases the GIL, so the live loop keeps its rate.

THE COMMAND PROFILE is the flight's (`RecoveryFlight` driving `rig_motion.sdk_move`):

  * a leg is the SDK's `goto` with MINIMUM_JERK, from the joint's last commanded
    GOAL (not its present position: the SDK starts a goto from `goal_position`) to
    the leg's pose over the leg's seconds, sampled at ``sample_period_s`` (the
    SDK's 100 Hz); the bridge forwards the latest sample every
    ``command_period_s`` (its 20 ms loop) and the server applies it at the next
    step.  The rollout applies the sample due at each command tick, and runs one
    command period past the leg so the last sample lands, as live;
  * after the leg, the flight's re-stream passes: while a gross joint is more than
    ``track_tol_deg`` off the leg's pose, the same pose again over
    ``settle_pass_s * (1 + k)``, at most ``retries`` times; still off is the
    flight's ``not_converged`` stop, and the rollout stops there too;
  * the arm's eight joints are stiffened first if any is compliant, holding where
    it is (what the flight's `turn_on` does through the bridge).

Not modelled: the wall-clock jitter of the SDK and bridge loops, and the few tens
of milliseconds between two legs while the flight reads its monitor (the goal is
held then; the rollout goes straight to the next leg).

WHAT IS MEASURED, per window, with `contact_monitor.RuntimeContactMonitor` itself:
the start window (``hold_s`` with the goals unchanged, the state the flight starts
from) and one window per leg, each with the arm/support and arm/object pairs
(``steps``, ``deepest_m``, ``max_force_n``, ``min_dist_m``, ``last_force_n``,
``last_depth_m``), the right pad force at the 50 Hz state ticks, the tracked
objects' positions at the end of the window and the arm's joints (SDK degrees).
Judging is the client's (`reachy_ai.tasks.recovery.rollout`): this module measures.

BOUNDED: at most ``max_sim_s`` of simulated time per candidate (deterministic; a
candidate cut there is reported ``complete: false``) and ``budget_s`` of wall time
(a guard against a loaded host; reported ``timed_out``).  Every candidate of one
request starts from the SAME snapshot, so their results compare.

DETERMINISTIC: the same snapshot and request give the same windows, step for step
(MuJoCo is deterministic single-threaded).  ``state_sha256`` hashes the snapshot's
integration state, the controller's state and the request, so a record says which
state it was rolled out from.

`input_source` is ``sim_truth``: it feeds the recovery's refusal and ranking (a
prediction of what the flight's monitor will see), never a plan or an aim.
"""

from __future__ import annotations

import copy
import hashlib
import json
import math
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import mujoco
import numpy as np

from contact_monitor import RuntimeContactMonitor
from gripper import GripperModel
from joint_map import JOINT_TABLE

#: The right arm's eight SDK joints, the only ones a rollout commands.
ARM_JOINTS: Tuple[str, ...] = (
    "r_shoulder_pitch", "r_shoulder_roll", "r_arm_yaw", "r_elbow_pitch",
    "r_forearm_yaw", "r_wrist_pitch", "r_wrist_roll", "r_gripper")

_BY_NAME = {e.sdk_name: e for e in JOINT_TABLE}

#: The state is pushed (and the monitor's pad force folded in) every this many
#: steps live (500 Hz physics, 50 Hz state); the rollout does the same.
STATE_EVERY_STEPS = 10


@dataclass
class Snapshot:
    """A coherent copy of the live state, taken on the sim thread."""

    model: Any
    data: Any
    controller: Any
    objects: List[Tuple[str, int]]
    sim_step: int
    sim_time_s: float
    scene_revision: str
    taken_ms: float = 0.0
    state_sha256: str = ""


def _clone_controller(live: Any, model: Any) -> Any:
    """A controller with the live one's state, driving ``model`` (the copy)."""
    c = copy.copy(live)
    c.model = model
    c.state = [copy.copy(s) for s in live.state]
    c._effective_target = np.array(live._effective_target, dtype=float).copy()
    c._nominal_kp = np.array(live._nominal_kp, dtype=float).copy()
    c._nominal_bias_p = np.array(live._nominal_bias_p, dtype=float).copy()
    c._nominal_bias_v = np.array(live._nominal_bias_v, dtype=float).copy()
    c._nominal_force = np.array(live._nominal_force, dtype=float).copy()
    return c


def _state_vector(model: Any, data: Any) -> np.ndarray:
    spec = mujoco.mjtState.mjSTATE_INTEGRATION
    out = np.zeros(mujoco.mj_stateSize(model, spec))
    mujoco.mj_getState(model, data, out, spec)
    return out


def state_hash(model: Any, data: Any, controller: Any) -> str:
    """sha256 of the integration state and the controller's state."""
    h = hashlib.sha256()
    h.update(np.ascontiguousarray(_state_vector(model, data), dtype=np.float64).tobytes())
    h.update(np.ascontiguousarray(controller._effective_target, dtype=np.float64).tobytes())
    rows = [(float(s.goal_position), bool(s.compliant), float(s.speed_limit),
             float(s.torque_limit)) for s in controller.state]
    h.update(json.dumps(rows).encode())
    return h.hexdigest()


def take_snapshot(sim: Any, clock: Callable[[], float] = time.perf_counter) -> Snapshot:
    """Copy the live state.  SIM THREAD ONLY, between two steps: it reads
    ``sim.model``, ``sim.data`` and ``sim.controller`` and writes nothing."""
    t0 = clock()
    model = copy.deepcopy(sim.model)
    data = mujoco.MjData(model)
    mujoco.mj_copyData(data, model, sim.data)
    ctrl = _clone_controller(sim.controller, model)
    objs = [(o.object_id, int(o.qpos_adr)) for o in sim.objects._objects]
    snap = Snapshot(model=model, data=data, controller=ctrl, objects=objs,
                    sim_step=int(sim.step), sim_time_s=float(sim.data.time),
                    scene_revision=str(sim.scene_revision))
    snap.state_sha256 = state_hash(model, data, ctrl)
    snap.taken_ms = round((clock() - t0) * 1000.0, 3)
    return snap


def min_jerk(start: np.ndarray, goal: np.ndarray, duration: float, t: float) -> np.ndarray:
    """The SDK's MINIMUM_JERK with zero end velocities and accelerations."""
    if duration <= 0.0:
        return goal.copy()
    tau = min(1.0, max(0.0, t / duration))
    s = 10.0 * tau ** 3 - 15.0 * tau ** 4 + 6.0 * tau ** 5
    return start + (goal - start) * s


@dataclass
class _Run:
    """One candidate's rollout on its own copy."""

    model: Any
    data: Any
    ctrl: Any
    gripper: Any
    objects: List[Tuple[str, int]]
    dt: float
    req: Mapping[str, Any]
    clock: Callable[[], float]
    deadline: float
    max_steps: int
    step: int = 0
    timed_out: bool = False
    monitor: RuntimeContactMonitor = field(default_factory=RuntimeContactMonitor)
    idx: Dict[str, int] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.idx = {n: _BY_NAME[n].mjcf_index for n in ARM_JOINTS}
        self.monitor.start(0, 0)

    # -- reading -------------------------------------------------------------

    def joints_deg(self) -> Dict[str, float]:
        return {n: _BY_NAME[n].mjcf_rad_to_sdk_deg(float(self.data.qpos[i]))
                for n, i in self.idx.items()}

    def goals_deg(self) -> np.ndarray:
        return np.array([_BY_NAME[n].mjcf_rad_to_sdk_deg(
            float(self.ctrl.state[i].goal_position)) for n, i in self.idx.items()])

    def object_positions(self) -> Dict[str, List[float]]:
        return {oid: [round(float(v), 6) for v in self.data.qpos[a:a + 3]]
                for oid, a in self.objects}

    def window(self) -> Dict[str, Any]:
        """The monitor's window since the last one, and a fresh one opened."""
        snap = self.monitor.read(0) or {}
        return {"pairs": snap.get("pairs", []),
                "dropped_pairs": snap.get("dropped_pairs", 0),
                "pad_force_n": snap.get("pad_force_n", 0.0),
                "steps": (snap.get("window") or {}).get("steps", 0),
                "objects": self.object_positions(),
                "joints_deg": {k: round(v, 4) for k, v in self.joints_deg().items()}}

    # -- stepping ------------------------------------------------------------

    def _set_goals_deg(self, goals: np.ndarray) -> None:
        for (n, i), g in zip(self.idx.items(), goals):
            self.ctrl.set_goal_position(i, _BY_NAME[n].sdk_deg_to_mjcf_rad(float(g)))

    def advance(self, n_steps: int) -> bool:
        """Step the copy ``n_steps`` times, folding every step into the monitor.
        False when a bound stopped it (sim time or wall budget)."""
        for _ in range(int(n_steps)):
            if self.step >= self.max_steps:
                return False
            if self.clock() > self.deadline:
                self.timed_out = True
                return False
            self.ctrl.apply(self.data, self.dt)
            mujoco.mj_step(self.model, self.data)
            self.step += 1
            self.monitor.add_step_from_data(self.model, self.data, self.step)
            if self.step % STATE_EVERY_STEPS == 0:
                states = self.gripper.update(self.data)
                right = states.get("right")
                self.monitor.note_state(
                    self.step, float(self.data.time), False, "",
                    float(right.grip_force_n) if right is not None else 0.0, [])
        return True

    def goto(self, pose_deg: np.ndarray, duration: float) -> bool:
        """The SDK's goto as the bridge delivers it (see the module doc)."""
        start = self.goals_deg()
        sample = float(self.req["sample_period_s"])
        period = float(self.req["command_period_s"])
        last_sample_t = math.floor(duration / sample + 1e-9) * sample
        total = int(round((duration + period) / self.dt))
        per_cmd = max(1, int(round(period / self.dt)))
        k = 0
        while k < total:
            t = (k * self.dt)
            t_cmd = math.floor(t / period + 1e-9) * period
            t_sdk = min(last_sample_t, math.floor(t_cmd / sample + 1e-9) * sample)
            self._set_goals_deg(min_jerk(start, pose_deg, duration, t_sdk))
            n = min(per_cmd, total - k)
            if not self.advance(n):
                return False
            k += n
        return True


def _stiffen(run: _Run) -> List[str]:
    """The flight's `turn_on`: a compliant arm joint is made stiff, holding where
    it is (the bridge sets its goal to the present position)."""
    out = []
    for n, i in run.idx.items():
        st = run.ctrl.state[i]
        if st.compliant:
            run.ctrl.set_compliant(i, False)
            run.ctrl.set_goal_position(i, float(run.data.qpos[i]))
            run.ctrl._effective_target[i] = float(run.data.qpos[i])
            out.append(n)
    return out


def rollout_candidate(snap: Snapshot, cand: Mapping[str, Any], req: Mapping[str, Any],
                      clock: Callable[[], float] = time.perf_counter) -> Dict[str, Any]:
    """Roll out ONE candidate's legs from ``snap`` on a fresh copy of it."""
    t0 = clock()
    model = copy.deepcopy(snap.model)
    data = mujoco.MjData(model)
    mujoco.mj_copyData(data, model, snap.data)
    ctrl = _clone_controller(snap.controller, model)
    dt = float(model.opt.timestep)
    run = _Run(model=model, data=data, ctrl=ctrl, gripper=GripperModel(model),
               objects=list(snap.objects), dt=dt, req=req, clock=clock,
               deadline=t0 + float(req["budget_s"]),
               max_steps=int(round(float(req["max_sim_s"]) / dt)))
    stiffened = _stiffen(run)
    gross = [n for n in req["gross_joints"] if n in run.idx]
    tol = float(req["track_tol_deg"])
    out: Dict[str, Any] = {"id": str(cand.get("id") or ""), "stiffened": stiffened,
                           "legs": [], "stop": None, "complete": True,
                           "timed_out": False}
    ok = run.advance(int(round(float(req["hold_s"]) / dt)))
    out["start"] = run.window()
    legs = list(cand.get("legs") or [])
    for k, leg in enumerate(legs if ok else []):
        # a hold leg (#248b, E4) commands nothing: every goal stays where it is
        held = leg.get("hold") is True
        pose = np.array([float(run.goals_deg()[j] if held
                               else leg["pose"].get(n, run.goals_deg()[j]))
                         for j, n in enumerate(ARM_JOINTS)])
        ok = run.goto(pose, float(leg["seconds"]))
        restreams = 0
        worst = 0.0
        if ok:
            def err() -> float:
                now = run.joints_deg()
                return max([abs(now[n] - pose[ARM_JOINTS.index(n)]) for n in gross]
                           or [0.0])
            worst = err()
            for r in range(int(req["retries"])):
                if worst <= tol:
                    break
                ok = run.goto(pose, float(req["settle_pass_s"]) * (1 + r))
                restreams += 1
                if not ok:
                    break
                worst = err()
        win = run.window()
        win.update(leg=k, seconds=float(leg["seconds"]), restreams=restreams,
                   worst_gross_error_deg=round(worst, 4))
        out["legs"].append(win)
        if not ok:
            break
        if worst > tol:
            out["stop"] = {"reason": "not_converged", "leg": k,
                           "detail": ("a gross joint is %.1f deg off leg %d after %d "
                                      "re-streamed passes (tolerance %.1f)"
                                      % (worst, k, restreams, tol))}
            break
    if not ok:
        out["complete"] = False
        out["timed_out"] = run.timed_out
        out["stop"] = {"reason": "timeout" if run.timed_out else "sim_bound",
                       "leg": len(out["legs"]) - 1,
                       "detail": ("the rollout ran past its %.1f s wall budget"
                                  % float(req["budget_s"]) if run.timed_out else
                                  "the rollout reached its %.1f s simulated bound"
                                  % float(req["max_sim_s"]))}
    out["legs_requested"] = len(legs)
    out["sim_s"] = round(run.step * dt, 4)
    out["steps"] = run.step
    out["wall_s"] = round(clock() - t0, 4)
    return out


def run_request(snap: Snapshot, req: Mapping[str, Any],
                clock: Callable[[], float] = time.perf_counter) -> Dict[str, Any]:
    """Every candidate of one request, each from ``snap``.  Plain data."""
    t0 = clock()
    h = hashlib.sha256(snap.state_sha256.encode())
    h.update(json.dumps(_request_key(req), sort_keys=True).encode())
    results = [rollout_candidate(snap, c, req, clock) for c in req["candidates"]]
    return {"sim_step": snap.sim_step, "sim_time_s": snap.sim_time_s,
            "scene_revision": snap.scene_revision,
            "state_sha256": snap.state_sha256,
            "request_sha256": h.hexdigest(),
            "snapshot_ms": snap.taken_ms,
            "wall_s": round(clock() - t0, 4),
            "candidates": results}


def _request_key(req: Mapping[str, Any]) -> Dict[str, Any]:
    keys = ("candidates", "hold_s", "command_period_s", "sample_period_s",
            "track_tol_deg", "gross_joints", "retries", "settle_pass_s", "max_sim_s")
    return {k: req.get(k) for k in keys}
