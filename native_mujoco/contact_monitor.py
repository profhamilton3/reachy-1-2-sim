"""The runtime contact monitor for a recovery flight (#213, design note §2.5).

`contact_accumulator.ContactAccumulator` is gated behind `--record`, covers only
arm geoms against tracked objects, and drains into the 50 Hz state push.  A
recovery flight needs the opposite: ARM/SUPPORT AND ARM/OBJECT pairs, with the
NORMAL FORCE summed per pair, available to ONE requester on demand, switched on
only for the recovery window.  This is that, and nothing else:

  * a RUNTIME SWITCH: `active` is false until some connection sends
    `monitor_contacts start`.  While false the sim thread pays one attribute
    read per step and nothing more, so the default path's cost and shape are
    what they were;
  * PER-CONNECTION WINDOWS: each requester has its own window, opened by `start`
    and `read`, so a reader never takes another's contacts; at most
    `MAX_MONITOR_CLIENTS` connections monitor at once;
  * BOUNDED: at most `MAX_MONITOR_PAIRS` pairs per window (the rest are counted,
    not kept) and `MAX_MONITOR_OBJECTS` objects in a reply;
  * ID-FILTERED, as the accumulator is: per step the contact arrays are cut down
    with numpy index masks before any name lookup or force computation, so a
    step with no arm contact costs a few vector operations;
  * READ-ONLY: it reads `MjData` the sim thread already stepped.  It never
    advances, edits or resets anything.

WHAT A STEP COUNTS.  A contact is active when its distance is <= 0 (touching or
penetrating).  For each (arm body, other body) pair the monitor sums the normal
force (`mj_contactForce`, component 0) over that pair's active contacts IN ONE
STEP, then keeps the MAXIMUM of those per-step sums over the window
(`max_force_n`), the number of steps the pair was in contact (`steps`) and the
deepest penetration (`deepest_m`): the numbers `RecoveryFlight` compares with the
force cap and the depth bound.  It also keeps the pair's force sum and deepest
penetration at its LAST contact step of the window (`last_force_n`,
`last_depth_m`, capability version 2): a retreat that starts on a REST support
must show them strictly falling from window to window (#213 follow-up).

ARM BODIES are the right arm's: every body whose name starts with `r_`.  OTHER
bodies are everything that is not a robot body (`r_`, `l_`, `torso`, `head`):
the support (`table_top`, `board`), the rig, the pool, the tracked objects.

THREADING.  `add_step_from_data` and `note_state` run on the sim thread; `start`,
`read` and `stop` on the asyncio loop.  One short lock guards the windows; it is
held only to fold in a step's result or to copy a window out, never across I/O.

Truth: the reply is `input_source: sim_truth`.  It is the flight's MONITOR (a
stop decision), not planning or aiming data.
"""

from __future__ import annotations

import threading
import time
from typing import Any, Dict, FrozenSet, List, Optional, Tuple

import mujoco
import numpy as np

from protocol import MAX_MONITOR_CLIENTS, MAX_MONITOR_OBJECTS, MAX_MONITOR_PAIRS

#: Bodies that are the robot's own: a contact between one of these and an arm
#: body is self-contact, not the arm's doing.
ROBOT_PREFIXES: Tuple[str, ...] = ("r_", "l_")
ROBOT_BODIES: FrozenSet[str] = frozenset({"torso", "head"})
ARM_PREFIX = "r_"


class _Pair:
    __slots__ = ("steps", "max_force", "deepest", "min_dist", "first", "last",
                 "last_force", "last_depth")

    def __init__(self) -> None:
        self.steps = 0
        self.max_force = 0.0
        self.deepest = 0.0
        self.min_dist = float("inf")
        self.first = -1
        self.last = -1
        self.last_force = 0.0
        self.last_depth = 0.0


class _Window:
    def __init__(self, sim_step: int) -> None:
        self.pairs: Dict[Tuple[str, str], _Pair] = {}
        self.dropped = 0
        self.opened_at_step = sim_step
        self.max_grip = 0.0


class RuntimeContactMonitor:
    """See the module docstring."""

    def __init__(self, max_pairs: int = MAX_MONITOR_PAIRS,
                 max_clients: int = MAX_MONITOR_CLIENTS,
                 max_objects: int = MAX_MONITOR_OBJECTS) -> None:
        self._max_pairs = int(max_pairs)
        self._max_clients = int(max_clients)
        self._max_objects = int(max_objects)
        self._lock = threading.Lock()
        self._windows: Dict[int, _Window] = {}
        #: Read by the sim thread without the lock: a bool is atomic, and a
        #: stale False for one step only delays the first window by a step.
        self.active = False
        # (model, is_arm[body], is_robot[body], body name by id)
        self._cache: tuple = (None, None, None, None)
        self._last_step = 0
        self._last_time_s = 0.0
        self._last_step_mono = time.monotonic()
        self._objects: Dict[str, List[float]] = {}
        self._paused = False
        self._scene_revision = ""

    # -- the switch (event loop) -----------------------------------------------

    def start(self, conn_id: int, sim_step: int) -> Tuple[bool, str]:
        """Open (or reopen, empty) this connection's window."""
        with self._lock:
            if conn_id not in self._windows and len(self._windows) >= self._max_clients:
                return False, ("at most %d connections may monitor contacts at "
                               "once" % self._max_clients)
            self._windows[conn_id] = _Window(sim_step)
            self.active = True
        return True, ""

    def stop(self, conn_id: int) -> bool:
        """Close this connection's window.  True if it had one."""
        with self._lock:
            had = self._windows.pop(conn_id, None) is not None
            self.active = bool(self._windows)
        return had

    def monitoring(self, conn_id: int) -> bool:
        with self._lock:
            return conn_id in self._windows

    def read(self, conn_id: int) -> Optional[Dict[str, Any]]:
        """This connection's window since the last read/start, and a fresh one
        opened; None if it is not monitoring.  Copies out under the lock and
        returns plain data."""
        with self._lock:
            w = self._windows.get(conn_id)
            if w is None:
                return None
            self._windows[conn_id] = _Window(self._last_step)
            objects = dict(list(self._objects.items())[:self._max_objects])
            snap = dict(sim_step=self._last_step, sim_time_s=self._last_time_s,
                        paused=self._paused, scene_revision=self._scene_revision,
                        age_s=max(0.0, time.monotonic() - self._last_step_mono))
        pairs = []
        for (b1, b2), p in sorted(w.pairs.items()):
            pairs.append({"body1": b1, "body2": b2, "steps": p.steps,
                          "deepest_m": round(p.deepest, 6),
                          "max_force_n": round(p.max_force, 6),
                          "min_dist_m": round(p.min_dist, 6),
                          "last_force_n": round(p.last_force, 6),
                          "last_depth_m": round(p.last_depth, 6),
                          "first_sim_step": p.first, "last_sim_step": p.last})
        snap.update(
            pairs=pairs, dropped_pairs=w.dropped, pad_force_n=round(w.max_grip, 6),
            objects=objects,
            window={"first_sim_step": w.opened_at_step,
                    "last_sim_step": snap["sim_step"],
                    "steps": max(0, snap["sim_step"] - w.opened_at_step)})
        return snap

    # -- the sim thread -----------------------------------------------------------

    def _resolve(self, model):
        cached, is_arm, is_robot, names = self._cache
        if cached is model:
            return is_arm, is_robot, names
        names = [mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, b) or ""
                 for b in range(model.nbody)]
        is_arm = np.array([n.startswith(ARM_PREFIX) for n in names], dtype=bool)
        is_robot = np.array(
            [n.startswith(ROBOT_PREFIXES) or n in ROBOT_BODIES for n in names],
            dtype=bool)
        self._cache = (model, is_arm, is_robot, names)
        return is_arm, is_robot, names

    def mark_step(self, mono: float) -> None:
        """The sim thread stepped (not paused) at this monotonic time."""
        self._last_step_mono = mono

    def add_step_from_data(self, model, data, sim_step: int) -> None:
        """Fold one physics step's arm/support and arm/object contacts into
        every open window.  Call only while `active`."""
        n = int(data.ncon)
        if n == 0 or not self._windows:
            return
        is_arm, is_robot, names = self._resolve(model)
        g1 = data.contact.geom1[:n]
        g2 = data.contact.geom2[:n]
        b1 = model.geom_bodyid[g1]
        b2 = model.geom_bodyid[g2]
        a1, a2 = is_arm[b1], is_arm[b2]
        # exactly one side is an arm body, the other is not a robot body
        mask = ((a1 & ~is_robot[b2]) | (a2 & ~is_robot[b1])) & (data.contact.dist[:n] <= 0.0)
        idx = np.nonzero(mask)[0]
        if idx.size == 0:
            return
        step_force: Dict[Tuple[str, str], float] = {}
        step_depth: Dict[Tuple[str, str], float] = {}
        step_dist: Dict[Tuple[str, str], float] = {}
        f6 = np.zeros(6)
        for i in idx:
            i = int(i)
            arm_first = bool(a1[i])
            arm_b = int(b1[i] if arm_first else b2[i])
            oth_b = int(b2[i] if arm_first else b1[i])
            key = (names[arm_b], names[oth_b])
            mujoco.mj_contactForce(model, data, i, f6)
            step_force[key] = step_force.get(key, 0.0) + abs(float(f6[0]))
            dist = float(data.contact.dist[i])
            step_dist[key] = min(step_dist.get(key, 0.0), dist)
            step_depth[key] = max(step_depth.get(key, 0.0), -dist)
        with self._lock:
            for w in self._windows.values():
                for key, force in step_force.items():
                    p = w.pairs.get(key)
                    if p is None:
                        if len(w.pairs) >= self._max_pairs:
                            w.dropped += 1
                            continue
                        p = w.pairs[key] = _Pair()
                    p.steps += 1
                    if force > p.max_force:
                        p.max_force = force
                    p.deepest = max(p.deepest, step_depth[key])
                    p.min_dist = min(p.min_dist, step_dist[key])
                    if p.first < 0:
                        p.first = sim_step
                    p.last = sim_step
                    p.last_force = force
                    p.last_depth = step_depth[key]

    def note_state(self, sim_step: int, sim_time_s: float, paused: bool,
                   scene_revision: str, grip_force_n: float,
                   objects: List[Dict[str, Any]]) -> None:
        """At each state push (sim thread): the latest object positions and the
        right gripper's pad force, folded into every window's maximum."""
        objs: Dict[str, List[float]] = {}
        for o in objects:
            oid = o.get("object_id")
            pos = o.get("pos_xyz")
            if isinstance(oid, str) and isinstance(pos, (list, tuple)) and len(pos) == 3:
                objs[oid] = [round(float(v), 6) for v in pos]
        with self._lock:
            self._last_step = sim_step
            self._last_time_s = sim_time_s
            self._paused = paused
            self._scene_revision = scene_revision
            self._objects = objs
            for w in self._windows.values():
                if grip_force_n > w.max_grip:
                    w.max_grip = float(grip_force_n)
