"""The measurement: native MuJoCo, FWDCenterLabSivaPool, arm settled at REST.

REST AS NORMALLY REACHED (owner decision 2026-11-29).  The baseline is the force
with the arm at REST after `LOWER_TO_REST` has been flown from PRESENT (PRESENT ->
PRESENT_SHUT -> REST_OUT -> REST, each waypoint a minimum-jerk move of its
measured seconds followed by `fly_route`'s re-stream passes until the gross joints
are within TRACK_TOL), the way the system reaches REST.  (The first baseline
commanded REST straight from the home keyframe; it is kept in the file's
`history` for comparison.)

METHOD (recorded in the output, `method`): the world is
`SimulationCore.from_paths(model, scene)` (the actuator and compliance model, the
contact model and the scene the server loads); the right arm's motors are turned
on; PRESENT is commanded and settled, then LOWER_TO_REST is flown as above; the
world then runs ``SETTLE_S`` seconds; then for
``SAMPLE_S`` seconds, after every `core.advance()`, the normal force
(`mujoco.mj_contactForce`, component 0 of the contact-frame force) of every
contact between a robot body and the support (`table_top`, `board`) is summed
PER ROBOT BODY, and the per-step sums are averaged (a step with no contact counts
as 0 N).  Min and max are over the same steps.  The per-geom mean is recorded too
(the thumb frame carries the thumb, palm and back-of-hand boxes, which are
geoms of ONE body, `r_gripper_thumb`; MuJoCo has no separate palm body).
"""

import hashlib
import math
import pathlib

import mujoco
import numpy as np

from . import _REPO

MODEL = _REPO / "native_mujoco" / "model" / "reachy_1_2.xml"
SCENE = _REPO / "scenes" / "FWDCenterLabSivaPool.yaml"
OUT = _REPO / "src" / "reachy_ai" / "tasks" / "recovery" / "rest_contact_baseline.json"
SETTLE_S = 3.0
SAMPLE_S = 1.0
SUPPORT_BODIES = ("table_top", "board")
SCHEMA = 1
DECLARED_BODIES = ("r_forearm", "r_gripper_thumb")


def sha256(path) -> str:
    return hashlib.sha256(pathlib.Path(path).read_bytes()).hexdigest()


REACHED_COMMANDED = "commanded"
REACHED_LOWER_TO_REST = "lower_to_rest"
RESTREAM_RETRIES = 5
RESTREAM_PASS_S = 0.8


def _fly_lower_to_rest(core, R, by_name, dt) -> dict:
    """PRESENT, then LOWER_TO_REST as the route flies it.  Returns what was done."""
    m, d = core.model, core.data

    def meas():
        return {n: by_name(n).mjcf_rad_to_sdk_deg(float(d.qpos[int(m.jnt_qposadr[
            mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, n)])])) for n in R.R_JOINTS}

    def ramp(target, seconds):
        a = meas()
        n = max(1, int(round(seconds / dt)))
        for i in range(1, n + 1):
            t = i / n
            s = 10 * t ** 3 - 15 * t ** 4 + 6 * t ** 5
            for k in R.R_JOINTS:
                core.controller.set_goal_position(
                    "act_" + k, by_name(k).sdk_deg_to_mjcf_rad(a[k] + s * (target[k] - a[k])))
            core.advance()

    ramp(R.PRESENT, 3.0)
    for _ in range(int(round(2.0 / dt))):
        core.advance()
    log = []
    for wp in R.LOWER_TO_REST:
        ramp(wp.pose, wp.seconds)
        names = wp.guard or R.CRITICAL_JOINTS
        passes = 0
        while passes < RESTREAM_RETRIES and max(
                abs(meas()[k] - wp.pose[k]) for k in names) > R.TRACK_TOL:
            ramp(wp.pose, RESTREAM_PASS_S * (1 + passes))
            passes += 1
        log.append({"waypoint": wp.name, "seconds": wp.seconds, "restream_passes": passes})
    return {"route": "LOWER_TO_REST", "from": "PRESENT", "waypoints": log}


def measure(settle_s: float = SETTLE_S, sample_s: float = SAMPLE_S,
            reached_by: str = REACHED_LOWER_TO_REST) -> dict:
    from simulation_core import SimulationCore
    from joint_map import by_name
    from reachy_ai.motion import rig_routes as R

    core = SimulationCore.from_paths(str(MODEL), str(SCENE))
    m, d = core.model, core.data
    for n in R.R_JOINTS:
        core.controller.set_compliant("act_" + n, False)
    dt = float(m.opt.timestep)
    flown = None
    if reached_by == REACHED_LOWER_TO_REST:
        flown = _fly_lower_to_rest(core, R, by_name, dt)
    else:
        for n, v in R.REST.items():
            core.controller.set_goal_position("act_" + n, by_name(n).sdk_deg_to_mjcf_rad(v))
    for _ in range(int(round(settle_s / dt))):
        core.advance()

    body = lambda g: mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, int(m.geom_bodyid[g]))
    gname = lambda g: mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, g) or body(g)
    steps = int(round(sample_s / dt))
    per_body = {}          # body -> list of per-step summed normal force
    per_geom = {}          # (body, geom) -> list
    pen = {}               # body -> deepest penetration seen (m)
    f6 = np.zeros(6)
    for _ in range(steps):
        core.advance()
        step_body, step_geom = {}, {}
        for i in range(d.ncon):
            c = d.contact[i]
            b1, b2 = body(c.geom1), body(c.geom2)
            if not ({b1, b2} & set(SUPPORT_BODIES)):
                continue
            arm, geom = (b1, c.geom1) if b1.startswith("r_") else (b2, c.geom2)
            if not arm.startswith("r_"):
                continue
            mujoco.mj_contactForce(m, d, i, f6)
            fn = abs(float(f6[0]))
            step_body[arm] = step_body.get(arm, 0.0) + fn
            key = (arm, gname(geom))
            step_geom[key] = step_geom.get(key, 0.0) + fn
            if c.dist < 0:
                pen[arm] = max(pen.get(arm, 0.0), -float(c.dist))
        for k in set(per_body) | set(step_body):
            per_body.setdefault(k, [0.0] * 0)
        for k in per_body:
            per_body[k].append(step_body.get(k, 0.0))
        for k in set(per_geom) | set(step_geom):
            per_geom.setdefault(k, [])
        for k in per_geom:
            per_geom[k].append(step_geom.get(k, 0.0))
    # a body first seen late has a short list: pad the front with zeros
    for lst in list(per_body.values()) + list(per_geom.values()):
        lst[:0] = [0.0] * (steps - len(lst))

    def stats(xs):
        a = np.asarray(xs, dtype=float)
        return {"mean_n": round(float(a.mean()), 6), "min_n": round(float(a.min()), 6),
                "max_n": round(float(a.max()), 6),
                "steps_in_contact": int((a > 0).sum()), "steps": int(len(a))}

    pairs = {}
    for b, xs in sorted(per_body.items()):
        s = stats(xs)
        s["support"] = list(SUPPORT_BODIES)
        s["deepest_penetration_mm"] = round(1000.0 * pen.get(b, 0.0), 4)
        s["geoms_mean_n"] = {g: round(float(np.mean(v)), 6)
                             for (bb, g), v in sorted(per_geom.items()) if bb == b}
        pairs[b] = s
    for b in DECLARED_BODIES:
        if b not in pairs:        # no contact with the support at REST: 0 N, and it says so
            pairs[b] = {"mean_n": 0.0, "min_n": 0.0, "max_n": 0.0,
                        "steps_in_contact": 0, "steps": steps,
                        "support": list(SUPPORT_BODIES),
                        "deepest_penetration_mm": 0.0, "geoms_mean_n": {},
                        "note": "no contact with the support at REST in this world: "
                                "a cap of factor x 0 is 0, any force stops the flight"}
    return {
        "schema": SCHEMA,
        "scene": SCENE.name,
        "scene_sha256": sha256(SCENE),
        "scene_hash_covers": "the named scene file only (its `extends:` parents are not hashed)",
        "model": MODEL.name,
        "model_sha256": sha256(MODEL),
        "mujoco_version": mujoco.__version__,
        "timestep_s": dt,
        "settle_s": settle_s,
        "sample_s": sample_s,
        "pose": "rig_routes.REST, motors on, gripper shut",
        "reached_by": reached_by,
        "route_flown": flown,
        "method": (__doc__ or "").strip().split("\n\n", 1)[1].replace("\n", " ").strip(),
        "declared_pairs": list(DECLARED_BODIES),
        "pairs": pairs,
    }
