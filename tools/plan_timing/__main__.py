"""Time one live placement planning call, phase by phase (#233).

Runs exactly what the panel's motion worker runs before any motion
(`web/motion_worker.py` `_crane_preflight` for a ``place_on_cell`` job):
``SceneModel.from_yaml`` + ``update_poses`` from the live poses, a
``CartesianPlanner`` over an arm, then ``side_grasp_live.plan_place_choice``
(the side-on grasp AND the crane, the larger margin wins).  No motion, no
simulator writes; nothing in the planner is changed, only wrapped with timers.

The arm is either the host mirror of the simulator's IK (``--arm host``,
`tests/unit/host_ik_arm.py`, pure compute in this process) or the live SDK
arm (``--arm sdk``: ``ReachySDK(host).r_arm``, so every IK/FK is a gRPC call
to the Reachy v1 server, as in the live worker).

Buckets are INCLUSIVE wall times (a check that calls IK includes that IK time;
``ik_fk_inside_s`` says how much); ``ik`` and ``fk`` are leaves.

    python -m tools.plan_timing --scene FWDCenterLabSivaPool --object part221_a \\
        --origin r2c2 --cell r1c1 [--truth TRUTH.json] [--arm host|sdk] \\
        [--sdk-host localhost] [--grasps side,crane] [--profile N] --out OUT.json
"""

from __future__ import annotations

import argparse
import cProfile
import datetime
import functools
import io
import json
import os
import platform
import pstats
import sys
import time

_HERE = os.path.dirname(os.path.abspath(__file__))
#: ``PLAN_TIMING_REPO`` times another checkout's planner (e.g. a worktree at
#: an older commit) with this harness: its src/, tests/unit and scenes/ are used.
_REPO = os.path.abspath(os.environ.get("PLAN_TIMING_REPO") or os.path.join(_HERE, "..", ".."))
for _p in (os.path.join(_REPO, "src"), "/opt/src", os.path.join(_REPO, "tests", "unit"), _HERE):
    if os.path.isdir(_p) and _p not in sys.path:
        sys.path.insert(0, _p)

#: (bucket, module, qualified attribute).  Functions are replaced wherever a
#: loaded ``reachy_ai`` module holds a reference to them (``from x import f``
#: binds a second name), methods on their class.
TIMED = (
    ("scene_build", "reachy_ai.scene.awareness", "SceneModel.from_yaml"),
    ("scene_build", "reachy_ai.scene.awareness", "SceneModel.update_poses"),
    ("whole_arm_preflight", "reachy_ai.motion.kinematics", "CartesianPlanner.check_arm_path"),
    ("whole_arm_preflight", "reachy_ai.tasks.side_grasp_live", "BoxHandPlanner.check_arm_path"),
    ("collision_check", "reachy_ai.motion.kinematics", "CartesianPlanner.check_collisions"),
    ("clearance", "reachy_ai.motion.kinematics", "CartesianPlanner.clearances"),
    ("clearance", "reachy_ai.motion.kinematics", "CartesianPlanner.path_clearances"),
    ("clearance", "reachy_ai.tasks.side_grasp_live", "hand_clearance"),
    ("clearance", "reachy_ai.tasks.side_grasp_live", "back_table_clearance"),
    ("clearance", "reachy_ai.motion.footprint", "route_footprint_clearances"),
    ("clearance", "reachy_ai.tasks.crane_place_live", "exits_open"),
    ("segment_distance", "reachy_ai.scene.awareness", "segment_object_distance"),
    ("plan_checks", "reachy_ai.tasks.crane_pick_live", "check_crane_plan"),
    ("plan_checks", "reachy_ai.tasks.crane_place_live", "check_place"),
    ("plan_checks", "reachy_ai.tasks.side_grasp_live", "check_side_extras"),
    ("plan_checks", "reachy_ai.tasks.side_grasp_live", "_dest_extras"),
    ("side_candidates", "reachy_ai.tasks.side_grasp_live", "side_candidates"),
    ("grasp_side_total", "reachy_ai.tasks.side_grasp_live", "plan_side_place"),
    ("grasp_crane_total", "reachy_ai.tasks.crane_place_live", "plan_crane_place"),
)


class Clock:
    def __init__(self):
        self.buckets = {}
        self.ikfk_s = 0.0
        self.depth = {}

    def add(self, name, dt, ikfk_inside=0.0):
        b = self.buckets.setdefault(name, {"calls": 0, "wall_s": 0.0, "ik_fk_inside_s": 0.0})
        b["calls"] += 1
        b["wall_s"] += dt
        b["ik_fk_inside_s"] += ikfk_inside

    def wrap(self, name, fn, leaf=False):
        clock = self

        @functools.wraps(fn)
        def timed(*a, **kw):
            # Re-entrant calls of the same bucket are counted once (outermost).
            d = clock.depth.get(name, 0)
            clock.depth[name] = d + 1
            ik0 = clock.ikfk_s
            t0 = time.perf_counter()
            try:
                return fn(*a, **kw)
            finally:
                dt = time.perf_counter() - t0
                clock.depth[name] = d
                if d == 0:
                    if leaf:
                        clock.ikfk_s += dt
                    clock.add(name, dt, 0.0 if leaf else clock.ikfk_s - ik0)
        timed.__wrapped_by_plan_timing__ = True
        return timed


def install(clock):
    """Wrap every TIMED function that exists in this checkout; return the
    names that do not (an older commit may lack some)."""
    import importlib
    missing = []
    for bucket, modname, attr in TIMED:
        try:
            mod = importlib.import_module(modname)
        except ImportError:
            missing.append(f"{modname}.{attr}")
            continue
        if "." in attr:
            cls_name, meth = attr.split(".")
            cls = getattr(mod, cls_name, None)
            if cls is None or meth not in cls.__dict__:
                missing.append(f"{modname}.{attr}")
                continue
            raw = cls.__dict__[meth]
            if isinstance(raw, classmethod):
                setattr(cls, meth, classmethod(clock.wrap(bucket, raw.__func__)))
            else:
                setattr(cls, meth, clock.wrap(bucket, raw))
            continue
        orig = getattr(mod, attr, None)
        if orig is None:
            missing.append(f"{modname}.{attr}")
            continue
        new = clock.wrap(bucket, orig)
        for m in list(sys.modules.values()):
            if getattr(m, "__name__", "").startswith("reachy_ai") and getattr(m, attr, None) is orig:
                setattr(m, attr, new)
    return missing


def without_pool(path, keep):
    """A temporary scene: ``path`` with every ``pool_*`` and ``part*`` object
    dropped except ``keep`` (`scene_io` ``drop_objects``), i.e. the base lab
    scene plus the one object being moved."""
    import tempfile
    import yaml
    from reachy_ai.scene.awareness import SceneModel
    full = SceneModel.from_yaml(path)
    ids = full.objects() if callable(full.objects) else full.objects
    drop = sorted(i for i in ids if (i.startswith("pool_") or i.startswith("part")) and i != keep)
    fd, tmp = tempfile.mkstemp(suffix=".yaml", prefix="plan_timing_scene_")
    with os.fdopen(fd, "w") as f:
        yaml.safe_dump({"schema_version": "1.0", "extends": os.path.abspath(path),
                        "name": "plan_timing_without_pool", "drop_objects": drop}, f)
    return tmp, drop


class TimedArm:
    """The arm, with IK and FK timed and counted; everything else passes through."""

    def __init__(self, arm, clock):
        self._arm = arm
        self.inverse_kinematics = clock.wrap("ik", arm.inverse_kinematics, leaf=True)
        self.forward_kinematics = clock.wrap("fk", arm.forward_kinematics, leaf=True)

    def __getattr__(self, name):
        return getattr(self._arm, name)


def _repo_id():
    """The timed checkout's commit (not its path: artifacts carry no host paths)."""
    import subprocess
    try:
        return subprocess.run(["git", "-C", _REPO, "rev-parse", "HEAD"], capture_output=True,
                              text=True, timeout=10).stdout.strip() or os.path.basename(_REPO)
    except Exception:                             # noqa: BLE001 - no git in the image
        return os.path.basename(_REPO)


def scene_path(name):
    if os.path.isfile(name):
        return name
    for root in (os.path.join(_REPO, "scenes"), "/opt/scenes"):
        p = os.path.join(root, name if name.endswith(".yaml") else name + ".yaml")
        if os.path.isfile(p):
            return p
    raise SystemExit(f"scene not found: {name}")


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--scene", default="FWDCenterLabSivaPool")
    p.add_argument("--object", default="part221_a")
    p.add_argument("--origin", default="r2c2")
    p.add_argument("--cell", default="r1c1")
    p.add_argument("--truth", default="", help="truth.v1-style JSON: every object's pos_xyz/quat_wxyz")
    p.add_argument("--arm", choices=("host", "sdk"), default="host")
    p.add_argument("--sdk-host", default="localhost")
    p.add_argument("--sdk-port", type=int, default=50051)
    p.add_argument("--grasps", default="side,crane")
    p.add_argument("--profile", type=int, default=0, help="also keep the top N cProfile rows")
    p.add_argument("--drop-pool", action="store_true",
                   help="drop every pool_*/part* object except --object")
    p.add_argument("--label", default="")
    p.add_argument("--out", required=True)
    a = p.parse_args(argv)

    clock = Clock()
    from reachy_ai.motion.kinematics import CartesianPlanner
    from reachy_ai.scene.awareness import SceneModel
    from reachy_ai.tasks import crane_pick_live as CP
    from reachy_ai.tasks import side_grasp_live as SG
    missing = install(clock)

    t_conn = time.perf_counter()
    if a.arm == "host":
        from host_ik_arm import HostIKArm
        arm, sdk = HostIKArm(), None
    else:
        from reachy_sdk import ReachySDK
        sdk = ReachySDK(host=a.sdk_host, sdk_port=a.sdk_port)   # as motion_worker.Connection
        time.sleep(0.8)            # motion_worker.CONNECT_SETTLE_S
        arm = sdk.r_arm
    connect_s = time.perf_counter() - t_conn

    oid, cell = a.object, "cell_" + a.cell.replace("cell_", "")
    t_all = time.perf_counter()
    spath, dropped = scene_path(a.scene), []
    if a.drop_pool:
        spath, dropped = without_pool(spath, oid)
    model = SceneModel.from_yaml(spath)
    n_objects = len(model.objects() if callable(model.objects) else model.objects)
    if a.truth:
        truth = json.load(open(a.truth))["objects"]
        known = model.objects() if callable(model.objects) else model.objects
        live = {k: tuple(v["pos_xyz"]) for k, v in truth.items() if k in known}
        pos, quat = tuple(truth[oid]["pos_xyz"]), tuple(truth[oid]["quat_wxyz"])
        model.update_poses(live)
        pose_source = os.path.basename(a.truth)
    else:
        x, y, z = model.cell_center("cell_" + a.origin.replace("cell_", ""))
        pos, quat = (x, y, z + model.get(oid).size[2] / 2.0), (1.0, 0.0, 0.0, 0.0)
        pose_source = f"cell centre {a.origin}"
    model.update_poses({oid: pos})
    planner = CartesianPlanner(TimedArm(arm, clock), scene=model)
    seen = CP.Observation(pos, quat, 0.0, False)
    events = []
    grasps = tuple(g.strip() for g in a.grasps.split(",") if g.strip())
    grasps = tuple(SG.GRASP_SIDE if g == "side" else SG.GRASP_CRANE if g == "crane" else g
                   for g in grasps)
    prof = cProfile.Profile() if a.profile else None
    result = {}
    t_plan, c_plan = time.perf_counter(), time.process_time()
    try:
        if prof:
            prof.enable()
        ch = SG.plan_place_choice(planner, model, oid, cell, seen,
                                  on_event=lambda k, **kw: events.append(
                                      (round(time.perf_counter() - t_plan, 3), k)),
                                  grasps=grasps)
        rec = ch.record()
        result = {"ok": True, "used": rec.get("used") if isinstance(rec, dict) else None,
                  "choice": json.loads(json.dumps(rec, default=str))}
    except CP.CraneRefused as exc:
        result = {"ok": False, "stage": exc.stage, "reason": exc.reason}
    finally:
        if prof:
            prof.disable()
    plan_s = time.perf_counter() - t_plan
    plan_cpu_s = time.process_time() - c_plan
    total_s = time.perf_counter() - t_all

    out = {
        "schema": "plan_timing.v1",
        "label": a.label,
        "utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "host": {"machine": platform.machine(), "system": platform.system(),
                 "python": platform.python_version(),
                 "in_container": os.path.exists("/.dockerenv"),
                 "loadavg": list(os.getloadavg()) if hasattr(os, "getloadavg") else None},
        "request": {"scene": a.scene, "object": oid, "cell": cell, "pose_source": pose_source,
                    "position": list(pos), "grasps": list(grasps), "arm": a.arm,
                    "scene_objects": n_objects, "dropped": dropped,
                    "repo": _repo_id(), "untimed_missing": missing},
        "connect_s": round(connect_s, 3),
        "plan_place_choice_s": round(plan_s, 3),
        # This process's CPU over the call (all its threads): robust to host
        # load, but excludes the SDK server's IK when --arm sdk.
        "plan_place_choice_cpu_s": round(plan_cpu_s, 3),
        "total_s": round(total_s, 3),
        "ik_fk_total_s": round(clock.ikfk_s, 3),
        "buckets": {k: {"calls": v["calls"], "wall_s": round(v["wall_s"], 3),
                        "ik_fk_inside_s": round(v["ik_fk_inside_s"], 3),
                        "per_call_ms": round(1000 * v["wall_s"] / max(v["calls"], 1), 3)}
                    for k, v in sorted(clock.buckets.items(), key=lambda kv: -kv[1]["wall_s"])},
        "phase_events": [e for e in events if e[1] in ("phase", "GRASP_CHOSEN", "side_place_chosen",
                                                       "REFUSED")][:200],
        "result": result,
    }
    if prof:
        s = io.StringIO()
        pstats.Stats(prof, stream=s).sort_stats("tottime").print_stats(a.profile)
        out["profile_tottime"] = s.getvalue().splitlines()
    with open(a.out, "w") as f:
        json.dump(out, f, indent=1, default=str)
    print(json.dumps({k: out[k] for k in ("label", "plan_place_choice_s", "plan_place_choice_cpu_s", "ik_fk_total_s", "result")},
                     default=str)[:600])
    print("buckets:", json.dumps(out["buckets"]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
