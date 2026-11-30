"""A3: the hand beside a part with a pad INSIDE the clearance allowance, so the
crane's `plan_way_out` refuses it (the 2026-10-07 case, reproduced; design note
section 8).  Host side: numpy, the host IK mirror and the crane's own functions.

THE CONSTRUCTION.  The crane's plan for the part (its grasp rung, hand open) puts
both pads a few mm from the part.  The hand is moved along the jaw's closing axis
(`crane_pick_live._shifted`, the way the crane's own sideways correction moves it)
until the FINGER pad's clearance to the part (`grasp_alignment.obb_separation`, the
measure `judge_way_out` uses) is ``allowance - delta``: ``delta_mm`` is how far
INSIDE the allowance the pad is, 0.05-0.45 mm; the clearance stays positive
(touching is not asked for).  The allowance is the crane's own
`prediction_tolerance` for the way out, read from the first report.

THE TRIGGER IS VERIFIED, NOT ASSUMED.  `plan_way_out` is run on the constructed
state (nothing else is changed: no threshold, no floor) and its refusal, or its
acceptance by the separating retreat, is recorded.  With the post-#173 separating
retreat a pad barely inside the allowance can be withdrawn from, so `construct_refused`
steps ``delta`` up by 0.05 mm from the requested value, never past 0.45 mm, until
the way out is refused, and says which ``delta`` did it.  A state that is never
refused in the range is returned with ``refused: False``: the scenario's trigger was
NOT reproduced, and the run says so.

THE LIVE LOOP.  The simulator's arm tracks its commands with an offset of a few mm,
so the commanded construction is not the measured one: `refine` takes the MEASURED
joints and gripper, measures the finger clearance against the live part, and
returns the correction of the commanded pose that closes the error; the runner
re-seeds until the measured clearance is within `TOLERANCE_MM` of the target.
"""

import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

DELTA_RANGE_MM = (0.05, 0.45)
DELTA_STEP_MM = 0.05
#: How close the measured finger clearance must come to the target, mm.
TOLERANCE_MM = 0.04


def _imports():
    from reachy_ai.motion import grasp_alignment as G
    from reachy_ai.motion.kinematics import CartesianPlanner
    from reachy_ai.scene.awareness import SceneModel
    from reachy_ai.tasks import crane_pick_live as C
    from host_ik_arm import HostIKArm
    return G, CartesianPlanner, SceneModel, C, HostIKArm


def build_plan(scene_path: str, object_id: str, cell: str,
               live_pos: Optional[Sequence[float]] = None,
               live_quat: Optional[Sequence[float]] = None):
    """The crane's own plan for ``object_id`` (host IK).  Returns
    ``(scene, planner, plan, observation)``.  ``cell`` is the scene's cell name
    (``cell_r3c2``) used when no live pose is given."""
    G, CartesianPlanner, SceneModel, C, HostIKArm = _imports()
    scene = SceneModel.from_yaml(scene_path)
    if live_pos is None:
        x, y, z = scene.cell_center(cell)
        live_pos = (x, y, z + scene.get(object_id).size[2] / 2.0)
    scene.update_poses({object_id: tuple(float(v) for v in live_pos)})
    quat = tuple(live_quat) if live_quat is not None else (1.0, 0.0, 0.0, 0.0)
    obs = C.Observation(tuple(float(v) for v in live_pos), quat, 0.0, False, 0.0)
    planner = CartesianPlanner(HostIKArm(), scene=scene)
    plan = C.plan_crane_pick(planner, scene, object_id, obs,
                             spec=C.CraneSpec(pause_s=0.2, hold_s=0.2))
    return scene, planner, plan, obs


def release_gripper_deg(scene, plan, obs, cmd: Sequence[float]) -> float:
    """The gripper angle a REAL release opens to (#201): the object's width across
    the jaw plus `CraneSpec.release_margin_m` (4 mm in all, shared by the two
    pads), never wider than the plan's opening.  The state beside a part after a
    release has this narrow gap, so the separating retreat has little room: that is
    what makes the way out refuse."""
    _G, _P, _S, C, _H = _imports()
    return float(C.release_target_deg(plan.spec, scene.grasp_target(plan.object_id),
                                      obs, (list(cmd), float(plan.spec.opening_deg))))


def pad_clearances_mm(joints: Sequence[float], gripper_deg: float, box) -> Dict[str, float]:
    """The thumb and finger OBB clearances to ``box``, mm (the rule's measure)."""
    G, _p, _s, _c, _h = _imports()
    h = G.hand_frames(list(joints), gripper_deg)
    return {"thumb": round(1000.0 * float(G.obb_separation(h.thumb, box)), 4),
            "finger": round(1000.0 * float(G.obb_separation(h.finger, box)), 4)}


def _shift_to(planner, plan, cmd: List[float], gm: float, box, want_m: float,
              tries: int = 8) -> Tuple[List[float], float]:
    """Move ``cmd`` along the closing axis until the finger clearance is
    ``want_m``.  Returns the pose and the finger clearance reached (m)."""
    G, _P, _S, C, _H = _imports()
    n = np.asarray(G.pad_clearance(G.hand_frames(cmd, gm), box).face_normal, dtype=float)

    def fi(q):
        return float(G.obb_separation(G.hand_frames(q, gm).finger, box))
    cur, cur_fi = list(cmd), fi(cmd)
    for _ in range(tries):
        err = cur_fi - want_m
        if abs(err) < 5e-6:
            break
        best = None
        for sign in (1.0, -1.0):
            got, _moved = C._shifted(planner, plan, cur, sign * err * n)
            if got is None:
                continue
            f = fi(list(got))
            if best is None or abs(f - want_m) < abs(best[1] - want_m):
                best = (list(got), f)
        if best is None or abs(best[1] - want_m) >= abs(cur_fi - want_m):
            break
        cur, cur_fi = best
    return cur, cur_fi


def judge(planner, scene, plan, cmd: List[float], gm: float, box,
          offset: Optional[Sequence[float]] = None) -> Dict[str, Any]:
    """`plan_way_out` on this state: refused or not, and what each candidate said."""
    _G, _P, _S, C, _H = _imports()
    off = np.zeros(7) if offset is None else np.asarray(offset, dtype=float)
    found, reports = C.plan_way_out(planner, scene, plan, list(cmd), 0, gm, box, off)
    return {"refused": found is None, "way_out": None if found is None else found.kind,
            "allowance_mm": next((r.get("tolerance_mm") for r in reports
                                  if r.get("tolerance_mm") is not None), None),
            "reports": [{"label": r.get("label"), "ok": r.get("ok"),
                         "start_mm": r.get("start_mm"), "reason": r.get("reason")}
                        for r in reports]}


def construct(scene_path: str, object_id: str, cell: str, delta_mm: float, *,
              live_pos=None, live_quat=None, built=None) -> Dict[str, Any]:
    """One construction at ``delta_mm`` inside the allowance."""
    t0 = time.time()
    scene, planner, plan, obs = built or build_plan(scene_path, object_id, cell,
                                                    live_pos, live_quat)
    G, _P, _S, C, _H = _imports()
    gm = release_gripper_deg(scene, plan, obs, plan.rungs[0])
    first = judge(planner, scene, plan, list(plan.rungs[0]), gm, plan.obj)
    allowance_m = float(first["allowance_mm"]) / 1000.0
    want = allowance_m - delta_mm / 1000.0
    cmd, fi_m = _shift_to(planner, plan, list(plan.rungs[0]), gm, plan.obj, want)
    verdict = judge(planner, scene, plan, cmd, gm, plan.obj)
    clear = pad_clearances_mm(cmd, gm, plan.obj)
    return {"object_id": object_id, "cell": cell, "delta_mm": round(delta_mm, 3),
            "allowance_mm": verdict["allowance_mm"], "target_finger_mm": round(1000 * want, 4),
            "clearance_mm": clear, "joints": [round(v, 4) for v in cmd],
            "gripper_deg": gm, "refused": verdict["refused"],
            "way_out": verdict["way_out"], "reports": verdict["reports"],
            "plan_present": [round(float(v), 4) for v in plan.present],
            "ladder": [[round(float(v), 4) for v in q] for q in plan.rungs],
            "construct_seconds": round(time.time() - t0, 2),
            "input_source": "sim_truth"}


def delta_order(delta_mm: float) -> List[float]:
    """The deltas tried, in order: the requested one, then upward in 0.05 mm steps
    to 0.45 mm, then downward from it to 0.05 mm."""
    lo, hi = DELTA_RANGE_MM
    d0 = min(hi, max(lo, round(float(delta_mm) / DELTA_STEP_MM) * DELTA_STEP_MM))
    up = [round(d0 + k * DELTA_STEP_MM, 3) for k in range(0, int(round((hi - d0) / DELTA_STEP_MM)) + 1)]
    down = [round(d0 - k * DELTA_STEP_MM, 3) for k in range(1, int(round((d0 - lo) / DELTA_STEP_MM)) + 1)]
    return up + down


def construct_refused(scene_path: str, object_id: str, cell: str, delta_mm: float, *,
                      live_pos=None, live_quat=None) -> Dict[str, Any]:
    """The first construction in `delta_order` whose way out is refused; else the
    requested one, ``refused: False`` (the trigger was NOT reproduced)."""
    built = build_plan(scene_path, object_id, cell, live_pos, live_quat)
    tried: List[Dict[str, Any]] = []
    first: Optional[Dict[str, Any]] = None
    chosen: Optional[Dict[str, Any]] = None
    for d in delta_order(delta_mm):
        out = construct(scene_path, object_id, cell, d, built=built)
        first = first or out
        tried.append({"delta_mm": out["delta_mm"], "refused": out["refused"],
                      "way_out": out["way_out"]})
        if out["refused"]:
            chosen = out
            break
    out = dict(chosen or first or {})
    out["requested_delta_mm"] = round(float(delta_mm), 3)
    out["deltas_tried"] = tried
    return out


def refine(scene_path: str, object_id: str, cell: str, target: Dict[str, Any],
           measured_joints: Sequence[float], measured_gripper_deg: float,
           live_pos: Sequence[float], live_quat: Sequence[float],
           commanded: Sequence[float]) -> Dict[str, Any]:
    """From the MEASURED hand and the LIVE part: the finger clearance now, the
    error against the target, whether it is within `TOLERANCE_MM`, and the
    corrected COMMANDED pose to seed next (the commanded pose shifted by the
    error, which absorbs the arm's tracking offset).  Also `plan_way_out` on the
    measured state, with the measured-minus-commanded offset the crane would use."""
    scene, planner, plan, _obs = build_plan(scene_path, object_id, cell, live_pos, live_quat)
    gm = float(measured_gripper_deg)
    now = pad_clearances_mm(measured_joints, gm, plan.obj)
    want_mm = float(target["target_finger_mm"])
    err_mm = now["finger"] - want_mm
    ok = abs(err_mm) <= TOLERANCE_MM
    nxt, _fi = _shift_to(planner, plan, list(commanded), gm, plan.obj,
                         (_finger_m(commanded, gm, plan.obj) - err_mm / 1000.0))
    off = np.asarray(measured_joints, dtype=float) - np.asarray(commanded, dtype=float)
    verdict = judge(planner, scene, plan, list(commanded), gm, plan.obj, offset=off)
    return {"clearance_mm": now, "error_mm": round(err_mm, 4), "within_tolerance": ok,
            "next_commanded": [round(v, 4) for v in nxt],
            "way_out": verdict["way_out"], "refused": verdict["refused"],
            "reports": verdict["reports"]}


def _finger_m(joints, gm, box) -> float:
    G, _P, _S, _C, _H = _imports()
    return float(G.obb_separation(G.hand_frames(list(joints), gm).finger, box))
