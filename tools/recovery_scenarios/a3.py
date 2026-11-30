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

THE LIVE SETUP (#213 follow-up, 2026-11-30).  The simulator's arm tracks its
commands with an offset of a few mm, so the commanded construction is not the
measured one.  The first live A3 runs (2026-11-30) went straight to the
construction: the measured finger started 1.2 mm INSIDE the cube, every refinement
pushed it, and the palm ended 1.2-1.3 mm inside it.  Two live probes of a
compensated descent beside the cube still pushed it (the offset changed by up to
3.7 mm between steps, more than the jaw's slack).  So the part is NOT THERE while
the hand moves: the runner places it once to learn its cell pose, STOWS it, brings
the hand to the construction against that pose, and places it on its cell again
beside the measured hand.  The hand is brought there as follows, the construction
being the MEASURED pose wanted:

  1. the hand comes down the crane's own ladder only while the pads stay
     `ABOVE_TOP_MM` above the part's top (`approach_rungs`; live, the open-loop
     ladder already touched the cube one rung above the grasp), then to a
     STANDOFF straight above the construction with the pads `ABOVE_TOP_MM` above
     the top, and is set to the release angle there;
  2. at each step the measured joints give the offset (measured - commanded),
     and the next command is the WANTED measured pose minus that offset: down
     by `DESCENT_FRACTIONS` of the standoff height, the finger held
     `DESCENT_SIDE_MARGIN_MM` wider than its target on the way, then at most
     `MAX_FINE_STEPS` fine steps that close `APPROACH_GAIN` of a remaining gap
     TOWARD the part and all of an error AWAY from it, for the finger pad (along
     the closing axis) and the palm (along the approach axis; its target is the
     palm clearance the construction itself has, `palm_target_mm`);
  3. any step that measures a pad or the palm below 0 (in the part, the rule's
     measure) or the part moved more than `CraneLimits.object_moved_m` ABORTS
     the setup: nothing is pushed further.

`verify` then states the setup in the record BEFORE any recovery is planned: the
finger pad inside the allowance and not touching, thumb pad and palm not in the
part, no arm/part contact in the simulator (the contact monitor, sim truth), the
part where it was placed, and `plan_way_out` refused at the measured state.  A
run whose setup is not verified plans nothing and is counted neither recovered
nor stuck.
"""

import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

DELTA_RANGE_MM = (0.05, 0.45)
DELTA_STEP_MM = 0.05
#: How close the measured finger clearance must come to the target, mm.
TOLERANCE_MM = 0.04
#: How far above the part's top the pads' lowest corner stays on the ladder and
#: at the standoff, mm (a TOOL choice: the pads reach about 32 mm below the top
#: at the construction, and live the open-loop ladder touched the cube one rung
#: above the grasp rung, 2026-11-30).
ABOVE_TOP_MM = 10.0
#: The descent from the standoff, as fractions of its height still to go after
#: each step (smaller steps near the part, where the offset change matters).
DESCENT_FRACTIONS = (0.7, 0.45, 0.25, 0.12, 0.05, 0.0)
#: How much wider than its target the finger pad is held on the way down, mm;
#: the fine steps close it.  A TOOL choice: under the jaw's slack (about 3.5 mm
#: between the two pads at the release angle).
DESCENT_SIDE_MARGIN_MM = 1.0
#: Fine steps after the descent, at most.
MAX_FINE_STEPS = 6
#: Share of a remaining gap TOWARD the part a fine step closes (an error AWAY
#: from it is closed in full): the hand approaches from outside and never
#: overshoots into the part.
APPROACH_GAIN = 0.7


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
    """The thumb pad, finger pad and palm OBB clearances to ``box``, mm (the
    rule's measure: negative is inside the part)."""
    G, _p, _s, _c, _h = _imports()
    h = G.hand_frames(list(joints), gripper_deg)
    return {"thumb": round(1000.0 * float(G.obb_separation(h.thumb, box)), 4),
            "finger": round(1000.0 * float(G.obb_separation(h.finger, box)), 4),
            "palm": round(1000.0 * float(G.obb_separation(h.palm, box)), 4)}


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


# -- the live setup (#213 follow-up) ---------------------------------------------------

def _shift_along(planner, plan, q: Sequence[float], d) -> Optional[List[float]]:
    """``q`` with the hand moved by ``d`` (world, metres), through the crane's IK."""
    _G, _P, _S, C, _H = _imports()
    got, _moved = C._shifted(planner, plan, list(q), np.asarray(d, dtype=float))
    return None if got is None else [float(v) for v in got]


def _seek(planner, plan, q: Sequence[float], axis, measure, want_m: float,
          tries: int = 8) -> List[float]:
    """Move the hand along ``axis`` (either sense) until ``measure(q)`` is
    ``want_m``; the closest pose found."""
    axis = np.asarray(axis, dtype=float)
    cur, val = list(q), measure(q)
    for _ in range(tries):
        err = val - want_m
        if abs(err) < 5e-6:
            break
        best = None
        for sign in (1.0, -1.0):
            got = _shift_along(planner, plan, cur, sign * err * axis)
            if got is None:
                continue
            v = measure(got)
            if best is None or abs(v - want_m) < abs(best[1] - want_m):
                best = (got, v)
        if best is None or abs(best[1] - want_m) >= abs(val - want_m):
            break
        cur, val = best
    return cur


def _pads_above_top_mm(q: Sequence[float], gm: float, box) -> float:
    """How far the pads' lowest corner is above ``box``'s top, mm (negative:
    below it, beside the part)."""
    G, _P, _S, _C, _H = _imports()
    h = G.hand_frames(list(q), gm)
    return 1000.0 * (min(h.thumb.lowest_z, h.finger.lowest_z) - box.highest_z)


def approach_rungs(con: Dict[str, Any], box, gripper_deg: float = -65.0) -> List[List[float]]:
    """The crane's ladder from the top down, as far as the pads stay
    `ABOVE_TOP_MM` above the part's top (in the model, at ``gripper_deg``)."""
    out = []
    for q in reversed(con["ladder"]):
        if _pads_above_top_mm(q, gripper_deg, box) < ABOVE_TOP_MM:
            break
        out.append([float(v) for v in q])
    return out


def setup_context(scene_path: str, object_id: str, cell: str, con: Dict[str, Any],
                  live_pos: Sequence[float], live_quat: Sequence[float]) -> Dict[str, Any]:
    """What the live setup aims at, from the construction ``con`` and the part
    where it was placed: the wanted MEASURED pose and its finger and palm
    clearances, the approach and closing axes, the standoff (straight above the
    wanted pose, the pads `ABOVE_TOP_MM` above the part's top) and its height,
    and the ladder rungs flown before it."""
    G, _P, _S, C, _H = _imports()
    built = build_plan(scene_path, object_id, cell, live_pos, live_quat)
    _scene, planner, plan, _obs = built
    q_t, gm = [float(v) for v in con["joints"]], float(con["gripper_deg"])
    h = G.hand_frames(q_t, gm)
    approach = np.asarray(h.approach, dtype=float)
    closing = np.asarray(G.pad_clearance(h, plan.obj).face_normal, dtype=float)
    clear = pad_clearances_mm(q_t, gm, plan.obj)
    up = np.array([0.0, 0.0, 1.0])

    def finger(q):
        return 1000.0 * float(G.obb_separation(G.hand_frames(q, gm).finger, plan.obj))
    # The descent column: the construction with the finger DESCENT_SIDE_MARGIN_MM
    # wider, set ONCE here where the pads are beside the part, then only
    # translated straight up (a sideways seek above the top would chase the
    # vertical distance and slide the finger over the part).
    wide = _seek(planner, plan, q_t, closing / 1000.0, finger,
                 float(con["target_finger_mm"]) + DESCENT_SIDE_MARGIN_MM)
    standoff_m = (ABOVE_TOP_MM - _pads_above_top_mm(wide, gm, plan.obj)) / 1000.0
    standoff = _shift_along(planner, plan, wide, standoff_m * up)
    for _ in range(3):                    # the IK may tilt the hand a little
        if standoff is None:
            break
        short = ABOVE_TOP_MM - min(_pads_above_top_mm(standoff, gm, plan.obj),
                                   _pads_above_top_mm(standoff, -65.0, plan.obj))
        if short <= 0.0:
            break
        standoff_m += short / 1000.0 + 0.0005
        standoff = _shift_along(planner, plan, wide, standoff_m * up)
    return {"built": built, "wanted": q_t, "wide": wide, "gripper_deg": gm,
            "approach": approach, "closing": closing, "up": up,
            "standoff_m": standoff_m, "standoff": standoff,
            "rungs": approach_rungs(con, plan.obj),
            "finger_target_mm": float(con["target_finger_mm"]),
            "palm_target_mm": float(clear["palm"]),
            "allowance_mm": float(con["allowance_mm"]),
            "part_start": [float(v) for v in live_pos],
            "part_quat": [float(v) for v in live_quat]}


def step(ctx: Dict[str, Any], k: int, commanded: Sequence[float],
         measured_joints: Sequence[float], measured_gripper_deg: float,
         live_pos: Sequence[float], live_quat: Sequence[float]) -> Dict[str, Any]:
    """Step ``k`` of the setup, from the MEASURED hand and the LIVE part: what it
    measures, whether to abort, whether the setup is done, and the next command.

    Steps ``0 .. len(DESCENT_FRACTIONS) - 1`` descend; the fine steps follow.
    The next command is the wanted measured pose minus the measured offset."""
    G, _P, _S, C, _H = _imports()
    _scene, planner, plan, _obs = ctx["built"]
    plan_live = _live_plan(ctx, live_pos, live_quat)
    box = plan_live.obj
    gm = float(measured_gripper_deg)
    q_m = [float(v) for v in measured_joints]
    clear = pad_clearances_mm(q_m, gm, box)
    moved_mm = 1000.0 * float(np.linalg.norm(np.asarray(live_pos, dtype=float)
                                             - np.asarray(ctx["part_start"])))
    out: Dict[str, Any] = {"k": k, "clearance_mm": clear,
                           "part_moved_mm": round(moved_mm, 4), "abort": None,
                           "done": False, "next_commanded": None}
    if moved_mm > 1000.0 * C.CraneLimits().object_moved_m:
        out["abort"] = ("the part moved %.3f mm from where it was placed (limit "
                        "%.3f mm)" % (moved_mm, 1000.0 * C.CraneLimits().object_moved_m))
        return out
    inside = {n: v for n, v in clear.items() if v < 0.0}
    if inside:
        out["abort"] = ("%s inside the part (%s mm): the setup stops rather than "
                        "push it" % (", ".join(sorted(inside)),
                                     ", ".join("%.3f" % v for _n, v in sorted(inside.items()))))
        return out
    offset = np.asarray(q_m) - np.asarray(commanded, dtype=float)
    n_desc = len(DESCENT_FRACTIONS)
    if k < n_desc:
        h = DESCENT_FRACTIONS[k] * ctx["standoff_m"]
        wanted = (list(ctx["wide"]) if h <= 0.0 else
                  _shift_along(planner, plan, ctx["wide"], h * ctx["up"]))
        out["phase"] = "descend to %.1f mm above, finger %.2f mm wide" % (
            1000.0 * h, DESCENT_SIDE_MARGIN_MM)
    else:
        f_err = clear["finger"] - ctx["finger_target_mm"]
        p_err = clear["palm"] - ctx["palm_target_mm"]
        if abs(f_err) <= TOLERANCE_MM and abs(p_err) <= TOLERANCE_MM * 5:
            out["done"] = True
            out["phase"] = "within tolerance"
            return out
        if k >= n_desc + MAX_FINE_STEPS:
            out["phase"] = "fine steps used up"
            return out
        f_want = clear["finger"] - (APPROACH_GAIN * f_err if f_err > 0 else f_err)
        p_want = clear["palm"] - (APPROACH_GAIN * p_err if p_err > 0 else p_err)

        def finger(q):
            return 1000.0 * float(G.obb_separation(G.hand_frames(q, gm).finger, box))

        def palm(q):
            return 1000.0 * float(G.obb_separation(G.hand_frames(q, gm).palm, box))
        wanted = _seek(planner, plan_live, q_m, ctx["closing"] / 1000.0, finger, f_want)
        wanted = _seek(planner, plan_live, wanted, ctx["approach"] / 1000.0, palm, p_want)
        out["phase"] = "fine: finger %+.3f mm, palm %+.3f mm" % (f_err, p_err)
    if wanted is None:
        out["abort"] = "the IK found no pose for the next step"
        return out
    out["next_commanded"] = [round(float(v), 4)
                             for v in np.asarray(wanted) - offset]
    out["offset_deg"] = [round(float(v), 4) for v in offset]
    return out


def _live_plan(ctx: Dict[str, Any], live_pos, live_quat):
    """The crane plan's part box at its LIVE pose (the plan itself unchanged)."""
    from dataclasses import replace
    G, _P, _S, C, _H = _imports()
    scene, _planner, plan, _obs = ctx["built"]
    box = G.object_box(scene.get(plan.object_id),
                       center=tuple(float(v) for v in live_pos),
                       quat=tuple(float(v) for v in live_quat))
    return replace(plan, obj=box)


def verify(ctx: Dict[str, Any], commanded: Sequence[float],
           measured_joints: Sequence[float], measured_gripper_deg: float,
           live_pos: Sequence[float], live_quat: Sequence[float],
           window: Optional[Dict[str, Any]], object_id: str,
           aborted: Optional[str] = None) -> Dict[str, Any]:
    """The setup state, stated before any recovery: every condition, its value,
    and ``verified`` only if all hold (see the module doc)."""
    G, _P, _S, C, _H = _imports()
    _scene, planner, plan, _obs = ctx["built"]
    plan_live = _live_plan(ctx, live_pos, live_quat)
    gm = float(measured_gripper_deg)
    clear = pad_clearances_mm(measured_joints, gm, plan_live.obj)
    moved_mm = 1000.0 * float(np.linalg.norm(np.asarray(live_pos, dtype=float)
                                             - np.asarray(ctx["part_start"])))
    off = np.asarray(measured_joints, dtype=float) - np.asarray(commanded, dtype=float)
    way = judge(planner, _scene, plan_live, list(commanded), gm, plan_live.obj, offset=off)
    contacts = None
    if isinstance(window, dict) and window.get("ok") is not False and \
            window.get("monitoring", True) is not False and "pairs" in window:
        contacts = [p for p in window.get("pairs") or []
                    if object_id in (p.get("body1"), p.get("body2"))]
    allow = ctx["allowance_mm"]
    checks = {
        "setup_completed": aborted is None,
        "finger_inside_allowance_not_touching": 0.0 < clear["finger"] < allow,
        "thumb_not_in_part": clear["thumb"] >= 0.0,
        "palm_not_in_part": clear["palm"] >= 0.0,
        "no_arm_part_contact_in_sim": contacts == [],
        "part_not_moved": moved_mm <= 1000.0 * C.CraneLimits().object_moved_m,
        "withdrawal_refused": bool(way["refused"]),
    }
    return {"verified": all(checks.values()), "checks": checks,
            "failed": sorted(k for k, v in checks.items() if not v),
            "aborted": aborted, "clearance_mm": clear,
            "finger_target_mm": round(ctx["finger_target_mm"], 4),
            "palm_target_mm": round(ctx["palm_target_mm"], 4),
            "allowance_mm": allow, "part_moved_mm": round(moved_mm, 4),
            "part_limit_mm": 1000.0 * C.CraneLimits().object_moved_m,
            "sim_contacts_with_part": contacts,
            "sim_contacts_checked": contacts is not None,
            "way_out": way["way_out"], "refused": bool(way["refused"]),
            "reports": way["reports"], "input_source": "sim_truth"}
