"""Workspace-region look analysis (#213, owner decision 2026-11-30, Option 4) -- HARNESS ONLY.

The committed planner and decision (3f07de4) are used unchanged.  The only addition is the
PARTITION: a swept point is inside the workspace (ws/workspace.py: the table footprint from the scene,
above the table surface, below a stated height) or outside it.  Inside: the look must see it, or it is
exempt by the robot-shadow rule (bound a, bound b).  Outside: counted, model check only.

Variant A: the committed look plan (neck poses chosen on ALL swept points), decision on the inside points.
Variant B: the planner is also pointed at the inside points only (plan_look on the inside subset).

usage: wsloop.py JOINT OFFSET LABEL OUTDIR --variant A|B [--goal rest] [--no-fly]
"""
import json, sys, time, collections
import numpy as np
sys.path.insert(0, '<scratch>/lookcov')
sys.path.insert(0, '<scratch>/lookcov/ws')
from lookworld import *
import lookworld as W
import physics_goal as PG
PF, PR_ = PG.PF, PG.PR
import workspace as WSP
from host_ik_arm import HostIKArm
from reachy_ai.motion import rig_routes as R
from reachy_ai.motion.kinematics import CartesianPlanner
from reachy_ai.tasks import recovery_defaults as D
from reachy_ai.tasks.recovery import board_bound as BB, check as CK, look as L, plan as PL
from reachy_ai.tasks.recovery import visibility as V
sys.path.insert(0, '<repo>')
from tools.recovery_scenarios.runner import kind_group
import placement, scene_io

joint, off, label, outdir = sys.argv[1], float(sys.argv[2]), sys.argv[3], sys.argv[4]
VARIANT = sys.argv[sys.argv.index('--variant') + 1] if '--variant' in sys.argv else 'A'
GOAL = sys.argv[sys.argv.index('--goal') + 1] if '--goal' in sys.argv else 'rest'
NOFLY = '--no-fly' in sys.argv
KEEP = float(sys.argv[sys.argv.index('--keepout') + 1]) if '--keepout' in sys.argv else None
HEIGHT = float(sys.argv[sys.argv.index('--height') + 1]) if '--height' in sys.argv else None
TAG = ('' if KEEP is None else '_k%02d' % int(round(KEEP * 100))) + ('' if HEIGHT is None else '_h%03d' % int(round(HEIGHT * 100)))
T0 = time.time()
def log(*a): print('[%s %s %5.0fs]' % (label, VARIANT, time.time() - T0), *a, flush=True)

PARTS = set(free)
def hclass(name):
    if name.startswith(('r_', 'l_', 'head', 'torso', 'pedestal')): return 'robot'
    if name in PARTS: return 'part'
    return 'board'

SCENE_PATH = W.SCENE
WS_MAIN = WSP.derive(SCENE_PATH, height=HEIGHT, keepout_m=KEEP)
HEIGHTS = [0.15, 0.20, 0.25, round(WS_MAIN['height'], 3), 0.35, 0.40, 0.50]
SCENE_DOC = scene_io.load_scene(SCENE_PATH)
CELLS = placement.cells_from_scene(SCENE_DOC)

def board_read():
    live = objects()
    cells = {}
    for name, c in CELLS.items():
        occ = next((o for o, p in live.items()
                    if abs(p[0] - c.x) <= c.half_extent and abs(p[1] - c.y) <= c.half_extent and p[2] > c.top_z - 0.01), None)
        cells[name] = dict(x=c.x, y=c.y, half_extent=c.half_extent, top_z=c.top_z, occupant=occ)
    return BB.board_read_from_cells(cells, read_id='offline-truth', live=True, sim_step=PR_.core.step, motion_epoch=0, taken_at=0.0)

def grade_all_poses(lp):
    """Truth grade (server's line-of-sight grade incl. the hiding body) of every point framed at each pose.
    Returns per-point arrays over lp.points: seen (any pose), hider set (robot/part/board), graded (framed anywhere)."""
    n = len(lp.points)
    seen = np.zeros(n, bool)
    hid = [set() for _ in range(n)]
    graded = np.zeros(n, bool)
    body = [None] * n
    for k, pose in enumerate(lp.poses):
        idx = np.array(pose.framed, int)
        if len(idx) == 0: continue
        pts = lp.points.xyz[idx]
        set_neck(pose.pitch_deg, pose.yaw_deg)
        gl, gr = grade_vec(render_eye('left_camera'), pts), grade_vec(render_eye('right_camera'), pts)
        for j, i in enumerate(idx):
            graded[i] = True
            if gl['seen'][j] and gr['seen'][j]: seen[i] = True
            for g in (gl, gr):
                if g['inframe'][j] and not g['seen'][j] and g['occ'][j] >= 0:
                    b = BODY[int(g['occ'][j])]
                    hid[i].add(hclass(b)); body[i] = body[i] or b
    return dict(seen=seen, hid=hid, graded=graded, body=body)

def decide(lp, G, ws, denom='inside', base_n=None):
    """The committed decision on the points inside ``ws``; points outside are counted only."""
    xyz = lp.points.xyz
    ins = WSP.inside(xyz, ws)
    idx_in = np.nonzero(ins)[0]
    remap = {int(i): j for j, i in enumerate(idx_in)}
    graded_recs = [[]]
    for i in idx_in:
        i = int(i)
        if not G['graded'][i]:
            continue
        hs = G['hid'][i]
        h = None
        if hs:
            h = 'part' if 'part' in hs else ('board' if 'board' in hs else 'robot')
        graded_recs[0].append(dict(name=L.point_name(remap[i]), seen=bool(G['seen'][i]), hider=h, hider_body=G['body'][i]))
    unframeable_in = sum(1 for i in lp.unframeable if ins[i])
    n_in = len(idx_in)
    # bound a is applied here (denominator choice); the committed function is called with a bound that never refuses
    dec = L.look_decision_from_summary(n_in, 1, unframeable_in, 0, graded_recs, robot_shadow_max_fraction=1.0)
    out = dict(n_all=len(xyz), n_inside=n_in, share_inside=round(n_in / max(len(xyz), 1), 4),
               seen_inside=len(idx_in) - len(dec.unseen) if n_in else 0,
               exempt=len(dec.exempt), env=len(dec.blocked_by_environment), oof=len(dec.out_of_frame) + (unframeable_in if unframeable_in else 0),
               poses=len(lp.poses))
    base = base_n if base_n is not None else (n_in if denom == 'inside' else len(xyz))
    frac = out['exempt'] / float(max(base, 1))
    out['shadow_fraction'] = round(frac, 5)
    if n_in == 0:
        out.update(action='proceed', refused_by='', note='no swept point inside the workspace')
    elif dec.refused_by == 'coverage' or dec.action == L.REFUSE and (dec.blocked_by_environment or dec.out_of_frame or unframeable_in):
        out.update(action='refuse', refused_by='coverage')
    elif frac > D.LOOK_ROBOT_SHADOW_MAX_FRACTION:
        out.update(action='refuse', refused_by='bound_a')
    else:
        out.update(action='proceed', refused_by='')
        if dec.exempt:
            ex_xyz = xyz[[int(i) for i in idx_in[list(dec.exempt)]]]
            bb = BB.check_board_bound(ex_xyz, board_read(), motion_epoch_now=0, now=0.0)
            out['bound_b'] = dict(ok=bb.ok, cells=list(bb.cells_needed), verdicts=bb.cell_verdicts, on_board=bb.on_board, off_board=bb.off_board)
            if not bb.ok: out.update(action='refuse', refused_by='bound_b')
    if dec.exempt:
        ex = idx_in[list(dec.exempt)]
        z = xyz[ex][:, 2] - ws['z0']
        out['exempt_height_above_surface_m'] = [round(float(z.min()), 3), round(float(np.median(z)), 3), round(float(z.max()), 3)]
    return out

def sub_plan(lp, vis, ws):
    """Variant B: plan the look on the inside points only."""
    ins = WSP.inside(lp.points.xyz, ws)
    if not ins.any(): return None
    sp = L.SweptPoints(lp.points.xyz[ins], 0, lp.points.samples, lp.points.step_deg)
    return L.plan_look(sp, visibility=vis)

rec = dict(label=label, start='%s %+d' % (joint, off), goal=GOAL, variant=VARIANT, workspace=WS_MAIN, attempts=[])
PR_.to_start(joint, off)
tried = set(); t_plan = 0.0; t_fly = 0.0
MAXP = 3
for k in range(MAXP):
    present = PR_.measured(); live = PR_.objects()
    quats = {o: [float(x) for x in d.qpos[free[o] + 3:free[o] + 7]] for o in live}
    scene_live = CK.live_scene(PR_.scene, live, quats)
    planner = CartesianPlanner(HostIKArm(), scene=CK.live_scene(PR_.scene, live))
    t = time.time()
    rp = PL.plan_recovery(present, scene=PR_.scene, trigger_code='RecoveryNeeded', trigger_text='offline',
                          planner=planner, backend='mujoco-remote', identity=PR_.IDENT, env={},
                          live_poses=live, live_quats=quats, needed_posture=GOAL)
    dt = time.time() - t; t_plan += dt
    PL.assert_normal_set(rp.proposal_set)
    vis = V.VisibilityModel.for_start([float(present[n]) for n in R.ARM7], float(present.get('r_gripper', 0.0)), scene_live)
    ws_live = WSP.derive(SCENE_PATH, height=HEIGHT, keepout_m=KEEP)
    props = {p.id: p for p in rp.proposals}
    order = [p.id for p in rp.proposals]
    passed = [c.candidate for c in rp.checks if c.passed]
    extra = [c for c in passed if c.id not in props]
    att = dict(n=k + 1, present={n: round(v, 2) for n, v in present.items()}, plan_seconds=round(dt, 1), candidates=[])
    for cid in order + [c.id for c in extra]:
        cand = props[cid].candidate if cid in props else [c for c in extra if c.id == cid][0]
        lp_a = props[cid].look if cid in props else L.plan_look(L.swept_points(cand), visibility=vis)
        G_a = grade_all_poses(lp_a)
        e = dict(id=cid, rank=(props[cid].rank if cid in props else None), kind=kind_group(cand.strategy),
                 refused_at_look_plan=cid not in props, A={}, B={}, sens={})
        for denom in ('inside', 'all'):
            e['A'][denom] = decide(lp_a, G_a, ws_live, denom)
        lp_b = sub_plan(lp_a, vis, ws_live)
        FULL = dict(ws_live, x0=-9, x1=9, y0=-9, y1=9, z0=-9, z1=9)
        if lp_b is not None and not lp_b.refused:
            G_b = grade_all_poses(lp_b)
            e['B']['inside'] = decide(lp_b, G_b, FULL, 'inside')
            e['B']['all'] = decide(lp_b, G_b, FULL, 'all', base_n=len(lp_a.points))
            for d_ in ('inside', 'all'):
                e['B'][d_]['n_all'] = len(lp_a.points); e['B'][d_]['share_inside'] = round(len(lp_b.points) / max(len(lp_a.points), 1), 4)
        elif lp_b is None:
            e['B'] = {d_: dict(action='proceed', refused_by='', n_inside=0, share_inside=0.0, note='no swept point inside the workspace') for d_ in ('inside', 'all')}
        else:
            e['B'] = {d_: dict(action='refuse', refused_by='coverage', note='workspace points not framed by 4 poses: ' + lp_b.refusal_reason) for d_ in ('inside', 'all')}
        # sensitivity (variant A and B decisions, table/grid footprint and heights), first plan only
        if k == 0:
            for fp in ('table', 'grid'):
                for H in HEIGHTS:
                    ws = WSP.derive(SCENE_PATH, height=H, footprint=fp, keepout_m=KEEP)
                    a_in = decide(lp_a, G_a, ws, 'inside'); a_all = decide(lp_a, G_a, ws, 'all')
                    e['sens']['A|%s|%.3f' % (fp, H)] = dict(inside=[a_in['action'], a_in['refused_by'], a_in['share_inside'], a_in['shadow_fraction']],
                                                              all=[a_all['action'], a_all['refused_by'], a_all['share_inside'], a_all['shadow_fraction']])
                    if fp == 'table' and H in (0.20, 0.25, HEIGHTS[3], 0.35):
                        lpb = sub_plan(lp_a, vis, ws)
                        if lpb is None:
                            e['sens']['B|%s|%.3f' % (fp, H)] = dict(inside=['proceed', '', 0.0, 0.0], all=['proceed', '', 0.0, 0.0]); continue
                        if lpb.refused:
                            e['sens']['B|%s|%.3f' % (fp, H)] = dict(inside=['refuse', 'coverage', 0, 0], all=['refuse', 'coverage', 0, 0]); continue
                        Gb = grade_all_poses(lpb)
                        b_in = decide(lpb, Gb, FULL, 'inside')
                        b_all = decide(lpb, Gb, FULL, 'all', base_n=len(lp_a.points))
                        e['sens']['B|%s|%.3f' % (fp, H)] = dict(inside=[b_in['action'], b_in['refused_by'], round(len(lpb.points) / max(len(lp_a.points), 1), 4), b_in['shadow_fraction']],
                                                                  all=[b_all['action'], b_all['refused_by'], round(len(lpb.points) / max(len(lp_a.points), 1), 4), b_all['shadow_fraction']])
        att['candidates'].append(e)
    rec['attempts'].append(att)
    use = VARIANT
    proceeding = [e for e in att['candidates'] if e[use]['inside']['action'] == 'proceed' and e['kind'] not in tried
                  and not (use == 'A' and e['refused_at_look_plan'] and False)]
    # a candidate refused at the committed look plan cannot be taken by variant A (its look cannot frame); B plans on the inside points
    if use == 'A':
        proceeding = [e for e in proceeding if not e['refused_at_look_plan']]
    taken = proceeding[0] if proceeding else None
    att['runner_takes'] = taken['id'] if taken else None
    log('attempt %d planned %.0fs; %d candidates; proceed(A,inside)=%d proceed(B,inside)=%d; runner takes %s' % (
        k + 1, dt, len(att['candidates']), sum(e['A']['inside']['action'] == 'proceed' for e in att['candidates']),
        sum(e['B']['inside']['action'] == 'proceed' for e in att['candidates']), att['runner_takes']))
    if taken is None or NOFLY:
        break
    prop = props.get(taken['id'])
    if prop is None:
        att['note'] = 'taken candidate has no proposal object (refused at the committed look plan)'; break
    tried.add(taken['kind'])
    s0 = PR_.core.step; w0 = time.time()
    att['flight'] = PF.fly_one(prop, present)
    att['flight']['sim_s'] = round((PR_.core.step - s0) * DT, 2)
    t_fly += att['flight']['sim_s']
    f = att['flight']
    if f['arrived'] and prop.candidate.arrival_posture == 'rest':
        PR_.win.reset(); PR_.run(1.0); rec['recovered_by'] = prop.id; break
    if f['arrived'] and prop.candidate.arrival_posture == 'present':
        if 'LOWER_TO_REST' in prop.then:
            l = PG.fly_lower_to_rest(); att['lower_to_rest'] = {x: l[x] for x in ('flown', 'error', 'final_posture', 'disallowed', 'sim_s')}
            t_fly += l['sim_s']
            if l['final_posture'] == 'rest' and not l['disallowed'] and l['error'] is None:
                rec['recovered_by'] = prop.id + ' + LOWER_TO_REST'; break
        else:
            rec['recovered_by'] = prop.id; break
    log('  flew', prop.id, 'ARRIVED' if f['arrived'] else 'STOP %s: %s' % (f['stop_reason'], str(f['detail'])[:100]))
fin = PR_.measured()
rec['final_posture'] = R.posture_of(fin)
rec['stuck'] = rec['final_posture'] not in ('rest', 'present')
rec['plans'] = len(rec['attempts']); rec['plan_seconds_total'] = round(t_plan, 1); rec['flight_sim_seconds_total'] = round(t_fly, 1)
rec.setdefault('recovered_by', None)
import os
os.makedirs(outdir, exist_ok=True)
json.dump(rec, open('%s/%s_%s%s.json' % (outdir, label, VARIANT, TAG), 'w'), indent=1, default=str)
log('written; final', rec['final_posture'], 'recovered_by', rec['recovered_by'])
