"""Offline plan -> LOOK -> fly loop (#213, owner decision 2026-11-30).

Per start: settle physically (stage A), plan (the new line-of-sight look planner), then for
EVERY passing proposal simulate the look exactly as the panel service does (neck to each
planned pose, grade the framed points with the server's line-of-sight grade incl. the hiding
body, decide with the robot-shadow exemption, bound b from a board read built from the live
object poses), report, then fly the first proposal of an untried kind whose look proceeds
(stage A flight + LOWER_TO_REST follow-on), re-plan after a stop (at most 3 proposals).

usage: lookloop.py JOINT OFFSET LABEL OUTDIR [--goal rest|present] [--no-fly] [--framing]
"""
import json, sys, time
import numpy as np
from lookworld import *
import lookworld as W
import physics_goal as PG
PF, PR_ = PG.PF, PG.PR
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
GOAL = sys.argv[sys.argv.index('--goal') + 1] if '--goal' in sys.argv else 'rest'
NOFLY = '--no-fly' in sys.argv
if '--bound' in sys.argv:        # WHAT-IF ONLY (the product constant is not changed): a looser bound a
    D.LOOK_ROBOT_SHADOW_MAX_FRACTION = float(sys.argv[sys.argv.index('--bound') + 1])
FRAMING = '--framing' in sys.argv
T0 = time.time()
def log(*a): print('[%s %5.0fs]' % (label, time.time() - T0), *a, flush=True)

PARTS = set(free)
def hclass(name):
    if name.startswith(('r_', 'l_', 'head', 'torso', 'pedestal')): return 'robot'
    if name in PARTS: return 'part'
    return 'board'

SCENE_DOC = scene_io.load_scene(W.SCENE)
CELLS = placement.cells_from_scene(SCENE_DOC)

def board_read(epoch=0, now=0.0):
    live = objects()
    cells = {}
    for name, c in CELLS.items():
        occ = next((o for o, p in live.items()
                    if abs(p[0] - c.x) <= c.half_extent and abs(p[1] - c.y) <= c.half_extent and p[2] > c.top_z - 0.01), None)
        cells[name] = dict(x=c.x, y=c.y, half_extent=c.half_extent, top_z=c.top_z, occupant=occ)
    return BB.board_read_from_cells(cells, read_id='offline-truth', live=True, sim_step=PR_.core.step,
                                    motion_epoch=epoch, taken_at=now)

def grade_pose(lp, k, pitch_off=0.0):
    pose = lp.poses[k]
    idx = list(pose.framed)
    pts = lp.points.xyz[idx]
    set_neck(pose.pitch_deg + pitch_off, pose.yaw_deg)
    eL, eR = render_eye('left_camera'), render_eye('right_camera')
    gl, gr = grade_vec(eL, pts), grade_vec(eR, pts)
    recs = []
    for j, i in enumerate(idx):
        hl = hclass(BODY[int(gl['occ'][j])]) if (gl['inframe'][j] and not gl['seen'][j] and gl['occ'][j] >= 0) else None
        hr = hclass(BODY[int(gr['occ'][j])]) if (gr['inframe'][j] and not gr['seen'][j] and gr['occ'][j] >= 0) else None
        body = BODY[int(gl['occ'][j])] if hl else (BODY[int(gr['occ'][j])] if hr else None)
        recs.append(dict(name=L.point_name(i), seen=bool(gl['seen'][j] and gr['seen'][j]),
                         hider=L.hider_of(hl, hr), hider_body=body))
    return recs

def simulate_look(prop, pitch_off=0.0):
    lp = prop.look
    total = lp.total
    graded = []; decision = None
    for k in range(len(lp.poses)):
        graded.append(grade_pose(lp, k, pitch_off))
        decision = L.look_decision_from_summary(total, len(lp.poses), len(lp.unframeable), len(lp.unplanned), graded,
                                                robot_shadow_max_fraction=D.LOOK_ROBOT_SHADOW_MAX_FRACTION)
        if decision.action != L.NEXT_POSE: break
    if decision is None:
        decision = L.look_decision_from_summary(total, 0, len(lp.unframeable), len(lp.unplanned), [],
                                                robot_shadow_max_fraction=D.LOOK_ROBOT_SHADOW_MAX_FRACTION)
    out = dict(poses=len(graded), total=total, seen=decision.seen, coverage=round(decision.coverage_fraction, 4),
               action=decision.action, refused_by=decision.refused_by, exempt=len(decision.exempt),
               fraction=round(decision.shadow_fraction, 5), blocked_by_environment=len(decision.blocked_by_environment),
               out_of_frame=len(decision.out_of_frame), reason=decision.reason,
               predicted_seen_fraction=round(lp.predicted_seen_fraction, 4), cover=lp.cover,
               excluded_in_start_volume=int(lp.points.excluded_in_start_volume))
    if decision.exempt:
        ex_idx = list(decision.exempt)
        xyz = lp.points.xyz[ex_idx]
        last = {r['name']: r for recs in graded for r in recs}
        bodies = {}
        for i in ex_idx:
            b = (last.get(L.point_name(i)) or {}).get('hider_body')
            if b: bodies[b] = bodies.get(b, 0) + 1
        out['exempt_bodies'] = bodies
        out['exempt_bbox'] = dict(min=np.round(xyz.min(axis=0), 3).tolist(), max=np.round(xyz.max(axis=0), 3).tolist())
        if not decision.blocked_by_environment and not decision.out_of_frame:
            rd = board_read()
            bound = BB.check_board_bound(xyz, rd, motion_epoch_now=0, now=0.0)
            out['bound_b'] = bound.to_dict()
            out['bound_b_evaluated_although_refused_by'] = decision.refused_by if decision.action != L.PROCEED else ''
            if decision.action == L.PROCEED and not bound.ok:
                out['action'] = 'refuse'; out['refused_by'] = 'bound_b'; out['reason'] = bound.reason
    return out

def summarise_props(rp):
    return [dict(id=p.id, rank=p.rank, kind=p.kind, arrival=p.candidate.arrival_posture, then=list(p.then)) for p in rp.proposals]

rec = dict(label=label, start='%s %+d' % (joint, off), goal=GOAL, framing_planner=FRAMING, attempts=[])
PR_.to_start(joint, off)
tried = set(); t_plan = 0.0; t_fly = 0.0; path = []
MAXP = 3
for k in range(MAXP):
    present = PR_.measured(); live = PR_.objects()
    quats = {o: [float(x) for x in d.qpos[free[o] + 3:free[o] + 7]] for o in live}
    planner = CartesianPlanner(HostIKArm(), scene=CK.live_scene(PR_.scene, live))
    t = time.time()
    rp = PL.plan_recovery(present, scene=PR_.scene, trigger_code='RecoveryNeeded', trigger_text='offline',
                          planner=planner, backend='mujoco-remote', identity=PR_.IDENT, env={},
                          live_poses=live, live_quats=quats, needed_posture=GOAL, line_of_sight=not FRAMING)
    dt = time.time() - t; t_plan += dt
    PL.assert_normal_set(rp.proposal_set)
    att = dict(n=k + 1, present={n: round(v, 2) for n, v in present.items()}, posture_before=R.posture_of(present),
               plan_seconds=round(dt, 1), refused=[r['candidate'] for r in rp.proposal_set['refused']],
               refused_detail={r['candidate']: ((r.get('reason') or '') or '; '.join('%s: %s' % (f['rule'], str(f['detail'])[:90]) for f in r['failing_checks'][:1])) for r in rp.proposal_set['refused']},
               refusal=rp.proposal_set['refusal'], proposals=[])
    log('attempt %d planned in %.0fs: %d proposals' % (k + 1, dt, len(rp.proposals)))
    for p in rp.proposals:
        tl = time.time()
        a = simulate_look(p)
        a2 = simulate_look(p, pitch_off=1.3) if a['action'] in ('proceed',) or a['exempt'] else None
        e = dict(id=p.id, rank=p.rank, kind=kind_group(p.candidate.strategy), look=a, look_pitch_plus_1p3=a2,
                 look_seconds=round(time.time() - tl, 1))
        att['proposals'].append(e)
    rec['attempts'].append(att)
    proceeding = [e for e in att['proposals'] if e['look']['action'] == 'proceed' and e['kind'] not in tried]
    taken = proceeding[0] if proceeding else None
    att['runner_takes'] = taken['id'] if taken else None
    log('  looks proceed:', [e['id'] for e in att['proposals'] if e['look']['action'] == 'proceed'], '| runner takes', att['runner_takes'])
    if taken is None or NOFLY:
        break
    prop = [p for p in rp.proposals if p.id == taken['id']][0]
    tried.add(taken['kind'])
    s0 = PR_.core.step; w0 = time.time()
    att['flight'] = PF.fly_one(prop, present)
    att['flight']['sim_s'] = round((PR_.core.step - s0) * DT, 2); att['flight']['wall_s'] = round(time.time() - w0, 1)
    t_fly += att['flight']['sim_s']
    f = att['flight']
    path.append(prop.id)
    if f['arrived'] and prop.candidate.arrival_posture == 'rest':
        PR_.win.reset(); PR_.run(1.0)
        rec['recovered_by'] = prop.id; break
    if f['arrived'] and prop.candidate.arrival_posture == 'present':
        if 'LOWER_TO_REST' in prop.then:
            l = PG.fly_lower_to_rest(); att['lower_to_rest'] = {x: l[x] for x in ('flown', 'error', 'final_posture', 'disallowed', 'sim_s')}
            t_fly += l['sim_s']
            if l['final_posture'] == 'rest' and not l['disallowed'] and l['error'] is None:
                rec['recovered_by'] = prop.id + ' + LOWER_TO_REST'; break
        else:
            rec['recovered_by'] = prop.id; break
    log('  flew', prop.id, 'ARRIVED' if f['arrived'] else 'STOP %s' % f['stop_reason'])
fin = PR_.measured()
rec['final_posture'] = R.posture_of(fin)
rec['stuck'] = rec['final_posture'] not in ('rest', 'present')
rec['plans'] = len(rec['attempts']); rec['plan_seconds_total'] = round(t_plan, 1); rec['flight_sim_seconds_total'] = round(t_fly, 1)
rec.setdefault('recovered_by', None)
import os
os.makedirs(outdir, exist_ok=True)
json.dump(rec, open('%s/%s.json' % (outdir, label), 'w'), indent=1, default=str)
log('written; final posture', rec['final_posture'], 'recovered_by', rec['recovered_by'])
