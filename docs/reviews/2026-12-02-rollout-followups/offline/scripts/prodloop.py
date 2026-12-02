"""Offline confirmation of the workspace-region look rule with the PRODUCT code (#213, 2026-11-30).

Nothing of the partition lives here: `plan_recovery` returns look plans already split by
`recovery.workspace` (inside points only planned and graded; outside counted), and the decision is the
product's `look.look_decision_from_summary` over the per-pose truth grades, with bound b from
`board_bound.check_board_bound`.  The harness supplies only the stage A physics world, the truth grade
(`grade_vec`: the server's line-of-sight grade incl. the hiding body class) and the flights.

Recovered = a flown proposal ARRIVED and the final posture is REST or PRESENT (the scenario tool's rule).

usage: prodloop.py JOINT OFFSET LABEL OUTDIR [--goal rest] [--no-fly]
"""
import json, sys, time, os
import numpy as np
LC = '<scratch>/off248b'
sys.path.insert(0, LC)
from lookworld import *
import lookworld as W
import physics_goal as PG
PF, PR_ = PG.PF, PG.PR
from host_ik_arm import HostIKArm
from reachy_ai.motion import rig_routes as R
from reachy_ai.motion.kinematics import CartesianPlanner
from reachy_ai.tasks import recovery_defaults as D
from reachy_ai.tasks.recovery import board_bound as BB, check as CK, look as L, plan as PL
sys.path.insert(0, '<repo>')
from tools.recovery_scenarios.runner import kind_group
import placement, scene_io

import rollout as RL, protocol as P
from reachy_ai.tasks.recovery import rollout as RO

def rollout_link(req, timeout_s):
    """#248b: the simulator's read-only rollout, in-process on the offline world: the same
    `native_mujoco.rollout` the server runs, from a copy of the offline sim's state."""
    P.validate_rollout(dict(req, request_id='offline'))
    snap = RL.take_snapshot(PR_.core)
    out = RL.run_request(snap, req)
    out['ok'] = True
    out['queued_s'] = 0.0
    return out

NOROLL = '--no-rollout' in sys.argv
joint, off, label, outdir = sys.argv[1], float(sys.argv[2]), sys.argv[3], sys.argv[4]
GOAL = sys.argv[sys.argv.index('--goal') + 1] if '--goal' in sys.argv else 'rest'
NOFLY = '--no-fly' in sys.argv
T0 = time.time()
def log(*a): print('[%s %5.0fs]' % (label, time.time() - T0), *a, flush=True)

PARTS = set(free)
def hclass(name):
    if name.startswith(('r_', 'l_', 'head', 'torso', 'pedestal')): return 'robot'
    if name in PARTS: return 'part'
    return 'board'

SCENE_DOC = scene_io.load_scene(W.SCENE)
CELLS = placement.cells_from_scene(SCENE_DOC)

def board_read():
    live = objects()
    cells = {}
    for name, c in CELLS.items():
        occ = next((o for o, p in live.items()
                    if abs(p[0] - c.x) <= c.half_extent and abs(p[1] - c.y) <= c.half_extent and p[2] > c.top_z - 0.01), None)
        cells[name] = dict(x=c.x, y=c.y, half_extent=c.half_extent, top_z=c.top_z, occupant=occ)
    return BB.board_read_from_cells(cells, read_id='offline-truth', live=True, sim_step=PR_.core.step, motion_epoch=0, taken_at=0.0)

def grade_per_pose(lp):
    """The panel's graded_per_pose: for each pose, every point framed at it with seen (both eyes) and the hider class."""
    out = []
    for pose in lp.poses:
        idx = np.array(pose.framed, int)
        recs = []
        if len(idx):
            pts = lp.points.xyz[idx]
            set_neck(pose.pitch_deg, pose.yaw_deg)
            gl, gr = grade_vec(render_eye('left_camera'), pts), grade_vec(render_eye('right_camera'), pts)
            for j, i in enumerate(idx):
                cls = []
                for g in (gl, gr):
                    c = None
                    if g['inframe'][j] and not g['seen'][j] and g['occ'][j] >= 0:
                        c = hclass(BODY[int(g['occ'][j])])
                    cls.append(c)
                recs.append(dict(name=L.point_name(int(i)), seen=bool(gl['seen'][j] and gr['seen'][j]),
                                 hider=L.hider_of(cls[0], cls[1])))
        out.append(recs)
    return out

def decide(lp):
    """The product decision for one proposal's look plan (what the panel's `_look` does after the last pose)."""
    wsr = lp.workspace_record()
    graded = grade_per_pose(lp)
    dec = L.look_decision_from_summary(lp.total, len(lp.poses), len(lp.unframeable), len(lp.unplanned), graded,
                                       robot_shadow_max_fraction=D.LOOK_ROBOT_SHADOW_MAX_FRACTION)
    if lp.total == 0 and not lp.poses:
        dec = L.LookDecision(L.PROCEED, 0, 0, (), None, 'there is nothing to see')
    out = dict(inside=lp.total, outside=(wsr or {}).get('outside'), swept_total=(wsr or {}).get('swept_total'),
               poses=len(lp.poses), exempt=len(dec.exempt), shadow_fraction=round(dec.shadow_fraction, 5),
               env=len(dec.blocked_by_environment), oof=len(dec.out_of_frame), action=dec.action, refused_by=dec.refused_by,
               reason=dec.reason, nearest_outside_body=((wsr or {}).get('outside_points') or {}).get('nearest_body'),
               coverage=round(dec.coverage_fraction, 4))
    if dec.action == L.PROCEED and dec.exempt:
        ex_xyz = lp.points.xyz[[int(i) for i in dec.exempt]]
        bb = BB.check_board_bound(ex_xyz, board_read(), motion_epoch_now=0, now=0.0)
        out['bound_b'] = dict(ok=bb.ok, cells=list(bb.cells_needed), on_board=bb.on_board, off_board=bb.off_board)
        if not bb.ok:
            out.update(action='refuse', refused_by='bound_b', reason=bb.reason)
    return out

rec = dict(label=label, start='%s %+d' % (joint, off), goal=GOAL, attempts=[], product_commit_tree='fix/213-followups working tree')
PR_.to_start(joint, off)
tried = set(); t_plan = 0.0; t_fly = 0.0
rec['load_average_at_start'] = [round(v, 2) for v in os.getloadavg()]
MAXP = 3
last_arrived = False
for k in range(MAXP):
    present = PR_.measured(); live = PR_.objects()
    quats = {o: [float(x) for x in d.qpos[free[o] + 3:free[o] + 7]] for o in live}
    planner = CartesianPlanner(HostIKArm(), scene=CK.live_scene(PR_.scene, live))
    t = time.time()
    rp = PL.plan_recovery(present, scene=PR_.scene, trigger_code='RecoveryNeeded', trigger_text='offline',
                          planner=planner, backend='mujoco-remote', identity=PR_.IDENT, env={},
                          live_poses=live, live_quats=quats, needed_posture=GOAL,
                          rollout=(None if NOROLL else rollout_link))
    dt = time.time() - t; t_plan += dt
    PL.assert_normal_set(rp.proposal_set)
    rps = rp.proposal_set.get('rollout')
    att = dict(n=k + 1, present={n: round(v, 2) for n, v in present.items()}, plan_seconds=round(dt, 1), proposals=[],
               refused_at_look=[r['candidate'] for r in rp.proposal_set['refused'] if any(f.get('rule') == 'look' for f in r.get('failing_checks', []))],
               checks_passed=sum(1 for c in rp.checks if c.passed))
    for p in rp.proposals:
        e = dict(id=p.id, rank=p.rank, kind=kind_group(p.candidate.strategy))
        e.update(decide(p.look))
        att['proposals'].append(e)
    taken = next((e for e in att['proposals'] if e['action'] == 'proceed' and e['kind'] not in tried), None)
    att['runner_takes'] = taken['id'] if taken else None
    att['rollout'] = dict(run=rps, refused=[dict(candidate=r['candidate'], rules=[f.get('rule') for f in r.get('failing_checks', [])],
                                                  details=[str(f.get('detail'))[:200] for f in r.get('failing_checks', [])][:2])
                                             for r in rp.proposal_set['refused']
                                             if any(str(f.get('rule', '')).startswith('rollout') for f in r.get('failing_checks', []))],
                          proposals={p.id: (p.rollout.summary() if p.rollout is not None else None) for p in rp.proposals})
    log('attempt %d planned %.0fs; %d proposals; proceed=%d; runner takes %s' % (
        k + 1, dt, len(att['proposals']), sum(e['action'] == 'proceed' for e in att['proposals']), att['runner_takes']))
    rec['attempts'].append(att)
    if taken is None or NOFLY:
        break
    prop = [p for p in rp.proposals if p.id == taken['id']][0]
    tried.add(taken['kind'])
    if not NOROLL:
        # #248b: the flight job's second rollout, from the state it is about to fly from
        allow = CK.reseat_allowance(prop.check, PR_.scene, live_poses=live) if prop.candidate.contact_route == 'RESEAT_REST' else None
        vs, rmeta = RO.run([prop.candidate], rollout_link, allowances={prop.candidate.id: allow},
                           backend='mujoco-remote', identity=PR_.IDENT, env={})
        v = vs.get(prop.candidate.id) or RO.unavailable(prop.candidate.id, 'no verdict')
        att['rollout_before_flight'] = dict(v.summary(), run=rmeta)
        if v.refused:
            att['flight'] = dict(arrived=False, stopped=False, stop_reason='rollout_refused', sim_s=0.0,
                                 detail='the physics rollout refuses it now, so nothing moved: ' + '; '.join(r['detail'] for r in v.reasons[:2]))
            log('  refused before the flight', prop.id, '|', att['flight']['detail'][:120])
            continue
    s0 = PR_.core.step
    att['flight'] = PF.fly_one(prop, present)
    att['flight']['sim_s'] = round((PR_.core.step - s0) * DT, 2)
    t_fly += att['flight']['sim_s']
    f = att['flight']
    last_arrived = bool(f['arrived'])
    if f['arrived'] and prop.candidate.arrival_posture == 'rest':
        PR_.win.reset(); PR_.run(1.0); rec['recovered_by'] = prop.id; break
    if f['arrived'] and prop.candidate.arrival_posture == 'present':
        if 'LOWER_TO_REST' in prop.then:
            l = PG.fly_lower_to_rest(); att['lower_to_rest'] = {x: l[x] for x in ('flown', 'error', 'final_posture', 'disallowed', 'sim_s')}
            t_fly += l['sim_s']
            if l['final_posture'] == 'rest' and not l['disallowed'] and l['error'] is None:
                rec['recovered_by'] = prop.id + ' + LOWER_TO_REST'; break
            last_arrived = False
        else:
            rec['recovered_by'] = prop.id; break
    log('  flew', prop.id, 'ARRIVED' if f['arrived'] else 'STOP %s: %s' % (f['stop_reason'], str(f['detail'])[:100]))
fin = PR_.measured()
rec['final_posture'] = R.posture_of(fin)
# the scenario tool's rule: recovered only when a flown proposal arrived AND the arm reads rest or present
rec['recovered'] = bool(rec.get('recovered_by')) and rec['final_posture'] in ('rest', 'present')
rec['stuck'] = not rec['recovered']
if rec['stuck']:
    rec['recovered_by'] = None
    last = next((a for a in reversed(rec['attempts']) if a.get('flight')), None)
    if last:
        f = last['flight']
        rec['last_flight'] = dict(proposal=last['runner_takes'], arrived=bool(f['arrived']), stop_reason=f.get('stop_reason'), detail=str(f.get('detail'))[:300])
rec['plans'] = len(rec['attempts']); rec['plan_seconds_total'] = round(t_plan, 1); rec['flight_sim_seconds_total'] = round(t_fly, 1)
os.makedirs(outdir, exist_ok=True)
json.dump(rec, open('%s/%s_prod.json' % (outdir, label), 'w'), indent=1, default=str)
log('written; final', rec['final_posture'], 'recovered', rec['recovered'], rec.get('recovered_by'))
