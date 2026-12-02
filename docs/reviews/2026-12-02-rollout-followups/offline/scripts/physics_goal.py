"""Offline: plan_recovery with a GOAL (REST or PRESENT) + flights, 16 starts (#213 stage A).

Goal REST: direct re-seat -> lift-and-lower -> retreat to PRESENT followed by LOWER_TO_REST
(flown as the measured route with fly_route, judged by its existing rules: route LOWER_TO_REST
contact rules, the footprint check).  After a stop the arm is re-planned from where it stopped
and the first proposal of a kind not yet tried is flown; at most 3 proposals per start.
The look is not part of this run (no cameras).  No rule/threshold/production code changed.

usage: physics_goal.py OUT.json rest|present [start,start,...]
"""
import json, sys, time
S = '<scratch>/off248b'
sys.path.insert(0, S)
import physics_plan_and_fly as PF
PR = PF.PR
from reachy_ai.evaluation import contact_rules as CR
from reachy_ai.motion import rig_routes as R, footprint as FP
from reachy_ai.motion.kinematics import CartesianPlanner
from reachy_ai.tasks import rig_motion as RM
from reachy_ai.tasks.recovery import check as CK, plan as PL
from host_ik_arm import HostIKArm

DT = PR.DT
MAX_PROPOSALS = 3

class ArmShim:
    """What `rig_motion.fly_route` reads: attribute joints with present_position."""
    def __init__(self):
        for n in R.R_JOINTS:
            setattr(self, n, type('J', (), {'present_position': property(lambda s, n=n: PR.measured()[n])})())

def group_of(prop):
    return prop.candidate.strategy if prop.kind == 'reseat' else prop.id

def fly_lower_to_rest():
    """LOWER_TO_REST as the measured route, from PRESENT, through fly_route; judged by its own rules."""
    live = PR.objects()
    foot = FP.route_footprint_clearances(CK.live_scene(PR.scene, live), ['LOWER_TO_REST'])
    worst = min((c.distance for c in foot.values()), default=None)
    rec = {'footprint_worst_mm': None if worst is None else round(worst * 1000, 1),
           'footprint_margin_mm': R.FOOTPRINT_MARGIN * 1000, 'footprint_ok': worst is None or worst >= R.FOOTPRINT_MARGIN}
    PR.win.reset(); windows = []
    step0 = PR.core.step
    def move(arm, pose, seconds):
        PR.ramp(PR.measured(), pose, seconds)
        pose_tag = R.posture_of(PR.measured())
        for (a, o), w in sorted(PR.win.pairs.items()):
            windows.append(dict(pair=[a, o], steps=w['steps'], depth_mm=round(1000 * w['deepest'], 3),
                                max_force_n=round(w['max_force'], 3), pose=pose_tag))
        PR.win.reset()
    saved = RM.time.sleep
    RM.time.sleep = lambda s: PR.run(s)
    try:
        try:
            flown = RM.fly_route(ArmShim(), R.LOWER_TO_REST, move=move)
            err = None
        except RM.RouteError as exc:
            flown, err = [], str(exc)
    finally:
        RM.time.sleep = saved
    PR.win.reset(); PR.run(1.0)           # settle on REST, record the end state's forces
    end = {'%s|%s' % k: round(w['max_force'], 3) for k, w in PR.win.pairs.items()}
    PR.win.reset()
    judged = []
    for w in windows:
        s = CR.ContactSample(w['pair'][0], w['pair'][1], CR.Phase.WITHDRAW, w['pose'], w['steps'], w['depth_mm'] / 1000.0, 'LOWER_TO_REST')
        j = CR.judge(s)
        if j is not None:
            judged.append(dict(w, allowed=j.allowed, why=j.why[:80]))
    rec.update(flown=flown, error=err, windows=judged, end_state_forces_n=end,
               disallowed=[x for x in judged if not x['allowed']], sim_s=round((PR.core.step - step0) * DT, 2),
               final_posture=R.posture_of(PR.measured()))
    return rec

def one_start(joint, off, goal):
    rec = dict(start='%s %+d' % (joint, off), goal=goal, attempts=[])
    PR.to_start(joint, off)
    tried = set(); t_plan = 0.0; t_fly = 0.0
    path = []
    for k in range(MAX_PROPOSALS):
        present = PR.measured(); live = PR.objects()
        planner = CartesianPlanner(HostIKArm(), scene=CK.live_scene(PR.scene, live))
        t = time.time()
        rp = PL.plan_recovery(present, scene=PR.scene, trigger_code='RecoveryNeeded', trigger_text='offline',
                              planner=planner, backend='mujoco-remote', identity=PR.IDENT, env={},
                              live_poses=live, needed_posture=goal)
        dt = time.time() - t; t_plan += dt
        PL.assert_normal_set(rp.proposal_set)
        att = dict(n=k + 1, present={n: round(v, 2) for n, v in present.items()}, plan_seconds=round(dt, 1),
                   plan=PF.summarise(rp))
        # the forearm refusal margin of the direct re-seat, for #210
        for r in rp.proposal_set['refused']:
            if r['candidate'] == 'reseat:rest' and r['failing_checks']:
                att['reseat_refusal'] = [dict(rule=f['rule'], pair=f['pair'], sample=f['sample'],
                                              clearance_um=round(f['value_m'] * 1e6, 1), limit_um=round(f['allowance_m'] * 1e6, 1),
                                              margin_um=round((f['value_m'] - f['allowance_m']) * 1e6, 1), detail=f['detail'])
                                         for f in r['failing_checks']]
        rec['attempts'].append(att)
        fresh = [p for p in rp.proposals if group_of(p) not in tried]
        if not fresh:
            att['flown'] = None
            break
        prop = fresh[0]; tried.add(group_of(prop))
        att['flown'] = prop.id; att['then'] = list(prop.then)
        s0 = PR.core.step; w0 = time.time()
        att['flight'] = PF.fly_one(prop, present)
        att['flight']['sim_s'] = round((PR.core.step - s0) * DT, 2); att['flight']['wall_s'] = round(time.time() - w0, 1)
        t_fly += att['flight']['sim_s']
        f = att['flight']
        label = {'reseat': 'direct re-seat', 'reseat:lift_lower': 'lift-and-lower'}.get(prop.candidate.strategy, 'retreat to PRESENT' if prop.candidate.arrival_posture == 'present' else 'retreat to REST')
        path.append(label)
        if f['arrived'] and prop.candidate.arrival_posture == 'rest':
            PR.win.reset(); PR.run(1.0)
            f['settled_forces_n'] = {'%s|%s' % kk: round(w['max_force'], 3) for kk, w in PR.win.pairs.items()}; PR.win.reset()
            rec['recovered_by'] = label; break
        if f['arrived'] and prop.candidate.arrival_posture == 'present':
            if 'LOWER_TO_REST' in prop.then:
                l = fly_lower_to_rest(); att['lower_to_rest'] = l; t_fly += l['sim_s']
                if l['final_posture'] == 'rest' and not l['disallowed'] and l['error'] is None:
                    rec['recovered_by'] = 'retreat to PRESENT then LOWER_TO_REST'; break
                else:
                    att['lower_to_rest_problem'] = l['error'] or ('disallowed contacts %s' % l['disallowed'][:2])
            else:
                rec['recovered_by'] = 'retreat to PRESENT (goal PRESENT: ends there)'; break
        print('   %s attempt %d: plan %.0fs flew %s -> %s' % (rec['start'], k + 1, dt, prop.id,
              'ARRIVED' if f['arrived'] else 'STOP %s: %s' % (f['stop_reason'], f['detail'][:110])), flush=True)
    fin = PR.measured()
    rec['final_posture'] = R.posture_of(fin)
    rec['final_gross_err_deg'] = {n: round(fin[n] - R.REST[n], 2) for n in R.GROSS_JOINTS}
    rec['path'] = path
    rec['plans'] = len(rec['attempts']); rec['plan_seconds_total'] = round(t_plan, 1)
    rec['flight_sim_seconds_total'] = round(t_fly, 1)
    rec['total_recovery_seconds'] = round(t_plan + t_fly, 1)
    rec.setdefault('recovered_by', 'STUCK' if rec['final_posture'] not in ('rest', 'present') or goal == 'rest' else 'present-only')
    return rec

if __name__ == '__main__':
    goal = sys.argv[2]
    only = sys.argv[3].split(',') if len(sys.argv) > 3 else None
    out = []
    for j, o in PR.STARTS:
        if only and ('%s%+d' % (j, o)) not in only: continue
        print('== %s %+d (goal %s)' % (j, o, goal), flush=True)
        out.append(one_start(j, o, goal))
        json.dump(out, open(sys.argv[1], 'w'), indent=1, default=str)
        print('   ->', out[-1]['recovered_by'], out[-1]['final_posture'], 'plans', out[-1]['plans'], 'total %.0fs' % out[-1]['total_recovery_seconds'], flush=True)
    print('done', flush=True)
