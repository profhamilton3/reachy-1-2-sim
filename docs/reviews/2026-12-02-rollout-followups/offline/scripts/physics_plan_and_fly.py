"""Offline: FULL normal-mode planning + flight from each of the 16 starts (#213 stage A evaluation).

plan_recovery (re-seat first, then retreats in §2.3 order; needed posture = PRESENT; default lift
steps; host IK for the lifts) and FLY the top-ranked proposal that passed its check, with the same
move/observe/monitor as physics_reseat.py (the RESEAT_REST allowance only for a re-seat).  If the
flight stops, re-plan from where it stopped and fly the next top proposal; at most 3 proposals per
start.  The LOOK IS NOT PART OF THIS RUN (no cameras offline): a proposal's look plan is computed
(and a candidate whose swept points no neck pose can frame is refused, as in production) but no
neck pose is flown and nothing is graded.  Changes no rule, threshold or production code.
"""
import json, sys, time
sys.path.insert(0, '<scratch>/off248b')
sys.path.insert(0, '<repo>/tests/unit')
import physics_reseat as PR
from host_ik_arm import HostIKArm

from reachy_ai.evaluation import contact_rules as CR
from reachy_ai.motion import rig_routes as R
from reachy_ai.motion.kinematics import CartesianPlanner
from reachy_ai.tasks.recovery import check as CK, flight as F, plan as PL

ROOT = '<repo>'
MAX_PROPOSALS = 3

def summarise(rp):
    s = rp.proposal_set
    passed = [dict(id=p['id'], rank=p['rank'], kind=p['kind'], arrival=p['arrival_posture'],
                   swept_deg=p['path_summary']['swept_joint_deg'],
                   look_poses=len(p['look_plan']['poses']), look_cov=p['look_plan']['coverage_fraction'])
              for p in s['proposals']]
    failed = []
    for r in s['refused']:
        fc = r['failing_checks']
        failed.append(dict(id=r['candidate'], reason=r.get('reason') or '',
                           rules=sorted({f['rule'] for f in fc}, key=str),
                           first=(('%s %s %.1f mm' % (fc[0]['rule'], fc[0]['pair'], 1000*(fc[0]['value_m'] or 0))) if fc else '')))
    return dict(passed=passed, refused=failed, refusal=s['refusal'])

def fly_one(prop, present):
    live = PR.objects()
    allow = CK.reseat_allowance(prop.check, PR.scene, live_poses=live)
    PR.win.reset()
    PR.run(1.0)          # #213 follow-up: the window before the flight has steps, as live (monitor started at the lease)
    windows = []
    def move(pose, seconds):
        PR.ramp(PR.measured(), pose, seconds)
    def observe():
        cs = []
        for (a, o), w in sorted(PR.win.pairs.items()):
            cs.append(F.MonitoredContact(CR.ContactSample(a, o, CR.Phase.RECOVER, None, w['steps'], w['deepest'], ''), w['max_force'],
                                         last_force_n=w['last_force'], last_depth_m=w['last_depth']))
            windows.append(dict(pair=[a, o], steps=w['steps'], depth_mm=round(1000 * w['deepest'], 3), max_force_n=round(w['max_force'], 3),
                                last_depth_mm=round(1000 * w['last_depth'], 4), last_force_n=round(w['last_force'], 4)))
        obs = F.FlightObservation(contacts=cs, pad_force_n=PR.grip_force(), object_positions=PR.objects(), age_s=0.0)
        PR.win.reset()
        return obs
    flight = F.RecoveryFlight(move=move, read_joints=PR.measured, observe=observe, backend='mujoco-remote',
                              identity=PR.IDENT, env={}, reseat_allowance=allow)
    res = flight.fly_candidate(prop.candidate)
    out = res.to_dict()
    return dict(retreat_start_exemption=out.get('retreat_start_exemption'), allowance_built=allow is not None, arrived=out['arrived'], stopped=out['stopped'],
                stop_reason=out['stop_reason'], detail=out['detail'], legs_flown=out['legs_flown'], legs_total=out['legs_total'],
                final_posture=out['final_posture'], max_pad_force_n=out['max_pad_force_n'],
                object_displacement_mm={k: round(1000 * v, 3) for k, v in out['object_displacement_m'].items() if v > 1e-5},
                contact_windows=windows, judged_contacts=[dict(leg=c['leg'], pair=[c['contact']['body1'], c['contact']['body2']],
                      allowed=c['allowed'], steps=c['contact']['samples'], allowance=c.get('allowance')) for c in out['contacts']],
                reseat_allowance=out['reseat_allowance'], legs=out['leg_records'])

def one_start(joint, off):
    rec = dict(start='%s %+d' % (joint, off), attempts=[])
    PR.to_start(joint, off)
    for k in range(MAX_PROPOSALS):
        present = PR.measured()
        live = PR.objects()
        planner = CartesianPlanner(HostIKArm(), scene=CK.live_scene(PR.scene, live))
        t = time.time()
        rp = PL.plan_recovery(present, scene=PR.scene, trigger_code='RecoveryNeeded', trigger_text='offline evaluation',
                              planner=planner, backend='mujoco-remote', identity=PR.IDENT, env={},
                              live_poses=live, needed_posture=R.POSTURE_PRESENT)
        dt = time.time() - t
        att = dict(n=k + 1, present={n: round(v, 2) for n, v in present.items()}, posture_before=R.posture_of(present),
                   plan_seconds=round(dt, 1), plan=summarise(rp))
        rec['attempts'].append(att)
        PL.assert_normal_set(rp.proposal_set)
        if not rp.proposals:
            att['flown'] = None
            break
        prop = rp.proposals[0]
        att['flown'] = prop.id
        att['flight'] = fly_one(prop, present)
        print('   %s attempt %d: plan %.0fs, %d passed; flew %s -> %s' % (rec['start'], k + 1, dt, len(rp.proposals), prop.id,
              'ARRIVED' if att['flight']['arrived'] else 'STOP ' + str(att['flight']['stop_reason']) + ': ' + att['flight']['detail'][:120]), flush=True)
        if att['flight']['arrived']:
            break
    fin = PR.measured()
    rec['final_posture'] = R.posture_of(fin)
    rec['final_gross_err_deg'] = {n: round(fin[n] - R.REST[n], 2) for n in R.GROSS_JOINTS}
    last = rec['attempts'][-1]
    rec['passing_proposals_left_at_end'] = (len(last['plan']['passed']) if last.get('flown') is None else None)
    rec['stuck_by_8'] = rec['final_posture'] not in ('rest', 'present') and last.get('flown') is None
    return rec

if __name__ == '__main__':
    only = sys.argv[2].split(',') if len(sys.argv) > 2 else None
    out = []
    for j, o in PR.STARTS:
        if only and ('%s%+d' % (j, o)) not in only:
            continue
        print('== %s %+d' % (j, o), flush=True)
        out.append(one_start(j, o))
        json.dump(out, open(sys.argv[1], 'w'), indent=1, default=str)
        print('   -> final posture', out[-1]['final_posture'], 'stuck' if out[-1]['stuck_by_8'] else '', flush=True)
    print('done', flush=True)
