"""#210 evidence (hand and REST geometry), offline physics world: measured start forces and the rule-4 refusals."""
import json, sys
import numpy as np
sys.path.insert(0, '<scratch>/lookcov')
from lookworld import *
import physics_goal as PG
PR_ = PG.PR
from host_ik_arm import HostIKArm
from reachy_ai.motion import grasp_alignment as G
from reachy_ai.motion.kinematics import CartesianPlanner
from reachy_ai.tasks.recovery import check as CK, plan as PL, baseline as BL

which = sys.argv[1]
def forces(seconds=1.0):
    PR_.win.reset(); PR_.run(seconds)
    out = {'%s|%s' % k: dict(steps=w['steps'], deepest_mm=round(1000 * w['deepest'], 3), max_force_n=round(w['max_force'], 3))
           for k, w in sorted(PR_.win.pairs.items())}
    PR_.win.reset(); return out
def clear_by_link(joints):
    q = [joints[n] for n in R.ARM7]
    by = G.table_clearance(PR_.scene, [q], joints['r_gripper']).by_link
    return {k: round(1000 * float(v), 3) for k, v in by.items()}
res = {}
if which == 'thumb':
    res['rest_reference'] = {}
    PR_.to_start('r_arm_yaw', 0)
    m0 = PR_.measured(); res['rest_reference'] = dict(measured={k: round(v, 2) for k, v in m0.items()}, posture=R.posture_of(m0),
                                                         window_1s=forces(), table_clearance_mm=clear_by_link(m0))
    b = BL.load_baseline(); res['baseline_file'] = {k: dict(mean_n=b.mean_n(k), cap_n=round(b.cap_n(k), 3)) for k in b.pairs}
    res['declared_rest_clearance_mm'] = {k: round(1000 * v, 3) for k, v in CK.declared_rest_clearances(PR_.scene).items()}
    for j, o in (('r_shoulder_pitch', 15), ('r_shoulder_pitch', 20), ('r_arm_yaw', 15), ('r_arm_yaw', 20)):
        m = PR_.to_start(j, o)
        res['%s %+d' % (j, o)] = dict(measured={k: round(v, 2) for k, v in m.items()}, window_1s=forces(), table_clearance_mm=clear_by_link(m))
    # A2 yaw +30
    m = PR_.to_start('r_arm_yaw', 30)
    res['r_arm_yaw +30'] = dict(measured={k: round(v, 2) for k, v in m.items()}, window_1s=forces(), table_clearance_mm=clear_by_link(m))
else:
    j, o = which.split(':'); o = float(o)
    m = PR_.to_start(j, o)
    res['start'] = dict(measured={k: round(v, 3) for k, v in m.items()}, window_1s=forces(), table_clearance_mm=clear_by_link(m),
                        posture=R.posture_of(m))
    res['declared_rest_clearance_mm'] = {k: round(1000 * v, 3) for k, v in CK.declared_rest_clearances(PR_.scene).items()}
    live = PR_.objects()
    planner = CartesianPlanner(HostIKArm(), scene=CK.live_scene(PR_.scene, live))
    rp = PL.plan_recovery(m, scene=PR_.scene, trigger_code='RecoveryNeeded', planner=planner, backend='mujoco-remote', identity=PR_.IDENT,
                          env={}, live_poses=live, needed_posture='rest')
    res['proposals'] = len(rp.proposals)
    res['refused'] = []
    for r in rp.proposal_set['refused']:
        res['refused'].append(dict(candidate=r['candidate'], reason=r.get('reason') or '', failing=[
            dict(rule=f['rule'], pair=f['pair'], sample=f['sample'], clearance_mm=None if f['value_m'] is None else round(1000 * f['value_m'], 3),
                 allowance_mm=None if f['allowance_m'] is None else round(1000 * f['allowance_m'], 3), detail=str(f['detail'])[:160])
            for f in r['failing_checks']]))
json.dump(res, open('<scratch>/lookcov/ws/evidence_%s.json' % which.replace(':', '_'), 'w'), indent=1, default=str)
print('done', which)
