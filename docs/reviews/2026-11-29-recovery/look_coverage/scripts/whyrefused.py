import sys, json
from world import *
from host_ik_arm import HostIKArm
from reachy_ai.experience.models import SimulatorIdentity
from reachy_ai.motion.kinematics import CartesianPlanner
from reachy_ai.tasks.recovery import check as CK, plan as PL
joint, off = sys.argv[1], float(sys.argv[2])
present = to_start(joint, off); live = objects()
planner = CartesianPlanner(HostIKArm(), scene=CK.live_scene(scene, live))
rp = PL.plan_recovery(present, scene=scene, trigger_code='RecoveryNeeded', planner=planner, backend='mujoco-remote',
    identity=SimulatorIdentity(model_sha256='offline', backend_name='native_mujoco'), env={}, live_poses=live, needed_posture=R.POSTURE_REST)
print(joint, off, R.posture_of(present), json.dumps({r['candidate']: (r.get('reason') or [ (f['rule'], f['pair'], round((f['value_m'] or 0)*1000,2)) for f in r['failing_checks'][:2]]) for r in rp.proposal_set['refused'][:6]}))
