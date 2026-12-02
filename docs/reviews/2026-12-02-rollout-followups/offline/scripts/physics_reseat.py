"""Offline physics re-seats of the stuck REST starts (#213 stage A, owner condition 2).

Same world as board_side.py: native MuJoCo `SimulationCore` on FWDCenterLabSivaPool
(actuator/compliance model, motors on).  From each physically reachable stuck start the
re-seat is planned (`reseat_plan`/`reseat_candidate`), checked (`check_candidate`) and
FLOWN with `RecoveryFlight`: `move` ramps the offline sim like the SDK's min-jerk goto
(from the PRESENT position), `read_joints` is the measured arm, `observe` is the MuJoCo
contact window since the last call (arm/support, arm/object, arm/rail pairs, per-pair
normal force summed per step, max over the window), the grip force, the object positions,
age 0.  No threshold or rule is changed to make a start pass.

usage: physics_reseat.py OUT.json [--only name,...]
"""
import json, math, sys
ROOT = '<repo>'
sys.path[:0] = [ROOT + '/src', ROOT + '/native_mujoco']
import numpy as np, mujoco
from simulation_core import SimulationCore
from joint_map import by_name
from reachy_ai.evaluation import contact_rules as CR
from reachy_ai.experience.models import SimulatorIdentity
from reachy_ai.motion import rig_routes as R
from reachy_ai.scene.awareness import SceneModel
from reachy_ai.tasks import recovery_defaults as D
from reachy_ai.tasks.recovery import candidates as CA, check as CK, flight as F, reseat as RS

MODEL = ROOT + '/native_mujoco/model/reachy_1_2.xml'
SCENE = ROOT + '/scenes/FWDCenterLabSivaPool.yaml'
core = SimulationCore.from_paths(MODEL, SCENE)
m, d = core.model, core.data
scene = SceneModel.from_yaml(SCENE)
DT = float(m.opt.timestep)
ARM8 = list(R.R_JOINTS)
for n in ARM8:
    core.controller.set_compliant('act_' + n, False)
IDENT = SimulatorIdentity(model_sha256='offline', backend_name='native_mujoco')

def adr(n): return int(m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, n)])
def measured(): return {n: by_name(n).mjcf_rad_to_sdk_deg(float(d.qpos[adr(n)])) for n in ARM8}
def command(pose):
    for n, v in pose.items():
        core.controller.set_goal_position('act_' + n, by_name(n).sdk_deg_to_mjcf_rad(v))
body = lambda g: mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, int(m.geom_bodyid[g]))

# contact accumulation: window since the last observe()
class Window:
    def __init__(self): self.reset()
    def reset(self):
        self.pairs = {}          # (b1, b2) -> dict(steps, deepest, max_force)
        self.grip = 0.0
f6 = np.zeros(6)
win = Window()
SKIP = {'world', 'torso', 'head'}
def step():
    core.advance()
    per = {}
    for i in range(d.ncon):
        c = d.contact[i]
        if c.dist > 0: continue
        b1, b2 = body(c.geom1), body(c.geom2)
        arm, other = (b1, b2) if b1.startswith('r_') else (b2, b1)
        if not arm.startswith('r_') or other.startswith('r_') or other.startswith('l_') or other in SKIP: continue
        mujoco.mj_contactForce(m, d, i, f6)
        rec = per.setdefault((arm, other), [0.0, 0.0])
        rec[0] += abs(float(f6[0])); rec[1] = max(rec[1], -float(c.dist))
    for k, (f, dep) in per.items():
        w = win.pairs.setdefault(k, dict(steps=0, deepest=0.0, max_force=0.0, last_force=0.0, last_depth=0.0))
        w['steps'] += 1; w['deepest'] = max(w['deepest'], dep); w['max_force'] = max(w['max_force'], f)
        w['last_force'] = f; w['last_depth'] = dep          # #213 follow-up: contact_monitor v2

def run(seconds):
    for _ in range(int(round(seconds / DT))): step()
def ramp(a, b, seconds):
    n = max(1, int(round(seconds / DT)))
    for i in range(1, n + 1):
        t = i / n; s = 10*t**3 - 15*t**4 + 6*t**5
        command({k: a[k] + s * (b[k] - a[k]) for k in ARM8}); step()

free = {}
for j in range(m.njnt):
    if m.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE:
        free[mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, int(m.jnt_bodyid[j]))] = int(m.jnt_qposadr[j])
def objects(): return {o: [float(x) for x in d.qpos[free[o]:free[o] + 3]] for o in scene.objects if o in free}
def grip_force():
    g, _ = core.snapshot_grippers()
    return next(x['grip_force_n'] for x in g if x['side'] == 'right')

command(R.REST); run(3.0)
snap = (d.qpos.copy(), d.qvel.copy())

def to_start(joint, off):
    d.qpos[:], d.qvel[:] = snap
    mujoco.mj_forward(m, d); core.controller.sync_targets_to_current(d); command(R.REST)
    tgt = dict(R.REST); tgt[joint] += off
    ramp(R.REST, tgt, 2.0); run(2.0)
    return measured()

def fly_start(joint, off, route_check=True):
    rec = {'start': '%s %+d' % (joint, off)}
    present = to_start(joint, off)
    rec['present'] = {k: round(v, 3) for k, v in present.items()}
    rec['posture_of'] = R.posture_of(present)
    plan, why = RS.reseat_plan(present)
    if plan is None:
        rec['reseat'] = why; return rec
    rec['reseat'] = plan.to_dict()
    cand = CA.reseat_candidate(plan)
    live = objects()
    chk = CK.check_candidate(cand, scene, live_poses=live)
    rec['check'] = {'passed': chk.passed, 'failures': [f.to_dict() for f in chk.verdict.failures],
                    'exemptions': chk.verdict.table_exemptions, 'bounds_mm': {k: round(v*1000,2) for k, v in chk.exempt_bounds_m.items()},
                    'start_exempt': chk.start_exempt}
    allow = CK.reseat_allowance(chk, scene, live_poses=live)
    rec['allowance_built'] = allow is not None
    # the flight is flown whether or not the check passed, so what the monitor would do is on record;
    # a candidate the check refuses is NOT flown by the product (stage B), so mark it
    rec['flown_although_check_failed'] = not chk.passed
    win.reset()
    base_objects = objects()
    def move(pose, seconds):
        ramp(measured(), pose, seconds)
    def observe():
        contacts = []
        for (a, o), w in sorted(win.pairs.items()):
            s = CR.ContactSample(a, o, CR.Phase.RECOVER, None, w['steps'], w['deepest'], '')
            contacts.append(F.MonitoredContact(s, w['max_force'], last_force_n=w['last_force'], last_depth_m=w['last_depth']))
        obs = F.FlightObservation(contacts=contacts, pad_force_n=grip_force(),
                                  object_positions=objects(), age_s=0.0)
        win.reset()
        return obs
    flight = F.RecoveryFlight(move=move, read_joints=measured, observe=observe,
                              backend='mujoco-remote', identity=IDENT, env={}, reseat_allowance=allow)
    res = flight.fly_candidate(cand)
    out = res.to_dict()
    rec['flight'] = {k: out[k] for k in ('arrived', 'stopped', 'stop_reason', 'detail', 'legs_flown', 'legs_total',
                                         'final_posture', 'max_pad_force_n', 'object_displacement_m', 'reseat_allowance',
                                         'contacts', 'leg_records', 'start_contacts')}
    fin = measured()
    rec['final_gross_err_deg'] = {n: round(fin[n] - R.REST[n], 2) for n in R.GROSS_JOINTS}
    rec['final_posture_of'] = R.posture_of(fin)
    return rec

STARTS = [('r_arm_yaw', -9), ('r_arm_yaw', -15), ('r_arm_yaw', -20),
          ('r_shoulder_pitch', 15), ('r_shoulder_pitch', 20), ('r_arm_yaw', 15), ('r_arm_yaw', 20),
          ('r_shoulder_pitch', -9), ('r_shoulder_pitch', -15), ('r_shoulder_pitch', -20),
          ('r_shoulder_roll', -9), ('r_shoulder_roll', -15), ('r_shoulder_roll', -20),
          ('r_elbow_pitch', -9), ('r_elbow_pitch', -15), ('r_elbow_pitch', -20)]
if __name__ == '__main__':
    only = None
    if '--only' in sys.argv: only = sys.argv[sys.argv.index('--only') + 1].split(',')
    out = []
    for j, o in STARTS:
        if only and ('%s%+d' % (j, o)) not in only: continue
        r = fly_start(j, o)
        out.append(r)
        f = r.get('flight', {})
        print('%-16s %+3d  check=%s  arrived=%s stopped=%s %s legs %s/%s final posture=%s gross err=%s' % (
            j, o, r.get('check', {}).get('passed'), f.get('arrived'), f.get('stopped'), f.get('stop_reason') or '',
            f.get('legs_flown'), f.get('legs_total'), r.get('final_posture_of'), r.get('final_gross_err_deg')), flush=True)
        if f.get('stopped'): print('      ->', f['detail'][:200])
    json.dump(out, open(sys.argv[1], 'w'), indent=1, default=str)
