"""One start: settle physically, plan (host IK), then the line-of-sight look analysis.
usage: evalstart.py JOINT OFFSET LABEL OUTDIR [--dense 0|1]"""
import json, math, sys, time
import numpy as np
from world import *
import world as Wd
from host_ik_arm import HostIKArm
from reachy_ai.experience.models import SimulatorIdentity
from reachy_ai.motion import kinematics as K
from reachy_ai.motion.kinematics import CartesianPlanner
from reachy_ai.tasks.recovery import check as CK, plan as PL

joint, off, label, outdir = sys.argv[1], float(sys.argv[2]), sys.argv[3], sys.argv[4]
DENSE = '--dense' in sys.argv and sys.argv[sys.argv.index('--dense') + 1] == '1'
T0 = time.time()
def log(*a): print('[%s %5.0fs]' % (label, time.time() - T0), *a, flush=True)

IDENT = SimulatorIdentity(model_sha256='offline', backend_name='native_mujoco')
NB = m.nbody
PARTS = set(free)
def group(i):
    n = BODY[i]
    if n == 'torso': return 'torso'
    if n == 'pedestal': return 'pedestal'
    if n.startswith('head') or 'antenna' in n: return 'head'
    if n.startswith('l_'): return 'l_arm'
    if n.startswith('r_'): return 'r_arm'
    if n in PARTS: return 'parts'
    return 'env'
GROUP = np.array([['torso','pedestal','head','l_arm','r_arm','parts','env'].index(group(i)) for i in range(NB)])
GNAMES = ['torso','pedestal','head','l_arm','r_arm','parts','env']
STATIC = {0, 1, 2, 3}; ARMG = {4}

present = to_start(joint, off)
live = objects()
quats = {o: [float(x) for x in d.qpos[free[o] + 3:free[o] + 7]] for o in live}
log('start', {k: round(v, 2) for k, v in present.items()}, 'posture', R.posture_of(present))

# ---- plan (stage A planner, host IK, goal REST as the live A1 run) -------------------------
planner = CartesianPlanner(HostIKArm(), scene=CK.live_scene(scene, live))
tp = time.time()
rp = PL.plan_recovery(present, scene=scene, trigger_code='RecoveryNeeded', trigger_text='look coverage analysis',
                      planner=planner, backend='mujoco-remote', identity=IDENT, env={},
                      live_poses=live, live_quats=quats, needed_posture=R.POSTURE_REST)
log('planned %.0fs: %d passing proposals' % (time.time() - tp, len(rp.proposals)))
refused = [r['candidate'] for r in rp.proposal_set['refused']]

# ---- union of the candidates' points -----------------------------------------------------------
keyidx, U = {}, []
cands = []
for p in rp.proposals:
    xyz = np.asarray(p.look.points.xyz, float).reshape(-1, 3)
    idx = []
    for q in xyz:
        k = tuple(np.round(q, 4))
        if k not in keyidx:
            keyidx[k] = len(U); U.append(q)
        idx.append(keyidx[k])
    cands.append(dict(id=p.id, rank=p.rank, kind=p.kind, arrival=p.candidate.arrival_posture, then=list(p.then),
                      idx=np.array(idx, int), excluded=int(p.look.points.excluded_in_start_volume),
                      look=p.look))
U = np.array(U, float).reshape(-1, 3)
N = len(U)
log('union points', N)

# ---- the evaluator ---------------------------------------------------------------------------------
memo = {}
ever_seen = np.zeros(N, bool)
hid = np.zeros((N, NB), np.uint16)          # poses where the body hid the point in an eye
n_both = np.zeros(N, np.uint16)              # poses with the point in both frames
n_any = np.zeros(N, np.uint16)               # poses with the point in some frame
def key(p, y): return (round(float(p), 3), round(float(y), 3))
def at(p, y):
    k = key(p, y)
    if k in memo: return memo[k]
    set_neck(p, y)
    L = grade_vec(render_eye('left_camera'), U); Rr = grade_vec(render_eye('right_camera'), U)
    seen = L['seen'] & Rr['seen']
    both = L['inframe'] & Rr['inframe']
    occL = np.where(L['inframe'] & ~L['seen'], L['occ'], -1).astype(np.int8)
    occR = np.where(Rr['inframe'] & ~Rr['seen'], Rr['occ'], -1).astype(np.int8)
    memo[k] = (seen, both, occL, occR)
    ever_seen[:] |= seen
    n_both[both] += 1; n_any[L['inframe'] | Rr['inframe']] += 1
    for occ in (occL, occR):
        ii = np.nonzero(occ >= 0)[0]
        np.add.at(hid, (ii, occ[ii].astype(int)), 1)
    return memo[k]

PL_ = list(np.arange(-45.0, 64.0, 5.0)) + [64.0]
YL_ = list(np.arange(-159.0, 159.0, 5.0)) + [159.0]
coarse = [(p, y) for p in PL_ for y in YL_]
t = time.time()
for i, (p, y) in enumerate(coarse):
    at(p, y)
log('coarse grid %d poses %.0fs' % (len(coarse), time.time() - t))

def seen_matrix(keys):
    return np.array([memo[k][0] for k in keys])

def clampg(lo, hi, v): return max(lo, min(hi, v))
def refine(p0, y0, idx, remaining):
    """Best pose in +-5 deg of (p0, y0) at 1 deg (memoised renders): most remaining seen."""
    best = None
    for p in np.arange(max(gaze.PITCH_LIMITS[0], p0 - 5), min(gaze.PITCH_LIMITS[1], p0 + 5) + 1e-9, 1.0):
        for y in np.arange(max(gaze.YAW_LIMITS[0], y0 - 5), min(gaze.YAW_LIMITS[1], y0 + 5) + 1e-9, 1.0):
            s = at(p, y)[0][idx] & remaining
            c = int(s.sum())
            if best is None or c > best[0]: best = (c, float(p), float(y), s)
    return best

def greedy(idx, req, pool, do_refine, max_poses=None):
    """<= LOOK_MAX_POSES poses chosen greedily by line-of-sight coverage of the REQUIRED points.
    Returns (poses, seen mask over idx after each pose)."""
    max_poses = D.LOOK_MAX_POSES if max_poses is None else max_poses
    remaining = req.copy(); poses = []; covs = []
    S = seen_matrix(pool)[:, idx] if len(idx) else np.zeros((len(pool), 0), bool)
    done = np.zeros(len(idx), bool)
    for _ in range(max_poses):
        if not remaining.any(): break
        counts = (S & remaining).sum(axis=1)
        b = int(np.argmax(counts))
        if counts[b] == 0: break
        p0, y0 = pool[b]
        if do_refine:
            c, p, y, s = refine(p0, y0, idx, remaining)
            if c < counts[b]: p, y, s = p0, y0, S[b] & remaining
        else:
            p, y, s = p0, y0, S[b] & remaining
        poses.append((p, y)); remaining &= ~s; done |= s
        covs.append(int((done & req).sum()))
    return poses, remaining, covs

# ---- (a) the CURRENT plan_look poses, graded as the server grades (reference grader) ---------------
def current_plan(c, dp=0.0, dy=0.0, reference=True):
    lp = c['look']; idx = c['idx']; tot = len(idx)
    seen = np.zeros(tot, bool); occ_eye = {}; oof = np.zeros(tot, bool) | True; hidden_pts = np.zeros(tot, bool)
    poses = []
    for pose in lp.poses:
        goals = pose.neck_goals(); p, y = goals['neck_pitch'] + dp, goals['neck_yaw'] + dy
        framed = np.array(pose.framed, int)
        poses.append(dict(neck_pitch=goals['neck_pitch'], neck_yaw=goals['neck_yaw'], framed=len(framed)))
        if len(framed) == 0: continue
        if reference and dp == 0 and dy == 0:
            set_neck(p, y)
            pts = [{'name': 's%05d' % i, 'xyz': list(map(float, lp.points.xyz[i]))} for i in framed]
            eyes = [SG.grade_swept_points(e['depth'], e['seg'], pts, e['pos'], e['mat'], e['fovy'], TOL, BODY)
                    for e in (render_eye('left_camera'), render_eye('right_camera'))]
            both = SG.seen_in_both(*eyes)
            for gl, gr, b, i in zip(eyes[0], eyes[1], both, framed):
                if b['seen']: seen[i] = True
                for g in (gl, gr):
                    if g['nearest_occluder'] is not None:
                        occ_eye[g['nearest_occluder']] = occ_eye.get(g['nearest_occluder'], 0) + 1
            # cross-check against the vectorised grader
            vs = at(p, y)[0][idx[framed]]
            assert (vs == np.array([b['seen'] for b in both])).all(), 'vectorised grader differs'
        else:
            s = at(p, y)[0][idx[framed]]
            seen[framed[s]] = True
    return dict(poses=poses, total=tot, seen=int(seen.sum()), coverage=round(seen.sum() / max(tot, 1), 4),
                occluders_eye_counts=occ_eye), seen

res = dict(label=label, joint=joint, offset=off, present={k: round(v, 3) for k, v in present.items()},
           posture=R.posture_of(present), plan_refused=refused, n_union_points=N, candidates=[])
for c in cands:
    a, seen_a = current_plan(c)
    c['a'] = a; c['seen_a'] = seen_a
log('(a) done')

# ---- (b) greedy line-of-sight cover, coarse 5 deg + 1 deg refinement -------------------------------
for c in cands:
    idx = c['idx']; req = np.ones(len(idx), bool)
    poses, rem, covs = greedy(idx, req, coarse, True)
    c['b'] = dict(poses=[dict(neck_pitch=p, neck_yaw=y) for p, y in poses], seen_after_each=covs, total=len(idx),
                  coverage=round(covs[-1] / max(len(idx), 1), 4) if covs else 0.0,
                  proceeds=bool(len(idx) == 0 or (covs and covs[-1] == len(idx))))
log('(b) done; memoised poses', len(memo))

# ---- dense pool for the upper bound ---------------------------------------------------------------------
if DENSE:
    t = time.time()
    for (dp, dy) in ((2.5, 0.0), (0.0, 2.5), (2.5, 2.5)):
        for p, y in coarse:
            pp, yy = p + dp, y + dy
            if gaze.PITCH_LIMITS[0] <= pp <= gaze.PITCH_LIMITS[1] and gaze.YAW_LIMITS[0] <= yy <= gaze.YAW_LIMITS[1]:
                at(pp, yy)
    log('dense 2.5 deg pool done %.0fs; poses %d' % (time.time() - t, len(memo)))
pool_all = list(memo.keys())

# ---- (c) upper bound, (d) the unseeable points --------------------------------------------------------------
ever = ever_seen.copy()
for c in cands:
    idx = c['idx']
    c['c'] = dict(upper_bound_seen=int(ever[idx].sum()), total=len(idx),
                  upper_bound=round(float(ever[idx].mean()) if len(idx) else 1.0, 4))

# geometry attributes of each U point
caps = K.link_capsules(present_joints := [present[n] for n in R.ARM7], 'right', present['r_gripper'], hand='tube')
def dist_caps(P):
    best = np.full(len(P), np.inf)
    for _n, a, b, r in caps:
        a, b = np.asarray(a, float), np.asarray(b, float); ab = b - a; den = float(ab @ ab)
        t_ = np.clip(((P - a) @ ab) / den, 0, 1) if den > 1e-18 else np.zeros(len(P))
        best = np.minimum(best, np.linalg.norm(P - (a + t_[:, None] * ab), axis=1) - r)
    return best
d_start = dist_caps(U)
tb = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, 'table_top')
TOP = max(float(d.geom_xpos[g][2] + (m.geom_size[g][2] if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_BOX else 0.0))
          for g in range(m.ngeom) if m.geom_bodyid[g] == tb)
z_rel = U[:, 2] - TOP
def dist_bodies(names):
    ids = {mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, n) for n in names}
    best = np.full(N, np.inf)
    for g in range(m.ngeom):
        if int(m.geom_bodyid[g]) not in ids: continue
        R_ = d.geom_xmat[g].reshape(3, 3); c_ = d.geom_xpos[g]
        loc = (U - c_) @ R_
        if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH:
            ctr = m.geom_aabb[g][:3]; half = m.geom_aabb[g][3:]
        else:
            ctr = np.zeros(3); half = np.maximum(m.geom_size[g], 1e-4) if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_BOX else np.full(3, float(m.geom_rbound[g]))
        q = np.maximum(np.abs(loc - ctr) - half, 0.0)
        best = np.minimum(best, np.linalg.norm(q, axis=1))
    return best
d_torso = dist_bodies(['torso', 'pedestal'])
d_head = dist_bodies([n for n in BODY.values() if n.startswith('head') or 'antenna' in n])
hid_groups = np.zeros((N, len(GNAMES)), np.int64)
for gi in range(len(GNAMES)):
    cols = np.nonzero(GROUP == gi)[0]
    hid_groups[:, gi] = hid[:, cols].sum(axis=1)
hidden_any = hid_groups.sum(axis=1) > 0
only = lambda gs: hidden_any & (hid_groups[:, [i for i in range(len(GNAMES)) if i not in gs]].sum(axis=1) == 0)
static_only = only(STATIC); arm_only = only(ARMG); robot_only = only(STATIC | ARMG)
unseen_pts = ~ever
never_view = unseen_pts & ~hidden_any
below_table = z_rel < -0.001

def per_point_report(sel):
    out = {}
    out['n'] = int(sel.sum())
    out['never_in_view_of_either_eye'] = int((sel & never_view).sum())
    prim = hid_groups.argmax(axis=1)
    out['primary_hiding_group'] = {GNAMES[g]: int((sel & hidden_any & (prim == g)).sum()) for g in range(len(GNAMES))}
    out['hidden_only_by'] = dict(static_robot=int((sel & static_only).sum()), right_arm=int((sel & arm_only).sum()),
                                 robot_any=int((sel & robot_only).sum()),
                                 involves_env_or_parts=int((sel & hidden_any & ~robot_only).sum()))
    out['by_body'] = {BODY[b]: int((sel & (hid[:, b] > 0)).sum()) for b in range(NB) if (sel & (hid[:, b] > 0)).any()}
    out['location'] = dict(
        inside_or_within_5mm_of_start_volume=int((sel & (d_start <= 0.005)).sum()),
        start_5_to_20mm=int((sel & (d_start > 0.005) & (d_start <= 0.02)).sum()),
        start_20_to_50mm=int((sel & (d_start > 0.02) & (d_start <= 0.05)).sum()),
        start_over_50mm=int((sel & (d_start > 0.05)).sum()),
        below_table_top=int((sel & below_table).sum()),
        within_2cm_of_torso_or_pedestal=int((sel & (d_torso <= 0.02)).sum()),
        within_2cm_of_head=int((sel & (d_head <= 0.02)).sum()))
    return out

# ---- exemption rules ----------------------------------------------------------------------------------------------------
RULES = {
    'none': np.zeros(N, bool),
    'R1_start_dilation_5mm': d_start <= 0.005, 'R1_start_dilation_10mm': d_start <= 0.010,
    'R1_start_dilation_20mm': d_start <= 0.020, 'R1_start_dilation_40mm': d_start <= 0.040,
    'R2_static_body_only': unseen_pts & static_only,
    'R3_arm_links_only': unseen_pts & arm_only,
    'R2+R3_robot_body_only': unseen_pts & robot_only,
    'R4a_never_in_view': never_view,
    'R4b_below_table_top': unseen_pts & below_table,
    'R2+R3+R4a': unseen_pts & (robot_only | never_view),
    'R2+R3+R4a+R4b': unseen_pts & (robot_only | never_view | below_table),
    'R1_20mm+R2+R3+R4a+R4b': (d_start <= 0.020) | (unseen_pts & (robot_only | never_view | below_table)),
}
for c in cands:
    idx = c['idx']
    c['d'] = per_point_report_cand = None
    uns = np.zeros(N, bool); uns[idx[~ever[idx]]] = True
    c['d'] = per_point_report(uns)
    rules = {}
    for name, ex in RULES.items():
        req = ~ex[idx]
        if req.sum() == 0:
            rules[name] = dict(exempt=int((~req).sum()), required=0, proceeds=True, poses=0); continue
        poses, rem, covs = greedy(idx, req, pool_all, False)
        rules[name] = dict(exempt=int((~req).sum()), required=int(req.sum()), seen_of_required=covs[-1] if covs else 0,
                           proceeds=bool(covs and covs[-1] == int(req.sum())), poses=len(poses))
    c['rules'] = rules
log('(c)(d) rules done')

# ---- neck steady offset sensitivity ----------------------------------------------------------------------------------------
OFFS = [(1.3, 0.0), (-1.3, 0.0), (0.0, 1.3), (0.0, -1.3)]
for c in cands:
    idx = c['idx']; sens = {}
    base_a = c['a']['seen']
    for dp, dy in OFFS:
        a, _ = current_plan(c, dp, dy, reference=False)
        # greedy poses of (b) with the offset applied
        s = np.zeros(len(idx), bool)
        for pz in c['b']['poses']:
            s |= at(pz['neck_pitch'] + dp, pz['neck_yaw'] + dy)[0][idx]
        sens['%+.1f,%+.1f' % (dp, dy)] = dict(a_seen=a['seen'], a_delta=a['seen'] - base_a,
                                            b_seen=int(s.sum()), b_delta=int(s.sum()) - int(round(c['b']['coverage'] * len(idx))))
    c['neck_offset'] = sens
log('neck offset done')

# ---- write ----------------------------------------------------------------------------------------------------------------------------
res['table_top_z'] = TOP
res['candidates'] = [{k: v for k, v in dict(id=c['id'], rank=c['rank'], kind=c['kind'], arrival=c['arrival'], then=c['then'],
                      points=int(len(c['idx'])), excluded_in_start_volume=c['excluded'], a=c['a'], b=c['b'], c=c['c'],
                      d=c['d'], rules=c['rules'], neck_offset=c['neck_offset']).items()} for c in cands]
res['union_unseen'] = per_point_report(unseen_pts)
res['n_poses_evaluated'] = len(memo)
res['dense'] = DENSE
res['seconds'] = round(time.time() - T0, 1)
import os
os.makedirs(outdir, exist_ok=True)
json.dump(res, open('%s/%s.json' % (outdir, label), 'w'), indent=1, default=lambda o: o.tolist() if hasattr(o, 'tolist') else str(o))
np.savez_compressed('%s/%s.npz' % (outdir, label), U=U, ever=ever, d_start=d_start, z_rel=z_rel, d_torso=d_torso, d_head=d_head,
                    hid_groups=hid_groups, n_both=n_both, idx=np.array([c['idx'] for c in cands], dtype=object), present=np.array([present[n] for n in ARM8]),
                    cand_ids=np.array([c['id'] for c in cands]),
                    b_poses=np.array([[ (p['neck_pitch'], p['neck_yaw']) for p in c['b']['poses']] for c in cands], dtype=object),
                    a_poses=np.array([[ (p['neck_pitch'], p['neck_yaw']) for p in c['a']['poses']] for c in cands], dtype=object))
log('written')
