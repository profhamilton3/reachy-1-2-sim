"""The offline world for the look-coverage analysis (#213): SimulationCore on the live
scene, the server's own calibration and OUT zoom, the stage A physics settle, the
neck set directly, the renderer's depth+segmentation, and a vectorised copy of
swept_grading.grade_swept_points (checked equal to it)."""
import math, os, sys
ROOT = '<repo>'
sys.path[:0] = [ROOT + '/src', ROOT + '/native_mujoco', ROOT + '/tests/unit']
import numpy as np, mujoco
from simulation_core import SimulationCore
from joint_map import by_name
from calibration import load_calibration, apply_to_model
from renderer import StereoRenderer
from capture_grading import project_point
import swept_grading as SG
from reachy_ai.motion import rig_routes as R, gaze
from reachy_ai.tasks import recovery_defaults as D

MODEL = ROOT + '/native_mujoco/model/reachy_1_2.xml'
SCENE = ROOT + '/scenes/FWDCenterLabSivaPool.yaml'
CALIB = ROOT + '/scenes/calibration_measured_2026_08_27.yaml'
W, H = 640, 480
TOL = D.CONFIRM_DEPTH_TOL_M

core = SimulationCore.from_paths(MODEL, SCENE)
m, d = core.model, core.data
apply_to_model(load_calibration(CALIB), m)
renderer = StereoRenderer(m, width=W, height=H)
FOVY_OUT = gaze.fov_y_out_deg(W, H)
renderer.set_zoom(FOVY_OUT)                       # what the server does for zoom OUT
CAMS = {n: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_CAMERA, n) for n in ('left_camera', 'right_camera')}
DT = float(m.opt.timestep)
ARM8 = list(R.R_JOINTS)
for n in ARM8:
    core.controller.set_compliant('act_' + n, False)
BODY = {i: (mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, i) or str(i)) for i in range(m.nbody)}

def adr(n): return int(m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, n)])
def measured(): return {n: by_name(n).mjcf_rad_to_sdk_deg(float(d.qpos[adr(n)])) for n in ARM8}
def command(pose):
    for n, v in pose.items():
        core.controller.set_goal_position('act_' + n, by_name(n).sdk_deg_to_mjcf_rad(v))
def run(seconds):
    for _ in range(int(round(seconds / DT))): core.advance()
def ramp(a, b, seconds):
    n = max(1, int(round(seconds / DT)))
    for i in range(1, n + 1):
        t = i / n; s = 10*t**3 - 15*t**4 + 6*t**5
        command({k: a[k] + s * (b[k] - a[k]) for k in ARM8}); core.advance()

free = {}
for j in range(m.njnt):
    if m.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE:
        free[mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, int(m.jnt_bodyid[j]))] = int(m.jnt_qposadr[j])
from reachy_ai.scene.awareness import SceneModel
scene = SceneModel.from_yaml(SCENE)
def objects(): return {o: [float(x) for x in d.qpos[free[o]:free[o] + 3]] for o in scene.objects if o in free}

command(R.REST); run(3.0)
SNAP = (d.qpos.copy(), d.qvel.copy())

def to_start(joint, off):
    """The stage A settle: from the REST snapshot, ramp 2 s, hold 2 s."""
    d.qpos[:], d.qvel[:] = SNAP
    mujoco.mj_forward(m, d); core.controller.sync_targets_to_current(d); command(R.REST)
    tgt = dict(R.REST); tgt[joint] += off
    ramp(R.REST, tgt, 2.0); run(2.0)
    return measured()

NECK = {n: adr(n) for n in ('neck_roll', 'neck_pitch', 'neck_yaw')}
def set_neck(pitch_deg, yaw_deg):
    d.qpos[NECK['neck_roll']] = 0.0
    d.qpos[NECK['neck_pitch']] = by_name('neck_pitch').sdk_deg_to_mjcf_rad(pitch_deg)
    d.qpos[NECK['neck_yaw']] = by_name('neck_yaw').sdk_deg_to_mjcf_rad(yaw_deg)
    mujoco.mj_forward(m, d)

_opt = mujoco.MjvOption(); _opt.sitegroup[:] = 0

def render_eye(cam, rgb=False):
    """depth (H,W float32) and body-id seg (H,W) of one eye, as the server renders them
    (site groups off), plus camera pose; optionally the RGB."""
    r = renderer._renderer
    r.update_scene(d, camera=cam, scene_option=_opt)
    r.enable_depth_rendering()
    try: depth = np.array(r.render(), dtype=np.float32)
    finally: r.disable_depth_rendering()
    r.enable_segmentation_rendering()
    try: seg_raw = r.render()
    finally: r.disable_segmentation_rendering()
    from renderer import _seg_body_ids
    seg = _seg_body_ids(seg_raw, m)
    cid = CAMS[cam]
    out = dict(depth=depth, seg=seg, pos=np.array(d.cam_xpos[cid], float),
               mat=np.array(d.cam_xmat[cid], float).reshape(3, 3), fovy=float(m.cam_fovy[cid]))
    if rgb:
        r.update_scene(d, camera=cam)
        out['rgb'] = np.array(r.render())
    return out

def grade_vec(eye, pts):
    """Vectorised grade_swept_points for (N,3) points in one eye (checked equal to the
    reference in sanity.py).  Returns arrays: inframe, seen, occ (body id of the most
    common occluding pixel of the 3x3 block, -1 none)."""
    depth, seg = eye['depth'], eye['seg']
    n = len(pts)
    local = (pts - eye['pos']) @ eye['mat']              # = mat.T @ (p - pos), row form
    dep = -local[:, 2]
    f = (H / 2.0) / math.tan(math.radians(eye['fovy']) / 2.0)
    ok = dep > 1e-9
    safe = np.where(ok, dep, 1.0)
    u = W / 2.0 + f * local[:, 0] / safe
    v = H / 2.0 - f * local[:, 1] / safe
    inframe = ok & (u >= 0) & (u < W) & (v >= 0) & (v < H)
    sub = np.nonzero(inframe)[0]
    seen = np.zeros(n, bool); occ = np.full(n, -1, np.int16)
    if len(sub) == 0:
        return dict(inframe=inframe, seen=seen, occ=occ)
    ix = np.floor(u[sub]).astype(int); iy = np.floor(v[sub]).astype(int); ds = dep[sub]
    m_ = len(sub)
    occl = np.zeros((m_, 9), bool); ids = np.full((m_, 9), -1, np.int32)
    k = 0
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            xx = ix + dx; yy = iy + dy
            valid = (xx >= 0) & (xx < W) & (yy >= 0) & (yy < H)
            xc = np.clip(xx, 0, W - 1); yc = np.clip(yy, 0, H - 1)
            blk = depth[yc, xc].astype(float)
            o = valid & ~(blk >= ds - TOL)
            occl[:, k] = o
            ids[:, k] = np.where(o, seg[yc, xc], -1)
            k += 1
    anyo = occl.any(axis=1)
    seen[sub] = ~anyo
    cnt = np.zeros((m_, 9), np.int32)
    for a in range(9):
        cnt[:, a] = ((ids == ids[:, a:a + 1]) & (ids[:, a:a + 1] >= 0)).sum(axis=1)
    best = cnt.argmax(axis=1)
    occ[sub] = np.where(anyo, ids[np.arange(m_), best], -1)
    return dict(inframe=inframe, seen=seen, occ=occ)
