import math, os, sys, json
import numpy as np
ROOT = os.getcwd()
sys.path[:0] = [os.path.join(ROOT, "native_mujoco"), os.path.join(ROOT, "src")]
import mujoco
from server import ReachyMujocoServer
from renderer import StereoRenderer
from capture_grading import project_point, subtree_body_ids
from zoom import fov_y_for_level, ZoomLevel
from reachy_ai.motion import head_follow as HF, kinematics as K, rig_routes as R
srv = ReachyMujocoServer(os.path.join(ROOT, "native_mujoco", "model", "reachy_1_2.xml"), "127.0.0.1", 0)
m, data = srv._model, srv._sim.data
names = {mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, i): i for i in range(m.nbody)}
own = subtree_body_ids(HF.DEFAULT_OWN_BODIES, names, list(m.body_parentid))
print("own bodies:", sorted(mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, i) for i in own))
fov = fov_y_for_level(ZoomLevel.OUT, 640, 480, 61.1)
rnd = StereoRenderer(m, 640, 480)
rnd.set_zoom(fov) if os.environ.get("ZOOM","out")=="out" else None
poses = {"REST": R.REST, "PRESENT": R.PRESENT, "WAVE_A": R.WAVE_A, "WAVE_B": R.WAVE_B}
for extra in ("REST_OUT", "PRESENT_SHUT"):
    if hasattr(R, extra): poses[extra] = getattr(R, extra)
for pname, pose in poses.items():
    mujoco.mj_resetData(m, data); data.qpos[:] = m.key("home").qpos
    for n in K.R_ARM_JOINTS + ["r_gripper"]:
        if n in pose:
            data.qpos[m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, n)]] = math.radians(pose[n])
    tip = HF.tip_world_from_pose(pose)
    p, y, cl = HF.aim_for_tip(tip)
    for n, d in (("neck_pitch", p), ("neck_yaw", y)):
        data.qpos[m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, n)]] = math.radians(d)
    mujoco.mj_forward(m, data)
    cap = rnd.render_capture(data)
    for cam, cr in cap.items():
        pr = project_point(tip, cr.cam_pos, cr.cam_mat, cr.fovy_deg, 640, 480)
        if not pr["in_frame"]:
            print(pname, cam, "out of frame"); continue
        ix, iy = int(pr["u"]), int(pr["v"])
        row = {}
        for r in (6, 10, 16, 24):
            ys, xs = np.mgrid[max(0,iy-r):min(480,iy+r+1), max(0,ix-r):min(640,ix+r+1)]
            circ = (xs-ix)**2 + (ys-iy)**2 <= r*r
            sg = cr.seg[ys, xs]; dp = cr.depth[ys, xs]
            ownm = np.isin(sg, list(own)) & circ
            two = int(np.count_nonzero(ownm & (np.abs(dp - pr["depth_m"]) <= 0.04)))
            one = int(np.count_nonzero(ownm & (dp <= pr["depth_m"] + 0.04)))
            hand_d = dp[ownm]
            row[r] = (two, one, round(float(hand_d.min()),3) if hand_d.size else None)
        print(pname, cam, "clamped" if cl else "", "tip depth %.3f" % pr["depth_m"],
              "seg@tip", mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, int(cr.seg[iy, ix])),
              "| r:(two-sided, one-sided, nearest hand depth)", row)
rnd.close()
