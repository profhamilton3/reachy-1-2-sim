"""Before/after stereo pair of the right gripper area, Pool scene (#243).

    PYTHONPATH=src python3 render_before_after.py <repo> <out_dir>

Head aimed at the right gripper tip with head_follow.aim_for_tip, the arm at
rig_routes.WAVE_A, cameras at the measured calibration fovy.  "before" is the
same model with r_tip put back in group 0 (what shipped until this PR);
"after" is the shipped model.  Default MjvOption in both.
"""
import json, math, pathlib, sys
REPO = pathlib.Path(sys.argv[1]).resolve(); OUT = pathlib.Path(sys.argv[2]).resolve()
sys.path[:0] = [str(REPO), str(REPO / "native_mujoco"), str(REPO / "src")]
import mujoco, numpy as np                                     # noqa: E402
from PIL import Image, ImageDraw                               # noqa: E402
from objects import build_scene_model_xml                      # noqa: E402
from reachy_ai.motion import head_follow as HF, rig_routes as R  # noqa: E402
from scene_io import load_scene                                # noqa: E402

MODEL = REPO / "native_mujoco/model/reachy_1_2.xml"
xml = build_scene_model_xml(load_scene(REPO / "scenes/FWDCenterLabSivaPool.yaml"), str(MODEL))

def frames(hidden):
    spec = mujoco.MjSpec.from_string(xml) if hasattr(mujoco.MjSpec, "from_string") else None
    spec.site("r_tip").group = 4 if hidden else 0
    m = spec.compile(); d = mujoco.MjData(m)
    mujoco.mj_resetData(m, d); d.qpos[:] = m.key("home").qpos
    tip = HF.tip_world_from_pose(R.WAVE_A); p, y, _ = HF.aim_for_tip(tip)
    for n in HF.K.R_ARM_JOINTS + ["r_gripper"]:
        d.qpos[m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, n)]] = math.radians(R.WAVE_A[n])
    for n, v in (("neck_pitch", p), ("neck_yaw", y)):
        d.qpos[m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, n)]] = math.radians(v)
    mujoco.mj_forward(m, d)
    for cam, fy in (("left_camera", 407.0), ("right_camera", 398.8)):
        m.cam_fovy[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_CAMERA, cam)] = math.degrees(2 * math.atan(240 / fy))
    r = mujoco.Renderer(m, 480, 640); out = {}
    for cam in ("left_camera", "right_camera"):
        r.update_scene(d, camera=cam); out[cam] = r.render().copy()
    r.close(); return np.hstack([out["left_camera"], out["right_camera"]])

before, after = frames(False), frames(True)
rows = []
for img, lab in ((before, "BEFORE (r_tip drawn)"), (after, "AFTER (r_tip group 4)")):
    im = Image.fromarray(img); ImageDraw.Draw(im).text((8, 8), lab + "  left | right", fill=(255, 255, 0)); rows.append(np.array(im))
OUT.mkdir(parents=True, exist_ok=True)
Image.fromarray(np.vstack(rows)).save(OUT / "before_after_stereo.png")
diff = np.abs(before.astype(int) - after.astype(int)).sum(2) > 30
(OUT / "render_before_after.json").write_text(json.dumps(
    {"scene": "FWDCenterLabSivaPool.yaml", "arm_pose": "rig_routes.WAVE_A", "differing_pixels": int(diff.sum())}, indent=1) + "\n")
print("differing pixels:", int(diff.sum()))
