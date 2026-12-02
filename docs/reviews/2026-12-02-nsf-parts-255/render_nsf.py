"""#255: the NSF parts in the pool, rendered offscreen and in this process.

    python docs/reviews/2026-12-02-nsf-parts-255/render_nsf.py <repo> <out_dir>

No server, no socket, no container.  Writes
  nsf_stereo_left.png / nsf_stereo_right.png  the robot's two cameras, gaze.BOARD_VIEW,
                                               nine of the ten parts on the nine board
                                               cells (one sim step, one scene revision)
  nsf_stereo_pair.png                          the two side by side
  nsf_pool_row_a.png / nsf_pool_row_b.png     free camera over the two parked rows, taken
                                               BEFORE the parts are moved: all ten in the pool
  render_nsf.json                              what was placed and how far it moved
The STL is never read.
"""
import json
import math
import pathlib
import sys

REPO = pathlib.Path(sys.argv[1]).resolve()
OUT = pathlib.Path(sys.argv[2]).resolve()
OUT.mkdir(parents=True, exist_ok=True)
sys.path[:0] = [str(REPO), str(REPO / "native_mujoco"), str(REPO / "src")]

import mujoco                                   # noqa: E402
import numpy as np                              # noqa: E402
from PIL import Image                           # noqa: E402

from placement import cells_from_scene          # noqa: E402
from reachy_ai.motion import gaze               # noqa: E402
from scene_io import load_scene                 # noqa: E402
from simulation_core import SimulationCore      # noqa: E402

SCENE = REPO / "scenes/FWDCenterLabSivaPool.yaml"
BOARD_TOP = 0.740
#: nine parts on the nine cells, far row first; NSF-CYL90-H is left in the pool.
LAYOUT = {
    "r1c1": "NSF-CYL70", "r1c2": "NSF-BLK70", "r1c3": "NSF-TRI70",
    "r2c1": "NSF-CYL70-H", "r2c2": "NSF-BLK70-H", "r2c3": "NSF-TRI90",
    "r3c1": "NSF-CYL90", "r3c2": "NSF-BLK90", "r3c3": "NSF-BLK90-H",
}

doc = load_scene(SCENE)
cells = cells_from_scene(doc)
core = SimulationCore.from_paths(str(REPO / "native_mujoco/model/reachy_1_2.xml"), str(SCENE))
m, d = core.model, core.data
core.reset()
for n, v in gaze.BOARD_VIEW.items():
    d.qpos[m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, n)]] = math.radians(v)
core.controller.sync_targets_to_current(d)

mujoco.mj_forward(m, d)
# the parked rows as the scene starts (all ten NSF parts in the pool), free camera
big = mujoco.Renderer(m, 600, 1000)
for name, (cy, azim) in {"a": (1.35, 90), "b": (-1.35, 90)}.items():
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.lookat[:] = [0.65, cy, 0.04]
    cam.distance, cam.azimuth, cam.elevation = 1.05, azim if cy > 0 else -azim, -55
    big.update_scene(d, camera=cam)
    Image.fromarray(big.render()).save(OUT / f"nsf_pool_row_{name}.png")

body = lambda n: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, n)           # noqa: E731
free = lambda n: int(m.jnt_qposadr[m.body_jntadr[body(n)]])                  # noqa: E731
HEIGHTS = {"70": 0.070, "90": 0.090}
placed = {}
for cell, oid in LAYOUT.items():
    h = HEIGHTS[oid.split("-")[1][-2:]]
    a = free(oid)
    d.qpos[a:a + 3] = [cells[cell].x, cells[cell].y, BOARD_TOP + h / 2]
    d.qpos[a + 3:a + 7] = [1, 0, 0, 0]
    placed[oid] = (cell, [cells[cell].x, cells[cell].y, BOARD_TOP + h / 2])
d.qvel[:] = 0
mujoco.mj_forward(m, d)
for _ in range(int(round(1.5 / m.opt.timestep))):
    core.advance()

moved = {}
for oid, (cell, p0) in placed.items():
    moved[oid] = {"cell": cell, "moved_mm": round(1000 * float(np.linalg.norm(d.xpos[body(oid)] - p0)), 3)}
print("sim time %.2f s, step %d; largest settle %.3f mm" % (d.time, core.step,
      max(v["moved_mm"] for v in moved.values())))

# the robot's cameras: fovy from the measured calibration, as in the other board renders
for cam, fy in (("left_camera", 407.0), ("right_camera", 398.8)):
    m.cam_fovy[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_CAMERA, cam)] = math.degrees(2 * math.atan(240 / fy))
r = mujoco.Renderer(m, 480, 640)
frames = {}
for cam in ("left_camera", "right_camera"):
    r.update_scene(d, camera=cam)                       # same data: one sim step for both
    frames[cam] = r.render().copy()
    Image.fromarray(frames[cam]).save(OUT / f"nsf_stereo_{cam.split('_')[0]}.png")
Image.fromarray(np.hstack([frames["left_camera"], frames["right_camera"]])).save(OUT / "nsf_stereo_pair.png")

(OUT / "render_nsf.json").write_text(json.dumps(
    {"scene": "FWDCenterLabSivaPool.yaml", "sim_time_s": round(float(d.time), 3),
     "head_pose": gaze.BOARD_VIEW, "camera_fovy_source": "measured calibration (407.0 / 398.8 px)",
     "on_board": moved,
     "left_in_pool": ["NSF-CYL90-H"]}, indent=1, sort_keys=True) + "\n")
