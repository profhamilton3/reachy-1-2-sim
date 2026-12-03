"""No site is drawn in the default render groups (#243).

The real robot has no 24 mm grey sphere at its gripper tip.  `r_tip` had no
`group`, so it rendered in every camera frame and its pixels carried object type
site in the segmentation buffer.  Sites are bookkeeping points (FK targets), so
every one of them lives in a group MuJoCo does not draw by default.
"""
import math
import os
import sys

import pytest

_ROOT = os.path.join(os.path.dirname(__file__), "..", "..")
for _p in (_ROOT, os.path.join(_ROOT, "native_mujoco"), os.path.join(_ROOT, "src")):
    sys.path.insert(0, _p)

mujoco = pytest.importorskip("mujoco", reason="native MuJoCo not available")

_MODEL = os.path.join(_ROOT, "native_mujoco", "model", "reachy_1_2.xml")
_SCENES = ("FWDCenterLabSivaPool", "FWDCenterLabSivaPoolBlack", "FWDCenterLabSivaPoolRandom",
           "FWDCenterLabSiva", "FWDCenterLabMCC", "tabletop_demo", "tabletop.example",
           "control_panel")


def _drawn_sites(model):
    """Names of the sites whose group is drawn by a default MjvOption."""
    opt = mujoco.MjvOption()
    return [mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_SITE, i) or "#%d" % i
            for i in range(model.nsite) if opt.sitegroup[model.site_group[i]]]


def test_the_robot_model_draws_no_site():
    m = mujoco.MjModel.from_xml_path(_MODEL)
    assert m.nsite >= 2                                   # the sites exist, hidden
    assert _drawn_sites(m) == []


@pytest.mark.parametrize("scene", _SCENES)
def test_no_compiled_scene_draws_a_site(scene):
    from objects import build_scene_model
    from scene_io import load_scene
    m = build_scene_model(load_scene(os.path.join(_ROOT, "scenes", scene + ".yaml")))
    assert _drawn_sites(m) == []


def _seg_object_types(model, data, camera=None):
    r = mujoco.Renderer(model, 240, 320)
    try:
        r.enable_segmentation_rendering()
        r.update_scene(data, camera=camera)               # default MjvOption
        raw = r.render()
        return set(int(t) for t in raw[..., 1].ravel())
    finally:
        r.close()


def test_a_pool_scene_frame_at_board_view_has_no_site_pixel():
    from reachy_ai.motion import gaze
    from simulation_core import SimulationCore
    core = SimulationCore.from_paths(_MODEL, os.path.join(_ROOT, "scenes", "FWDCenterLabSivaPool.yaml"))
    m, d = core.model, core.data
    core.reset()
    for n, v in gaze.BOARD_VIEW.items():
        d.qpos[m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, n)]] = math.radians(v)
    mujoco.mj_forward(m, d)
    for cam in ("left_camera", "right_camera"):
        assert int(mujoco.mjtObj.mjOBJ_SITE) not in _seg_object_types(m, d, cam)


def test_the_check_would_see_a_drawn_site():
    """Guard for the test above: put r_tip back in group 0 and a camera looking
    at it does report object type site."""
    spec = mujoco.MjSpec.from_file(_MODEL)
    spec.site("r_tip").group = 0
    m = spec.compile()
    d = mujoco.MjData(m)
    mujoco.mj_resetData(m, d)
    d.qpos[:] = m.key("home").qpos
    mujoco.mj_forward(m, d)
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.lookat[:] = d.site_xpos[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, "r_tip")]
    cam.distance, cam.azimuth, cam.elevation = 0.25, 180.0, -10.0
    assert int(mujoco.mjtObj.mjOBJ_SITE) in _seg_object_types(m, d, cam)
