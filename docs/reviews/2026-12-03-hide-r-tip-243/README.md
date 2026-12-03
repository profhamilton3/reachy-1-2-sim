# #243: hide the r_tip site

`native_mujoco/model/reachy_1_2.xml`: `r_tip` gets `group="4"` (as `l_tip`). `native_mujoco/renderer.py` is unchanged: the audit found no site reaching the RGB or segmentation passes.

## Site audit (2026-12-03)

Method: `grep` for `<site`, `site name`, `sitegroup` in `native_mujoco/`, `scenes/`, `tools/`, `src/`, `scripts/`; then compiled the robot model and all eight scenes (the three Pool variants, FWDCenterLabSiva, FWDCenterLabMCC, tabletop_demo, tabletop.example, control_panel) and checked every `site_group` against a default `MjvOption` (`tests/unit/test_no_visible_sites.py`).

| site | where | before | action |
|---|---|---|---|
| `r_tip` | `reachy_1_2.xml` (right gripper) | group 0, drawn | **`group="4"`** (this PR) |
| `l_tip` | `reachy_1_2.xml` (left gripper) | group 4 | none |
| scene compiler output (`objects.py`, `scene_compiler.py`) | all eight scenes | emits no `<site>` | none |
| URDFs (`reachy*.urdf`) | not MuJoCo sites | n/a | none |

`camera` elements (`left_camera`, `right_camera`) are not drawn. Segmentation mapping unchanged.

## Frame artifact

`before_after_stereo.png`: Pool scene, head aimed at the right tip, arm at `rig_routes.WAVE_A`, left | right; top row r_tip drawn (the old model), bottom row shipped. `render_before_after.py`, `render_before_after.json`. The sphere sits mostly behind the finger; 86 pixels differ. At `gaze.BOARD_VIEW` the right gripper is not in view, so the Pool-scene board_view test passes before and after (a guard test proves the check can see a drawn site).

## Hashes

No test or code pins the model hash (it is computed at run time: `server.py` `model_sha256`, `summary.py`). Only historical manifests under `docs/reviews/` record the old file hash; they are records and were not touched. Scene hashes do not change (no scene file or compiler output changed).
