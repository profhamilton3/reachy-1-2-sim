# Container checks for #260 items 2 and 5, 2026-12-03

Image `reachy-1-2-sim:latest` = `sha256:72df886938d67ceede53e73f57c2c7ed41b87c6c2c2b666a006e6904af0cece1 arm64` (Docker 29.6.2, arm64 Mac). Python 3.8.10, no MuJoCo, pytest 4.6.9.
Run from the MAIN checkout (`~/reachy-1-2-sim`, main 1a6eaca) mounted read-only at /src, with only the two changed test files
overlaid from this branch (`-v`), copied to /tmp/repo (`git rev-parse --is-inside-work-tree` = true), `PYTHONPATH=/tmp/repo/src`,
`PYTEST_DISABLE_PLUGIN_AUTOLOAD=1`, one pytest process per file.

| file | result |
|---|---|
| test_part_set_scene.py | 85 passed, 56 skipped (MuJoCo not installed) |
| test_nsf_part_set.py | 70 passed, 48 skipped (MuJoCo not installed) |
| test_scene_io.py | 19 passed |
| test_placement.py (Pool scene) | 1 skipped (MuJoCo) |
| test_perception_grade_scene.py (Pool scene) | 18 passed |
| test_measured_masses.py (Pool scene) | 56 passed, 1 skipped (MuJoCo) |

The "ignored by git and visible to docker" check ran for real and passed (`-k ignored_by_git`: 1 passed), so it is not skipped from the main checkout. 
Before the fix the same two files failed in the container: that check (rc 128 from a worktree) and `is_relative_to` (Python 3.8); a third case, `test_the_compiled_text_holds_the_vertices_and_no_path`, imported `objects.py` (which imports mujoco) with no skip; it now skips.
The Pool-scene tests that need MuJoCo cannot run in this image (as on 2026-11-27); they ran on the host.

## Step cost (#260 item 5)

`docs/reviews/2026-11-27-part-set-212/step_cost.py`, "D as committed" line (Pool scene, mj_step only, 1000 settling steps, median of 3 rounds of 1000), MuJoCo 3.11.0, host,
no other stack running (load average about 2, only desktop apps). Three runs: 0.833, 0.832, 0.832 ms/step, ncon=338, noslip=10 (budget 2.0 ms).
Earlier figure: 0.960 ms with another stack running (#259). Before the NSF parts (#212): 0.597 ms, ncon=238. Raw: `step_cost.txt`.
Note: #259 did not record its method; this is the #212 script, the nearest recorded method.
