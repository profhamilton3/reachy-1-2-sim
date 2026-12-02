# sim #255: Willis's NSF part set — evidence (2026-12-02)

Environment: macOS arm64 (Apple Silicon), Python 3.14.0, MuJoCo 3.11.0. **Everything here ran in-process on the host: no native server, no compatibility stack, no container.** Docker was not run for this change.

| File | What it is |
|---|---|
| `nsf_stereo_pair.png` (`nsf_stereo_left.png`, `nsf_stereo_right.png`) | The robot's `left_camera` and `right_camera`, head at `gaze.BOARD_VIEW`, measured fovy (407.0 / 398.8 px), arm at REST. Nine of the ten NSF parts on the nine board cells after 1.5 s of simulation, both frames from the same state. Far row first, left to right as seen: NSF-CYL70, NSF-BLK70, NSF-TRI70 / NSF-CYL70-H, NSF-BLK70-H, NSF-TRI90 / NSF-CYL90, NSF-BLK90, NSF-BLK90-H. Violet = cylinders, teal = blocks, magenta = prisms (all **provisional**). NSF-CYL90-H stays in the pool. |
| `nsf_pool_row_a.png`, `nsf_pool_row_b.png` | A free camera over the two parked rows as the scene starts: six blocks and prisms at y = +1.35 m (with the PART pieces behind them) and four cylinders at y = −1.35 m. |
| `render_nsf.py` → `render_nsf.json` | Makes the five images; `render_nsf.json` lists where each part was put and how far it moved in 1.5 s (≤ 0.18 mm). |
| `prism_floor_contact.py` → `.txt` | Why the prisms' corners are cut 0.3 mm: a plain triangle gets two contacts against the floor plane and creeps; six corners get three and rest. |

Regenerate: `PYTHONPATH=src:native_mujoco:. python3 docs/reviews/2026-12-02-nsf-parts-255/render_nsf.py . docs/reviews/2026-12-02-nsf-parts-255`.

The shadows in the camera frames are the renderer's; the dark band at the bottom is the robot's torso. The holed parts show their Ø30 bore.

No STL or STEP file was read to make any of this; the STL's SHA-256 was computed, nothing else.
