# Head follows the arm, live check (#215), 2026-11-29

Simulator only; nothing ran on the robot. Stack: native MuJoCo server (macOS arm64, `mjpython`) plus the
linux/arm64 compatibility image built from this branch (`docker compose build`). Scene `FWDCenterLabSivaPool`,
`REACHY_PANEL_EXECUTOR=1` (`live/01_start_command.txt`). Host: Apple M2; load average 2 to 7 during the runs
(`live/*loadavg*.txt`). Times are UTC. Host paths are replaced with `<repo>`, `<home>` and `<scratch>`.

The tasks were typed into the panel's own `/tasks` endpoint and confirmed as the page does
(`scripts/live_task.py`). The part was put on r2c2 with the simulator's `place_object`, the same message the page
sends (`scripts/ws_lib.py`). The switch was set through `POST /head-follow` (`scripts/set_head_follow.py`).
All per-phase records of all runs are collected in `phase_records.json`. The stereo pairs are in `run*_artifacts/`.

## Runs

| Run | Code | Task | Head follow | Result |
|---|---|---|---|---|
| 1 | `b614e58` | WAVE (`04_`) | on | completed, back at PRESENT, board unchanged. **Zoom OUT was refused**: see finding 1 |
| 2 | `b614e58` + the camera-port fix | WAVE (`07_`) | on | completed; zoom OUT set and restored |
| 2 | same | PART221 r2c2 -> r1c1 (`11_`) | on | picked, carried, set down 0.7 mm from the centre; **release refused at 0.54 N** (#236) |
| 3 | same | PART221 r2c2 -> r1c1 (`19_`) | **off** (control) | set down 1.6 mm from the centre; **release refused at 0.59 N** (#236) |
| 4 | `ef31192` (final) | WAVE (`24_`) | on | completed; 6 of 6 apexes in both frames, not hidden |
| 4 | same | PART221 r2c2 -> r1c1 (`27_`) | on | set down 0.5 mm from the centre; **release refused at 0.69 N** (#236); 5 of 5 phases reached in both frames, not hidden |

Each failed placement left the arm beside the part ("the simulator needs a reset"). The stack was restarted
before the next run.

## Run 4, the final code: per-phase records

Zoom OUT (fov_y 98.1 deg) for every capture. "Error" is the truth projection (the simulator's own camera)
minus the `gaze` prediction with the OUT intrinsics, in pixels, worst over the two eyes and both axes.

| Job | Phase | Follow state | In both frames | Hidden | Error | Capture lag |
|---|---|---|---|---|---|---|
| WAVE | apex A, B, A, B, A, B | holding (one gaze, margin 208 px) | yes x6 | no x6 | <= 0.34 px | 46-90 ms |
| place | approach | clamped (neck pitch at its limit) | yes | no | 0.17 px | 87 ms |
| place | close | clamped | yes | no | 0.10 px | 63 ms |
| place | lift | tracking | yes | no | 0.10 px | 109 ms |
| place | transport | clamped | yes | no | 0.32 px | 110 ms |
| place | release | clamped | yes | no | 0.30 px | 68 ms |
| place | withdrawal | not reached: the release was refused (#236) | | | | |

- The follower thread was joined at the end of every job; no follower errors. The zoom was restored to ZERO by
  homing, 0.5 s after the last confirmation.
- "clamped" is the reported "tip outside the gaze's reach": the near board rows need more neck pitch than its
  travel (+64 deg), as recorded on #215. The tip was still in both frames.
- At close, lift and transport, the tip is inside the held cylinder. It grades "not hidden" because the part's
  surface is less than `CONFIRM_DEPTH_TOL_M` (4 cm) in front of the tip, and `nearest_occluder` names the part
  where it is closer than that. The grade answers "is anything other than the hand in front of the tip by more
  than 4 cm", not "can a pad be seen".

## Findings during the check, fixed in `ef31192`

1. **Zoom was refused live (run 1).** The worker's `ReachySDK` used the SDK's default camera port 50057 (the
   robot's separate camera server). The fake server serves cameras on the joints' port. The worker now passes
   `camera_port`; the SDK opens no image stream until a frame is read.
2. **A visible site was graded as the world (run 2).** The model's `r_tip` site has no group, so every camera
   frame shows a 24 mm grey sphere at the tip, and segmentation mapped its site id through `geom_bodyid`. The
   label mapping now uses the object type (this also fixes the periodic R12-601 channel). The capture's depth and
   segmentation are rendered with sites hidden; the JPEG is unchanged. The model is not changed here: #243.
3. **The grading rule.** The first rule wanted a hand surface at the tip's depth; the tip is a point in the open
   jaw, so it called visible hands hidden (approach graded hidden with the board in plain view between the
   fingers, `run2_artifacts/*_00_approach_left.jpg`). It is now line of sight: a window pixel sees the tip when it
   is the hand, or nothing is in front of the tip by more than the tolerance.
   `scripts/hidden_rule_measure.py` is the offline measurement that also showed the window must be metric, not
   in pixels (it compares the earlier two rules; it predates the final rule).
4. **The release capture raced the zoom restore (run 2).** The job halted right after the release, the zoom was
   restored first, and the capture was at ZERO and compared with the OUT prediction. The restore now waits 0.5 s
   after the last confirmation, and each capture is compared with the prediction for the zoom it rendered at.
5. **The switch's reason** said "default on" after the operator switched it off (run 3, `16_`). Fixed.

## Not shown here

- The withdrawal confirmation was not recorded live: no placement got past the release. The release refusal is
  #236 (the fixed thumb resting at about the 0.5 N threshold, hand geometry #210). It reproduced with head follow
  OFF (run 3), so head follow does not cause it. The threshold was not touched.
- The MuJoCo log on the host warned "ARB_clip_control unavailable while mjDEPTH_ZEROFAR requested, depth accuracy
  will be limited" during the offline depth renders of the test suite. The live grades above are consistent with
  the images, but depth precision on this GL path was not measured.
