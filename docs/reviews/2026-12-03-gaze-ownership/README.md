# Live check: gaze ownership (#269, #268), 2026-12-03

Branch `feat/269-268-gaze`, FWDCenterLabSivaPool, `REACHY_PANEL_EXECUTOR=1`, image built from the worktree, nothing else running.
Jobs, each confirmed through `/tasks` (`live_task.py`): wave, point at r2c2, rest your arm, look at r3c1, look at NSF-BLK90-H, look at the board.
Raw records (execution evidence, image paths dropped): `live_run.json`. The JPEGs stayed in the container and are not committed.

| job | follower | mode | phase confirmations (tip in both frames, not hidden) |
|---|---|---|---|
| wave | yes | hold | 6 of 6 wave apexes |
| point at r2c2 | yes | track | 2 of 2 (approach, finished) |
| rest your arm | yes | track (clamped at the end, tip below the neck's reach) | 5 of 5 |
| look at r3c1 / NSF-BLK90-H / the board | none | n/a | n/a |

The three look jobs wrote `neck_roll/pitch/yaw` only (`look_at.joints_written`), the arm was not commanded, and the head ended at pitch/yaw 51.7/13.6, 63.5/45.6 and 64.8/0.3.
