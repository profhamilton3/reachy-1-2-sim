# Arm placement planning time (#233), 2026-11-28/29

The question was why the live placement of `part221_a` from r2c2 to r1c1 timed out at the 300 s
`REACHY_PANEL_PLACE_DEADLINE`. In the #231 run (`../2026-11-28-disposition-live/`) it timed out in the pre-move phase "planning and
checking the whole placement", both on `/tasks` and through the disposition consumer. Here that phase is timed in parts, and the
results are compared across scenes, commits and runtimes.

- Branch `fix/233-arm-planning-timeout` from `main` at `cfa5806` (`raw/git_sha.txt`, `live/00_git_*`).
- Host: Apple M2 (8 cores), macOS arm64, `/usr/local/bin/python3` 3.14.0, numpy 2.3.5, scipy 1.17.1.
- Container: the image `reachy-1-2-sim:latest` (linux/amd64, ROS 2 Foxy). Docker Desktop runs it on an arm64 VM under
  **Rosetta 2**: `/proc/1/maps` maps rosetta and `/proc/cpuinfo` reports `VirtualApple`. Python 3.8.10, numpy 1.24.4,
  scipy 1.10.1. `web/` and `src/` are bind-mounted, so the container ran this branch's code without a rebuild.
- Host load varied a lot, because another project's jobs ran on the same machine for part of the time. Every number below
  carries the host load average (`uptime`) at the time. In the container JSONs, `loadavg` is the VM's own figure, not the
  host's.

## The tool

`python -m tools.plan_timing` (new, `tools/plan_timing/__main__.py`) makes the call the motion worker makes before any motion
(`web/motion_worker.py` `_crane_preflight` for a `place_on_cell` job):

1. `SceneModel.from_yaml` and `update_poses` from the live poses (here from truth.v1: `08a_truth_before.json` of the #231 run);
2. a `CartesianPlanner`;
3. `side_grasp_live.plan_place_choice`, which plans both the side-on grasp and the crane.

It changes nothing in the planner. It wraps named functions with timers: IK and FK (leaves), scene build, the box-hand whole-arm
preflight, the collision and clearance checks, segment distance, the plan checks, the side candidates and each grasp's total.
Bucket times are inclusive, and `ik_fk_inside_s` says how much IK a bucket contains.

There are two arms:

- `--arm host` is the host mirror of the server's IK (`tests/unit/host_ik_arm.py`), solved in-process.
- `--arm sdk` is `ReachySDK(...).r_arm`, so every IK and FK is a gRPC call to the SDK server, as in the live worker.

`PLAN_TIMING_REPO` points the tool at another checkout. Each run writes one `raw/*.json`.

## Timings of the planning call (`plan_place_choice`, PART221 r2c2 -> r1c1 unless noted)

Every run chose the same plan: side-on, margin 0.96 mm (`pad_route`, `r_wrist_roll`). The crane was refused in milliseconds ("a
cylinder; the crane pick closes on two flat faces"). The plan record of each fixed run is byte-equal to the one before the fix
(`t05` vs `t06` vs `t01b`).

| run | where | code | scene, object | IK | host load | wall s | IK s (1617 calls) | checks s | clearance s |
|---|---|---|---|---|---|---|---|---|---|
| `t02` | host | main | Siva + part221_a only (pool dropped, 28 scene objects) | host | ~2.5 | **28.0** | 13.3 | 12.4 | 5.4 |
| `t04` | host | 970ab3c (before #219) | Pool of that commit, pool_cyl_1 (37 objects) | host | ~2.5 | **35.1** | 13.2 | 19.8 | 10.7 |
| `t03` | host | main | Pool, pool_cyl_1 (53 objects) | host | ~2.5 | **48.7** | 13.2 | 33.5 | 20.3 |
| `t01b` | host | main | Pool, part221_a | host | ~2.4 | **49.0** | 13.1 | 33.7 | 20.1 |
| `c01` | container | main | Pool, part221_a | host | ~4 | **107.6** | 27.1 | 72.5 | 40.3 |
| `c02` | container | main | Pool, part221_a | **SDK** | ~4 | **130.8** | 46.2 | 75.7 | 41.7 |
| live 1 | container panel, `/tasks` | main | Pool, part221_a | SDK | ~2-5 | **139.8** (log) | - | - | - |
| `t05` | host | main | Pool, part221_a | host | 62 | 165.6 (CPU 70.5) | 48.2 | 110.0 | 65.4 |
| `t06` | host | **fix** | Pool, part221_a | host | 62 -> 96 | 88.2 (CPU **36.3**) | 46.0 | 34.8 | 12.6 |
| `c03` | container | fix | Pool, part221_a | SDK | 94 -> 37 | 297.9 | **243.2** | 31.9 | 10.9 |
| `c04` | container | fix | Pool, part221_a | SDK | 34 -> 17 | 134.5 (CPU 192.4) | 84.1 | 33.3 | 11.4 |
| `c05` | container | fix + `OPENBLAS_NUM_THREADS=1` (client) | Pool, part221_a | SDK | 15 -> 10 | **104.8** (CPU **44.3**) | 65.4 | 33.4 | 11.7 |
| live 2 | container panel, disposition consumer | fix | Pool, part221_a | SDK | 8-14 | **113.0** (log) | - | - | - |

"Checks" is the sum of `check_crane_plan`, `check_place`, `check_side_extras` and `_dest_extras`. The clearance and whole-arm
preflight work runs inside them. `t01` (92.2 s) is the same as `t01b` but under cProfile, so its time is profiler overhead.
It is kept for its call counts: `obb_separation` 168,797 calls, of which 125,120 came from `hand_clearance` (920 hand samples x 4
hand boxes x 34 other bodies), and `segment_object_distance` 143,736 calls (`scripts/callers.py`).

Scene build is under 0.5 s everywhere (0.1 s on the host).

### Reading the comparisons (one change at a time)

- **PART bodies, host:** same request (pool_cyl_1, a 45.7 x 71.1 mm cylinder, near PART221's 49 x 70 mm), before vs after
  #219: 35.1 -> 48.7 s (+39 %). IK is unchanged (13.2 s). The checks grew 19.8 -> 33.5 s and the clearance work doubled
  (10.7 -> 20.3 s; segment-distance calls 81,840 -> 143,536). That growth is linear in the number of bodies: each check measures
  every hand pose against every body, and the 16 PART bodies are parked about 1 m away on the floor.
- **Moved part's geometry:** `t03` pool_cyl_1 vs `t01b` part221_a in the same scene: 48.7 vs 49.0 s. A compound PART is one
  bounding box in these checks (`awareness.object_sdf`, `grasp_alignment.object_box`), so its 16-box geometry costs nothing
  extra.
- **Scene without the pool:** Siva plus the one part: 28.0 s.
- **Emulation:** host 49.0 s vs container 107.6 s with the same in-process IK (x2.2). With IK over gRPC, as live, it is
  130.8 s (x2.7): IK costs 28 ms per call against 8 ms in-process on the host.
- **Load:** the container degrades far more than the host under load. At host load 94 -> 37 the fixed planner took 297.9 s in
  the container, and 243 s of that was IK (150 ms per call). The same fixed code on the host under load 62 -> 96 took 88 s.
- **Idle BLAS threads:** in the container the client process burned 192 s of CPU in a 134.5 s call (`c04`). With
  `OPENBLAS_NUM_THREADS=1` that fell to 44 s, and the wall time to 104.8 s (`c05`). The five OpenBLAS threads of the live
  worker each sat at about 20 % CPU, mostly system time (`live/07_worker_cpu_samples.txt`). A per-thread `/proc` sample over 10 s at
  about 01:05: the main thread used 825 user and 33 system ticks; five threads used 48-60 user and 146-178 system ticks each. This was measured for the client only; the SDK server was not changed.
- **Native Mac panel: not run.** The host Python has no `grpcio` or `reachy_sdk`, so the panel and the worker cannot run
  natively today. The planner itself was run natively (the `t*` rows).

## Live runs (`live/`)

Both runs used the native MuJoCo server plus the container, scene `FWDCenterLabSivaPool`, `REACHY_PANEL_EXECUTOR=1`
(`live/01_start_command.txt`), with part221_a placed on r2c2 through the simulator's `place_object`. The panel's log lines now
reach `/var/log/supervisor/camera_web_server.log` with UTC millisecond stamps (`container_logs_run*/`), so each phase is timed
from the log.

**Run 1, `/tasks`, before the fix** (`04_`..`09_`, `container_logs_run1/`, host load about 2-5):

| phase start (UTC) | phase |
|---|---|
| 01:03:10.244 | connecting to the arm |
| 01:03:12.151 | planning and checking the whole placement |
| 01:05:31.914 | grasp side-on chosen (margin 1.0 mm), so planning took **139.8 s** |
| 01:05:32 -> 01:08:09.5 | the flight: pick, carry, set-down at r1c1 (157.6 s) |
| 01:08:09.520 | stopped: "the grip did not let go: 0.5 N still on part221_a with the hand open to -46 deg" |

The job ran 299.3 s and was ended by the release check, 0.7 s before the deadline would have fired. The part sits on r1c1,
0.6 mm from the centre. The arm was left beside it, and the panel asked for a simulator reset.

**Run 2, the disposition consumer, with the fix** (`13_`..`19_`, `container_logs_run2/`, `outcomes/`; restarted stack, host
load 8-14):

- Twin block: PART221-A got a real twin, feasible to all three bins.
- Plan: `mode: arm`, `bin_cell: r1c1`, grade correct.
- Confirm arm, then:

| phase start (UTC) | phase |
|---|---|
| 01:36:36.216 | connecting to the arm |
| 01:36:38.152 | planning |
| 01:38:31.132 | side-on chosen (margin 1.0 mm), so planning took **113.0 s** |
| 01:38:31 -> 01:40:53.96 | the flight (142.8 s): the same pick, carry and set-down, 0.6 mm from the r1c1 centre |
| 01:40:53.959 | stopped: the same release refusal, 0.5 N at -46 deg |
| 01:40:55.121 | log line `disposition outcome: request=live-14_PART221-A_accept ... placed=False by=None arm_feasible=True` |

- The job ran 257.7 s, under the deadline. No timeout.
- Outcome (`outcomes/disposition_outcome_live-14_...json`): `placed: false`, `placed_by: null`, `arm_feasible: true`,
  `operator_move_offered: true`, `final_pose.cell: r1c1`.
- The operator move was offered and **not** taken.

**Result: the PART221 accept -> r1c1 arm placement still does not complete live.** It no longer runs out of time in planning;
it stops at the release. The release threshold and the opening were not changed.

The offline flight of the same pair (`../2026-11-28-disposition-bins/raw/flights_part221_a_from_r2c2.jsonl`) let go with
0.0 N, so the live and offline releases differ. PART220 showed the same symptom at r1c1 offline (0.537 N, #227). This needs its
own issue.

Logs: no tracebacks in the panel, the SDK server or the native server. There was one startup `rclpy` "Failed to create log
directory" in `joint_state_bridge.log` (run 1), restarted by supervisor: the same race #231 saw in another node. The motion
worker stays alive between jobs, as designed. After shutdown (`20_shutdown.log`), nothing listens on 8765, 8080, 6080 or 50051.

## Cause

1. **The 300 s budget covers the whole job, not just the planning.** `PLACE_MOTION_DEADLINE_S` (`web/panel_executor.py`) was
   set at #174 (5808c15, 2026-10-12) for "the lift plus a carry", estimated at about 25 % over a 138-143 s lift, so about
   175 s.
2. **Planning has since grown** to 49 s natively and 131-140 s in the container on a quiet host:
   - the side-on grasp (#180) is planned too: 1617 IK calls, and the box-hand preflight;
   - **#219's 16 PART bodies** made the hand and whole-arm clearance checks about 2x slower (+39 % for the whole call
     natively);
   - **amd64 emulation under Rosetta** costs x2.7, with IK over gRPC.
3. So planning plus the flight (143-158 s) is about 260-300 s on a quiet host. Run 1 ended at 299.3 s.
4. **Under host load the emulated container slows far more than the host,** IK over gRPC most of all (150 ms per call). That
   is what pushed planning alone past 300 s in the #231 run, at load average 20-50.
5. **The worker's 7 % CPU in #231** fits the IK phase: `side_candidates` waits on IK RPCs, which the SDK server computes. It
   was not a stall. In run 1 the same worker went to about 1.2 cores once the checks started.

So the largest factor is emulation. Its load sensitivity is what turns a tight budget into a timeout. The PART geometry did
make a check much slower, and that check is fixed here without loosening it.

## Fix in this branch (nothing is loosened; the deadline is unchanged)

- **Exact early-outs:**
  - `grasp_alignment.separation_lower_bounds`, used in `side_grasp_live.hand_clearance` and
    `grasp_alignment.carried_clearance`;
  - `side_grasp_live.arm_link_candidates`, used in the box-hand whole-arm preflight (`BoxHandPlanner.check_arm_path`).

  A pair is skipped only when a proven lower bound already rules it out against the running worst:
  - **Boxes:** some face axis carries at least |t|/sqrt(3) of the centre offset, so `obb_separation >= |t|/sqrt(3) - |h_a|
    - |h_b|`.
  - **Capsule vs object:** the SDF is at least `|p - c| - R` for a solid inside a ball of radius R, so the capsule distance is
    at least `dist(c, segment) - R - r`.

  A 1e-9 m slack absorbs rounding. Every reported worst (value, object, sample) is identical to the exhaustive loop's.
  `tests/unit/test_clearance_early_out.py` proves the bounds on random boxes, cylinders and compounds, and compares each check
  with a copy of the exhaustive loop.

  Effect:

  | where | before | after |
  |---|---|---|
  | host, same load, call CPU | 70.5 s | 36.3 s |
  | host, same load, checks | 110 s | 35 s |
  | host, same load, segment-distance calls | 143,736 | 35,004 |
  | container, checks | 75.7 s | 33.3 s |
  | live planning | 139.8 s | 113.0 s |
- **Panel logging:** `web/camera_server.configure_logging()` sends `reachy12.panel.*` and `panel.*` INFO lines to stderr,
  which supervisor writes to the container log (UTC, ms). `REACHY_PANEL_LOG_LEVEL` overrides the level.
- **`tools/plan_timing`** (above) and its name-consistency test.

## Proposed, not done here (the emulation)

1. **A linux/arm64 image of the same base.** Ubuntu 20.04 with ROS 2 Foxy publishes arm64 binaries. The planner would then run
   at about host-native speed: 35-49 s here, not measured in an arm64 container. CLAUDE.md keeps the container on its known
   base until a migration is approved, so this needs its own issue.
2. **Or plan natively.** Move `plan_place_choice` out of the container, for example into a host-side service next to the
   native MuJoCo server. The host's MuJoCo Python has no `grpcio` or `reachy_sdk`, so the panel cannot simply run there.
3. **Mitigation, measured on the client only:** `OPENBLAS_NUM_THREADS=1` for the motion worker, and probably the SDK server,
   which does the IK. It cut the call's CPU from 192 s to 44 s and its wall time from 134.5 s to 104.8 s. Its effect on the
   server's IK was not measured.
4. **rviz2 takes 1.1-2.3 cores** in the container (software GL in Xvfb) and competes with the planner. A headless profile
   without rviz for planning runs would also help.

Even with all of this, the 300 s covers planning plus a 143-158 s flight plus the withdrawal and return to PRESENT. The
withdrawal was not reached live, so its duration is not known. Planning is now 113 s on a quiet host, which leaves about 30 s
for it. Under load that is not enough. That argues for the emulation fix above, not a longer deadline.

## Tests

- New tests:
  - `test_clearance_early_out` (10);
  - `test_camera_server_logging` (3);
  - `test_plan_timing_tool` (1).
- Targeted (the 14 files touching the changed modules): 266 passed. The 2 failures are the known #223 tests in
  `test_panel_routes`.
- Full suite (`/usr/local/bin/python3 -m pytest tests`, 45 min): **3900 passed, 7 skipped, 2 failed**. Both failures are
  #223 (`test_explicit_command_proposes_then_confirms_without_motion`, `test_duplicate_confirmation_is_refused`), the same two
  #231 reported.

## Not tested

- An arm64 container. A native panel (no gRPC on the host).
- The SDK server with `OPENBLAS_NUM_THREADS=1`.
- The rework and reject bins live.
- The withdrawal and return phases live: both live runs stopped at the release.
- A real Python 3.8 run of the new tests: only the container harness ran the changed planner code under 3.8. That ran
  `plan_place_choice`, not pytest.

## Files

- `raw/`: one JSON per timing run, plus `git_sha.txt` and the load samples.
- `live/`: the live runs, the logs, the outcome and the CPU samples.
- `scripts/`:
  - `host_queue.sh`: the serial host runs `t02`-`t04`;
  - `callers.py`: the cProfile caller breakdown;
  - `ik_probe.py`: the IK RPC latency probe;
  - the live helpers are `../2026-11-28-disposition-live/scripts/`.

Host paths are replaced with `<repo>`, `<home>` and `<scratch>`; nothing else in the raw output was changed.
