# Disposition bins: which board cells hold accept / reject / rework (sim #216) — 2026-11-28

Environment: macOS arm64, Python 3.14.0 (`/usr/local/bin/python3`, no venv), MuJoCo 3.11.0.
Code: `c6b8ab4c9ef17eea76b447574613a5836fe48430` (`feat/disposition-consumer`, nothing of this work committed).
Runs started 2026-11-28 21:52:06Z (final runs); finished 22:13Z.
**Offline only**: `tools.place_sweep` planning plus `tools.place_sweep.fly` physics against the simulator's MuJoCo model through the host mirror of its IK. No server, SDK, bridge, Docker, panel or robot was touched. No threshold or limit was changed.

## Chosen mapping

| Contract destination | Decision | Cell | Why |
|---|---|---|---|
| `left_tray` | accept (PART221) | **r1c1** | PART221 places completely (6 of 6); the left-most column (y = +0.152 m); exactly the pair the PART review flew (`2026-11-27-part-grasps`, r2c2 -> r1c1), reproduced. |
| `right_tray` | reject (PART210, PART211) | **r1c2** | PART221 6 of 6; also PART220 6 of 6; the most "right" of the three passing cells that remain (y = 0). |
| `rework_tray` | rework (PART220) | **r2c1** | PART221 6 of 6 **and** PART220 6 of 6; the largest set-down joint margin of the passing cells (16.2 deg for 221). PART220 is the part that goes here, and it does not complete at r1c1. |

`{left_tray: r1c1, right_tray: r1c2, rework_tray: r2c1}` (cell ids `cell_r1c1`, `cell_r1c2`, `cell_r2c1` in the scene).

Remeasure (blocks PART110-121) has no bin. All three cells satisfy criterion (a) for PART221, so a pickable accept-class design reaches every bin.

## Protocol

Fixed before the runs.
- Scene `scenes/FWDCenterLabSivaPool.yaml`. Its board starts **empty**; every PART object is parked off the board (blocks at y = +1.15, cylinders at y = -1.15). So "the part's start cell" is the one the previous part review used for the side-on grasp: **r2c2** (`fly_grasps.py` `PRIMARY["side"]`, the validated #180 origin). Yaw 0, the part upright at the cell centre.
- Reachable cells: all nine. None of them carries `no-right-arm` in this scene (`reachable_cells()` returns r1c1..r3c3; `grep no-right-arm scenes/` finds only comments in `FWDCenterLabMCC.yaml`).
- Objects: `part221_a` (the arm-pickable design: tall holed cylinder, `compound`, envelope = cylinder) and `part220_a` (tall solid cylinder). Both grasped side-on (`--grasp side`).
- "Placed completely" = the 6 executor criteria of #174, all true: `placed_on_target`, `retained_height`, `slip_within_resolution`, `clean_placement`, `clean_withdrawal`, `returned_to_present`. That needs a physics flight; the `place_sweep` CLI itself is planning/preflight only, so both are recorded.
- Scope: **r2c2 -> each of the other 8 cells**, not all 72 ordered pairs. At about 110 s per pair per planning job (6 processes, first attempt), the 144 pairs for two objects were about 45 min of planning alone, and a physics flight is 3-7 minutes each; that is over the 40 min budget. The full CLI sweep was started once and stopped after 5 pairs (all FEASIBLE) for that reason; `raw/aborted_first_attempt_preflight.log` is from a second, killed attempt (see Run notes). The extension "from every origin" was not run.

## Commands (run from the repo root)

```
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1

# 1. Preflight: `python -m tools.place_sweep --grasp side`, restricted to one origin
#    (sweep_from.py calls the CLI's own sweep_one / report / reachable_cells)
/usr/local/bin/python3 docs/reviews/2026-11-28-disposition-bins/sweep_from.py --origin r2c2 \
  --objects part221_a,part220_a --out docs/reviews/2026-11-28-disposition-bins/raw/preflight_side_from_r2c2.md \
  --json docs/reviews/2026-11-28-disposition-bins/raw/preflight_side_from_r2c2.json --sha c6b8ab4 --procs 4

# 2. Physics flights through the existing harness (docs/reviews/2026-10-19-side-on-grasp-180/fly_batch.py, unchanged)
python3 docs/reviews/2026-11-28-disposition-bins/make_jobs.py part221_a r2c2 > raw/jobs_part221_a_from_r2c2.json   # likewise part220_a
/usr/local/bin/python3 docs/reviews/2026-10-19-side-on-grasp-180/fly_batch.py raw/jobs_part221_a_from_r2c2.json raw/flights_part221_a_from_r2c2.jsonl --procs 4
/usr/local/bin/python3 docs/reviews/2026-10-19-side-on-grasp-180/fly_batch.py raw/jobs_part220_a_from_r2c2.json raw/flights_part220_a_from_r2c2.jsonl --procs 4

# 3. Supplementary: the other two bins occupied (raw/jobs_neighbours.json: part221_b / part220_b upright on them)
/usr/local/bin/python3 docs/reviews/2026-10-19-side-on-grasp-180/fly_batch.py raw/jobs_neighbours.json raw/flights_neighbours.jsonl --procs 4

# 4. The tables
/usr/local/bin/python3 docs/reviews/2026-11-28-disposition-bins/summarise.py   # -> results_table.md
```

Run times (wall, with another project's test suite loading the machine at the same time, load average about 90 on 8 cores, so they are upper bounds): preflight 16 jobs, 13 min 20 s; PART221 flights 8, 12 min 6 s; PART220 flights 8, 4 min 46 s; neighbour flights 4, 3 min 17 s.

Files: `raw/` holds the JSON/JSONL rows, the markdown report the CLI formatter wrote (`raw/preflight_side_from_r2c2.md`), the job lists, the logs (with the `time` output) and `git_sha.txt`; `results_table.md` is generated from them.

## Per-cell evidence

`margin` is `place_sweep`'s plan margin (smallest of its terms; here the `pad_route` term, 0.96 mm, binds nearly everywhere). Because it ties across cells, the flight's own set-down joint margin (`setdown_margin.min_deg`: how far the tightest joint is from its stop at the set-down pose) is the secondary measure. Grip N is the grip force read after the hand opened, against `release_force_n` = 0.5 N.

| Cell | PART221 preflight margin | PART221 flight (6 criteria) | err / drag mm | set-down margin deg | PART220 flight | PART220 grip N after open | Tagged `no-right-arm`? |
|---|---|---|---|---|---|---|---|
| r1c1 | 0.96 mm (pad_route) | **all 6** | 0.91 / 1.12 | 10.3 (r_arm_yaw) | FAILED clean_placement, clean_withdrawal, returned_to_present | 0.54 | no |
| r1c2 | 0.96 mm (pad_route) | **all 6** | 1.08 / 1.16 | 15.2 (r_wrist_roll) | **all 6** | 0.00 | no |
| r1c3 | **0.00 mm (joints)**, `r_wrist_pitch` on its stop | **all 6** | 1.39 / 0.45 | 5.1 | FAILED: object did not follow the lift (hand up 2 cm, object 0.9 mm) | 0.00 | no |
| r2c1 | 0.96 mm (pad_route) | **all 6** | 0.85 / 0.97 | 16.2 (r_shoulder_roll) | **all 6** | 0.00 | no |
| r2c2 | start cell | | | | | | no |
| r2c3 | 0.96 mm (pad_route) | FAILED placed_on_target (154 mm off), clean_placement, clean_withdrawal, returned_to_present: grip 0.6 N did not let go | | 25.5 | **all 6** | 0.00 | no |
| r3c1 | refused at the destination: no level set-down pose | not flown | | | refused at the destination: same | | no |
| r3c2 | 0.96 mm (pad_route) | FAILED clean_placement, clean_withdrawal, returned_to_present: grip 0.7 N | 0.52 / 0.88 | 23.0 | FAILED same: grip 0.55 N | 0.55 | no |
| r3c3 | 0.96 mm (pad_route) | FAILED same: grip 0.65 N | 1.01 / 0.98 | 22.8 | FAILED same: grip 0.52 N | 0.52 | no |

Full tables: `results_table.md`. Notes:

- **PART221 completes at four cells**: r1c1, r1c2, r1c3, r2c1. The other reachable cells fail on the release-force rule (r2c3, r3c2, r3c3: grip 0.60-0.69 N at the plan's opening; r2c3 also left the part 154 mm from the target) or have no level set-down pose (r3c1). Nothing relevant was changed.
- **PART220 reproduces the PART review**: r2c2 -> r1c1 places on target (0.70 mm) and then halts with 0.537 N (identical to the 0.5368 N of `2026-11-27-part-grasps`). It **completes at r1c2, r2c1 and r2c3**, which that review did not try. As that review said, readings sit either side of 0.5 N on one flight each; this is not evidence that the solid part is intrinsically harder to release. The 0.5 N threshold is unchanged.
- **r1c3 is passed over** although PART221 completes there: its plan margin is 0.00 mm (`r_wrist_pitch` on its limit), its set-down joint margin is the smallest (5.1 deg), and PART220's lift to it failed.
- **Choosing three from four.** r1c1, r1c2, r2c1 tie at 0.96 mm preflight margin and beat r1c3 on joint margin. They are the three largest set-down margins among the four passing cells (10.3, 15.2, 16.2 vs 5.1 deg). Criterion (e) would favour r1c3 for spread; criterion (d) ranks first. r2c2, the start cell, is left free. No cell of the scene is the start cell of any part (they are parked off the board).
- **Labels.** Accept is r1c1 because only PART221 goes there and it completes (and it is the pair already flown in the PART review). Rework needs PART220, so it takes a cell where PART220 completes: r2c1 (largest margin) rather than r1c1. Reject takes r1c2. Left/right follows y: r1c1 is the left-most.
- **Supplementary, bins occupied.** With the other two bins holding upright parts (`part221_b`, `part220_b`), PART221 still completes at each of r1c1, r1c2, r2c1 (the other objects moved 0.0002-0.0004 mm) and PART220 completes at r2c1. Occupancy of r1c1 by a part placed earlier did not break the other two. One ordering per bin, not all combinations.

## Limitations

- Offline MuJoCo model and the host IK mirror only; no server, SDK, bridge or latency. Not a live result. The sim's palm geometry is known to be off (#210), so a pass here is not a promise on the robot.
- **One design flown to all cells (PART221), one grasp (side-on), one start cell (r2c2), yaw 0, one flight per pair.** The simulation is deterministic, so repeating it would show repeatability only. Bins were checked from r2c2 only; if a part starts elsewhere on the board, its route to a bin may differ. The "from every origin" sweep (72 pairs, about 90 min for flights) was not run.
- PART masses are synthetic (0.205 kg for 221, 0.235 kg for 220); friction is the pool pieces' value.
- PART221 and PART220 only. PART210/211 (25 mm cylinders) cannot be picked by either planner (see the PART review), so the reject bin has not been tested with a part that goes there; PART110-121 blocks were not run (crane planner, remeasure has no bin anyway). The reject cell is chosen on PART221's and PART220's results.
- The `place_sweep` margin barely discriminates (0.96 mm nearly everywhere); the choice rests on the flights' set-down margin and the criteria results.
- Whether a cell is "visually distinct" was judged on the grid layout only. Not looked at in RViz or the browser.

## Run notes

1. First attempt: the CLI (`python -m tools.place_sweep ... --objects part221_a,part220_a --grasp side --procs 6`) for all 144 pairs. About 110 s per pair, so about 45 min; stopped after the first 5 pairs (all feasible). No file from it is kept.
2. Second attempt, same restricted jobs at 4+4 processes, was killed after about 4 min when orphaned workers of the first attempt (parent killed, workers left running) and BLAS threads oversubscribed the machine (load average over 100). `raw/aborted_first_attempt_preflight.log` is its partial output (4 lines). The orphans were killed; the final runs set `*_NUM_THREADS=1`.
3. The final runs (all tables above) started at 21:52:06Z.
