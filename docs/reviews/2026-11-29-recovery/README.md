# #213 recovery (REST re-seat, checked retreat, the look), review folder, 2026-11-29/30

Simulator only; nothing ran on the robot. The live stack was the native MuJoCo server (macOS arm64) plus the linux/arm64
compatibility image built from this branch (`docker compose build` before each live session), scene
`FWDCenterLabSivaPool`, `REACHY_PANEL_EXECUTOR=1`, head follow on (the simulator default). Host: Apple M2. Times are
UTC. Host paths are replaced with `<repo>`, `<home>` and `<scratch>`. Every result that grades with simulator truth is
labelled `input_source: sim_truth`; truth grades, it never feeds a plan.

## Contents, in the order the work happened

| Folder | What | Code |
|---|---|---|
| `offline/` | Stage A: the 16 A1 starts with goal REST and the 7 stuck starts with goal PRESENT, in the offline physics world, under the whole-flight force cap; mutation checks | `d562de3` |
| `live/` | First live A1 run: every look refused (the robot's own torso and shoulder hide part of every swept volume) | `1102438` |
| `look_coverage/` | Offline: what any neck pose can see (20 starts, 356 candidates; best 98.3 %, every unseeable point hidden by the robot's body) | analysis |
| `look_rule_2pct/` | The robot-shadow exemption at 2 % with the line-of-sight planner: 1 of 22 starts proceeds; the 20 % what-if | `3f07de4` |
| `workspace_region/` | The workspace analysis: footprint plus height vs a keep-out around the fixed bodies (H 0.302 m, 0.25 m, keep-out 5 cm), and the #210 evidence | analysis |
| `workspace_product/` | The 22 starts re-run with the product code of the workspace rule: 14 recovered, 8 stuck, identical to the analysis | `60cef75` |
| `live2/attempt1/` | Live A1 seeds 1-2: found the scene-name bug (a recovery's LOWER_TO_REST follow-on was refused, "not flown in initial") | `60cef75` |
| `live2/A1`, `A2`, `A3` | **The live acceptance runs**, 5 seeded runs each, per-run JSON, `summary.json`, `manifest.json` | `f9785a5` |
| `followups/` | The owner's follow-ups of 2026-11-30: the retreat's strictly separating start exemption, the 25° radius, the verified A3 setup; live A1-A3 and the 22 offline starts re-run, mutations (see its README) | `40db05e`, `231082a` |

## Live acceptance (code `f9785a5`, 2026-11-30)

A run is recovered only when a flown proposal ARRIVED and the arm ended at REST or PRESENT; otherwise it is stuck,
even when `posture_of` reads "rest" after a stopped flight (design note §8). Load averages are in each `manifest.json`
(A1 started at 31-40 with other work on the host; A3 at about 7); plan times are wall time under that load.

| Scenario | Runs | Recovered | Stuck | Recoveries by kind |
|---|---|---|---|---|
| A1 REST pulled 9-20° | 5 | 3 | 2 | re-seat 1, retreat + LOWER_TO_REST 2 |
| A2 REST pulled > 20° | 5 | 2 | 3 | retreat + LOWER_TO_REST 2 |
| A3 withdrawal refused beside a part | 5 | 0 | 5 | none |

Per run (plans: wall seconds; flights: simulated seconds of the flown proposals):

| Run | Start | Result | Plans | Flights | Total | Cause when stuck |
|---|---|---|---|---|---|---|
| A1 s1 | yaw −9 | stuck (arm reads rest) | 146, 122 | 1.8 | 279 s | the retreat stops on the forearm's own REST contact (r_forearm on table_top during recover, 96 samples, 0.24 mm); no untried kind proceeds. Direct re-seat refused by rule 4 on the forearm by **60 µm** (#210) |
| A1 s2 | elbow −20 | recovered, REST | 134 | 18.8 | 167 s | |
| A1 s3 | yaw −20 | recovered, REST | 136 | 18.8 | 162 s | (direct re-seat refused on the forearm by **94 µm**, #210) |
| A1 s4 | roll −9 | recovered, REST | 139 | 1.1 | 141 s | |
| A1 s5 | yaw +20 | stuck | 107 | | 107 s | the arm settled 20.2° from REST, just outside the 20° re-seat radius, so no re-seat and no start exemption: rule 4 refuses every candidate (thumb pad 1.2 mm below the table). Offline the same start settled inside the radius and its re-seat and retreat both stopped on the pressed thumb |
| A2 s1 | roll −30 | recovered, REST | 63 | 18.1 | 83 s | |
| A2 s2 | pitch +35 | stuck | 75 | | 75 s | rule 4 at the start: thumb pad 35.6, finger pad 18.1, palm 13.9 mm below the table (model) |
| A2 s3 | yaw −25 | stuck | 74 | | 74 s | rule 4 at the start: thumb pad 8.39 mm below the table in the model (24.9° from REST, outside the re-seat radius); offline the same pose has no physical contact (#210) |
| A2 s4 | yaw −35 | recovered, REST | 72 | 18.7 | 92 s | |
| A2 s5 | yaw +30 | stuck | 90, 88, 90 | 0.9, 1.3 | 282 s | seeded 30.7° out, the table stopped the arm 14.9° from REST with the thumb pressed (a thumb start, as offline); the re-seat stops on the thumb at 90.0 N (cap 0 N); the retreat stops on the thumb pad on the table (0.55 mm) |
| A3 s1-s5 | red_cube on r3c2, delta 0.05-0.45 mm | stuck | 71-74 | | 71-74 s | the withdrawal was refused live in every run (the trigger reproduced), but the live construction did not converge to the intended state: the pads ended 0.7-1.4 mm clear instead of 0.14-0.44 mm (each refinement pushed the cube), and the **palm started 1.22-1.32 mm inside the cube** in the model. Rule 1 (no automatic start deeper than 0.5 mm) refuses every candidate: in `normal` mode the refusal stands, as §2.3 says. A3 was not part of the offline set |

Look (every flown proposal): coverage 1.0 of the inside points, shadow fraction 0.0, 0-293 points inside the workspace
and 26-951 outside (guarded by the model check, shown on the card). The override endpoint refused (no learning mode
until #214a). Each recovery wrote one `mode: normal`, unrated record.

## The stuck runs, and what was not changed

No threshold was changed for any stuck run, as the owner decided. The causes are hand and REST geometry (#210: the
model's thumb pad and palm sit below the table where the physical hand does not; evidence posted on #210 on
2026-11-30), the forearm's REST contact during a retreat (no allowance for the retreat, as decided), the 20° re-seat
radius boundary, and, for A3, a construction that leaves the palm inside the part.

## Not shown here

- The mast is not modelled in the scene or the physics (#245); the look's keep-out columns rely on the model check
  there. Nothing in the simulator can collide with it.
- Bound (b) (a fresh board read under any exempt point above the board) read the panel's simulator scene view,
  `input_source: sim_truth`; no perceived read (P3) exists in this repository.
- The A3 construction tool did not reach its target clearance live; the 2026-10-07 state itself (0.46 mm finger
  clearance) was not reproduced.
