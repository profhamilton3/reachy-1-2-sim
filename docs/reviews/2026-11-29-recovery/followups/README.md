# #213 follow-ups (owner decisions 2026-11-30), review folder

Simulator only; nothing ran on the robot. Live stack: the native MuJoCo server (macOS arm64, Apple M2) plus the
linux/arm64 compatibility image built from `27370be` (nothing the image bakes in changed after it),
scene `FWDCenterLabSivaPool`, `REACHY_PANEL_EXECUTOR=1`, head follow on. Times are UTC. Host paths are
replaced with `<repo>`, `<home>` and `<scratch>`. Everything graded with simulator truth is labelled
`input_source: sim_truth`.

What changed (one PR, "Refs #213"); no other threshold was changed:

- **2a** A retreat's start exemption for the declared REST support pairs (forearm, thumb pad, palm on the
  table) is strictly separating, in the model check (`rule55`, `retreat_rule_version` 2) and in flight (depth
  and force from the contact monitor, version 2: `last_depth_m`, `last_force_n`). No other in-flight
  allowance. Each flight records the pairs, their start values, every window, where each cleared or broke,
  and which pairs used it (`retreat_start_exemption`).
- **2b** `RESEAT_RADIUS_DEG` 20 -> 25, provisional.
- **2c** The A3 setup reproduces the 2026-10-07 case (a withdrawal refused beside the part, nothing in it):
  the part is stowed while the hand is brought to the construction, then placed on its cell beside the
  measured hand; the state is verified and recorded before any recovery is planned.

A run is RECOVERED only when a flown proposal ARRIVED and the arm ended at REST or PRESENT (design note §8).

## Contents

| Folder | What |
|---|---|
| `mutations/` | Each owner rule switched off must fail a test: `mutate_followups.py`, `mutations_followups.json` |
| `offline/` | The 22 offline starts in the stage A physics world (`scripts/`: the #213 harness with the monitor's end-of-window values and a 1 s window before each flight, as live) |
| `live/A1`, `live/A2` | Live A1, A2: 5 seeded runs each, per-run JSON, `summary.json`, `manifest.json`; `run.log` |
| `live/A3_attempt1`, `A3_probe1..3` | The A3 setup as it was developed live (see below) |
| `live/A3` | Live A3: 5 seeded runs with the final setup (code `231082a`, 2026-11-30 21:31-21:53); `run_A3.log` |

## Live A1 and A2 (code `40db05e`, 2026-11-30 19:36-20:13)

| Run | Start (settled) | Result | Plans (s) | Flown | How recovered, or why stuck |
|---|---|---|---|---|---|
| A1 s1 | yaw −9 (8.7°) | **stuck**, arm reads rest | 75, 129 | retreat:joint:PRESENT stopped, leg 0 | The forearm was on the table at the start (5.09 N, 0.10 mm). Leg 0 pressed it harder (6.45 N at the end of the window, 16.6 N peak), so the new rule stopped the retreat. On the re-plan no untried kind passed its look. |
| A1 s2 | elbow −20 (19.4°) | recovered, REST | 138 | retreat:joint:PRESENT + LOWER_TO_REST | no REST pair in contact at the start |
| A1 s3 | yaw −20 (19.9°) | recovered, REST | 138 | retreat:joint:PRESENT + LOWER_TO_REST | the direct re-seat was refused on the forearm (0.451 mm vs 0.357 mm declared, #210) |
| A1 s4 | roll −9 (8.8°) | recovered, REST | 146 | reseat:rest | |
| A1 s5 | yaw +20 (19.9°) | **stuck** | 144, 94, 106 | reseat:rest stopped; retreat:joint:PRESENT stopped | Inside the 25° radius now, so it got a re-seat. The re-seat stopped on the thumb at 15.5 N (cap 0 N). The retreat's start exemption was active, but the thumb went 1.06 mm deep (0.44 mm at the start). No untried kind passed its look. |
| A2 s1 | roll −30 (29.4°) | recovered, REST | 81 | retreat:joint:PRESENT + LOWER_TO_REST | |
| A2 s2 | pitch +35 (34.4°) | **stuck**, no proposal | 90 | – | Every candidate failed rule 4: the finger pad is 18.1 mm below the table in the model and is never exempt; the thumb pad is 35.6 mm below and the palm 13.9 mm below, both outside the radius (#210). |
| A2 s3 | yaw −25 (24.9°) | recovered, REST | 92 | retreat:joint:PRESENT + LOWER_TO_REST | **New**: stuck at a 20° radius (its start was then outside the exemption) |
| A2 s4 | yaw −35 (34.8°) | recovered, REST | 149 | retreat:joint:PRESENT + LOWER_TO_REST | |
| A2 s5 | yaw +30 (the table held it at 14.9°) | **stuck** | 172, 172, 178 | reseat:rest stopped; retreat:joint:PRESENT stopped | The re-seat stopped on the thumb at 115 N (cap 0 N). The retreat then stopped on a thumb-pad contact (0.56 mm) that was not there at its start, so no exemption applied. |

A1 3/5 (was 3/5), A2 3/5 (was 2/5). The load average went from 3 to 45 during A2 because of another
project's processes on the host, so the A2 plan times are inflated (`manifest.json`).

**The new rule in practice.** Live and offline, the start exemption was active in every start where a REST
pair was on the table. It never let a flight through: the first leg of the ranked retreat
(`retreat:joint:PRESENT`) always pressed the pair harder before lifting it. The model check passed those
paths (the model depth decreases). This is the model/physics gap of #210, not a threshold.

## Offline, 22 starts (stage A physics world, 4 at a time)

15 recovered, 7 stuck (was 14/8 with `60cef75`). The one change is A2 yaw −25, recovered by
retreat + LOWER_TO_REST: at a 25° radius its start is inside the exemption.

| Stuck start | Why |
|---|---|
| A1 yaw −9 | The retreat's first leg pressed the forearm from 4.80 N to 9.24 N, so the new rule stopped it. |
| A1 pitch +15 | The re-seat stopped on the thumb at 8.7 N (cap 0 N). The retreat then stopped on a thumb-pad contact that was not there at its start. |
| A1 pitch +20, yaw +15, yaw +20; A2 yaw +30 | The re-seat stopped on the thumb at 4.1–9.4 N (cap 0 N). The retreat's thumb force rose from 0.2–1.7 N to 2.2–3.3 N on leg 0, so the new rule stopped it. |
| A2 pitch +25 | All 19 candidates failed rule 4 on the finger pad below the table (#210). |

## Mutations

Each rule switched off fails a test (`mutations/mutations_followups.json`). Covered: separating mode off;
non-strict decrease; no surface hold once clear; retreats not marked; the flight exemption off; non-strict
depth or force; the window maxima unchecked; never cleared; any arm body exempt; the radius gate dropped;
the monitor's end values replaced by the maxima, or dropped by the client; the radius back to 20; and, for
the A3 setup: palm or part movement ignored, standoff beside the part, the whole ladder flown, the part not
stowed, a sideways seek on the way down, verification ignoring the contact read or the palm, recovery after
an unverified setup, a full-gain approach.

## A3: how the setup was made to work (live, 2026-11-30)

| Record | Setup | What happened |
|---|---|---|
| `A3_attempt1` | compensated descent from a 2-rung standoff along the approach axis | Open-loop, the crane's ladder already touched the cube one rung above the grasp rung (finger, 2.8 N). The move to the standoff, which was beside the cube rather than above it, pushed it 4.5 mm. Aborted; nothing planned. |
| `A3_probe1` | standoff above the top, finger seek on the way down | Seeking the finger clearance while the pads were above the top slid the finger over the cube, which was pushed 13.5 mm. Aborted. |
| `A3_probe2` | one vertical column on the way down | The tracking offset changed by up to 3.7 mm between steps beside the cube (the jaw's slack is about 3.5 mm). The thumb pushed it 2.8 mm. Aborted. |
| `A3_probe3` | **part stowed while the hand moves, then placed beside it** | Verified: finger 0.472 mm (allowance 0.494), palm 1.98 mm, thumb 3.06 mm, no arm/part contact, part moved 0.0 mm, `plan_way_out` refused (direct, sideways, separating). |

Every aborted setup planned nothing and is counted neither recovered nor stuck.

## Live A3 (5 seeds, final setup)

Each run's `setup_verification` holds the state stated before planning. All five were verified: no
penetration (model), no arm/part contact (simulator monitor), part moved 0.0 mm, and `plan_way_out` refused
(direct, sideways and separating) at the measured state.

| Run | Finger asked (mm inside the 0.494 allowance) | Measured finger / thumb / palm (mm) | Result | Why stuck |
|---|---|---|---|---|
| A3 s1 | 0.05 | 0.472 / 3.06 / 1.98 | **stuck**, no proposal | of 18 candidates: 12 fail rule 2 (the finger pad's clearance does not strictly increase from the start: every retreat moves it toward the cube first), 4 fail rule 3 (the thumb pad dips under its allowance); the re-seat does not apply (no posture within 25°); `reverse` has no commanded history (the scenario seeds the arm through the SDK, not the crane) |
| A3 s2 | 0.15 | 0.373 / 3.16 / 1.98 | **stuck**, no proposal | the same 12 + 4 |
| A3 s3 | 0.25 | 0.273 / 3.26 / 1.98 | **stuck**, no proposal | the same |
| A3 s4 | 0.35 | 0.172 / 3.35 / 1.97 | **stuck**, no proposal | the same |
| A3 s5 | 0.45 (not refused at 0.45 or 0.40; 0.35 used) | 0.172 / 3.35 / 1.97 | **stuck**, no proposal | the same (the state of s4) |

A3: 0/5 recovered, as before, but now for the reason A3 exists to test rather than a palm in the part: in
`normal` mode no candidate retreat separates the finger from the part strictly from the first sample, so
today's refusal stands (design note §2.3). The `reverse` candidate, which would back the hand out along its
own approach, needs the crane's commanded history; a seeded arm has none.

## Summary

| Scenario | Recovered | Stuck | By kind | Changed vs 2026-11-30 (`f9785a5`) |
|---|---|---|---|---|
| A1 | 3 | 2 | re-seat 1, retreat + LOWER_TO_REST 2 | same count; s5 now re-seats (25°) and is stopped by the thumb cap and the new rule |
| A2 | 3 | 2 | retreat + LOWER_TO_REST 3 | +1 (yaw −25, the 25° radius) |
| A3 | 0 | 5 | – | the setup is now the 2026-10-07 case, verified; refused by rules 2 and 3 |
| offline 22 | 15 | 7 | | +1 (A2 yaw −25) |

Not shown: the A3 setup's verification uses simulator truth for the contact read and the part's pose
(`input_source: sim_truth`); the panel's recovery surface used it for nothing but grading and the flight's
monitor, as before.
