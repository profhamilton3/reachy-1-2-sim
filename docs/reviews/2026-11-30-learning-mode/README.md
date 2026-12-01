# #214a learning mode (sim #250), review folder

Simulator only; nothing ran on the robot. Live stack: the native MuJoCo server (macOS arm64, Apple M2) plus the
linux/arm64 compatibility image built from this branch, scene `FWDCenterLabSivaPool`,
`REACHY_PANEL_EXECUTOR=1`, head follow on (the default). Times are UTC. Host paths are replaced with `<repo>` and
`<home>`. Everything graded with simulator truth is labelled `input_source: sim_truth`.

The owner's live check (2026-11-30): run the A1–A3 stuck cases from #247 in learning mode, and show each one
reaching PRESENT or REST by an offered proposal or by the override, with the consequences recorded. Normal mode
must still behave exactly as on `main`.

## Contents

| Folder | What |
|---|---|
| `live/` | **Run 2, the evidence** (code `1cffd95`, a fresh experience store `runs/learning_214a_run2.db`): A1 seeds 1, 5; A2 seeds 2, 5; A3 seeds 1–5. Per-run JSON, `summary.json`, `manifest.json` (the promotions in force at start and end, the rating rule), logs, load averages, `table.txt` |
| `live_run1/` | Run 1 (code `807087c`), same nine cases. It found a race: the card turned terminal before the record was written, so the tool had nothing to rate after two flights. Fixed in `1cffd95`, then the nine cases were run again |
| `live_normal/` | Normal mode, live, A1 seeds 1–5 on the final code, to compare with #247's A1 |
| `n3/` | Normal mode, offline: the proposal set of every A1/A2 start (24 starts × goals REST and PRESENT = 48 sets) planned on `main` (`5b1bd18`) and on this branch. **Byte-identical** (one SHA-256, `n3/sha256.txt`) apart from the two fields #214a changes on purpose (the override reason text, and the defaults table, which gains `PROMOTION_K`). The 6 MB outputs are not kept; `scripts/normal_sets.py` regenerates them |
| `mutations/` | Every new guard switched off must fail a test: `mutate_214a.py`, the first pass (`mutations_214a_first_pass.json`: 49 of 59 killed, then tests were added for the ten survivors) and the final pass (`mutations_214a_final.json`) |
| `scripts/` | `table.py` (the tables below), `normal_sets.py` (the N3 comparison) |

## Run 2: every stuck case reached REST (load average 6–8)

A run is RECOVERED only when a flown proposal or override ARRIVED and the simulator reads REST or PRESENT
(design note §8). The ratings are the scenario tool's, by one fixed rule recorded in every run
(`RATING_RULE`): `good` for an arrival with no unpredicted contact and the board undisturbed (`acceptable` for an
override, which never counts toward promotion), `bad` otherwise.

| Run | #247 (normal) | Learning mode, run 2 | Flights (what stopped) | The override flown, and its measured consequences |
|---|---|---|---|---|
| A1 s1 | stuck (the retreat pressed the forearm harder) | **REST**, override | `retreat:joint:PRESENT` stopped (forearm 5.1 → 6.6 N on leg 0) | `retreat:joint:REST`, failed by its flight check (the kind stopped). Forearm on the table 5.3 N (predicted). Nothing moved |
| A1 s5 | stuck (re-seat on the thumb, then the retreat) | **REST**, override | `reseat:rest` stopped (thumb 80 N, cap 0 N); `retreat:joint:PRESENT` stopped (thumb 1.7 → 5.3 N) | `reseat:lift_lower`, failed by its look. Forearm on the table 4.8 N (predicted). Nothing moved |
| A2 s2 | stuck, no proposal (rule 4, finger pad 18 mm below the table in the model) | **REST**, override | — | `retreat:joint:REST_OUT>REST`, failing rule 4 on the finger pad, palm and thumb pad (worst 35.6 mm). Forearm on the table 5.0 N (predicted). Nothing moved |
| A2 s5 | stuck (re-seat on the thumb, then the retreat) | **REST**, override | `reseat:rest` stopped (thumb 115 N, cap 0 N); `retreat:joint:PRESENT` stopped (thumb pad on the table) | `reseat:lift_lower`, failed by its look. Forearm 4.9 N (predicted). Nothing moved |
| A3 s1 | stuck, no proposal (rules 2 and 3) | **REST**, override | — | `retreat:joint:REST_OUT>REST`, failing rule 3 on the thumb pad. Finger and thumb on the cube 4.3 / 4.9 N (predicted). **The cube moved 36.9 mm (board disturbed)** |
| A3 s2 | stuck, no proposal | **REST**, third override | override 1 stopped (an UNPREDICTED thumb–cube contact, 12.5 N); override 2 refused before moving (at its confirm the thumb pad failed rule 3, not the accepted rule 2: a consequence the operator had not accepted) | `retreat:joint:REST_OUT>REST`. Thumb 10.0 N, finger 1.9 N (predicted). **The cube moved 49.8 mm** |
| A3 s3 | stuck, no proposal | **REST**, third override | override 1 stopped (unpredicted thumb–cube); override 2 stopped (unpredicted finger–cube) | `retreat:lift_traverse:REST_OUT>REST@10cm`. Thumb 12.4 N, finger 5.9 N (predicted). **The cube moved 38.7 mm** |
| A3 s4 | stuck, no proposal | **REST**, override | — | `retreat:joint:REST_OUT>REST`. Thumb 4.2 N, finger 3.9 N (predicted). **The cube moved 40.8 mm** |
| A3 s5 | stuck, no proposal | **REST**, override | — | `retreat:joint:REST_OUT>REST`. Thumb 4.8 N, finger 3.5 N (predicted). **The cube moved 33.4 mm** |

**9 of 9 reached REST, all of them by the override.** No offered proposal arrived in these nine cases. Every
proposal that flew stopped, or its look refused, exactly as in normal mode (#247); the cause is the
model/physics gap that #248 addresses. Run 1 gave the same 9 of 9 (`live_run1/table.txt`).

What the override costs is recorded, not hidden:

- **A1 and A2:** the only contact was the forearm on the table (about 5 N, predicted; it is the REST contact).
  Nothing on the board moved.
- **A3:** the hand leaves the cube by pushing it **33–50 mm**, beyond `OBJECT_DRIFT_TOL` (20 mm), with the pads at
  up to 12 N. Every run's record has `board_disturbed: true`, and the tool rated each one `bad`. In A3 seeds 2 and 3
  the first override stopped on a pad–cube contact the model did not predict: the stop worked as designed, and it
  is the same gap as #248.

## Normal mode is #213's

- **Offline (`n3/`):** 48 normal-mode proposal sets are byte-identical on `main` and on this branch (two fields
  excluded on purpose, listed above).
- **Live (`live_normal/`):** A1 seeds 1–5 in normal mode on the final code give #247's result exactly: 3 of 5
  recovered (re-seat 1, retreat + LOWER_TO_REST 2), final postures `rest, rest, rest, rest, None`. The same two
  runs are stuck for the same reasons: seed 1 (yaw −9) stopped on `r_forearm|table_top`, and seed 5 (yaw +20) on
  `r_gripper_thumb|table_top`, each then "no proposal of an untried kind passed its look".
- **Unit tests:** the normal plan job carries no new field; the normal set passes `assert_normal_set` (which now
  also bans the learning fields); the card has no learning field; the override, the rating, the approval and the
  revocation all refuse in normal mode; normal records are unrated (`tests/unit/test_panel_learning.py`
  `TestNormalUnchanged`, `tests/unit/test_recovery_learning.py`).

## Not shown live

No promotion was approved or revoked live. These are owner actions: every learning-mode run here ended with
the override, and an override never counts toward promotion. Approval and revocation are tested in the unit
tests. No §4 strategy exists yet (#251, #252), so `normal` mode carries no promoted strategy.
