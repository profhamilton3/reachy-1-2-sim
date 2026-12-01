# #248 the physics rollout of the first legs, review folder

Simulator only; nothing ran on the robot. Live stack: the native MuJoCo server (macOS arm64, Apple M2) plus the
linux/arm64 compatibility image built from this branch (code `8777e59`), scene `FWDCenterLabSivaPool`,
`REACHY_PANEL_EXECUTOR=1`, head follow on (the default). Each mode ran on a fresh experience store
(`runs/rollout_248_normal.db`, `runs/rollout_248_learning.db`) and a freshly started stack. Times are UTC. Host
paths are replaced with `<repo>` and `<home>`. Everything graded with simulator truth is labelled
`input_source: sim_truth`.

The owner's live check (2026-12-01): re-run A1–A3 (5 seeds) in normal mode and in learning mode; report how many
recover by a proposal now rather than the override, and the consequences.

## Contents

| Folder | What |
|---|---|
| `live_normal/` | Normal mode, A1–A3 seeds 1–5: per-run JSON (each plan's rollout run, every proposal's and refused candidate's rollout, the rollout before each flight), `summary.json` (with `rollout`: refusals by rule, offered proposals with a predicted flight stop, the times), `manifest.json`, `run.log`, `native_server.log`, load averages, `table.txt` |
| `live_learning/` | The same in learning mode, with the override choices' rollouts, the ratings by the tool's fixed rule (`RATING_RULE`) and the measured consequences |
| `live_learning_A3_ranking/` | A3 seeds 1–5 in learning mode again (code `d4f6b24`, a fresh store), after the card was given the override's whole ranking (`override_ranking`), to check the new order plan by plan. The same flights and outcomes as `live_learning/` |
| `mutations/` | Every new guard switched off must fail a test: `mutate_248.py` and its results |
| `scripts/` | `table.py` (`table.txt` in each live folder) |

## How the runs ended

A run is RECOVERED only when a flown proposal or override ARRIVED and the simulator reads REST or PRESENT.

| | #247 normal (`main` before #253) | **Normal, this branch** | #253 learning (stuck cases only) | **Learning, this branch** |
|---|---|---|---|---|
| A1 | 3/5 (s2, s3 retreat; s4 re-seat) | **3/5**, the same seeds, the same strategies | s1, s5: override | **5/5**: s2, s3, s4 by a proposal; s1, s5 by the override |
| A2 | 3/5 (s1, s3, s4 retreat) | **3/5**, the same | s2, s5: override | **5/5**: s1, s3, s4 by a proposal; s2, s5 by the override |
| A3 | 0/5, no proposal | **0/5**, no proposal (no candidate passes the model check, so none is rolled out for refusal) | s1–s5: override | **5/5**, all by the override |

**By a proposal rather than the override: none of the nine #247 stuck cases.** Every case that recovers by a
proposal recovered by one before (#247), on the same seeds and with the same strategy. The rollout did not turn
a stuck case into a proposal recovery. What it changed is when the failure is known:

- **Flights stopped before they flew.** All five #247 normal-mode flights that stopped in flight (A1 s1 the
  retreat; A1 s5 the re-seat and the retreat; A2 s5 the re-seat and the retreat) were refused by the plan's
  rollout and never flew: the arm was not pushed further into the table. In A1 s5 a different retreat then
  flew and stopped (below).
- **Candidates refused by the rollout:** 40 in normal mode (A1 26, A2 14) and 40 in learning mode (A1 26, A2 14),
  of which 78 by the start-contact rule (a REST support pair, the forearm or the thumb, pressed deeper or harder in
  leg 0) and 2 by the new-contact rule (A1 s5: the thumb pad on the table in the re-seat, after the first
  flight). None by the object rule; none incomplete or unavailable.
- **No rollout before a flight refused** (14 flights rolled out again before moving, 0 refused).
- **One flight passed both rollouts and stopped** (A1 s5, normal and learning): `retreat:lift_traverse:PRESENT@10cm`.
  The rollout had the thumb at its start depth through leg 0 (1.03 mm) and clear at leg 1; live, the thumb went
  to 1.36 mm (normal) / 1.50 mm (learning) in leg 0 and the strictly separating rule stopped it. The rollout did
  predict a stop in leg 0, by the flight's PAD FORCE cap (0 N: the thumb on the table reads as pad force), and
  recorded it (`predicted_flight_stop`); the owner's three rules do not refuse on a predicted stop (§9.3 reading 3).
  8 of the proposals offered in A1 carried a predicted flight stop in each mode (of 78 in normal, of 63 in
  learning), all in A1 s5: the eight `lift_traverse` retreats from its thumb start.

## Learning mode: the overrides and their consequences

| Run | The override flown (first choice) | Measured consequences |
|---|---|---|
| A1 s1 | `reseat:lift_lower`, failing only its rollout (the forearm pressed harder in leg 0) | forearm on the table, 18.4 N (predicted); nothing moved. (#253: `retreat:joint:REST`, 5.3 N) |
| A1 s5 | after `lift_traverse@10cm` stopped (above): `reseat:rest`, failing its rollout | thumb on the table, 7.3 N (predicted); nothing moved |
| A2 s2 | `retreat:joint:REST_OUT>REST`, failing the model check (rule 4); its rollout passed | forearm 5.1 N (predicted); nothing moved (as #253) |
| A2 s5 | `reseat:rest`, failing its rollout | thumb on the table at its start force, 90.0 N (predicted); nothing moved. (#253: `reseat:lift_lower`, forearm 4.9 N) |
| A3 s1 | 1. `lift_traverse:REST_OUT>REST@5cm` (rollout: the cube moved 17.2 mm), **stopped** on a thumb–cube contact; 2. `retreat:joint:REST` refused before moving (a consequence not accepted); 3. `retreat:joint:REST` arrived | flight 1 moved the cube 11.3 mm, flight 3 **27.0 mm (board disturbed)** |
| A3 s2–s5 | 1. `lift_traverse@5cm` (rollout 10.8 mm) **stopped** on a thumb–cube contact; 2. `retreat:joint:REST` (rollout 32.5–33.1 mm) **stopped** on a finger–cube contact; 3. `lift_traverse:REST_OUT>REST@10cm` (rollout 9.9–12.7 mm) arrived | the cube moved 8.0–11.6 mm, then 3.9–4.0 mm, then **15.7–16.7 mm**, each flight within `OBJECT_DRIFT_TOL`. In all, at most 27.9–31.7 mm per run: the sum of the three, an upper bound, since the record keeps each flight's own displacement, not the net. Pads on the cube up to 17.3 N (predicted in the last flight) |

- **The new order (decision on #253) chose the choice that moves the cube least**, and in A3 s2–s5 the override
  that finally arrived moved the cube 16 mm in its own flight, against 33–50 mm in #253. But **the first override
  in every A3 run stopped on a contact the ROLLOUT had predicted** (the thumb on the cube) and the override's flight
  treats as unpredicted, because its predicted set is still the model's (§9.3 reading 6). Each stop moved the cube
  8–12 mm before the next choice. This is the main thing to decide (see "For the owner").
- **The order is as decided, plan by plan** (`live_learning_A3_ranking/table.txt`, every choice with its keys). Each
  re-plan starts from where the previous override stopped: in each plan 2 the hand is pressed into the cube, and
  from there `retreat:joint:REST` is the choice predicted to move it least (32.8–33.3 mm against 34.0–39.0 mm for the next choices), so it
  ranks first even though it fails four checks. The re-run gave the same flights and outcomes as `live_learning/`
  on every seed.
- In A1 and A2 the order picks a choice that touches no object; among those, the current keys pick one failing
  only its rollout. That can mean a harder table contact (A1 s1 18.4 N; A2 s5 the thumb at 90 N, where it started).

## Time

| | Budget | Measured |
|---|---|---|
| One candidate | 5 s wall (`ROLLOUT_BUDGET_S`), 8 s simulated (`ROLLOUT_MAX_SIM_S`) | 0.17–3.22 s wall (median 1.27 s; 2.47 s in normal A1, which started at a load average of 32); 3.1 s simulated for six legs. No candidate hit either bound |
| A plan's rollout (every candidate, one copy) | n × 5 s + 10 s link timeout | 10.9–47.2 s (median about 21 s) for 9–19 candidates |
| The copy on the sim thread | — | 0.8–2.6 ms |
| The rollout before a flight | 15 s | 0.17–2.97 s |

Plans got longer by the rollout's time: normal A1 98.7–174.7 s (median 169 s; #247 74.7–146.2 s), learning
79.4–96.8 s.

## Tests

| Suite | Result |
|---|---|
| Host, full (`/usr/local/bin/python3 -m pytest tests`, code `d4f6b24`) | **5196 passed, 7 skipped, 0 failed** (43.6 min) |
| Container (linux/arm64 image, `scripts/container_tests.sh`, 4 shards, code `8777e59`) | 4574 passed, 240 skipped, **2 failed**, 158 files: `test_rollout_server.py` (a min-jerk test without MuJoCo's skip) and `test_head_follow.py` (the pinned defaults set without the four `ROLLOUT_` rows). Both fixed in `d4f6b24`; those files and `test_recovery_rollout.py` re-run in the container: 111 passed, 21 skipped |
| New: `tests/unit/test_rollout_server.py` (the wire, the copy, the profile, the bounds, the server's queue and worker, #247's A1 reproduced on the real scene) and `tests/unit/test_recovery_rollout.py` (the rules, the flight's judge on recorded windows, the ranking, the plan, the flight job, the record, the panel, the plumbing) | all pass |
| Mutations (`mutations/`): every new guard switched off | **45 of 45 killed** (`mutations_248_final.json`, on `d4f6b24`). The first pass, on `8777e59`, was stopped after nine mutants when the card change came in; one had survived (s8, the re-stream passes not flown), and a test was added (`first_pass_partial.log`) |

## For the owner

1. **The override's in-flight stop set.** The override now chooses by the rollout's predicted object contacts, but
   it still stops on any contact the MODEL did not predict, including one the rollout predicted. In A3 that costs
   one or two stopped flights (and 8–16 mm of cube movement) before an override arrives. Options: add the
   rollout's predicted contacts to the override's predicted set (the operator's second confirm would then accept
   them), or keep the stop and accept the extra flights.
2. **Refuse on a predicted flight stop?** The rollout's replay of the flight's own rules predicted the A1 s5 stop
   (by a different rule, in the right leg). Refusing proposals whose rollout predicts a flight stop would have
   saved that flight. It is not one of the three rules decided, so it is recorded, not refused.
3. **Sensitivity of rule 1.** "Increases" is read with no margin (the flight's own 1e-12): a start contact
   1 µm deeper than its start-window maximum (the monitor's rounding) is refused. Many of the 78 start-contact
   refusals are 1–20 µm deeper at an equal force; every one of them is a start whose flights stopped in #247.

## Not shown live

- The offline 22 starts of #247 were not re-run (the owner asked for A1–A3 live).
- No rollout hit its bound, was unavailable, or refused a flight at the second rollout before the flight; those
  paths are covered by unit tests only.
