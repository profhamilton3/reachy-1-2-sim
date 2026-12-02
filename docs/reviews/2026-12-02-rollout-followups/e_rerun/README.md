# #248b E1-E4: the live re-check (PR #257), STOPPED by the owner's own condition

Owner decisions of 2026-12-01 on PR #257 (posted on #248): E1 force factor 2.5, E2 a board warning and no hard bound,
E3 D3 closed, E4 an explicit hold leg. Code at `80c323b`.

## Status: stopped after step 2; the owner then chose option 4 (accept) and steps 3-4 were run (see the end)

The owner's instruction for the live re-check: "If A3 still ends with the board disturbed in more than 1 of 5 runs,
report the per-plan choices and their predicted displacements and stop." A3 ended with the board disturbed in **5 of 5**
runs, so the work stopped there. **Not done:** the full host suite, the container shards, the PR description. The targeted
tests pass (299 across the rollout files, `test_head_follow` and `test_recovery_scenarios`, run before the runner's
one-line `board_warning` key was added) and the 22 new-guard mutants are all killed.

## What the live run says (learning mode, fresh stack and store, A1-A3 x seeds 1-5, `tables_vs_pr257.md`)

| | PR #257 before E1-E4 | with E1-E4 |
|---|---|---|
| A1, A2 recovered / flights / stopped | 5/5, 5, 0 each | identical |
| A3 recovered | 5/5 | 5/5 |
| A3 override flights | 12 | **5** |
| A3 stopped in flight | 7 | **0** |
| A3 cube moved per flight (mm) | 11.2, 0.0, 26.9 / 11.1, 27.4 / 11.1, 0.0, 26.3 / 10.5, 27.1 / 10.5, 27.3 | 29.1, 31.1, 30.6, 31.0, 31.2 (one flight per run) |
| A3 runs with the board disturbed | 5 | **5** |
| A3 runs whose card showed the warning | (n/a) | **0** |

- **E1 works.** The first override no longer stops: live / rollout force was 1.69-2.04 for the finger and 1.74-1.85 for
  the thumb, inside the 2.5 bound; depth stayed inside its bound (live 1.49-1.78 mm against rollout + 1 mm = 1.91-1.96 mm;
  the closest margin is seed 5, 0.18 mm). Flights 12 -> 5, stopped 7 -> 0, extra override flights 7 -> 0.
- **The warning never fired, and was right not to.** In every A3 plan the three override choices are all
  `retreat:lift_traverse` variants (to REST_OUT>REST, PRESENT, REST_OUT>PRESENT), all touch `red_cube`, and all three have
  the SAME predicted displacement, so the ranking cannot separate them. The rollout predicts **17.2 mm (seed 1) and
  10.8 mm (seeds 2-5)** over its 6 legs, under the 20 mm tolerance. The flight then moved the cube **29.1-31.2 mm**.
  The prediction is 12-20 mm short, and `predicted_board_disturbed` is false where `board_disturbed` is true.
- **Where the shortfall is.** The 10.8 mm matches what the first (stopped) override flight moved the cube before E1
  (10.5-11.2 mm), so the rollout is right up to where the old bound stopped the flight. With the bound lifted the flight
  keeps pushing: the contact legs (0-4) are inside the rollout's 6, but the live thumb presses the cube 1.7-1.9x harder and
  0.6-0.8 mm deeper than the copy, and drags it farther. The cube's displacement is a consequence of that force, not
  just of the path.

## Per-plan choices and predicted displacements (A3)

| seed | choices (rank order; all `retreat:lift_traverse`) | objects touched | predicted displacement (mm), all three | chosen | measured red_cube (mm) |
|---|---|---|---|---|---|
| 1 | `:REST_OUT>REST@5cm`, `:PRESENT@5cm`, `:REST_OUT>PRESENT@5cm` | red_cube | 17.2 | first | 29.1 |
| 2 | same three | red_cube | 10.8 | first | 31.1 |
| 3 | same three | red_cube | 10.8 | first | 30.6 |
| 4 | same three | red_cube | 10.8 | first | 31.0 |
| 5 | same three | red_cube | 10.8 | first | 31.2 |

The ranking's displacement term cannot prefer anything here: there is no choice within the tolerance to prefer. This is
the case the owner described for E2 (a hard bound would leave the arm stuck), and it is why the warning is a line, not
a bound. The warning would have said nothing, though, because the rollout under-predicts the displacement.

## Options for the owner (not applied)

1. Leave as is: the warning only fires when the rollout itself predicts over 20 mm.
2. Warn on the rollout's own number scaled by the live/rollout force ratio, or lower the warning threshold (a number,
   provisional); the rollout under-predicts by 1.7-2.9x here.
3. Roll the override's displacement out with the contact forces the flight will be allowed (the accepted bound,
   2.5x), as a pessimistic prediction; costs one more rollout run.
4. Accept: the board is disturbed in A3 under every override choice (the cube sits where the arm must pass), and the
   record says so (`board_disturbed`, measured).

## Files

| | |
|---|---|
| `live_learning/` | per-run JSON (A1-A3 x 1-5), `manifest.json`, `summary.json`; `run.log` and `native_server.log` (git-ignored, host paths scrubbed to `<repo>`) |
| `tables_vs_pr257.md` | this run against this PR's learning run before E1-E4 (`../live_learning`), from `scripts/deltas_e.py` |
| `mutations/` | `mutate_248e.py`, `mutations_248e_final.json` (22 of 22 killed, each by its intended test), `final_{1,2,3}.log` (git-ignored) |
| `scripts/` | `live_check_e.sh` (learning only, no noise probe: E3 closed D3, and the probe is read-only), `deltas_e.py` |

Differences from the previous run: no noise probe (E3); the stack was started from the image built at `80c323b`; load
average at start in `live_learning/00_loadavg.txt`. A first launch with a relative output path failed at the native
server's log (nothing ran) and was repeated with an absolute one.

## Owner's decisions F1-F3 (2026-12-01, on this re-run; posted on #248)

- **F1.** Option 4, accept. In A3 every override choice offered pushes `red_cube` by the same predicted amount, so no ranking
  avoids it; the override is learning-mode and sim-only, and the record stores the measured `board_disturbed`. No further
  tuning (options 2 and 3 not adopted).
- **F2. Known limitation, no code change.** For a pushed movable object the rollout under-predicts the displacement (A3:
  predicted 10.8-17.2 mm, measured 29.1-31.2 mm, 1.7-2.9x), because the live contact presses 0.6-0.8 mm deeper and harder
  than the copy (live thumb force 1.74-1.85x the rollout's, finger 1.69-2.04x). The board warning cannot be relied on for
  pushed objects; the measured `board_disturbed` in the record is the authority. (Design note §9.4.)
- **F3.** The recovery chain (#251 #214b, #252 #214c, #249, #245) is paused after this merge until the robot's hand and
  forearm measurements arrive (sim #210; operator-guide Task 12). Next sim work: #255, #256, #243.

The work after the stop (targeted tests, full host suite, container shards) is in `suites.md`.
