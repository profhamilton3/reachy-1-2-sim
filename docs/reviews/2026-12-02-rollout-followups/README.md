# #248b rollout follow-ups: decisions D1, D2, D3, D4 on PR #254, review folder

Simulator only; nothing ran on the robot. Live stack: native MuJoCo server (macOS arm64, Apple M2) plus the linux/arm64
image built from this branch (code `1857824`), scene `FWDCenterLabSivaPool`, `REACHY_PANEL_EXECUTOR=1`, head follow on.
Each mode ran on a freshly started stack and a fresh experience store (`scripts/live_check.sh`). Host load averages
were 5-8 during the runs (other jobs on this Mac), so the timings below are not quiet-host numbers. Times are UTC;
host paths are `<repo>`, `<home>`, `<scratch>`. Everything graded with simulator truth is `input_source: sim_truth`.

The owner's decisions (comment on #248, 2026-12-01): D1 the override's in-flight stop set, D2 rollout rule 5, D3 measure the
rule 1 margin (no behaviour change), D4 the survivors' order. Design note: §2.6, §3, new §9.4 (readings to review).

## Contents

| Path | What |
|---|---|
| `live_normal/`, `live_learning/` | A1-A3 x seeds 1-5 per mode: per-run JSON (plans, every rollout, flights, the noise probe), `manifest.json`, `run.log`, `native_server.log`, load averages, `noise/REST_noise.json` |
| `tables_vs_254.md` | Counts per mode and scenario against #254, and a line per run (`scripts/deltas.py`, from the raw records) |
| `offline/` | The 22 offline starts of #247 re-run with the rollout (the #247 harness, with an in-process `native_mujoco.rollout` link, `scripts/`), raw output in `out/` |
| `d3/` | Decision D3: `a_noise.json`, `b_refusals.json`, `c_flights_247.json` (`scripts/d3_analysis.py`) |
| `mutations/` | `mutate_248b.py`, `mutations_248b_final.json`, the three run logs, and the first pass that was stopped |

## How the runs ended, against #254

| | #254 normal | **this branch, normal** | #254 learning | **this branch, learning** |
|---|---|---|---|---|
| A1 | 3/5 (all proposals) | **3/5**, same seeds, same strategies | 5/5: 3 proposals, 2 overrides | **5/5**: 3 proposals, 2 overrides |
| A2 | 3/5 | **3/5**, same | 5/5: 3 proposals, 2 overrides | **5/5**: 3 proposals, 2 overrides |
| A3 | 0/5 | **0/5**, no proposal | 5/5, all overrides, 15 flights | **5/5**, all overrides, **12 flights** |

Deltas (`tables_vs_254.md`):

- **Rule 5 (D2) refused 32 candidates in A1 and 14 in A2 per mode** that #254 offered or recorded; **the eight A1 seed 5 proposals offered with a predicted
  flight stop are gone** (0 now), and with them the one flight that passed both rollouts and stopped. Normal A1 flights: 4 -> 3, stopped in flight 1 -> 0.
  Recoveries are unchanged in both modes: rule 5 removed a stopped flight, it did not create or lose a recovery.
- **Learning A1 seed 1 and 5 recover by a different override** (s1 `retreat:joint:REST_OUT>REST`, was `reseat:lift_lower`; s5 `lift_traverse@10cm`
  flown first, with no stopped flight before it). Learning A1 flights 6 -> 5, stopped 1 -> 0.
- **Rule 1 refusals are unchanged** (25 A1, 14 A2): D3 changes no rule.
- **Normal mode: the order, the proposals and the refusals match #254 except rule 5.** No flight was refused before it moved; no return to the card
  occurred in any run (the fresh rollout never predicted anything the card had not shown).
- Offline, 22 starts: **15 recovered, as in #247** (same starts, same strategies). The seven stuck starts: six are refused by the rollout with no flight
  (`rollout_start_contact`/`rollout_flight_stop`), one (A2 pitch +25) has no passing candidate at all (#210); A1 yaw -15 flew `retreat:joint:PRESENT`, which stopped on
  contact, then recovered by `reseat:rest`. `offline/out/`.

## D1: what the override's flight now accepts, measured on A3

**The mechanism works as decided, and the first override still stopped in all five A3 seeds, for a different reason.** The thumb-cube contact the
rollout predicted is now accepted (source `rollout`, depth bound 1.93 mm, force bound about 10.4-10.6 N); the flight then stopped when the
live thumb pressed **12.4-13.2 N against a bound of 10.3-10.6 N** (the rollout's 6.7-7.1 N x 1.5). The live force was 1.76-1.92x the rollout's in every seed
(`live_learning/A3_seed*.json`, `attempts[0].flight.detail`). Depth stayed within its bound. The rollout does not model the loops' jitter (§9.3 reading 10),
so its forces run low for this contact; with `ROLLOUT_ACCEPT_FORCE_FACTOR` = 1.5 the bound is too tight for it by 15-30%. I did **not** tune it (provisional constant,
yours to set); at about 2.0 these five stops would not have happened.

| A3 learning | #254 | this branch |
|---|---|---|
| override flights (per 5 runs) | 15 | **12** |
| stopped in flight | 10 | **7** |
| extra override flights beyond the first | 10 | **7** |
| cube moved per flight, mm | 11.3, 0, 27.0 / 10.8, 4.0, 15.7 / 10.3, 4.0, 16.7 / 11.6, 3.9, 16.3 / 8.0, 4.0, 15.9 | 11.2, 0, 26.9 / 11.1, 27.4 / 11.1, 0, 26.3 / 10.5, 27.1 / 10.5, 27.3 |
| sum of the per-flight maxima (upper bound), mm | 27.9-38.3 | 37.4-38.5 |
| runs where the last flight moved the cube past `OBJECT_DRIFT_TOL` (20 mm: board disturbed) | **1** | **5** |

**This is worse on the cube, not better.** Fewer flights, but the flight that finally arrives is now `retreat:joint:REST` in every seed (27 mm), where
#254's second flight of that kind *stopped* on a finger-cube contact and a third (`lift_traverse@10cm`, 16 mm) arrived. With the stop set widened, the choice the
rollout ranks first (predicted 33 mm) flies to the end, and it moves the cube more than the one that used to be reached after the stop. The order of the override
choices is unchanged (decision on #253); this is what it chooses when it is allowed to finish. Owner decision needed (see "For the owner").

## D3: the margin of rule 1, measured (no rule changed)

**(a) Resting-contact noise** (2.0 s, goals unchanged, 20 consecutive 0.1 s windows; `d3/a_noise.json`). `exceed` is how far a later window is above the
start window, which is what rule 1 compares; `step` is window to window. Median / p95 / max:

| Start | Pair | start depth, force | depth exceed (um) | force exceed (N) | depth step p95 (um) | force step p95 (N) |
|---|---|---|---|---|---|---|
| A1 s1 | forearm-table | 100 um, 5.02 N | 0 / 0 / 0 | 0.001 / 0.002 / 0.002 | 0 | 0.000 |
| A1 s5 | thumb-table | 1229 um, 14.92 N | 0 / 0 / 0 | 0 / 0 / 0 | 1.1 | 0.001 |
| A2 s5 | thumb-table | (89 N) | **not measured** | | | |
| REST, just after the stack started | forearm-table | 144 um, 5.12 N | 0 / 0.2 / 2.0 | **0.56 / 0.77 / 0.79** | 9.1 | 0.152 |
| REST, same | thumb-table | 140 um, 4.76 N | 0 / 2.0 / 2.0 | 0 / 0 / 0 | 1.1 | 0.528 |

All other starts have no start contact (A1 s2-4, A2 s1-4, A3 s1-5: no pair in the first window), so there is no noise to report for them. **A2 seed 5 could not be
measured:** its thumb is blocked more than the 6 deg tracking tolerance from its goals, so the rollout's re-stream passes run into the 8 s bound after 2 windows
(both modes). That is a fact about the start (and about hold legs on a blocked arm), recorded as not measured. The REST probe was taken once, right after the stack
started, and its forearm force shows a drift of about 0.6-0.8 N between windows that the later A1 s1 probe (the same forearm, 5.02 N) does not show: a settling
transient, not a steady noise. I did not repeat it.

**(b) The 78 start-contact refusals** (`d3/b_refusals.json`): all in three starts: A1 s1 forearm (32 in both modes), A1 s5 thumb (18), A2 s5 thumb (28).
Increase over the start values: depth 3-627 um (median 19), force 0-7.3 N (median 0). Against the measured noise, **0 of the 50 refusals that have a measurement would pass
rule 1 with a margin of 3x the p95 noise** (the noise p95 is 0 um and 0.002 N for the A1 s1 forearm: the margin is no margin; for the A1 s5 thumb it is 0 um and 0 N). The 28
A2 s5 refusals have no measurement. Many of the refusals are tiny in depth (3-34 um in A1 s1), but they are real against a noise of zero, not within it. So the sensitivity
noted in #254 ("1-20 um deeper at an equal force") is not noise at these starts.

**(c) #247's flights under the flight's own strictly separating start rule** (`d3/c_flights_247.json`): two flights used it, both stopped in leg 0. A1 s1 (forearm): end
force +1.36 N and window maximum +11.5 N over the start, end depth 98 um shallower. A1 s5 (thumb): window depth +625 um over the start maximum (end force 5.6 N lower).
Against p95 noise of 0.002 N and 0 um (A1 s1) and 0 um (A1 s5), a 3x margin would not have let either continue past its first window.

**What this says for your decision:** at the three starts where there is a start contact and a measurement, a resting contact does not move between windows, so a
margin of 3x its noise is no margin, and the refusals are real increases. I cannot tell you how much margin you would want from this noise alone; the evidence
for a margin would have to come from the live-vs-rollout gap (below), which is 10-30% on force for the cube contact, not from the resting noise.

## Time

Plans (live, whole plan incl. look): normal 65.5-110.9 s (median 85.5), learning 81.6-101.6 s (median 84.1); #254: A1 98.7-174.7 s, learning 79.4-96.8 s. The plan's
rollout run: 11.3-23.3 s (normal), 20.3-25.6 s (learning) for the candidates of one plan. The override's own rollout before its flight is not timed in the run JSON (only its accepted pairs are kept); it is one candidate's run, as a proposal's before-flight rollout (0.17-2.97 s in #254). Host load averages 5-8.

## Tests

| Suite | Result |
|---|---|
| New unit tests (`tests/unit/test_rollout_followups.py`, 45; `test_rollout_noise.py`, 12; the hold in `test_rollout_server.py`) | all pass |
| Three #254 tests changed because D2 supersedes what they pinned (a retreat start contact from outside the re-seat radius, a non-converging leg, a 1 mm object move: all now rule 5) | updated, named in the commit |
| Mutations (`mutations/`): every new guard switched off | **48 of 48 killed**, each by the test written for it. A first pass was stopped: a same-size mutant (1.5 -> 2.0) left a stale `.pyc`, so every later mutant "died" of it; the harness now writes no bytecode (`first_pass_stopped.log`); it also found one real survivor (r3, a stop after leg 0), fixed with a test |
| Host, full (`/usr/local/bin/python3 -m pytest tests`, code `bac1ee5`, `host_suite.log`) | **5256 passed, 7 skipped, 1 failed** (43.6 min): `test_the_manifest_written_by_the_tool_is_scrubbed`, a source-text guard that pinned the tool's two `json.dump(` calls; my `noise` subcommand added a third. Fixed (the file is scrubbed like the rest, the guard now pins three and that one), the class re-run: 3 passed. The rest of the suite was not re-run after that one-line change |
| Container (linux/arm64 image built from this branch, `scripts/container_tests.sh`, 4 shards, 160 files, code of the PR head) | **4636 passed, 0 failed, 243 skipped** (every file exit 0, or 5 = skipped whole for a missing MuJoCo) |

## For the owner

1. **The force factor of D1 (1.5) is too tight for the A3 thumb-cube contact** (live 1.76-1.92x the rollout), so the first A3 override still stops in all five seeds. At about 2.0
   it would not. It is yours to set; I changed nothing.
2. **With the stop set widened the A3 override finishes, and moves the cube more** (27 mm, board disturbed, in 5 runs against 1): the first-ranked choice
   `retreat:joint:REST` (predicted 33 mm) now arrives, where in #254 its stop led to a 16 mm lift. The override's order is unchanged. Is the object-movement ranking enough,
   or should the override's choice also be bounded by `OBJECT_DRIFT_TOL` as a proposal's rollout is (rule 3)?
3. **D3**: no margin is supported by the resting noise (it is zero where measured). The two numbers that matter are in `d3/`.
4. **The empty-pose hold** is a small additive protocol change I needed for D3(a). It relaxes one #254 validation (an empty pose was refused). Keep it, or move the probe elsewhere?
5. Readings 1-9 of §9.4. Reading 1 (a pair both predict stays unbounded) and reading 4 (a fresh rollout that cannot run flies nothing) are the ones to look at first.

## Not shown live

- The paths that need a fresh rollout to predict something new (the return to the card) were not exercised live: no run produced one. They are covered by unit and panel tests only.
- A rollout that hit its bound, was unavailable, or refused a flight before it moved: unit tests only (as in #254), except the probe's own bound at A2 s5.
- The 22 offline starts use the #247 harness's flight (its own `ramp`, not the SDK's goto), with the rollout in-process on the same world.
