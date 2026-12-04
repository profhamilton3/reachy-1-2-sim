# Active vision, slice 1: an aimed re-look for the reasoner's "reobserve"

Design note for epic #271, first slice only. Design round of 2026-12-03: no code, no tests, no live runs.
Read at reachy-1-2-sim `d9bafb0` and reachy-tabletop-ai `a73a3ba`. Refs #271.

**The slice.** When the reasoner returns `remeasure` with route `reobserve`, Reachy takes an active look aimed at
what was uncertain. The new observation is measured and goes back to the reasoner as `reobservation_count + 1`. The
experiment counts how many referrals become correct decisions, and checks that no wrong decisions are added.

---

## 1. What exists today

**The reasoner** (tabletop `reasoner/policy.py`, `contract.py`) is a pure function of one request. In
configuration E, rules R2, R3, R6, R7, R8, R10 and R11 return `remeasure`. The route is `reobserve` while
`reobservation_count < max_reobservations` (2 in rules_v3), then `refer`. A refers at once, and B re-observes
through R2 only. C and D route an AI `remeasure` the same way, and F runs E first.

**What is recorded.** The decision records its rule id (`reasons[0].rule_id`), its route and the policy hashes. A
re-observation is a new request with:
- the same `case_id`, so it keeps the case's split for ever;
- `reobservation_count + 1`;
- a new bundle (path and SHA-256). The viewer refuses a bundle that is already in the case.

The DecisionStore is append-only, and `cases_for_tuning()` returns development cases only. A `reobserve` on a
cell that is not ready counts as `acted_when_not_ready`, because a re-look moves the head.

**How re-observation is modelled.** It is neither passive resampling from the same view nor live. In
DEV_RESULTS_SIM runs 2 and 3 and the E-against-F run, `run_dev_trials.py` serves each `reobserve` from frames
rendered in advance (offline, sim `c46f4e4`). It picks the re-look with a fixed ladder, read from the look's own
evidence (`relook_named`):
- **zoom IN again from the same pose**, when the look was blurred, stale, or measured at zoom OUT only;
- **otherwise the next sweep pose:** `board_view` → `sweep_yaw_right_5` → `sweep_yaw_left_5`.

Re-looks from the same pose are byte-identical. A refocus is modelled by the `REFOCUS_SHARE` rule (0.8), because
the sim renders no optical blur.

**What it achieved (E, full development run).** 1,248 re-looks in 702 cases. 158 cases were decided after a
re-look, none of them wrongly. Almost all of the gain came from a zoom-IN refocus or a fresh capture at
`board_view`. After the derived zoom-IN pose (run 3), sweep poses decided 5 more: four R7 straddles that cleared
when re-sampled, and one R11.

**Where it falls short:**
1. **Not aimed.** The ladder ignores which cell the part is on. At zoom IN from `board_view`, a far-row part sits
   about 58 px from the top of a 480 px frame, and near-row tall parts reach the bottom edge.
2. **Not chosen by the reason.** The decision's rule id plays no part. Each of the 12 lying short cylinders gets two
   yaw re-looks that cannot help, then a referral.
3. **Not named in the record.** No contract field names the re-look; the runner infers it (a DEV_RESULTS leftover).
4. **Not carried out live.** Nothing in the viewer or the panel performs a `reobserve`. A person or a new capture
   run does (#271).
5. **What still abstains unnecessarily.** E has 26 unnecessary referrals on natural looks after run 3:
   - 12 lying short cylinders;
   - 10 R7 straddles: the bound is the analyser's precision, and it is the same from all three poses;
   - 3 R10: PART221 on r1c3, occluded from `sweep_yaw_left_5`;
   - 1 R11: random7 PART220 on r3c3.

## 2. What a head-and-lens look can change

**Geometry first.** This is offline arithmetic on the sim's `gaze` model at `d9bafb0`: the MCC board cells, an
aim point 35 mm above each cell's top, and the left eye at zoom IN. No render and no live run.

| row | pose that centres the cell (pitch, yaw) | at zoom IN from `board_view` (v, of 480) | after the centring look | camera moves | view direction changes |
|---|---|---|---|---|---|
| r1 (near) | needs 79°; neck limit 64.0° (#273): **yaw only**, ±18° | 422 (bottom) | 413 | ≤ 1 mm | ≤ 0.1° |
| r2 | 61.9°, ±16.6° | 225 | 248 | ≤ 3 mm | ≤ 0.2° |
| r3 (far) | 48.3°, ±14.5° | 58 (top edge) | 238 | ≤ 17 mm | ≤ 0.6° |

The cameras are 61 mm above the neck pivot, so turning the head barely moves them. The two eyes are 72.5 mm
apart: a larger change of viewpoint than any head move provides.

**Consequence.** A head move changes the **framing**: where the part falls in the picture, its distance from the
edge, and how much of the robot's own chest or arm is in view. The lens changes **resolution and focus**. Neither
changes the **vantage point**. A head-and-lens look therefore cannot:
- see around another object;
- see the top face of a lying part;
- shrink a bound limited by precision (same distance and same zoom give the same millimetres per pixel).

A true second viewpoint needs the part to move: pick-up-and-inspect, slice 3.

**The empty-board constraint.** The analyser fits the board pose from an empty-board run at the same head pose and
zoom (PART_PERCEPTION, method step 1). The sim alone may derive the IN pose from the OUT pose. So looks come from a
**fixed, versioned table of poses**, not free aiming:
- 9 `close` poses, one per cell;
- up to 18 `reframe` poses.

Each pose has one empty-board reference per session and zoom.

**Look actions for slice 1:**

| action | what it does | can resolve |
|---|---|---|
| `fresh` | same pose; command the zoom again and read it back; new pair | `stale`; `lens_unverified` |
| `close` | aim at the part's cell with `gaze` (clamped 0.7° inside the limits, #273); zoom OUT then IN; lock focus (refocus below `REFOCUS_SHARE`); capture ×2 at each zoom | `blurred`; a part at or cut by the frame edge; measured at OUT only or no IN board pose; top face out of the picture because of framing; R3, R10 and R11 when their cause is one of these; a confirming look for R8 |
| `reframe` | the `close` pose with a fixed yaw offset (8°, away from the robot's own arm); zoom IN; focus lock; capture | the robot's chest or arm in the picture; a second, independent framing when `close` repeats the same reason |
| `none` | no head-and-lens look can change this evidence | — (occlusion by another object; a lying or tilted part; an R7 straddle limited by precision) |

## 3. Choosing the look: a deterministic table

`looks_v0` is a pure function in the tabletop. Its inputs:
- the decision's first rule id;
- the request's sufficiency flags;
- three facts from the bundle's analysis, which are not in the contract: `measured_at`, the occlusion cause
  (frame edge, robot body, another object, part moved, no solid fits) and edge contact.

No language model is involved. The first matching row wins, and the row id is recorded with the look.

| row | condition | look |
|---|---|---|
| K1 | `stale` raised | `fresh` |
| K2 | `lens_unverified` raised | `fresh` |
| K3 | `blurred` raised | `close` (with refocus) |
| K4 | `occluded`, caused by the frame edge / the robot's body | `close` / `reframe` |
| K5 | `occluded`, caused by another object, the part moving, or no solid fitting | `none` |
| K6 | `feature_not_visible`: upright with the top face out of the picture / orientation not upright | `close` / `none` |
| K7 | `depth_insufficient`: measured at OUT only, no IN board pose, or no outline in both eyes | `close` |
| K8 | `depth_insufficient`: over 30% of the outline against dark tape, or a height bound over 12 mm at IN | `none` |
| K9 | R6, orientation lying or rotated / orientation unknown | `none` / `close` |
| K10 | R10 (a missing measurement) | `close` |
| K11 | R3 (height straddles the class boundary) or R11 (hole unknown on an upright part) | `close` |
| K12 | R7 straddle: measured at IN / at OUT only | `none` (D4) / `close` |
| K13 | R8 (inconsistent with the expected design) | `close`; its result stands as measured |
| K14 | anything else | `none` |

**Second re-look** (count 1 → 2): if the same row fires again after `close`, use `reframe`; after `reframe`, the
row is `none`.

**AI configurations.** C and D use the same table, keyed on the flags and the observation (orientation, missing
measurements), because their rule ids are not E's.

**What `none` does** is decision D3. The recommendation is to take the passive ladder's look anyway, so that the two
arms differ only where the table names an active look, and to report a skip counterfactual.

## 4. Data flow and ownership

```text
tabletop reasoner (decide, unchanged)      Decision: remeasure / reobserve, rule id
        │
tabletop look selector (looks_v0, pure)    LookPlan {row, action, cell, neck pose, zoom, focus mode}
        │
mover   experiment: none (offline render at the planned pose, sim classes at a pinned commit)
        live:       the tabletop viewer's gated head and lens path (one mover on the neck)
        │
capture bundle                             frames + capture.json (provenance below)
        │
tabletop analyser                          empty-board reference at the same pose and zoom → Observation
        │
new Request: same case_id, reobservation_count + 1, new bundle sha256 → reasoner → DecisionStore
```

| role | owner | notes |
|---|---|---|
| decides | tabletop reasoner | unchanged: rules_v3, spec_v2 |
| chooses the look | tabletop look selector | new; a versioned file hashed like the policy files |
| computes the poses | sim `gaze` at a pinned commit, through the render script | poses are joint angles, never SDK head IK |
| moves the head | offline: nobody. Live: the viewer's gated head path | the sim panel's `look_at` must not command the neck at the same time |
| measures | tabletop analyser | needs the per-pose empty-board reference |
| grades | sim truth (`truth.v1`, render-labelled answers) | truth never aims |
| records | DecisionStore | no schema or contract change in slice 1 |

**Provenance of each look**, kept in `capture.json` and in the run's `looks.json`:
- the look plan id and table row, and the rule id and flags that chose it;
- `looks_v0` sha256;
- the neck goal and its read-back;
- the zoom level read-back, raw zoom and raw focus, and the `focus_lock` outcome;
- sim step, sim time, scene revision, sim commit and render time.

Offline renders can supply all of these. As far as I found, the live viewer records the neck, zoom and focus but
not the sim step or scene revision: a small gap, issue S6.

**The DecisionStore and its leakage guard.** A re-look stays what it is today: a new request on the same `case_id`
(same split, fixed for ever), with the count incremented and a new bundle SHA-256. The guard holds if:
1. `looks_v0` is written and tuned on development cases only;
2. the trial runner keeps refusing held-out matches, including the new look renders. For example, a `close` look
   at an occluded PART220 or PART221 is a held-out combination and must not be rendered;
3. `looks_v0`'s hash is recorded with every run and joins the freeze (D7).

The decision's `policy` field has a fixed set of hashes, so the table's hash goes in the bundle and the run's meta,
unless the contract is changed (D6).

## 5. Where it runs in the sim

| option | what is there already | what is missing | #222 |
|---|---|---|---|
| **A. Offline renders**: tabletop `sim_render_part_cases.py` with the sim's own classes, then `run_dev_trials.py` | the path behind every development number so far; deterministic; first looks byte-identical; render-labelled answers; fast | live behaviour; the real time per look (modelled instead from the head gate's durations) | not involved |
| **B. Tabletop viewer on the live sim** | decision panel, part analysis, part presentation, gated head procedures, zoom and focus lock; the robot's own path | an active-look procedure; sim step and scene revision in the bundle; slow (one case at a time, with confirms) | only if a look is aimed with `look_at_point` (SDK head IK) |
| **C. Sim panel** | `look_at` (gaze, plan card, Confirm), the #216 disposition consumer | the analyser, the empty-board references and the capture bundle; it would put measurement in the sim | not involved |

**Recommendation:** A for the paper's numbers. B for a small live demonstration and a measured time per look: sim
first, then a robot session that only captures. Not C.

**#222 need not come first.** It is an accuracy dependency, not a blocker. The neck sign check passes on the live
sim (2026-11-28), and viewer head moves work there. What #222 affects is aiming through the sim's head IK service,
which ignores the neck's 10° tilt and uses the wrong rotation order. SDK `head.look_at` therefore aims about 10° off
straight ahead, and up to 44° off-centre.

Slice 1 aims with fixed poses computed by `gaze`, sent as joint angles through the gated head path (as the viewer's
presets are), so #222 does not touch it. It would matter only if option B aimed with `look_at_point`.

#273's margin (pitch at most 64.0°) applies to every look pose and is already in the table above.

## 6. The experiment for the paper

**Cases:** the 1,176 development cases of the E-against-F run, from the sim `c46f4e4` renders:

| condition | cases |
|---|---|
| clear | 320 |
| blurred | 48 |
| occluded | 24 |
| lying | 36 |
| injected not ready | 320 |
| injected stale | 320 |
| pool pieces | 108 |

No held-out combination is rendered or scored, and split_v0 stays unfrozen and untouched. The NSF parts are left
out (tabletop #127; paper §2.2: their held-out status is decided first).

**Arms.** Both use the same first looks, rules_v3, spec_v2, split_v0, sim_v2 and `max_reobservations` 2.
- **E-passive:** the run-3 ladder, re-run at the same commit so the comparison is like for like.
- **E-active:** `looks_v0`.
- **E-active-skip:** a counterfactual computed from the E-active run. A `none` row refers at once.
- **Optional:** F-active, which calls the model only where E commits (about 290 calls, about $2.50). C on the
  100-case sample (about $1 to $3). Cap: $5.

**Metrics:**
- coverage;
- selective error rate;
- appropriate and unnecessary abstention, per look and per case;
- `acted_when_not_ready`;
- **referrals converted:** cases E-passive referred that E-active commits, split into correct and wrong;
- **wrong decisions added:** cases E-active commits wrongly that E-passive did not. Acceptance: **0**;
- **looks per case** (1, 2 or 3), and **futile looks** (looks of a `none` row);
- **time per look:** modelled offline from the robot head gate (at least 1.5 s, at least 3 s above 55° pitch, at
  most 30°/s), plus zoom, focus lock and two captures; measured live on the option-B subset.

**Size of the run.** At most about 1,250 re-look renders (passive asked for 1,248), plus empty-board references for
up to 27 poses × 2 zooms per scene variant. Host hours, no live stack, no AI calls in the core arms.

**The likely effect, stated before the run:**
- **Few conversions on this set.** At most about 4 of E's 26 natural unnecessary referrals are within reach of a
  head-and-lens look: the 3 R10 looks on r1c3 and the 1 R11 on r3c3. The 12 lying parts need manipulation, and the
  10 R7 straddles are the analyser's precision. The injected stale copies behave similarly.
- **The clearest likely result** is fewer futile looks (lying, R7) with 0 wrong decisions added.
- **Where aiming should help most**, a part near the frame edge or the robot's arm in view, is rare in this set:
  every first look is from `board_view` with the arm at rest. A pre-registered framing condition (D5) would test
  that.
- **R7 under the skip variant.** The skip variant loses passive's 4 R7 re-sample decisions. They are correct in the
  sim, but re-sampling a straddle until it clears is optional stopping, which on the robot can add wrong decisions.

## 7. Safety and transfer to the robot

**Slice 1 is head and lens only.** No arm or gripper command exists anywhere in the look path. The experiment
(option A) moves nothing.

**Live looks** use the viewer's existing gated head path, under the owner's robot head rules (2026-10-20):
- `REACHY_ENABLE_MOTION=true`, and the viewer started with `--allow-head-motion`;
- a fresh confirm for each move;
- the head gate: roll ±15°, pitch −20 to +64°, yaw ±45°; at least 1.5 s, and at least 3 s above 55° pitch; at
  most 30°/s;
- one head command at a time, with Stop head;
- the neck sign check passed on the robot;
- no second client on the neck.

**Every `looks_v0` pose is inside the gate:** pitch 48.3 to 64.0°, yaw up to 18.1°, plus the 8° reframe offset.

**Never on a cell that is not ready.** An active look moves the head, so it would count as `acted_when_not_ready`.
E's Stage 0 refuses first, and the look path checks health again.

**Robot measurement limits today:**
- There is no lens calibration at OUT or IN (#4), and the derived IN pose is refused until the per-zoom
  calibration exists (#28 B). On the robot, slice 1 therefore only collects bundles; decisions stay in the sim.
- Each look pose needs its own empty-board reference per session, so the robot session should use few poses (D9).

**Pick-up-and-inspect** needs the arm gate (tabletop #66) lifted on the robot. What #66 adds:
- the taught-route player and gripper primitives;
- writes only through the gate, with Stop to hold;
- compliance at rest only;
- the head following the gripper (#66 §6; the default on the robot after a neck-reliability check, #269 decision 6).

Until then, a person moves the part on the robot.

## 8. Later slices

- **Clear-path check:** before an arm move, look along the route corridor and at the destination cell at zoom OUT,
  compare with the empty reference or scene memory, and gate the move on the result.
- **Pick-up-and-inspect:** sim first, the robot after #66. The arm lifts a part to a fixed inspection pose in view
  of both eyes, and turns it to show the top face (the hole, a lying part). This is the real second viewpoint, and
  it is what can resolve K5, K6 (not upright), K9 and some R7 cases.
- **Completion and crash confirmation:** the phase confirmations already recorded for every followed job (#269)
  become a gate, rather than only a record.

All three reuse `looks_v0`'s plan record and provenance.

## 9. Slice plan: draft issues (not filed)

| # | repo | title | size |
|---|---|---|---|
| S1 | tabletop | Analyser: structured causes for `occluded`, `depth_insufficient` and `feature_not_visible` | S |
| S2 | tabletop | Active look selector `looks_v0`: a deterministic table from the remeasure reason to a head-and-lens look | M |
| S3 | tabletop (sim classes) | Render active looks: explicit neck pose and zoom per case, per-pose empty-board references | M |
| S4 | tabletop | `run_dev_trials --relooks active`: serve re-looks from `looks_v0`, with the new metrics | M |
| S5 | tabletop | Development results: E passive against E active (and optional F) | S |
| S6 | tabletop | Viewer: active-look procedure on the live sim, then robot capture only | M to L |

- **S1.** Report each flag's cause as data in the analysis (frame edge, robot body, another object, part moved, no
  fit; OUT only; dark tape; bound). The contract is unchanged. Rows K4 to K8 depend on it.
- **S2.** A pure function and `config/disposition/looks_v0.yaml`, hashed. Unit tests for every row and for the
  second-look escalation. No motion and no SDK.
- **S3.** Extend `sim_render_part_cases.py` to take a look plan. The poses come from the pinned sim's `gaze`, with the
  #273 margin. Write the provenance per look, and refuse held-out combinations.
- **S4.** Serve re-looks through S2, with the E-active-skip counterfactual, referrals converted, wrong decisions
  added, looks per case, futile looks and modelled time per look.
- **S5.** The run and a new DEV_RESULTS_SIM section; a paper figure (risk-coverage with looks per case).
  Development only.
- **S6.** Head to the planned pose, then zoom, focus lock, capture, analyse, and a new request with the count
  incremented. Record sim step and scene revision. Aim by pose; `look_at_point` only after #222.

**Order:** S1 → S2 → S3 → S4 → S5, then S6.

**Dependencies:**
- #273: the pose margin; it rides the next sim code PR.
- #222: only for S6 aimed with SDK head IK.
- tabletop #127: only if NSF parts join, after their held-out status is decided.
- #4 and #28 B: before the robot measures at IN.

No sim code is needed for S1 to S5 beyond #273.

---

## Owner decisions

1. **Where the paper's numbers come from.**
   - (a) Offline renders (option A).
   - (b) The live viewer.
   - (c) The sim panel.

   *Recommend (a)*, with (b) as a demonstration and time measurement on about 20 cases.
2. **Look actions in slice 1.**
   - (a) `fresh`, `close` and `reframe`.
   - (b) `close` only.

   *Recommend (a)*: `fresh` costs nothing, and `reframe` is the only answer to the robot's body in view.
3. **What a `none` row does.**
   - (a) Take the passive ladder's look anyway, and report the skip counterfactual.
   - (b) Skip and refer now. This needs rules_v4, or a route note in the contract.
   - (c) Take no look and leave the case pending.

   *Recommend (a)* for slice 1. Decide (b) on the counterfactual's figures.
4. **An R7 straddle measured at IN.**
   - (a) `none`.
   - (b) `reframe`, as a deliberate re-sample.

   *Recommend (a)*: re-sampling until a straddle clears is optional stopping. Report passive's 4 as a passive-only
   effect.
5. **The case set and the sim commit.**
   - (a) The 1,176 development cases at `c46f4e4`.
   - (b) The same, plus a framing condition (development only, matching no held-out entry), written into S5 before
     any render: for example, the arm parked over the board, or the first look at zoom IN only.
   - (c) Re-render everything at current main.

   *Recommend (b)*, at `c46f4e4`.
6. **Recording the look.**
   - (a) The bundle and the run meta only; no contract change.
   - (b) A `look` field in `disposition_decision`. Strict parsing makes this a v2, in both repos.

   *Recommend (a)* for slice 1.
7. **The freeze.** Include `looks_v0`'s hash in the policy freeze with spec, rules and split, and fix it before any
   held-out run. *Recommend yes.*
8. **AI configurations.**
   - (a) None.
   - (b) F-active only, at most $3.
   - (c) F-active plus a C sample, at most $5.

   *Recommend (b).*
9. **The robot.**
   - (a) No robot work in slice 1.
   - (b) One capture-only session at 3 poses (r2c2 `close`, r3c2 `close`, r2c2 `reframe`), with empty-board
     references, after #28 B.

   *Recommend (b)*, scheduled through tabletop #28 and not before the sim result.
