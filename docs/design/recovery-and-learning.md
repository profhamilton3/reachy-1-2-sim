# Recovery and learning in the simulator: the arm never stays stuck

- Status: design, for review; owner decisions D1–D3 and the amendments of 2026-11-28 are applied. No code, flights or experiments are authorized by this note itself; each build PR below is its own change.
- Date: 2026-11-28
- Issues: #213 (checked retreat, REST re-seat, override), #214 (drag on release, rotated and fallen parts, learning mode, memory), #215 (head follows the arm), and the top-down cylinder grasp for #227. Layer (b) of #181.
- Baseline: `main` at `59940e7` (PR #225).
- Owner decision (2026-11-27): the visually confirmed checked retreat is authorized **in the simulator only**. On the robot it stays gated by reachy-tabletop-ai#66 (the arm gate). Recorded in `docs/roadmap/continuous-whole-arm-protection.md`.
- Decisions log:
  - 2026-11-27: the visually confirmed checked retreat is authorized in the simulator only (above).
  - 2026-11-28 D1: `normal` mode also gets the REST re-seat (§1) and the checked retreat (§2), each with its operator confirm and every check passing. `learning` mode adds the override, alternative strategies, ratings and learned edges. All recovery motion stays sim-only.
  - 2026-11-28 D2: every unmeasured numeric default in this note is provisional and lives in one config module (§0.1), checked against the acceptance set A1–A10.
  - 2026-11-28 D3: build order accepted as #215, then #213, then #214 a–c; S3 opens the #214a–c sub-issues when it reaches them (§9).
  - 2026-11-29 (owner decisions, rule 4 near REST and the contact monitor in a re-seat): the §2.3 table rule is amended before its first release (`retreat_rule_version` stays 1). The stage-A sweep found that the model has the REST thumb pad and palm below the table surface at REST itself, so an end-only exemption refused nearly every start near REST. **(1)** The declared REST support pairs (forearm, thumb pad, palm; never the finger pad, never another object) are exempt from "no link below the table" from a start within `RESEAT_RADIUS_DEG` of REST as well as at the end of a REST target. At every sample such a pair is no deeper than max(its start depth, its declared REST depth), and on arrival no deeper than its declared REST depth (§2.3 rule 4). **(2)** For route `RESEAT_REST` only, flown from within `RESEAT_RADIUS_DEG` of REST, the two declared contacts are allowed in flight as well as at pose `rest`, while the model depth stays within that bound after every leg and each contact's normal force stays at or under `RESEAT_CONTACT_FORCE_FACTOR` (1.5, owner-set) times its settled-at-REST force (§2.5). The retreat gets neither.
  - 2026-11-29 (owner decisions, the force cap and the lift-and-lower): **(3)** The force cap of §2.5 applies to EVERY window of a `RESEAT_REST` flight, windows judged at pose `rest` included (the route exception that allows the contacts at pose `rest` no longer short-circuits it), and its baseline is REST as normally reached: `LOWER_TO_REST` flown from PRESENT in the same world, re-measured, with the earlier measurement kept in the baseline file's history. Arriving with the thumb pressed at 3–5 N is not the REST state the rest of the system assumes, so it is not a successful re-seat. **(4)** A new re-seat candidate, `reseat:lift_lower` (§1): lift the arm off the board to REST_OUT, then fly the measured final approach of `LOWER_TO_REST` (REST_OUT to REST), judged by the same rules as the direct re-seat. The order in a re-seat context with goal REST (or no goal) is: direct re-seat, lift-and-lower, then the checked retreat to PRESENT followed by `LOWER_TO_REST` flown as the measured route (judged by its own rules). With goal PRESENT (a wave) §2.3's needed-posture ranking is kept and a re-seat or retreat that ends at PRESENT ends there, the instruction continuing from it.
  - 2026-11-30 (owner decision, the look in a robot's own shadow): the look rule of §2.4 gets a **robot-body-only exemption**, with two bounds, both provisional in `recovery_defaults.py`. **(a)** a candidate's look may proceed with points unseen only if those points are hidden SOLELY by the robot's own bodies (torso, head, pedestal, either arm's links), at every pose taken, and they are at most `LOOK_ROBOT_SHADOW_MAX_FRACTION` (2 %) of the candidate's sampled swept points (after the start-volume exclusion; the next entry narrows the denominator to the points inside the workspace); above that it refuses as before. **(b)** any such exempt point above the board area must be covered by a FRESH board read (taken since the last arm motion) showing its cells empty or a known object; otherwise the candidate refuses, naming the bound. A point hidden by the board, the table or a part, or out of frame at every pose, still refuses; exempt points outside the board area are guarded by the model check. The exempt count and where the points are are recorded and shown on the proposal card. The look planner also chooses its neck poses by PREDICTED LINE OF SIGHT from the kinematic and scene model (never a render), not by framing alone. Why: the offline look-coverage analysis (2026-11-30) found the robot's own torso and shoulder hide part of every candidate's swept volume from every neck pose (best coverage per start 83-98 %), none by the board, the table or a part. See §2.4.
  - 2026-11-30 (owner decisions of the day, three, recorded together): **(1)** the robot-shadow exemption with its two bounds (the entry above, §2.4 item 5). **(2)** The look grades only the swept points inside a WORKSPACE (Option 1, §2.4 item 6): the `table_top` footprint from the table surface up to `LOOK_WORKSPACE_HEIGHT_M` (0.302 m), less a keep-out column round each of the robot's fixed bodies. Bound (a) at 2 % and bound (b) apply unchanged inside it, and the denominator of bound (a) is the inside points. A swept point outside it is guarded by the model check alone: counted, recorded with a location summary and shown on the card, and never a refusal reason. The look's neck poses are chosen on the inside points only. Why: the offline workspace analysis (2026-11-30) found that the points beside the torso, pedestal and shoulder cannot be seen from any neck pose and lie inside the table footprint and under the height, so no pose planner and no height alone could pass them; the 22 offline starts gave 0 recoveries with the footprint and the derived height alone, 4 with the height cut to 0.25 m, and 14 with the keep-out columns. **(3)** The keep-out: the xy extent of the torso, the pedestal and the right shoulder (from the compiled model), grown by `LOOK_WORKSPACE_KEEPOUT_M` (0.05 m), from the surface up to the workspace top. Height and margin are provisional constants (`recovery_defaults.py`, §0.1); a test holds the height to its derivation (`max(POINT_LIFT_MAX, CraneSpec.via_rungs x rung_m + the tallest manipulable part)`). The stuck starts that remain (the five thumb starts, the two A2 starts that rule 4 refuses at the start, and A1 yaw -9, whose retreat stops on the forearm's REST contact) are reported with their causes and given NO allowance. The mast is in neither the scene model nor the physics: recorded in §2.4, sim issue #245 ("Model the mast (geometry and collision) before any robot transfer of the recovery look"); it does not block #213 because nothing in the simulator can collide with it.
  - 2026-11-28 (amendments): (1) the §4 strategies (re-pick and re-place, rotated-block grasp, top-down cylinder grasp, and the orientation classes they use) stay in learning mode at first. Each moves into normal mode only after it has passed its acceptance scenarios and the owner has promoted it (`PROMOTION_K` clean runs plus owner approval). Promotion is stored as a promoted-strategy record, shown in the panel and the run manifest, and reverted by any unclean normal-mode run (§4, §5.5, §6). (3) Head follow keeps its own switch, ON by default in the sim once #215 is merged, OFF in the normal-mode regression, and never applies to the robot (§7). (4) Normal-mode recoveries are also written to the experience store, tagged `mode: normal` and unrated; unrated records never count toward promotion (§5.4, §6, §8 N2). (5) Stuck-run targets: normal mode 0 in A1–A3 and today's count in A4–A10, learning mode 0 in all ten, and the normal-mode targets tighten as strategies are promoted (§8). Accepted as written: (2) the override is reachable only after #214a (§3), and (6) the config path `src/reachy_ai/tasks/recovery_defaults.py` with `PROMOTION_K` = 3 as an owner setting (§0.1).
  - 2026-11-30 (owner decisions for #214a, sim #250): build the learning-mode switch (sim only, `normal` by default, locked during motion), the proposal set, the operator override to PRESENT or REST with its second confirm ("move despite the consequence"), ratings, experience records (normal-mode recoveries unrated), and promotion with the OWNER'S APPROVAL IN THE PANEL, **recorded with who and when, and revocable** (§5.4, §5.5; revocation is recorded with who, when and why, and a revoked record is out of force at once and needs the whole rule again). The readings #214a made where this note was silent are listed in §9.2 for review.
  - 2026-12-01 (owner decisions on #253 and for #248): **(1)** the readings of §9.2 are accepted, except reading 2: the override's candidates are ranked FIRST by their predicted contact with, and displacement of, movable objects (fewest and least), then by the current keys (§3). #253 was merged with reading 2 as built; the new order came with #248. **(2)** #248: before flight, the first leg(s) of each ranked recovery candidate are rolled out in a copy of the simulator at its current state (same physics, same command profile, no effect on the live simulation). A candidate is refused when its rollout increases any start contact's depth or force, creates a new contact the existing rules do not allow, or moves an object beyond `OBJECT_DRIFT_TOL`. Surviving candidates are ranked by the rollout, and the rollout's predicted object contacts and displacement rank the override's choices. Thresholds are unchanged and the kinematic checks stay as they are (the rollout only adds refusals). The rollout result is recorded in each proposal and recovery record, and its time is bounded (§2.6). The readings #248 made are listed in §9.3 for review.

## 0. The problem, and what does not change

The arm gets stuck in two ways today, and both are correct refusals with no way out:

- **No posture.** `tasks/rig_motion.travel()` raises `RecoveryNeeded` when `rig_routes.posture_of()` finds no named posture. That check allows 8° on the four `GROSS_JOINTS`. The message is: "I will not guess a path from here." A REST that physics pulled out of tolerance, for example the forearm and gripper sagging, is refused in the same way as an arm in the middle of the board.
- **No way out.** `crane_pick_live.withdraw()` raises `_Halt("withdrawal refused …")` when `plan_way_out` finds no direct, sideways or separating way out (ADR-0008). The open hand is then left beside the part until a simulator reset. The 2026-10-07 case is one example: 0.46 mm of finger clearance against a 0.494 mm allowance.

This note adds **checked ways out** (the re-seat and the checked retreat, in both modes) and, in learning mode, an **operator override**, **alternative strategies** and a **memory** of the ones that work. An alternative strategy that the owner has promoted (§5.5) also becomes available in normal mode. Three rules hold throughout:

1. **Layer (a) stays the safety layer.** Planned routes, preflight, the whole-arm check, the contact rules and the evaluators are unchanged. With the learning mode at `normal` (the default, §6), the system behaves as it does today **except for the checked recovery paths** (the REST re-seat (§1) and the checked retreat (§2)) **and any strategy the owner has promoted** (§5.5). Each of the two recovery paths is offered with its operator confirm, and it flies only if every check passes: the model check including the #55 rule, the look, and the contact monitor during the slow flight. Every other refusal and every non-recovery path is unchanged, except a case that a promoted strategy now takes, which flies only after that strategy's own checks and the operator confirm. The override, ratings and learned edges exist only in `learning` mode, and so does every alternative strategy that has not been promoted. Neither a recovery nor a promoted strategy loosens a threshold, in either mode. The release force (`CraneSpec.release_force_n` = 0.5 N), the prediction tolerance, `WHOLE_ARM_MARGIN_M` = 0 and D6 all stay as they are.
2. **Simulator only, in either mode.** Every new motion path refuses unless the backend is `mujoco-remote` and the run's `SimulatorIdentity` names a simulator. The robot uses none of this until reachy-tabletop-ai#66 opens it explicitly.
3. **Truth is labelled, never substituted.** Until the perceived scene (P3) exists, the checks run against the scene model with the simulator's live poses. Any input taken from simulator truth is recorded as `input_source: sim_truth`. The camera look (§2.4) is graded against truth, not fed by it. When perception arrives, perceived obstacles may only **add** refusals. Perceived free space never overrides the model.

### 0.1 Provisional defaults and their one config file

Every numeric default this note introduces without a measurement is **provisional**. They all live in one new module, `src/reachy_ai/tasks/recovery_defaults.py`, as named constants. No other file carries these numbers, and the sections below point to the constant by name. The values in force are written into every run manifest and every record.

Each value is checked against the acceptance set A1–A10 (§8), and is changed only by a PR that records the A1–A10 evidence for the old and the new value.

| Constant | Provisional value | Unit | Used in | Checked against |
|---|---|---|---|---|
| `RESEAT_RADIUS_DEG` | 25 (was 20; owner, 2026-11-30) | deg per gross joint | §1, §2.3 rule 4 | A1 (9–20° out must re-seat), A2 (beyond the radius must go to the retreat). Raised because the physics overshoots a seeded start: A1 seed 5 was seeded inside 20° and settled 20.2° from REST, outside the re-seat and the start exemption |
| `RESEAT_LANDING_MARGIN_DEG` | 2 | deg | §1 | A1: `posture_of` recognises the posture after every seeded re-seat |
| `RECOVER_SPEED_DEG_S` | 10 | deg/s, gross joints | §2.5 | A1–A3, A9: no spurious tracking stop, time to recover |
| `RECOVER_LEG_MAX_DEG` | 5 | deg per leg | §2.5 | A1–A3, A9: a stop takes effect within one leg |
| `RETREAT_LIFT_STEPS_M` | (0.05, 0.10, 0.15) | m | §2.1 | A2, A3: which `lift_traverse` candidates pass; 0.05 is the existing `POINT_LIFT_STEP` |
| `LOOK_MAX_POSES` | 4 | neck poses | §2.4 | A1–A3, A9: look coverage reaches full, or the candidate is refused |
| `LOOK_ROBOT_SHADOW_MAX_FRACTION` | 0.02 | exempt points / sampled swept points inside the workspace, after the start-volume exclusion | §2.4 | A1–A3: the share of candidates whose look proceeds (best observed coverage 98.3 %) |
| `LOOK_WORKSPACE_HEIGHT_M` | 0.302 | m above the table surface; equals `max(POINT_LIFT_MAX, CraneSpec.via_rungs x rung_m + the tallest manipulable part)`, held to that by a test | §2.4 | A1–A3: the share of candidates whose look proceeds, with the points above it counted and shown on the card (owner decision 2026-11-30) |
| `LOOK_WORKSPACE_KEEPOUT_M` | 0.05 | m the keep-out column of each fixed body (torso, pedestal, right shoulder) is grown by | §2.4 | A1–A3: the share of candidates whose look proceeds (5, 10 and 15 cm gave the same offline; owner decision 2026-11-30) |
| `LOOK_BOARD_READ_MAX_AGE_S` | 60 | s, panel monotonic clock; the read must also be taken after the last arm motion | §2.4 | A1–A3: the read is taken during the look, seconds before the confirm |
| `LOOK_BOARD_CELL_MARGIN_M` | 0.02 | m outside a cell's footprint that still maps an exempt point to the cell | §2.4 | A1–A3: the cells the exempt points need |
| `LOOK_NECK_OFFSET_DEG` | 1.5 | deg the neck may sit from its commanded pose; a framing margin of `f * tan` pixels in the look plan | §2.4 | A1–A3: coverage by the grade with and without the offset |
| `ORIENTATION_UPRIGHT_MAX_DEG` | 15 | deg from vertical | §4.2 | A5 (rotated blocks stay `upright`), A6–A8 (class chosen as expected) |
| `ORIENTATION_LYING_MIN_DEG` | 75 | deg from vertical | §4.2 | A6, A7 (lying parts are classed `lying`) |
| `START_CLUSTER_BIN_DEG` | 5 | deg | §5.2 | A10, A1, A2: seeded repeats share a context key, different starts do not |
| `RESEAT_CONTACT_FORCE_FACTOR` | 1.5 | × the pair's settled-at-REST normal force | §2.5 | A1: no spurious force stop in a re-seat; added by #213, owner-set 2026-11-29 |
| `SEED_POSE_JITTER_MM` | 5 | mm | §4.6 | A10 |
| `SEED_YAW_JITTER_DEG` | 5 | deg | §4.6 | A10 |
| `HEAD_FOLLOW_SPEED_DEG_S` | 40 | deg/s, neck | §7 | A1–A10: "in both frames" rate at the per-phase confirmations |
| `HEAD_FOLLOW_RATE_HZ` | 5 | Hz | §7 | A1–A10, as above |
| `HEAD_FOLLOW_DEADBAND_DEG` | 2 | deg | §7 | A1–A10, as above |
| `CONFIRM_WINDOW_M` | 0.015 | m, radius at the tip's depth (the sim converts it to pixels per eye) | §7 | A1–A10: the "hidden" rate at the per-phase confirmations (added by #215) |
| `CONFIRM_DEPTH_TOL_M` | 0.04 | m, how much nearer than the tip a non-hand surface may be and still let the tip be seen | §7 | A1–A10, as above (added by #215) |

`PROMOTION_K` = 3 (§5.4, §5.5) is read from the same module so that there is one place to look, but it is an **owner-set value, not a tunable** (the module path and this value were accepted by the owner on 2026-11-28). It is not in the table, and an evidence PR does not change it. Existing constants such as the 8° posture recognition tolerance, `TRACK_TOL`, `FEEDBACK_STALE_S`, `OBJECT_DRIFT_TOL` and the `CraneLimits` values are not touched by this module.

## 1. REST re-seat: the minimum correction

Available in `normal` and `learning` mode.

**When.** `posture_of()` returns None, but for one named posture P (REST or PRESENT) every gross joint is within the **re-seat radius**.
- Provisional default: 25° per gross joint (`RESEAT_RADIUS_DEG`, §0.1; 20° until the owner decision of 2026-11-30, because the physics carries an A1 start seeded at 20° just past it).
- If more than one posture qualifies, take the nearest by the largest gross-joint error.
- Outside the radius for every posture, go to the checked retreat (§2).

**Registered tolerance.** This is the posture's own recognition tolerance, 8° on `GROSS_JOINTS`. It is the number `posture_of` uses, and the reason `LIFT_TO_PRESENT`'s 8° waypoint tolerance matches it. The re-seat must land where `posture_of` will recognise P, not merely where a route would accept it.

**The minimum correction.** It is the smallest joint move that brings the arm inside the registered tolerance with room to spare:
- **Gross joints.** Let `e_j = present_j − P_j`. A joint with `|e_j| ≤ 8 − δ` does not move. Any other joint moves to `P_j + sign(e_j)·(8 − δ)`. The landing margin δ is a provisional 2° (`RESEAT_LANDING_MARGIN_DEG`, §0.1). It allows for the final tracking error that `fly_route`'s re-stream passes leave, so that a re-seat which arrives is also recognised. This is the lesson recorded on `_PRESENT_GUARD`: "a route that says it got there and a posture check that says it did not".
- **Gripper.** It moves to P's aperture only if the hand is wider than that. REST is SHUT (`rig_routes.SHUT`), and the footprint guard sizes the hand to its aperture, so an open hand on the margin is the wide hand it assumes away. Shutting a hand only narrows it.
- **Forearm yaw, wrist pitch and wrist roll** are held. They do not decide the posture, and moving them is not part of a minimum correction. They are still in the clearance model, because the hand's shape at its present angles is what gets checked.

**Sequence.**
1. Check the correction path: the #55 rule (§2.3) over the whole arm.
2. Look (§2.4).
3. One operator confirm.
4. Slow flight with the contact monitor (§2.5).
5. `posture_of` must now return P, otherwise the re-seat failed and is recorded as such.
6. The original instruction continues through `travel()`, unchanged.

In `normal` mode all of steps 1–5 apply as written. A failed check at step 1 or 2 refuses the re-seat, and the refusal is today's.

**Lift and lower** (`reseat:lift_lower`, owner decision 2026-11-29). In a REST re-seat context (no posture, and REST is the posture within `RESEAT_RADIUS_DEG` on every gross joint; never anywhere else) a second re-seat candidate is built: lift the arm off the board to REST_OUT with a joint move, then fly the measured final approach of `LOWER_TO_REST` (REST_OUT → REST). A variant lifts the pad point straight up by `RETREAT_LIFT_STEPS_M[0]` through the IK first (the `lift_traverse` pattern), to leave the board cleanly; both are built. Each is judged by exactly the rules of the direct re-seat: the #55 rule including rule 4's exemptions and bound (§2.3), route `RESEAT_REST` for the contact monitor, the in-flight allowance and the whole-flight force cap (§2.5). **Order and goal.** With the goal REST (the instruction needs REST, or nothing): the direct re-seat first, then lift-and-lower (shortest swept joint length first), then the checked retreat to PRESENT (§2.3 order), then a retreat that lands on REST directly (by a path nothing measured, with no force cap; it comes last); a retreat that ends at PRESENT is followed by `LOWER_TO_REST`, flown as the measured route and judged by its own rules (route `LOWER_TO_REST`, the footprint check), and the recovery ends at REST. With the goal PRESENT (a wave): §2.3's needed-posture ranking applies, whatever arrives at PRESENT ranks first and ends there; there is no follow-on. When a flown proposal stops, the caller re-plans from where it stopped and takes the first proposal of a kind it has not tried (direct re-seat, lift-and-lower, then a retreat), at most three proposals, then reports the arm stuck.

**Contacts.** A re-seat onto REST ends with the forearm and the hand's palm and back on the board margin, as `LOWER_TO_REST` does. Two rows are added to `contact_rules.ROUTE_EXCEPTIONS` for route `RESEAT_REST`: `r_forearm` and `r_gripper_thumb` on SUPPORT, at pose `rest` only, with the same reasons as the `LOWER_TO_REST` rows. A re-seat onto PRESENT declares no exception.

## 2. Checked retreat from anywhere

Available in `normal` and `learning` mode, with the operator confirm and every check below passing in both. The modes differ only in what happens when no candidate passes: `normal` ends in today's refusal, and `learning` offers the override (§3).

### 2.1 Targets and candidates

The targets are the nearest safe postures: **REST_OUT, PRESENT and REST**.
- REST_OUT is a waypoint, not a posture. A retreat that ends there finishes on the remaining measured legs: REST_OUT → REST, the tail of `LOWER_TO_REST`, or REST_OUT → PRESENT_SHUT → PRESENT, the tail of `LIFT_TO_PRESENT`. Those legs are flown as recorded, through the #82 footprint check.

There are three kinds of candidate path, each built for every target:

| Kind | Path | Built with |
|---|---|---|
| `joint` | straight joint-space interpolation to the target | `G.densify` |
| `lift_traverse` | the tip raised straight up by 5, 10 or 15 cm (the `POINT_LIFT_STEP` pattern; the steps are provisional, `RETREAT_LIFT_STEPS_M`), then joint interpolation to the target | `planner.solve(…, maximise_clearance=True, from_joints=…)`: the planner's IK, scored on whole-arm clearance, as `point_at` uses it |
| `reverse` | the interrupted ability's own commanded path, reversed back to its last checked rung, then that ability's onward route to PRESENT | the crane's `st["cmd"]` history and `_onward(plan)`; the side-on grasp's equivalent |

Every path starts at the **measured** pose. Where the arm has a last commanded pose, the prediction includes the measured joint offset (`grasp_alignment.joint_offset`), as the crane's withdrawal does. Sampling follows `check_arm_path`: ≤ 2° joint steps, and 0.25° where the pad OBBs are judged.

### 2.2 The model check

For every sample:
- the whole-arm clearance against every obstacle (`planner.path_clearances` / `check_arm_path`, `include_static=True`), with the object poses updated from the live state (`SceneModel.update_poses`) and the hand at the aperture it will have during that leg;
- when the hand is beside a part, the thumb and finger OBBs against the part's measured box (`grasp_alignment.obb_separation`, as `_pad_series` does) and the table clearance (`G.table_clearance`).

The allowances are the existing ones, and none is re-derived here: the prediction tolerance (`prediction_tolerance`, at most 0.494 mm) for the pads, and `WHOLE_ARM_MARGIN_M` = 0 for the links. Item 4 of the roadmap's deferred list, the margin assessment, still stands.

### 2.3 The #55 rule

This is the rule proposed in the roadmap's "Deferred under #55" entry. It generalises ADR-0008's separating retreat (`judge_way_out(separating=…)`, `CraneLimits.separation_start_floor_m`) from two pads to every checked pair of the arm.

Let `c_i(s)` be the clearance of pair *i* (link or pad, against an obstacle) at sample *s*, and `A_i` its allowance. Let `V = { i : c_i(0) < A_i }` be the pairs that start under their allowance. A candidate passes only if:

1. **No deep start:** for every *i* in V, `c_i(0) ≥ −separation_start_floor_m` (0.5 mm). An arm already further into something is not retreated automatically. In learning mode on the simulator only the override (§3) can move it. In `normal` mode it stays refused.
2. **Strictly separating:** for every *i* in V, `c_i(s+1) > c_i(s)` at every sample until `c_i ≥ A_i`, and `c_i ≥ A_i` from then on.
3. **Nothing else gets worse than allowed:** for every *i* not in V, `c_i(s) ≥ A_i` at every sample.
4. **The table:** no arm link below the table surface (`table_clearance ≥ 0`), except the **declared REST support pairs** (owner decisions 2026-11-29). These are the forearm, the thumb pad and the palm against the table or support (the contacts of §1), and nothing else: never the finger pad, never the upper arm, never any other object. Depth below the table is `−table_clearance`. They are exempt:
   - **from the start**, when the start is within `RESEAT_RADIUS_DEG` of REST on every gross joint (outside that radius there is no start exemption): at **every sample** of the path such a pair is **no deeper than max(its start depth, its declared REST depth)**. A pair that starts above the table is therefore bounded by its declared REST depth;
   - **at the end** of a path that arrives at REST, from the first sample from which the arm stays within the posture tolerance of REST (without a start exemption it is exempt only there): on arrival each exempt pair is **no deeper than its declared REST depth**.
   - **A retreat's start exemption is the separating one** (owner decision 2026-11-30, `retreat_rule_version` 2). For a checked retreat (`joint`, `lift_traverse`, `reverse`; not the re-seat or lift-and-lower, which keep the bound above), a pair may be below the table at the start only if its depth **strictly decreases** from the first sample until it clears (`c(s+1) > c(s)` while `c(s) < 0`), so it never exceeds its start depth. Once clear it is held to the surface. A pair that starts on or above the table gets no start exemption. A pair that never clears fails unless the path arrives at REST. There is no other allowance: the end-at-REST exemption is unchanged, and a sample it covers passes whichever way the pair began. The start is still gated by `RESEAT_RADIUS_DEG`. The verdict records each pair that used it (`retreat start: strictly separating`, its start depth, the samples it covered and where it cleared).

   The declared REST depth of a pair is the model's own table clearance for it at `rig_routes.REST` (hand shut), computed and never typed into the rule. A test pins today's values (thumb pad 16.8 mm, palm 7.2 mm and forearm 0.36 mm below the surface, in FWDCenterLabSivaPool) so that a geometry change (#210) is noticed. The contact monitor stays on (§2.5). The verdict and the proposal's `checks` record every exemption the path used: the pair, why (`start within the reseat radius of REST`, `end at REST`), its declared REST depth, **the bound used** (value and whether it is the start depth or the declared REST depth), its depth profile (start, minimum, maximum and end clearance, the greatest depth and the number of samples) and the sample at which it cleared or the arm arrived (§5.1).

The rule is versioned (`retreat_rule_version`, starting at 1) and recorded with every verdict.

**Ranking.** Among passing candidates, the target the original instruction needs comes first, for example PRESENT when the instruction was a wave. (In a re-seat context with goal REST or none, the direct re-seat and the lift-and-lower of §1 come before the retreats.) Then the shortest swept joint length, then the largest minimum clearance after V has cleared. In learning mode, a stored strategy for the same context (§5) is ranked ahead of the defaults when it passes. `normal` mode ranks no stored strategy. The strategies promoted under §5.5 are separate proposals in `normal` mode, not retreat candidates.

### 2.4 The look: unseen space is not free space

The look runs before the confirm, and the confirm shows what was seen.

1. **Swept volume.** Sample `kinematics.link_capsules` along the chosen path at the check's sample spacing: each capsule's end points and a ring of surface points at its radius. These are the points that must be seen, those inside the workspace of item 6; the others are counted and never graded.
2. **Zoom OUT.** Send `ZoomCommand` with `out`, the widest field. Zoom changes the focal length, so the projection must use **OUT intrinsics** derived from `zoom.fov_y_for_level`. `gaze.CAMERAS` holds the measured INTER focal lengths and must not be reused at OUT. The pitch bias (`PITCH_BIAS_DEG`) is a parallax correction and does not depend on zoom. The distortion profile at OUT is approximate (`native_mujoco/zoom.py`), and the record says so.
3. **Neck poses.** Use a greedy cover. Search neck (pitch, yaw) inside `PITCH_LIMITS`/`YAW_LIMITS`, as `gaze.board_view_pose` does, up to 4 poses (provisional, `LOOK_MAX_POSES`). **The cover is by predicted line of sight** (owner decision 2026-11-30): the pose that puts the most remaining points in both frames AND past the robot's own bodies and the scene's static geometry, predicted by `visibility.VisibilityModel` from the MODEL, never from a render: the torso box, the pedestal and the right shoulder ball (fixed), the right arm's link capsules and joint balls at the START pose (`kinematics.link_capsules`), and the scene model's table, colliding statics and known parts at their live poses, ray-cast from each eye at the OUT intrinsics, each ray cut `CONFIRM_DEPTH_TOL_M` short of its point as the grade does. The head and the left arm are left out (the eyes are in the head; the left arm's geoms are in a group the renderer does not draw). Each pose still lists every point framed at it, because the grade needs the hiding body of the points that stay hidden; poses left over frame what no pose frames. Aim only through `gaze` (`neck_angles_for` and direct neck joint goals), never through the SDK's head IK, which still has the old error (#222). **The neck's steady offset** (the neck holds about 1.3° off its goal at high pitch) is a MARGIN in the plan: a point counts as predicted seen only `LOOK_NECK_OFFSET_DEG` inside the frame; the look job reports the neck's measured pose and calls the neck settled when it has stopped moving within that allowance, and the grade is always taken at the pose the neck actually holds.
4. **Seen means in both frames and not hidden.** A point the cameras cannot reach is unseen, and so is a point hidden behind another body, including the arm itself. In the sim, "hidden" is graded from MuJoCo depth and segmentation at the same `sim_step` as the stereo pair, with no own-body exemption, and the grade names the HIDING BODY of every hidden point per eye (swept capture capability version 2: `hider_left`/`hider_right`, `hider_names`, `hider_classes` of `robot`, `part` or `board`). This grading is recorded and never fed back as obstacle data.
5. **Decision.** Every point seen: proceed to the confirm. Some point unseen: look again with another pose. When no pose is left, a point is **exempt** if it is unseen at every pose taken, hidden at one or more, and every hider recorded for it is one of the robot's own bodies (torso, head, pedestal, either arm's links). The candidate proceeds only if both bounds hold: **(a)** the exempt points are at most `LOOK_ROBOT_SHADOW_MAX_FRACTION` of the candidate's sampled swept points (the denominator is every swept point inside the workspace of item 6, after the start-volume exclusion of item 1; it is recorded); **(b)** every exempt point above the board (its xy inside the board footprint, above the board surface) is covered by a FRESH board read showing the cells under it (`LOOK_BOARD_CELL_MARGIN_M` grown) empty or occupied by an object the scene model knows. A read is fresh when it was taken after the last arm motion (the executor's motion epoch is unchanged) and not older than `LOOK_BOARD_READ_MAX_AGE_S`; the panel takes one as part of the look, and again at the confirm. A cell that is unread, unknown or occupied by something unknown fails bound (b). Exempt points off the board are guarded by the model check, not by this bound. A point hidden by the board, the table or a part at any pose, or out of frame at every pose, is never exempt: with one the candidate is refused as before and the next is tried. The coverage fraction, the exempt count and fraction, the bound values, the exempt points' location (on or off the board, their bounding box, the body that hid most of them), the board read used (id, `sim_step`, source and the cell verdicts) and which bound refused go into the record and onto the proposal card. An unseen point is never assumed free outside this rule. **The board read today** is the panel's live scene view (the object poses from the simulator, an object missing from the snapshot left UNKNOWN), labelled `input_source: sim_truth`: the repository has the `perceived_scene.v1` contract but not the perception that produces it (P3); a P3 document is accepted as the same read (`board_bound.board_read_from_perceived`), and until then bound (b) is a guard against stale or missing knowledge of the board, not a perceived view of it.

6. **The workspace** (owner decisions 2026-11-30, Option 1). The look grades only the swept points INSIDE the workspace, and every count above (the poses, the unseen points, the exempt points, the denominator of bound (a)) is of the inside points. The workspace is built at run time from the scene and the compiled model, with no typed number (`recovery/workspace.py`): the `table_top` footprint (`SceneModel.table`, the xy extent of the object tagged `tabletop`), from the table surface (`table_surface_z`, exclusive) up to the surface plus `LOOK_WORKSPACE_HEIGHT_M` (inclusive), LESS one keep-out column per fixed body of the robot (`visibility.static_primitives()`: the torso box, the pedestal, the right shoulder ball), its xy extent grown by `LOOK_WORKSPACE_KEEPOUT_M`, from the surface to the top. The footprint edge and the top are inside; the surface is outside; the edge of a column is in the column. A scene without a table has no workspace, and then every swept point is graded. **A swept point outside the workspace** is guarded by the model check (§2.2, §2.3) alone: it is counted, summarised (count, bounding box, the reasons, the fixed body nearest to it) and shown on the card and in the record, never graded and never a refusal reason. **The poses are chosen on the inside points only** (the planner is given the inside points): the refusal conditions (a point no pose can frame, a point the poses left unframed) are defined on the inside points, so an outside point that no pose can frame must not refuse, and the pose budget (`LOOK_MAX_POSES`) is not spent on points that cannot refuse; the offline analysis found the same outcomes with the poses chosen on every point or on the inside points. **Why a workspace, and why it has columns.** The offline analysis (2026-11-30, `docs/reviews/2026-11-29-recovery/workspace_region/`) found that the points beside the torso, the pedestal and the shoulder are hidden from every neck pose by the robot's own bodies. They lie 0.26-0.29 m above the surface, inside the table footprint, under the derived height (the torso stands 4.6 cm inside the near table edge), so the footprint and the height alone did not exclude them: with those two the 22 offline starts gave 0 recoveries, with the height cut to 0.25 m 4, and with the 5 cm columns 14 (the margins 5, 10 and 15 cm left the same starts with a candidate that no pose-independent bound refuses; only 5 cm was flown). **The height** is the highest the routes and the crane put the tip or a part, `max(rig_routes.POINT_LIFT_MAX, CraneSpec.via_rungs x rung_m + the tallest manipulable part)` (0.25 and 0.18 + 0.122), and `LOOK_WORKSPACE_HEIGHT_M` is held to that derivation by a test. **The card and the record** show the inside count, the outside count with its location summary, the shadow fraction of the inside points, the constants in force and one line of the mast caveat below.

**The mast gap.** The mast is in neither the sim's scene model nor its physics (the scene header says "NOT MODELLED YET: the mast"), so "the rig there is fully modelled" does not hold for it. In the simulator nothing can collide with a mast that is not there, so this does not block #213. But the rule above leaves everything outside the workspace to the model check, and the model check cannot guard against a body it does not contain. It is sim issue **#245**: "Model the mast (geometry and collision) before any robot transfer of the recovery look". The card says so in one line.

Until P3 exists the look does not add obstacle data. Its job in the sim is to prove that the operator, and later perception, could see the swept space, and to keep the views. Once P3 exists, any perceived occupancy inside the swept volume that the model lacks becomes a refusal.

### 2.5 Slow flight with the contact monitor

- **Speed.** At most 10°/s on the gross joints (provisional, `RECOVER_SPEED_DEG_S`). That is slower than the measured routes: `REST_OUT` takes 3.0 s for about 25–40°. The path is flown in legs of at most 5° (provisional, `RECOVER_LEG_MAX_DEG`), with `rig_motion.sdk_move` (the SDK's minimum-jerk `goto`) and `fly_route`'s re-stream passes, so a stop takes effect within one leg.
- **Monitor.** `native_mujoco/contact_accumulator.ContactAccumulator` runs during every recovery flight. Today it is gated behind the server's `--record`, so a runtime switch is added for the recovery window. It also covers only arm/object pairs, so the arm/support pairs (`table_top`, `board`) are added. The cost per step stays the ID-filtered path (`add_step_from_data`).
- **Judging.** Each drained window is judged by `contact_rules.judge` under a new `Phase.RECOVER`. No rule allows anything new in RECOVER, so only the REST exceptions (§1) apply.
- **What stops the flight:**
  - a contact that is not allowed;
  - any pad force above `CraneLimits.contact_force_n` (0 N);
  - any tracked object moving more than `CraneLimits.object_moved_m` (0.2 mm);
  - live feedback older than `FEEDBACK_STALE_S` (0.5 s);
  - a waypoint that does not converge (`RouteError`).
- **The REST re-seat's two declared contacts, in flight** (owner decision 2026-11-29). For route `RESEAT_REST` only, flown from within `RESEAT_RADIUS_DEG` of REST on every gross joint, `r_forearm` and `r_gripper_thumb` on the support are allowed **in flight** as well as at pose `rest` (§1), under two bounds, either of which, exceeded, stops the flight like any other disallowed contact: **(a) depth**: after every leg, at the *measured* joints, the model's table clearance of each exempt pair is within the §2.3 rule 4 bound (max of its start depth and its declared REST depth); **(b) force**: the contact's normal force (the monitor window's maximum of the per-step force summed over the pair's contacts) is at most `RESEAT_CONTACT_FORCE_FACTOR` × that pair's normal force with the arm settled at REST in the same scene. That baseline is measured offline by `tools/rest_contact_baseline` and stored in `src/reachy_ai/tasks/recovery/rest_contact_baseline.json` (scene, model sha256, MuJoCo version, method, settle time, values); it is loaded by the flight, and a test holds it to the scene and model it names. **The cap applies to every window of the flight, windows judged at pose `rest` included** (owner decision 2026-11-29): the route exception that allows the contacts at pose `rest` does not short-circuit it. **The baseline is REST as normally reached**: `LOWER_TO_REST` flown from PRESENT (PRESENT → PRESENT_SHUT → REST_OUT → REST, each waypoint as the route flies it), settled, in the same world; the earlier measurement (REST commanded from the home keyframe) is kept in the file's `history`. A pair with no contact at REST has a baseline of 0 N and a cap of 0 N: any force stops the flight (no floor is invented). Today's values (MuJoCo 3.11.0): forearm 5.12 N (10.93 N when commanded straight to REST), thumb frame 0 N. **The retreat gets no such allowance.**
- **A retreat's start contacts, in flight** (owner decision 2026-11-30). For a retreat flown from within `RESEAT_RADIUS_DEG` of REST, never the override, a declared REST support pair (`r_forearm` or `r_gripper_thumb` on the support, never another body or an object) in contact in the window before the first leg may stay in contact only while its **depth and normal force strictly decrease until it clears, and never exceed their start values**. Per window: the end values (`last_depth_m`, `last_force_n`: the pair's penetration and force sum at its last contact step, contact monitor version 2) must each be strictly below the previous window's, the first compared with the window before the flight; and the window's maxima (`deepest_m`, `max_force_n`) no higher than that first window's. The pair has cleared at the first window it is absent from. From then on, and from the first window that breaks the conditions, it is judged by the contact rules like any other contact (a route exception at pose `rest` still applies). There is no other in-flight allowance for a retreat. The flight records the pairs, their start values, every window judged, where each cleared or broke and which pairs used it (`retreat_start_exemption`). A server without the end values gives no exemption. Every contact the allowance lets stand is recorded: its steps, deepest MuJoCo penetration, maximum normal force, the cap, the model depth bound and the greatest model depth seen.
- **A stop** halts streaming and holds the commanded pose. There is no automatic replan. The outcome is recorded. In `normal` mode the refusal stands and nothing further is offered. In learning mode a new proposal set is offered (§6).
- **Arrival.** The flight has arrived only when `posture_of` recognises the target, or for REST_OUT, when the remaining measured legs have been flown.

### 2.6 The physics rollout of the first legs (#248)

The model check (§2.2, §2.3) judges a path in the kinematic model. #247's evidence is that physics disagrees at the start: every retreat from a start with a REST support pair in contact pressed that pair harder in its first leg (the forearm 5.1 → 16.6 N in A1 seed 1), and the strictly separating start rule stopped it in flight. So before a candidate is offered, and again before it flies, its first legs are flown in a COPY of the simulator (owner decision 2026-12-01).

- **Where.** The native server, behind the read-only `rollout` message (`docs/remote_protocol.md`). The sim thread copies the model, the data and the actuator controller's state between two steps. A worker thread steps the copy; `mj_step` releases the GIL, so the live loop keeps its rate. The live simulation is never stepped, edited or reset (CLAUDE.md rules 7 and 8). One copy serves every candidate of a plan, so their results compare.
- **What is flown.** The candidate's first `ROLLOUT_LEGS` (6) flight legs (`flight.split_legs`: ≤ 5° each at 10°/s), with the flight's command profile: the SDK's minimum-jerk `goto` from the joint's last commanded GOAL (the SDK starts a goto from `goal_position`, not the present position) sampled at 100 Hz and applied at the bridge's 20 ms cadence, then the flight's re-stream passes (`TRACK_TOL`, 5 retries). A compliant arm is stiffened in the copy, holding where it is, as the flight's `turn_on` does. Not modelled: the jitter of the SDK and bridge loops, and the pause between legs while the flight reads its monitor.
- **What is measured.** With `contact_monitor.RuntimeContactMonitor` itself: a start window (`ROLLOUT_HOLD_S`, 0.1 s, goals unchanged) and one window per leg, each with the pairs (`steps`, `deepest_m`, `max_force_n`, `last_*`), the pad force, the tracked objects' positions and the arm's joints.
- **Refused** (`rollout.py`, rule version 2 since #248b), when in the rollout:
  1. a **start contact** (a pair in the start window) gets worse: in a leg window before it has cleared, its `deepest_m` or `max_force_n` exceeds its start-window maximum;
  2. a **new contact** (not in the start window, or back after clearing) is one the existing rules do not allow, judged by the flight's own judge (`flight.judge_recorded`: `contact_rules` under `Phase.RECOVER` with the posture and the contact route, and the REST re-seat's in-flight allowance with its depth bound and force cap);
  3. a tracked object moves more than `OBJECT_DRIFT_TOL` (0.02 m) from where it was at the end of the start window;
  4. the rollout did not cover its legs (the simulated bound `ROLLOUT_MAX_SIM_S`, 8 s, or the wall budget `ROLLOUT_BUDGET_S`, 5 s per candidate) or could not run at all;
  5. (rule version 2, owner decision D2 on PR #254, 2026-12-01) **the flight would stop**: the flight's own verdict on the same windows (`predicted_flight_stop`) is a stop by any of its rules (a retreat's start exemption broken, the pad force cap, the 0.2 mm object-moved limit, a leg that does not converge). A flight the rollout predicts will stop is not offered. It applies in both modes; in learning mode the refused candidate stays an override choice, as one failing check, like the other rollout refusals (§3).
- **Recorded with the verdict.** Every pair the rollout saw (`pairs`: the start window and every leg, each with its deepest penetration and largest force), the objects touched and moved, the predicted flight stop. The pairs are what the override's flight accepts within bounds (§3).
- **Ranked** (owner decision D4, 2026-12-02). Survivors by the movable objects touched (fewest), then the largest displacement of any of them (the least, to 0.1 mm), then the EXISTING order (§2.3 and the owner's goal order of 2026-11-29), and only then, as the last tie-break, the start-contact force relieved (the most, to 0.1 N): `RolloutVerdict.survivor_key`. The relief therefore no longer lifts a retreat over a re-seat. The override's choices (learning mode) are ranked FIRST by the two object terms, then by the current keys (§3), unchanged. A movable object is a tracked object.
- **Where it runs.** In the plan, for every candidate that passed the model check (and, in learning mode, every candidate to PRESENT or REST), before the look; a refused one is listed under `refused` with the rollout's checks and stays a choice for the override. In the flight job, again, for the one proposal confirmed, from the state it is about to fly from, after the board re-check and before the motors come on: a refusal there moves nothing. The follow-on `LOWER_TO_REST` is not rolled out. **The override IS rolled out again before it flies** (owner decision D1, #248b), after the board re-check and before the motors come on, from the state it will fly from; its own refusals do not stop it (it is flown despite them), what it changes is what the flight accepts and whether the operator is sent back to the card (§3).
- **Recorded.** Each proposal, override choice, flight and recovery record carries its rollout (rule version, refused and why, the start contacts and where each cleared or got worse, the new contacts, the objects touched and moved, the predicted flight stop, the simulated and wall times, `state_sha256`). The plan's set carries the run's time, queue time and copy time.
- **Deterministic.** The same copy and request give the same windows (`state_sha256` hashes the copy's integration state and the controller's state).

## 3. Operator override to PRESENT or REST (simulator only)

**When.** Learning mode, simulator backend, and no candidate of §1 or §2 passes. The target is **PRESENT or REST** only, never an arbitrary pose. The override is **learning-mode only and sim-only**: in `normal` mode it is not offered and its endpoint refuses, and a failed §1/§2 search ends in today's refusal. The override is also **reachable only after #214a** (PR 3 of §9) has supplied the learning-mode switch. Until then the mode is fixed at `normal` and the override cannot be offered, even though its flight code (PR 2) may already exist.

**What the panel shows:**
- the best failing candidate, chosen FIRST by its physics rollout's predicted contact with, and displacement of, movable objects (fewest objects touched, then the least displacement; owner decision 2026-12-01, §2.6), then by the fewest failing checks, then the smallest worst violation;
- each failing check with its numbers: the pair, the minimum clearance against its allowance, the sample, and which of rules 1–4 failed;
- the predicted contacts, as links and objects with their predicted depths, and **the pairs the flight will accept** (#248b): the MODEL's predicted pairs and the ROLLOUT's, each with its source (`model`, `rollout`, or `model+rollout`) and, for a rollout-predicted pair, the bounds past which it stops the flight (depth at most its rollout depth + `ROLLOUT_ACCEPT_DEPTH_M`, force at most its rollout force × `ROLLOUT_ACCEPT_FORCE_FACTOR`);
- **a warning line when the choice is predicted to disturb the board** (owner decision E2, PR #257): "predicted to disturb the board: <object> <mm>" for each object its rollout predicts moving MORE than `rig_routes.OBJECT_DRIFT_TOL` (20 mm; exactly 20 mm is not over it). It is a warning, not a bound: the displacement ranking already prefers a choice within the tolerance, and a hard bound would leave the arm stuck where every choice exceeds it, so the choice is still offered;
- the stereo views from the look, with the unseen points marked.

**What the operator does.** A second, explicit confirmation: "move despite the consequence". The first confirm only selects the candidate.

**How it flies.** As §2.5, with one difference: contacts that were **predicted** for this candidate are recorded rather than stopping the flight. Any contact that was not predicted (another link, another object), any tracking departure, and stale feedback still stop it. **What is predicted** (owner decision D1, 2026-12-01, #248b): the MODEL's predicted pairs, accepted as before, plus the ROLLOUT's. Before the override flies, a fresh rollout is run in its flight job from the state it will fly from (as a proposal's is), after the board re-check and before the motors come on. A rollout-predicted pair is accepted only while a window's depth is at most the pair's `deepest_m` in that rollout + `ROLLOUT_ACCEPT_DEPTH_M` (1.0e-3, provisional) and its normal force is at most the pair's `max_force_n` there × `ROLLOUT_ACCEPT_FORCE_FACTOR` (2.5, provisional; owner decision E1, PR #257: the live thumb-cube force in A3 was 1.76-1.92 times the rollout's); beyond either it stops the flight like any other unpredicted contact. A pair both predict stays the model's unbounded acceptance. **If the fresh rollout predicts a pair, or a moved object, that the card did not show at the second confirm, nothing flies**: the job returns to the card with the new prediction, nothing is recorded as an attempt, and the operator confirms again (a new second confirm, with the words). A fresh rollout that cannot run flies nothing either.

**What is recorded:**
- `override: true`, and the operator's confirm time;
- the **accepted set** of the flight (#248b): each pair, its source and, for a rollout-predicted one, its bounds and the rollout numbers they were made of; the two acceptance constants; what the card showed; and every return to the card before the flight (the new prediction and the fresh rollout's hash);
- the failing checks and the predicted consequences;
- the **measured consequences:**
  - every contact pair the monitor saw, with its steps, maximum normal force and minimum distance;
  - each object's displacement, from its pose before against after;
  - whether the board was disturbed beyond `rig_routes.OBJECT_DRIFT_TOL` (0.02 m) (`board_disturbed`), beside what the card predicted of it (`predicted_board_disturbed` and the objects with their predicted millimetres; owner decision E2);
- the final posture, the views and the operator's rating (§5).

**Limits.** An override never counts toward promotion (§5), it can never be promoted into normal mode (§5.5), and it is never offered on the robot.

## 4. Recovery scenarios

The strategies in this section (the re-pick and re-place, the orientation classes, the rotated-block grasp, the top-down cylinder grasp) are **alternative strategies**. They stay in learning mode at first, and in `normal` mode these cases refuse as today. The one exception that needs no promotion is the checked retreat (§2), which is available in both modes and can free the arm from a refused withdrawal (§4.1, step 1).

A strategy moves into `normal` mode only when it has **passed its acceptance scenarios** (§8) and has been **promoted** (§5.5): `PROMOTION_K` clean learning-mode runs plus owner approval. A promoted strategy is offered in `normal` mode inside its recorded scope, with the same checks and its own operator confirm, loosens no threshold, and goes back to learning-only on any unclean `normal`-mode run. Its record, panel display and manifest entry are in §5.5. The strategy ids below are new names, used in the records.

| Strategy (new id) | Section | Orientation classes it depends on | Acceptance scenarios (§8) |
|---|---|---|---|
| Re-pick and re-place (`repick_replace`) | §4.1, step 3 | the class of the re-read pose, so it uses only a grasp that is itself promoted for that class | A4 |
| Rotated-block grasp (`grasp:rotated_block`) | §4.3 | `upright` | A5 |
| Top-down cylinder grasp (`grasp:topdown_cylinder`) | §4.4, §4.5 | `upright` (short cylinders) and `lying` | A6, A7 (the lying PART220 runs), A8 |
| Roll-aligned crane on a lying block (`grasp:lying_block`) | §4.5 | `lying` | A7 (the PART120 runs) |

The orientation classes (§4.2) are not promoted on their own. In `normal` mode a class is used only as part of a promoted strategy that depends on it, today's `upright` grasps are unchanged, and a `tilted` part is refused as today. A strategy that depends on a class or on another strategy is promoted only together with, or after, what it depends on.

### 4.1 Drag on release

After a release, and again after the withdrawal, re-read the part's pose. In development this is simulator truth, labelled `input_source: sim_truth`; perception comes later.

"Beyond tolerance" means the ability's own success criterion fails on the re-read pose:
- for a place (#174), D6: the centre within 1 cm of the cell centre;
- for a lift's put-back, the lift evaluator's criterion.

The release drag itself is reported, as today. Then, each step with its own confirm:
1. **Authorize the withdrawal anyway**, if it was refused, by the checked retreat (§2, both modes) or, failing that, the override (§3, learning mode only).
2. **Re-read** the part's new pose once the hand is clear.
3. **Re-pick and re-place:** plan a fresh pick from the new pose and a place at the intended cell (the `place_on_cell` ability), through the full checks.

### 4.2 Orientation classes

The class comes from the part's quaternion `[w, x, y, z]`, using the angle between the part's own axis and the world vertical:

| Class | Axis from vertical | Grasp |
|---|---|---|
| `upright` | ≤ 15° | today's grasps: the crane for blocks, side-on for tall cylinders (ADR-0011), the top-down grasp (§4.4) for short cylinders |
| `lying` | ≥ 75° | blocks: the crane with the roll aligned (§4.3); cylinders: the top-down grasp (§4.4) |
| `tilted` | between | refused, with a proposal for an operator move in the sim (`placed_by: operator_sim`, as the #216 twin does) |

The 15° band from vertical for `upright` (and so 75° for `lying`) is a provisional default (`ORIENTATION_UPRIGHT_MAX_DEG`, `ORIENTATION_LYING_MIN_DEG`, §0.1), recorded per run.

### 4.3 A yaw-rotated block

Use the crane grasp with the wrist roll aligned to the block's yaw. Fold the yaw by the footprint's symmetry: 90° for a square footprint, 180° for a rectangular one. Then choose the equivalent closing direction whose wrist roll is nearest the middle of its travel. The closing direction still goes through the existing attitude set and the planner's starting guesses, so a rotated block is planned and checked like any other.

Perceived yaw does not exist yet: the perceived scene's OD-5 refuses a box of unknown yaw. Development runs therefore use truth-fed yaw, labelled.

### 4.4 The top-down grasp across a cylinder (short and lying)

The owner decided this is **one grasp for two cases** (#214 comment of 2026-11-27, #227): the short upright cylinders PART210/211, and any lying cylinder. Neither can be grasped today:
- side-on needs the part's top at least 4 mm above its 34 mm pad height (`side_grasp_live.SideSpec.grasp_height_m` = 0.034, which keeps the level forearm off the table);
- the crane refuses every cylinder, because it closes on two flat faces.

**The grasp.** The hand comes down from above, as the crane does. The jaw closes **across a diameter**: the closing axis passes through the cylinder's axis and is perpendicular to it. The pad contact band is centred on that diameter.

| | Short upright (PART210/211: 25.4 mm tall, about 49.2 mm across) | Lying |
|---|---|---|
| Closing direction | **Free in yaw** (rotational symmetry) | Perpendicular to the cylinder's axis; yaw fixed modulo 180° |
| Contact height | Inside the part's height, with the pad bottoms clear of the table | At or just above the axis height |
| Binding constraints | Pads and palm against the table; palm above the part's top (`CraneSpec.palm_clearance_m`, 2 mm) | The same, plus the pads must clear the table on both sides of the curve |

**Free yaw is the useful property.** For an upright cylinder the closing yaw is a solver parameter, not a fixed input. That widens the set of start guesses that failed for the 25.4 mm blocks ("no grasp pose in the bounded start set", #227). It does not prove reach.

**Reach comes first.** Before any flight, build a reach map: IK at the grasp height on all 9 cells, saving the planner's `plan_grasp_starts` event (starts tried, converged within 1°, gap-centred) and the stage, rung and target of each refusal. This is also #227's first diagnostic task. The design is only worth flying where the map shows reach.

**Contact model.** The pads meet a curved surface along a line, not a face. Closure is judged by the pad OBBs against the cylinder's measured pose. Centring error across the closing axis is checked against the pad clearance allowance, so the pads do not land on the curve's flank and push the part sideways.

**Forearm.** In this grasp the forearm is above the hand, not level 34 mm above the table, so side-on's forearm-to-table constraint does not carry over. The whole-arm check still runs. It is re-checked when the #210 forearm measurement arrives.

**No tuning against the current hand.** The sim hand's geometry is known to be off (#210). Parameters are not adjusted to make the current hand pass, and results are labelled "pending #210".

### 4.5 A fallen tall part

Choose by class (§4.2): a lying tall cylinder (PART220/221) gets the top-down grasp, a block on its side (PART120/121) gets the crane with the roll aligned, and a tilted part gets the operator move. Each still meets its own blockers: PART120/121 meet the palm collision of #210.

### 4.6 PART220 repeats

Five runs with seeded variations of the start pose, about ±5 mm and ±5° yaw (provisional, `SEED_POSE_JITTER_MM`, `SEED_YAW_JITTER_DEG`), with the seeds recorded (#227's owner decision). Identical offline repeats prove nothing new, and the release threshold is **not** loosened.

## 5. The experience store: records, context keys, ratings, promotion

Ratings, the clean-run count, promotion and learned edges are **learning mode only**. `normal` mode writes only a record tagged `mode: normal` and unrated for each recovery (§6), asks for no rating, and creates no learned edge. The one thing that carries from learning mode into `normal` mode is a strategy that the owner has promoted (§5.5).

### 5.1 One record per attempt

Every pick, place, re-seat, retreat and override attempt in learning mode, and every re-seat, retreat and promoted-strategy attempt in `normal` mode (§6), writes one `TrialRecord` through `experience.store.ExperienceStore`, with `live_interactive=1`. The record is written after the lease and motion lock are released, as `web/panel_episodes.py` already does. The task spec is a new `RecoveryTaskSpec`, which adds optional fields only, so the store's schema version does not change. It records:

- **trigger**: the refusal's code and text (`RecoveryNeeded`, `withdrawal refused`, D6 failed after release, and so on);
- **start**: the seven arm joints and the three neck joints, the nearest posture and its error;
- **target posture**, and the **strategy** (`reseat`, `retreat:joint`, `retreat:lift_traverse`, `retreat:reverse`, `override`, or a grasp strategy such as `grasp:topdown_cylinder`) with its parameters;
- **path**: the commanded samples, as an artifact (`attach_artifact`);
- **checks**: for each pair, its minimum clearance and whether it was in V; the #55 verdict per rule; `retreat_rule_version`; and the **table exemptions used** (`table_exemptions`, in the verdict and in `checks`): for each exempt pair the link, the reasons (start within the reseat radius of REST, end at REST), its declared REST depth, its depth profile (start, min, max, end, samples) and the sample it cleared or the arm arrived at, plus whether the start was within the radius (`rest_exemption_from_start`), so the exemption is visible in every run that relies on it;
- **look**: neck poses, zoom, coverage fraction, unseen points, and the stereo pairs as artifacts, each carrying its `sim_step`;
- **confirms**: what was confirmed and when;
- **flight**: contacts (§2.5), stops and their reasons, and for a REST re-seat the in-flight allowance record (each contact let stand: steps, deepest penetration, maximum normal force, the force cap, the model depth bound and the greatest model depth seen);
- **outcome**: the posture reached and each object's displacement;
- **flags**: `override`, `rating`, `input_source`, and `mode` (`normal` or `learning`; a new field). A `normal` record has `mode: normal` and no rating.

### 5.2 Context keys

One canonical string, so that "the same situation" means the same thing in every query:

```
<design id or kind>@<cell>|<orientation class>|<geometry scene>
e.g.  PART210@r2c2|upright|FWDCenterLabSivaPool
```

- The geometry scene is `rig_routes.geometry_scene(scene)`, so a scene that differs only in colours shares the key (#212).
- A recovery adds the trigger code and a **start-pose cluster**: the nearest posture, plus the gross-joint error rounded to 5° bins (provisional, `START_CLUSTER_BIN_DEG`).
- A key match is necessary but not sufficient. Retrieval also requires every `experience.compatibility.IDENTITY_FIELDS` field to match and the same recorded obstacle set ("not recorded is not empty").

### 5.3 Operator ratings

`good`, `acceptable` or `bad`, with an optional note. In learning mode the panel asks for a rating after every outcome. An unrated attempt is never clean and never counts toward promotion (§5.4). `normal` mode asks for no rating, so its records stay unrated (§6).

**Ranking** uses the existing lexicographic tiers (`evaluation/ranking.py`: valid, safe, successful, accuracy, effort, duration). The rating is inserted as a tier after `is_successful`, and `bad` takes a strategy out of the candidates for that context. Stored strategies for the same context are proposed before the defaults.

### 5.4 Promotion to a measured edge: K = 3 plus approval

K = 3 is an owner-set value (`PROMOTION_K`), not a provisional default and not a tunable (§0.1).

**A clean attempt** meets all of the following:
- no override;
- no contact the rules disallow;
- the #55 rule passed;
- full look coverage;
- the target posture reached;
- no object moved beyond the ability's tolerance (`OBJECT_DRIFT_TOL` for bystanders);
- rated `good`.

**The rule.** The **last 3** attempts of the same strategy in the same context key and identity are clean. Any unclean attempt resets the count. The operator then approves in the panel. Those three trials and the new edge are marked `promoted`.

**Only learning-mode attempts are counted.** An unrated record, which includes every `mode: normal` record, is never clean and never counts toward promotion. It neither adds to the count nor resets it. Promoting a strategy into `normal` mode is a separate step with its own conditions (§5.5).

**What promotion creates is a learned edge** of the posture graph, as data:
- a **learned start posture**: the centroid of the three start poses' gross joints, with the same 8° recognition tolerance. It exists only if all three starts lie within 8° of the centroid, otherwise there is nothing recurring to name;
- the path as `rig_routes.Waypoint`s (tolerance `TRACK_TOL`, guard `CRITICAL_JOINTS`), and the target posture;
- the evidence trial ids, the mount (`CURRENT_MOUNT`), the geometry scene, the identity fields and the promotion policy version.

**How it is used, and its limits:**
- Learned edges live in the store and are loaded beside `POSTURE_TRANSITIONS`, tagged `learned` and **sim only**. `posture_of` and `path()` see them only in learning mode on a sim backend.
- They are **not** written into `ROUTE_COMPATIBILITY`. A move into code is a reviewed PR with its own evidence, because a one-line edit there would undo that module's safety argument.
- Every flight of a learned edge still gets the live swept check (as `FOOTPRINT_LEGS` gets) and the look. Any unclean flight demotes the edge, and the count starts again.

**Two store changes come with this:**
- a promotion policy, a new `ReusePolicy.policy_version`, which admits live-interactive evidence under this rule and the rule of §5.5 only (today `allow_live_interactive` is False);
- `prune_live_interactive` (`DEFAULT_KEEP` = 2000) must skip trials referenced by a candidate or promoted edge, or by a promoted-strategy record (§5.5), so evidence is never pruned out from under a promotion. Other live-interactive records, including the unrated `mode: normal` ones, are pruned as today.

### 5.5 Promoting a strategy into normal mode

The §4 strategies start in learning mode only. **Promotion** is the only way one reaches `normal` mode. It is separate from the learned edge of §5.4, which is a path in the posture graph and stays in learning mode. Both use the clean-run rule and share the pruning exemption.

**The rule.** For one strategy in one context scope, all three of:
1. **Acceptance scenarios passed.** The strategy's scenarios (the table in §4) were run in learning mode as in §8, with 5 seeded runs each. The runs that use the strategy end with its success criterion met, with no stuck run and no disallowed contact. A scenario that exercises two strategies (A7) counts for each one on the runs that used it.
2. **`PROMOTION_K` clean runs.** The last `PROMOTION_K` (3) learning-mode attempts of the strategy in that scope and identity are clean (§5.4). Any unclean attempt resets the count.
3. **Owner approval**, given in the panel and recorded with the approver and the date. The operator's per-attempt confirm and `good` rating are not approval.

**The record.** A promoted strategy is stored in the experience store as a new `PromotedStrategyRecord`. It has optional fields only, like `RecoveryTaskSpec`, so the store's schema version does not change. It holds:
- the strategy id (§4);
- the **context scope**: the context keys (§5.2) the evidence and the acceptance runs covered, as design ids or kinds, cells, orientation classes and geometry scene, with the `IDENTITY_FIELDS` and the mount (`CURRENT_MOUNT`);
- the **evidence trial ids**: the `PROMOTION_K` clean trials;
- the **acceptance-run reference**: run manifest id, scenario ids, seeds and the scene and model hashes;
- the approver and the approval date;
- `policy_version`: the promotion policy of §5.4;
- `promoted_mode: normal`;
- `status`: `promoted`, or `demoted` with the demoting trial id and date.

**Use.** At the start of a session the records with status `promoted` are loaded into the `normal`-mode capability set, beside the learned edges of §5.4 and sim only. In `normal` mode the strategy is offered as a proposal only inside its scope, with its own operator confirm and the checks, look and contact monitor that it has in learning mode. It is not written into `ROUTE_COMPATIBILITY` or any other code. A move into code is a reviewed PR with its own evidence. A change to the strategy's parameters or code is a new strategy version, which starts unpromoted.

**Shown.**
- In the panel, a proposal for a promoted strategy carries a "promoted" badge with a link to its evidence (the trial ids and the acceptance-run reference).
- The panel also lists every promoted strategy, with its scope, approver and date, policy version and status, demoted ones included.
- The run manifest lists the promoted-strategy records in force at the start of the run (id and `policy_version`) and any demotion during it.

**Demotion.** A `normal`-mode run of a promoted strategy that is unclean demotes it at once. "Unclean" uses the criteria of §5.4 other than the rating, which `normal` mode does not collect: no disallowed contact, the #55 rule passed where it applies, full look coverage, the target reached, and no object moved beyond tolerance. The record's status becomes `demoted` with the trial id. From the next proposal the strategy is learning-only again, and it needs the whole rule again, counting from zero, to be re-promoted. A refusal by a check before any motion is not an unclean run, because nothing moved. Marking a strategy demoted is the one write that `normal` mode makes to promotion data.

**Pruning.** The trials that a promoted-strategy record references (its evidence and the demoting trial) are exempt from `prune_live_interactive`.

**Limits.** A promoted strategy loosens no threshold, runs only on the simulator, and is never offered on the robot. The override is not a strategy and can never be promoted (§3).

## 6. The panel's learning-mode switch

- **Two values.** `normal` is the default. Both modes offer the checked recovery paths, and `learning` adds the adaptive ones:

  | Capability | `normal` | `learning` |
  |---|---|---|
  | REST re-seat (§1), with confirm and all checks | yes | yes |
  | Checked retreat (§2), with confirm and all checks (model check incl. #55 rule, look, contact monitor) | yes | yes |
  | Operator override (§3) | no | yes (sim only) |
  | Stored or alternative retry strategies (§4, §5.2) | only promoted strategies (§5.5), inside their scope | yes |
  | Operator ratings (§5.3) | no | yes |
  | Experience-store records (§5.1) | yes, tagged `mode: normal` and unrated, never counted toward promotion | yes, rated |
  | Learned edges and promotion (§5.4, §5.5) | no; the one write is marking a promoted strategy demoted | yes (strategy promotion needs owner approval) |
  | A refusal no candidate can resolve | today's refusal | proposal set ending in the override |

  In `learning`, a refusal becomes a **proposal set**: re-seat, retreat candidates, retry with a stored or alternative strategy, and the override as the last entry. The set is ranked as in §2.3 and §5.3, each proposal needs its own confirm, and every outcome is rated. In `normal`, the proposal set holds only the re-seat and checked-retreat candidates that passed, and any promoted strategy whose scope matches (with its "promoted" badge and evidence link, §5.5), each with its confirm.
- **Normal-mode records.** A re-seat, retreat or promoted-strategy attempt in `normal` mode is logged to the run log and the run manifest with the checks, look, confirm and flight fields of §5.1. It is **also written to the experience store** as a `TrialRecord`, after the lease and motion lock are released as in §5.1, tagged `mode: normal` and **unrated** (no rating is asked or stored). Unrated records never count toward promotion (§5.4), are not used for ranking, and create no learned edge. They serve as the audit trail and as the evidence for the demotion check of §5.5.
- **Promoted strategies in the panel.** The panel lists the promoted strategies and badges their proposals (§5.5). The list is the same in both modes.
- **Where it lives.** In the panel server's state, per session, not in browser storage. It is shown on the page and recorded in every record.
- **Guards.** The switch is forced to `normal` and disabled on any backend that is not the simulator, and on such a backend neither mode runs any recovery motion (§0, rule 2). It cannot change while a motion runs. A change applies from the next proposal.
- **Normal is today, plus the checked recovery and the strategies the owner has promoted.** With `normal`, the only new code paths are the re-seat, the checked retreat and the promoted strategies. The first two are entered only at the two refusals of §0. A promoted strategy is entered only at the §4 case and inside the scope it was promoted for. All three run only on the simulator, and only after the operator confirms. No override, unpromoted alternative strategy, rating or learned edge is reachable in `normal` mode, and its only writes to the experience store are the tagged unrated records above and the demotion mark of §5.5. Everything else is identical to today. #181 says "with adaptation off, behaviour is identical to (a)"; this note reads *adaptation* as the override, the alternative strategies that have not been promoted, the ratings and the learned edges. The checked recovery loosens nothing and adapts nothing (owner decision D1, 2026-11-28). A promoted strategy is a fixed, owner-approved capability that does not change at run time, and it loosens no threshold.
- **Other front ends.** The proposal set is one JSON shape, so the stereo viewer (tabletop #66 A3, when it drives the sim arm) and the tabletop decision panel's learning mode (reachy-tabletop-ai#83) can mirror it. That mirroring is out of scope here.

## 7. Head follows the arm (#215)

Head follow is not a recovery path and is not governed by the learning mode. It keeps **its own enable switch**, which **defaults to ON in the simulator once #215 is merged**. The normal-mode regression of §8 (N3) runs with it **OFF**, so that it compares arm behaviour only, and every run manifest records its state. It never applies to the robot. The numbers below are provisional (§0.1).

- **Aim.** The tip position (`kinematics.tip_pose`, the URDF `right_tip` frame, in world coordinates) goes to `gaze.neck_angles_for`, and the neck joints are commanded directly with compliance off, as `primitives.look_at` does. Not `head.look_at()` (#222). #208's yaw-order fix has merged, so `gaze` is valid off-centre, including the hand at REST at a yaw near −38°.
- **Rate and limits:**
  - updates at most **5 Hz** (`HEAD_FOLLOW_RATE_HZ`), with a 2° deadband (`HEAD_FOLLOW_DEADBAND_DEG`);
  - neck speed at most **40°/s** (`HEAD_FOLLOW_SPEED_DEG_S`), so at most 8° per update at those values;
  - clamped to `PITCH_LIMITS` (−45°, +64°) and `YAW_LIMITS` (±159°). A clamped aim reports "tip outside the gaze's reach" and holds at the limit. The near board row is already at the pitch limit (#213 comment).
- **Zoom OUT** while tracking, for the wider field. Projections use the OUT intrinsics, as in §2.4.
- **One mover.** The head goals come from the same motion worker as the arm (`web/motion_worker.py`), between arm stream legs, as goal writes that never block the arm's streaming. There is no second SDK client.
- **The wave.** The swing is 1.8 s, faster than a 5 Hz head can follow smoothly. If the tip positions at both apexes (`WAVE_A`, `WAVE_B`) fit one OUT view with `frame_margin` ≥ 0, hold that gaze, lifted to keep the gripper in view. Otherwise track.
- **Per-phase visual confirmation.** At each phase boundary (approach, close, lift, transport, release, withdrawal, and the wave apex), save into the episode record:
  - a stereo pair from **one `sim_step`**;
  - the tip projected into each eye (`gaze.project` with OUT intrinsics);
  - the phase, sim step and sim time, neck angles and zoom;
  - **in both frames** (yes or no) and **hidden** (yes or no), with hidden graded from sim depth and segmentation.
- **Gate or report.** For #215 the confirmation is a report. The same machinery is the **gate** of §2.4.
- **The robot.** Continuous head follow never runs on the robot. The switch is forced off on a backend that is not the simulator, whatever its default. The per-leg head-follows-gripper confirmation on the robot is separate: it is tabletop #66 §6, once per leg.

## 8. Acceptance: the scenario set and its metrics

Scenarios run in the simulator with the old pool objects and the PART set (#212), in both `learning` and `normal` mode. Each scenario has 5 seeded runs per mode, with the seeds recorded. The head-follow state (§7) is recorded for every run.

| # | Scenario | Exercises |
|---|---|---|
| A1 | REST pulled 9–20° out of tolerance | the re-seat (§1) |
| A2 | REST pulled more than 20° | the retreat (§2) |
| A3 | Withdrawal refused beside a part (the 2026-10-07 case, reproduced) | the retreat from beside a part, the #55 rule on the pads |
| A4 | Drag on release beyond tolerance | §4.1 |
| A5 | Block rotated 15°, 30°, 45° | §4.3 |
| A6 | Lying cylinder (pool cylinder; PART220/221 lying) | §4.4 |
| A7 | Fallen tall part (PART120, PART220 lying) | §4.5 |
| A8 | Short upright cylinders PART210/211 | §4.4 |
| A9 | Constructed no-candidate case (the arm wedged between parts) | the override (§3) |
| A10 | PART220 seeded repeats | §4.6 |

**Stuck run.** The run ends with the arm at neither PRESENT nor REST while no proposal is available to the operator, or it needs a simulator reset. **How the scenario tool counts it** (owner decision 2026-11-30): a run is RECOVERED only when a flown proposal ARRIVED (its flight ended `moved`) AND the final posture, read from the simulator, is REST or PRESENT. Anything else is STUCK, including an arm that `posture_of` reads as REST after a flight that stopped short (A1 yaw -9 and pitch +15 do this). Every run records the final posture and the last flight's stop reason, pair and force. **Target in `learning` mode: 0 stuck runs in every scenario (A1–A10). Target in `normal` mode: 0 stuck runs in A1–A3**, where the re-seat and the checked retreat apply. In A4–A10 the `normal` stuck count is reported and must equal today's, because those cases refuse as today (A9 has no candidate by construction).

**The `normal` targets tighten as strategies are promoted (§5.5).** When a strategy is promoted, the scenarios it was accepted on move to a `normal`-mode target of 0 stuck runs: A4 for `repick_replace`, A5 for `grasp:rotated_block`, A6 and A8 for `grasp:topdown_cylinder`. A scenario that uses two strategies (A7: `grasp:topdown_cylinder` and `grasp:lying_block`; A10: whichever strategies its seeded runs use) moves only when all of them are promoted. A9 stays at today's count, because the override is never promoted. Until a strategy is promoted, its scenarios keep today's count.

**Reported per scenario:**
- stuck runs;
- recoveries by kind (re-seat, each retreat kind, override);
- overrides;
- unexpected contacts, with pair and maximum normal force;
- object displacement, and grasp or place successes;
- look coverage, confirms, and time to recover;
- what was stored: record ids, the `mode: normal` records, candidate and promoted edges, and the promoted strategies in force, with any demotion.

**Regression.** `normal` mode is today's behaviour **except the checked recovery paths** (the re-seat and the checked retreat) **and any promoted strategy** (§5.5). None of them loosens a threshold: the release force, `prediction_tolerance`, `WHOLE_ARM_MARGIN_M` and D6's 1 cm stay as they are. With no strategy promoted, the same scenarios outside A1–A3's recovery paths give today's refusals and no new motion in `normal` mode.

**Normal-mode acceptance checks**, all in the same run set:
- **N1, recovery runs with every check.** In A1–A3, `normal` mode recovers by re-seat or checked retreat. The log shows the operator confirm, the model check with the #55 verdict, the look (coverage and stereo views), and the contact monitor during the flight, and a failing check refuses the candidate. A test pins the unchanged thresholds listed above.
- **N2, nothing adaptive is offered.** Across A1–A10 in `normal` mode, no override, unpromoted alternative strategy, rating prompt or learned edge is offered or created. The experience-store writes are limited to the records of §6: each tagged `mode: normal`, unrated (no rating field set), and never counted toward promotion, plus the demotion mark of §5.5. The proposal set holds only re-seat and checked-retreat entries, and entries for promoted strategies in scope (none when no strategy is promoted). The override endpoint refuses.
- **N3, everything else is today's.** For non-recovery behaviour (the original motion examples, and every refusal that is not the two of §0), `normal` mode gives the same refusals and the same commanded joint streams as a baseline recorded from `main` at `59940e7`, with head follow switched OFF (§7) and no promoted strategy loaded.
- **N4, sim only.** On a non-simulator backend neither mode runs a recovery motion.
- **N5, a promoted strategy in `normal` mode.** With a promoted-strategy record loaded, the strategy is offered only inside its recorded scope, with its "promoted" badge and evidence link, and it flies with the full checks and its own operator confirm at unchanged thresholds. The manifest lists the record. An unclean `normal` run demotes it, and the next proposal no longer offers it in `normal` mode. With no record loaded, the strategy is absent.

Each provisional constant of §0.1 is reported with the scenarios that exercise it, as in that table, and the values in force are in the run manifest.

Results are reported as raw run output plus a summary, with seeds and scene/model hashes (the CLAUDE.md research hygiene). Nothing in this set runs on the robot.

**Status, 2026-11-30 (#213 and its follow-ups; simulator only).** `normal` mode, head follow on, 5 seeded runs each. The target of 0 stuck runs in A1–A3 is **not met**:

| Scenario | #213 (`f9785a5`) | Follow-ups (`radius 25`, rule v2, A3 setup) | What still leaves runs stuck |
|---|---|---|---|
| A1 | 3/5 recovered | 3/5 | The ranked retreat's first leg presses the REST pair harder before lifting it (forearm 5.1 → 6.5 N; thumb 0.44 → 1.06 mm), so the strictly separating start rule stops it; the re-seat stops on the thumb's 0 N cap (#210). |
| A2 | 2/5 | 3/5 | The finger pad is below the table in the model (pitch +35, never exempt); the thumb is pressed (yaw +30) (#210). |
| A3 | 0/5 (setup left the palm in the cube) | 0/5, setup verified | No candidate separates the finger pad strictly from the first sample (rule 2), or the thumb pad dips under its allowance (rule 3); `reverse` needs the crane's history. |

Offline (22 starts): 15 recovered (14 before). Evidence: `docs/reviews/2026-11-29-recovery/followups/`.

## 9. Build order for S3: one PR per issue

"S3" is not defined elsewhere in this repository. Here it names this recovery-and-learning stage. Each PR is one issue, or a sub-issue opened when that PR starts.

**The owner accepted this order on 2026-11-28 (D3): #215 first, then #213, then #214 (a–c).** S3 opens the #214a–c sub-issues when it reaches them, and not before. The one-PR-per-issue structure stays.

| PR | Issue | Contents | Depends on |
|---|---|---|---|
| 0 | #213, #214, #215 (refs) | this note; the owner decisions in the roadmap | — |
| 1 | #215 | OUT intrinsics in `gaze` projection; one-step stereo capture; head follow with its own switch (default ON in the sim once merged, never on the robot); per-phase confirmation records; creates `src/reachy_ai/tasks/recovery_defaults.py` with the `HEAD_FOLLOW_*` constants (§0.1) | #208 (merged) |
| 2 | #213 | re-seat; retreat candidates; the #55 rule over all links; the look gate; runtime contact monitor (arm/support pairs, `Phase.RECOVER`); recovery records, including the `normal`-mode experience-store record tagged `mode: normal` and unrated, with `RecoveryTaskSpec` and the context key (moved here from PR 3 because PR 2 writes that record); the `normal`-mode acceptance checks N1–N4; the override flight, built but reachable only once PR 3 supplies the switch (until then the mode is fixed at `normal`); adds its constants to the defaults module | PR 1 |
| 3 | #214a (sim #250) | learning-mode switch; ratings and ranking; K = 3 promotion; learned edges; the promoted-strategy record, its loading into the `normal`-mode set, panel badge and list, manifest entry and demotion (§5.5); the pruning exemption | PR 2 |
| 3a | #248 | the physics rollout of the first legs before flight (§2.6): the read-only `rollout` message; the refusal and the ranking; the override's ranking by objects touched and moved (decision on #253) | PR 3 |
| 4 | #214b (sim #251) | drag on release (§4.1), with the thumb back-off release (#236) | PR 3 |
| 5 | #214c (sim #252) with #227 | orientation classes; rotated block; reach map; top-down cylinder grasp (short and lying) | PR 3; #210 for the final forearm check |
| 6 | #214 / #227 | PART220 seeded repeats; the acceptance run and report (§8), including the per-constant A1–A10 evidence for §0.1 | PRs 1–5 |

- **Promoting a strategy** is an owner action taken after the strategy's PR (4 or 5) and its acceptance scenarios have run (§5.5). It is not a deliverable of any PR, and until it happens `normal` mode carries no §4 strategy.
- **#210** (hand geometry) blocks only the tall blocks and the final forearm check of the top-down grasp.
- **#222** (the fake head IK) is not a prerequisite, as long as aiming goes through `gaze`.
- **#224** (the container suite not green) is pre-existing. Each PR reports host and container results separately.

### 9.1 What the #213 panel stage built (stage B)

The surface of PR 2 on top of the stage A core. Normal mode only; the mode is fixed at `normal` until #214a.

- **Server.** `monitor_contacts` / `contact_window` (the runtime contact monitor of §2.5) and `capture_stereo` with `grading: "swept"` (the look of §2.4), both advertised in `hello_ack.capabilities`, read-only, per connection, bounded, `input_source: sim_truth` (`docs/remote_protocol.md`). The monitor does no work while no connection has started it.
- **Who owns what.** The motion worker has no simulator link (#79), so a flight asks the PARENT for each window over the existing pipe (`{"monitor": {"seq": n}}` out, `{"monitor_reply": {"seq": n, "window": …}}` back, bounded wait). No answer, a refused window, a paused simulation or an old state is STALE FEEDBACK: the flight stops before the next leg. The parent takes the execution lease and starts the monitor for a flight, and always undoes both (`SimulatorExecutor.run_recovery_job`).
- **Jobs** (motion process, each calls the simulator-only guard first): `recovery_plan` (measures the arm, `plan_recovery`, returns the set, each proposal's path and look points), `recovery_look` (zoom OUT, neck to a look pose through `gaze`, or restore the zoom), `recovery_fly` (re-checks the path against the board as it is at the confirm, requires the arm to still be where the plan was made, then `RecoveryFlight`; `then: ["LOWER_TO_REST"]` is flown as the measured route under that route's own rules, its contacts judged afterwards and reported).
- **The commanded history.** The crane records every pose it commands (`recovery.history.CommandHistory`); the parent keeps the last eight by plan id, and a recovery for that instruction hands it to the planner, which enables `retreat:reverse` (without it: "no commanded history recorded").
- **Panel.** `GET /recovery`, `POST /recovery/plan` (the failed task decides the goal: wave and points need PRESENT, the rest and stow abilities REST; the request can override it), `/look`, `/confirm` (per proposal: its own look must have proceeded, a confirm is spent by use), `/cancel`, and `/override`, which always refuses with the §3 reason. The card shows the proposal set in rank order, each proposal's checks, look coverage and confirm button, the refused list with its reasons, and no override control. Every served set passes `assert_normal_set` (N2).
- **After a flight.** A stop leaves the arm where it is; the card offers a re-plan from there (nothing replans by itself). An arrival at PRESENT with the goal PRESENT resumes a wave or a point through the normal task path; a lift or a placement is NOT resumed blind (its object may have moved). Every attempt is written to the experience store after the lease and the motion lock are released: `mode: normal`, unrated, with the table exemptions and the allowance record.
- **Scenario tool.** `tools/recovery_scenarios` (A1-A3, 5 seeds each) drives this surface against the running stack. A run is RECOVERED only when a flown proposal arrived and the simulator reads REST or PRESENT (§8); it records the last flight's stop reason, pair and force, the look's inside and outside counts and shadow fraction, and, for the A1 yaw -9 and -20 starts, the direct re-seat's forearm refusal margin.

### 9.2 What #214a built, and the readings it made (for owner review)

The surface of PR 3 (sim #250), simulator only.

- **The switch** (§6). `GET/POST /recovery/mode`, kept per session in the panel server (bounded), never in browser storage. Forced to `normal` and refused off the simulator (`guard.effective_mode`); refused while a motion runs (the executor's motion lock, or a recovery looking or flying); each recovery carries the mode it was planned in, and the override, a rating, an approval and a revocation also need the session to be in `learning` NOW. `guard.RECOVERY_MODE` is gone; every learning-only path takes the mode as an argument (`guard.require_learning`).
- **Normal mode is #213's.** The plan job carries no new field, the set passes `assert_normal_set` (which now also bans the learning fields), the card has no learning field, the override and the rating endpoints refuse, and the records are unrated `mode: normal`. The one visible change is the reason text `OVERRIDE_REASON` ("the operator override exists only in learning mode, on the simulator").
- **The learning set** (§6). Learned edges in force whose learned start is within 8 deg of the measured pose (kind `learned`, ranked first); the store's ranking (§5.3: a strategy rated `bad` in this context is listed as refused; a strategy with a successful rated attempt here is ranked ahead of the defaults by successes then rating); and the override entry, last. Every learning set passes `assert_learning_set`.
- **The override** (§3). Two endpoint actions: `select` (the first confirm; the override's look is taken, its views and unseen points shown) and `confirm` with `confirm_text` exactly "move despite the consequence" (the second). The flight job re-checks the path against the board at the confirm and refuses, before anything moves, if a check fails that the operator did not accept (a `rule:pair` outside the accepted signature). Predicted contacts are recorded, not stopped on; an unpredicted contact, a tracking departure and stale feedback stop it. The record keeps `override: true`, both confirm times, the failing checks, the predicted contacts and the measured consequences (every contact pair with steps, maximum normal force and minimum distance; each object's displacement from the live view before and after; whether the board was disturbed beyond `OBJECT_DRIFT_TOL`; the final posture).
- **Ratings and records** (§5.1, §5.3). Learning records are written unrated with `mode: learning` and rated afterwards (`POST /recovery/rate`); a `normal` record cannot be rated (`rate_recovery_record` refuses it).
- **Promotion** (§5.4, §5.5). The clean-attempt rule and the count are `recovery/learning.py`; the panel lists the candidates and every record (`GET /recovery/learning`, the same in both modes) and the owner approves (`approver` typed, `approve: true`) or revokes (`who`, `reason`). A learned edge is demoted by an unclean learning-mode flight or a `bad` rating; a promoted strategy by an unclean normal-mode run. Evidence, candidates' evidence, records and demoting trials are never pruned (`promotion_state` other than `unpromoted`). No §4 strategy exists yet, so `approve_strategy` is tested with fixtures and `normal` mode carries none.

**Readings made where the note was silent (review them):**

1. **When the override is offered.** §3 says "no candidate of §1 or §2 passes" and §6 lists the override as the set's last entry. Read together with §1's caller rule ("the first proposal of a kind it has not tried ... at most three proposals, then reports the arm stuck") and §2.5 (the contact monitor is one of the checks): a candidate whose KIND was flown and stopped in this recovery chain has failed its flight check and is not offered again; the override is offered when no proposal is left, either because none passed or because every proposal's look refused. In learning mode §1's "reports the arm stuck" becomes "offers the override".
2. **The best failing candidate.** "Fewest failing checks" counts one per #55 failure (rule and pair), one for a look the plan could not take, one for a flight check; "the smallest worst violation" is the largest (allowance − clearance) in metres, the stopping contact's penetration for a flight check, 0 for a look; ties go by §2.3's order. Only candidates that arrive at PRESENT or REST are offered.
3. **The override's look** must have been TAKEN (its views are part of what is confirmed) but need not proceed: what it could not see is a shown consequence.
4. **Predicted contacts** are the simulator body pairs of every failing pair, every pair in V, every arm link below the table anywhere on the path, and the contact that stopped an earlier flight of the kind (link to body: upper arm `r_upper_arm`, forearm `r_forearm`, hand tube `r_wrist`/`r_gripper_thumb`/`r_gripper_finger`, thumb pad and palm `r_gripper_thumb`, finger pad `r_gripper_finger`; the table is `table_top` and `board`).
5. **Learned edges are reached only through the recovery proposal set** in learning mode on the simulator; they are NOT loaded into `posture_of` or `path()` (§5.4 says they are, beside `POSTURE_TRANSITIONS`). Doing that changes the posture graph that every travel uses, so it is left for a separate change with its own N3 evidence. A learned edge is judged as a retreat (the strictly separating start rule, no in-flight allowance) whatever it was learned from.
6. **"Full look coverage"** in the clean rule is coverage 1.0: a look that proceeded under the robot-shadow exemption is not full.
7. **Approval and revocation need learning mode** (§5: promotion is learning-mode only); there is no login on the panel, so the approver is the name typed, recorded with the session and the UTC time.
8. **The live check's ratings** are given by the scenario tool by one recorded rule (`tools/recovery_scenarios/runner.py` `RATING_RULE`): an arrival with no unpredicted contact and the board undisturbed is `good` (`acceptable` for an override), anything else `bad`.

### 9.3 What #248 built, and the readings it made (for owner review)

The physics rollout of §2.6 (sim #248), simulator only: the read-only `rollout` message and its worker
(`native_mujoco/rollout.py`), the refusal and the ranking (`src/reachy_ai/tasks/recovery/rollout.py`), the flight's
own judge over recorded windows (`flight.judge_recorded`), the plan's rollout before the look and the flight job's
second rollout before the motors come on, and the override's new order (the decision on #253). The live check is in
`docs/reviews/2026-12-01-physics-rollout/`.

**Readings made where the decision was silent (review them):**

1. **"Increases a start contact's depth or force"** is read as: in any leg window before the pair clears, its
   `deepest_m` or `max_force_n` exceeds the pair's maximum in the start window (0.1 s, goals unchanged), with no
   margin beyond the flight's own 1e-12. The start window's maxima are the start values because a resting
   contact's values move from step to step; end-to-end comparisons (`last_*`) would refuse a contact that merely
   stays. A rise of 1 µm counts (the monitor rounds to 1 µm).
2. **"A new contact not allowed by the existing rules"** is a pair absent from the start window (or back after it
   cleared), judged by the flight's own judge: `contact_rules` under `Phase.RECOVER` with the posture and the
   candidate's route, and, for a REST re-seat, its in-flight allowance (depth bound and force cap). The start
   contacts answer to rule 1 only.
3. **The flight's other stops are recorded, not refused** (SUPERSEDED by D2 on PR #254: since rule version 2 they refuse, §2.6 and §9.4): the same windows run through the flight's own per-leg
   check (`predicted_flight_stop`: the retreat's strictly separating start rule, the pad force cap, the 0.2 mm
   object-moved limit, a leg that does not converge). They are not among the three refusals decided. In the live
   check this let one retreat fly whose rollout predicted its leg-0 stop (A1 seed 5).
4. **Not knowing is not passing**: a rollout that could not run (no link, no capability, an error) or did not
   cover its legs (`ROLLOUT_MAX_SIM_S`, `ROLLOUT_BUDGET_S`) refuses its candidate. A leg that does not converge is
   the flight's own stop: the rollout ends there, complete, and records it (reading 3).
5. **The survivors are ranked by the rollout first** (REPLACED by D4, §9.4: the existing order now comes before the relief), then by their existing order (§2.3 and the goal order of
   2026-11-29): fewest movable objects touched, the least displacement of any one of them (to 0.1 mm), the most
   start-contact force relieved by the last rolled-out leg (to 0.1 N). This can put a retreat before a re-seat.
   In the live check it did not change which proposal flew first.
6. **The override's order uses the rollout; its flight does not.** (REPLACED by D1, §3 and §9.4: the override's flight now accepts the rollout's predicted pairs within bounds.) The override's choices are ranked by the
   rollout's object terms first (the number of movable objects touched, then the largest displacement of one), a
   choice with no rollout after every choice with one, then by the current keys. A candidate refused only by its
   rollout is a choice with one failing check per rollout reason. The override is not rolled out again before it
   flies, and its in-flight predicted contacts are still the MODEL's (§3): a contact only the rollout predicted
   still stops it. In A3 this stopped the first override every time (§ "For the owner" in the review README).
7. **The follow-on `LOWER_TO_REST`** is not rolled out: it is a measured route, judged by its own rules.
8. **A movable object** is a tracked object (a free body the simulator reports a position for). The displacement
   is from the end of the start window.
9. **Six legs** (`ROLLOUT_LEGS`), a 0.1 s start window, an 8 s simulated bound and a 5 s wall budget per
   candidate are provisional constants in `recovery_defaults.py`. Every candidate of one plan is rolled out from
   ONE copy, so their results compare; the flight job's rollout takes a fresh copy.
10. **The command profile** is the SDK's minimum-jerk `goto` from the last commanded goal, sampled at 100 Hz and
    applied at the bridge's 20 ms, then the flight's re-stream passes. The rollout does not model the jitter of
    those loops or the pause between legs while the flight reads its monitor. In A1 seed 5 the live leg 0 pressed
    the thumb 0.33–0.47 mm deeper than the rollout had it.

### 9.4 What #248b built, and the readings it made (for owner review)

The owner's decisions of 2026-12-01 on PR #254 (comment on #248) and, under "Follow-up decisions E1-E4" below, on PR #257, as code: the override's in-flight stop set (D1, §3),
rollout rule 5 (D2, §2.6), the measurement of rule 1's margin (D3, analysis only), and the survivors' order (D4, §2.6).
The live check, the offline re-run, the mutants and the D3 analysis are in `docs/reviews/2026-12-02-rollout-followups/`.
Readings 1, 3, 4, 7, 8, 9 and 10 of §9.3 stand as written; reading 6 is replaced by D1, reading 3 by D2 and reading 5 by D4.

**Readings made where the decision was silent (review them):**

1. **A pair both predict stays unbounded.** D1 makes the accepted set the model's pairs plus the rollout's, and bounds
   "a rollout-predicted pair". A pair in both sets is read as the model's (accepted as before, whatever its depth and
   force), recorded as `model+rollout`. Applying the rollout's bounds to it would tighten what the model's check
   already accepted without a decision to do so. If you want the tighter reading it is one line (`rollout.accepted_set`).
2. **The numbers the bounds are made of.** A pair's rollout depth and force are its MAXIMA over the whole rollout: the
   start window and every leg window (`RolloutVerdict.pairs`). A live window is compared with them per window: the
   window's deepest penetration for the pair, and its normal force (the monitor's per-step force summed over the pair's
   contacts, maximum over the window). A force the monitor does not report cannot be checked and stops the flight
   (as in the re-seat's force cap). Pair identity is the unordered pair of bodies.
3. **What "did not show" means.** A pair is shown if it is among the model's predicted pairs or in the rollout the
   card carried (the plan's, or the last fresh one after a return to the card); a moved object is shown if the card's
   rollout moved it at least 0.1 mm (the resolution it is displayed at). The test is by IDENTITY: a shown pair with
   larger numbers is not "new" (its bounds stop the flight if it goes too far), and a shown object that moves farther
   is not "new" (the override has no object-moved stop, §2.5).
4. **A fresh rollout that could not run flies nothing** ("not knowing is not passing", reading 4 of §9.3, applied to
   the override). One that ran but did not cover its legs flies on what it measured and says so in the record
   (`complete: false`): the operator saw the same incompleteness as a failing check on the card.
5. **The override is not stopped by its own rollout's refusals** (rules 1 to 5): it is flown despite them, as it is
   flown despite its model-check failures. The fresh rollout changes only the accepted set and the return to the card.
6. **A return to the card records no attempt.** Nothing moved, so no trial is written and no rating is asked; the return is
   listed on the card and in the eventual record (`reconfirms`). The first confirm stands if the choice is still
   the best after the fresh rollout re-ranks the choices; otherwise the card asks for the first confirm again. The second
   confirm needs its words again.
7. **Rule 5 applies in both modes.** D2 says "in normal mode, refuse"; in learning mode the same candidate is refused as
   a proposal and appears as an override choice with one failing check, as every other rollout refusal does. Every stop
   reason of the flight's own verdict counts, including a leg that does not converge and the 0.2 mm object-moved stop:
   a rollout in which a tracked object moves more than 0.2 mm is refused by rule 5 even though rule 3 allows 20 mm.
   Rule 5 is judged on the same recorded windows as the verdict, so it adds no run of its own.
8. **D4's last tie-break is nearly inert.** The existing order is a total order (it ends on the candidate id), so the
   relief only decides between candidates the order cannot tell apart, which does not happen with distinct ids. It is
   kept as the decided final tie-break and recorded (`start_force_relief_n`); `rank_key` in the summary still lists it
   third, for the card's override ranking, which is unchanged.
9. **An empty leg pose is a hold** (protocol, additive) (REPLACED by E4 below: the hold is now an explicit leg, and an
   empty pose is refused again).

**Follow-up decisions E1-E4 (2026-12-01, on PR #257).** Readings 1-8 above were accepted as written.

- **E1: `ROLLOUT_ACCEPT_FORCE_FACTOR` = 2.5** (provisional), from 1.5: the live thumb-cube force in A3 was 1.76-1.92
  times the rollout's, so the 1.5 bound stopped the first A3 override in every seed. `ROLLOUT_ACCEPT_DEPTH_M` stays
  1.0e-3. Pinned in `test_head_follow`.
- **E2: no hard bound on the override's object movement.** The displacement ranking (§2.6, D4) already prefers
  a choice within `OBJECT_DRIFT_TOL`, and a hard bound would leave the arm stuck where every choice exceeds it. The card
  instead shows a warning line when the selected choice's rollout predicts an object moving MORE than the tolerance
  (`rollout.board_warning`: "predicted to disturb the board: <object> <mm>", one entry per object). The recovery record
  stores `predicted_board_disturbed` (and `predicted_board_objects`) and the measured `board_disturbed`. A rollout that
  did not run predicts nothing and warns of nothing: that is "not known", not "quiet", and the card already shows the
  failing check that says the rollout was incomplete.
- **E3: D3 is closed.** Rule 1 keeps no margin (resting noise is zero where measured). No code changed.
- **E4: the hold is an explicit leg**, `{"hold": true, "seconds": s}` with no pose (`docs/remote_protocol.md`). An empty
  pose is refused again, as in #254, and so is a pose naming an unknown joint; `hold` must be the JSON `true` and cannot
  come with a pose. The server holds every goal for the leg and runs the same re-stream rule as for any leg. The D3 probe
  (`tools/recovery_scenarios/noise.py`) sends hold legs. Nothing in the planner or the flight sends one.

- **F1: the A3 board disturbance is accepted** (owner decision 2026-12-01 on the E1-E4 re-run, option 4). In A3 every override choice offered pushes `red_cube` by the same predicted amount, so no ranking avoids it; the
  override is learning-mode and sim-only, and the record stores the measured `board_disturbed`. No further tuning: a lower
  warning threshold, a scaled prediction and a pessimistic re-rollout are not adopted.
- **F2: known limitation (no code change): the rollout under-predicts the displacement of a pushed movable object.** In A3
  (5 runs, `docs/reviews/2026-12-02-rollout-followups/e_rerun/`) the rollout predicted 10.8-17.2 mm (6 legs) and the cube
  moved 29.1-31.2 mm, 1.7-2.9 times more, because the live contact presses 0.6-0.8 mm deeper and harder than the copy (live
  thumb force 1.74-1.85 times the rollout's, finger 1.69-2.04). So **the board warning (E2) cannot be relied on for pushed
  objects, and the measured `board_disturbed` in the record is the authority.** The warning fires only on the rollout's own
  number; it did not fire in any A3 run.
- **F3: the recovery chain (#251 #214b, #252 #214c, #249, #245) is paused after this merge** until the robot's hand and
  forearm measurements arrive (sim #210; operator-guide Task 12). Next sim work: #255, #256, #243.

**Readings made in E1-E4 (review them):**

10. **The warning reads the rollout the card carries.** After a return to the card (D1) that is the fresh rollout, so the
    warning follows it. The record's `predicted_board_disturbed` is the warning of the choice that flew, as the card
    showed it at the second confirm. The rollout covers its first legs only (`ROLLOUT_LEGS`); a later leg that moves
    an object farther is not predicted, and the measured `board_disturbed` is the check on that. A3 is the case (F2): the rollout's own
    number was 10.8-17.2 mm and the measured move 29-31 mm, so the warning did not fire there (F2).
11. **"More than" is strict, on the displayed millimetres.** The rollout's displacement is rounded to 0.001 mm in the
    summary and the line shows 0.1 mm; a move of 20.0 mm exactly does not warn.
12. **The hold leg is a leg.** It counts toward `MAX_ROLLOUT_LEGS`, takes the same `seconds` bound and, like any leg, ends
    its candidate with `not_converged` if a gross joint is off by more than `track_tol_deg` after the re-streams (the
    arm held in a stiffened copy never is, at rest).

**Constants (`recovery_defaults.py`, provisional, pinned in `test_head_follow`):** `ROLLOUT_ACCEPT_DEPTH_M` = 1.0e-3,
`ROLLOUT_ACCEPT_FORCE_FACTOR` = 2.5.

## 10. Out of scope

- Anything on the robot.
- Re-deriving `CLEAR_Z`, `CARRY_HZ` or the whole-arm margin.
- Perception-fed obstacles (Milestone C, #182).
- Clearance-optimal replanning.
- Grasp tuning against the current hand.
- Loosening any threshold.
