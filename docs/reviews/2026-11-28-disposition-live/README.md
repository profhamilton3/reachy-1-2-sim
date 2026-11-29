# Live check of the disposition consumer (#216), 2026-11-28

Run on the real stack: native MuJoCo server (macOS arm64, `mjpython`) plus the Docker compatibility container
(`linux/amd64`, panel on 127.0.0.1:8080). Scene `FWDCenterLabSivaPool`. Nothing was committed or pushed; no source,
threshold, limit or scene file was changed.

- Git SHA: `c6b8ab4c9ef17eea76b447574613a5836fe48430` (branch `feat/disposition-consumer`, with the uncommitted #216 work; `00_git_status.txt`)
- Start 2026-11-28T23:41:54Z, end 2026-11-29T00:05:32Z (about 24 min). The host was heavily loaded by another project's tests
  (load average 50 at the start of case (a), 20 to 35 later); the container is emulated amd64.
- Image: `docker compose build` (`01_docker_build.log`), the new COPY lines are in the image.
- Start: `02_start_command.txt`. `REACHY_PANEL_EXECUTOR=1` was set on purpose: the arm mode needs it (default is 0, and
  with 0 the executor refuses). Link at start: `connected`, `live: true`, `execution.available: true` (`/capabilities`).
- Panel access: GET `/` issues the `reachy_panel_session` cookie; POSTs need `Origin: http://127.0.0.1:8080` (must equal
  the Host header) and that cookie. Helpers in `scripts/` (`post.sh`, `get.sh`, `ws_lib.py`, `snap.py`, `build_case.py`).

## Summary

| Case | Result |
|---|---|
| Setup (not part of the test) | done: part221_a on r2c2, part210_a on r3c3 |
| Twin blocks | PASS |
| (a) PART221-A accept, arm | FAIL (environment, not the consumer): the arm flight timed out at the executor's 300 s deadline, twice. The consumer reported it correctly. |
| (b) PART210-A reject, operator_sim | PASS |
| (c) refusal spec_unknown, no motion | PASS |
| Outcome documents validate (`disposition_twin_outcome.v1`) | PASS, 4 of 4 |

No bug was found in the new code. One blocking finding in the existing arm path (see (a) and the control).

## Setup (`03_`, `04_`, `05_`)

Placed through the simulator's own `place_object` on `ws://127.0.0.1:8765`, the same message the panel page sends
(`web/camera_server.py` `place()`): `part221_a` -> r2c2, `part210_a` -> r3c3, both `accepted: true`
(`04_setup_place_acks.json`). Truth before the setup: `03_truth_before_setup.json`; after: `05_truth_before_tests.json`.

## Twin blocks (`06_*`)

POST `/disposition/twin`:

- PART221-A: HTTP 200, real twin. `part_pose.position_m = [0.2258, -1.5e-10, -0.37508]` (torso frame: scene x 0.4318 minus
  the arm base), `path_feasibility = {left_tray: true, rework_tray: true, right_tray: true}`. Sources:
  `part_capability:docs/reviews/2026-11-28-disposition-bins/raw/flights_part221_a_from_r2c2.jsonl:flown r2c2->r1c1`
  (and `->r1c2`, `->r2c1`). `arm_pickable: true`, grasp `side`, origin `r2c2`.
- PART210-A: HTTP 200, `"twin": null`, `arm_pickable: false`, `feasibility: {}`; reason "planning refused ... part210_a
  is 25 mm tall; the pads at 34 mm would not be 4 mm below its top".

## Requests and decisions

Built by `scripts/build_case.py` from the valid fixtures (`sim_twin_degraded.json`, `accept.json`, `reject.json`,
`refusal_cell_not_ready.json`) with source sim, input_source sim_truth, instance_id, expected_design_id, the twin block
from the step above, matching request_id, `policy.spec_sha256 = c9194398...b3a30` (matches `shasum -a 256
native_mujoco/disposition_spec/spec_v2.yaml`). Each was checked with `loads_request` / `loads_decision` before sending.
Files: `07a_*`, `07a2_*`, `07b_*`, `16c_*` (`.request.json`, `.decision.json`, `.plan_body.json`).
For (c) the decision is the cell_not_ready fixture with `refusal` changed to `spec_unknown` (destination `none`).

## (a) PART221-A, accept -> left_tray (r1c1), arm: FAIL, environmental

- Plan (`08a_plan_response.json`): `mode: arm`, `bin_cell: r1c1`, `arm_available: {ok: true}`, `can_confirm: ["arm"]`,
  grade `correct: true`, `spec_v2`, reference `accept`.
- Confirm arm (`09a_confirm_arm.*`): HTTP 202, then polled. The whole 300 s was spent in the phase
  "lift: planning and checking the whole placement of part221_a on r1c1 before moving (side-on and crane)"
  (`web/motion_worker.py:462`, `SG.plan_place_choice`). The arm never started the pick.
- Outcome (`10a_final_card.json`, `outcomes/disposition_outcome_live-07a_PART221-A_accept_none.json`):
  `state: arm_failed`, `placed: false`, `placed_by: null`, `arm_feasible: true`, `operator_move_offered: true`,
  `arm_attempt: {status: failed, detail: "the move did not finish within 300 seconds, so I stopped it. My arm is wherever
  it stopped, and I will not guess a path from there."}`, `final_pose.cell: r2c2`, grade `correct: true`.
  The part did not move (`10a_truth_after_armflight.json`: max object position delta 6e-8 m). No operator move was
  confirmed, as instructed; there was no silent fallback.
- Repeat (`07a2`, `08a2`..`10a2`, new request id) after the host load fell to about 20: identical, same phase, same
  300 s timeout. The worker process (`motion_worker.py`, pid 547) was alive, mostly waiting (about 7 percent CPU, 30
  threads, sampled `cpu_ticks` 640 -> 779 -> 927 over 40 s).
- Control, not the consumer (`11_control_*`): the EXISTING `/tasks` path, "move part221_a to r1c1", confirmed with the
  plan the planner proposed (`place_on_cell`, route `CRANE_PLACE`), hit the same phase and failed the same way:
  `state: failed`, "the move did not finish within 300 seconds", `timed_out: true`, `recovery_needed: true`,
  `object_displacement_m` all 0. So the arm flight cannot finish its pre-move planning in this container at the
  default `REACHY_PANEL_PLACE_DEADLINE` (300 s); the consumer is not the cause. I did not change that deadline
  (a threshold) or investigate the planner further. Cause not determined: candidates are the emulated amd64 container
  plus whole-arm preflight cost, or a stall in the worker (it was waiting, not computing). The #227 flight evidence
  is from offline host runs, so there is no prior record of this flight completing in the container.
- Consequence: the arm path of the consumer (placed_by `arm`, `placed: true` from an arm flight) was NOT exercised
  live. Only its failure branch was.

## (b) PART210-A, reject -> right_tray (r1c2), operator_sim: PASS

- Plan (`12b_plan_response.json`): `mode: operator_sim`, `arm_pickable: false`, `twin: null`, `can_confirm:
  ["operator_sim"]`, grade `correct: true`, reference `reject`.
- Confirm `{"mode":"operator_sim"}` (`13b_*`): HTTP 200; final card `14b_final_card.json`, `state: done`.
- Quoted outcome fields: `arm_feasible: false`, `placed: true`, `placed_by: "operator_sim"`, `twin_block: null`,
  `arm_attempt: null`, `operator_move_offered: false`, `final_pose.cell: "r1c2"`,
  `contacts: {source: "none_operator_move", pairs: []}`, `grade: {correct: true, spec_version: "spec_v2",
  truth_design: "PART210", reference_disposition: "reject", decision: "reject", cost_key:
  "correct_decision_or_justified_abstention"}`.
- Truth after (`14b_truth_after.json`): part210_a at x 0.27940, y 9.6e-07, z 0.7527 = the r1c2 centre (0.2794, 0.0).

## (c) refusal spec_unknown, no motion: PASS

Part: part221_a (still on r2c2 because (a) failed). Plan (`18c_plan_response.json`): `state: done`, `mode: none`,
`summary: "No motion."`, note "a refusal asks for no motion", `can_confirm: []`. The API still offers confirm; both
confirms (`19c_*`) returned HTTP 409 `plan_finished`.

- Outcome (`outcomes/disposition_outcome_live-16c_...`): `placed: false`, `placed_by: null`, `arm_feasible: null`,
  `operator_move_offered: false`, `decision.refusal: "spec_unknown"`, `decision.destination: "none"`,
  `decision.disposition: null`.
- Grade: `correct: false`, `cost_key: "unnecessary_referral"`, `decision: "refusal:spec_unknown"`,
  `reference_disposition: "accept"` (PART221 is in spec_v2, so a spec_unknown refusal is graded as an unnecessary
  referral). Expected behaviour, noted so nobody reads it as a failure.
- Truth deltas (`21c_truth_deltas.json`), before vs after, 4310 sim steps apart: max object position delta
  8.7e-8 m (part210_a), max quaternion delta 3.4e-6, max joint delta 0.0030 rad (r_wrist_pitch). Idle baseline taken
  8 s earlier over 2360 steps with no request: 9.8e-8 m, 3.9e-6, 0.0017 rad. So no motion beyond idle settling.
  (The arm joints creep a few mrad while idle, and larger across the first stopped flight: 0.10 rad on r_wrist_pitch and l_gripper between
  `08a_truth_before.json` and `10a_truth_after_armflight.json`; the l_ joints are not part of any flight.)

## Outcome documents (`outcomes/`, validation in `22_outcome_validation.txt`)

Copied with `docker cp` from `/opt/artifacts`. All four load with `loads_outcome` and pass `validate_outcome`:
07a (placed false, arm failed), 07a2 (same), 07b (placed true, operator_sim), 16c (placed false, refusal).

## Logs

- Native server (`native_server.log`, 116 lines): no warnings, errors, tracebacks, reconnect loops. Three
  "Execution lease granted to 'command-panel' (300s)" and three "expired": (a), (a2) and the control. Clean disconnects.
- Container (`container.log`, `container_logs/` from `/var/log/supervisor`): no tracebacks from the panel or SDK server.
  One startup traceback in `camera_ros_publisher.log` (`rclpy ... Failed to create log directory: /root/.ros/log`),
  after which supervisor restarted it; then 12150+ frames, "0 drops". `x11vnc` exited once at startup and was
  respawned. Supervisor CRIT about running as root. No reconnect loop, no "message too big".
- The panel's own `log.info` lines (the disposition outcome line, the operator-move warning) are not in any container
  log: the camera server does not configure Python logging, so INFO and WARNING from `reachy12.panel.*` are not
  emitted. Not a defect in #216 itself, but it means the outcome JSON is the only record.
- After the flights: no leftover `motion_worker` process in the container, 4 threads in the camera server.

## Shutdown (`25_shutdown.log`)

`docker compose down` (container and network removed), native server (pid 11139, started by `start_sim.sh`) killed with
SIGTERM. Afterwards nothing listens on 8765, 8080, 6080 or 50051 and no reachy container exists. The other containers
on the host were left alone. The `docker compose build` is cached in the image `reachy-1-2-sim:latest`.

## Not tested / next

- The arm path completing in the container (placed_by `arm`, `placed: true` from a flight). Needs the planning stall in
  the container resolved or a host-side run first; the consumer's expected (c)-style and operator paths are fine.
- Remeasure decisions, rework destination, already-in-bin, cancel route, slow or concurrent polls.
- Browser page UI for `/disposition` (curl only).

## Redaction

The host checkout path in `02_start_sim.log` and `native_server.log` is replaced with `<repo>`. The helper scripts locate the repo from their own path, and they take the cookie jar from `COOKIE_JAR`. Nothing else in the raw output was changed.
