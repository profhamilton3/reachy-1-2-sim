# Docker Core ↔ Native MuJoCo Protocol

## Transport

- WebSocket over localhost/Docker Desktop host networking.
- Default native endpoint: `ws://127.0.0.1:8765`.
- Docker client endpoint: `ws://host.docker.internal:8765`.
- Start with JSON control messages plus binary image payloads or MessagePack. Move to a different encoding only after profiling.
- Enforce message-size and rate limits.

## Envelope

Every message carries:

```json
{
  "protocol_version": "1.0",
  "type": "state",
  "sequence": 101,
  "wall_time_ns": 1786492800000000000,
  "sim_step": 5500,
  "sim_time_s": 11.0,
  "request_id": null,
  "payload": {}
}
```

`wall_time_ns` is diagnostic. Ordering and simulation behavior use `sequence`, `sim_step`, and `sim_time_s`.

## Handshake

Client sends:

- supported protocol versions;
- client name/version;
- requested features;
- expected robot model ID/hash;
- expected scene schema versions;
- maximum accepted image/message sizes.

Server replies:

- selected protocol version;
- server/MuJoCo versions;
- capabilities;
- model ID/hash;
- loaded scene revision/hash;
- joint/camera names;
- default and maximum rates/resolutions.

Reject incompatible major versions and model mismatches unless an explicit development override is enabled.

## Client-to-server messages

- `hello`
- `load_scene`
- `reset`
- `pause`
- `step` for lockstep/test mode
- `joint_command`
- `set_camera_config`
- `subscribe`
- `unsubscribe`
- `ping`
- `shutdown` only when locally authorized

## Server-to-client messages

- `hello_ack`
- `status`
- `state`
- `object_state`
- `camera_metadata`
- `camera_frame`
- `contact_event`
- `ack`
- `error`
- `pong`

## State message requirements

- coherent joint vector from one simulation step;
- ordered or named joints plus mapping hash;
- command sequence last applied;
- scene revision;
- paused/degraded state;
- optional tracked-object poses and contact summary.

## Camera frame requirements

- camera name (`left` or `right` initially);
- frame sequence;
- same `sim_step` for a stereo pair;
- width, height, format, encoded byte length;
- camera intrinsics/profile ID;
- scene revision and model hash;
- render start/end or duration metadata;
- optional depth/segmentation channel descriptors.

Do not put image bytes in unbounded JSON strings in production. Use binary WebSocket frames associated with a small metadata header.

## Flow control

- Physics/state and camera rates are independent.
- State updates may be coalesced to latest if the client falls behind.
- Camera stream is latest-frame-wins unless recording mode explicitly requests lossless behavior.
- Commands use bounded queues and return overload errors instead of growing without limit.
- Slow browser/SDK consumers must never stall the native simulation loop.

## Failure behavior

- Heartbeat interval and timeout are negotiated.
- On missed heartbeat, Docker backend becomes `DEGRADED` and marks snapshot age.
- gRPC operations have bounded deadlines/policy-defined errors.
- Reconnect performs a fresh handshake and model/scene hash check.
- After reconnect, command replay is opt-in; never blindly replay stale actuator commands.
- Reset/reload invalidates old frame and object revisions.

## Security boundary

- Listen on loopback by default.
- No arbitrary file paths supplied by remote client.
- Scene loading uses content or approved scene IDs, not unrestricted host filesystem access.
- No remote URLs in scene assets by default.
- Validate all numeric ranges and lengths before allocation.
- Do not implement arbitrary Python evaluation, shell commands, or plugin loading over the protocol.

## Stereo capture (`capture_stereo` / `stereo_capture`, #215)

Implemented in `native_mujoco/server.py`; `PROTOCOL_VERSION` stays 1 (additive). `hello_ack.capabilities` carries `"stereo_capture": true`; a client must not send the request to a server that does not advertise it (an older server would ignore it and the client would wait out its timeout).

**Purpose.** One stereo pair from ONE sim step, with a few world points graded against the simulator's own depth and segmentation, for the per-phase visual confirmation of head follow. It is a report: the grading is simulator truth and never feeds planning or aiming. Every reply says `"input_source": "sim_truth"`.

**Read-only.** It moves nothing, edits nothing and never advances the simulation. It is not refused by the execution lease.

Client to server:

```json
{"type": "capture_stereo", "request_id": "…",
 "points": [{"name": "tip", "xyz": [x, y, z]}],
 "own_bodies": ["r_wrist2hand"], "window_m": 0.015, "depth_tol_m": 0.04}
```

- `points`: 1 to 16 entries, unique names of at most 64 characters, `xyz` three finite numbers in world metres.
- `own_bodies`: 1 to 16 MJCF body names. A pixel counts as "the hand" when its segmentation body is in the subtree of one of them. An unknown name is an error reply. The default list is owned by the client (`reachy_ai.motion.head_follow.DEFAULT_OWN_BODIES`), not the server.
- `window_m`: the grading window radius in METRES at the point's depth, finite, above 0 and at most 0.5. The server converts it per point and eye from its truth depth and fovy: `r_px = max(1, ceil(f * window_m / depth))`, `f = (H/2)/tan(fovy/2)`. `depth_tol_m`: finite, 0 to 1; how much nearer than the point a non-hand surface may be and still let the point be seen (see `hidden`).

Server to client, to the requesting connection ONLY (never broadcast; the same per-connection routing as `reset_ack` and `place_ack`):

```json
{"type": "stereo_capture", "request_id": "…", "sim_step": 0, "sim_time_s": 0.0,
 "scene_revision": "…", "zoom_level": "out", "fov_y_deg": 98.1, "distortion": false, "sites_in_grading": false,
 "input_source": "sim_truth",
 "cameras": {"left_camera":  {"jpeg_b64": "…", "width": 640, "height": 480, "render_us": 0,
                               "points": [{"name": "tip", "u": 0.0, "v": 0.0, "depth_m": 0.0,
                                           "in_frame": true, "hidden": false,
                                           "visible_pixels": 0, "hand_pixels": 0,
                                           "clear_pixels": 0, "nearest_occluder": null,
                                           "window_px": 6, "seg_body": "r_gripper_thumb",
                                           "reason": null}]},
             "right_camera": {…}},
 "error": ""}
```

- Both eyes, their depth and their segmentation are rendered from the one data copy of the camera tick that serves the request, so the pair is one `sim_step` and one `scene_revision`. Depth and segmentation are rendered for this capture only; the periodic `camera_frame` messages are unchanged and carry them only when the server was started with the flags. The buffers are NOT sent: the server grades and drops them.
- `u`, `v`, `depth_m`: truth projection through MuJoCo's own camera pose (`cam_xpos`, `cam_xmat`) at the current `cam_fovy`; `depth_m` is along the optical axis. `in_frame`: inside the image.
- `hidden`: the tip is a point in the open jaw, so hidden means something other than the hand is in front of it. A window pixel SEES the point when (a) its segmentation body is in the own-body subtree, or (b) its rendered depth is at least `point_depth - depth_tol_m` (the line of sight reaches the point, or passes beside it to something behind). `hidden` is true when the point is in the frame and NO window pixel sees it. Per point: `visible_pixels` (pixels that see it), `hand_pixels` (a), `clear_pixels` (b and not a), `seg_body` at (u, v), `window_px` (the pixel radius the metric window became), and `nearest_occluder` (the most common non-hand body among window pixels nearer than `point_depth - depth_tol_m`, or null). Out of frame or behind the camera: `hidden` is null and `reason` says why.
- Lens distortion active: the depth and segmentation buffers are in the pre-warp source image and are not graded: `hidden` null with a `reason`, and `u`, `v`, `in_frame` are the undistorted pinhole projection at the output size.
- `sites_in_grading` is always false: depth and segmentation are rendered with every site group off, so grading sees physical geoms only (the visible `r_tip` sphere in the RGB is not an occluder). The JPEGs are rendered exactly as the periodic frames are, sites included.
- Segmentation labels each pixel by its object type (geom -> `geom_bodyid`, site -> `site_bodyid`, anything else -> world); the same mapping is used for the periodic `seg_b64` channel.
- A pending zoom command is applied before the capture renders.
- Refusal: `error` is set and `cameras` is empty. Reasons include invalid input, an unknown body, more than 2 captures already pending on the connection, a full request queue (8), a failed render.
- Bounded: at most 2 pending captures per connection, 8 queued in all; beyond that the reply is an error, never a longer queue. A reply for a connection that has gone is dropped.

## Swept grading (`capture_stereo` with `"grading": "swept"`, #213)

Additive again (`PROTOCOL_VERSION` stays 1); `hello_ack.capabilities` carries `"swept_capture": {"version": 1, "max_points": 2048}`. A client must not send it to a server that does not advertise it.

**Purpose.** The recovery look (design note section 2.4): is every point the arm will sweep through SEEN, by line of sight, in BOTH eyes? Same read-only request, same per-connection routing, same `"input_source": "sim_truth"`, same one-step pair. Unseen is not free.

```json
{"type": "capture_stereo", "request_id": "…", "grading": "swept", "depth_tol_m": 0.04,
 "points": [{"name": "s00000", "xyz": [x, y, z]}, …]}
```

- `points`: 1 to 2048 entries with unique names. NO `own_bodies`, NO `window_m`: the arm itself in front of a point hides it (that is the point of the look). `depth_tol_m`: finite, 0 to 1, as for the tip grading.
- Per eye, a point is graded with the same pixel rule as the tip (clipped block of `block_px`, in frame, nearer surface than `point_depth - depth_tol_m` hides it); a point is SEEN only if it is in frame, not hidden, in BOTH eyes.
- Reply: the usual `stereo_capture` envelope plus `"grading": "swept"` and, instead of per-point objects, compact integer arrays in request order: `"swept": {"count": N, "seen": [0|1…], "left": […], "right": […], "in_frame": […], "hidden": […], "depth_tol_m": …, "block_px": …, "reason": null, "occluders": {"r_forearm": 12, …}}`. With lens distortion active nothing is graded: every point is unseen and `reason` says why.
- Bounded like the tip capture (2 pending per connection, 8 queued).
- **Version 2 (#213, owner decision 2026-11-30): the hiding body.** `hello_ack.capabilities.swept_capture` is `{"version": 2, "max_points": 2048, "hider": true}`. The `swept` block also carries, per point and per eye, the body that hid it: `"hider_left"` and `"hider_right"` (one integer per point, an index into `"hider_names"`, `-1` when that eye does not see the point hidden: seen, out of frame or behind the camera), `"hider_names"` (the MJCF body names that hid anything in this capture, sorted) and `"hider_classes"` (parallel to the names: `"robot"` for the robot's own bodies (names starting `r_`, `l_`, `head`, `torso`, `pedestal`), `"part"` for a tracked scene object, `"board"` for everything else: the table, the rails, the floor). The look's robot-shadow exemption (design note §2.4) needs it: a point is exempt only when every hider it had is `robot`. Absent on a version-1 server; a client that does not find it must not exempt anything.

## Contact monitor (`monitor_contacts` / `contact_window`, #213)

Additive (`PROTOCOL_VERSION` stays 1); `hello_ack.capabilities` carries `"contact_monitor": {"version": 2, "max_pairs": 64, "max_clients": 4, "max_objects": 64}` (version 2 adds the end-of-window values below; a version 1 server omits them). A client must not send it to a server that does not advertise it.

**Purpose.** The runtime stop signal of a recovery flight (design note section 2.5): the arm's contacts with the support and with objects, windowed since the last read, plus the pad force and the object positions. SIMULATOR TRUTH, labelled `"input_source": "sim_truth"`: it is the flight's monitor and nothing else, never planning data.

**Read-only.** It never advances or edits the simulation, is answered to the requesting connection ONLY, and is not refused by the execution lease. The monitor switch is per connection (`start`, `read`, `stop`); a connection's window is dropped when it disconnects. While no connection has started it the physics loop does no extra work.

```json
{"type": "monitor_contacts", "request_id": "…", "action": "start" | "read" | "stop"}
```

```json
{"type": "contact_window", "request_id": "…", "action": "read", "ok": true, "error": "",
 "monitoring": true, "sim_step": 0, "sim_time_s": 0.0, "scene_revision": "…",
 "age_s": 0.0, "paused": false,
 "window": {"first_sim_step": 0, "last_sim_step": 0, "steps": 0},
 "pairs": [{"body1": "r_forearm", "body2": "table_top", "steps": 0, "deepest_m": 0.0,
            "max_force_n": 0.0, "min_dist_m": 0.0, "last_force_n": 0.0, "last_depth_m": 0.0,
            "first_sim_step": 0, "last_sim_step": 0}],
 "dropped_pairs": 0, "pad_force_n": 0.0, "objects": {"red_cube": [x, y, z]},
 "input_source": "sim_truth"}
```

- A pair is an arm body (`r_*`) and any body that is not part of the robot (`r_`/`l_`/torso/head). A contact counts when its distance is <= 0. Per physics step the monitor sums the normal force (`mj_contactForce`, component 0) over a pair's active contacts; `max_force_n` is the MAXIMUM of those per-step sums over the window, `steps` the number of steps the pair was in contact, `deepest_m` the deepest penetration, `min_dist_m` the smallest signed distance. Version 2 (#213 follow-up): `last_force_n` and `last_depth_m` are the pair's force sum and deepest penetration at its LAST contact step in the window (`last_sim_step`); a retreat that starts on a REST support needs them to fall strictly from window to window.
- A `read` returns the window since the previous `read` (or `start`) and starts a new one. `age_s` is how old the state behind `sim_step` is; `paused` says the simulation is paused. A client treats a missing, refused, `monitoring: false`, paused or stale reply as STALE FEEDBACK (the recovery flight stops on it).
- Bounds: at most 64 pairs per window (the rest counted in `dropped_pairs`, the deepest kept), 64 objects, 4 monitoring connections at once. A fifth `start` is refused (`ok: false`, `error`).

## Physics rollout (`rollout` / `rollout_result`, #248)

Additive (`PROTOCOL_VERSION` stays 1); `hello_ack.capabilities` carries `"rollout": {"version": 1, "max_candidates": 24, "max_legs": 16, "max_sim_s": 30.0}`. A client must not send it to a server that does not advertise it.

**Purpose.** Before a recovery candidate is offered, and again before it flies, its first legs are flown in a COPY of the simulator's current state, with the same physics and the same command profile as the flight, and measured with the contact monitor's measures (design note §2.6). SIMULATOR TRUTH, labelled `"input_source": "sim_truth"`: it feeds the recovery's refusal and ranking, never a plan or an aim.

**Read-only.** The sim thread copies the model, the data and the actuator controller's state between two steps (one copy serves every request waiting at that tick); a worker thread steps the COPY. The live simulation is never stepped, edited or reset. The reply goes to the requesting connection ONLY, and the execution lease does not refuse it. A connection may have one rollout outstanding; the server holds at most two waiting for the copy and two waiting for the worker (a further one is refused at once, `ok: false`).

```json
{"type": "rollout", "request_id": "…",
 "candidates": [{"id": "retreat:joint:PRESENT",
                 "legs": [{"pose": {"r_shoulder_pitch": 10.0, "…": 0.0}, "seconds": 0.5}]}],
 "hold_s": 0.1, "sample_period_s": 0.01, "command_period_s": 0.02,
 "track_tol_deg": 6.0, "gross_joints": ["r_shoulder_pitch", "r_shoulder_roll", "r_arm_yaw", "r_elbow_pitch"],
 "retries": 5, "settle_pass_s": 0.8, "max_sim_s": 8.0, "budget_s": 5.0}
```

```json
{"type": "rollout_result", "request_id": "…", "ok": true, "error": "",
 "sim_step": 0, "sim_time_s": 0.0, "scene_revision": "…",
 "state_sha256": "…", "request_sha256": "…", "snapshot_ms": 2.1, "queued_s": 0.0, "wall_s": 1.1,
 "candidates": [{"id": "…", "complete": true, "timed_out": false, "stop": null,
                 "stiffened": [], "legs_requested": 6, "sim_s": 3.12, "steps": 1560, "wall_s": 1.1,
                 "start": {"pairs": [], "dropped_pairs": 0, "pad_force_n": 0.0, "steps": 50,
                           "objects": {"red_cube": [x, y, z]}, "joints_deg": {"r_shoulder_pitch": 0.0}},
                 "legs": [{"leg": 0, "seconds": 0.5, "restreams": 0, "worst_gross_error_deg": 0.5,
                           "pairs": [], "pad_force_n": 0.0, "steps": 260, "objects": {}, "joints_deg": {}}]}],
 "input_source": "sim_truth"}
```

- **The command profile is the flight's.** A leg is the SDK's `goto` with minimum jerk from the joint's last commanded GOAL to the leg's pose over `seconds`, sampled every `sample_period_s` (the SDK's 100 Hz) and applied every `command_period_s` (the bridge's 20 ms), plus one command period so the last sample lands. Then the flight's re-stream passes: while a gross joint is more than `track_tol_deg` off, the same pose again over `settle_pass_s × (1 + k)`, at most `retries` times. Still off is `stop: {"reason": "not_converged"}` and the candidate ends there (`complete` stays true). A compliant arm joint is stiffened in the copy first, holding where it is (`stiffened`). Not modelled: the jitter of the SDK and bridge loops, and the pause between legs while the flight reads its monitor.
- **A hold.** A leg `{"hold": true, "seconds": s}` (no `pose`) holds every goal where it is for `seconds` (#248b, owner decision E4 on PR #257): it commands nothing, so the leg's window shows what a resting contact does when nothing is asked of it (the D3 noise measurement; `tools/recovery_scenarios/noise.py`). `hold` must be the JSON `true` and the leg must not also carry a `pose`; `seconds` is bounded as for any leg. A leg of 0.08 s is a window of 0.1 s, since the goto runs one command period past it. An EMPTY `pose` is not a hold and is refused (as in #254), and so is a pose naming a joint that is not a rollout joint.
- **Windows.** `start` is `hold_s` with the goals unchanged (its maxima are the start values); each entry of `legs` is the window of one leg and its re-streams. The pairs are the contact monitor's (`contact_window`), the pad force is the right gripper's at the 50 Hz state ticks, the objects are the tracked objects' positions at the end of the window, `joints_deg` the arm's eight joints (SDK degrees).
- **Bounds.** Each candidate is cut at `max_sim_s` of simulated time (`stop.reason: "sim_bound"`, deterministic) or `budget_s` of wall time (`"timeout"`, `timed_out: true`); either leaves `complete: false`. Every candidate of a request starts from the same copy.
- **Deterministic.** The same copy and request give the same windows. `state_sha256` hashes the copy's integration state (`mj_getState`, `mjSTATE_INTEGRATION`) and the controller's state; `request_sha256` that and the request.
