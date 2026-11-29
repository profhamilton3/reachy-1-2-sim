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
- `window_m`: the grading window radius in METRES at the point's depth, finite, above 0 and at most 0.5. The server converts it per point and eye from its truth depth and fovy: `r_px = max(1, ceil(f * window_m / depth))`, `f = (H/2)/tan(fovy/2)`. `depth_tol_m`: finite, 0 to 1; how far BEHIND the point a hand surface may be and still count (one-sided).

Server to client, to the requesting connection ONLY (never broadcast; the same per-connection routing as `reset_ack` and `place_ack`):

```json
{"type": "stereo_capture", "request_id": "…", "sim_step": 0, "sim_time_s": 0.0,
 "scene_revision": "…", "zoom_level": "out", "fov_y_deg": 98.1, "distortion": false,
 "input_source": "sim_truth",
 "cameras": {"left_camera":  {"jpeg_b64": "…", "width": 640, "height": 480, "render_us": 0,
                               "points": [{"name": "tip", "u": 0.0, "v": 0.0, "depth_m": 0.0,
                                           "in_frame": true, "hidden": false,
                                           "visible_pixels": 0, "window_px": 6, "seg_body": "r_gripper_thumb",
                                           "reason": null}]},
             "right_camera": {…}},
 "error": ""}
```

- Both eyes, their depth and their segmentation are rendered from the one data copy of the camera tick that serves the request, so the pair is one `sim_step` and one `scene_revision`. Depth and segmentation are rendered for this capture only; the periodic `camera_frame` messages are unchanged and carry them only when the server was started with the flags. The buffers are NOT sent: the server grades and drops them.
- `u`, `v`, `depth_m`: truth projection through MuJoCo's own camera pose (`cam_xpos`, `cam_xmat`) at the current `cam_fovy`; `depth_m` is along the optical axis. `in_frame`: inside the image.
- `hidden`: for a point in the frame, true when NO pixel in the window both belongs to the own-body subtree AND has `rendered_depth <= point_depth + depth_tol_m`. The test is one-sided: the tip is a point in the open jaw, so a hand surface in front of it is the hand seen at the tip; the nearest surface across the window being another body, or nothing, gives hidden. `visible_pixels` counts the qualifying pixels, `window_px` is the pixel radius the metric window became for this point and eye, and `seg_body` is the body at (u, v). Out of frame or behind the camera: `hidden` is null and `reason` says why.
- Lens distortion active: the depth and segmentation buffers are in the pre-warp source image and are not graded: `hidden` null with a `reason`, and `u`, `v`, `in_frame` are the undistorted pinhole projection at the output size.
- A pending zoom command is applied before the capture renders.
- Refusal: `error` is set and `cameras` is empty. Reasons include invalid input, an unknown body, more than 2 captures already pending on the connection, a full request queue (8), a failed render.
- Bounded: at most 2 pending captures per connection, 8 queued in all; beyond that the reply is an error, never a longer queue. A reply for a connection that has gone is dropped.
