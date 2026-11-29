# ADR 0012: the compatibility container runs natively as linux/arm64 on Apple Silicon

- Status: accepted (owner decision 2026-11-28, #235)
- Supersedes the platform choice in ADR 0001 ("an amd64 ROS 2 Foxy container on Docker Desktop"). The hybrid split itself
  is unchanged: native MuJoCo on the Mac, the Reachy v1 compatibility core in Docker.

## Context

The image was built `FROM --platform=linux/amd64 ros:foxy`, and compose forced `platform: linux/amd64`. On Apple Silicon,
Docker Desktop runs it under Rosetta 2. That made the arm placement's pre-move planning 2.7x slower than on the host
(#233, `docs/reviews/2026-11-28-arm-planning-timing/`). Under host load it was slower still.

The 300 s `REACHY_PANEL_PLACE_DEADLINE` covers planning plus the flight, and it is not to be raised.

## Decision

- **Same base:** `ros:foxy` (Ubuntu 20.04) pinned by its multi-arch index digest. The build chooses the platform:
  compose uses `platform: ${REACHY_SIM_PLATFORM:-linux/arm64}`.
- **Same pip versions on both architectures:** `requirements.container.lock`, generated from the amd64 image built
  2026-11-28.
  - amd64 installs `requirements.txt` against it, as before (until #224; see the amendment below).
  - arm64 installs the lock exactly, from a pinned pip 24.3.1 (`--no-deps --ignore-installed`).
- **Why arm64 needs its own pip step** (documented in the Dockerfile):
  - Ubuntu 20.04's pip 20 cannot read the aarch64 wheels' PEP 600 tags.
  - The locked set is not dependency-consistent: mobile-base-sdk 1.0.2 asks grpcio<=1.62.2, while the image has
    grpcio 1.70.0. Pip 20's legacy resolver let that through; pip 24 refuses it.
- **apt packages:** the same versions on both architectures, apart from the per-architecture build stamps and 5
  architecture-only packages.
- **`OPENBLAS_NUM_THREADS=1`** for the SDK server and the panel; the motion worker inherits it. The numpy work there is 3x3
  and 6x6, and idle OpenBLAS threads only spin.
- **amd64 stays buildable** for x86 hosts and for comparison: `REACHY_SIM_PLATFORM=linux/amd64`.

## Consequences

Measured on 2026-11-29 (`docs/reviews/2026-11-29-arm64-image/`):

| | amd64 (Rosetta) | arm64 |
|---|---|---|
| Planning call in the container, SDK arm | 104.8-134.5 s | 45.7 s |
| Live planning step | 91.3-113.0 s | 45.7 s |
| Live PART221 r2c2 -> r1c1 placement | 226-258 s, ended by the release refusal | 195.5 s, completed |
| Container test subset (#224 set) | unchanged | unchanged |

- The planner now runs at about host-native speed. The deadline keeps a margin of roughly 100 s.
- **Release (#236):** that refusal is a sim hand geometry limit, not a platform effect. It passes or fails by tenths of a
  newton, so arm64 does not fix it.
- The amd64 build and its pip are left as they were. The arm64 pip is separate, which is why the lock exists: to keep the
  versions equal.

## Amendment (#224, 2026-11-28): one install path, a consistent lock

- **Both architectures now install the lock the same way:** pip 24.3.1, `--no-deps --ignore-installed`. The amd64 branch
  that resolved `requirements.txt` with pip 20 is gone, so the two platforms can no longer drift apart by resolver.
- **The lock is dependency-consistent:** grpcio and grpcio-tools 1.62.2 and protobuf 4.25.3 meet mobile-base-sdk 1.0.2
  (`grpcio<=1.62.2`, `protobuf<=4.25.3`). reachy-sdk 0.7.0 imports `mobile_base_sdk` at module level, so it cannot be
  dropped from the image. packaging and python-dateutil are pinned above the old apt copies, which were below
  jupyter-server's and jupyter-client's minimums.
- **The build runs `python3 -m pip check`** after the ROS workspace, so an inconsistent set fails the build.
- **pytest 8.3.5** is in the image for the container test run (`docs/container-tests.md`).
