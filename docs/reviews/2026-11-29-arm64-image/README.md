# The compatibility image on linux/arm64 (#235), 2026-11-29

The decision is in `docs/adr/0012-arm64-compatibility-image.md`.

- Host: Apple M2, Docker Desktop 29.6.2.
- Branch `build/arm64-image`, from `main` `e40fd55`.

## Build

| Build | Result | Files |
|---|---|---|
| arm64, attempts 1-4 | failed | `01_build_attempts_summary.txt` (the logs are gitignored and kept locally) |
| arm64, attempt 5 | built | `01_build_arm64_*_utc.txt` |
| amd64 check, same Dockerfile | built, 85 s with cached layers | `02_build_amd64_summary.txt` |

Why attempts 1-4 failed:

1. pip 20 cannot read the aarch64 wheel tags, so it built pyzmq from source, and that failed.
2. pip 24's resolver refused the locked set: mobile-base-sdk 1.0.2 asks grpcio<=1.62.2, but the lock has 1.70.0.
3. The shell cached `/usr/bin/pip3` from the first call, so the second `pip3` was still the old pip.
4. pip 24 cannot uninstall the distutils PyYAML 5.3.1 from apt.

## Versions (`versions/`)

- **pip:** the same versions on both architectures; only name spelling differs, plus pip 24.3.1 itself on arm64.
- **apt:** the same versions once the per-architecture build stamps (`focal.YYYYMMDD.HHMMSS`) are ignored. Five packages exist on one architecture only: binutils, libdrm-intel1, libpciaccess0, libquadmath0 (`dpkg_diff_ignoring_build_stamps.txt`).

## Container tests (`container_tests/`)

The #224 method: one pytest process per file, 3 containers in parallel. The repository was copied with `git archive`.

| | files | passed | failed | errors | skipped | wall |
|---|---|---|---|---|---|---|
| amd64 image `amd64-cfa5806`, `main` e40fd55 | 131 | 3049 | 117 | 60 | 139 | 351 s |
| arm64 image, this branch | 132 | 3054 | 117 | 60 | 139 | 226 s |

No test fails on arm64 that did not fail on amd64 (`comparison.txt`). The +5 passed are `test_container_build_config`. The failures are the #224 set.

## Planner timing (`raw/`, `tools/plan_timing`, PART221 r2c2 -> r1c1, host load 4-8)

| Run | Wall | CPU | IK | Checks |
|---|---|---|---|---|
| `a01` SDK arm (gRPC IK) | 51.4 s | 79.6 s | 28.2 s | 16.5 s |
| `a01` in-process IK | 38.7 s | 78.9 s | 18.6 s | 14.1 s |
| `a02` SDK arm, `OPENBLAS_NUM_THREADS=1` in the client too, as in the worker | **45.7 s** | **20.7 s** | 26.1 s | 16.2 s |

Compare #234: 107.6-134.5 s in the amd64 container, and 104.8 s with OpenBLAS=1.

## Live (`live/`)

The run used the disposition consumer: PART221-A accept -> r1c1 by the arm, scene `FWDCenterLabSivaPool`, `REACHY_PANEL_EXECUTOR=1`, with the native recorder on.

- **Planning:** 03:58:45.593 -> 03:59:31.245, **45.7 s**.
- **Release:** let go at -40 deg, then backed off, opened to -68 deg, withdrew clear and was back at PRESENT at 04:01:59.926.
- **Whole job: 195.5 s.** The outcome is `placed: true`, `placed_by: arm`, final cell r1c1, graded correct (`outcomes/`).
- **The same day on the amd64 image** (`../2026-11-29-live-release/live_amd64/`): planning 91.3 s, then the release refusal at 0.6 N; the job ended at 226.6 s.

The release outcome is a sim hand geometry limit, #236, and arm64 does not fix it. It passed here at a resting thumb force of 0.50 N, against a 0.5 N threshold.

Host paths are replaced with `<repo>`, `<home>` and `<scratch>`.
