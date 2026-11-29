# #224: container test run, 2026-11-28

Raw records of the runs behind the #224 PR. Command: `docs/container-tests.md` (4 shards, `scripts/container_tests.sh`).

| Run | Tree | Image | Result (JUnit, all 132 files) |
|---|---|---|---|
| 1 | #224 build + Python 3.8/MuJoCo-skip fixes, before the test fixes found by running | arm64 `sha256:ed264d37…` | 3340 passed, 22 failed, 172 skipped, 0 errors |
| 2 | + test fixes, one host-load episode (load 37-55) | same | 3357 passed, 5 failed (2 of them #223) |
| rerun | the patched files alone, 3 times each | same | all pass 3/3 (`rerun_patched_files_3x.txt`) |
| 4 (final) | the PR tree | same | **3360 passed, 2 failed (#223), 172 skipped, 0 errors** |

- Run 2's other three failures were two `test_goal_reporting_sdk_path` timing assertions under host load 37-55 (both pass 3/3 alone at load 55, and in runs 1 and 4) and the `test_e1_identity` stale-sample assertion, fixed for the final run.
- Host suite on the same tree: `host_suite_summary.txt` (macOS arm64, Python 3.14.0, MuJoCo 3.11.0).
- `pip_freeze_*.txt`: the pip set in `/usr/local` of the arm64 and the amd64 (`sha256:d86a25a9…`, built under Rosetta) images. They are identical; both pass `pip check`.
- Before #224 (issue body, amd64 image, pytest 4.6.9): 2558 passed, 117 failed, 60 errors, 64 skipped, and one process for all of `tests/` stalled.
