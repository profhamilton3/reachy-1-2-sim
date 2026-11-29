# Test runs for #215

- Host: `/usr/local/bin/python3 -m pytest tests -q -rs` (Python 3.14, MuJoCo 3.11) at `ef31192`: 4115 passed,
  7 skipped (environment: no grpc / reachy_sdk on the host, no TABLETOP_AI_REPO), 0 failed, 32 min
  (`host_suite_ef31192_tail.txt`). `6bd5b0c` changes only `tests/unit/test_sdk_compat.py`, which the host skips.
- Container (arm64 image built from this branch; `scripts/container_tests.sh`, 4 shards) at `ef31192`: 136 files,
  3740 tests, 1 failure, 196 skipped (exit 5 = MuJoCo absent). The failure was `test_sdk_compat.py`: its
  ReachySDK double lacked `camera_port`. Fixed in `6bd5b0c`; re-run of that file and `test_motion_worker.py` in
  the container: 34 passed (`container_rerun_sdk_compat_6bd5b0c.log`).
- Load average during the runs: `loadavg.txt`.
