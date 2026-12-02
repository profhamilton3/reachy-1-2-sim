# Test runs after the owner's F1-F3 (code `050b864`; host macOS arm64, container linux/arm64 built from `80c323b`'s src/web, unchanged since)

| Run | Result |
|---|---|
| Targeted (7 rollout/recovery files, after the runner's `board_warning` key) | **299 passed** (4 min 24 s) |
| Mutants (`mutations/`) | **22 of 22 killed**, each by its intended test |
| Host, full (`/usr/local/bin/python3 -m pytest tests`, no native server or stack running at the start) | **5288 passed, 7 skipped, 1 failed** (44 min 20 s) |
| Container, `scripts/container_tests.sh`, 4 shards run at the same time as the host suite, 161 files | **0 failed**: 135 files exit 0, 26 exit 5 (whole file skipped for a missing MuJoCo/ROS module); 4912 tests, 4668 passed, 244 skipped |

## The one host failure

`tests/unit/test_camera_fixture.py::TestFrameFileWriter::test_writes_a_meta_sidecar_naming_itself` ("tmp file leaked": a
daemon writer thread was between writing `meta.json.tmp` and renaming it when the test checked). Nothing in this PR
touches the camera code (`git diff --name-only main HEAD` lists no camera file).

It is a timing race, not a result of this change: that file alone, on an idle host, failed 3 of 40 runs on this branch
and 1 of 40 on `main` (97248ce; the failing test's name was not captured on `main`), and passed 29/29 in the other runs.
The full run was made while the four container shards were running, which makes the race likelier. The owner's merge
condition was 0 failed, so PR #257 was **not merged**.
