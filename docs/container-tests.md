# Running the tests in the compatibility container (#224)

The suite runs in two places:

| Where | Python | What runs |
|---|---|---|
| macOS host | 3.14 (framework Python), MuJoCo 3.11.0 | everything that needs MuJoCo; the SDK/gRPC tests skip (no grpcio or reachy_sdk) |
| compatibility container | 3.8 (ROS 2 Foxy), no MuJoCo | the SDK/gRPC, ROS-side and pure-Python tests; the MuJoCo tests skip |

Neither environment runs everything; together they do.

## Command

Build the image (`docker compose build`; arm64 by default, `REACHY_SIM_PLATFORM=linux/amd64` for amd64), then from
the repo root:

```bash
mkdir -p artifacts/container-tests
docker run --rm \
  -v "$PWD":/src:ro -v "$PWD/src":/opt/src:ro \
  -v "$PWD/artifacts/container-tests":/out \
  --entrypoint /bin/bash reachy-1-2-sim:latest \
  /src/scripts/container_tests.sh /out
```

`scripts/container_tests.sh` copies the read-only checkout to `/tmp/repo` and runs each `tests/**/test_*.py` in its own
pytest process. Per file it writes `<path>.log` and `<path>.xml` (JUnit), and one line `<file> exit=<code>` to
`summary_<shard>.txt`. Exit code 5 means pytest collected nothing: a file whose module-level `importorskip("mujoco")`
skipped it. Treat 0 and 5 as passing.

To split the run, pass a shard index and count, one container per shard:

```bash
for s in 0 1 2 3; do
  docker run -d --rm -v "$PWD":/src:ro -v "$PWD/src":/opt/src:ro -v "$PWD/artifacts/container-tests":/out \
    --entrypoint /bin/bash reachy-1-2-sim:latest /src/scripts/container_tests.sh /out $s 4
done
```

## Why it is run this way

- **`-v "$PWD/src":/opt/src:ro`:** `web/motion_worker.py` puts `/opt/src` ahead of the checkout's `src/` on
  `sys.path` (it is the deployed location, bind-mounted from `./src` by `docker-compose.yml`). Without the mount the
  tests import the copy baked into the image, which is stale whenever `src/` has changed since the build.
- **File by file:** one pytest process for all of `tests/` stalled at about 70 % in #224 (in
  `test_pick_place_arc.py`, a test that passes in about 10 s alone). The cause was not found; file by file avoids it
  and isolates any one file's hang behind `PER_FILE_TIMEOUT` (default 900 s).
- **`PYTEST_DISABLE_PLUGIN_AUTOLOAD=1`** (set by the script): Foxy's `launch_testing` registers a pytest plugin that
  fails under pytest 8 (`import_path() missing ... 'consider_namespace_packages'`). The suite uses no plugins.
- **`PYTHONPATH` includes `src/`** (set by the script): several `tests/unit` search/ranking files import `reachy_ai`
  without adding `src/` to the path themselves.
- **pytest 8.3.5** is pinned in `requirements.container.lock`, the last series for Python 3.8. The apt pytest 4.6.9
  lacks `pytest.MonkeyPatch`.

## Writing tests that run in both places

- Python 3.8 syntax and library only in code the container imports: no `datetime.UTC` (use `datetime.timezone.utc`),
  no `X | Y` annotations evaluated at runtime, no `match`, no `str.removeprefix`.
- Anything that imports `mujoco` (including `native_mujoco/server.py`, `renderer.py`, `dataset.py`) skips with
  `pytest.importorskip("mujoco", ...)`, at module level or in the fixture that needs it.
- Stub arms are not `reachy_sdk` joints. Code that prefers `reachy_sdk.trajectory.goto` when reachy_sdk is importable
  needs the test to hide that module (`monkeypatch.setitem(sys.modules, "reachy_sdk.trajectory", None)`).
- Defaults that read the environment (`/.dockerenv`, for example) differ in the container; inject them.

## Last recorded run

See the #224 pull request for the counts and the image digest.
