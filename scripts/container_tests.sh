#!/usr/bin/env bash
# Run the test suite inside the compatibility container (#224).
#
# Runs every tests/**/test_*.py in its own pytest process and writes one log and one JUnit XML
# per file, plus summary.txt, into OUT_DIR.  Run it with the repo mounted read-only at /src:
#
#   docker run --rm -v "$PWD":/src:ro -v "$PWD/artifacts/container-tests":/out \
#     --entrypoint /bin/bash reachy-1-2-sim:latest /src/scripts/container_tests.sh /out
#
# Optional SHARD/SHARDS (e.g. 0 4) run every SHARDS-th file starting at SHARD, to split the run
# over several containers.  See docs/container-tests.md for why the run is file by file.
OUT=${1:-/out}
SHARD=${2:-0}
SHARDS=${3:-1}
PER_FILE_TIMEOUT=${PER_FILE_TIMEOUT:-900}

# The ROS setup scripts read unset variables, so `set -u` comes after them.
# shellcheck disable=SC1091
source /opt/ros/foxy/setup.bash
# shellcheck disable=SC1091
source /opt/reachy_ws/install/setup.bash
set -u

mkdir -p "$OUT"
rm -rf /tmp/repo && cp -a /src /tmp/repo && cd /tmp/repo || exit 2

# Foxy's launch_testing registers a pytest plugin that does not work with pytest 8; the suite
# uses no third-party plugins, so none are autoloaded.
export PYTEST_DISABLE_PLUGIN_AUTOLOAD=1
# Several tests/unit files import reachy_ai without adding src/ to the path themselves.
export PYTHONPATH="/tmp/repo/src${PYTHONPATH:+:$PYTHONPATH}"

summary="$OUT/summary_${SHARD}.txt"
: > "$summary"
i=0
find tests -name 'test_*.py' | LC_ALL=C sort | while read -r f; do
    if [ $((i % SHARDS)) -eq "$SHARD" ]; then
        name=$(echo "$f" | tr '/' '_')
        timeout "$PER_FILE_TIMEOUT" python3 -m pytest "$f" -q -p no:cacheprovider -rsfE \
            --junitxml="$OUT/$name.xml" > "$OUT/$name.log" 2>&1
        echo "$f exit=$?" >> "$summary"
    fi
    i=$((i + 1))
done
