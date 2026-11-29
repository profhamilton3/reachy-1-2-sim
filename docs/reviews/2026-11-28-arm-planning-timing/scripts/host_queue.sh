#!/bin/bash
cd "$(git rev-parse --show-toplevel)"
while pgrep -f "tools.plan_timing --label host-native" >/dev/null || pgrep -f "label host-native main Pool" >/dev/null; do sleep 5; done
PY=/usr/local/bin/python3
$PY -m tools.plan_timing --label "host main Siva+part221_a (pool dropped)" --drop-pool --truth docs/reviews/2026-11-28-disposition-live/08a_truth_before.json --out docs/reviews/2026-11-28-arm-planning-timing/raw/t02_host_main_siva_part221.json
$PY -m tools.plan_timing --label "host main Pool pool_cyl_1" --object pool_cyl_1 --out docs/reviews/2026-11-28-arm-planning-timing/raw/t03_host_main_pool_poolcyl1.json
PLAN_TIMING_REPO=<scratch>/pre219 $PY -m tools.plan_timing --label "host pre-219 (970ab3c) Pool pool_cyl_1" --object pool_cyl_1 --out docs/reviews/2026-11-28-arm-planning-timing/raw/t04_host_pre219_pool_poolcyl1.json
echo QUEUE_DONE
