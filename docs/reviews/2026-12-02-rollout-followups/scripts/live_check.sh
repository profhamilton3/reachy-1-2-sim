#!/usr/bin/env bash
# #248b live check, one mode on a freshly started stack and a fresh experience store.
# usage: live_check.sh MODE OUTDIR     (MODE: normal | learning; run from the repo root)
# The image bakes src/ and web/: run `docker compose build` first.  Stops any stack and the
# native server first, starts both, takes the REST noise probe, then A1-A3 x seeds 1-5
# with the noise probe at each start.  Nothing here is changed between the two modes.
set -u
MODE="$1"; OUT="$2"
mkdir -p "$OUT/noise"
docker compose down >"$OUT/00_stop_output.txt" 2>&1
PID=$(lsof -tiTCP:8765 -sTCP:LISTEN || true); [ -n "$PID" ] && kill $PID && sleep 2
git rev-parse --short HEAD >"$OUT/00_code.txt"
uptime >"$OUT/00_loadavg.txt"
DB="/opt/runs/followups_248b_${MODE}_$(date -u +%Y%m%dT%H%M%S).db"
echo "REACHY_PANEL_EPISODE_DB=$DB REACHY_SIM_SERVER_LOG=$OUT/native_server.log REACHY_PANEL_EXECUTOR=1 REACHY_SIM_SCENE=FWDCenterLabSivaPool ./scripts/start_sim.sh" >"$OUT/00_start_command.txt"
REACHY_PANEL_EPISODE_DB="$DB" REACHY_SIM_SERVER_LOG="$OUT/native_server.log" REACHY_PANEL_EXECUTOR=1 \
  REACHY_SIM_SCENE=FWDCenterLabSivaPool ./scripts/start_sim.sh >"$OUT/00_start_output.txt" 2>&1
for i in $(seq 1 60); do curl -sf http://127.0.0.1:8080/ >/dev/null && break; sleep 5; done
sleep 20
export PYTHONPATH=src:native_mujoco:web:.
/usr/local/bin/python3 -m tools.recovery_scenarios noise --out "$OUT/noise" >"$OUT/noise/run.log" 2>&1
/usr/local/bin/python3 -m tools.recovery_scenarios run --scenario A1,A2,A3 --seeds 1-5 \
  --mode "$MODE" --noise-probe --out "$OUT" >"$OUT/run.log" 2>&1
uptime >"$OUT/loadavg_end.txt"
echo "done $(date -u +%FT%TZ)" >>"$OUT/run.log"
