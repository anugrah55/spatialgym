#!/usr/bin/env bash
# Start SpatialClaw's GPU tool server in the background and wait until it registers.
set -euo pipefail
OUT=$1
export PYTHONUNBUFFERED=1   # READY is printed without flush; unbuffered so the wait below sees it
nohup python -m spatial_agent.entrypoints.launch_gpu_server --num_gpus 1 --reconstruct_backend da3 \
  > "$OUT/gpu_server.log" 2>&1 &
for i in $(seq 1 180); do
  if grep -q "READY" "$OUT/gpu_server.log"; then echo "[gpu_server] $(grep READY "$OUT/gpu_server.log")"; exit 0; fi
  if ! kill -0 $! 2>/dev/null; then echo "[gpu_server] died:"; tail -40 "$OUT/gpu_server.log"; exit 5; fi
  sleep 10
done
echo "[gpu_server] not ready after 30 min"; tail -40 "$OUT/gpu_server.log"; exit 6
