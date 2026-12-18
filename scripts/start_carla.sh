#!/usr/bin/env bash
# Start a CARLA 0.9.15 server. Needs CARLA_ROOT; CARLA_PORT defaults to 2000.
#
#   scripts/start_carla.sh          # GPU rendering (real imagery)  [default]
#   scripts/start_carla.sh nullrhi  # headless, NO imagery (planning/geometry only)
#
# GPU mode needs a working Vulkan driver (check with `vulkaninfo | head`).
# Logs -> ${CARLA_LOG:-/tmp/carla_server_$CARLA_PORT.log}.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
: "${CARLA_ROOT:?set CARLA_ROOT}"; CARLA_PORT="${CARLA_PORT:-2000}"

MODE="${1:-gpu}"
LOG="${CARLA_LOG:-/tmp/carla_server_$CARLA_PORT.log}"

# already up?
if (ss -ltn 2>/dev/null || netstat -ltn 2>/dev/null) | grep -q ":$CARLA_PORT"; then
  echo "[start_carla] server already LISTENING on $CARLA_PORT"
  exit 0
fi

cd "$CARLA_ROOT"
if [ "$MODE" = "nullrhi" ]; then
  echo "[start_carla] launching -nullrhi (no rendering) …"
  FLAGS="-nullrhi"
else
  echo "[start_carla] launching -RenderOffScreen -vulkan (GPU rendering) …"
  FLAGS="-RenderOffScreen -vulkan"
fi

nohup ./CarlaUE4.sh $FLAGS -nosound -carla-rpc-port="$CARLA_PORT" \
      -quality-level=Low > "$LOG" 2>&1 &

echo "[start_carla] waiting for port $CARLA_PORT …"
for i in $(seq 1 60); do
  if (ss -ltn 2>/dev/null || netstat -ltn 2>/dev/null) | grep -q ":$CARLA_PORT"; then
    echo "[start_carla] UP (log: $LOG)"
    exit 0
  fi
  sleep 2
done
echo "[start_carla] ERROR: server did not come up in 120s — see $LOG" >&2
tail -20 "$LOG" >&2 || true
exit 1
