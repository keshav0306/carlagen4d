#!/usr/bin/env bash
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
: "${CARLA_ROOT:?set CARLA_ROOT}"; CARLA_PORT="${CARLA_PORT:-2000}"

pid="$(ss -ltnp 2>/dev/null | awk -v port=":$CARLA_PORT" '$4 ~ port { if (match($0, /pid=[0-9]+/)) print substr($0, RSTART+4, RLENGTH-4) }' | head -1)"
if [ -z "$pid" ]; then
  echo "[stop_carla] no listener on $CARLA_PORT"
  exit 0
fi

cwd="$(readlink -f "/proc/$pid/cwd" 2>/dev/null || true)"
exe="$(readlink -f "/proc/$pid/exe" 2>/dev/null || true)"
case "$cwd:$exe" in
  "$CARLA_ROOT":*|"$CARLA_ROOT"/*:*) ;;
  *)
    echo "[stop_carla] refusing to stop pid $pid: cwd=$cwd exe=$exe" >&2
    exit 1
    ;;
esac

kill "$pid"
for _ in $(seq 1 30); do
  kill -0 "$pid" 2>/dev/null || {
    echo "[stop_carla] stopped pid $pid"
    exit 0
  }
  sleep 1
done
echo "[stop_carla] pid $pid did not exit within 30 seconds" >&2
exit 1
