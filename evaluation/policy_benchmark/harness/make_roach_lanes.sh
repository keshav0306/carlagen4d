#!/bin/bash
# Make N copies of the (patched) Roach repo, one per parallel evaluation lane. Every episode bakes its
# map's BEV raster into <repo>/carla_gym/core/obs_manager/birdview/maps/OpenDriveMap.h5, and all
# generated maps share that runtime name, so two lanes must never share a repo copy.
#   usage: make_roach_lanes.sh <N> [dest_dir]     (default dest: $CARLAGEN4D_OUT/roach_lanes)
# Prints the lane directories; use them as the third field of sweep.py's --lanes port:gpu:repo.
set -eu
N=${1:?number of lanes}
HERE=$(cd "$(dirname "$0")" && pwd)
REPO_ROOT=$(cd "$HERE/../../.." && pwd)
SRC=${ROACH_REPO:-${CARLAGEN4D_THIRD_PARTY:-$REPO_ROOT/third_party}/carla-roach}
DEST=${2:-${CARLAGEN4D_OUT:-$REPO_ROOT/outputs}/roach_lanes}
mkdir -p "$DEST"
for i in $(seq 1 "$N"); do
  [ -d "$DEST/L$i/repo" ] || cp -r "$SRC" "$DEST/L$i/repo" 2>/dev/null || { mkdir -p "$DEST/L$i"; cp -r "$SRC" "$DEST/L$i/repo"; }
  echo "$DEST/L$i/repo"
done
