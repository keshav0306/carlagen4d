#!/bin/bash
# Clone the third-party driving-agent code at the commits the benchmark was run with and apply our patches.
#   bash setup_third_party.sh [dest]      (default dest: $CARLAGEN4D_THIRD_PARTY or <repo>/third_party)
# Only our adapters live in this repository; the agents themselves stay upstream.
set -eu
HERE=$(cd "$(dirname "$0")" && pwd)
REPO_ROOT=$(cd "$HERE/../../.." && pwd)
DEST=${1:-${CARLAGEN4D_THIRD_PARTY:-$REPO_ROOT/third_party}}
mkdir -p "$DEST"; cd "$DEST"

clone () {   # clone <url> <dir> <commit> [--recursive]
  local url=$1 dir=$2 commit=$3 rec=${4:-}
  if [ ! -d "$dir/.git" ]; then git clone $rec "$url" "$dir"; fi
  git -C "$dir" checkout -q "$commit"
  [ -n "$rec" ] && git -C "$dir" submodule update --init --recursive
  echo "$dir @ $(git -C "$dir" rev-parse --short HEAD)"
}

# Roach (RL expert) and CILRS (its IL student): carla_gym observation managers + agents
clone https://github.com/zhejz/carla-roach.git                carla-roach          00d6f5528296900161bcb53b62197f9d5745330c
git -C carla-roach apply --check "$HERE/patches/carla-roach.patch" 2>/dev/null && git -C carla-roach apply "$HERE/patches/carla-roach.patch"
# TransFuser++ (team_code), leaderboard, scenario_runner, BEV raster drawing
clone https://github.com/autonomousvision/carla_garage.git    carla_garage         72f39a63423a5edef6904b1487e0360a64bcf445
git -C carla_garage apply --check "$HERE/patches/carla_garage_birdview.patch" 2>/dev/null && git -C carla_garage apply "$HERE/patches/carla_garage_birdview.patch"
# LBC (2020 CARLA challenge image agent); submodules: carla_project, leaderboard, scenario_runner
clone https://github.com/bradyz/2020_CARLA_challenge.git      2020_CARLA_challenge fd82c36660ee469b670c6830bbe4da00b6a7f77e --recursive
# InterFuser
clone https://github.com/opendilab/InterFuser.git             InterFuser           f0be8ea294c49a59febaa032dd6da40b475e3657
# UniAD-base and VAD-base, Bench2Drive versions
clone https://github.com/Thinklab-SJTU/Bench2DriveZoo.git     Bench2DriveZoo       498c1f799dd90faf840dedb3f0d3234ec2e567db
echo "third-party code in $DEST (set CARLAGEN4D_THIRD_PARTY=$DEST if that is not <repo>/third_party)"
