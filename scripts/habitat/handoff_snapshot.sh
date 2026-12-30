#!/usr/bin/env bash
# Package a reproducible, upload-ready snapshot of robo-nav simulation results without
# stopping or disturbing running experiments.
#
# Never includes API keys (~/.config/robo-nav/env), Matterport download_mp.py, or gated
# raw 3D scene meshes (scene_datasets/mp3d or hm3d).
#
# Usage:
#   bash scripts/habitat/handoff_snapshot.sh [options]
#
# Options:
#   --repo DIR        Path to robo-nav checkout containing sim_data/ (default: script's repo)
#   --out-dir DIR     Directory to write tarballs, manifest, and checksums
#                     (default: ${ROOT:-$HOME/robonav}/handoff_snapshots)
#   --include-tours   Also archive $ROBO_NAV_DATA/vlnce_tours/ (~467 MB; required once for
#                     *_photo lookup modes such as vlm_map_photo and landmark_vlm_photo)
#   --tag TAG         Timestamp tag (default: UTC YYYYMMDD_HHMM)
set -euo pipefail

SCRIPT_REPO=$(cd "$(dirname "$0")/../.." && pwd)
ROOT=${ROOT:-$HOME/robonav}
REPO=$SCRIPT_REPO
OUT_DIR=$ROOT/handoff_snapshots
DATA=${ROBO_NAV_DATA:-$ROOT/data}
INCLUDE_TOURS=0
TAG=$(date -u '+%Y%m%d_%H%M')

while [ $# -gt 0 ]; do
  case "$1" in
    --repo) REPO=$2; shift 2 ;;
    --out-dir) OUT_DIR=$2; shift 2 ;;
    --include-tours) INCLUDE_TOURS=1; shift ;;
    --tag) TAG=$2; shift 2 ;;
    -h|--help)
      sed -n '2,18p' "$0"
      exit 0
      ;;
    *) echo "Unknown option: $1" >&2; exit 2 ;;
  esac
done

[ -d "$REPO/sim_data" ] || { echo "ERROR: $REPO/sim_data does not exist" >&2; exit 1; }
mkdir -p "$OUT_DIR"

PY=${ROOT}/LightNav-0/.venv/bin/python
[ -x "$PY" ] || PY=$(command -v python3)

MANIFEST="$OUT_DIR/MANIFEST_${TAG}.txt"
SIM_TAR="$OUT_DIR/robonav_sim_data_${TAG}.tar.gz"
TOURS_TAR="$OUT_DIR/robonav_vlnce_tours_${TAG}.tar.gz"
SUMS="$OUT_DIR/SHA256SUMS_${TAG}.txt"

echo "Writing manifest -> $MANIFEST"
{
  echo "# robo-nav Simulation Handoff Snapshot"
  echo "timestamp_utc: $(date -u '+%Y-%m-%dT%H:%M:%SZ')"
  echo "host: $(hostname -s 2>/dev/null || hostname)"
  echo "repo: $REPO"
  echo "git_branch: $(git -C "$REPO" rev-parse --abbrev-ref HEAD 2>/dev/null || echo unknown)"
  echo "git_head: $(git -C "$REPO" rev-parse --short HEAD 2>/dev/null || echo unknown)"
  echo ""
  echo "## git status -sb"
  git -C "$REPO" status -sb 2>/dev/null || true
  echo ""
  echo "## active tmux sessions"
  tmux ls 2>/dev/null || echo "(none)"
  echo ""
  echo "## GPU snapshot"
  nvidia-smi --query-gpu=name,memory.used,memory.total,utilization.gpu --format=csv 2>/dev/null || echo "(nvidia-smi unavailable)"
  echo ""
  echo "## resume_all.sh --status"
  (cd "$REPO" && bash scripts/habitat/resume_all.sh --status 2>&1) || true
  echo ""
  echo "## sim_data directory sizes"
  du -sh "$REPO"/sim_data/* 2>/dev/null || true
  echo ""
  echo "## goal_report summaries"
  for r in \
    sim_data/vlnce/runs/r2r_full_zeroshot \
    sim_data/vlnce/runs/r2r_218_s500_internvla \
    sim_data/vlnce/runs/r2r_218_s500_hydrogen \
    sim_data/vlnce/runs/r2r_218_s500_neon \
    sim_data/vlnce/runs/r2r_218_s500_nofloors \
    sim_data/vlnce/runs/r2r_218_s500_lightnav_argon \
    sim_data/vlnce/runs/r2r_218_s500_lightnav_neon \
    sim_data/vlnce/runs/r2r_218_s500 \
    sim_data/vlnce/runs/rxr12_s500_neon \
    sim_data/vlnce/runs/rxr12_s500_hydrogen \
    sim_data/vlnce/runs/rxr12_s500_internvla \
    sim_data/vlnce/runs/rxr12_s500_lightnav_neon \
    sim_data/vlnce/runs/rxr12_b2 \
    sim_data/objectnav_mp3d/runs/mp3d_220_s500_neon \
    sim_data/objectnav_mp3d/runs/mp3d_220_s500_hydrogen \
    sim_data/objectnav_mp3d/runs/mp3d_220_s500_lightnav \
    sim_data/objectnav_mp3d/runs/mp3d_220_s500_internvla \
    sim_data/goat/runs/val_unseen; do
    if [ -d "$REPO/$r" ]; then
      cnt=$(find "$REPO/$r" -maxdepth 1 -name '*.json' ! -name 'jobs_*.json' | wc -l)
      if [ "$cnt" -gt 0 ]; then
        echo ""
        echo "### $r ($cnt json files)"
        (cd "$REPO" && PYTHONPATH="$REPO" "$PY" -m robo_nav.habitat.goal_report --runs "$r" 2>&1 | head -n 30) || true
      fi
    fi
  done
  if [ -d "$REPO/sim_data/mp3d_lookalike/runs/lookalike60_neon" ]; then
    echo ""
    echo "### sim_data/mp3d_lookalike/runs/lookalike60_neon"
    (cd "$REPO" && PYTHONPATH="$REPO" "$PY" -m robo_nav.habitat.lookalike_report --runs sim_data/mp3d_lookalike/runs/lookalike60_neon 2>&1 | head -n 45) || true
  fi
} > "$MANIFEST"

echo "Archiving sim_data/ -> $SIM_TAR"
# Exit code 1 from GNU tar means a file changed while being read (expected for live logs).
tar_rc=0
tar --warning=no-file-changed --warning=no-file-removed \
  --exclude='*.tmp' --exclude='*.lock' \
  -C "$REPO" -czf "$SIM_TAR" sim_data || tar_rc=$?
if [ "$tar_rc" -ne 0 ] && [ "$tar_rc" -ne 1 ]; then
  echo "ERROR: tar failed with exit code $tar_rc" >&2
  exit "$tar_rc"
fi

FILES=("$MANIFEST" "$SIM_TAR")
if [ "$INCLUDE_TOURS" -eq 1 ]; then
  [ -d "$DATA/vlnce_tours" ] || { echo "ERROR: $DATA/vlnce_tours not found" >&2; exit 1; }
  echo "Archiving vlnce_tours/ -> $TOURS_TAR"
  tar -C "$DATA" -czf "$TOURS_TAR" vlnce_tours
  FILES+=("$TOURS_TAR")
fi

(cd "$OUT_DIR" && sha256sum "${FILES[@]##*/}") > "$SUMS"
FILES+=("$SUMS")

echo ""
echo "Snapshot complete:"
ls -lh "${FILES[@]}"
echo ""
echo "Next: upload the files above to the shared team Google Drive folder."
