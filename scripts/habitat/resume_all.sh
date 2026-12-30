#!/usr/bin/env bash
# One-command resume & status tool for the IROS 2027 simulation benchmark lanes.
# Safe to re-run after a host reboot or interruption:
#   - Refuses to start a lane if its ZMQ port already has a running `run_eval.sh`
#   - Skips any run that already reached 100% done (`ended == "done"` for every episode x mode)
#   - Archives existing `*.log` files into `logs_<timestamp>/` before resuming a partial run
#
# Usage:
#   bash scripts/habitat/resume_all.sh              # launch all 5 lanes in background
#   bash scripts/habitat/resume_all.sh --status     # print progress table for all queued runs
#   bash scripts/habitat/resume_all.sh --lane 5     # launch only lane 5 (1|2|3|4|5)
#
# Note: The MP3D lookalike benchmark (`lookalike60_neon`, port 5565) is tracked in `--status`
# as L6 and launched separately via `scripts/habitat/run_lookalike.sh`.
# For cross-family Claude runs, set `ROBO_NAV_VLM=claude` with `ANTHROPIC_API_KEY` and invoke
# `scripts/habitat/run_eval.sh` directly (see docs/sim_handoff.md).
set -uo pipefail

REPO=$(cd "$(dirname "$0")/../.." && pwd)
ENV_FILE=${ROBO_NAV_ENV_FILE:-$HOME/.config/robo-nav/env}
LOG_ROOT=$REPO/sim_data/resume_logs
mkdir -p "$LOG_ROOT"
cd "$REPO"

# Helper: count done JSONs in <dir> for a space-separated list of modes.
count_done() {
  local dir=$1 modes=$2
  python3 - "$dir" "$modes" <<'PY'
import json, sys
from pathlib import Path
p, modes = Path(sys.argv[1]), set(sys.argv[2].split())
if not p.exists():
    print(0)
    raise SystemExit
n = 0
for f in p.glob("ep*.json"):
    try:
        d = json.loads(f.read_text())
    except Exception:
        continue
    if d.get("mode") in modes and d.get("ended") == "done" and d.get("subtasks"):
        n += 1
print(n)
PY
}

archive_logs() {
  local dir=$1
  [ -d "$dir" ] || return 0
  shopt -s nullglob
  local logs=("$dir"/*.log)
  shopt -u nullglob
  if [ ${#logs[@]} -gt 0 ]; then
    local dst="$dir/logs_$(date '+%Y%m%d_%H%M%S')"
    mkdir -p "$dst"
    mv "${logs[@]}" "$dst/"
  fi
}

# run_if_needed <target_count> <modes_str> <gemini_model> <out_dir> -- <run_eval.sh args...>
run_if_needed() {
  local target=$1 modes=$2 model=$3 out_dir=$4
  shift 4
  [ "${1:-}" = "--" ] && shift
  local done
  done=$(count_done "$out_dir" "$modes")
  if [ "$done" -ge "$target" ]; then
    echo "[$(date '+%F %T')] SKIP $out_dir (already $done/$target done)"
    return 0
  fi
  archive_logs "$out_dir"
  echo "[$(date '+%F %T')] START $out_dir ($done/$target done, model=$model)"
  ROBO_NAV_ENV_FILE="$ENV_FILE" ROBO_NAV_GEMINI_MODEL="$model" \
    bash scripts/habitat/run_eval.sh "$@"
  local rc=$?
  done=$(count_done "$out_dir" "$modes")
  echo "[$(date '+%F %T')] END $out_dir (exit=$rc, now $done/$target done)"
}

lane1_gpu() {
  echo "[$(date '+%F %T')] === Lane 1 (GPU 0, port 5562) started ==="
  run_if_needed 436 "zeroshot landmark" gemini-4-neon sim_data/vlnce/runs/r2r_218_s500_internvla -- \
    r2r sim_data/vlnce/runs/r2r_218_s500_internvla \
    --episode_list evals/r2r/r2r_val_218.json --policy internvla_n1 \
    --env_args "--hfov 79 --image_hw 480 640" --env_gpu 0 --nav_gpu 0 --port 5562 -- \
    --modes zeroshot landmark --subtask_steps 500

  run_if_needed 218 "landmark" gemini-4-argon sim_data/vlnce/runs/r2r_218_s500_lightnav_argon -- \
    r2r sim_data/vlnce/runs/r2r_218_s500_lightnav_argon \
    --episode_list evals/r2r/r2r_val_218.json --policy lightnav \
    --env_gpu 0 --nav_gpu 0 --port 5562 -- \
    --modes landmark --subtask_steps 500

  run_if_needed 218 "landmark" gemini-4-neon sim_data/vlnce/runs/r2r_218_s500_lightnav_neon -- \
    r2r sim_data/vlnce/runs/r2r_218_s500_lightnav_neon \
    --episode_list evals/r2r/r2r_val_218.json --policy lightnav \
    --env_gpu 0 --nav_gpu 0 --port 5562 -- \
    --modes landmark --subtask_steps 500

  run_if_needed 240 "zeroshot landmark" gemini-4-neon sim_data/vlnce/runs/rxr12_s500_internvla -- \
    rxr sim_data/vlnce/runs/rxr12_s500_internvla \
    --episode_list evals/rxr/rxr_far_12m.json --policy internvla_n1 \
    --env_args "--hfov 79 --image_hw 480 640" --env_gpu 0 --nav_gpu 0 --port 5562 -- \
    --modes zeroshot landmark --subtask_steps 500

  run_if_needed 120 "landmark" gemini-4-neon sim_data/vlnce/runs/rxr12_s500_lightnav_neon -- \
    rxr sim_data/vlnce/runs/rxr12_s500_lightnav_neon \
    --episode_list evals/rxr/rxr_far_12m.json --policy lightnav \
    --env_gpu 0 --nav_gpu 0 --port 5562 -- \
    --modes landmark --subtask_steps 500

  run_if_needed 440 "zeroshot landmark" gemini-4-neon sim_data/objectnav_mp3d/runs/mp3d_220_s500_lightnav -- \
    objectnav_mp3d sim_data/objectnav_mp3d/runs/mp3d_220_s500_lightnav \
    --episode_list evals/objectnav_mp3d/mp3d_objnav_220.json --policy lightnav \
    --env_gpu 0 --nav_gpu 0 --port 5562 -- \
    --modes zeroshot landmark --arrive_prompt new --subtask_steps 500

  run_if_needed 440 "zeroshot landmark" gemini-4-neon sim_data/objectnav_mp3d/runs/mp3d_220_s500_internvla -- \
    objectnav_mp3d sim_data/objectnav_mp3d/runs/mp3d_220_s500_internvla \
    --episode_list evals/objectnav_mp3d/mp3d_objnav_220.json --policy internvla_n1 \
    --env_args "--hfov 79 --image_hw 480 640" --env_gpu 0 --nav_gpu 0 --port 5562 -- \
    --modes zeroshot landmark --arrive_prompt new --subtask_steps 500
  echo "[$(date '+%F %T')] === Lane 1 complete ==="
}

lane2_neon_vln() {
  echo "[$(date '+%F %T')] === Lane 2 (Neon VLN-CE, port 5560) started ==="
  run_if_needed 360 "vlm_map vlm landmark_vlm" gemini-4-neon sim_data/vlnce/runs/rxr12_s500_neon -- \
    rxr sim_data/vlnce/runs/rxr12_s500_neon \
    --episode_list evals/rxr/rxr_far_12m.json --clients 8 --env_gpu 0 --port 5560 -- \
    --modes vlm_map vlm landmark_vlm --subtask_steps 500

  run_if_needed 654 "vlm_map vlm landmark_vlm" gemini-4-neon sim_data/vlnce/runs/r2r_218_s500_neon -- \
    r2r sim_data/vlnce/runs/r2r_218_s500_neon \
    --episode_list evals/r2r/r2r_val_218.json --clients 8 --env_gpu 0 --port 5560 -- \
    --modes vlm_map vlm landmark_vlm --subtask_steps 500
  echo "[$(date '+%F %T')] === Lane 2 complete ==="
}

lane3_hydrogen() {
  echo "[$(date '+%F %T')] === Lane 3 (Hydrogen, port 5561) started ==="
  run_if_needed 654 "vlm_map vlm landmark_vlm" gemini-4-hydrogen sim_data/vlnce/runs/r2r_218_s500_hydrogen -- \
    r2r sim_data/vlnce/runs/r2r_218_s500_hydrogen \
    --episode_list evals/r2r/r2r_val_218.json --clients 8 --env_gpu 0 --port 5561 -- \
    --modes vlm_map vlm landmark_vlm --subtask_steps 500

  run_if_needed 360 "vlm_map vlm landmark_vlm" gemini-4-hydrogen sim_data/vlnce/runs/rxr12_s500_hydrogen -- \
    rxr sim_data/vlnce/runs/rxr12_s500_hydrogen \
    --episode_list evals/rxr/rxr_far_12m.json --clients 8 --env_gpu 0 --port 5561 -- \
    --modes vlm_map vlm landmark_vlm --subtask_steps 500

  run_if_needed 880 "vlm_map_photo vlm_map vlm landmark_vlm" gemini-4-hydrogen sim_data/objectnav_mp3d/runs/mp3d_220_s500_hydrogen -- \
    objectnav_mp3d sim_data/objectnav_mp3d/runs/mp3d_220_s500_hydrogen \
    --episode_list evals/objectnav_mp3d/mp3d_objnav_220.json --clients 8 --env_gpu 0 --port 5561 -- \
    --modes vlm_map_photo vlm_map vlm landmark_vlm --arrive_prompt new --subtask_steps 500
  echo "[$(date '+%F %T')] === Lane 3 complete ==="
}

lane4_neon_mp3d() {
  echo "[$(date '+%F %T')] === Lane 4 (Neon MP3D ObjectNav + Photo, port 5563) started ==="
  run_if_needed 880 "vlm_map_photo vlm_map vlm landmark_vlm" gemini-4-neon sim_data/objectnav_mp3d/runs/mp3d_220_s500_neon -- \
    objectnav_mp3d sim_data/objectnav_mp3d/runs/mp3d_220_s500_neon \
    --episode_list evals/objectnav_mp3d/mp3d_objnav_220.json --clients 8 --env_gpu 0 --port 5563 -- \
    --modes vlm_map_photo vlm_map vlm landmark_vlm --arrive_prompt new --subtask_steps 500
  echo "[$(date '+%F %T')] === Lane 4 complete ==="
}

lane5_argon_nofloors() {
  echo "[$(date '+%F %T')] === Lane 5 (Argon no-floors, port 5564) started ==="
  run_if_needed 654 "vlm_map vlm landmark_vlm" gemini-4-argon sim_data/vlnce/runs/r2r_218_s500_nofloors -- \
    r2r sim_data/vlnce/runs/r2r_218_s500_nofloors \
    --episode_list evals/r2r/r2r_val_218.json --clients 8 --env_gpu 0 --port 5564 -- \
    --modes vlm_map vlm landmark_vlm --subtask_steps 500
  echo "[$(date '+%F %T')] === Lane 5 complete ==="
}

print_status() {
  python3 - <<'PY'
import json
from pathlib import Path

ROWS = [
    ("L1", 5562, "r2r_218_s500_internvla",     "sim_data/vlnce/runs/r2r_218_s500_internvla",         436, {"zeroshot", "landmark"}),
    ("L1", 5562, "r2r_218_s500_lightnav_argon","sim_data/vlnce/runs/r2r_218_s500_lightnav_argon",    218, {"landmark"}),
    ("L1", 5562, "r2r_218_s500_lightnav_neon", "sim_data/vlnce/runs/r2r_218_s500_lightnav_neon",     218, {"landmark"}),
    ("L1", 5562, "rxr12_s500_internvla",       "sim_data/vlnce/runs/rxr12_s500_internvla",           240, {"zeroshot", "landmark"}),
    ("L1", 5562, "rxr12_s500_lightnav_neon",   "sim_data/vlnce/runs/rxr12_s500_lightnav_neon",       120, {"landmark"}),
    ("L1", 5562, "mp3d_220_s500_lightnav",     "sim_data/objectnav_mp3d/runs/mp3d_220_s500_lightnav",440, {"zeroshot", "landmark"}),
    ("L1", 5562, "mp3d_220_s500_internvla",    "sim_data/objectnav_mp3d/runs/mp3d_220_s500_internvla",440, {"zeroshot", "landmark"}),
    ("L2", 5560, "rxr12_s500_neon",            "sim_data/vlnce/runs/rxr12_s500_neon",                360, {"vlm_map", "vlm", "landmark_vlm"}),
    ("L2", 5560, "r2r_218_s500_neon",          "sim_data/vlnce/runs/r2r_218_s500_neon",              654, {"vlm_map", "vlm", "landmark_vlm"}),
    ("L3", 5561, "r2r_218_s500_hydrogen",      "sim_data/vlnce/runs/r2r_218_s500_hydrogen",          654, {"vlm_map", "vlm", "landmark_vlm"}),
    ("L3", 5561, "rxr12_s500_hydrogen",        "sim_data/vlnce/runs/rxr12_s500_hydrogen",            360, {"vlm_map", "vlm", "landmark_vlm"}),
    ("L3", 5561, "mp3d_220_s500_hydrogen",     "sim_data/objectnav_mp3d/runs/mp3d_220_s500_hydrogen",880, {"vlm_map_photo", "vlm_map", "vlm", "landmark_vlm"}),
    ("L4", 5563, "mp3d_220_s500_neon",         "sim_data/objectnav_mp3d/runs/mp3d_220_s500_neon",    880, {"vlm_map_photo", "vlm_map", "vlm", "landmark_vlm"}),
    ("L5", 5564, "r2r_218_s500_nofloors",      "sim_data/vlnce/runs/r2r_218_s500_nofloors",          654, {"vlm_map", "vlm", "landmark_vlm"}),
    ("L6*",5565, "lookalike60_neon",           "sim_data/mp3d_lookalike/runs/lookalike60_neon",      240, {"vlm_map", "vlm_map_photo", "landmark_vlm", "landmark_vlm_photo"}),
]
print(f"{'Lane':<4} {'Port':<5} {'Run':<28} {'Done':>9} {'Err':>4} {'Pct':>6}  {'Cost':>8}")
print("-" * 74)
tot_done = tot_target = 0
tot_cost = 0.0
for lane, port, name, rdir, target, modes in ROWS:
    p = Path(rdir)
    done = err = 0
    cost = 0.0
    if p.exists():
        for f in p.glob("ep*.json"):
            try:
                d = json.loads(f.read_text())
            except Exception:
                continue
            if d.get("mode") not in modes:
                continue
            cost += (d.get("usage") or {}).get("cost_usd", 0.0) or 0.0
            if d.get("ended") == "done" and d.get("subtasks"):
                done += 1
            else:
                err += 1
    tot_done += done
    tot_target += target
    tot_cost += cost
    pct = 100.0 * done / target
    print(f"{lane:<4} {port:<5} {name:<28} {done:4d}/{target:<4d} {err:4d} {pct:5.1f}%  ${cost:7.2f}")
print("-" * 74)
print(f"{'ALL':<10} {'':<28} {tot_done:4d}/{tot_target:<4d} {'':>4} {100.0*tot_done/tot_target:5.1f}%  ${tot_cost:7.2f}")
print("* L6 (lookalike60_neon) is launched separately via scripts/habitat/run_lookalike.sh.")
PY
}

port_busy() {
  local port=$1
  pgrep -f "goat_env.py serve.*--port $port" >/dev/null 2>&1 || pgrep -f "run_eval.sh.*--port $port" >/dev/null 2>&1
}

launch_lane() {
  local num=$1 port=$2
  if port_busy "$port" || pgrep -f "resume_all\.sh --_run-lane $num$" >/dev/null 2>&1; then
    echo "Lane $num (port $port): already running — skipped."
    return 0
  fi
  local log="$LOG_ROOT/lane${num}_$(date '+%Y%m%d_%H%M%S').log"
  nohup bash "$0" --_run-lane "$num" > "$log" 2>&1 < /dev/null &
  echo "Lane $num (port $port): launched PID $! -> $log"
}

case "${1:-}" in
  --status)
    print_status
    ;;
  --_run-lane)
    case "${2:?}" in
      1) lane1_gpu ;;
      2) lane2_neon_vln ;;
      3) lane3_hydrogen ;;
      4) lane4_neon_mp3d ;;
      5) lane5_argon_nofloors ;;
      *) echo "invalid lane: $2"; exit 2 ;;
    esac
    ;;
  --lane)
    [ -f "$ENV_FILE" ] || { echo "missing env file: $ENV_FILE"; exit 1; }
    case "${2:?}" in
      1) launch_lane 1 5562 ;;
      2) launch_lane 2 5560 ;;
      3) launch_lane 3 5561 ;;
      4) launch_lane 4 5563 ;;
      5) launch_lane 5 5564 ;;
      *) echo "lane must be 1, 2, 3, 4 or 5"; exit 2 ;;
    esac
    ;;
  "")
    [ -f "$ENV_FILE" ] || { echo "missing env file: $ENV_FILE"; exit 1; }
    launch_lane 1 5562
    launch_lane 2 5560
    launch_lane 3 5561
    launch_lane 4 5563
    launch_lane 5 5564
    echo "Check progress anytime: bash scripts/habitat/resume_all.sh --status"
    ;;
  *)
    echo "usage: $0 [--status | --lane <1|2|3|4|5>]"
    exit 2
    ;;
esac
