#!/usr/bin/env bash
# Standalone launcher for the MP3D Lookalike Instance-Disambiguation benchmark.
# Runs `lookalike_env.py` on its own ZMQ port (default 5565) so Lanes 1-5 are never disturbed.
#
# Usage:
#   ROBO_NAV_ENV_FILE=~/.config/robo-nav/env ROBO_NAV_GEMINI_MODEL=gemini-4-neon \
#     bash scripts/habitat/run_lookalike.sh <manifest.json> <out_dir> [--clients 8] [--port 5565] \
#       [--episodes "0 1"] [-- <goat_nav args>]
set -uo pipefail

ROOT=${ROOT:-$HOME/robonav}
REPO=$(cd "$(dirname "$0")/../.." && pwd)
LV=$ROOT/LightNav-0/.venv/bin/python
CKPT=$ROOT/LightNav-0/checkpoints/LightNav-0
export MAMBA_ROOT_PREFIX=${MAMBA_ROOT_PREFIX:-$HOME/micromamba}
MM=${MICROMAMBA:-$(command -v micromamba || echo "$HOME/.local/bin/micromamba")}
export ROBO_NAV_DATA=${ROBO_NAV_DATA:-$ROOT/data}
export no_proxy=localhost,127.0.0.1 NO_PROXY=localhost,127.0.0.1

MANIFEST=${1:?usage: run_lookalike.sh <manifest.json> <out_dir> [options] [-- goat_nav args]}
OUT=${2:?usage: run_lookalike.sh <manifest.json> <out_dir> [options] [-- goat_nav args]}
shift 2

K=8; ENV_GPU=0; PORT=5565; MAPS=evals/rxr/maps; EPISODES=; SUCCESS_DIST=0.25
while [ $# -gt 0 ]; do
  case $1 in
    --clients) K=$2;; --env_gpu) ENV_GPU=$2;; --port) PORT=$2;;
    --maps) MAPS=$2;; --episodes) EPISODES=$2;; --success_distance) SUCCESS_DIST=$2;;
    --) shift; break;;
    *) echo "unknown option $1"; exit 2;;
  esac
  shift 2
done
NAV_ARGS=("$@")

[ -n "${ROBO_NAV_ENV_FILE:-}" ] && { set -a; source "$ROBO_NAV_ENV_FILE"; set +a; }
[ -n "${GEMINI_API_KEY:-}" ] && unset GOOGLE_API_KEY
export PYTHONPATH=$REPO${PYTHONPATH:+:$PYTHONPATH}

cd "$REPO"; mkdir -p "$OUT"
shopt -s nullglob
old_logs=("$OUT"/*.log)
shopt -u nullglob
if [ ${#old_logs[@]} -gt 0 ]; then
  dst="$OUT/logs_$(date '+%Y%m%d_%H%M%S')"
  mkdir -p "$dst"
  mv "${old_logs[@]}" "$dst/"
fi

log() { echo "[$(date '+%F %T')] $*"; }

write_jobs() {
  local dst=$1
  "$LV" - "$dst" "$OUT" "$MANIFEST" "$EPISODES" "${NAV_ARGS[@]}" <<'PY'
import json, os, sys
dst, out_dir, manifest_path, ep_str = sys.argv[1:5]
nav_args = sys.argv[5:]
modes = []
i = 0
while i < len(nav_args):
    if nav_args[i] == "--modes":
        i += 1
        while i < len(nav_args) and not nav_args[i].startswith("-"):
            modes.append(nav_args[i]); i += 1
    else:
        i += 1
if not modes:
    modes = ["vlm_map", "vlm_map_photo"]
if ep_str.strip():
    ids = [int(x) for x in ep_str.split()]
else:
    ids = [int(r["index"]) for r in json.load(open(manifest_path))]
jobs = []
for idx in ids:
    for m in modes:
        p = os.path.join(out_dir, f"ep{idx:04d}_{m}.json")
        if os.path.exists(p):
            try:
                if json.load(open(p)).get("ended") != "planner_error":
                    continue
            except Exception:
                pass
        jobs.append({"episode": idx, "mode": m, "only": None, "start": None})
with open(dst, "w") as f:
    json.dump(jobs, f)
print(len(jobs))
PY
}

run_pass() {
  local tag=$1 slog=$OUT/serve_$1.log jobs_file=$OUT/jobs_$1.json
  local n_jobs
  n_jobs=$(write_jobs "$jobs_file")
  if [ "$n_jobs" -eq 0 ]; then
    log "$tag pass: 0 pending jobs, skipping"
    return 0
  fi
  : > "$slog"
  CUDA_VISIBLE_DEVICES=$ENV_GPU "$MM" run -n habitat python -I robo_nav/habitat/lookalike_env.py serve \
    --manifest "$MANIFEST" --shared --jobs "$jobs_file" --success_distance "$SUCCESS_DIST" \
    --port "$PORT" >> "$slog" 2>&1 &
  local spid=$!
  for _ in $(seq 90); do grep -q "GOAT env on" "$slog" && break; kill -0 $spid 2>/dev/null || break; sleep 2; done
  grep -q "GOAT env on" "$slog" || { log "env server not up, see $slog"; kill $spid 2>/dev/null; return 1; }
  local n_clients=$K
  [ "$n_jobs" -lt "$n_clients" ] && n_clients=$n_jobs
  local pids=()
  for i in $(seq 0 $((n_clients-1))); do
    CUDA_VISIBLE_DEVICES="" "$LV" -m robo_nav.habitat.goat_nav --model_path "$CKPT" \
      --env tcp://127.0.0.1:$PORT --env_timeout_s 900 --maps "$MAPS" --out "$OUT" \
      --from_env "${NAV_ARGS[@]}" > "$OUT/client${i}_$tag.log" 2>&1 &
    pids+=($!)
  done
  log "$tag pass: ${#pids[@]} client(s) (dynamic queue: $n_jobs jobs)"
  [ ${#pids[@]} -gt 0 ] && wait "${pids[@]}"
  kill $spid 2>/dev/null; wait $spid 2>/dev/null
}

n_err() { grep -l '"ended": "planner_error"' "$OUT"/*.json 2>/dev/null | wc -l; }

log "run_lookalike $MANIFEST -> $OUT (port $PORT, model=${ROBO_NAV_GEMINI_MODEL:-default}): ${NAV_ARGS[*]}"
run_pass main || exit 1
if [ "$(n_err)" -gt 0 ]; then
  log "$(n_err) planner_error results, resume pass"
  run_pass resume
fi
log "done; planner_error left: $(n_err)"
"$LV" -m robo_nav.habitat.lookalike_report --runs "$OUT"
