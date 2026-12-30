#!/usr/bin/env bash
# Run a GOAT-Bench / RxR-CE / R2R-CE eval: one goat_env.py server (habitat env) + K goat_nav clients
# (LightNav-0's venv), then one resume pass for episodes that ended in planner_error (API errors).
# Rerunning the same command resumes: goat_nav skips results already in <out>.
#
#   bash scripts/habitat/run_eval.sh <goat|rxr|r2r> <out_dir> [options] [-- <goat_nav args>]
#
# What to run (one of):
#   --goals FILE          GOAT single-subtask goals with fixed starts (e.g. evals/goat/far_goals_10m.json)
#   --episode_list FILE   JSON list of {"index": i, ...} (e.g. evals/rxr/rxr_far_12m.json)
#   --episodes "0 1 2"    episode indices in the split (GOAT: whole lifelong episodes)
# Options:
#   --split S             default val_unseen
#   --clients K           goat_nav clients sharing one server (default 1; K > 1 uses serve --shared)
#   --env_gpu G           GPU for habitat-sim (default 0)
#   --nav_gpu G           GPU for the local VLA (needed by zeroshot/landmark modes).
#                         Default: none -- enough for the VLM-only modes vlm / vlm_map / landmark_vlm.
#   --policy P            local VLA driver: lightnav (default) or internvla_n1
#   --model_path PATH     override local VLA checkpoint path
#   --env_args "ARGS"     extra flags passed to goat_env.py serve (e.g. "--hfov 79 --image_hw 480 640")
#   --port P              default 5560
#   --maps DIR            landmark maps (default evals/goat/maps or evals/rxr/maps)
# Everything after -- goes to robo_nav.habitat.goat_nav (--modes, --budget_factor, --floors, ...).
#
# Env: ROOT (default ~/robonav), ROBO_NAV_DATA (default $ROOT/data), ROBO_NAV_VLM (claude|gemini),
# ROBO_NAV_GEMINI_MODEL, ANTHROPIC_API_KEY / GEMINI_API_KEY; ROBO_NAV_ENV_FILE, if set, is sourced
# first (a file of KEY=value lines, e.g. ~/.secrets/anthropic.env).
# Logs: <out>/serve_<pass>.log, <out>/client<k>_<pass>.log
set -uo pipefail

ROOT=${ROOT:-$HOME/robonav}
REPO=$(cd "$(dirname "$0")/../.." && pwd)
LV=$ROOT/LightNav-0/.venv/bin/python
CKPT=$ROOT/LightNav-0/checkpoints/LightNav-0
export MAMBA_ROOT_PREFIX=${MAMBA_ROOT_PREFIX:-$HOME/micromamba}
MM=${MICROMAMBA:-$(command -v micromamba || echo "$HOME/.local/bin/micromamba")}
export ROBO_NAV_DATA=${ROBO_NAV_DATA:-$ROOT/data}
export no_proxy=localhost,127.0.0.1 NO_PROXY=localhost,127.0.0.1

DS=${1:?usage: run_eval.sh <goat|rxr|r2r|objectnav_mp3d> <out_dir> [options] [-- goat_nav args]}
OUT=${2:?usage: run_eval.sh <goat|rxr|r2r|objectnav_mp3d> <out_dir> [options] [-- goat_nav args]}
shift 2
case $DS in goat|rxr|r2r|objectnav_mp3d) ;; *) echo "dataset must be goat, rxr, r2r or objectnav_mp3d"; exit 2;; esac
SPLIT=val_unseen; [ $DS = objectnav_mp3d ] && SPLIT=val
K=1; ENV_GPU=0; NAV_GPU=; PORT=5560; GOALS=; LIST=; EPISODES=
POLICY=lightnav; MODEL_PATH=; ENV_EXTRA=
MAPS=evals/$DS/maps; [ $DS = r2r -o $DS = objectnav_mp3d ] && MAPS=evals/rxr/maps
while [ $# -gt 0 ]; do
  case $1 in
    --goals) GOALS=$2;; --episode_list) LIST=$2;; --episodes) EPISODES=$2;;
    --split) SPLIT=$2;; --clients) K=$2;; --env_gpu) ENV_GPU=$2;; --nav_gpu) NAV_GPU=$2;;
    --policy) POLICY=$2;; --model_path) MODEL_PATH=$2;; --env_args) ENV_EXTRA=$2;;
    --port) PORT=$2;; --maps) MAPS=$2;;
    --) shift; break;;
    *) echo "unknown option $1 (goat_nav args go after --)"; exit 2;;
  esac
  shift 2
done
NAV_ARGS=("$@")
POLICY_ARGS=(--policy "$POLICY")
if [ "$POLICY" = internvla_n1 ]; then
  LV=$ROOT/InternNav/.venv/bin/python
  CKPT=${MODEL_PATH:-$ROOT/InternNav/checkpoints/InternVLA-N1-DualVLN}
  POLICY_ARGS+=(--internnav_root "$ROOT/InternNav")
elif [ -n "$MODEL_PATH" ]; then
  CKPT=$MODEL_PATH
fi
n_sel=0; [ -n "$GOALS" ] && n_sel=$((n_sel+1)); [ -n "$LIST" ] && n_sel=$((n_sel+1)); [ -n "$EPISODES" ] && n_sel=$((n_sel+1))
[ "$n_sel" = 1 ] || { echo "give exactly one of --goals / --episode_list / --episodes"; exit 2; }
[ -n "$GOALS" ] && [ $DS != goat ] && { echo "--goals is GOAT only"; exit 2; }

[ -n "${ROBO_NAV_ENV_FILE:-}" ] && { set -a; source "$ROBO_NAV_ENV_FILE"; set +a; }
# google-genai prefers GOOGLE_API_KEY when both are set; keep the one the user picked.
[ -n "${GEMINI_API_KEY:-}" ] && unset GOOGLE_API_KEY
export PYTHONPATH=$REPO${PYTHONPATH:+:$PYTHONPATH}

if [ $DS = goat ]; then SERVE=(--split "$SPLIT" --navmesh_cell_height 0.05)   # HM3D v0.2 navmesh re-bake
else SERVE=(--dataset "$DS" --split "$SPLIT"); fi
[ "$POLICY" = internvla_n1 ] && SERVE+=(--rgb_down)
if [ -n "$ENV_EXTRA" ]; then read -r -a _extra <<< "$ENV_EXTRA"; SERVE+=("${_extra[@]}"); fi
[ "$K" -gt 1 ] && SERVE=(--shared "${SERVE[@]}")

cd "$REPO"; mkdir -p "$OUT"
log() { echo "[$(date '+%F %T')] $*"; }

pending_ids() {  # episode indices in scene order that still have at least one incomplete/error mode
  "$LV" - "$OUT" "$LIST" "$EPISODES" "${NAV_ARGS[@]}" <<'PY'
import json, os, sys
out_dir, list_path, ep_str = sys.argv[1], sys.argv[2], sys.argv[3]
nav_args = sys.argv[4:]
modes = []
i = 0
while i < len(nav_args):
    if nav_args[i] == "--modes":
        i += 1
        while i < len(nav_args) and not nav_args[i].startswith("-"):
            modes.append(nav_args[i])
            i += 1
    else:
        i += 1
if not modes:
    modes = ["zeroshot", "landmark"]
if list_path:
    ids = [int(r["index"]) for r in json.load(open(list_path))]
else:
    ids = [int(x) for x in ep_str.split()]
keep = []
for idx in ids:
    need = False
    for m in modes:
        p = os.path.join(out_dir, f"ep{idx:04d}_{m}.json")
        if not os.path.exists(p):
            need = True
            break
        try:
            if json.load(open(p)).get("ended") == "planner_error":
                need = True
                break
        except Exception:
            need = True
            break
    if need:
        keep.append(str(idx))
print(" ".join(keep))
PY
}

write_jobs() {  # write pending (episode, mode) jobs in scene order to $1; prints job count
  local dst=$1
  "$LV" - "$dst" "$OUT" "$GOALS" "$LIST" "$EPISODES" "${NAV_ARGS[@]}" <<'PY'
import json, os, sys
dst, out_dir, goals_path, list_path, ep_str = sys.argv[1:6]
nav_args = sys.argv[6:]
modes = []
i = 0
while i < len(nav_args):
    if nav_args[i] == "--modes":
        i += 1
        while i < len(nav_args) and not nav_args[i].startswith("-"):
            modes.append(nav_args[i])
            i += 1
    else:
        i += 1
if not modes:
    modes = ["zeroshot", "landmark"]
if goals_path:
    items = [(int(g["episode"]), int(g["subtask"]), g) for g in json.load(open(goals_path))]
elif list_path:
    items = [(int(r["index"]), None, None) for r in json.load(open(list_path))]
else:
    items = [(int(x), None, None) for x in ep_str.split()]
jobs = []
for idx, only, start in items:
    name = f"ep{idx:04d}" if only is None else f"g{idx:04d}_{only:02d}"
    for m in modes:
        p = os.path.join(out_dir, f"{name}_{m}.json")
        if os.path.exists(p):
            try:
                if json.load(open(p)).get("ended") != "planner_error":
                    continue
            except Exception:
                pass
        jobs.append({"episode": idx, "mode": m, "only": only, "start": start})
with open(dst, "w") as f:
    json.dump(jobs, f)
print(len(jobs))
PY
}

selection() {  # goat_nav selection args for client $1 of $K, given pending episode list $2
  if [ -n "$GOALS" ]; then echo "--goals $GOALS --shard $1 $K"
  else
    local ids=$2
    # same scene order on every client, filtered to incomplete episodes so resumes stay balanced
    echo "--episodes $(echo $ids | tr ' ' '\n' | awk -v i=$1 -v k=$K 'NF && (NR-1)%k==i' | tr '\n' ' ')"
  fi
}

run_pass() {
  local tag=$1 slog=$OUT/serve_$1.log
  local ids="" jobs_file="$OUT/jobs_$1.json" n_jobs=0 serve_cmd=("${SERVE[@]}")
  if [ "$K" -gt 1 ]; then
    n_jobs=$(write_jobs "$jobs_file")
    if [ "$n_jobs" -eq 0 ]; then
      log "$tag pass: 0 pending jobs, skipping"
      return 0
    fi
    serve_cmd+=(--jobs "$jobs_file")
  elif [ -z "$GOALS" ]; then
    ids=$(pending_ids)
    if [ -z "$ids" ]; then
      log "$tag pass: 0 pending episodes, skipping"
      return 0
    fi
  fi
  : > "$slog"
  CUDA_VISIBLE_DEVICES=$ENV_GPU "$MM" run -n habitat python -I robo_nav/habitat/goat_env.py serve \
    "${serve_cmd[@]}" --port "$PORT" >> "$slog" 2>&1 &
  local spid=$!
  for _ in $(seq 90); do grep -q "GOAT env on" "$slog" && break; kill -0 $spid 2>/dev/null || break; sleep 2; done
  grep -q "GOAT env on" "$slog" || { log "env server not up, see $slog"; kill $spid 2>/dev/null; return 1; }
  local pids=() timeout=600 n_clients=$K
  if [ "$K" -gt 1 ]; then
    timeout=900
    [ "$n_jobs" -lt "$n_clients" ] && n_clients=$n_jobs
  fi
  for i in $(seq 0 $((n_clients-1))); do
    local sel
    if [ "$K" -gt 1 ]; then
      sel="--from_env"
    else
      sel=$(selection $i "$ids")
      [ "$sel" = "--episodes " ] && continue
    fi
    CUDA_VISIBLE_DEVICES=$NAV_GPU "$LV" -m robo_nav.habitat.goat_nav --model_path "$CKPT" \
      "${POLICY_ARGS[@]}" \
      --env tcp://127.0.0.1:$PORT --env_timeout_s $timeout ${MAPS:+--maps "$MAPS"} --out "$OUT" \
      $sel "${NAV_ARGS[@]}" > "$OUT/client${i}_$tag.log" 2>&1 &
    pids+=($!)
  done
  log "$tag pass: ${#pids[@]} client(s)$([ "$K" -gt 1 ] && echo " (dynamic queue: $n_jobs jobs)"), logs $OUT/client*_$tag.log"
  [ ${#pids[@]} -gt 0 ] && wait "${pids[@]}"
  kill $spid 2>/dev/null; wait $spid 2>/dev/null
}

n_err() { grep -l '"ended": "planner_error"' "$OUT"/*.json 2>/dev/null | wc -l; }

log "run_eval $DS $SPLIT -> $OUT (env GPU $ENV_GPU, nav GPU ${NAV_GPU:-none}, port $PORT): ${NAV_ARGS[*]}"
run_pass main || exit 1
log "main pass done: $(ls "$OUT"/*.json 2>/dev/null | wc -l) result files"
if [ "$(n_err)" -gt 0 ]; then log "$(n_err) planner_error results, resume pass"; run_pass resume; fi
log "done; planner_error left: $(n_err)"
log "report: $LV -m robo_nav.habitat.goal_report --runs $OUT"
