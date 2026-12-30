# `robo-nav` Simulation Experiments Handoff

> **Handoff date:** 2026-12-30 (snapshot taken at ~00:48 UTC)
> **Target deadline:** IROS 2027 (verify exact submission date; previously tracked as March 1, 2027)
> **Repo:** `https://github.com/yuen-liu/robo-nav` (public; `sim_data/`, `download_mp.py`, and checkpoints are intentionally gitignored)
> **Full benchmark roadmap:** [`results/iros2027_eval_plan.md`](../results/iros2027_eval_plan.md)

This document summarizes what simulation experiments are **done**, **currently in progress**, and **still left to run**, along with how to **restore data**, **resume runs**, **generate reports**, and **take a final snapshot**.

---

## 1. Quick Status Overview (2026-12-30 ~00:48 UTC)

Experiments are organized into **6 concurrent lanes** on 1 GPU (`NVIDIA A100-SXM4-40GB`, ~29.3 GiB used across 6 Habitat env servers + 1 local VLA driver):

- **Lanes 1–5** are managed by `scripts/habitat/resume_all.sh` (ports `5560`–`5564`).
- **Lane 6** (`lookalike60_neon`, port `5565`) is launched separately via `scripts/habitat/run_lookalike.sh`.
- **Resumability:** Every `run_eval.sh` / `run_lookalike.sh` call is safe to interrupt and restart. Completed episodes are skipped automatically; any `ended == "planner_error"` JSON is automatically retried in a resume pass.

### A. Completed Runs (Ready for Paper Tables)

| Run Directory | Benchmark | Model / Driver | Modes | Done | Headline SR (SPL) | API Cost |
| :--- | :--- | :--- | :--- | :---: | :--- | ---: |
| `sim_data/goat/runs/val_unseen` | GOAT-Bench (HM3D, text only) | LightNav-0 + `gemini-4-argon` | `landmark`, `zeroshot` | 720/720 eps | `landmark` **59.3%** (0.349) vs `zeroshot` 50.5% (0.216) *(1,847 subtasks)* | $166.98 |
| `sim_data/vlnce/runs/rxr12_b2` | RxR-CE (`rxr_far_12m`, 2x budget) | LightNav-0 + `gemini-4-argon` | 5 modes | 600/600 | `vlm_map` **62.5%** (0.533), `vlm` 50.0% (0.434), `landmark_vlm` 43.3% (0.372), `landmark` 30.0% (0.298), `zeroshot` 65.0% @ 500s *(49.2% @ 2x)* | $99.33 |
| `sim_data/vlnce/runs/r2r_full_zeroshot` | R2R-CE full `val_unseen` | LightNav-0 | `zeroshot` | 1,839/1,839 | `zeroshot` **66.3%** (0.620) | $0.00 |
| `sim_data/vlnce/runs/r2r_218_s500_internvla` | R2R-CE (`r2r_val_218`, 500s) | InternVLA-N1-DualVLN + `gemini-4-neon` | `landmark`, `zeroshot` | 436/436 | `landmark` **64.7%** (0.372) vs `zeroshot` 59.6% (0.528) | $84.77 |
| `sim_data/vlnce/runs/r2r_218_s500_hydrogen` | R2R-CE (`r2r_val_218`, 500s) | `gemini-4-hydrogen` | `vlm`, `vlm_map`, `landmark_vlm` | 654/654 | `vlm` 68.8% (0.609), `vlm_map` 67.9% (0.601), `landmark_vlm` 67.9% (0.496) | $259.07 |
| `sim_data/vlnce/runs/rxr12_s500_neon` | RxR-CE (`rxr_far_12m`, 500s) | `gemini-4-neon` | `vlm`, `vlm_map`, `landmark_vlm` | 360/360 | `vlm` 84.2% (0.690), `vlm_map` 80.0% (0.681), `landmark_vlm` 78.3% (0.600) | $344.71 |

*(Also preserved in `sim_data/`: earlier GOAT pilots, MuJoCo `val_2` landmark runs including `batch1` and `gemini_batch1`, and MuJoCo localization benchmark `sim_data/loc/val2/results.json`.)*

### B. In-Progress / Partial Runs (Resume First)

| Lane (Port) | Run Directory | Model / Driver | Progress | Errors | Interim SR (SPL) | Cost | Notes |
| :---: | :--- | :--- | :---: | :---: | :--- | ---: | :--- |
| L1 (5562) | `sim_data/vlnce/runs/r2r_218_s500_lightnav_argon` | LightNav-0 + `gemini-4-argon` | **7 / 218** (3.2%) | 1 | — | $5.33 | Single-client GPU run; slow due to high `gemini-4-argon` thinking latency (observed up to ~1,543 s for one call). |
| L2 (5560) | `sim_data/vlnce/runs/r2r_218_s500_neon` | `gemini-4-neon` | **223 / 654** (34.1%) | 0 | `vlm` 81.6% (0.705), `vlm_map` 81.6% (0.687), `landmark_vlm` 73.2% (0.552) | $161.61 | 8 API clients; actively progressing. |
| L3 (5561) | `sim_data/vlnce/runs/rxr12_s500_hydrogen` | `gemini-4-hydrogen` | **241 / 360** (66.9%) | 11 | `vlm_map` 77.2% (0.612), `landmark_vlm` 73.8% (0.507), `vlm` 67.1% (0.543) | $158.24 | 8 API clients; errors auto-retried on resume. |
| L4 (5563) | `sim_data/objectnav_mp3d/runs/mp3d_220_s500_neon` | `gemini-4-neon` | **511 / 880** (58.1%) | 1 | `landmark_vlm` 51.2% (0.326), `vlm_map` 47.7% (0.332), `vlm_map_photo` 43.1% (0.301), `vlm` 35.4% (0.241) | $490.02 | 8 API clients; requires `vlnce_tours/` for `vlm_map_photo`. |
| L5 (5564) | `sim_data/vlnce/runs/r2r_218_s500_nofloors` | `gemini-4-argon` (`--floors` off) | **197 / 654** (30.1%) | 2 | `vlm_map` 86.6% (0.679), `vlm` 86.4% (0.684), `landmark_vlm` 78.1% (0.561) | $160.43 | 8 API clients; actively progressing. |
| L6 (5565) | `sim_data/mp3d_lookalike/runs/lookalike60_neon` | `gemini-4-neon` | **71 / 240** (29.6%) | 0 | Paired `vlm_map_photo` 72.2% vs `vlm_map` 66.7% (`n=18`); `landmark_vlm_photo` 82.4% vs `landmark_vlm` 70.6% (`n=17`) | $38.12 | 8 API clients; run via `run_lookalike.sh`; requires `vlnce_tours/`. |
| *(older)* | `sim_data/vlnce/runs/r2r_218_s500` | LightNav-0 + `gemini-4-argon` (`--floors` on) | `zeroshot` 218/218; `landmark` 172/218; `vlm` 139/218; `vlm_map` 139/218 | 1 | `vlm_map` 77.7%, `vlm` 72.7%, `landmark` 68.6%, `zeroshot` 62.8% | $76.27 | Paused since Nov 25 / Dec 11; not auto-queued in `resume_all.sh`. |
| *(older)* | `sim_data/goat/runs/far10_b2` | `gemini-4-argon` | 435 / 480 | 12 | `vlm_map` 9.3%, `landmark_vlm` 5.8%, `vlm` 2.8%, `landmark` 0.0% | $62.18 | Requires `scene_datasets/hm3d` (not currently on the GPU host). |

### C. Queued / Not Started in `resume_all.sh`

| Lane | Run Directory | Target | Modes | Model / Driver |
| :---: | :--- | :---: | :--- | :--- |
| L1 | `sim_data/vlnce/runs/r2r_218_s500_lightnav_neon` | 218 | `landmark` | LightNav-0 + `gemini-4-neon` |
| L1 | `sim_data/vlnce/runs/rxr12_s500_internvla` | 240 | `zeroshot landmark` | InternVLA-N1-DualVLN + `gemini-4-neon` |
| L1 | `sim_data/vlnce/runs/rxr12_s500_lightnav_neon` | 120 | `landmark` | LightNav-0 + `gemini-4-neon` |
| L1 | `sim_data/objectnav_mp3d/runs/mp3d_220_s500_lightnav` | 440 | `zeroshot landmark` | LightNav-0 + `gemini-4-neon` |
| L1 | `sim_data/objectnav_mp3d/runs/mp3d_220_s500_internvla` | 440 | `zeroshot landmark` | InternVLA-N1-DualVLN + `gemini-4-neon` |
| L3 | `sim_data/objectnav_mp3d/runs/mp3d_220_s500_hydrogen` | 880 | `vlm_map_photo vlm_map vlm landmark_vlm` | `gemini-4-hydrogen` |

### D. Remaining Longer-Term Work (Outside `resume_all.sh`)

- **Cross-family VLM baseline (Claude):** Run `r2r_218_s500`, `rxr12_s500`, and `mp3d_220_s500` with `ROBO_NAV_VLM=claude` and a workspace-scoped `ANTHROPIC_API_KEY` (note: org-scoped Anthropic keys return HTTP 400).
- **Local open-weight planner (`Qwen3-VL-8B/32B`):** Run with `ROBO_NAV_VLM=qwen` against a local vLLM server (`$0` API spend).
- **Weaker driver policy:** `StreamVLN` integration for the 3-point driver-strength curve (`LightNav-0`, `InternVLA-N1`, `StreamVLN`).
- **HM3D-backed benchmarks:** Download `scene_datasets/hm3d` (requires `MATTERPORT_TOKEN_ID` / `MATTERPORT_TOKEN_SECRET`) to finish `far10_b2`, add GOAT image-goal support (822 skipped subtasks), and run HM3D-OVON / HM3D ObjectNav v2.
- **Additional benchmarks:** See Part 2 of [`results/iros2027_eval_plan.md`](../results/iros2027_eval_plan.md) (IR2R-CE, REVERIE-CE/SOON-CE, VLFM/3D-Mem external baselines).
- **Real-robot trials (`myAGV`):** Maps and `evals/real/tm2/` are frozen; 0/108 trial rows recorded locally.

---

## 2. Where Everything Lives (Data & Storage)

| Artifact | Size | Where Stored | Notes |
| :--- | :---: | :--- | :--- |
| Code, eval manifests, text landmark maps (`evals/goat/maps/`, `evals/rxr/maps/`, `evals/mp3d_lookalike/episodes.json`, `evals/objectnav_mp3d/mp3d_objnav_220.json`) | ~4 MB | GitHub (`yuen-liu/robo-nav`) | Tracked in git. |
| Project demo website | ~248 MB | GitHub `gh-pages` branch | Synced with `origin/gh-pages`. |
| **Simulation results (`sim_data/`)** | ~121 MB (~20 MB gzipped) | Shared Google Drive folder (`robo-nav-sim-handoff-2026-12`) | Contains all JSONs, logs, `mp3d_lookalike/build/` renders, and historical tarballs. Extract into repo root (`tar -xzf ... -C robo-nav`). |
| **Walkthrough tour frames (`vlnce_tours/`)** | ~467 MB | Shared Google Drive folder (`robo-nav-sim-handoff-2026-12`) | Required by `vlm_map_photo` and `landmark_vlm_photo` (`robo_nav/landmark/photos.py`). Extract into `$ROBO_NAV_DATA/`. |
| Gated MP3D scene meshes (`scene_datasets/mp3d`) | 21 GB | **Not uploaded** (Matterport ToU) | Each user/lab requests access at `niessner.github.io/Matterport/` to obtain `download_mp.py` (never commit it). |
| Gated HM3D scene meshes (`scene_datasets/hm3d`) | — | **Not on disk** | Download via `scripts/habitat/setup_habitat.sh hm3d` using `MATTERPORT_TOKEN_ID` / `MATTERPORT_TOKEN_SECRET`. |
| Dataset episodes (`datasets/`) | 838 MB | Re-downloadable | `goat_bench`, `objectnav`, `R2R_VLNCE_v1-3_preprocessed`, `RxR_VLNCE_v0`. |
| `LightNav-0` repo + `.venv` + checkpoint | 22 GB | `github.com/LightOrigins/LightNav-0` + HF | Expected at `$ROOT/LightNav-0/checkpoints/LightNav-0` and `$ROOT/LightNav-0/.venv/bin/python`. |
| `InternNav` repo + `.venv` + checkpoints | 22 GB | `github.com/InternRobotics/InternNav` + HF | Expected at `$ROOT/InternNav/checkpoints/InternVLA-N1-DualVLN` + `depth_anything_v2_metric_hypersim_vits.pth` and `$ROOT/InternNav/.venv/bin/python`. |
| API credentials (`~/.config/robo-nav/env`) | 89 B | **Not uploaded** | Create locally (`chmod 600`) with `ROBO_NAV_VLM=gemini` and `GEMINI_API_KEY=...` (or `ANTHROPIC_API_KEY=...`). |

---

## 3. Setting Up a Fresh GPU Machine

```bash
export ROOT=~/robonav
mkdir -p "$ROOT/data"
cd "$ROOT"

# 1. Clone robo-nav
git clone https://github.com/yuen-liu/robo-nav.git
cd robo-nav

# 2. Restore sim_data/ and vlnce_tours/ from the shared Google Drive snapshot
tar -xzf /path/to/robonav_sim_data_<TAG>.tar.gz -C "$ROOT/robo-nav"
tar -xzf /path/to/robonav_vlnce_tours_<TAG>.tar.gz -C "$ROOT/data"

# 3. Verify checksums first if desired
sha256sum -c SHA256SUMS_<TAG>.txt

# 4. Install environments & datasets
#    - Habitat env (micromamba, python 3.7, habitat-sim 0.2.3) + datasets:
bash scripts/habitat/setup_habitat.sh env r2r rxr mp3d check
#    - LightNav-0 (.venv + checkpoint) via scripts/setup_cluster.sh
#    - InternNav (.venv + InternVLA-N1-DualVLN + depth_anything_v2_metric_hypersim_vits.pth)
#      placed under $ROOT/InternNav/

# 5. Configure API key (chmod 600, never commit)
mkdir -p ~/.config/robo-nav
cat > ~/.config/robo-nav/env <<'EOF'
ROBO_NAV_VLM=gemini
GEMINI_API_KEY=YOUR_KEY_HERE
EOF
chmod 600 ~/.config/robo-nav/env
```

---

## 4. Resuming, Monitoring, and Reporting

### Check status
```bash
cd ~/robonav/robo-nav
bash scripts/habitat/resume_all.sh --status
tmux ls
nvidia-smi
```

### Resume Lanes 1–5 (and Lane 6 lookalike)
```bash
# Lanes 1-5 (each checks if its port is busy and skips finished runs)
for i in 1 2 3 4 5; do
  tmux new-session -d -s "lane${i}" \
    "cd ~/robonav/robo-nav && bash scripts/habitat/resume_all.sh --_run-lane ${i} > sim_data/resume_logs/lane${i}_tmux_$(date +%Y%m%d_%H%M).log 2>&1"
done

# Lane 6 (MP3D lookalike, 60 episodes x 4 modes = 240 jobs, port 5565)
tmux new-session -d -s lane6_lookalike \
  "cd ~/robonav/robo-nav && ROBO_NAV_ENV_FILE=~/.config/robo-nav/env ROBO_NAV_GEMINI_MODEL=gemini-4-neon bash scripts/habitat/run_lookalike.sh evals/mp3d_lookalike/episodes.json sim_data/mp3d_lookalike/runs/lookalike60_neon --clients 8 --port 5565 -- --modes vlm_map vlm_map_photo landmark_vlm landmark_vlm_photo --arrive_prompt new --subtask_steps 500 > sim_data/resume_logs/lane6_lookalike_$(date +%Y%m%d_%H%M).log 2>&1"
```

### Generate reports
```bash
PY=~/robonav/LightNav-0/.venv/bin/python

# Standard VLN-CE / ObjectNav / GOAT report (supports offline budget rescoring)
$PY -m robo_nav.habitat.goal_report --runs sim_data/vlnce/runs/r2r_218_s500_neon
$PY -m robo_nav.habitat.goal_report --runs sim_data/vlnce/runs/rxr12_s500_neon --factors 1.5 2.0 3.0 4.0
$PY -m robo_nav.habitat.goal_report --runs sim_data/objectnav_mp3d/runs/mp3d_220_s500_neon

# Lookalike disambiguation report (paired & text-ambiguous breakdown)
$PY -m robo_nav.habitat.lookalike_report --runs sim_data/mp3d_lookalike/runs/lookalike60_neon
```

### Take a new backup snapshot (safe while runs are live)
```bash
# Lightweight results-only snapshot (~20 MB .tar.gz + MANIFEST + SHA256SUMS)
bash scripts/habitat/handoff_snapshot.sh

# Include vlnce_tours/ (~467 MB, only needed once)
bash scripts/habitat/handoff_snapshot.sh --include-tours
```

---

## 5. Key Operational Caveats

1. **Never run two `run_eval.sh` instances against the same `<out_dir>`** — they both write to `serve_main.log` and `client*_main.log` (and use one unique `--port` per lane).
2. **Always run with `--subtask_steps 500`** — tighter budgets (1.5x, 2x, 3x, 4x) are computed offline from the logged `track` via `goal_report.py --factors ...`.
3. **Navmesh cell height:** Use `--navmesh_cell_height 0.05` **only** for GOAT-Bench and HM3D ObjectNav v2; leave it **off** for MP3D ObjectNav, R2R-CE, and RxR-CE.
4. **Gemini timeout & output-token guards:** `robo_nav/claude.py` honors `ROBO_NAV_GEMINI_TIMEOUT_MS` (default `180000` ms) and `ROBO_NAV_GEMINI_MAX_OUTPUT_TOKENS` (default `32768`, since Gemini 4 counts thinking tokens against `max_output_tokens`).
5. **Single-GPU VRAM budget:** Only run **one** local VLA driver (`lightnav` or `internvla_n1`) at a time on a 40 GB A100 (Lane 1); Lanes 2–6 are pure API/VLM clients sharing lightweight Habitat env servers.
6. **Periodic host reboots:** On ephemeral/12-hour-reboot GPU hosts, re-run the `tmux` resume snippet above after each reboot; `resume_all.sh` automatically archives old logs into `logs_<timestamp>/` and skips finished jobs.
