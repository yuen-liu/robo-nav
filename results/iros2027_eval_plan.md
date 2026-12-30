# `robo-nav` → IROS 2027: Models, Benchmarks, and `myAGV` Real-Robot Plan

> **Timeline & Deadline** *(Last updated: **2026-12-30** — see also [`docs/sim_handoff.md`](../docs/sim_handoff.md) for the live resume/storage handoff guide)*
> - **IROS 2027 submission deadline**: Reported as **March 1, 2027** (~11.5 weeks from Dec 11, 2026 — *verify on `2027.ieee-iros.org`*).
> - **Verification rule**: Baseline numbers below come from the `LightNav-0` docs/README unless marked **`(verify)`** (from 2025–2026 search notes — confirm paper + public weights/code before relying on them).

---

## Core Thesis & Experimental Axes

**Central claim:** *A cheap text landmark map (`landmark_map.md`), built once from an uncalibrated walkthrough tour with no coordinates or room labels, substantially improves long-horizon visual navigation across both drivers and planners.*

To make that claim reviewer-proof, experiments separate two orthogonal axes plus map/exploration baselines and a matched physical-robot evaluation:
1. **Driver axis** (`zeroshot` vs. `landmark` across strong/medium/weak local policies).
2. **Planner / VLM axis** (`vlm` vs. `vlm_map` and `landmark` / `landmark_vlm` across frontier, embodied, Flash-tier, and open-weight VLMs — starting with **Argon vs. Carbon vs. Claude Opus 5.5**).
3. **Benchmark depth over shallow sprawl** (~6 datasets / ~10 settings emphasizing long-horizon navigation while reusing existing HM3D and MP3D landmark maps).
4. **Zero-code-change real-robot transfer** (`robo_nav/real/myagv_env.py` implementing the 6 ZeroMQ commands of `goat_env.py`).

---

## Part 1 — Models & Baselines to Test

### A. Local Driver Policies (swap in for `LightNav-0` in `zeroshot` and `landmark`)

**Goal:** Plot **map gain ($\text{SR}_{\text{landmark}} - \text{SR}_{\text{zeroshot}}$) vs. standalone driver strength**. Pick **2 additional open drivers** — one strong (`DualVLN` / `InternVLA-N1`) and one weaker (`StreamVLN`) — alongside `LightNav-0` for a 3-point curve.

| Priority | Driver Policy | Why Test It | Reference SR | Integration Effort |
| :--- | :--- | :--- | :--- | :--- |
| **Current** | **LightNav-0** (`Qwen3-VL` + RVQ trajectory vocab) | Already integrated in-process via `vllm_local` (`robo_nav/habitat/goat_nav.py`). | RxR 73.6 | Done |
| **Pick #1 (Strong)** | **DualVLN / InternVLA-N1** (`InternNav`) | Strong, open weights + Habitat eval code; has its own built-in planner, testing whether our text landmark map still adds value on top. | R2R 64.3 / RxR 61.4 | Medium |
| **Pick #2 (Weak)** | **StreamVLN** | Open weights and weaker standalone driver; tests whether the landmark map helps weaker drivers *more*. | RxR 52.9 | Medium |
| Backup | **Qwen-RobotNav-8B** `(verify weights)` | Closest architecture to LightNav-0 (Qwen3-VL based). | RxR 73.4 `(verify)` | Low (if released) |
| Backup | **Uni-NaVid** | Unified VLN / ObjectNav / tracking model; weak on deployment-style tasks. | INSIGHT 24.3 | Medium |
| Optional | **NaVILA / NaVid** | Older, widely cited video-LLM VLN baselines. | — | Optional |

---

### B. Planner / VLM Reasoning Layer (`robo_nav/claude.py`)

**Goal:** Plot **map gain ($\text{SR}_{\text{vlm\_map}} - \text{SR}_{\text{vlm}}$, and $\text{SR}_{\text{landmark}}$) vs. planner strength / cost / latency**.
- **Cross-benchmark frontier triad (all 14 benchmarks, 180–330 stratified subsets):** **`gemini-4-argon`** (reference baseline) + **`gemini-4-neon`** *(or `gemini-4-carbon`)* + **`claude-opus-5-5`**.
- **5-point capability/cost curve (on `far_goals_10m` + `rxr_far_12m` + `r2r_val_218`):** **`Qwen3-VL-8B`** ($0 local) $\to$ **`gemini-4-hydrogen` / `gemini-3.8-flash`** (cheap tier) $\to$ **`gemini-4-argon`** $\to$ **`gemini-4-neon`** (fast frontier) $\to$ **`gemini-4-carbon` + `claude-opus-5-5`** (heavy frontier).

| Status | Planner / VLM | Rate Card (In / Out per 1M) | Why Test It | How to Run (`robo_nav/claude.py`) |
| :--- | :--- | :--- | :--- | :--- |
| **Done (Baseline)** | **`gemini-4-argon`** | `$4.00 / $20.00` *(intro `$2 / $10` ended Nov 30)* | Reference planner & map annotator used for all shipped maps, full GOAT `val_unseen` (59.3% vs. 50.5% SR), `rxr12_b2` (62.5% `vlm_map` vs. 50.0% `vlm`), and partial `r2r_218_s500`. | `ROBO_NAV_VLM=gemini ROBO_NAV_GEMINI_MODEL=gemini-4-argon` |
| **Core Triad / Robot** | **`gemini-4-neon`** | **`$3.00 / $15.00`** flat (`$0.15` cache) | Matches/edges out Carbon on agentic reasoning at **~2$\times$ output speed (~110 tok/s)** and leaner thinking tokens — top choice for **on-robot `myAGV`** latency and 25% cheaper than post-Nov-30 Argon/Carbon. | `ROBO_NAV_VLM=gemini ROBO_NAV_GEMINI_MODEL=gemini-4-neon` |
| **Core Subset Ceiling** | **`gemini-4-carbon`** | `$4.00 / $20.00` *(intro `$2 / $10` ended Nov 30)* | Heavy Gemini 4 flagship (~10 pts higher reasoning index than Argon); intro promo ended Nov 30. | `ROBO_NAV_VLM=gemini ROBO_NAV_GEMINI_MODEL=gemini-4-carbon` |
| **Core Triad** | **Claude Opus 5.5** (`claude-opus-5-5`) | `$4.00 / $20.00` (`$0.20` cache) | Second frontier model family; already verified on 48-ep MuJoCo `batch1` (`landmark` 8/12 vs. `zeroshot` 2/12). | `ROBO_NAV_VLM=claude` (`ANTHROPIC_API_KEY`) |
| **Cheap / Fast Tier** *(pick one)* | **`gemini-4-hydrogen`** *or* **`gemini-3.8-flash`** | Hydrogen: `$1.50 / $7.50`<br>3.8-Flash: `$0.75 / $3.75` *(thru Dec 31)* | Tests whether cheaper/faster models gain *more* from `landmark_map.md` (+ map-annotator ablation). `gemini-4-hydrogen` is much stronger on agentic benchmarks; `gemini-3.8-flash` is lowest cost and matches MuJoCo pilots. | `ROBO_NAV_VLM=gemini ROBO_NAV_GEMINI_MODEL=gemini-4-hydrogen` *(or `gemini-3.8-flash`)* |
| **Reproducibility** | **Qwen3-VL-8B / 32B-Instruct** (local vLLM) | **`$0.00`** (local GPU) | Open-weight planner for full reproducibility with zero API spend. | `ROBO_NAV_VLM=qwen ROBO_NAV_QWEN_MODEL=Qwen/Qwen3-VL-8B-Instruct` |

---

### C. External Baselines & Map Ablations Reviewers Will Expect

1. **No-prior-map exploration baseline — `VLFM`**:
   - Training-free frontier exploration + VLM value map (standard modular ObjectNav / OVON baseline; directly answers *"what if you just explore online without a walkthrough tour?"*).
2. **Official GOAT-Bench baselines (`SenseAct-NN`, `Modular GOAT`)**:
   - Cite published numbers directly once **image-goal subtasks** are enabled in `goat_env.py` / `goat_nav.py` (currently skipped, making text-only numbers non-comparable to official GOAT tables).
3. **Alternative 3D memory / scene-graph map representation**:
   - Compare our lightweight text `landmark_map.md` against a metric/3D scene-graph memory baseline (**`ConceptGraphs`**, **`HOV-SG`**, or **`3D-Mem`** `(verify code/habitat setup)`) on a shared HM3D subset to show competitive success per build cost / storage / sensor requirement (RGB-only uncalibrated video vs. posed RGB-D).
4. **Map-annotator ablation (`build_maps.sh`)**:
   - Rebuild `landmark_map.md` on a subset of scenes using a cheaper/open annotator (Flash or `Qwen3-VL`) vs. `gemini-4-argon` / `gemini-4-carbon` / `claude-opus-5-5`, holding the navigation planner fixed.

---

## Part 2 — Benchmarks & Datasets

### Strategy: Depth Over 10+ Shallow Benchmarks
- `LightNav-0`'s "10 benchmarks" count splits across VLN-CE, ObjectNav, OVON, and EVT. For an IROS method paper on **maps + long-horizon navigation**, reviewers reward **complete, rigorous coverage on ~6 benchmarks (~10 settings)** plus a **real-robot evaluation**.
- **Map reuse advantage**:
  - `evals/goat/maps/` already has **36 HM3D v0.2 val scenes** (`4ok3usBNeis`, ..., `zt1RVoi7PcG`), which carry over to **HM3D-OVON** (`val_seen`, `val_seen_synonyms`, `val_unseen`) and **HM3D ObjectNav v2** *(verify exact scene ID overlap on load)*.
  - `evals/rxr/maps/` has **all 11/11 MP3D `val_unseen` scenes** (including `pLe4wQe7qrG` + `floors.json` for all 11, built Nov 24), carrying over directly to **R2R-CE** and **MP3D ObjectNav**.
  - `LightNav-0/habitat_server/configs/` already ships tested configs for `vlnce_r2r.yaml`, `vlnce_rxr.yaml`, `objectnav_hm3d_v1.yaml`, `objectnav_hm3d_v2.yaml`, `objectnav_mp3d.yaml`, and `objectnav_ovon.yaml`.

### Recommended Execution Order
1. **Carbon + Claude 5.5 + Argon comparison** on existing fixed sets (`evals/goat/far_goals_10m.json`, `evals/rxr/rxr_far_12m.json`).
2. **GOAT-Bench + image goals** (unlocks official lifelong multi-modal comparison).
3. **RxR-CE full `val_unseen`** (or fixed 500-ep subsample) + **R2R-CE `val_unseen`**.
4. **HM3D-OVON** (`val_seen`, `val_seen_synonyms`, `val_unseen` — e.g., fixed 500-ep subsample per split).
5. **IR2R-CE** (or **LHPR-VLN**) for persistent-scene multi-instruction VLN.
6. **Planner-strength & driver-strength sweeps** (`DualVLN`, `StreamVLN`, Flash, Qwen3-VL).

> **Step-budget & Navmesh rules:**
> - **Always run at `--subtask_steps 500` (never truncate at `--budget_factor 2.0` at runtime):** `goat_env.py` logs per-step `[dtg, path_m]` in `track`, so `goal_report.py --factors 1.5 2.0 3.0 4.0` computes tighter budgets offline without prematurely cutting off `landmark` episodes mid-route. Pass `--floors --verify_arrival 2 --arrive_prompt new` on `0.25 m` / `0.10 m` object/instance tasks (+13.7 pt SR in GOAT pilot).
> - **Episode budget:** Run `zeroshot` drivers ($0 API) on **full official splits**; run API-backed modes (`landmark`, `vlm_map`) on **180–330 deterministic scene-stratified episodes per benchmark** first, expanding to full splits where extra compute/quota permits.
> - **Use `--navmesh_cell_height 0.05`** for **GOAT-Bench** and **HM3D ObjectNav v2** (fixes 0.05–0.15 m vertical floor offset).
> - **Leave it OFF** for **HM3D ObjectNav v1**, **MP3D ObjectNav**, **R2R-CE**, **RxR-CE**, **IR2R-CE**, **REVERIE-CE / SOON-CE**, and **HM3D-OVON** (`0.25 m` SR).

### Full 14-Benchmark Matrix

| # | Benchmark | Task | Horizon | Status / Subset Target | Repo / Map Status & Notes |
| :-: | :--- | :--- | :--- | :--- | :--- |
| 1 | **GOAT-Bench (`hm3d/v1`) + Image Goals** | Lifelong multi-goal (object + desc + image) | Long | **Text `val_unseen` done** (`landmark` 59.3% / 0.349 SPL vs `zeroshot` 50.5% / 0.216 SPL); `far10_b2` partial (435/480 + 12 HTTP 503 errs); 822 image goals pending | Add image-goal rendering + tour keyframe / VLM matching (`0.25 m` SR, `--navmesh_cell_height 0.05`, 36/36 HM3D maps ready). **`scene_datasets/hm3d` missing on `bridgetliugpu`** (needs `MATTERPORT_TOKEN_ID` / `MATTERPORT_TOKEN_SECRET`). |
| 2 | **RxR-CE (`RxR_VLNCE_v0`)** | Fine-grained VLN (MP3D) | Med–Long | **`rxr12_b2` done (600/600, Nov 24)**; `rxr12_s500` empty (0/120; `zeroshot` already @ 500 steps in `rxr12_b2`); full 3,669 `zeroshot` not started | 11/11 MP3D maps + `floors.json` ready (`3.0 m`). `rxr12_b2`: `vlm_map` 62.5%, `vlm` 50.0%, `landmark_vlm` 43.3%, `landmark` 30.0% (2× budget); `zeroshot` 65.0% @ 500 steps (*49.2% @ 2×*). API 500-step rerun blocked on `GEMINI_API_KEY`. |
| 3 | **R2R-CE (`R2R_VLNCE_v1-3`)** | VLN (MP3D) | Short–Med | **`r2r_218_s500` `zeroshot` done** (218/218: **62.8% / 0.575 SPL**); API modes partial (`landmark` 172/218; `vlm` 139/218; `vlm_map` 139/218 + 1 err); **`r2r_full_zeroshot` (1,839) running Dec 11** | Supported in `goat_env.py --dataset r2r` (`3.0 m`); reuses all 11 MP3D maps (`evals/rxr/maps`). Nov 24–25 run interrupted at `2026-11-25 04:15` host shutdown; `zeroshot` finished Dec 11; remaining API modes blocked on `GEMINI_API_KEY` (~$76 est. @ `$4/$20`). |
| 4 | **HM3D-OVON** (`seen` / `synonyms` / `unseen`) | Open-vocab ObjectNav | Short–Med | **180 eps / split** (540 total) + full `zeroshot` | `objectnav_ovon.yaml` (`0.25 m` SR); add raw-sim `load_objectnav()` in `goat_env.py`; reuses 36 HM3D maps. |
| 5 | **IR2R-CE** (Iterative VLN) | Sequential VLN tours in persistent scene | Long | **110–200 tours** (MP3D) | Multi-instruction `tasks` list in `goat_env.py`; reuses 11 MP3D maps. |
| 6 | **LHPR-VLN / LH-VLN** *(CVPR 2025)* | Multi-stage long-horizon VLN (~150 steps) | Long | **180 fixed episodes** | Separate `NavGen` platform behind `goat_env` 6-command ZMQ wrapper + new tour maps. |
| 7 | **HM3D ObjectNav v2** | ObjectNav (HM3D v0.2) | Short–Med | **216 stratified eps** + full 1,000 `zeroshot` | `0.1 m` SR, requires `--navmesh_cell_height 0.05` + `--arrive_prompt new --final_approach 3`; reuses 36 HM3D maps. |
| 8 | **MP3D ObjectNav v1** | ObjectNav (MP3D, 21 cats) | Short–Med | **220 stratified eps** + full 2,195 `zeroshot` | `0.1 m` SR (no navmesh rebake); reuses 11 MP3D maps + `load_objectnav()`. |
| 9 | **INSIGHT-Bench** | Deployment-style VLN (in/outdoor) | Mixed | **180 eps across 36 stratified scenes** | 1,097 eps across 210 scenes, 120° camera; wrap `Light-INSIGHT-Bench` over ZMQ + build 36 scene maps. |
| 10 | **InstanceImageNav (HM3D)** | Image-goal instance nav | Short–Med | **180 stratified eps** + full 1,000 `zeroshot` | Reuses 36 HM3D maps + GOAT image-goal pipeline (#1) + `load_objectnav()` (#4). |
| 11 | **VLN-PE** *(ICCV 2025)* `(verify)` | VLN with physical robot embodiments | Medium | **180 eps** (across embodiments) | Verify public release; wrap embodiment locomotion policy behind ZMQ `step`. |
| 12 | **MultiON (2.0 / HM3D)** | Sequential multi-object | Long | **180 3-goal episodes** | Sequential multi-subtask loader in `goat_env.py`; reuses 36 HM3D maps. |
| 13 | **A-EQA / OpenEQA** | Active embodied question answering | Long | **~184 HM3D episodes** | Navigate until STOP + shared frozen post-rollout VLM QA scorer (OpenEQA LLM-Match); reuses HM3D maps. |
| 14 | **REVERIE-CE / SOON-CE** | Continuous remote object grounding (MP3D) | Medium | **220 stratified eps** + full `zeroshot` | Adopted **continuous MP3D navmesh ports** (`--dataset reverie|soon`, `3.0 m` SR/SPL + VLM bbox RGS) instead of discrete graphs; reuses 11 MP3D maps. |

*(Unverified search hits — do not adopt without checking paper/code: `VLNVerse`, `EmbodiedBench / EB-Navigation`, `NaviTrace`, `CoNavBench`.)*

### Current Run Snapshot (`2026-12-30 ~00:48 UTC`)

*(Full live lane commands, setup, and storage details are in [`docs/sim_handoff.md`](../docs/sim_handoff.md).)*

| Run Directory | Status | Mode | Done / Target | SR | SPL | Cost | Notes |
| :--- | :--- | :--- | :---: | :---: | :---: | ---: | :--- |
| `sim_data/vlnce/runs/r2r_full_zeroshot` | **Done** (Dec 22) | `zeroshot` | **1,839 / 1,839** | **66.3%** | **0.620** | $0.00 | Full `val_unseen`, 500 steps (LightNav-0) |
| `sim_data/vlnce/runs/r2r_218_s500_internvla` | **Done** (Dec 29) | `landmark` / `zeroshot` | **218 / 218** each | **64.7%** / 59.6% | 0.372 / 0.528 | $84.77 | InternVLA-N1-DualVLN + `gemini-4-neon`, 500 steps |
| `sim_data/vlnce/runs/r2r_218_s500_hydrogen` | **Done** (Dec 29) | `vlm` / `vlm_map` / `landmark_vlm` | **218 / 218** each | 68.8% / 67.9% / 67.9% | 0.609 / 0.601 / 0.496 | $259.07 | `gemini-4-hydrogen`, 500 steps |
| `sim_data/vlnce/runs/rxr12_s500_neon` | **Done** (Dec 29) | `vlm` / `vlm_map` / `landmark_vlm` | **120 / 120** each | 84.2% / 80.0% / 78.3% | 0.690 / 0.681 / 0.600 | $344.71 | `gemini-4-neon`, 500 steps |
| `sim_data/vlnce/runs/r2r_218_s500_neon` | **Running** (L2) | `vlm` / `vlm_map` / `landmark_vlm` | 76 / 76 / 71 of 218 | 81.6% / 81.6% / 73.2% | 0.705 / 0.687 / 0.552 | $161.61 | 223/654 done (0 err) |
| `sim_data/vlnce/runs/rxr12_s500_hydrogen` | **Running** (L3) | `vlm_map` / `landmark_vlm` / `vlm` | 79 / 80 / 82 of 120 | 77.2% / 73.8% / 67.1% | 0.612 / 0.507 / 0.543 | $158.24 | 241/360 done (+11 err, auto-retried on resume) |
| `sim_data/objectnav_mp3d/runs/mp3d_220_s500_neon` | **Running** (L4) | `landmark_vlm` / `vlm_map` / `vlm_map_photo` / `vlm` | 125 / 129 / 129 / 129 of 220 | 51.2% / 47.7% / 43.1% / 35.4% | 0.326 / 0.332 / 0.301 / 0.241 | $490.02 | 511/880 done (+1 err) |
| `sim_data/vlnce/runs/r2r_218_s500_nofloors` | **Running** (L5) | `vlm_map` / `vlm` / `landmark_vlm` | 67 / 66 / 64 of 218 | 86.6% / 86.4% / 78.1% | 0.679 / 0.684 / 0.561 | $160.43 | `gemini-4-argon` (`--floors` off); 197/654 done (+2 err) |
| `sim_data/vlnce/runs/r2r_218_s500_lightnav_argon` | **Running** (L1) | `landmark` | 7 / 218 (+1 err) | — | — | $5.33 | LightNav-0 + `gemini-4-argon`; slow single-client GPU run |
| `sim_data/mp3d_lookalike/runs/lookalike60_neon` | **Running** (L6) | `vlm_map` / `vlm_map_photo` / `landmark_vlm` / `landmark_vlm_photo` | 18 / 18 / 17 / 18 of 60 | 66.7% / 72.2% / 70.6% / 77.8% | 0.553 / 0.587 / 0.542 / 0.571 | $38.12 | 71/240 done; paired `landmark_vlm_photo` 82.4% vs 70.6% (`n=17`) |
| `sim_data/vlnce/runs/r2r_218_s500` | **Partial** (`zeroshot` done Dec 11) | `vlm_map` | 139 / 218 (+1 err) | 77.7% | 0.638 | $39.41 | 500 steps, `--floors`; `ep1078` hit `max_output_tokens`; 79 left |
| | | `vlm` | 139 / 218 | 72.7% | 0.622 | $19.54 | Stalled in `Z6MFQCViBuw` (`ep 1237`); 79 left |
| | | `landmark` | 172 / 218 | 68.6% | 0.465 | $17.32 | Cut off mid-`ep 1431` (`pLe4wQe7qrG`) at Nov 25 04:15 shutdown; 46 left |
| | | `zeroshot` | **218 / 218** | **62.8%** | **0.575** | $0.00 | Done Dec 11 (11/11 scenes; 60.2% / 0.592 @ 2×, `n=206` finite-geo) |
| `sim_data/vlnce/runs/rxr12_b2` | **Done** (Nov 24) | `zeroshot` | 120 / 120 | 65.0% *(49.2% @2×)* | 0.572 *(0.476 @2×)* | $0.00 | Ran @ 500 steps (rescored @ 2× via `goal_report.py`) |
| | | `vlm_map` | 120 / 120 | 62.5% | 0.533 | $44.57 | 2× budget (97–284 steps; 60/120 `step_limit`) |
| | | `vlm` | 120 / 120 | 50.0% | 0.434 | $19.67 | 2× budget (53/120 `step_limit`) |
| | | `landmark_vlm` | 120 / 120 | 43.3% | 0.372 | $26.77 | 2× budget (70/120 `step_limit`) |
| | | `landmark` | 120 / 120 | 30.0% | 0.298 | $8.32 | 2× budget (108/120 `step_limit`) |
| `sim_data/vlnce/runs/rxr12_s500` | **Empty** | — | 0 / 120 | — | — | — | `zeroshot` already done @ 500 steps in `rxr12_b2`; API modes blocked |
| `sim_data/goat/runs/val_unseen` | **Done** (Oct 29) | `landmark` | 360 / 360 eps | 59.3% | 0.349 | $166.98 | 1,847 text subtasks (822 image skipped); 19.0% full-ep SR (`n=358`) |
| | | `zeroshot` | 360 / 360 eps | 50.5% | 0.216 | $0.00 | 1,847 text subtasks; 10.6% full-ep SR (`n=358`) |
| `sim_data/goat/runs/far10_b2` | **Partial** (Nov 21) | `vlm_map` / `landmark_vlm` / `vlm` / `landmark` | 107 / 103 / 106 / 119 of 120 | 9.3% / 5.8% / 2.8% / 0.0% | 0.078 / 0.051 / 0.025 / 0.000 | $62.18 | ≥10 m goals, 2× budget, no `zeroshot`; 12 HTTP 503 errors total |

- **`r2r_218_s500` paired overlap:** Across all 4 modes (`n=138`): `vlm_map` **77.5%** (0.635), `landmark` **73.9%** (0.500), `vlm` **73.2%** (0.626), `zeroshot` **63.0%** (0.573). Paired `landmark` vs. `zeroshot` (`n=172`): **68.6%** (0.465) vs. **62.2%** (0.568).
- **Earlier pilots & MuJoCo (`val_2`) runs in `sim_data/`:**
  - **7 GOAT pilots** (Oct 24–Nov 9): `pilot` (`landmark` 83.3% vs `zeroshot` 61.1%), `pilot_vlm` (`vlm` 74.2% vs `vlm_map` 71.2%), `pilot_vlm_budget20` (62.1% vs 62.1%), `pilot_noise` (`vlm` 69.7% vs `landmark_vlm` 66.7%), `pilot_landmark_vlm` (53.0%) $\to$ `_fixed` (66.7%) $\to$ `_full` (62.1%).
  - **MuJoCo `val_2` landmark nav** (8 unique runs, Oct 9–17): `batch1` (`= claude_batch1`: `landmark` 8/12, `landmark_nounstick` 7/12, `zeroshot` 2/12, `zeroshot_retry` 0/12), `gemini_batch1` (3/12, 3/12, 0/12, 0/12), `claude_plan_gemini_map` (7/12), `gemini_plan_claude_map` (0/7, 6 errors), plus 4 small 4-ep/mode pilots.
  - **MuJoCo `val_2` localization** (`sim_data/loc/val2/results.json`, 15 methods × 100 queries): `vlm_images_look` 100% room (room-only); `salad_lg_look` 97% room, 0.50 m median, 80% `<1 m`, 0.53° median yaw.
- **Known issues / blockers (Dec 11):**
  - **No API keys present locally** (`GEMINI_API_KEY` / `ANTHROPIC_API_KEY` unset; `~/.secrets/` empty). Also add an HTTP timeout in `robo_nav/claude.py` (`genai.Client`) before resuming `--clients 6` VLM runs — a single hung Gemini request in `client1` blocked the `serve_shared` scene barrier in `goat_env.py` for the full 3-hour `env_timeout_s` on Nov 25.
  - **Avoid concurrent `run_eval.sh` invocations sharing the same `<out_dir>`** (both write to `serve_main.log` and `client0_main.log`; Nov 25 logs archived to `sim_data/vlnce/runs/r2r_218_s500/logs_20261125/`). Fixed the line-54 selection-count arithmetic error in `scripts/habitat/run_eval.sh`.
  - **Local datasets on `bridgetliugpu`:** `goat_bench`, `R2R_VLNCE_v1-3_preprocessed`, `RxR_VLNCE_v0`, and `scene_datasets/mp3d` are present; `scene_datasets/hm3d` is missing (needs `MATTERPORT_TOKEN_ID` / `MATTERPORT_TOKEN_SECRET`). Benchmarks #4–#14 have neither datasets downloaded nor loaders in `goat_env.py`.

---

## Part 3 — `myAGV` Physical Robot Experiments (3–5 Days)

### 1. Hardware Stack & Verified Architecture (`myAGV` + Jetson AGX Thor — Commit `00feaed`)

| Component | Live Rig Spec (`robo_nav/real/myagv_env.py` — **Done & Verified**) | Setup / Protocol Note |
| :--- | :--- | :--- |
| **Compute** | **NVIDIA Jetson AGX Thor** + `myAGV` Pi (UDP `10.42.0.1:5802` at 20 Hz, 0.3 s watchdog) | Thor runs `fastlivo` container + `myagv_env.py` (and can host `LightNav-0` locally or over LAN); speed caps `0.15 m/s`, `28.6 deg/s` (`0.50 rad/s`). |
| **Camera** | **Hikrobot MV-CA013-21UC** (`1280×1024` center-cropped 16:9 $\to$ `480×270`, **`52.5°` HFOV**) | Narrower than Habitat's `120°` HFOV (`8 × 45°` `look_around` still covers full `360°` with `7.5°` overlap, but pass `--camera_hfov 53` / update `goat_nav.py` prompt from `"120 degrees"` so the VLM knows peripheral doorways require turning, or swap a wide lens if LightNav-0 OOD narrows turns). |
| **3D LiDAR / Pose** | **Livox Mid-360 + FAST-LIVO2** *(plus `--no_lidar` RGB-only dead-reckon fallback)* | **Scoring & `<bump>` safety stop only** (`grid` / `mark` subcommands for geodesic SPL + bumper e-stop) — **never** passed to the agent. |
| **Server & Tests** | `robo_nav/real/myagv_env.py` + `scripts/real/myagv_env.sh` + `tests/test_myagv_env.py` (15 tests) | **Already verified on rig:** live camera $\to$ ZMQ $\to$ `goat_nav` round-trip, `LightNav-0` `zeroshot` driving base (320/320 UDP packets, 0% loss), and `gemini-4-argon` `vlm` dry run. |

### 2. Zero-Change Controller Architecture: `robo_nav/real/myagv_env.py`

`robo_nav/habitat/goat_nav.py` only interacts with `goat_env.py` through 6 ZeroMQ REQ/REP commands. Implementing those exact 6 commands on the robot/workstation lets `zeroshot`, `landmark`, `vlm`, `vlm_map`, and `landmark_vlm` run **unchanged**:

| ZMQ Command | Habitat (`goat_env.py`) | Real Robot (`robo_nav/real/myagv_env.py`) |
| :--- | :--- | :--- |
| `reset` | Load scene & episode | Load real goal manifest (goal text + 2D goal view points on LiDAR map). |
| `teleport` | Set sim agent state | Prompt operator to place robot on taped start mark & confirm (`AMCL` verifies pose within tolerance). |
| `step` | Integrate velocity (`dt = 1 s`) | Map normalized `[-1, 1]` linear/angular velocity to `cmd_vel` (`[0, 0.25] m/s`, `[-30, 30] deg/s`), hold `1.0 s`, return `480×270` RGB + `collided` (LiDAR `< 0.15 m` or bumper) + `stopped`. |
| `begin` | Shortest-path geodesic from start | Compute 2D A* geodesic distance on LiDAR occupancy grid from current `AMCL` pose to goal region; initialize trajectory log. |
| `score` | Geodesic distance, SR, SPL, `track` | Compute A* distance from final `AMCL` pose to goal + tape-measure check at `1.0 m`, compute AMCL-path SPL, return per-step `track`. |
| `pose` | Sim GT `[x, y, z]` + `heading` | Return `AMCL` pose (used only for scoring and optional floor tags). |

### 3. Pre-Registered Trial Design (Freeze Before Day 3)
- **Testbed**: 1 apartment, lab, or office floor with $\ge 4$ rooms/zones, doorways, a connecting hallway, and $\ge 1$–2 mirrors/ambiguous instances.
- **TM2 Status (`evals/real/tm2/`, Nov 25):** Main chest-height map (`maps/tm2/landmark_map.md`, 39 landmarks, `gemini-4-argon`), knee-height ablation map (`maps_knee/tm2/landmark_map.md`), `trials.json` (27 episodes across 4 chains), and `trial_sheet.csv` (16 planned chain runs / 108 subtask rows) are frozen. **0/108 trial rows recorded locally** on `bridgetliugpu` (only synthetic unit-test output in `sim_data/real/_test/`).
- **Map**: Teleop one walkthrough `.mp4` on Day 2 $\rightarrow$ run `python -m robo_nav.landmark.annotate` once $\rightarrow$ **freeze `landmark_map.md`** before any trials.
- **18 Taped Start $\rightarrow$ Goal Pairs** (mix of object goals e.g. *"Find the fridge"* and instance descriptions e.g. *"the mirror next to the coat rack"*):
  - **6 Short** ($< 3\text{ m}$, goal initially visible)
  - **6 Medium** ($3\text{–}8\text{ m}$, crossing 1 doorway)
  - **6 Long** ($> 8\text{ m}$, spanning multiple rooms)
- **Modes**: `zeroshot` (LightNav-0), `landmark` (planner + map + LightNav-0), `vlm_map` (planner + map direct driving); add `vlm` if time permits. Randomized mode order within each start pose.
- **Sample Size & Budget**:
  - **Main block**: $18 \times 3 = 54$ trials (~4 min/trial $\approx 4\text{ h}$ robot time); repeat on Day 4/5 for **108 paired trials** (or add 2–3 lifelong 5-goal tours without resets).
  - **Step budget**: $\max(120\text{ s}, 4 \times t_{\text{shortest}})$; log per-step `track` so tighter budgets ($1.5\times, 2\times$) can be rescored offline with `goal_report.py`.
- **Metrics**:
  - **Primary**: Success at **1.0 m** with goal in final camera frame (also report **0.5 m** and **1.5 m**).
  - **Secondary**: SPL (from AMCL path), final distance to goal, robot time, collisions / e-stops / human interventions, planner calls, API cost.

### 4. 5-Day Execution Schedule & Prep Checklist

| Day | Focus | Exit Criterion ("Done When") |
| :--- | :--- | :--- |
| **Day 1 — Bring-up** *(Mon)* | Mount 120° camera at 0.5–0.6 m & calibrate; WiFi link to GPU host; teleop; LiDAR map (`gmapping`/Cartographer, mask mirrors) + `AMCL`; `< 0.15 m` LiDAR safety stop + keyboard e-stop. | Teleop smooth at 0.25 m/s; frames arrive at $\ge 2\text{ Hz}$ with $< 300\text{ ms}$ RTT; `AMCL` pose stable across rooms. |
| **Day 2 — Server & Map** *(Tue)* | Implement `robo_nav/real/myagv_env.py`; smoke test `--modes vlm` & `zeroshot`; record walkthrough video, generate & **freeze** `landmark_map.md`; tape & measure all 18 starts/goals. | 1 `vlm` trial and 1 `zeroshot` trial run end-to-end through `goat_nav.py` and write scored JSONs. |
| **Day 3 — Main Block** *(Wed)* | Run 54 randomized trials ($18 \times 3$ modes), charging battery mid-day. | All 54 result JSONs + rosbags + overhead/onboard videos saved. |
| **Day 4 — Rep 2 / Tours** *(Next Mon)* | Second 54-trial repetition (for 108 total) and/or 2–3 lifelong 5-goal tours + `vlm` baseline. | Paired data complete across all 18 start-goal pairs. |
| **Day 5 — Buffer & Extras** *(Next Tue)* | API-outage reruns; optional 30-query real relocalization benchmark (`robo_nav/loc`) or moved-furniture robustness check. | All real-robot data frozen; `goal_report.py` summary tables generated. |

**Pre-Day-1 Hardware & ROS Checklist:**
- [ ] 120° USB camera (or Orbbec) + 0.5–0.6 m rigid mast/tripod mount + zip ties
- [ ] Spare battery / fast charger, floor gaffer tape, tape measure, printed 54-trial log sheet
- [ ] Dedicated local WiFi router/AP + teleop/e-stop laptop
- [ ] Confirm on unit: controller board (Pi 4B vs. Jetson Nano), ROS distro (`Noetic` vs. ROS 2), `/cmd_vel`, `/odom`, and `/scan` topic names/rates
