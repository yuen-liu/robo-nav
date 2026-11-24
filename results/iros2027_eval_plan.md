# `robo-nav` → IROS 2027: Models, Benchmarks, and `myAGV` Real-Robot Plan

> **Timeline & Deadline**
> - **IROS 2027 submission deadline**: Reported as **March 1, 2027** (~14 weeks from late Nov 2026 — *verify on `2027.ieee-iros.org`*).
> - **Holiday scheduling note**: US Thanksgiving falls on **Thu Nov 26**, so a 3–5 day real-robot block should split across Mon–Wed and the following Mon–Tue if needed.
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
| **Done (Baseline)** | **`gemini-4-argon`** | `$2 / $10` *(thru Nov 30)* $\to$ `$4 / $20` | Reference planner & map annotator used for all shipped maps, full GOAT `val_unseen` (59.3% vs. 50.5% SR), and `rxr12_b2` (62.5% `vlm_map` vs. 50.0% `vlm`). | `ROBO_NAV_VLM=gemini ROBO_NAV_GEMINI_MODEL=gemini-4-argon` |
| **Core Triad / Robot** | **`gemini-4-neon`** | **`$3.00 / $15.00`** flat (`$0.15` cache) | Matches/edges out Carbon on agentic reasoning at **~2$\times$ output speed (~110 tok/s)** and leaner thinking tokens — top choice for **on-robot `myAGV`** latency and 25% cheaper than post-Nov-30 Argon/Carbon. | `ROBO_NAV_VLM=gemini ROBO_NAV_GEMINI_MODEL=gemini-4-neon` |
| **Core Subset Ceiling** | **`gemini-4-carbon`** | `$2 / $10` *(thru Nov 30)* $\to$ `$4 / $20` | Heavy Gemini 4 flagship (~10 pts higher reasoning index than Argon); run on core subsets **before Nov 30** while still half-price. | `ROBO_NAV_VLM=gemini ROBO_NAV_GEMINI_MODEL=gemini-4-carbon` |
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
  - `evals/rxr/maps/` already has **10 of the 11 MP3D `val_unseen` scenes**, carrying over directly to **R2R-CE** and **MP3D ObjectNav** (only 1 missing MP3D val scene — `pLe4wQe7qrG` — needs a tour + map).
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
| 1 | **GOAT-Bench (`hm3d/v1`) + Image Goals** | Lifelong multi-goal (object + desc + image) | Long | **Text `val_unseen` done** (Argon: 59.3% vs 50.5% SR); add 822 image goals | Add image-goal rendering + tour keyframe / VLM matching (`0.25 m` SR, `--navmesh_cell_height 0.05`, 36/36 HM3D maps ready). |
| 2 | **RxR-CE (`RxR_VLNCE_v0`)** | Fine-grained VLN (MP3D) | Med–Long | **`rxr12_b2` VLM modes done** (62.5% `vlm_map` vs 50.0% `vlm`); `zeroshot` + 500-step `landmark` running in `tmux` | 11/11 MP3D maps (`pLe4wQe7qrG` built); run full 3,669 `zeroshot` + 180–330 stratified VLM subset (`3.0 m`). |
| 3 | **R2R-CE (`R2R_VLNCE_v1-3`)** | VLN (MP3D) | Short–Med | **Running in `tmux`** (`evals/r2r/r2r_val_218.json` + full 1,839 `zeroshot`) | Supported in `goat_env.py --dataset r2r` (`3.0 m`); reuses all 11 MP3D maps (`evals/rxr/maps`). |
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
