# TM2 real-robot eval (myAGV + Thor)

Design: chains of goals from the TM2 lab out to the game room and back. Each subtask is its own episode whose
`start` is the previous goal's tape mark, so `myagv_env` asks the operator to place the robot there before every
subtask and all modes get identical starts.

| File | What |
|---|---|
| `trials.json` | 27 episodes (one subtask each) + `chains` index. `route_m` = walkable start-to-goal distance; sets the step budget when there is no grid (`--no_lidar`). `route_m_status`: `est` until tape-measured |
| `marks.json` | Start/goal marks. Positions are 1-D route coordinates (corridor entrance = 0); with `--no_lidar` the taped mark on the floor is what counts |
| `trial_sheet.csv` | All 108 rows (16 runs x their subtasks) in run order; fill in `laser_m`, `goal_in_view`, success columns by hand |
| `maps/tm2/landmark_map.md` | Frozen main map: chest-height phone tour PXL_20261125_014438012.mp4 (gemini-4-argon, 39 landmarks) |
| `maps_knee/tm2/landmark_map.md` | Frozen ablation map: knee-height tour PXL_20261125_015051439.mp4 |

Chains start and end at R1 (ALOHA 3, concrete); the four TM2-carpet subtasks were dropped before any counted run.
Chains -> episode indices: O1 `0-6`, I1 `7-12`, O2 `13-19`, I2 `20-26`.

```bash
# env server (Thor host)
scripts/real/myagv_env.sh serve --no_lidar --camera_height <H> \
    --manifest /robo-nav/evals/real/tm2/trials.json --out /robo-nav/sim_data/real/tm2/runs/<date>

# one run = one chain x one mode (LightNav-0 venv)
python -m robo_nav.habitat.goat_nav --model_path checkpoints/LightNav-0 --backend hf \
    --env tcp://127.0.0.1:5560 --maps evals/real/tm2/maps \
    --episodes 0 1 2 3 4 5 6 --modes zeroshot \
    --budget_factor 3.0 --min_subtask_steps 60 --max_subtask_steps 540 \
    --out sim_data/real/tm2/runs/O1_zeroshot
```

Regenerate after updating distances: `python3 evals/real/tm2/make_tm2_manifest.py evals/real/tm2`.
