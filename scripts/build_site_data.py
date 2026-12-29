#!/usr/bin/env python3
"""
Generate assets/js/site-data.js, assets/js/goat-goals.js, and optimized
real-robot final-frame thumbnails from the robo-nav sim_data/ directory
and real-robot 52-run archive.

Re-run anytime after new simulation or physical runs complete:
  python3 scripts/build_site_data.py \
      --robonav ~/Desktop/robo-nav \
      --real-dir /path/to/tm4_real
"""
import argparse
import csv
import json
import math
import os
import re
import shutil
from collections import Counter, defaultdict
from datetime import datetime, timezone
from glob import glob

MAX_LIN = 0.25


def exact_binom_two_sided(k, n):
    if n == 0:
        return 1.0
    m = min(k, n - k)
    p = 0.0
    for i in range(m + 1):
        p += math.comb(n, i) * (0.5 ** n)
    return min(1.0, 2.0 * p)


def exact_binom_one_sided(k, n):
    if n == 0:
        return 1.0
    p = 0.0
    for i in range(k, n + 1):
        p += math.comb(n, i) * (0.5 ** n)
    return min(1.0, p)


def load_run_dir(run_dir):
    files = sorted(glob(os.path.join(run_dir, "ep*.json")) + glob(os.path.join(run_dir, "g*.json")))
    eps, errs = [], 0
    for p in files:
        try:
            d = json.load(open(p))
        except Exception:
            errs += 1
            continue
        if d.get("ended") == "planner_error":
            errs += 1
            continue
        eps.append(d)
    return eps, errs, len(files)


def scored(e):
    return [s for s in e.get("subtasks", []) if s.get("ended") != "skipped" and "success" in s]


def at_budget(s, factor):
    geo = s.get("geodesic_m")
    if geo is None or not math.isfinite(geo):
        return None
    b = max(1, math.ceil(factor * geo / MAX_LIN))
    track = s.get("track")
    if track is None:
        return None
    if s.get("budget_steps") is not None and b > s["budget_steps"] and s["steps"] >= s["budget_steps"]:
        return None
    if s["steps"] <= b:
        dtg, path = s["distance_to_goal"], s["path_m"]
    elif b - 1 < len(track):
        dtg, path = track[b - 1]
    else:
        dtg, path = s["distance_to_goal"], s["path_m"]
    ok = dtg < s.get("success_distance", 0.25)
    spl = float(ok) * geo / max(path, geo) if geo > 0 else float(ok)
    return ok, spl


def summarize_benchmark_run(run_dir, target_per_mode=None, factors=(2.0,)):
    if not os.path.isdir(run_dir):
        return None
    eps, errs, total_files = load_run_dir(run_dir)
    if not eps:
        return None
    modes = sorted({e.get("mode", "?") for e in eps})
    models = sorted({e.get("vlm_model") for e in eps if e.get("vlm_model")})
    policies = sorted({e.get("policy") for e in eps if e.get("policy")})
    out_modes = {}
    for m in modes:
        E = [e for e in eps if e.get("mode") == m]
        S = [s for e in E for s in scored(e)]
        if not S:
            continue
        cost = sum((e.get("usage") or {}).get("cost_usd", 0.0) or 0.0 for e in E)
        dtgs = sorted(s["distance_to_goal"] for s in S if s.get("distance_to_goal") is not None and math.isfinite(s["distance_to_goal"]))
        med_dtg = dtgs[len(dtgs) // 2] if dtgs else None
        ended = Counter(s.get("ended", "?") for s in S)
        # Distance buckets
        dist_bins = []
        for lo, hi, lbl in [(0, 5, "<5 m"), (5, 10, "5–10 m"), (10, 15, "10–15 m"), (15, 20, "15–20 m"), (20, 999, "20+ m")]:
            bs = [s for s in S if s.get("geodesic_m") is not None and math.isfinite(s["geodesic_m"]) and lo <= s["geodesic_m"] < hi]
            if bs:
                dist_bins.append({
                    "label": lbl,
                    "n": len(bs),
                    "ok": sum(bool(s["success"]) for s in bs),
                    "sr": round(sum(bool(s["success"]) for s in bs) / len(bs), 4),
                    "spl": round(sum(s.get("spl", 0.0) for s in bs) / len(bs), 4),
                })
        budgets = {}
        for f in factors:
            R = [at_budget(s, f) for s in S]
            R = [r for r in R if r is not None]
            if R:
                budgets[f"{f:g}x"] = {
                    "n": len(R),
                    "sr": round(sum(r[0] for r in R) / len(R), 4),
                    "spl": round(sum(r[1] for r in R) / len(R), 4),
                }
        multi = [e for e in E if len(scored(e)) > 1]
        ep_sr = round(sum(all(s["success"] for s in scored(e)) for e in multi) / len(multi), 4) if multi else None
        out_modes[m] = {
            "n_eps": len(E),
            "n_sub": len(S),
            "target": target_per_mode,
            "sr": round(sum(bool(s["success"]) for s in S) / len(S), 4),
            "spl": round(sum(s.get("spl", 0.0) for s in S) / len(S), 4),
            "med_dtg": round(med_dtg, 2) if med_dtg is not None else None,
            "cost_usd": round(cost, 2),
            "ep_sr": ep_sr,
            "ended": dict(ended),
            "dist_bins": dist_bins,
            "budgets": budgets,
        }

    # Paired overlap across all modes present
    paired = None
    if len(out_modes) >= 2:
        by_mode = {}
        for m in out_modes:
            E = [e for e in eps if e.get("mode") == m]
            by_mode[m] = {(e.get("episode"), s.get("subtask", 0)): s for e in E for s in scored(e)}
        common = sorted(set.intersection(*(set(v.keys()) for v in by_mode.values())))
        if common:
            pm = {}
            for m in out_modes:
                ss = [by_mode[m][k] for k in common]
                pm[m] = {
                    "sr": round(sum(bool(s["success"]) for s in ss) / len(ss), 4),
                    "spl": round(sum(s.get("spl", 0.0) for s in ss) / len(ss), 4),
                }
            paired = {"n": len(common), "modes": pm}

    return {
        "files": total_files,
        "ok_eps": len(eps),
        "errors": errs,
        "vlm_models": models,
        "policies": policies,
        "floors": bool(eps[0].get("floors", False)),
        "arrive_prompt": eps[0].get("arrive_prompt", "old"),
        "budget_factor": eps[0].get("budget_factor"),
        "modes": out_modes,
        "paired": paired,
    }


def parse_landmark_map(md_path):
    """Parse landmark_map.md into structured nodes, edges, and walk steps."""
    txt = open(md_path).read()
    section = None
    nodes, edges, walk = [], [], []
    for raw in txt.splitlines():
        line = raw.strip()
        if not line:
            continue
        low = line.lower()
        if low.startswith("# landmarks"):
            section = "landmarks"
            continue
        if "connect" in low or low.startswith("# routes") or low.startswith("# transitions"):
            section = "edges"
            continue
        if low.startswith("# the recorded walk") or low.startswith("# walkthrough"):
            section = "walk"
            continue
        if line.startswith("#"):
            section = None
            continue
        if section == "landmarks" and line.startswith("-"):
            m = re.match(r"^-\s+\*\*(.+?)\*\*:\s*(.+)$", line)
            if m:
                nodes.append({"name": m.group(1).strip(), "desc": m.group(2).strip()})
        elif section == "edges" and line.startswith("-"):
            m = re.match(r"^-\s+(.+?)\s*->\s*(.+?):\s*(.+)$", line)
            if m:
                edges.append({
                    "from": m.group(1).strip().strip("*"),
                    "to": m.group(2).strip().strip("*"),
                    "instruction": m.group(3).strip(),
                })
        elif section == "walk":
            m = re.match(r"^\d+\.\s+(.+)$", line)
            if m:
                walk.append(m.group(1).strip())
    return {
        "nodes": nodes,
        "edges": edges,
        "walk": walk,
        "raw_md": txt,
    }


def build_goat_deep_dive(robonav_root):
    run_dir = os.path.join(robonav_root, "sim_data/goat/runs/val_unseen")
    maps_dir = os.path.join(robonav_root, "evals/goat/maps")
    diff_path = os.path.join(robonav_root, "sim_data/goat/difficulty_all.json")

    eps, _, _ = load_run_dir(run_dir)
    by_scene_mode = defaultdict(lambda: defaultdict(list))
    by_ep_mode = {}
    for e in eps:
        by_scene_mode[e["scene"]][e["mode"]].append(e)
        by_ep_mode[(e["episode"], e["mode"])] = e

    # Count landmarks per scene
    lm_counts = {}
    for sc in by_scene_mode:
        p = os.path.join(maps_dir, sc, "landmark_map.md")
        if os.path.exists(p):
            parsed = parse_landmark_map(p)
            lm_counts[sc] = len(parsed["nodes"])
        else:
            lm_counts[sc] = 0

    scenes = []
    goals_by_scene = defaultdict(list)
    by_type = defaultdict(lambda: {"l_ok": 0, "l_n": 0, "z_ok": 0, "z_n": 0, "l_spl": 0.0, "z_spl": 0.0})
    ended_tbl = {"landmark": defaultdict(lambda: [0, 0]), "zeroshot": defaultdict(lambda: [0, 0])}
    radii_vals = [0.25, 0.5, 1.0, 1.5, 2.0, 3.0]
    radii_counts = {r: {"l": 0, "z": 0} for r in radii_vals}
    buckets_spec = [(0, 2, "0–2 m"), (2, 5, "2–5 m"), (5, 10, "5–10 m"), (10, 20, "10–20 m"), (20, 999, "20+ m")]
    dist_buckets = {lbl: {"l": [0, 0], "z": [0, 0]} for _, _, lbl in buckets_spec}
    paired_lz, paired_zl = 0, 0
    total_cost = 0.0
    total_text = 0
    total_image_skipped = 0

    for sc in sorted(by_scene_mode):
        L_eps = sorted(by_scene_mode[sc]["landmark"], key=lambda x: x["episode"])
        Z_eps = sorted(by_scene_mode[sc]["zeroshot"], key=lambda x: x["episode"])
        L_sub = [s for e in L_eps for s in scored(e)]
        Z_sub = [s for e in Z_eps for s in scored(e)]
        total_cost += sum((e.get("usage") or {}).get("cost_usd", 0.0) or 0.0 for e in L_eps)
        cat_counts = Counter(s["category"] for s in L_sub)
        scenes.append({
            "scene": sc,
            "episodes": len(L_eps),
            "subtasks": len(L_sub),
            "landmarks": lm_counts[sc],
            "lsr": round(sum(bool(s["success"]) for s in L_sub) / len(L_sub), 4),
            "zsr": round(sum(bool(s["success"]) for s in Z_sub) / len(Z_sub), 4),
            "lspl": round(sum(s["spl"] for s in L_sub) / len(L_sub), 4),
            "zspl": round(sum(s["spl"] for s in Z_sub) / len(Z_sub), 4),
            "cats": [[c, n] for c, n in cat_counts.most_common(3)],
        })

        for le in L_eps:
            ze = by_ep_mode.get((le["episode"], "zeroshot"))
            l_subs = le["subtasks"]
            z_subs = ze["subtasks"] if ze else []
            ep_goal_rows = []
            for k, ls in enumerate(l_subs):
                zs = z_subs[k] if k < len(z_subs) else None
                t_raw = ls.get("type", "object")
                t_code = "o" if t_raw == "object" else ("d" if t_raw == "description" else "i")
                cat = ls.get("category", "")
                desc = ls.get("text") if t_code == "d" else None
                if ls.get("ended") == "skipped":
                    total_image_skipped += 1
                    ep_goal_rows.append([t_code, cat, None, None, None])
                    continue
                total_text += 1
                lok = 1 if ls.get("success") else 0
                zok = 1 if (zs and zs.get("success")) else 0
                ep_goal_rows.append([t_code, cat, desc, lok, zok])
                if lok == 1 and zok == 0:
                    paired_lz += 1
                elif lok == 0 and zok == 1:
                    paired_zl += 1

                for key_t in ("all", t_raw):
                    by_type[key_t]["l_n"] += 1
                    by_type[key_t]["l_ok"] += lok
                    by_type[key_t]["l_spl"] += ls.get("spl", 0.0)
                    if zs:
                        by_type[key_t]["z_n"] += 1
                        by_type[key_t]["z_ok"] += zok
                        by_type[key_t]["z_spl"] += zs.get("spl", 0.0)

                ended_tbl["landmark"][ls["ended"]][0] += 1
                ended_tbl["landmark"][ls["ended"]][1] += lok
                if zs:
                    ended_tbl["zeroshot"][zs["ended"]][0] += 1
                    ended_tbl["zeroshot"][zs["ended"]][1] += zok

                for r in radii_vals:
                    if ls.get("distance_to_goal", 999) < r:
                        radii_counts[r]["l"] += 1
                    if zs and zs.get("distance_to_goal", 999) < r:
                        radii_counts[r]["z"] += 1

                for lo, hi, lbl in buckets_spec:
                    lg = ls.get("geodesic_m")
                    if lg is not None and math.isfinite(lg) and lo <= lg < hi:
                        dist_buckets[lbl]["l"][0] += 1
                        dist_buckets[lbl]["l"][1] += lok
                    if zs:
                        zg = zs.get("geodesic_m")
                        if zg is not None and math.isfinite(zg) and lo <= zg < hi:
                            dist_buckets[lbl]["z"][0] += 1
                            dist_buckets[lbl]["z"][1] += zok

            goals_by_scene[sc].append({"ep": le["episode"], "s": ep_goal_rows})

    # Difficulty slices from difficulty_all.json
    diff_slices = {}
    if os.path.exists(diff_path):
        diff_rows = json.load(open(diff_path))
        diff_map = {(r["run"], r["mode"], r["episode"], r["subtask"]): r for r in diff_rows}
        for key, label_fn in [
            ("visible_start", lambda v: "Visible at start" if v else "Not visible at start"),
            ("doorways", lambda v: f"{min(v, 3)}+" if v >= 3 else str(v)),
            ("floor_change", lambda v: "Different floor" if v else "Same floor"),
        ]:
            agg = defaultdict(lambda: {"l": [0, 0, 0.0], "z": [0, 0, 0.0]})
            for e in eps:
                m = "l" if e["mode"] == "landmark" else "z"
                for s in scored(e):
                    dr = diff_map.get(("val_unseen", e["mode"], e["episode"], s["subtask"]))
                    if not dr or dr.get(key) is None:
                        continue
                    b = label_fn(dr[key])
                    agg[b][m][0] += 1
                    agg[b][m][1] += 1 if s["success"] else 0
                    agg[b][m][2] += s.get("spl", 0.0)
            rows_out = []
            for b in sorted(agg):
                ln, lok, lspl = agg[b]["l"]
                zn, zok, zspl = agg[b]["z"]
                rows_out.append({
                    "label": b,
                    "l_n": ln, "l_sr": round(lok / ln, 4) if ln else 0, "l_spl": round(lspl / ln, 4) if ln else 0,
                    "z_n": zn, "z_sr": round(zok / zn, 4) if zn else 0, "z_spl": round(zspl / zn, 4) if zn else 0,
                })
            diff_slices[key] = rows_out

    # Wrong-arrived breakdown
    wrong_arr = {"0.25–0.5 m": 0, "0.5–1 m": 0, "1–3 m": 0, "3 m+": 0}
    for e in eps:
        if e["mode"] != "landmark":
            continue
        for s in scored(e):
            if s["ended"] == "planner_arrived" and not s["success"]:
                d = s.get("distance_to_goal", 999)
                if d < 0.5:
                    wrong_arr["0.25–0.5 m"] += 1
                elif d < 1.0:
                    wrong_arr["0.5–1 m"] += 1
                elif d < 3.0:
                    wrong_arr["1–3 m"] += 1
                else:
                    wrong_arr["3 m+"] += 1

    # 12-ep pilots
    pilots = {}
    for name in ("pilot_vlm", "pilot_landmark_vlm", "pilot_landmark_vlm_fixed", "pilot_landmark_vlm_full", "pilot_vlm_budget20"):
        res = summarize_benchmark_run(os.path.join(robonav_root, "sim_data/goat/runs", name), target_per_mode=12, factors=())
        if res:
            pilots[name] = res

    deep = {
        "n_episodes": 360,
        "n_houses": len(scenes),
        "n_text_subtasks": total_text,
        "n_image_skipped": total_image_skipped,
        "planner_cost_usd": round(total_cost, 2),
        "map_build_cost_usd": 11.71,
        "paired_wins": {"landmark_only": paired_lz, "zeroshot_only": paired_zl, "p_value": exact_binom_two_sided(paired_lz, paired_lz + paired_zl)},
        "by_type": [
            {
                "label": k,
                "n": by_type[k]["l_n"],
                "l_sr": round(by_type[k]["l_ok"] / by_type[k]["l_n"], 4),
                "z_sr": round(by_type[k]["z_ok"] / by_type[k]["z_n"], 4),
                "l_spl": round(by_type[k]["l_spl"] / by_type[k]["l_n"], 4),
                "z_spl": round(by_type[k]["z_spl"] / by_type[k]["z_n"], 4),
            }
            for k in ("all", "object", "description")
        ],
        "by_distance": [
            {
                "label": lbl,
                "l_n": dist_buckets[lbl]["l"][0],
                "l_sr": round(dist_buckets[lbl]["l"][1] / dist_buckets[lbl]["l"][0], 4) if dist_buckets[lbl]["l"][0] else 0,
                "z_n": dist_buckets[lbl]["z"][0],
                "z_sr": round(dist_buckets[lbl]["z"][1] / dist_buckets[lbl]["z"][0], 4) if dist_buckets[lbl]["z"][0] else 0,
            }
            for _, _, lbl in buckets_spec
        ],
        "radii": [
            {
                "radius_m": r,
                "l_sr": round(radii_counts[r]["l"] / total_text, 4),
                "z_sr": round(radii_counts[r]["z"] / total_text, 4),
            }
            for r in radii_vals
        ],
        "ended": {m: {k: v for k, v in ended_tbl[m].items()} for m in ("landmark", "zeroshot")},
        "wrong_arrived": wrong_arr,
        "difficulty_slices": diff_slices,
        "pilots": pilots,
        "scenes": scenes,
    }
    return deep, dict(goals_by_scene)


def build_real_robot_data(robonav_root, real_dir, out_frames_dir, vlm_map_csv=None, vlm_csv=None):
    marks_path = os.path.join(robonav_root, "evals/real/tm2/marks.json")
    trials_path = os.path.join(robonav_root, "evals/real/tm2/trials.json")
    marks = json.load(open(marks_path))
    trials_manifest = json.load(open(trials_path))

    # Load 52-run paired O1/I1 CSV
    csv_path = os.path.join(real_dir, "summary/tm4_trial_sheet_52.csv")
    rows = list(csv.DictReader(open(csv_path)))

    # Append O2/I2 rows from exported Google Sheet CSVs (12/23 & 12/28 runs)
    extra_rows = []
    for extra_csv in (vlm_map_csv, vlm_csv):
        if extra_csv and os.path.exists(extra_csv):
            for r in csv.DictReader(open(extra_csv)):
                if r.get("chain") in ("O2", "I2") and (r.get("laser_m") or "").strip():
                    extra_rows.append(r)
    rows.extend(extra_rows)

    # Map counted episode JSONs & final frames
    dir_map = {
        ("O1", "zeroshot"): "O1_zeroshot",
        ("I1", "zeroshot"): "I1_zeroshot",
        ("O1", "landmark"): "O1_landmark_maps",
        ("I1", "landmark"): "I1_landmark_maps",
        ("O1", "vlm"): "O1_vlm_maps",
        ("I1", "vlm"): "I1_vlm_maps",
        ("O1", "vlm_map"): "O1_vlm_map_maps",
        ("I1", "vlm_map"): "I1_vlm_map_maps",
    }

    os.makedirs(out_frames_dir, exist_ok=True)
    # Try Pillow for thumbnailing
    try:
        from PIL import Image
        has_pil = True
    except Exception:
        has_pil = False

    ep_records = {}
    modes_order = ["zeroshot", "landmark", "vlm", "vlm_map"]
    for r in rows:
        ep_idx = int(float(r["episode"]))
        chain = r["chain"]
        mode = r["mode"]
        ep_id = r["episode_id"]
        if ep_idx not in ep_records:
            ep_records[ep_idx] = {
                "episode": ep_idx,
                "episode_id": ep_id,
                "chain": chain,
                "subtask_in_chain": int(float(r["subtask_in_chain"])),
                "start_mark": r["start_mark"],
                "goal_mark": r["goal_mark"],
                "start_area": marks[r["start_mark"]]["area"],
                "goal_area": marks[r["goal_mark"]]["area"],
                "start_x": marks[r["start_mark"]]["position"][0],
                "goal_x": marks[r["goal_mark"]]["position"][0],
                "goal_text": r["goal_text"],
                "goal_type": r["goal_type"],
                "ambiguous": r["ambiguous"].lower() == "y",
                "route_m": float(r["route_m"]),
                "bin": r["bin"],
                "runs": {},
            }

        laser_m = float(r["laser_m"])
        in_view = (r.get("goal_in_view(y/n)") or "").strip().lower() == "y"
        steps = int(float(r["steps"])) if (r.get("steps") or "").strip() else None
        wall_min = float(r["wall_min"]) if (r.get("wall_min") or "").strip() else None
        planner_calls = int(float(r["planner_calls"])) if (r.get("planner_calls") or "").strip() else 0
        interventions = int(float(r["interventions"])) if (r.get("interventions") or "").strip() else 0
        ended_str = (r.get("ended(stop|give_up|timeout|intervention|void)") or "").strip()
        # Respect explicit sheet success columns when filled (e.g. intervention runs marked n)
        s1_raw = (r.get("success_1m") or "").strip().lower()
        s15_raw = (r.get("success_1_5m") or "").strip().lower()
        sr_1_0 = (s1_raw == "y") if s1_raw in ("y", "n") else (laser_m < 1.0 and ended_str != "intervention")
        sr_1_5 = (s15_raw == "y") if s15_raw in ("y", "n") else (laser_m < 1.5 and ended_str != "intervention")
        sr_2_0 = (laser_m < 2.0) and (ended_str != "intervention")
        pov_video = (r.get("pov_video") or "").strip()

        # Load JSON trace & API cost + final frame image (for O1/I1 archive runs)
        subdir = dir_map.get((chain, mode))
        cost_usd = 0.0
        trace = []
        frame_rel = None
        if subdir:
            jpath = os.path.join(real_dir, "counted", subdir, f"ep{ep_idx:04d}_{mode}.json")
            if os.path.exists(jpath):
                jd = json.load(open(jpath))
                cost_usd = round((jd.get("usage") or {}).get("cost_usd", 0.0) or 0.0, 3)
                for item in jd.get("log", []):
                    ev = item.get("event")
                    if ev == "plan":
                        trace.append({
                            "where": item.get("where_am_i", ""),
                            "action": item.get("action", ""),
                            "amount": item.get("amount"),
                            "instruction": item.get("instruction", ""),
                            "latency_s": item.get("latency_s"),
                        })

            final_dir = os.path.join(real_dir, "counted", subdir, "env/final")
            if os.path.isdir(final_dir):
                matches = sorted(glob(os.path.join(final_dir, f"{ep_id}_*.jpg")))
                if matches:
                    src_img = matches[-1]
                    dst_name = f"ep{ep_idx:02d}_{mode}.jpg"
                    dst_path = os.path.join(out_frames_dir, dst_name)
                    if has_pil:
                        im = Image.open(src_img).convert("RGB")
                        im.thumbnail((640, 512), Image.LANCZOS)
                        im.save(dst_path, "JPEG", quality=82, optimize=True)
                    else:
                        shutil.copy2(src_img, dst_path)
                    frame_rel = f"assets/real_frames/{dst_name}"

        if frame_rel is None and pov_video:
            stem = os.path.splitext(pov_video)[0]
            cand_jpg = os.path.join(out_frames_dir, f"{stem}.jpg")
            if os.path.exists(cand_jpg):
                frame_rel = f"assets/real_frames/{stem}.jpg"

        ep_records[ep_idx]["runs"][mode] = {
            "ended": ended_str,
            "laser_m": laser_m,
            "goal_in_view": in_view,
            "sr_1_0": sr_1_0,
            "sr_1_5": sr_1_5,
            "sr_2_0": sr_2_0,
            "steps": steps,
            "wall_min": wall_min,
            "planner_calls": planner_calls,
            "interventions": interventions,
            "cost_usd": cost_usd,
            "notes": (r.get("notes") or "").strip(),
            "final_frame": frame_rel,
            "pov_video": f"videos/{pov_video}" if pov_video else None,
            "trace": trace[:18],
            "trace_total": len(trace),
        }

    episodes = [ep_records[i] for i in sorted(ep_records)]
    paired_eps = [ep for ep in episodes if ep["chain"] in ("O1", "I1")]
    ext_vlm_map = [ep["runs"]["vlm_map"] for ep in episodes if "vlm_map" in ep["runs"]]
    o2i2_vlm_map = [ep["runs"]["vlm_map"] for ep in episodes if ep["chain"] in ("O2", "I2") and "vlm_map" in ep["runs"]]

    # Compute primary matched 4-mode summary on O1 + I1 (N=13, 52 trials)
    summary = []
    for m in modes_order:
        rs = [ep["runs"][m] for ep in paired_eps]
        dists = sorted(x["laser_m"] for x in rs)
        med = dists[len(dists) // 2]
        step_vals = [x["steps"] for x in rs if x["steps"] is not None]
        summary.append({
            "mode": m,
            "map": m in ("landmark", "vlm_map"),
            "n": len(rs),
            "sr_1_0": round(sum(x["sr_1_0"] for x in rs) / len(rs), 4),
            "sr_1_0_n": sum(x["sr_1_0"] for x in rs),
            "sr_1_5": round(sum(x["sr_1_5"] for x in rs) / len(rs), 4),
            "sr_1_5_n": sum(x["sr_1_5"] for x in rs),
            "sr_2_0": round(sum(x["sr_2_0"] for x in rs) / len(rs), 4),
            "sr_2_0_n": sum(x["sr_2_0"] for x in rs),
            "in_view": round(sum(x["goal_in_view"] for x in rs) / len(rs), 4),
            "in_view_n": sum(x["goal_in_view"] for x in rs),
            "median_dist_m": round(med, 2),
            "avg_steps": round(sum(step_vals) / len(step_vals), 1) if step_vals else None,
            "total_cost_usd": round(sum(x["cost_usd"] for x in rs), 2),
            "interventions": sum(x["interventions"] for x in rs),
        })

    # Extended vlm_map summary across all 27 routes (O1+I1+O2+I2) and O2+I2 alone
    def agg_list(rs):
        dists = sorted(x["laser_m"] for x in rs)
        step_vals = [x["steps"] for x in rs if x["steps"] is not None]
        return {
            "n": len(rs),
            "sr_1_0": round(sum(x["sr_1_0"] for x in rs) / len(rs), 4),
            "sr_1_0_n": sum(x["sr_1_0"] for x in rs),
            "sr_1_5": round(sum(x["sr_1_5"] for x in rs) / len(rs), 4),
            "sr_1_5_n": sum(x["sr_1_5"] for x in rs),
            "sr_2_0": round(sum(x["sr_2_0"] for x in rs) / len(rs), 4),
            "sr_2_0_n": sum(x["sr_2_0"] for x in rs),
            "in_view": round(sum(x["goal_in_view"] for x in rs) / len(rs), 4),
            "in_view_n": sum(x["goal_in_view"] for x in rs),
            "median_dist_m": round(dists[len(dists) // 2], 2),
            "avg_steps": round(sum(step_vals) / len(step_vals), 1) if step_vals else None,
        }

    # Exact paired significance tests on N=13 paired O1+I1
    sig_pairs = []
    for a, b in [("vlm_map", "zeroshot"), ("vlm_map", "landmark"), ("vlm_map", "vlm"), ("landmark", "zeroshot")]:
        row = {"a": a, "b": b}
        for key, lbl in [("sr_1_0", "1.0m"), ("sr_1_5", "1.5m"), ("sr_2_0", "2.0m")]:
            w = sum(1 for ep in paired_eps if ep["runs"][a][key] and not ep["runs"][b][key])
            l = sum(1 for ep in paired_eps if not ep["runs"][a][key] and ep["runs"][b][key])
            row[lbl] = {"w": w, "l": l, "p2": round(exact_binom_two_sided(w, w + l), 4), "p1": round(exact_binom_one_sided(w, w + l), 4)}
        closer = sum(1 for ep in paired_eps if ep["runs"][a]["laser_m"] < ep["runs"][b]["laser_m"])
        farther = sum(1 for ep in paired_eps if ep["runs"][a]["laser_m"] > ep["runs"][b]["laser_m"])
        tied = len(paired_eps) - closer - farther
        row["closer"] = {
            "w": closer, "l": farther, "t": tied,
            "p1": round(exact_binom_one_sided(closer, closer + farther), 4),
            "p2": round(exact_binom_two_sided(closer, closer + farther), 4),
        }
        sig_pairs.append(row)

    # Marks for route schematic
    marks_list = [
        {"id": k, "x": v["position"][0], "area": v["area"]}
        for k, v in sorted(marks.items(), key=lambda kv: kv[1]["position"][0])
    ]

    total_completed_trials = sum(len(ep["runs"]) for ep in episodes)
    return {
        "n_paired_routes": len(paired_eps),
        "n_paired_trials": len(paired_eps) * len(modes_order),
        "n_total_routes": len(episodes),
        "n_total_trials": total_completed_trials,
        "chains": [
            {"id": "O1", "label": "Outbound O1 (11/27–28 · 4 modes)", "n": 7, "total_m": round(sum(e["route_m"] for e in episodes if e["chain"] == "O1"), 1)},
            {"id": "I1", "label": "Inbound I1 (11/27–28 · 4 modes)", "n": 6, "total_m": round(sum(e["route_m"] for e in episodes if e["chain"] == "I1"), 1)},
            {"id": "O2", "label": "Outbound O2 (12/23–28 · vlm_map + vlm)", "n": 7, "total_m": round(sum(e["route_m"] for e in episodes if e["chain"] == "O2"), 1)},
            {"id": "I2", "label": "Inbound I2 (12/23–28 · vlm_map)", "n": 7, "total_m": round(sum(e["route_m"] for e in episodes if e["chain"] == "I2"), 1)},
        ],
        "hardware": {
            "base": "Elephant Robotics myAGV",
            "compute": "NVIDIA Jetson AGX Thor",
            "camera": "Hikrobot MV-CA013-21UC RGB (52.5° HFOV, 480×270, 0.33 m height)",
            "sensors": "RGB-only (--no_lidar); wheel odometry/gyro used only for look-around yaw return (±8°)",
            "speed_cap": "0.15 m/s linear, 28.6°/s angular, 2× shortest-path step budget",
            "map_source": "Single chest-height smartphone walkthrough video → 39 landmarks (frozen before trials)",
        },
        "summary": summary,
        "vlm_map_all27": agg_list(ext_vlm_map),
        "vlm_map_o2i2": agg_list(o2i2_vlm_map),
        "significance": sig_pairs,
        "marks": marks_list,
        "episodes": episodes,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--robonav", default="/usr/local/google/home/bridgetliu/Desktop/robo-nav")
    ap.add_argument("--real-dir", default="/usr/local/google/home/bridgetliu/.gemini/jetski/brain/d3425faa-ee86-4224-ad6c-02073919af0b/scratch/tm4_real")
    default_site_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    ap.add_argument("--site-dir", default=default_site_dir)
    ap.add_argument("--vlm-map-csv", default="/usr/local/google/home/bridgetliu/.gemini/jetski/brain/d3425faa-ee86-4224-ad6c-02073919af0b/scratch/tm4_vlm_map_all.csv")
    ap.add_argument("--vlm-csv", default="/usr/local/google/home/bridgetliu/.gemini/jetski/brain/d3425faa-ee86-4224-ad6c-02073919af0b/scratch/tm4_vlm_all.csv")
    args = ap.parse_args()

    R = args.robonav
    S = args.site_dir

    # 1. All simulation benchmark runs
    sim = {
        "goat_val_unseen": summarize_benchmark_run(os.path.join(R, "sim_data/goat/runs/val_unseen"), target_per_mode=360, factors=()),
        "goat_far10_b2": summarize_benchmark_run(os.path.join(R, "sim_data/goat/runs/far10_b2"), target_per_mode=120, factors=(1.5, 2.0)),
        "rxr12_b2_argon": summarize_benchmark_run(os.path.join(R, "sim_data/vlnce/runs/rxr12_b2"), target_per_mode=120, factors=(1.5, 2.0)),
        "rxr12_s500_neon": summarize_benchmark_run(os.path.join(R, "sim_data/vlnce/runs/rxr12_s500_neon"), target_per_mode=120, factors=(2.0, 3.0)),
        "rxr12_s500_hydrogen": summarize_benchmark_run(os.path.join(R, "sim_data/vlnce/runs/rxr12_s500_hydrogen"), target_per_mode=120, factors=(2.0, 3.0)),
        "r2r_218_argon": summarize_benchmark_run(os.path.join(R, "sim_data/vlnce/runs/r2r_218_s500"), target_per_mode=218, factors=(2.0,)),
        "r2r_218_internvla": summarize_benchmark_run(os.path.join(R, "sim_data/vlnce/runs/r2r_218_s500_internvla"), target_per_mode=218, factors=(2.0,)),
        "r2r_218_hydrogen": summarize_benchmark_run(os.path.join(R, "sim_data/vlnce/runs/r2r_218_s500_hydrogen"), target_per_mode=218, factors=(2.0,)),
        "r2r_218_neon": summarize_benchmark_run(os.path.join(R, "sim_data/vlnce/runs/r2r_218_s500_neon"), target_per_mode=218, factors=(2.0,)),
        "r2r_218_nofloors": summarize_benchmark_run(os.path.join(R, "sim_data/vlnce/runs/r2r_218_s500_nofloors"), target_per_mode=218, factors=(2.0,)),
        "r2r_full_zeroshot": summarize_benchmark_run(os.path.join(R, "sim_data/vlnce/runs/r2r_full_zeroshot"), target_per_mode=1839, factors=(2.0,)),
        "mp3d_objectnav_neon": summarize_benchmark_run(os.path.join(R, "sim_data/objectnav_mp3d/runs/mp3d_220_s500_neon"), target_per_mode=220, factors=(2.0,)),
    }

    # 2. GOAT deep dive + 2,669-goal explorer
    goat_deep, goat_goals = build_goat_deep_dive(R)

    # 3. Localization benchmark (val_2) + MuJoCo batch1
    loc_raw = json.load(open(os.path.join(R, "sim_data/loc/val2/results.json")))
    loc_list = []
    for k, v in loc_raw.items():
        loc_list.append({
            "method": k,
            "look_around": k.endswith("_look"),
            "family": "VLM" if k.startswith("vlm") else ("Baseline" if k == "prior" else "Visual Retrieval"),
            "room_acc": round(v.get("room_acc", 0.0), 4),
            "pos_median_m": round(v["pos_median_m"], 2) if v.get("pos_median_m") is not None else None,
            "pos_within_1m": round(v["pos_within_1m"], 4) if v.get("pos_within_1m") is not None else None,
            "yaw_median_deg": round(v["yaw_median_deg"], 2) if v.get("yaw_median_deg") is not None else None,
            "seconds": round(v.get("seconds", 0.0), 1),
        })

    mujoco = {
        "scene": "procthor-10k-val/val_2",
        "landmarks": 42,
        "connections": 24,
        "modes": [
            {"mode": "landmark", "planner": "Claude", "ok": 8, "n": 12, "ok_clean": 8, "n_clean": 9, "med_final_m": 1.09, "med_time_s": 181.6},
            {"mode": "landmark_nounstick", "planner": "Claude", "ok": 7, "n": 12, "ok_clean": 7, "n_clean": 9, "med_final_m": 1.06, "med_time_s": 183.5},
            {"mode": "zeroshot", "planner": "None (LightNav-0)", "ok": 2, "n": 12, "ok_clean": 2, "n_clean": 9, "med_final_m": 9.35, "med_time_s": 9.9},
            {"mode": "zeroshot_retry", "planner": "None (LightNav-0)", "ok": 0, "n": 12, "ok_clean": 0, "n_clean": 9, "med_final_m": 9.79, "med_time_s": 75.0},
        ],
    }

    # 4. Sample landmark maps for the Interactive Topological Map Explorer
    map_samples = []
    sample_specs = [
        ("real_office", "Real-World Office Floor (Smartphone Tour)", "Real Robot · 0.33 m myAGV", os.path.join(R, "evals/real/tm2/maps/tm2/landmark_map.md"), "assets/real_frames/ep12_vlm_map.jpg"),
        ("4ok3usBNeis", "HM3D House 4ok3usBNeis (Best GOAT Gain: +43 pts)", "GOAT-Bench HM3D · 88% vs 45%", os.path.join(R, "evals/goat/maps/4ok3usBNeis/landmark_map.md"), "assets/posters/4ok3usBNeis.jpg"),
        ("CrMo8WxCyVb", "HM3D House CrMo8WxCyVb (Dense Multi-Floor: 66 Landmarks)", "GOAT-Bench HM3D · 71% vs 59%", os.path.join(R, "evals/goat/maps/CrMo8WxCyVb/landmark_map.md"), "assets/posters/CrMo8WxCyVb.jpg"),
        ("p53SfW6mjZe", "HM3D House p53SfW6mjZe (Sparse-Map Failure Case: 20 Landmarks)", "GOAT-Bench HM3D · 27% vs 35%", os.path.join(R, "evals/goat/maps/p53SfW6mjZe/landmark_map.md"), "assets/posters/p53SfW6mjZe.jpg"),
        ("2azQ1b91cZZ", "MP3D House 2azQ1b91cZZ (R2R-CE / RxR-CE / ObjectNav)", "MP3D val_unseen", os.path.join(R, "evals/rxr/maps/2azQ1b91cZZ/landmark_map.md"), None),
        ("oLBMNvg9in8", "MP3D House oLBMNvg9in8 (Long-Horizon Multi-Room)", "MP3D val_unseen", os.path.join(R, "evals/rxr/maps/oLBMNvg9in8/landmark_map.md"), None),
    ]
    for mid, title, tag, mpath, poster in sample_specs:
        if os.path.exists(mpath):
            parsed = parse_landmark_map(mpath)
            map_samples.append({
                "id": mid,
                "title": title,
                "tag": tag,
                "poster": poster,
                "n_nodes": len(parsed["nodes"]),
                "n_edges": len(parsed["edges"]),
                "nodes": parsed["nodes"],
                "edges": parsed["edges"],
                "walk": parsed["walk"],
                "raw_md": parsed["raw_md"],
            })

    # 5. Ablation studies (exact paired & raw computations from sim_data/)
    def load_mujoco_dir(sub):
        fs = sorted(glob(os.path.join(R, "sim_data/landmark/runs", sub, "*.json")))
        by_m = defaultdict(list)
        for fp in fs:
            try:
                d = json.load(open(fp))
                by_m[d.get("mode", "?")].append(d)
            except Exception:
                pass
        return by_m

    # Paired R2R floors vs no-floors (Argon)
    r2r_fl_eps, _, _ = load_run_dir(os.path.join(R, "sim_data/vlnce/runs/r2r_218_s500"))
    r2r_nf_eps, _, _ = load_run_dir(os.path.join(R, "sim_data/vlnce/runs/r2r_218_s500_nofloors"))
    floors_paired = []
    for m in ("vlm", "vlm_map"):
        a = {e["episode"]: scored(e)[0] for e in r2r_fl_eps if e["mode"] == m and scored(e)}
        b = {e["episode"]: scored(e)[0] for e in r2r_nf_eps if e["mode"] == m and scored(e)}
        common = sorted(set(a) & set(b))
        if common:
            floors_paired.append({
                "mode": m,
                "n": len(common),
                "floors_sr": round(sum(bool(a[k]["success"]) for k in common) / len(common), 4),
                "floors_spl": round(sum(a[k].get("spl", 0) for k in common) / len(common), 4),
                "nofloors_sr": round(sum(bool(b[k]["success"]) for k in common) / len(common), 4),
                "nofloors_spl": round(sum(b[k].get("spl", 0) for k in common) / len(common), 4),
            })

    # GOAT 12-ep call-budget ablation (60 vs 20 calls, incl. >=5m goals)
    p_vlm60 = goat_deep["pilots"].get("pilot_vlm", {}).get("modes", {})
    p_vlm20_eps, _, _ = load_run_dir(os.path.join(R, "sim_data/goat/runs/pilot_vlm_budget20"))
    p_vlm20 = goat_deep["pilots"].get("pilot_vlm_budget20", {}).get("modes", {})
    # Compute >=5m on pilot_vlm_budget20 using vlm's start geodesic (matches Claude artifact protocol)
    vlm20_subs = {(e["episode"], s["subtask"]): s for e in p_vlm20_eps if e["mode"] == "vlm" for s in scored(e)}
    vm20_subs = {(e["episode"], s["subtask"]): s for e in p_vlm20_eps if e["mode"] == "vlm_map" for s in scored(e)}
    far5_keys = [k for k, s in vlm20_subs.items() if (s.get("geodesic_m") or 0) >= 5.0 and k in vm20_subs]
    far5_vlm_ok = sum(bool(vlm20_subs[k]["success"]) for k in far5_keys)
    far5_vm_ok = sum(bool(vm20_subs[k]["success"]) for k in far5_keys)

    # GOAT 12-ep controller fixes ablation
    p_lvlm = goat_deep["pilots"].get("pilot_landmark_vlm", {}).get("modes", {}).get("landmark_vlm", {})
    p_lvlm_fix = goat_deep["pilots"].get("pilot_landmark_vlm_fixed", {}).get("modes", {}).get("landmark_vlm", {})
    p_lvlm_full = goat_deep["pilots"].get("pilot_landmark_vlm_full", {}).get("modes", {}).get("landmark_vlm", {})

    # GOAT far10_b2 paired sign test (vlm_map vs vlm)
    f10_eps, _, _ = load_run_dir(os.path.join(R, "sim_data/goat/runs/far10_b2"))
    f10_v = {(e["episode"], s["subtask"]): s for e in f10_eps if e["mode"] == "vlm" for s in scored(e)}
    f10_vm = {(e["episode"], s["subtask"]): s for e in f10_eps if e["mode"] == "vlm_map" for s in scored(e)}
    f10_common = sorted(set(f10_v) & set(f10_vm))
    f10_vm_only = sum(1 for k in f10_common if f10_vm[k]["success"] and not f10_v[k]["success"])
    f10_v_only = sum(1 for k in f10_common if f10_v[k]["success"] and not f10_vm[k]["success"])

    # MuJoCo 2x2 annotator x planner cross-ablation + unstick
    mj_cc = load_mujoco_dir("claude_batch1")
    mj_cg = load_mujoco_dir("claude_plan_gemini_map")
    mj_gg = load_mujoco_dir("gemini_batch1")
    mj_gc = load_mujoco_dir("gemini_plan_claude_map")
    def mj_stat(lst):
        return {"ok": sum(bool(x.get("success")) for x in lst), "n": len(lst)}

    ablations = {
        "goat_controller": [
            {"label": "vlm (Argon alone)", "sr": p_vlm60.get("vlm", {}).get("sr"), "spl": p_vlm60.get("vlm", {}).get("spl"), "cost": p_vlm60.get("vlm", {}).get("cost_usd"), "note": "Direct VLM baseline (old arrive prompt)"},
            {"label": "vlm_map (Argon + map)", "sr": p_vlm60.get("vlm_map", {}).get("sr"), "spl": p_vlm60.get("vlm_map", {}).get("spl"), "cost": p_vlm60.get("vlm_map", {}).get("cost_usd"), "note": "Direct VLM + map (mostly short-range starts)"},
            {"label": "landmark_vlm (base)", "sr": p_lvlm.get("sr"), "spl": p_lvlm.get("spl"), "cost": p_lvlm.get("cost_usd"), "note": "Hierarchical planner + map + VLM driver"},
            {"label": "landmark_vlm + fixes", "sr": p_lvlm_fix.get("sr"), "spl": p_lvlm_fix.get("spl"), "cost": p_lvlm_fix.get("cost_usd"), "note": "+strict arrive prompt, fresh-view verifier, floor tags (+13.7 pts)"},
            {"label": "landmark_vlm + fixes + approach", "sr": p_lvlm_full.get("sr"), "spl": p_lvlm_full.get("spl"), "cost": p_lvlm_full.get("cost_usd"), "note": "+8-step final approach after accepted arrived"},
        ],
        "call_budget": {
            "n_goals": 66,
            "far5_n": len(far5_keys),
            "far5_vlm_ok": far5_vlm_ok,
            "far5_vlm_map_ok": far5_vm_ok,
            "rows": [
                {"label": "vlm (60 calls)", "sr": p_vlm60.get("vlm", {}).get("sr"), "spl": p_vlm60.get("vlm", {}).get("spl"), "cost": p_vlm60.get("vlm", {}).get("cost_usd"), "far5": None},
                {"label": "vlm_map (60 calls)", "sr": p_vlm60.get("vlm_map", {}).get("sr"), "spl": p_vlm60.get("vlm_map", {}).get("spl"), "cost": p_vlm60.get("vlm_map", {}).get("cost_usd"), "far5": None},
                {"label": "vlm (20 calls)", "sr": p_vlm20.get("vlm", {}).get("sr"), "spl": p_vlm20.get("vlm", {}).get("spl"), "cost": p_vlm20.get("vlm", {}).get("cost_usd"), "far5": [far5_vlm_ok, len(far5_keys)]},
                {"label": "vlm_map (20 calls)", "sr": p_vlm20.get("vlm_map", {}).get("sr"), "spl": p_vlm20.get("vlm_map", {}).get("spl"), "cost": p_vlm20.get("vlm_map", {}).get("cost_usd"), "far5": [far5_vm_ok, len(far5_keys)]},
            ],
        },
        "goat_far10": {
            "modes": sim["goat_far10_b2"]["modes"],
            "paired_n": len(f10_common),
            "vlm_map_only": f10_vm_only,
            "vlm_only": f10_v_only,
            "p_value": round(exact_binom_two_sided(f10_vm_only, f10_vm_only + f10_v_only), 4),
        },
        "r2r_floors_paired": floors_paired,
        "mujoco_cross": {
            "matrix": [
                {"planner": "Claude", "annotator": "Claude", **mj_stat(mj_cc["landmark"]), "note": "Matched flagship baseline"},
                {"planner": "Claude", "annotator": "Gemini", **mj_stat(mj_cg["landmark"]), "note": "Cross-annotator transfer (maps transfer cleanly)"},
                {"planner": "Gemini", "annotator": "Gemini", **mj_stat(mj_gg["landmark"]), "note": "Weaker planner limits execution"},
                {"planner": "Gemini", "annotator": "Claude", **mj_stat(mj_gc["landmark"]), "note": "Planner reasoning is the bottleneck, not map quality"},
            ],
            "unstick": [
                {"mode": "landmark (with unstick)", **mj_stat(mj_cc["landmark"]), "med_time_s": 181.6},
                {"mode": "landmark_nounstick", **mj_stat(mj_cc["landmark_nounstick"]), "med_time_s": 183.5},
            ],
        },
    }

    # 6. Real robot 52 paired + O2/I2 extended evaluation
    real_data = build_real_robot_data(
        R, args.real_dir, os.path.join(S, "assets/real_frames"),
        vlm_map_csv=args.vlm_map_csv, vlm_csv=args.vlm_csv,
    )

    # 7. Inventory of currently present videos/ MP4s (avoids 404 probes in browser)
    avail_videos = sorted(
        f"videos/{os.path.basename(p)}"
        for p in glob(os.path.join(S, "videos/*.mp4"))
    )

    site_data = {
        "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
        "available_videos": avail_videos,
        "sim": sim,
        "ablations": ablations,
        "goat_deep": goat_deep,
        "localization": loc_list,
        "mujoco": mujoco,
        "map_samples": map_samples,
        "real_robot": real_data,
    }

    with open(os.path.join(S, "assets/js/site-data.js"), "w") as f:
        f.write("// Auto-generated by scripts/build_site_data.py — do not hand-edit metrics.\n")
        f.write("window.ROBONAV_DATA = ")
        json.dump(site_data, f, separators=(",", ":"))
        f.write(";\n")

    with open(os.path.join(S, "assets/js/goat-goals.js"), "w") as f:
        f.write("// Auto-generated 36-house, 360-episode, 2,669-goal GOAT-Bench val_unseen explorer index.\n")
        f.write("window.GOAT_GOALS = ")
        json.dump(goat_goals, f, separators=(",", ":"))
        f.write(";\n")

    sz1 = os.path.getsize(os.path.join(S, "assets/js/site-data.js")) / 1024
    sz2 = os.path.getsize(os.path.join(S, "assets/js/goat-goals.js")) / 1024
    n_frames = len(glob(os.path.join(S, "assets/real_frames/*.jpg")))
    print(f"Wrote assets/js/site-data.js ({sz1:.1f} KB), assets/js/goat-goals.js ({sz2:.1f} KB), {n_frames} real frames.")
    print("GOAT deep:", goat_deep["n_text_subtasks"], "text /", goat_deep["n_image_skipped"], "skipped / cost $", goat_deep["planner_cost_usd"])
    print("Real summary:", [(x["mode"], x["sr_1_0_n"], x["sr_1_5_n"], x["sr_2_0_n"], x["median_dist_m"]) for x in real_data["summary"]])


if __name__ == "__main__":
    main()
