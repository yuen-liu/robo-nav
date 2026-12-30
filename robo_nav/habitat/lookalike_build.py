"""
Build the MP3D Instance-Disambiguation ("Lookalike / Near-Miss") benchmark (`evals/mp3d_lookalike`).

Tests whether storing a reference walkthrough photo with each landmark (`vlm_map_photo`,
`landmark_vlm_photo`) prevents stopping at a wrong lookalike instance of the same category.

Two-stage pipeline (matching the two conda/venv environments in this repo):
  Stage 1 (`--render`, run in `micromamba run -n habitat`):
    - Scans MP3D ObjectNav v1 val scenes overlapping `evals/rxr/maps`.
    - Finds multi-instance categories (>=2 same-floor instances >=3.5 m apart).
    - Matches candidate target instances to a landmark in `landmark_map.json` whose median
      tour frame (`LandmarkPhotoStore` `max_photos=1` index) is geodesically close (<3.5 m,
      preventing through-wall matches) and faces the object (<=45 deg).
    - Picks a distractor-first start pose on the same floor: a same-category distractor is
      strictly closer than the true target (`geo(start, dis) < geo(start, tgt) - 3.5 m`).
    - Renders fresh Habitat views of target and distractor and saves `candidates.json`.

  Stage 2 (`--caption`, run in `LightNav-0/.venv` with `ROBO_NAV_ENV_FILE`):
    - Shows the VLM ONLY 3 images (target render, distractor render, landmark's median tour
      photo) -- NEVER `landmark_map.md` or landmark text -- to verify visibility/distinctness
      and write a natural, GOAT-Bench-style 1-sentence referring expression `"Find the ..."`.
    - Checks offline whether `landmark_map.md` alone already mentions the distinguishing cues
      (`map_text_ambiguous`), and freezes a stratified balanced manifest (`episodes.json`).
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
import gzip
import json
import math
import os
from pathlib import Path
import random
from typing import Dict, List, Optional, Tuple

DATA_DEFAULT = os.path.expanduser(os.environ.get("ROBO_NAV_DATA", "~/robonav/data"))
MAPS_DEFAULT = "evals/rxr/maps"

# Furniture / fixtures / prominent objects (excludes tiny/ambiguous clutter like cushion/towel/clothes).
CAT_SYNONYMS: Dict[str, Tuple[str, ...]] = {
    "bed": ("bed", "bunk", "mattress", "headboard"),
    "sofa": ("sofa", "couch", "loveseat", "sectional", "futon"),
    "chair": ("chair", "armchair", "recliner", "rocker"),
    "table": ("table", "desk", "island", "nightstand", "console"),
    "fireplace": ("fireplace", "hearth", "mantel"),
    "bathtub": ("bathtub", "tub"),
    "shower": ("shower",),
    "sink": ("sink", "vanity", "basin"),
    "toilet": ("toilet",),
    "chest_of_drawers": ("dresser", "chest", "drawers", "nightstand", "bureau"),
    "tv_monitor": ("tv", "television", "monitor", "screen"),
    "cabinet": ("cabinet", "cupboard", "wardrobe", "closet", "sideboard", "hutch", "bookcase", "shelf"),
    "counter": ("counter", "countertop", "bar", "island", "vanity"),
    "plant": ("plant", "potted", "tree", "fern", "palm", "planter"),
    "picture": ("painting", "picture", "print", "art", "artwork", "frame", "portrait", "mural", "poster", "photo"),
    "seating": ("bench", "seat", "seating", "sofa", "chair", "pew", "banquette"),
    "stool": ("stool", "ottoman", "pouf", "footstool"),
}


def _dist3(a: List[float], b: List[float]) -> float:
    return math.sqrt(sum((x - y) ** 2 for x, y in zip(a, b)))


def _vp_positions(goal: dict) -> List[List[float]]:
    return [(vp.get("agent_state") or vp)["position"] for vp in goal.get("view_points", [])]


def _yaw_toward(src: List[float], dst: List[float]) -> float:
    # Habitat forward is -Z, yaw is CCW about +Y: forward = (-sin(yaw), 0, -cos(yaw)).
    return math.atan2(-(dst[0] - src[0]), -(dst[2] - src[2]))


def _quat_xyzw_from_yaw(yaw: float) -> List[float]:
    return [0.0, round(math.sin(yaw / 2.0), 6), 0.0, round(math.cos(yaw / 2.0), 6)]


def _mentions_category(text: str, cat: str) -> bool:
    low = text.lower()
    return any(tok in low for tok in CAT_SYNONYMS.get(cat, (cat.replace("_", " "),)))


def _geodesic(sim, src, targets) -> float:
    import habitat_sim
    import numpy as np
    if not targets:
        return math.inf
    path = habitat_sim.MultiGoalShortestPath()
    path.requested_start = np.asarray(src, dtype=np.float32)
    path.requested_ends = [np.asarray(t, dtype=np.float32) for t in targets]
    return float(path.geodesic_distance) if sim.pathfinder.find_path(path) else math.inf


def _render_view(sim, pos: List[float], target_pos: List[float], out_path: Path) -> None:
    import habitat_sim
    from habitat_sim.utils.common import quat_from_angle_axis
    import numpy as np
    from PIL import Image

    yaw = _yaw_toward(pos, target_pos)
    st = habitat_sim.AgentState()
    st.position = np.asarray(pos, dtype=np.float32)
    st.rotation = quat_from_angle_axis(float(yaw), np.array([0.0, 1.0, 0.0]))
    sim.get_agent(0).set_state(st)
    rgb = sim.get_sensor_observations()["rgb"][..., :3]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(rgb).save(out_path, quality=90)


def _pick_best_viewpoint(goal: dict, ideal_dist: float = 1.8) -> List[float]:
    gpos = goal["position"]
    vps = _vp_positions(goal)
    best_vp = min(vps, key=lambda p: abs(math.hypot(gpos[0] - p[0], gpos[2] - p[2]) - ideal_dist))
    return [float(x) for x in best_vp]


def stage_render(args) -> None:
    import habitat_sim
    import numpy as np

    data = Path(os.path.expanduser(args.data))
    maps_dir = Path(args.maps)
    obj_dir = data / "datasets/objectnav/mp3d/v1/val/content"
    tour_dir = data / "vlnce_tours"
    out_dir = Path(args.out_dir)
    img_dir = out_dir / "renders"
    img_dir.mkdir(parents=True, exist_ok=True)

    rng = random.Random(args.seed)
    all_cands: List[dict] = []
    cid = 0

    for gz_path in sorted(obj_dir.glob("*.json.gz")):
        scene = gz_path.name.replace(".json.gz", "")
        if args.scenes and scene not in args.scenes:
            continue
        lm_path = maps_dir / scene / "landmark_map.json"
        poses_path = tour_dir / scene / "poses.json"
        frames_dir = tour_dir / scene / "frames"
        if not (lm_path.exists() and poses_path.exists() and frames_dir.is_dir()):
            continue

        with gzip.open(gz_path, "rt") as f:
            obj = json.load(f)
        poses = json.loads(poses_path.read_text())
        frame_files = sorted(
            str(p) for p in frames_dir.iterdir() if p.suffix.lower() in (".jpg", ".jpeg", ".png")
        )
        lm_data = json.loads(lm_path.read_text())
        n_kf = int((lm_data.get("source") or {}).get("n_keyframes") or 0)
        every = max(1, round((len(frame_files) - 1) / (n_kf - 1))) if frame_files and n_kf > 1 else 10

        lm_entries = []
        for lm in lm_data.get("landmarks") or []:
            ks = sorted({int(k) for k in (lm.get("seen_at") or [])})
            if not ks:
                continue
            med_k = ks[len(ks) // 2]
            fidx = min(max(0, med_k * every), len(poses) - 1, len(frame_files) - 1)
            lm_entries.append({
                "name": lm["name"],
                "description": lm.get("description", ""),
                "med_k": med_k,
                "fidx": fidx,
                "pose": poses[fidx],
                "frame_path": frame_files[fidx],
            })

        # Load Habitat sim for geodesic checks & rendering
        scene_rel = f"mp3d/{scene}/{scene}.glb"
        sim_cfg = habitat_sim.SimulatorConfiguration()
        sim_cfg.scene_id = str(data / "scene_datasets" / scene_rel)
        sim_cfg.enable_physics = False
        sim_cfg.gpu_device_id = args.gpu
        rgb = habitat_sim.CameraSensorSpec()
        rgb.uuid = "rgb"
        rgb.sensor_type = habitat_sim.SensorType.COLOR
        rgb.resolution = [360, 480]
        rgb.position = [0.0, 0.88, 0.0]
        rgb.hfov = 95.0
        agent_cfg = habitat_sim.agent.AgentConfiguration(height=0.88, radius=0.18, sensor_specifications=[rgb])
        sim = habitat_sim.Simulator(habitat_sim.Configuration(sim_cfg, [agent_cfg]))
        pf = sim.pathfinder

        # Candidate start points: subsample tour poses + random navmesh points
        pool_starts = []
        for lp in poses[::5]:
            sp = pf.snap_point(np.asarray(lp[:3], dtype=np.float32))
            if pf.is_navigable(sp):
                pool_starts.append([float(sp[0]), float(sp[1]), float(sp[2])])

        scene_cands: List[dict] = []
        for key, insts in sorted(obj["goals_by_category"].items()):
            cat = key.split(".glb_", 1)[1]
            if cat not in CAT_SYNONYMS or len(insts) < 2:
                continue
            valid_insts = [g for g in insts if g.get("view_points")]
            if len(valid_insts) < 2:
                continue

            for g_tgt in valid_insts:
                t_pos = g_tgt["position"]
                t_vps = _vp_positions(g_tgt)
                # Find best landmark whose median tour frame is geodesically close and faces target
                best_lm = None
                for lm in lm_entries:
                    px, py, pz, ph = lm["pose"]
                    dx, dy, dz = t_pos[0] - px, t_pos[1] - (py + 0.88), t_pos[2] - pz
                    horiz = math.hypot(dx, dz)
                    if horiz < 0.6 or horiz > 4.2 or abs(dy) > 1.4:
                        continue
                    fx, fz = -math.sin(ph), -math.cos(ph)
                    ang = math.degrees(math.acos(max(-1.0, min(1.0, (dx * fx + dz * fz) / horiz))))
                    if ang > 42.0:
                        continue
                    g_cam = _geodesic(sim, [px, py, pz], t_vps[:40])
                    if not math.isfinite(g_cam) or g_cam > 3.5:
                        continue
                    mentions = _mentions_category(lm["name"] + " " + lm["description"], cat)
                    # Strong preference for landmarks that actually name/describe the category
                    rank = (0 if mentions else 1, g_cam + ang / 45.0)
                    if best_lm is None or rank < best_lm[0]:
                        best_lm = (rank, lm, mentions, round(g_cam, 2), round(ang, 1))
                if best_lm is None:
                    continue
                _, lm_tgt, mentions_cat, cam_geo, cam_ang = best_lm

                # Gather same-floor distractors >= 3.5 m away
                distractors = []
                for g_dis in valid_insts:
                    if g_dis["object_id"] == g_tgt["object_id"]:
                        continue
                    if _dist3(g_dis["position"], t_pos) < 3.5:
                        continue
                    if abs(g_dis["position"][1] - t_pos[1]) > 1.6:
                        continue
                    d_vps = _vp_positions(g_dis)
                    g_td = _geodesic(sim, t_vps[0], d_vps[:30])
                    if not math.isfinite(g_td) or g_td < 4.5 or g_td > 26.0:
                        continue
                    distractors.append((g_dis, d_vps, g_td))
                if not distractors:
                    continue

                # Sort distractors preferring distinct room & mid-range distance (6-16 m)
                distractors.sort(key=lambda x: (0 if x[0].get("room_id") != g_tgt.get("room_id") else 1, abs(x[2] - 10.0)))
                chosen_start = None
                chosen_dis = None
                chosen_stats = None
                for g_dis, d_vps, g_td in distractors[:3]:
                    d_pos = g_dis["position"]
                    # Filter pool_starts on same floor near g_dis
                    near = [
                        sp for sp in pool_starts
                        if abs(sp[1] - t_pos[1]) <= 1.6
                        and 1.2 <= math.hypot(sp[0] - d_pos[0], sp[2] - d_pos[2]) <= 6.5
                        and math.hypot(sp[0] - t_pos[0], sp[2] - t_pos[2]) >= 4.5
                    ]
                    rng.shuffle(near)
                    for sp in near[:35]:
                        gd = _geodesic(sim, sp, d_vps[:30])
                        if not (1.2 <= gd <= 5.5):
                            continue
                        gt = _geodesic(sim, sp, t_vps[:30])
                        if not (5.5 <= gt <= 22.0):
                            continue
                        if gd > gt - 3.5:
                            continue
                        # Ensure no distractor is closer than 0.8 m (don't spawn inside distractor)
                        min_d_all = gd
                        for od, ovps, _ in distractors:
                            if od["object_id"] == g_dis["object_id"]:
                                continue
                            ogd = _geodesic(sim, sp, ovps[:15])
                            min_d_all = min(min_d_all, ogd)
                        if min_d_all < 0.8:
                            continue
                        # Prefer ~2.5 m from distractor and ~10-14 m from target
                        score = abs(gd - 2.5) + 0.3 * abs(gt - 11.0)
                        if chosen_stats is None or score < chosen_stats[0]:
                            chosen_start = sp
                            chosen_dis = g_dis
                            chosen_stats = (score, round(gd, 2), round(gt, 2))
                    if chosen_start is not None:
                        break
                if chosen_start is None or chosen_dis is None:
                    continue

                # Face roughly toward the distractor from start so the robot sees it right away
                yaw = _yaw_toward(chosen_start, chosen_dis["position"]) + rng.uniform(-0.25, 0.25)
                # Store compact list of all same-category distractors >= 3.0 m away (for wrong-instance scoring)
                all_dis_meta = []
                for g_d in valid_insts:
                    if g_d["object_id"] == g_tgt["object_id"]:
                        continue
                    if _dist3(g_d["position"], t_pos) < 3.0:
                        continue
                    vps_d = _vp_positions(g_d)
                    step = max(1, len(vps_d) // 25)
                    all_dis_meta.append({
                        "object_id": g_d["object_id"],
                        "position": [round(float(x), 4) for x in g_d["position"]],
                        "room_name": g_d.get("room_name", ""),
                        "view_points": [[round(float(x), 4) for x in vp] for vp in vps_d[::step][:25]],
                    })

                scene_cands.append({
                    "scene": scene,
                    "scene_id": scene_rel,
                    "category": cat,
                    "target_oid": g_tgt["object_id"],
                    "target_position": [round(float(x), 4) for x in t_pos],
                    "target_room_name": g_tgt.get("room_name", ""),
                    "distractor_oid": chosen_dis["object_id"],
                    "distractor_position": [round(float(x), 4) for x in chosen_dis["position"]],
                    "distractor_room_name": chosen_dis.get("room_name", ""),
                    "all_distractors": all_dis_meta,
                    "n_same_cat_in_scene": len(valid_insts),
                    "landmark_name": lm_tgt["name"],
                    "landmark_mentions_cat": mentions_cat,
                    "landmark_med_k": lm_tgt["med_k"],
                    "landmark_fidx": lm_tgt["fidx"],
                    "tour_photo_path": lm_tgt["frame_path"],
                    "cam_geo_m": cam_geo,
                    "cam_ang_deg": cam_ang,
                    "start_position": [round(float(x), 4) for x in chosen_start],
                    "start_rotation": _quat_xyzw_from_yaw(yaw),
                    "start_yaw": round(float(yaw), 4),
                    "start_to_distractor_m": chosen_stats[1],
                    "start_to_target_m": chosen_stats[2],
                    "_tgt_vp": _pick_best_viewpoint(g_tgt),
                    "_dis_vp": _pick_best_viewpoint(chosen_dis),
                })

        # Keep up to max_per_scene diverse candidates per scene (prefer mentions_cat, distinct cats)
        scene_cands.sort(key=lambda c: (0 if c["landmark_mentions_cat"] else 1, c["cam_geo_m"]))
        kept_scene: List[dict] = []
        cat_counts: Dict[str, int] = defaultdict(int)
        for c in scene_cands:
            if cat_counts[c["category"]] >= args.max_per_cat_scene:
                continue
            if any(_dist3(c["target_position"], k["target_position"]) < 2.0 and c["category"] == k["category"] for k in kept_scene):
                continue
            c["candidate_id"] = cid
            tgt_img = img_dir / f"c{cid:04d}_{scene}_tgt.jpg"
            dis_img = img_dir / f"c{cid:04d}_{scene}_dis.jpg"
            _render_view(sim, c.pop("_tgt_vp"), c["target_position"], tgt_img)
            _render_view(sim, c.pop("_dis_vp"), c["distractor_position"], dis_img)
            c["target_render_path"] = str(tgt_img)
            c["distractor_render_path"] = str(dis_img)
            kept_scene.append(c)
            cat_counts[c["category"]] += 1
            cid += 1
            if len(kept_scene) >= args.max_per_scene:
                break

        sim.close()
        all_cands.extend(kept_scene)
        n_ment = sum(1 for c in kept_scene if c["landmark_mentions_cat"])
        print(f"[{scene}] kept {len(kept_scene)}/{len(scene_cands)} candidates (mentions_cat={n_ment})", flush=True)

    cand_path = out_dir / "candidates.json"
    cand_path.write_text(json.dumps(all_cands, indent=1))
    print(f"Wrote {len(all_cands)} candidates to {cand_path}")


def stage_caption(args) -> None:
    from PIL import Image
    import io
    from robo_nav.claude import ask_json, client as make_client, image_block, obj_schema, usage_summary

    def load_jpg(path: str, max_w: int = 640) -> bytes:
        im = Image.open(path).convert("RGB")
        if im.width > max_w:
            im = im.resize((max_w, round(im.height * max_w / im.width)))
        buf = io.BytesIO()
        im.save(buf, format="JPEG", quality=88)
        return buf.getvalue()

    cand_path = Path(args.out_dir) / "candidates.json"
    cands = json.loads(cand_path.read_text())
    maps_dir = Path(args.maps)
    map_texts = {}
    for sc_dir in maps_dir.iterdir():
        mp = sc_dir / "landmark_map.md"
        if mp.exists():
            map_texts[sc_dir.name] = mp.read_text()

    schema = obj_schema({
        "target_visible_in_render": {"type": "boolean", "description": "True if the target category object is clearly visible and unobstructed in Image 1."},
        "distractor_visible_in_render": {"type": "boolean", "description": "True if a same-category distractor object is clearly visible in Image 2."},
        "target_visible_in_tour_photo": {"type": "boolean", "description": "True if the EXACT SAME object instance from Image 1 is clearly visible in Image 3 (the wider walkthrough photo, possibly from a different angle/distance)."},
        "is_same_instance": {"type": "boolean", "description": "True if Image 1 and Image 2 appear to show the exact same physical object instance (should be False for a valid distractor pair)."},
        "confusability": {"type": "string", "enum": ["high", "medium", "low"], "description": "high = similar-looking or easy to confuse in a text summary (e.g. two beds/sinks/chairs/tables/cabinets/paintings of similar style or color); medium = same category with noticeable visual differences; low = totally different/unmistakable."},
        "distinguishable_visually": {"type": "boolean", "description": "True if a concise visual description grounded in BOTH Image 1 and Image 3 cleanly separates Image 1's object from Image 2's object."},
        "lang_desc": {"type": "string", "description": "One concise, natural GOAT-Bench-style instruction starting with 'Find the <category>...' describing ONLY visual appearance visible in BOTH Image 1 and Image 3 (color, material, pattern, shape, style, immediate adjacent object) so a person looking at Image 2 knows it is NOT the target, while looking at Image 1/3 matches it. Do NOT mention images, photos, cameras, or room numbers."},
        "distinguishing_cue": {"type": "string", "description": "2-5 word summary of the key visual cue distinguishing Image 1 from Image 2 (e.g. 'striped blue pillow', 'curved white pedestal')."},
        "reject_reason": {"type": "string", "description": "Brief reason if any visibility/distinctness check fails, else ''."},
    })

    audit_schema = obj_schema({
        "map_text_identifies_target": {"type": "boolean", "description": "True if reading ONLY the text landmark map (no photos) unambiguously reveals which exact landmark matches the specific visual cue in the goal description."},
        "reason": {"type": "string", "description": "Short 1-sentence justification."},
    })

    sys_prompt = [{"type": "text", "text": (
        "You curate an indoor visual-navigation benchmark that tests whether a robot can avoid stopping "
        "at a wrong lookalike object of the same category. Be strict: reject blurry, occluded, partial, "
        "or ambiguous matches where you are not confident Image 3 shows the exact same physical object "
        "as Image 1. Write natural, concise human-sounding referring expressions (1 sentence, <=25 words) "
        "describing visual details clearly visible in BOTH Image 1 and Image 3. Focus on appearance cues "
        "(color, pattern, material, finish, shape, trim, immediate neighbor) rather than architectural "
        "layout or room labels."
    )}]

    cl = make_client()
    all_usage: List[dict] = []

    def process_one(c: dict) -> dict:
        cat_txt = c["category"].replace("_", " ")
        content = [
            {"type": "text", "text": f"Target category: '{cat_txt}'.\nImage 1 (close-up view of the TARGET {cat_txt}):"},
            image_block(load_jpg(c["target_render_path"])),
            {"type": "text", "text": f"Image 2 (close-up view of a DIFFERENT DISTRACTOR {cat_txt} in another part of the same house):"},
            image_block(load_jpg(c["distractor_render_path"])),
            {"type": "text", "text": "Image 3 (wider walkthrough tour photo taken earlier; check if the EXACT same object from Image 1 appears here):"},
            image_block(load_jpg(c["tour_photo_path"])),
            {"type": "text", "text": "Evaluate visibility, confirm Image 1 and Image 3 show the exact same instance while Image 2 is a different instance, and write `lang_desc`."},
        ]
        u: List[dict] = []
        res = ask_json(cl, content, schema, sys_prompt, 4000, "low", usage=u)
        out = dict(c)
        out["vlm_check"] = res
        ok = (
            res["target_visible_in_render"]
            and res["distractor_visible_in_render"]
            and res["target_visible_in_tour_photo"]
            and (not res["is_same_instance"])
            and res["distinguishable_visually"]
            and bool(res["lang_desc"].strip())
        )
        out["accepted"] = ok
        out["lang_desc"] = res["lang_desc"].strip()
        out["confusability"] = res["confusability"]
        out["distinguishing_cue"] = res["distinguishing_cue"].strip()
        if ok and c["scene"] in map_texts:
            au = ask_json(
                cl,
                [{"type": "text", "text": (
                    f"Goal: {out['lang_desc']}\nKey cue: {out['distinguishing_cue']}\n\n"
                    f"Text landmark map:\n{map_texts[c['scene']]}\n\n"
                    "Without seeing any photos, does this text map explicitly contain the key visual cue "
                    "and unambiguously identify one specific landmark as the target?"
                )}],
                audit_schema,
                [{"type": "text", "text": "Be strict: answer True only if the distinguishing visual detail is explicitly stated in the text map for a single landmark."}],
                1500, "low", usage=u,
            )
            out["map_text_identifies_target"] = bool(au["map_text_identifies_target"])
            out["map_text_audit_reason"] = au["reason"]
        return out, u

    checked: List[dict] = []
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(process_one, c) for c in cands]
        for fut in as_completed(futs):
            try:
                rec, u = fut.result()
                checked.append(rec)
                all_usage.extend(u)
            except Exception as exc:
                print(f"WARN candidate failed: {exc}", flush=True)

    checked.sort(key=lambda x: x["candidate_id"])
    (Path(args.out_dir) / "candidates_checked.json").write_text(json.dumps(checked, indent=1))

    accepted = [c for c in checked if c["accepted"]]
    # Prefer: (1) map_text_identifies_target == False (photo genuinely adds distinguishing info!),
    # (2) landmark_mentions_cat == True (agent knows which landmark photo to query),
    # (3) high confusability > medium > low, (4) smaller cam_geo_m.
    conf_rank = {"high": 0, "medium": 1, "low": 2}
    by_scene: Dict[str, List[dict]] = defaultdict(list)
    for c in accepted:
        by_scene[c["scene"]].append(c)

    selected: List[dict] = []
    # First pass: round-robin up to target_n across scenes so all 11 scenes are represented
    for sc, items in by_scene.items():
        items.sort(key=lambda c: (
            0 if not c.get("map_text_identifies_target", False) else 1,
            0 if c["landmark_mentions_cat"] else 1,
            conf_rank.get(c["confusability"], 2),
            c["cam_geo_m"],
        ))

    used_target_oids = set()
    scene_cat_cnt: Dict[Tuple[str, str], int] = defaultdict(int)
    scene_cnt: Dict[str, int] = defaultdict(int)
    scenes_sorted = sorted(by_scene.keys())
    progress = True
    while len(selected) < args.target_n and progress:
        progress = False
        for sc in scenes_sorted:
            if len(selected) >= args.target_n:
                break
            if scene_cnt[sc] >= args.cap_per_scene:
                continue
            for c in by_scene[sc]:
                key_oid = (sc, c["target_oid"])
                if key_oid in used_target_oids:
                    continue
                if scene_cat_cnt[(sc, c["category"])] >= 2:
                    continue
                selected.append(c)
                used_target_oids.add(key_oid)
                scene_cat_cnt[(sc, c["category"])] += 1
                scene_cnt[sc] += 1
                progress = True
                break

    # Sort scene-by-scene so serve_shared loads each MP3D scene exactly once!
    selected.sort(key=lambda c: (c["scene"], c["candidate_id"]))
    episodes = []
    for idx, c in enumerate(selected):
        episodes.append({
            "index": idx,
            "episode_id": f"lookalike_{idx:03d}_{c['scene']}_{c['target_oid']}",
            "scene": c["scene"],
            "scene_id": c["scene_id"],
            "category": c["category"],
            "target_oid": c["target_oid"],
            "target_position": c["target_position"],
            "target_room_name": c["target_room_name"],
            "distractor_oid": c["distractor_oid"],
            "distractor_position": c["distractor_position"],
            "distractor_room_name": c["distractor_room_name"],
            "all_distractors": c["all_distractors"],
            "n_same_cat_in_scene": c["n_same_cat_in_scene"],
            "landmark_name": c["landmark_name"],
            "landmark_mentions_cat": c["landmark_mentions_cat"],
            "landmark_med_k": c["landmark_med_k"],
            "start_position": c["start_position"],
            "start_rotation": c["start_rotation"],
            "start_yaw": c["start_yaw"],
            "start_to_distractor_m": c["start_to_distractor_m"],
            "start_to_target_m": c["start_to_target_m"],
            "lang_desc": c["lang_desc"],
            "distinguishing_cue": c["distinguishing_cue"],
            "confusability": c["confusability"],
            "map_text_identifies_target": c.get("map_text_identifies_target", False),
            "map_text_audit_reason": c.get("map_text_audit_reason", ""),
        })

    manifest_path = Path(args.manifest_out)
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(episodes, indent=1))

    us = usage_summary(all_usage)
    n_amb = sum(1 for e in episodes if not e["map_text_identifies_target"])
    n_ment = sum(1 for e in episodes if e["landmark_mentions_cat"])
    n_hi = sum(1 for e in episodes if e["confusability"] == "high")
    n_med = sum(1 for e in episodes if e["confusability"] == "medium")
    print(f"\nChecked {len(checked)} -> accepted {len(accepted)} -> selected {len(episodes)} across {len(scene_cnt)} scenes")
    print(f"  text_ambiguous={n_amb}/{len(episodes)}, landmark_mentions_cat={n_ment}/{len(episodes)}, confusability: high={n_hi}, med={n_med}, low={len(episodes)-n_hi-n_med}")
    print(f"  per-scene: {dict(sorted(scene_cnt.items()))}")
    print(f"  captioning cost: ${us.get('cost_usd', 0.0):.3f} ({us.get('calls', 0)} calls)")
    print(f"  manifest: {manifest_path}")


def main() -> None:
    p = argparse.ArgumentParser(description="Build MP3D Lookalike Instance-Disambiguation benchmark")
    p.add_argument("--stage", required=True, choices=["render", "caption"])
    p.add_argument("--data", default=DATA_DEFAULT)
    p.add_argument("--maps", default=MAPS_DEFAULT)
    p.add_argument("--out_dir", default="sim_data/mp3d_lookalike/build")
    p.add_argument("--manifest_out", default="evals/mp3d_lookalike/episodes.json")
    p.add_argument("--gpu", type=int, default=0)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--scenes", nargs="*", default=None)
    p.add_argument("--max_per_scene", type=int, default=18)
    p.add_argument("--max_per_cat_scene", type=int, default=3)
    p.add_argument("--target_n", type=int, default=60)
    p.add_argument("--cap_per_scene", type=int, default=8)
    p.add_argument("--workers", type=int, default=8)
    args = p.parse_args()
    if args.stage == "render":
        stage_render(args)
    else:
        stage_caption(args)


if __name__ == "__main__":
    main()
