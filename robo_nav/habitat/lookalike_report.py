"""Paired progress & wrong-instance lookalike analysis report for `mp3d_lookalike` runs."""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
import math
from pathlib import Path
from typing import Dict, List


def _is_stop(ended: str) -> bool:
    return ended in ("vlm_stop", "planner_arrived") or str(ended).startswith("planner_arrived+")


def load_runs(run_dir: Path) -> Dict[int, Dict[str, dict]]:
    by_ep: Dict[int, Dict[str, dict]] = defaultdict(dict)
    for f in sorted(run_dir.glob("ep*.json")):
        try:
            d = json.loads(f.read_text())
        except Exception:
            continue
        if d.get("ended") != "done" or not d.get("subtasks"):
            continue
        st = d["subtasks"][0]
        evs = [e for e in (d.get("log") or []) if e.get("event") == "photo"]
        dtg = float(st.get("distance_to_goal", math.inf))
        d_dtg = float(st.get("distractor_dtg_m", math.inf))
        ended = st.get("ended", "")
        stopped = _is_stop(ended)
        succ = bool(st.get("success"))
        by_ep[int(d["episode"])][d["mode"]] = {
            "scene": d.get("scene"),
            "cat": st.get("category"),
            "text": st.get("text"),
            "succ": succ,
            "succ_05": dtg < 0.5,
            "succ_10": dtg < 1.0,
            "spl": float(st.get("spl") or 0.0),
            "dtg": dtg,
            "d_dtg": d_dtg,
            "ended": ended,
            "stopped": stopped,
            "false_stop": (not succ) and stopped,
            "wrong_inst_10": (not succ) and stopped and d_dtg < 1.0 and d_dtg < dtg,
            "wrong_inst_05": (not succ) and stopped and d_dtg < 0.5 and d_dtg < dtg,
            "steps": int(st.get("steps") or 0),
            "cost": float((d.get("usage") or {}).get("cost_usd") or 0.0),
            "photo_lookups": int(d.get("photo_lookups") or 0),
            "photo_ok": sum(1 for e in evs if e.get("ok")),
            "photo_total": len(evs),
            "ambiguous": not bool(st.get("map_text_identifies_target", False)),
            "confusability": st.get("confusability") or "unknown",
        }
    return by_ep


def print_table(title: str, rows_by_mode: Dict[str, List[dict]]) -> None:
    print(f"\n=== {title} ===")
    print(
        f"{'Mode':<20} {'N':>4} {'SR@.25':>7} {'SR@.50':>7} {'SR@1.0':>7} {'SPL':>6} "
        f"{'FStop':>6} {'WrongInst<1m':>14} {'Photo/ep':>9} {'Cost':>8}"
    )
    print("-" * 98)
    for m, xs in rows_by_mode.items():
        if not xs:
            continue
        n = len(xs)
        sr25 = 100.0 * sum(x["succ"] for x in xs) / n
        sr50 = 100.0 * sum(x["succ_05"] for x in xs) / n
        sr10 = 100.0 * sum(x["succ_10"] for x in xs) / n
        spl = sum(x["spl"] for x in xs) / n
        fs = sum(x["false_stop"] for x in xs)
        wi = sum(x["wrong_inst_10"] for x in xs)
        fails = sum(not x["succ"] for x in xs)
        wi_str = f"{wi:2d}/{n:<2d} ({100*wi/fails:4.0f}%f)" if fails else " 0/0"
        pl = sum(x["photo_lookups"] for x in xs) / n
        cost = sum(x["cost"] for x in xs)
        print(
            f"{m:<20} {n:4d} {sr25:6.1f}% {sr50:6.1f}% {sr10:6.1f}% {spl:6.3f} "
            f"{fs:6d} {wi_str:>14} {pl:9.2f} ${cost:7.2f}"
        )


def print_pair(by_ep: Dict[int, Dict[str, dict]], m_base: str, m_photo: str) -> None:
    common = sorted(ep for ep, md in by_ep.items() if m_base in md and m_photo in md)
    if not common:
        return
    print_table(
        f"Paired {m_base} vs {m_photo} (n={len(common)})",
        {m_base: [by_ep[e][m_base] for e in common], m_photo: [by_ep[e][m_photo] for e in common]},
    )
    both_ok = sum(1 for e in common if by_ep[e][m_base]["succ"] and by_ep[e][m_photo]["succ"])
    p_only = sum(1 for e in common if (not by_ep[e][m_base]["succ"]) and by_ep[e][m_photo]["succ"])
    b_only = sum(1 for e in common if by_ep[e][m_base]["succ"] and (not by_ep[e][m_photo]["succ"]))
    both_fail = len(common) - both_ok - p_only - b_only
    p_ok = sum(by_ep[e][m_photo]["photo_ok"] for e in common)
    p_tot = sum(by_ep[e][m_photo]["photo_total"] for e in common)
    p_used = sum(1 for e in common if by_ep[e][m_photo]["photo_lookups"] > 0)
    print(f"  Contingency: both_ok={both_ok}, photo_only={p_only}, base_only={b_only}, both_fail={both_fail}")
    print(f"  Photo usage: {p_used}/{len(common)} eps called view_landmark ({p_ok}/{p_tot} ok)")

    # Stratified by text-ambiguous vs text-explicit
    for label, flag in [("text_ambiguous (photo adds cue)", True), ("text_explicit", False)]:
        sub = [e for e in common if by_ep[e][m_base]["ambiguous"] == flag]
        if not sub:
            continue
        sb = 100.0 * sum(by_ep[e][m_base]["succ"] for e in sub) / len(sub)
        sp = 100.0 * sum(by_ep[e][m_photo]["succ"] for e in sub) / len(sub)
        wb = sum(by_ep[e][m_base]["wrong_inst_10"] for e in sub)
        wp = sum(by_ep[e][m_photo]["wrong_inst_10"] for e in sub)
        print(f"  [{label}, n={len(sub)}] {m_base}: {sb:5.1f}% (wrong_inst={wb}) | {m_photo}: {sp:5.1f}% (wrong_inst={wp})")


def main() -> None:
    p = argparse.ArgumentParser(description="Report MP3D lookalike benchmark results")
    p.add_argument("--runs", required=True)
    args = p.parse_args()
    by_ep = load_runs(Path(args.runs))
    modes = sorted({m for md in by_ep.values() for m in md})
    if not modes:
        print(f"No completed episodes in {args.runs}")
        return
    print_table("All completed (unpaired)", {m: [md[m] for md in by_ep.values() if m in md] for m in modes})
    print_pair(by_ep, "vlm_map", "vlm_map_photo")
    print_pair(by_ep, "landmark_vlm", "landmark_vlm_photo")
    print_pair(by_ep, "landmark", "landmark_photo")


if __name__ == "__main__":
    main()
