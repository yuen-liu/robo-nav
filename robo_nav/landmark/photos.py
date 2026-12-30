"""
Landmark reference-photo store for visual memory lookup (`vlm_map_photo`).

Maps each landmark in `<map_dir>/landmark_map.json` to its stored walkthrough keyframe(s) from:
  1. `<map_dir>/keyframes/k{k:04d}.jpg` (output of `robo_nav.landmark.annotate`, incl. real-robot tours), or
  2. `<tours_dir>/<scene>/frames/` (or `landmark_map.json["source"]["frames"]`) sampled at `k * every`.

Used by `robo_nav.habitat.goat_nav` (`--modes vlm_map_photo`) so a robot-use agent can call
`view_landmark` on demand (0 robot steps) to visually disambiguate landmarks or lookalike goals.
"""

from __future__ import annotations

import io
import json
import os
import re
from glob import glob
from typing import Dict, List, Optional, Tuple

from PIL import Image

_TOKEN_RE = re.compile(r"[a-z0-9]+")


def _tokens(text: str) -> set:
    return set(_TOKEN_RE.findall(text.lower()))


def _load_jpeg(path: str, max_width: int = 768) -> bytes:
    img = Image.open(path).convert("RGB")
    if img.width > max_width:
        img = img.resize((max_width, round(img.height * max_width / img.width)))
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=88)
    return buf.getvalue()


class LandmarkPhotoStore:
    """Resolve landmark names from `landmark_map.json` to representative walkthrough tour photos."""

    def __init__(self, map_dir: str, tours_dir: Optional[str] = None, every: Optional[int] = None):
        self.map_dir = os.path.expanduser(map_dir)
        self.scene = os.path.basename(os.path.normpath(self.map_dir))
        with open(os.path.join(self.map_dir, "landmark_map.json")) as f:
            data = json.load(f)

        self.landmarks: List[Dict] = list(data.get("landmarks") or [])
        self._by_lower: Dict[str, Dict] = {lm["name"].strip().lower(): lm for lm in self.landmarks if lm.get("name")}
        self._keyframes_dir = os.path.join(self.map_dir, "keyframes")
        self._has_keyframes = os.path.isdir(self._keyframes_dir) and any(
            glob(os.path.join(self._keyframes_dir, "k*.jpg"))
        )

        # Fallback: original tour frames directory (e.g. ~/robonav/data/vlnce_tours/<scene>/frames)
        self._tour_frames: List[str] = []
        source = data.get("source") or {}
        candidates = []
        if tours_dir:
            candidates.append(os.path.join(os.path.expanduser(tours_dir), self.scene, "frames"))
            candidates.append(os.path.expanduser(tours_dir))
        if source.get("frames"):
            candidates.append(os.path.expanduser(source["frames"]))
        for c in candidates:
            if c and os.path.isdir(c):
                files = sorted(
                    p for p in glob(os.path.join(c, "*"))
                    if p.lower().endswith((".jpg", ".jpeg", ".png"))
                )
                if files:
                    self._tour_frames = files
                    break

        if every is not None:
            self.every = int(every)
        else:
            n_kf = int(source.get("n_keyframes") or 0)
            if self._tour_frames and n_kf > 1:
                self.every = max(1, round((len(self._tour_frames) - 1) / (n_kf - 1)))
            else:
                self.every = 10

    def available_names(self) -> List[str]:
        return [lm["name"] for lm in self.landmarks if lm.get("name")]

    def _frame_path(self, k: int) -> Optional[str]:
        if self._has_keyframes:
            p = os.path.join(self._keyframes_dir, f"k{k:04d}.jpg")
            if os.path.exists(p):
                return p
        if self._tour_frames:
            idx = min(max(0, k * self.every), len(self._tour_frames) - 1)
            return self._tour_frames[idx]
        return None

    def match(self, query: str) -> Optional[Dict]:
        """Match a landmark name by exact lowercase, substring, or token-overlap similarity."""
        q = (query or "").strip().lower()
        if not q:
            return None
        if q in self._by_lower:
            return self._by_lower[q]

        # Substring match (prefer smallest length delta so specific names win)
        subs = [
            (abs(len(name) - len(q)), lm)
            for name, lm in self._by_lower.items()
            if q in name or name in q
        ]
        if subs:
            subs.sort(key=lambda x: x[0])
            return subs[0][1]

        # Token Jaccard / recall overlap
        q_tok = _tokens(q)
        if not q_tok:
            return None
        best_score, best_lm = 0.0, None
        for name, lm in self._by_lower.items():
            n_tok = _tokens(name)
            if not n_tok:
                continue
            inter = len(q_tok & n_tok)
            if inter == 0:
                continue
            jacc = inter / len(q_tok | n_tok)
            if jacc > best_score:
                best_score, best_lm = jacc, lm
        return best_lm if best_score >= 0.34 else None

    def _pick_indices(self, seen_at: List[int], max_photos: int) -> List[int]:
        ks = sorted({int(k) for k in seen_at})
        if not ks:
            return []
        if max_photos <= 1 or len(ks) == 1:
            return [ks[len(ks) // 2]]  # median view avoids edge-of-frame glances
        if len(ks) <= max_photos:
            return ks
        return [ks[round(i * (len(ks) - 1) / (max_photos - 1))] for i in range(max_photos)]

    def lookup(self, query: str, max_photos: int = 1) -> Tuple[Optional[str], List[bytes], str]:
        """Return `(matched_name, [jpeg_bytes, ...], description_or_hint)`."""
        lm = self.match(query)
        if lm is None:
            sample = ", ".join(self.available_names()[:10])
            return None, [], f"no landmark matched {query!r}; pick an exact name from the map (e.g. {sample})"
        ks = self._pick_indices(lm.get("seen_at") or [], max_photos=max_photos)
        photos: List[bytes] = []
        for k in ks:
            p = self._frame_path(k)
            if p is not None:
                photos.append(_load_jpeg(p))
        if not photos:
            return lm["name"], [], f"no tour photo found on disk for landmark {lm['name']!r}"
        return lm["name"], photos, lm.get("description", "")
