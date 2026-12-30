import gzip
import json
import os
import tempfile
import unittest
from types import SimpleNamespace
from unittest import mock

import numpy as np
from PIL import Image

from robo_nav.habitat import goat_env, goat_nav
from robo_nav.landmark.photos import LandmarkPhotoStore


class TestLoadObjectNav(unittest.TestCase):
    def test_load_objectnav_mp3d_synthetic(self):
        with tempfile.TemporaryDirectory() as tmp:
            content_dir = os.path.join(tmp, "datasets/objectnav/mp3d/v1/val/content")
            os.makedirs(content_dir)
            payload = {
                "episodes": [
                    {
                        "episode_id": "0",
                        "scene_id": "mp3d/2azQ1b91cZZ/2azQ1b91cZZ.glb",
                        "start_position": [0.0, 0.0, 0.0],
                        "start_rotation": [0.0, 0.0, 0.0, 1.0],
                        "object_category": "chest_of_drawers",
                    }
                ],
                "goals_by_category": {
                    "2azQ1b91cZZ.glb_chest_of_drawers": [
                        {"object_id": 7, "view_points": [{"agent_state": {"position": [2.0, 0.0, 1.0]}}]}
                    ]
                },
            }
            with gzip.open(os.path.join(content_dir, "2azQ1b91cZZ.json.gz"), "wt") as f:
                json.dump(payload, f)

            eps = goat_env.load_objectnav("objectnav_mp3d", "val", data=tmp)
            self.assertEqual(len(eps), 1)
            ep = eps[0]
            self.assertEqual(ep["tasks"], [["chest_of_drawers", "object", None]])
            self.assertEqual(goat_env.subtask_text(ep, ep["tasks"][0]), "Find the chest of drawers.")
            vps = goat_env.view_points(goat_env.subtask_goals(ep, ep["tasks"][0]))
            self.assertEqual(vps, [[2.0, 0.0, 1.0]])


class TestLandmarkPhotoStoreAndDirect(unittest.TestCase):
    def _make_map_with_frames(self, tmp: str, use_keyframes_dir: bool):
        map_dir = os.path.join(tmp, "maps", "sceneA")
        os.makedirs(map_dir, exist_ok=True)
        if use_keyframes_dir:
            kf_dir = os.path.join(map_dir, "keyframes")
            os.makedirs(kf_dir, exist_ok=True)
            for k in range(5):
                Image.new("RGB", (64, 48), (k * 40, 10, 20)).save(os.path.join(kf_dir, f"k{k:04d}.jpg"))
            src = {"frames": None, "n_keyframes": 5}
        else:
            tour_dir = os.path.join(tmp, "tours", "sceneA", "frames")
            os.makedirs(tour_dir, exist_ok=True)
            for i in range(41):
                Image.new("RGB", (64, 48), (i * 5, 30, 60)).save(os.path.join(tour_dir, f"f{i:05d}.jpg"))
            src = {"frames": tour_dir, "n_keyframes": 5}
        with open(os.path.join(map_dir, "landmark_map.json"), "w") as f:
            json.dump(
                {
                    "landmarks": [
                        {"name": "round wooden table", "description": "near bay windows", "seen_at": [1, 2, 3]},
                        {"name": "tall stone fireplace", "description": "wood-floored room", "seen_at": [4]},
                    ],
                    "source": src,
                },
                f,
            )
        return map_dir

    def test_lookup_from_keyframes_and_tour_frames(self):
        for use_kf in (True, False):
            with tempfile.TemporaryDirectory() as tmp:
                map_dir = self._make_map_with_frames(tmp, use_keyframes_dir=use_kf)
                store = LandmarkPhotoStore(map_dir)
                name, imgs, desc = store.lookup("round wooden table")
                self.assertEqual(name, "round wooden table")
                self.assertEqual(desc, "near bay windows")
                self.assertEqual(len(imgs), 1)
                # Fuzzy match
                name2, imgs2, _ = store.lookup("wooden table")
                self.assertEqual(name2, "round wooden table")
                self.assertEqual(len(imgs2), 1)
                # Miss returns hint
                name3, imgs3, hint = store.lookup("swimming pool")
                self.assertIsNone(name3)
                self.assertEqual(imgs3, [])
                self.assertIn("round wooden table", hint)

    def test_direct_vlm_map_photo_attaches_ref_photo_with_zero_steps(self):
        with tempfile.TemporaryDirectory() as tmp:
            map_dir = self._make_map_with_frames(tmp, use_keyframes_dir=True)
            store = LandmarkPhotoStore(map_dir)

            class FakeEnv:
                def call(self, cmd, data=None):
                    return {"obs": {"rgb": np.zeros((16, 16, 3), dtype=np.uint8)},
                            "info": {"stopped": False, "collided": False, "steps": 1}}

            args = SimpleNamespace(
                subtask_steps=50, max_direct_calls=10, max_photo_calls=5, effort="low",
                look_views=None, hfov=120.0, camera=None,
            )
            info = {"lin_vel_range": (0.0, 0.25), "ang_vel_range": (-30.0, 30.0),
                    "habitat_time_step": 1.0, "hfov_deg": 120.0}
            obs = {"rgb": np.zeros((16, 16, 3), dtype=np.uint8)}
            run = goat_nav.Run(FakeEnv(), None, args, obs, info)

            seen_contents = []
            replies = iter([
                {"observation": "see table", "where_am_i": "near table", "action": "view_landmark", "amount": 0, "landmark": "round wooden table"},
                {"observation": "matches photo", "where_am_i": "at round wooden table", "action": "stop", "amount": 0, "landmark": ""},
            ])

            def fake_ask_json(cl, content, schema, system, max_tokens, effort, usage=None):
                seen_contents.append(content)
                if usage is not None:
                    usage.append({"output": 100, "cost_usd": 0.001})
                return next(replies)

            with mock.patch.object(goat_nav, "ask_json", side_effect=fake_ask_json):
                ended = run.direct(None, goat_nav.direct_system("map", with_photos=True),
                                   "Find the table.", look=False, photo_store=store)

            self.assertEqual(ended, "vlm_stop")
            self.assertEqual(run.steps, 0)  # view_landmark cost 0 robot steps!
            self.assertEqual(run.photo_lookups, 1)
            self.assertEqual(len(seen_contents), 2)
            # Second turn must carry the stored walkthrough photo alongside current camera view
            turn2_texts = [b["text"] for b in seen_contents[1] if b["type"] == "text"]
            turn2_imgs = [b for b in seen_contents[1] if b["type"] == "image"]
            self.assertTrue(any("Stored walkthrough photo of landmark 'round wooden table'" in t for t in turn2_texts))
            self.assertEqual(len(turn2_imgs), 2)

    def test_landmark_vlm_photo_attaches_ref_photo_with_zero_steps(self):
        with tempfile.TemporaryDirectory() as tmp:
            map_dir = self._make_map_with_frames(tmp, use_keyframes_dir=True)
            store = LandmarkPhotoStore(map_dir)

            class FakeEnv:
                def call(self, cmd, data=None):
                    return {"obs": {"rgb": np.zeros((16, 16, 3), dtype=np.uint8)},
                            "info": {"stopped": False, "collided": False, "steps": 1}}

            args = SimpleNamespace(
                subtask_steps=50, max_planner_calls=10, max_photo_calls=5, max_driver_calls=5,
                max_direct_calls=10, instruction_steps=20, verify_arrival=0, final_approach=0,
                effort="low", look_views=None, hfov=120.0, camera=None,
            )
            info = {"lin_vel_range": (0.0, 0.25), "ang_vel_range": (-30.0, 30.0),
                    "habitat_time_step": 1.0, "hfov_deg": 120.0}
            obs = {"rgb": np.zeros((16, 16, 3), dtype=np.uint8)}
            run = goat_nav.Run(FakeEnv(), None, args, obs, info)

            seen_contents = []
            replies = iter([
                {"observation": "see fireplace", "where_am_i": "near fireplace", "action": "view_landmark",
                 "instruction": "", "landmark": "tall stone fireplace", "plan": []},
                {"observation": "matches photo", "where_am_i": "at fireplace", "action": "arrived",
                 "instruction": "", "landmark": "", "plan": []},
            ])

            def fake_ask_json(cl, content, schema, system, max_tokens, effort, usage=None):
                seen_contents.append(content)
                if usage is not None:
                    usage.append({"output": 100, "cost_usd": 0.001})
                return next(replies)

            with mock.patch.object(goat_nav, "ask_json", side_effect=fake_ask_json), \
                 mock.patch.object(run, "look_around", return_value=[goat_nav.jpeg(obs["rgb"])]):
                ended = run.landmark(None, goat_nav.planner_system("map", with_photos=True),
                                     "Find the stone fireplace.", vlm_driver=True, photo_store=store)

            self.assertEqual(ended, "planner_arrived")
            self.assertEqual(run.steps, 0)
            self.assertEqual(run.photo_lookups, 1)
            turn2_texts = [b["text"] for b in seen_contents[1] if b["type"] == "text"]
            self.assertTrue(any("Stored walkthrough photo of landmark 'tall stone fireplace'" in t for t in turn2_texts))


if __name__ == "__main__":
    unittest.main()
