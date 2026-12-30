import unittest
from unittest import mock

import numpy as np
from PIL import Image

from robo_nav.habitat import internvla_policy as P


INFO = {"lin_vel_range": (0.0, 0.25), "ang_vel_range": (-30.0, 30.0), "habitat_time_step": 1.0}


def decode_vel(act):
    aa = act["action_args"]
    lin = 0.0 + (aa["linear_velocity"] + 1.0) / 2.0 * 0.25
    ang = -30.0 + (aa["angular_velocity"] + 1.0) / 2.0 * 60.0
    return lin, ang


class TestInternVLAPolicyHelpers(unittest.TestCase):
    def test_parse_discrete_actions(self):
        self.assertEqual(P.parse_discrete_actions("↑↑←→↓STOP"), [1, 1, 2, 3, 5, 0])
        self.assertEqual(P.parse_discrete_actions("STOP"), [0])
        self.assertEqual(P.parse_discrete_actions("nothing here"), [])

    def test_discrete_to_velocity_control(self):
        self.assertEqual(decode_vel(P.discrete_to_velocity_control(P.ACTION_STOP, (0, 0.25), (-30, 30))), (0.0, 0.0))
        self.assertEqual(decode_vel(P.discrete_to_velocity_control(P.ACTION_FORWARD, (0, 0.25), (-30, 30))), (0.25, 0.0))
        self.assertEqual(decode_vel(P.discrete_to_velocity_control(P.ACTION_LEFT, (0, 0.25), (-30, 30))), (0.0, 15.0))
        self.assertEqual(decode_vel(P.discrete_to_velocity_control(P.ACTION_RIGHT, (0, 0.25), (-30, 30))), (0.0, -15.0))

    def test_strip_vln_prompt_prefix(self):
        self.assertEqual(
            P.strip_vln_prompt_prefix("Follow these directions and stop where they end: Walk to the bed."),
            "Walk to the bed",
        )
        self.assertEqual(
            P.strip_vln_prompt_prefix("Turn left and go through the wooden door."),
            "Turn left and go through the wooden door",
        )


class TestInternVLAPolicyStateMachine(unittest.TestCase):
    def _make_stub(self):
        pol = P.InternVLAN1Policy.__new__(P.InternVLAN1Policy)
        pol.dt = 1.0
        pol.lin_vel_range = (0.0, 0.25)
        pol.ang_vel_range = (-30.0, 30.0)
        pol.resize_h, pol.resize_w = 384, 384
        pol.num_history = 8
        pol.instruction = ""
        pol._clear_state()
        return pol

    def test_lookdown_then_pixel_goal_then_s1_handoff_to_s2_stop(self):
        pol = self._make_stub()
        pol.reset({"instruction": {"text": "Walk forward and stop."}})

        s2_replies = iter([
            ("↓", False),        # turn 1: request look-down
            ("120 200", True),   # turn 2 (with rgb_down): pixel goal
            ("STOP", False),     # turn 3 (after S1 finishes): episode stop
        ])
        s2_seen_down = []

        class FakeInputs:
            pixel_values = None
            image_grid_thw = [mock.MagicMock(unsqueeze=lambda d: "thw")]

        def fake_s2(look_down_pil=None):
            s2_seen_down.append(look_down_pil is not None)
            txt, _ = next(s2_replies)
            pol.llm_outputs = txt
            return "out_ids", FakeInputs()

        pol._run_s2 = fake_s2
        pol._torch = mock.MagicMock()
        pol._torch.no_grad.return_value.__enter__ = lambda s: None
        pol._torch.no_grad.return_value.__exit__ = lambda s, *a: None
        pol.model = mock.MagicMock()
        pol.model.generate_latents.return_value = "latents"
        # S1 produces [FORWARD, LEFT] then STOP (which must hand back to S2, not stop the episode!)
        s1_chunks = iter([[P.ACTION_FORWARD, P.ACTION_LEFT], [P.ACTION_STOP]])
        pol._run_s1 = lambda down_pil: list(next(s1_chunks))

        obs = {
            "rgb": np.zeros((16, 16, 3), dtype=np.uint8),
            "rgb_down": np.full((16, 16, 3), 255, dtype=np.uint8),
        }

        # Step 1: S2 -> LOOKDOWN -> S2(rgb_down) -> pixel goal -> S1 -> FORWARD
        self.assertEqual(decode_vel(pol.act(obs, None)), (0.25, 0.0))
        self.assertEqual(s2_seen_down, [False, True])
        # Step 2: remaining local action -> LEFT
        self.assertEqual(decode_vel(pol.act(obs, None)), (0.0, 15.0))
        # Step 3: S1 replan returns STOP -> clears S1 -> queries S2 -> S2 says STOP -> episode STOP
        self.assertEqual(decode_vel(pol.act(obs, None)), (0.0, 0.0))
        self.assertEqual(s2_seen_down, [False, True, False])


class TestClaudeGeminiTimeout(unittest.TestCase):
    def test_gemini_client_sets_http_timeout(self):
        import os
        from robo_nav import claude

        captured = {}

        class FakeClient:
            def __init__(self, http_options=None):
                captured["http_options"] = http_options

        with mock.patch.dict(os.environ, {"ROBO_NAV_VLM": "gemini", "ROBO_NAV_GEMINI_TIMEOUT_MS": "90000"}), \
                mock.patch("google.genai.Client", FakeClient):
            claude.client()
        self.assertEqual(captured["http_options"].timeout, 90000)


if __name__ == "__main__":
    unittest.main()
