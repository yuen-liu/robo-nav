"""
InternVLA-N1-DualVLN (RGB-only Qwen2.5-VL System 2 + NextDiT async System 1) policy adapter for
`robo_nav.habitat.goat_nav`.

Exposes the same `reset(episode)` / `act(obs, info)` -> `velocity_control` contract as LightNav-0's
`TrajVocabVLNCEPolicy`, so `zeroshot` and `landmark` modes in `goat_nav.py` can swap drivers with
zero changes to the navigation loop or `goat_env.py` ZeroMQ protocol.

Follows `InternNav/internnav/habitat_extensions/vln/habitat_vln_evaluator.py::_run_eval_dual_system`:
  - System 2 (Qwen2.5-VL) sees up to `num_history=8` evenly-spaced forward RGB frames (384x384)
    plus the current frame and emits either discrete arrow actions (`STOP`, `↑`, `←`, `→`, `↓`)
    or a pixel waypoint `[u, v]`.
  - When S2 emits `↓` (LOOKDOWN), the adapter immediately runs the second S2 turn on `obs["rgb_down"]`
    (a -30 deg pitched RGB camera from `goat_env.py serve --rgb_down`, or falls back to `obs["rgb"]`)
    without consuming a robot motion step.
  - System 1 (`nextdit_async`, pure RGB via DepthAnythingV2 ViT-S backbone — no depth sensor used)
    generates a 32-step continuous trajectory from `[pix_goal_rgb, cur_rgb_down]` (224x224) and
    converts it to discrete actions (`0.25 m` forward / `±15 deg` turn), replanning every 4 steps
    for up to 8 steps before handing back to System 2.
"""

from collections import OrderedDict
import copy
import itertools
import os
import re
import sys
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from PIL import Image

DEFAULT_IMAGE_TOKEN = "<image>"
VLN_PROMPT_PREFIX = "Follow these directions and stop where they end: "
MAX_S1_STEPS = 8
MAX_LOCAL_STEPS = 4

ACTION_STOP = 0
ACTION_FORWARD = 1
ACTION_LEFT = 2
ACTION_RIGHT = 3
ACTION_LOOKDOWN = 5

ACTIONS_TO_IDX = OrderedDict([
    ("STOP", [ACTION_STOP]),
    ("↑", [ACTION_FORWARD]),
    ("←", [ACTION_LEFT]),
    ("→", [ACTION_RIGHT]),
    ("↓", [ACTION_LOOKDOWN]),
])

SYSTEM2_PROMPT = (
    "You are an autonomous navigation assistant. Your task is to <instruction>. "
    "Where should you go next to stay on track? Please output the next waypoint's "
    "coordinates in the image. Please output STOP when you have successfully completed the task."
)


def parse_discrete_actions(output: str) -> List[int]:
    """Parse InternVLA-N1 discrete action tokens (`STOP`, `↑`, `←`, `→`, `↓`) from S2 text."""
    pattern = "|".join(re.escape(k) for k in ACTIONS_TO_IDX)
    matches = re.findall(pattern, output)
    return list(itertools.chain.from_iterable(ACTIONS_TO_IDX[m] for m in matches))


def discrete_to_velocity_control(
    action: int,
    lin_vel_range: Tuple[float, float],
    ang_vel_range: Tuple[float, float],
    dt: float = 1.0,
    forward_step_m: float = 0.25,
    turn_angle_deg: float = 15.0,
) -> Dict[str, Any]:
    """Map discrete Habitat VLN-CE action {0,1,2,3} to `goat_env` normalized velocity_control."""
    lin_lo, lin_hi = float(lin_vel_range[0]), float(lin_vel_range[1])
    ang_lo, ang_hi = float(ang_vel_range[0]), float(ang_vel_range[1])

    if action == ACTION_FORWARD:
        lin, ang = min(forward_step_m / dt, lin_hi), 0.0
    elif action == ACTION_LEFT:
        lin, ang = 0.0, min(turn_angle_deg / dt, ang_hi)
    elif action == ACTION_RIGHT:
        lin, ang = 0.0, max(-turn_angle_deg / dt, ang_lo)
    else:  # ACTION_STOP (or fallback)
        lin, ang = 0.0, 0.0

    lin_raw = max(-1.0, min(1.0, 2.0 * (lin - lin_lo) / (lin_hi - lin_lo) - 1.0))
    ang_raw = max(-1.0, min(1.0, 2.0 * (ang - ang_lo) / (ang_hi - ang_lo) - 1.0))
    return {
        "action": "velocity_control",
        "action_args": {"linear_velocity": float(lin_raw), "angular_velocity": float(ang_raw)},
    }


def strip_vln_prompt_prefix(text: str) -> str:
    text = text.strip()
    if text.startswith(VLN_PROMPT_PREFIX):
        text = text[len(VLN_PROMPT_PREFIX):].strip()
    return text.rstrip(".")


class InternVLAN1Policy:
    """Drop-in `reset` / `act` driver wrapping `InternRobotics/InternVLA-N1-DualVLN`."""

    def __init__(
        self,
        model_path: str,
        info: Dict[str, Any],
        internnav_root: Optional[str] = None,
        device: str = "cuda:0",
        attn_implementation: str = "sdpa",
        num_history: int = 8,
        resize_hw: Tuple[int, int] = (384, 384),
        max_new_tokens: int = 128,
        num_sample_trajs: int = 32,
        num_inference_steps: int = 10,
    ):
        import torch
        from transformers import AutoProcessor

        root = os.path.expanduser(internnav_root or os.environ.get("INTERNNAV_ROOT", "~/robonav/InternNav"))
        if root not in sys.path:
            sys.path.insert(0, root)

        import internnav.model.basemodel.internvla_n1.internvla_n1_arch as n1_arch
        from internnav.model.basemodel.internvla_n1.internvla_n1 import InternVLAN1ForCausalLM
        from internnav.model.utils.vln_utils import split_and_clean, traj_to_actions

        # Point DepthAnythingV2 backbone loader at <internnav_root>/checkpoints regardless of cwd.
        ckpt_dir = os.path.join(root, "checkpoints")
        if os.path.isdir(ckpt_dir):
            n1_arch.MODEL_PATH_TO = ckpt_dir

        self._torch = torch
        self._split_and_clean = split_and_clean
        self._traj_to_actions = traj_to_actions
        self.device = torch.device(device)
        self.resize_h, self.resize_w = int(resize_hw[0]), int(resize_hw[1])
        self.num_history = int(num_history)
        self.max_new_tokens = int(max_new_tokens)
        self.num_sample_trajs = int(num_sample_trajs)
        self.num_inference_steps = int(num_inference_steps)

        self.dt = float(info["habitat_time_step"])
        self.lin_vel_range = (float(info["lin_vel_range"][0]), float(info["lin_vel_range"][1]))
        self.ang_vel_range = (float(info["ang_vel_range"][0]), float(info["ang_vel_range"][1]))

        self.processor = AutoProcessor.from_pretrained(model_path)
        self.processor.tokenizer.padding_side = "left"
        self.model = InternVLAN1ForCausalLM.from_pretrained(
            model_path,
            torch_dtype=torch.bfloat16,
            attn_implementation=attn_implementation,
            device_map={"": self.device},
        )
        self.model.eval()
        self.instruction = ""
        self._clear_state()

    def _clear_state(self):
        self.rgb_list: List[Image.Image] = []
        self.action_seq: List[int] = []
        self.local_actions: List[int] = []
        self.pixel_goal: Optional[List[int]] = None
        self.traj_latents = None
        self.pix_goal_image = None
        self.forward_action = 0
        self.step_id = 0
        self.messages: List[dict] = []
        self.input_images: List[Image.Image] = []
        self.llm_outputs = ""

    def reset(self, episode: Optional[Dict[str, Any]] = None):
        self._clear_state()
        text = ""
        if episode and isinstance(episode.get("instruction"), dict):
            text = episode["instruction"].get("text", "")
        elif episode and isinstance(episode.get("instruction"), str):
            text = episode["instruction"]
        self.instruction = strip_vln_prompt_prefix(text)

    def _run_s2(self, look_down_pil: Optional[Image.Image] = None):
        torch = self._torch
        if look_down_pil is not None:
            self.input_images = self.input_images + [look_down_pil]
            self.messages.append({"role": "assistant", "content": [{"type": "text", "text": self.llm_outputs}]})
            prompt_text = f"you can see {DEFAULT_IMAGE_TOKEN}."
            img_idx = len(self.input_images) - 1
        else:
            self.messages = []
            prompt_text = SYSTEM2_PROMPT.replace("<instruction>", self.instruction)
            cur_images = self.rgb_list[-1:]
            if self.step_id == 0 or len(self.rgb_list) <= 1:
                history_ids: List[int] = []
            else:
                history_ids = sorted(
                    np.unique(np.linspace(0, len(self.rgb_list) - 2, self.num_history, dtype=np.int32)).tolist()
                )
                placeholder = (DEFAULT_IMAGE_TOKEN + "\n") * len(history_ids)
                prompt_text += f" These are your historical observations: {placeholder}."
            prompt_text += f" you can see {DEFAULT_IMAGE_TOKEN}."
            self.input_images = [self.rgb_list[i] for i in history_ids] + cur_images
            img_idx = 0

        content = []
        for part in self._split_and_clean(prompt_text):
            if part == DEFAULT_IMAGE_TOKEN:
                content.append({"type": "image", "image": self.input_images[img_idx]})
                img_idx += 1
            else:
                content.append({"type": "text", "text": part})
        self.messages.append({"role": "user", "content": content})

        chat = self.processor.apply_chat_template(self.messages, tokenize=False, add_generation_prompt=True)
        inputs = self.processor(text=[chat], images=self.input_images, return_tensors="pt").to(self.device)
        with torch.no_grad():
            output_ids = self.model.generate(
                **inputs,
                max_new_tokens=self.max_new_tokens,
                do_sample=False,
                use_cache=True,
                past_key_values=None,
                return_dict_in_generate=True,
            ).sequences
        self.llm_outputs = self.processor.tokenizer.decode(
            output_ids[0][inputs.input_ids.shape[1]:], skip_special_tokens=True
        )
        return output_ids, inputs

    def _run_s1(self, cur_down_pil: Image.Image) -> List[int]:
        torch = self._torch
        image_dp = torch.tensor(np.array(cur_down_pil.resize((224, 224)))).to(torch.bfloat16) / 255.0
        if self.pix_goal_image is None:
            self.pix_goal_image = image_dp.clone()
        images_dp = torch.stack([self.pix_goal_image, image_dp]).unsqueeze(0).to(self.device)
        with torch.no_grad():
            dp_actions = self.model.generate_traj(
                self.traj_latents,
                images_dp,
                depths_dp=None,
                num_inference_steps=self.num_inference_steps,
                num_sample_trajs=self.num_sample_trajs,
            )
        action_list = self._traj_to_actions(dp_actions)
        if len(action_list) < MAX_S1_STEPS:
            action_list = action_list + [ACTION_STOP] * (MAX_S1_STEPS - len(action_list))
        return action_list[:MAX_LOCAL_STEPS]

    def _clear_s1(self):
        self.pixel_goal = None
        self.traj_latents = None
        self.pix_goal_image = None
        self.local_actions = []
        self.forward_action = 0
        self.messages = []

    def act(self, obs: Dict[str, Any], info: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        torch = self._torch
        rgb = obs["rgb"]
        rgb_down = obs.get("rgb_down", rgb)
        fwd_pil = Image.fromarray(rgb).convert("RGB").resize((self.resize_w, self.resize_h))
        down_pil = Image.fromarray(rgb_down).convert("RGB")
        self.rgb_list.append(fwd_pil)

        action: Optional[int] = None
        looked_down = False
        for _ in range(4):  # bounded loop for S1-end -> S2 handoff and S2 LOOKDOWN turn
            if len(self.action_seq) == 0 and self.pixel_goal is None:
                output_ids, inputs = self._run_s2(look_down_pil=down_pil if looked_down else None)
                if re.search(r"\d", self.llm_outputs):
                    coords = [int(c) for c in re.findall(r"\d+", self.llm_outputs)]
                    self.pixel_goal = [coords[1], coords[0]] if len(coords) >= 2 else [0, 0]
                    self.forward_action = 0
                    self.pix_goal_image = None
                    image_grid_thw = torch.cat([thw.unsqueeze(0) for thw in inputs.image_grid_thw], dim=0)
                    with torch.no_grad():
                        self.traj_latents = self.model.generate_latents(
                            output_ids, inputs.pixel_values, image_grid_thw
                        )
                    self.local_actions = self._run_s1(down_pil)
                    if not self.local_actions or self.local_actions[0] == ACTION_STOP:
                        self._clear_s1()
                        action = ACTION_LEFT
                        break
                    action = self.local_actions.pop(0)
                    self.forward_action += 1
                    break
                else:
                    self.action_seq = parse_discrete_actions(self.llm_outputs)
                    if not self.action_seq:
                        action = ACTION_STOP
                        break

            if self.action_seq:
                cand = self.action_seq.pop(0)
                if cand == ACTION_LOOKDOWN:
                    if not looked_down:
                        looked_down = True
                        self.action_seq = []
                        continue
                    # Already looked down once this step: avoid infinite loop; step forward or turn left.
                    action = ACTION_LEFT
                    break
                action = cand
                break

            if self.pixel_goal is not None:
                if not self.local_actions:
                    self.local_actions = self._run_s1(down_pil)
                cand = self.local_actions.pop(0) if self.local_actions else ACTION_STOP
                self.forward_action += 1
                if self.forward_action > MAX_S1_STEPS or cand == ACTION_STOP:
                    self._clear_s1()
                    continue
                action = cand
                break

        if action is None:
            action = ACTION_STOP
        self.step_id += 1
        self.messages = []
        return discrete_to_velocity_control(action, self.lin_vel_range, self.ang_vel_range, dt=self.dt)
