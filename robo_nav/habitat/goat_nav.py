"""
GOAT-Bench with LightNav-0 driving: zero-shot LightNav vs the landmark planner (Claude or Gemini,
ROBO_NAV_VLM) handing it one landmark instruction at a time, plus VLM-only baselines that drive the
robot themselves with coarse moves.

Runs in LightNav-0's venv: the policy is built in-process exactly like `lightnav-eval-habitat`
(vLLM engine, TrajVocabVLNCEPolicy, velocity_control at dt = 1 s); the scene runs in
`robo_nav/habitat/goat_env.py serve` (habitat env) on --env.

GOAT episodes are lifelong: subtasks run back to back from wherever the last one ended. A subtask
ends when the robot stops for good (zeroshot: LightNav's own STOP; landmark: the planner says
'arrived' or 'give_up'; vlm/vlm_map: the VLM says 'stop' or 'give_up') or runs out of --subtask_steps policy steps, and is scored by the env at
that pose (GT, 0.25 m to a goal view point). Image-goal subtasks are skipped for now (counted as
skipped, the robot stays put).

Modes:
  zeroshot   LightNav-0 alone with the subtask text ("Find the bed." / the language description)
  landmark   planner + the scene's landmark map (annotated from its tour) -> LightNav-0
  landmark_vlm  as landmark, but the VLM drives each instruction with coarse moves instead of LightNav-0
  vlm        the VLM alone: camera views in, 'forward x m' / 'turn y deg' out, no map, no LightNav
  vlm_map    as vlm, plus the scene's landmark map
  vlm_map_photo  as vlm_map, plus on-demand `view_landmark` lookup of stored walkthrough photos

Step budget is policy steps (sim time), so planner API latency never costs the robot anything.

  python -m robo_nav.habitat.goat_nav --model_path checkpoints/LightNav-0 --env tcp://127.0.0.1:5560 \\
      --maps sim_data/goat/maps --episodes 0 1 2 --modes zeroshot landmark --out sim_data/goat/runs/pilot
"""

import argparse
import json
import math
import os
import pickle
import time
from typing import Dict, List, Optional

import numpy as np

from robo_nav.claude import ask_json, client as make_client, image_block, model_name, obj_schema, print_cost, usage_summary
from robo_nav.habitat.floors import annotate_map_md, describe_floor
from robo_nav.landmark.photos import LandmarkPhotoStore
from robo_nav.landmark.planner import ARRIVE, PLAN_PHOTO_SCHEMA, PLAN_SCHEMA, fov_note, planner_system

CAMERA = "about 0.9 m above the floor"
SPIN_OUT_MIN_LIN = 0.025  # m/s; below this a policy step is "no forward motion" (goat_env's STOP threshold)
_VIEW_WORDS = {8: "eight", 9: "nine", 10: "ten", 12: "twelve"}


def camera_desc(info: dict, override: Optional[str] = None) -> str:
    if override:
        return override
    h = info.get("camera_height_m")
    if h is None or abs(float(h) - 0.88) <= 0.05:
        return CAMERA
    h = float(h)
    return f"about {round(h * 100)} cm above the floor" if h < 0.6 else f"about {h:.1f} m above the floor"


def resolve_hfov(info: dict, override: Optional[float] = None) -> float:
    return float(override if override is not None else (info.get("hfov_deg") or 120.0))


def look_around_views(hfov_deg: float, override: Optional[int] = None) -> int:
    if override:
        return int(override)
    return 8 if hfov_deg >= 48.0 else max(8, math.ceil(360.0 / (hfov_deg * 0.9)))


DIRECT_SCHEMA = obj_schema({
    "observation": {"type": "string", "description": "what the robot camera shows right now"},
    "where_am_i": {"type": "string", "description": "position relative to landmarks seen so far (or in the map), or 'unsure'"},
    "action": {"type": "string", "enum": ["forward", "turn", "look_around", "stop", "give_up"]},
    "amount": {"type": "number", "description": "meters for forward (0.25 to 3), degrees for turn (+ = left), 0 otherwise"},
})

DIRECT_PHOTO_SCHEMA = obj_schema({
    "observation": {"type": "string", "description": "what the robot camera shows right now"},
    "where_am_i": {"type": "string", "description": "position relative to landmarks seen so far (or in the map), or 'unsure'"},
    "action": {"type": "string", "enum": ["forward", "turn", "look_around", "view_landmark", "stop", "give_up"]},
    "amount": {"type": "number", "description": "meters for forward (0.25 to 3), degrees for turn (+ = left), 0 otherwise"},
    "landmark": {"type": "string", "description": "exact landmark name from the map whose stored photo you want to inspect ('' unless action is view_landmark)"},
})


def direct_system(map_md: Optional[str], arrive: str = "old", camera: str = CAMERA,
                  hfov_deg: float = 120.0, n_views: int = 8, with_photos: bool = False) -> List[dict]:
    """System prompt for the VLM-only modes; arrival wording matches planner_system for a fair comparison."""
    vn = _VIEW_WORDS.get(n_views, str(n_views))
    step_deg = f"{360.0 / n_views:g}"
    text = (
        f"You drive a wheeled robot through a building to find a goal. Its camera is {camera}, faces "
        f"forward and {fov_note(hfov_deg, has_look_around=True)}. You never know its coordinates; work out where it is from what "
        "the camera shows" + (" and the landmark map below, which you wrote earlier from a video of a walk "
                              "through this building." if map_md else ".") + "\n\n"
        "Each turn, pick one move. 'forward' drives straight ahead `amount` meters (0.25 to 3); it stops "
        "early if something blocks it. 'turn' turns in place `amount` degrees, positive = left "
        "(counter-clockwise), negative = right, up to 180. Then you see a new camera view.\n\n"
        f"Use 'look_around' to get {vn} views ({step_deg} degrees apart) when you cannot tell where the robot is, "
        f"'stop' only when {ARRIVE[arrive]}, and 'give_up' only if the goal cannot be found.")
    if with_photos:
        text += (
            "\n\nEach landmark in the map also has a stored reference photo from the walkthrough tour. "
            "Use action 'view_landmark' with `landmark` set to an exact landmark name from the map (and `amount: 0`) "
            "to inspect its stored photo -- this costs zero robot steps. Use it when you want to see what a landmark "
            "or goal area looks like, disambiguate where you are, or compare against a nearby object before calling "
            "'stop' so you do not stop at a lookalike."
        )
    if map_md:
        text += "\n\n# Landmark map\n\n" + map_md
    return [{"type": "text", "text": text, "cache_control": {"type": "ephemeral"}}]


DRIVER_SCHEMA = obj_schema({
    "observation": {"type": "string", "description": "what the robot camera shows right now"},
    "action": {"type": "string", "enum": ["forward", "turn", "done"]},
    "amount": {"type": "number", "description": "meters for forward (0.25 to 3), degrees for turn (+ = left), 0 for done"},
})


def driver_system(camera: str = CAMERA, hfov_deg: float = 120.0) -> List[dict]:
    """System prompt for the VLM standing in for LightNav-0 in landmark_vlm: it only sees the planner's
    instruction and the camera, like LightNav, no goal and no map."""
    text = (
        f"You are the local driving policy of a wheeled robot. Its camera is {camera}, faces forward and "
        f"{fov_note(hfov_deg, has_look_around=False)}. You get one short instruction at a time, e.g. 'Go forward past the grey "
        "couch toward the wooden doors.' or 'Turn left and go through the open doorway.', and carry it out.\n\n"
        "Each turn, pick one move. 'forward' drives straight ahead `amount` meters (0.25 to 3); it stops "
        "early if something blocks it. 'turn' turns in place `amount` degrees, positive = left "
        "(counter-clockwise), negative = right, up to 180. Then you see a new camera view. Say 'done' as soon "
        "as the instruction has been carried out (or cannot be carried out any further).")
    return [{"type": "text", "text": text, "cache_control": {"type": "ephemeral"}}]


VERIFY_SCHEMA = obj_schema({
    "observation": {"type": "string", "description": "what the views show near the robot"},
    "candidate": {"type": "string", "description": "the object in the views that best matches the goal, and which view it is in, or 'none'"},
    "cues": {"type": "string", "description": "each detail the goal gives (color, material, what it is next to, where it is) and whether the candidate fits it"},
    "matches": {"type": "boolean", "description": "the candidate is the goal: the right kind of object and, for a description, every detail fits"},
    "close_enough": {"type": "boolean", "description": "the robot is right next to it: about an arm's length away"},
    "reason": {"type": "string", "description": "one sentence for the planner if this is not the goal or not close enough"},
})


def verify_system(camera: str = CAMERA, hfov_deg: float = 120.0, n_views: int = 8) -> List[dict]:
    vn = _VIEW_WORDS.get(n_views, str(n_views))
    step_deg = f"{360.0 / n_views:g}"
    text = (
        f"You check a robot's claim that it has reached its goal. Its camera is {camera} and sees about "
        f"{round(float(hfov_deg))} degrees; you get {vn} views {step_deg} degrees apart from where it stands. Be strict: a house often has "
        "several objects of the same kind (mirrors, pictures, dressers, rugs), and a description names one of "
        "them. Check every detail the goal gives -- color, material, what it is next to or above, where it is -- "
        "against what the views show. If the views do not show the details, it does not match.")
    return [{"type": "text", "text": text, "cache_control": {"type": "ephemeral"}}]


class PlannerError(RuntimeError):
    """The planner API failed after the client's retries: an outage, not a navigation miss."""


class EnvClient:
    def __init__(self, address: str, timeout_ms: int = 600000, wait_poll_s: float = 5.0):
        import zmq
        self.ctx = zmq.Context()
        self.sock = self.ctx.socket(zmq.REQ)
        self.sock.setsockopt(zmq.RCVTIMEO, timeout_ms)
        self.sock.setsockopt(zmq.LINGER, 0)
        self.sock.connect(address)
        self.wait_poll_s = wait_poll_s

    def call(self, command: str, data=None) -> dict:
        payload = pickle.dumps({"command": command, "data": data}, protocol=4)
        while True:
            self.sock.send(payload)
            reply = pickle.loads(self.sock.recv())
            if reply.get("status") == "wait":
                time.sleep(self.wait_poll_s)
                continue
            if reply.get("status") != "success":
                raise RuntimeError(f"env {command} failed: {reply.get('message')}")
            return reply

    def close(self):
        try:
            self.call("close")
        except Exception:
            pass
        finally:
            self.sock.close()
            self.ctx.term()


def build_policy(args, info: dict):
    if getattr(args, "policy", "lightnav") == "internvla_n1":
        from robo_nav.habitat.internvla_policy import InternVLAN1Policy
        return InternVLAN1Policy(
            model_path=args.model_path,
            info=info,
            internnav_root=getattr(args, "internnav_root", None),
            attn_implementation=getattr(args, "internvla_attn", "sdpa"),
        )
    from lightnav.habitat.runner import HabitatEvalConfig, _default_engine_factory, build_velocity_policy
    cfg = HabitatEvalConfig(model_path=args.model_path, backend=args.backend,
                            gpu_memory_utilization=args.gpu_memory_utilization)
    engine, bundle = _default_engine_factory(cfg)
    return build_velocity_policy(cfg, engine, bundle, info)


def jpeg(rgb: np.ndarray) -> bytes:
    import io
    from PIL import Image
    buf = io.BytesIO()
    Image.fromarray(rgb).save(buf, format="JPEG", quality=90)
    return buf.getvalue()


class Run:
    """One GOAT episode in one mode."""

    def __init__(self, env: EnvClient, policy, args, obs: dict, info: dict):
        self.env, self.policy, self.args = env, policy, args
        self.obs, self.info = obs, info
        self.camera = camera_desc(info, getattr(args, "camera", None))
        self.hfov_deg = resolve_hfov(info, getattr(args, "hfov", None))
        self.n_views = look_around_views(self.hfov_deg, getattr(args, "look_views", None))
        self._driver_system = driver_system(self.camera, self.hfov_deg)
        self._verify_system = verify_system(self.camera, self.hfov_deg, self.n_views)
        self._approach_system = direct_system(None, "new", self.camera, self.hfov_deg, self.n_views)
        self.log: List[dict] = []
        self.planner_s = 0.0
        self.usage: List[dict] = []  # planner token usage, one entry per call
        self.steps = 0  # policy/env steps this subtask
        self.last_latency = 0.0  # s, the latest planner call
        self.floor_levels: Optional[List[float]] = None  # --floors: tell the planner which floor it is on

    def event(self, kind: str, **kw):
        self.log.append({"event": kind, **kw})
        print(f"    {kind}: " + ", ".join(f"{k}={str(v)[:110]}" for k, v in kw.items()), flush=True)

    def step(self, action: dict) -> dict:
        reply = self.env.call("step", action)
        self.obs, self.steps = reply["obs"], self.steps + 1
        return reply["info"]

    def turn(self, deg: float):
        """Turn in place (+ = left/ccw) in <= 30 deg velocity steps."""
        lo, hi = self.info["ang_vel_range"]
        dt = self.info["habitat_time_step"]
        left = deg
        while abs(left) > 0.5:
            d = max(min(left, hi * dt), lo * dt)
            raw = 2 * (d / dt - lo) / (hi - lo) - 1
            lin_raw = -1.0  # = lin_vel_range[0] = 0 m/s
            self.step({"action": "velocity_control", "action_args": {"linear_velocity": lin_raw, "angular_velocity": raw}})
            left -= d

    def look_around(self) -> List[bytes]:
        if self.info.get("has_look_around"):
            r = self.env.call("look_around", {"n_views": self.n_views})
            self.obs = r["obs"]
            self.steps = r["info"]["steps"]  # same step accounting as open-loop turns
            return [jpeg(rgb) for rgb in r["views_rgb"]]
        views = []
        step_deg = 360.0 / self.n_views
        for _ in range(self.n_views):
            views.append(jpeg(self.obs["rgb"]))
            self.turn(step_deg)
        return views

    def drive(self, instruction: str, budget: int, stall: bool = True) -> str:
        """LightNav-0 on one instruction until it stops, stalls (if `stall`), or the budget runs out."""
        self.policy.reset({"instruction": {"text": instruction}})
        stuck = 0
        spinning = 0
        turned = 0.0  # signed in-place turning since the last forward step (--spin_guard_deg)
        yaw_scale = float(getattr(self.args, "policy_yaw_scale", 1.0) or 1.0)
        alo, ahi = self.info["ang_vel_range"]
        for _ in range(budget):
            act = self.policy.act(self.obs, None)
            if yaw_scale != 1.0:
                aa = dict(act["action_args"])
                ang = (alo + (float(aa["angular_velocity"]) + 1) / 2 * (ahi - alo)) * yaw_scale
                aa["angular_velocity"] = max(-1.0, min(1.0, 2 * (ang - alo) / (ahi - alo) - 1))
                act = {**act, "action_args": aa}
            # --spin_guard_deg: LightNav-0 may turn in place at most this many degrees in a row; beyond that the
            # in-place turn is replaced by a straight step at full speed (it spins a full circle when it sees
            # little it recognises, e.g. through the narrow real camera). Off by default, so sim runs are unchanged.
            guard = float(getattr(self.args, "spin_guard_deg", 0) or 0)
            if guard and act.get("action") == "velocity_control":
                lo, hi = self.info["lin_vel_range"]
                aa = act["action_args"]
                lin = lo + (float(aa["linear_velocity"]) + 1) / 2 * (hi - lo)
                ang = alo + (float(aa["angular_velocity"]) + 1) / 2 * (ahi - alo)
                if lin >= SPIN_OUT_MIN_LIN:
                    turned = 0.0
                elif abs(turned + ang * self.info["habitat_time_step"]) > guard:
                    act = {**act, "action_args": {"linear_velocity": 1.0,
                                                  "angular_velocity": 2 * (0.0 - alo) / (ahi - alo) - 1}}
                    self.spin_guard_steps = getattr(self, "spin_guard_steps", 0) + 1
                    print(f"    [spin_guard] in-place turn {ang:+.1f} deg/s past {guard:.0f} deg -> straight step "
                          f"(total {self.spin_guard_steps})", flush=True)
                else:
                    turned += ang * self.info["habitat_time_step"]
            info = self.step(act)
            if info["stopped"]:
                return "stopped"
            stuck = stuck + 1 if info["collided"] else 0
            if stall and stuck >= self.args.stall_steps:
                return "stalled"
            # --spin_out_steps: N policy steps in a row without forward motion (turning in place to search)
            # end the drive. Off by default, so sim runs are unchanged.
            spin_out = int(getattr(self.args, "spin_out_steps", 0) or 0)
            if spin_out:
                lo, hi = self.info["lin_vel_range"]
                lin = lo + (float(act["action_args"]["linear_velocity"]) + 1) / 2 * (hi - lo)
                spinning = spinning + 1 if lin < SPIN_OUT_MIN_LIN else 0
                if spinning >= spin_out:
                    return "spun_out"
        return "step_limit"

    def zeroshot(self, text: str) -> str:
        return self.drive(text, self.args.subtask_steps, stall=False)  # as lightnav-eval-habitat: no stall rule

    def forward(self, meters: float, until: Optional[int] = None) -> str:
        """Drive straight ahead at full speed; 'blocked' after 2 collided steps in a row."""
        lo, hi = self.info["lin_vel_range"]
        alo, ahi = self.info["ang_vel_range"]
        dt = self.info["habitat_time_step"]
        ang_raw = 2 * (0.0 - alo) / (ahi - alo) - 1  # 0 deg/s
        left, stuck = meters, 0
        until = self.args.subtask_steps if until is None else min(until, self.args.subtask_steps)
        while left >= 0.05 and self.steps < until:  # slower than ~0.025 m/s would read as STOP
            v = min(left / dt, hi)
            info = self.step({"action": "velocity_control",
                              "action_args": {"linear_velocity": 2 * (v - lo) / (hi - lo) - 1, "angular_velocity": ang_raw}})
            left -= v * dt
            stuck = stuck + 1 if info["collided"] else 0
            if stuck >= 2:
                return "blocked"
        return "done"

    def ask(self, cl, system, schema: dict, text: str, history: List[str], views: List[bytes],
            ref_photos: Optional[List[tuple]] = None) -> dict:
        """One planner call: goal, step history and the current view(s) -> JSON matching `schema`."""
        content = [{"type": "text", "text": f"Goal: {text}"}]
        if self.floor_levels:
            y = self.env.call("pose")["pose"]["position"][1]
            content.append({"type": "text", "text": describe_floor(y, self.floor_levels)})
        if history:
            content.append({"type": "text", "text": "Steps so far:\n" + "\n".join(history)})
        if ref_photos:
            for ref_name, ref_desc, ref_img in ref_photos:
                label = f"Stored walkthrough photo of landmark '{ref_name}'"
                if ref_desc:
                    label += f" ({ref_desc})"
                content += [{"type": "text", "text": label + ":"}, image_block(ref_img)]
        if len(views) > 1:
            step_deg = f"{360.0 / len(views):g}"
            content.append({"type": "text", "text": f"Look-around: view 0 is the current heading; each next view is {step_deg} degrees further left (counter-clockwise). After the look-around the robot faces view 0 again."})
            for v, img in enumerate(views):
                content += [{"type": "text", "text": f"view {v}"}, image_block(img)]
        else:
            content += [{"type": "text", "text": "Current camera view:"}, image_block(views[0])]
        content.append({"type": "text", "text": "Decide the next action."})
        asked = time.monotonic()
        try:
            return ask_json(cl, content, schema, system, 16000, self.args.effort, usage=self.usage)
        except Exception as exc:
            raise PlannerError(repr(exc)) from exc
        finally:
            self.planner_s += time.monotonic() - asked
            self.last_latency = time.monotonic() - asked

    def drive_vlm(self, cl, instruction: str, budget: int) -> str:
        """The VLM in LightNav-0's place on one instruction: coarse moves until it says 'done', its call cap,
        or the step budget (same per-instruction budget as LightNav)."""
        end = self.steps + budget
        moves: List[str] = []
        for _ in range(self.args.max_driver_calls):
            if self.steps >= end:
                return "step_limit"
            content = [{"type": "text", "text": f"Instruction: {instruction}"}]
            if moves:
                content.append({"type": "text", "text": "Moves so far:\n" + "\n".join(moves)})
            content += [{"type": "text", "text": "Current camera view:"}, image_block(jpeg(self.obs["rgb"])),
                        {"type": "text", "text": "Decide the next move."}]
            asked = time.monotonic()
            try:
                move = ask_json(cl, content, DRIVER_SCHEMA, self._driver_system, 16000, self.args.effort, usage=self.usage)
            except Exception as exc:
                raise PlannerError(repr(exc)) from exc
            finally:
                self.planner_s += time.monotonic() - asked
            self.usage[-1]["role"] = "driver"
            self.event("drive", action=move["action"], amount=move["amount"])
            if move["action"] == "done":
                return "stopped"
            if move["action"] == "forward":
                m = min(max(float(move["amount"]), 0.25), 3.0)
                how = self.forward(m, until=end)
                moves.append(f"{len(moves) + 1}. forward {m:.2f} m -> {how}")
            else:
                deg = min(max(float(move["amount"]), -180.0), 180.0)
                self.turn(deg)
                moves.append(f"{len(moves) + 1}. turn {deg:+.0f} deg")
        return "driver_limit"

    def verify(self, cl, text: str, views: List[bytes]) -> dict:
        """--verify_arrival: a separate VLM call checks the planner's 'arrived' against a fresh look-around."""
        step_deg = f"{360.0 / len(views):g}"
        content = [{"type": "text", "text": f"Goal: {text}"},
                   {"type": "text", "text": f"Look-around from where the robot stands: view 0 is its heading; each next view is {step_deg} degrees further left."}]
        for v, img in enumerate(views):
            content += [{"type": "text", "text": f"view {v}"}, image_block(img)]
        content.append({"type": "text", "text": "Is the robot at the goal?"})
        asked = time.monotonic()
        try:
            out = ask_json(cl, content, VERIFY_SCHEMA, self._verify_system, 16000, self.args.effort, usage=self.usage)
        except Exception as exc:
            raise PlannerError(repr(exc)) from exc
        finally:
            self.planner_s += time.monotonic() - asked
        self.usage[-1]["role"] = "verify"
        return out

    def approach(self, cl, text: str) -> str:
        """--final_approach: after an accepted 'arrived', the VLM makes small moves to get right next to the goal."""
        goal = (f"{text} (The robot should already be near it. Make small moves to get right next to it, "
                "about an arm's length away and facing it, then stop.)")
        ended = self.direct(cl, self._approach_system, goal, max_calls=self.args.final_approach, look=False)
        return "planner_arrived+approach_" + ended.split("_", 1)[1]

    def landmark(self, cl, system, text: str, vlm_driver: bool = False,
                 photo_store: Optional[LandmarkPhotoStore] = None) -> str:
        history: List[str] = []
        views = self.look_around()
        schema = PLAN_PHOTO_SCHEMA if photo_store is not None else PLAN_SCHEMA
        ref_photos: List[tuple] = []
        checks = 0
        plan_calls, photo_calls, consec_photos = 0, 0, 0
        max_photo_calls = int(getattr(self.args, "max_photo_calls", 15) or 15)
        while plan_calls < self.args.max_planner_calls:
            if self.steps >= self.args.subtask_steps:
                return "step_limit"
            plan = self.ask(cl, system, schema, text, history, views, ref_photos=ref_photos or None)
            ev_kw = {"latency_s": round(self.last_latency, 1), "out_tokens": self.usage[-1]["output"],
                     "where_am_i": plan["where_am_i"], "action": plan["action"], "instruction": plan["instruction"]}
            if photo_store is not None and plan.get("landmark"):
                ev_kw["landmark"] = plan["landmark"]
            self.event("plan", **ev_kw)
            if plan["action"] == "view_landmark" and photo_store is not None:
                query = (plan.get("landmark") or "").strip()
                if photo_calls >= max_photo_calls or consec_photos >= 2:
                    ref_photos = []
                    plan_calls += 1
                    history.append(f"{len(history) + 1}. view_landmark skipped (instruct or look_around before inspecting another photo)")
                    continue
                photo_calls += 1
                consec_photos += 1
                self.photo_lookups = getattr(self, "photo_lookups", 0) + 1
                matched, imgs, info_txt = photo_store.lookup(query, max_photos=1)
                self.event("photo", query=query, matched=matched or "", ok=bool(imgs))
                if imgs:
                    ref_photos = [(matched, info_txt, img) for img in imgs]
                    history.append(f"{len(history) + 1}. viewed stored photo of '{matched}' (shown below); you had seen: {plan['observation']}")
                else:
                    ref_photos = []
                    history.append(f"{len(history) + 1}. view_landmark('{query}') failed: {info_txt}")
                continue
            ref_photos = []
            consec_photos = 0
            plan_calls += 1
            if plan["action"] == "arrived" and checks < self.args.verify_arrival:
                checks += 1
                views = self.look_around()
                v = self.verify(cl, text, views)
                ok = v["matches"] and (v["close_enough"] or self.args.final_approach > 0)
                self.event("verify", ok=ok, matches=v["matches"], close_enough=v["close_enough"],
                           candidate=v["candidate"], reason=v["reason"])
                if not ok:
                    history.append(f"{len(history) + 1}. You said 'arrived', but a check of a fresh look-around "
                                   f"rejected it: {v['reason']} (you had seen: {plan['observation']})")
                    continue
            if plan["action"] == "arrived" and self.args.final_approach > 0:
                return self.approach(cl, text)
            if plan["action"] in ("arrived", "give_up"):
                return f"planner_{plan['action']}"
            if plan["action"] == "look_around":
                history.append(f"{len(history) + 1}. (looked around)")
                views = self.look_around()
                continue
            budget = min(self.args.instruction_steps, self.args.subtask_steps - self.steps)
            ended = (self.drive_vlm(cl, plan["instruction"], budget) if vlm_driver
                     else self.drive(plan["instruction"], budget))
            self.event("step_end", how=ended, steps=self.steps)
            history.append(f"{len(history) + 1}. \"{plan['instruction']}\" -> driver {ended}; "
                           f"you had seen: {plan['observation']}")
            views = [jpeg(self.obs["rgb"])]
        return "planner_limit"

    def direct(self, cl, system, text: str, max_calls: Optional[int] = None, look: bool = True,
               photo_store: Optional[LandmarkPhotoStore] = None) -> str:
        """VLM-only baseline: the VLM picks every move itself (no LightNav). Also the --final_approach driver."""
        history: List[str] = []
        views = self.look_around() if look else [jpeg(self.obs["rgb"])]
        schema = DIRECT_PHOTO_SCHEMA if photo_store is not None else DIRECT_SCHEMA
        ref_photos: List[tuple] = []
        motion_calls, photo_calls, consec_photos = 0, 0, 0
        call_cap = max_calls or self.args.max_direct_calls
        max_photo_calls = int(getattr(self.args, "max_photo_calls", 15) or 15)
        while motion_calls < call_cap:
            if self.steps >= self.args.subtask_steps:
                return "step_limit"
            plan = self.ask(cl, system, schema, text, history, views, ref_photos=ref_photos or None)
            ev_kw = {"latency_s": round(self.last_latency, 1), "out_tokens": self.usage[-1]["output"],
                     "where_am_i": plan["where_am_i"], "action": plan["action"], "amount": plan["amount"]}
            if photo_store is not None and plan.get("landmark"):
                ev_kw["landmark"] = plan["landmark"]
            self.event("plan", **ev_kw)
            if plan["action"] in ("stop", "give_up"):
                return f"vlm_{plan['action']}"
            if plan["action"] == "view_landmark" and photo_store is not None:
                query = (plan.get("landmark") or "").strip()
                if photo_calls >= max_photo_calls or consec_photos >= 2:
                    ref_photos = []
                    motion_calls += 1
                    history.append(f"{len(history) + 1}. view_landmark skipped (move or look_around before inspecting another photo)")
                    continue
                photo_calls += 1
                consec_photos += 1
                self.photo_lookups = getattr(self, "photo_lookups", 0) + 1
                matched, imgs, info_txt = photo_store.lookup(query, max_photos=1)
                self.event("photo", query=query, matched=matched or "", ok=bool(imgs))
                if imgs:
                    ref_photos = [(matched, info_txt, img) for img in imgs]
                    history.append(f"{len(history) + 1}. viewed stored photo of '{matched}' (shown below); you had seen: {plan['observation']}")
                else:
                    ref_photos = []
                    history.append(f"{len(history) + 1}. view_landmark('{query}') failed: {info_txt}")
                continue
            ref_photos = []
            consec_photos = 0
            motion_calls += 1
            if plan["action"] == "look_around":
                history.append(f"{len(history) + 1}. (looked around)")
                views = self.look_around()
                continue
            if plan["action"] == "forward":
                m = min(max(float(plan["amount"]), 0.25), 3.0)
                how = self.forward(m)
                history.append(f"{len(history) + 1}. forward {m:.2f} m -> {how}; you had seen: {plan['observation']}")
            else:
                deg = min(max(float(plan["amount"]), -180.0), 180.0)
                self.turn(deg)
                history.append(f"{len(history) + 1}. turn {deg:+.0f} deg; you had seen: {plan['observation']}")
            views = [jpeg(self.obs["rgb"])]
        return "vlm_limit"


def main():
    parser = argparse.ArgumentParser(description="GOAT-Bench: zero-shot LightNav-0 vs landmark planner + LightNav-0 vs VLM-only")
    parser.add_argument("--model_path", required=True)
    parser.add_argument("--policy", default="lightnav", choices=["lightnav", "internvla_n1"],
                        help="Local driving VLA for zeroshot/landmark modes (default: lightnav)")
    parser.add_argument("--internnav_root", default=None,
                        help="Path to InternNav repo checkout for --policy internvla_n1 (default: ~/robonav/InternNav)")
    parser.add_argument("--internvla_attn", default="sdpa", choices=["sdpa", "flash_attention_2", "eager"],
                        help="Attention implementation for InternVLA-N1 (default: sdpa)")
    parser.add_argument("--backend", default="vllm_local")
    parser.add_argument("--gpu_memory_utilization", type=float, default=0.65)
    parser.add_argument("--env", default="tcp://127.0.0.1:5560")
    parser.add_argument("--env_timeout_s", type=int, default=600, help="raise for a shared env server (resets wait for other clients)")
    parser.add_argument("--shard", type=int, nargs=2, metavar=("I", "N"), help="--goals: run only goals i, i+N, i+2N, ...")
    parser.add_argument("--maps", help="Dir of landmark.annotate outputs, one per scene: <maps>/<scene>/landmark_map.md")
    parser.add_argument("--tours", default=None,
                        help="Optional dir of walkthrough tour frames (<tours>/<scene>/frames) for vlm_map_photo (auto-resolved from landmark_map.json or <maps>/<scene>/keyframes)")
    parser.add_argument("--max_photo_calls", type=int, default=15,
                        help="Max view_landmark photo lookups per subtask in vlm_map_photo")
    parser.add_argument("--episodes", type=int, nargs="+", help="Episode indices in the env's split")
    parser.add_argument("--goals", help="JSON list of {episode, subtask, position, heading}: run only that subtask, "
                                        "starting from that pose (robo_nav.habitat.far_goals); instead of --episodes")
    parser.add_argument("--from_env", action="store_true",
                        help="Pull (episode, mode) jobs dynamically from serve_shared --jobs via next_job")
    parser.add_argument("--modes", nargs="+", default=["zeroshot", "landmark"],
                        choices=["zeroshot", "landmark", "landmark_photo", "landmark_vlm", "landmark_vlm_photo", "vlm", "vlm_map", "vlm_map_photo"])
    parser.add_argument("--out", required=True)
    parser.add_argument("--subtask_steps", type=int, default=500, help="Policy steps per subtask (dt = 1 s)")
    parser.add_argument("--budget_factor", type=float, default=None,
                        help="Per-subtask step budget = ceil(F x shortest-path time at full speed) = ceil(F x geodesic / 0.25 m/s), "
                             "instead of --subtask_steps; the env's per-step track rescores any smaller F (goal_report)")
    parser.add_argument("--min_subtask_steps", type=int, default=0,
                        help="With --budget_factor: floor on the per-subtask budget (0 = none)")
    parser.add_argument("--max_subtask_steps", type=int, default=0,
                        help="With --budget_factor: cap on the per-subtask budget (0 = none)")
    parser.add_argument("--instruction_steps", type=int, default=60, help="Policy steps per planner instruction")
    parser.add_argument("--stall_steps", type=int, default=8, help="End an instruction after this many blocked steps")
    parser.add_argument("--spin_out_steps", type=int, default=0,
                        help="End a LightNav-0 drive after this many policy steps in a row without forward motion "
                             f"(< {SPIN_OUT_MIN_LIN} m/s, i.e. turning in place to search); zeroshot: ends the subtask, "
                             "landmark: ends the instruction. 0 = off (sim default)")
    parser.add_argument("--spin_guard_deg", type=float, default=0,
                        help="LightNav-0 may turn in place at most this many deg in a row (signed); further in-place "
                             "turns become straight full-speed steps. 0 = off (sim default)")
    parser.add_argument("--max_planner_calls", type=int, default=20, help="Per subtask")
    parser.add_argument("--max_driver_calls", type=int, default=10, help="VLM driver calls per planner instruction in landmark_vlm")
    parser.add_argument("--max_direct_calls", type=int, default=60, help="VLM calls per subtask in vlm/vlm_map")
    parser.add_argument("--effort", default="medium")
    parser.add_argument("--actuation_noise", type=float, nargs=2, metavar=("LIN_SD", "ANG_SD_DEG"),
                        help="Gaussian actuation noise in the env: speed x (1 + N(0, LIN_SD)), turn rate + N(0, ANG_SD_DEG) deg/s; off by default")
    parser.add_argument("--noise_seed", type=int, default=0)
    parser.add_argument("--verify_arrival", type=int, default=0,
                        help="landmark modes: check up to N 'arrived' calls per subtask against a fresh look-around (0 = off)")
    parser.add_argument("--final_approach", type=int, default=0,
                        help="landmark modes: after 'arrived', up to N VLM calls of small moves to get right next to the goal (0 = off)")
    parser.add_argument("--floors", action="store_true",
                        help="tag map landmarks with floors (<maps>/<scene>/floors.json, robo_nav.habitat.floors) and tell the planner the robot's floor")
    parser.add_argument("--arrive_prompt", default="old", choices=sorted(ARRIVE),
                        help="When the planner/VLM may stop (landmark.planner.ARRIVE); 'old' = the first val_unseen run")
    parser.add_argument("--hfov", type=float, default=None,
                        help="Camera horizontal FOV in deg (default: env info['hfov_deg'], e.g. 52.5 on myAGV, else 120)")
    parser.add_argument("--camera", default=None,
                        help="Camera mount height description override (default: from env info['camera_height_m'] or ~0.9 m)")
    parser.add_argument("--look_views", type=int, default=None,
                        help="Views per 360 look_around (default: 8, raised automatically if hfov < 48 deg)")
    parser.add_argument("--policy_yaw_scale", type=float, default=1.0,
                        help="Scale LightNav-0 angular velocity (e.g. 0.5 on narrow 52.5 deg camera if visual servoing overshoots)")
    args = parser.parse_args()
    if sum([bool(args.episodes), bool(args.goals), bool(args.from_env)]) != 1:
        parser.error("give exactly one of --episodes / --goals / --from_env")
    os.makedirs(args.out, exist_ok=True)
    env = EnvClient(args.env, timeout_ms=args.env_timeout_s * 1000)

    def iter_jobs():
        if args.from_env:
            while True:
                job = env.call("next_job")["job"]
                if job is None:
                    return
                yield int(job["episode"]), job.get("only"), job.get("start"), job["mode"]
        elif args.goals:
            with open(args.goals) as f:
                items = [(g["episode"], g["subtask"], g) for g in json.load(f)]
            if args.shard:
                items = items[args.shard[0]::args.shard[1]]
            for idx, only, start in items:
                for mode in args.modes:
                    yield idx, only, start, mode
        else:
            for idx in args.episodes:
                for mode in args.modes:
                    yield idx, None, None, mode

    policy, cl = None, None
    try:
        for idx, only, start, mode in iter_jobs():
            name = f"ep{idx:04d}" if only is None else f"g{idx:04d}_{only:02d}"
            path = os.path.join(args.out, f"{name}_{mode}.json")
            if os.path.exists(path) and json.load(open(path))["ended"] != "planner_error":
                continue
            noise = ({"lin": args.actuation_noise[0], "ang_deg": args.actuation_noise[1], "seed": args.noise_seed}
                     if args.actuation_noise else None)
            reply = env.call("reset", {"episode": idx, **({"noise": noise} if noise else {})})
            obs, info = reply["obs"], reply["info"]
            if start is not None and start.get("position") is not None:
                obs = env.call("teleport", {"position": start["position"], "heading": start["heading"]})["obs"]
            scene = os.path.basename(os.path.normpath(info["scene_id"])).split(".")[0]
            print(f"== ep {idx} ({scene}) {mode}: {len(info['subtasks'])} subtasks", flush=True)
            if policy is None and mode in ("zeroshot", "landmark", "landmark_photo"):
                policy = build_policy(args, info)
            map_md, system = None, None
            floors, photo_store = None, None
            uses_photos = mode in ("vlm_map_photo", "landmark_photo", "landmark_vlm_photo")
            if mode in ("landmark", "landmark_photo", "landmark_vlm", "landmark_vlm_photo", "vlm_map", "vlm_map_photo"):
                with open(os.path.join(args.maps, scene, "landmark_map.md")) as f:
                    map_md = f.read()
                if args.floors:
                    with open(os.path.join(args.maps, scene, "floors.json")) as f:
                        floors = json.load(f)
                    map_md = annotate_map_md(map_md, floors)
                if uses_photos:
                    photo_store = LandmarkPhotoStore(os.path.join(args.maps, scene), tours_dir=args.tours)
            cam = camera_desc(info, args.camera)
            hfov = resolve_hfov(info, args.hfov)
            n_views = look_around_views(hfov, args.look_views)
            if mode in ("landmark", "landmark_photo", "landmark_vlm", "landmark_vlm_photo"):
                system = planner_system(map_md, cam, args.arrive_prompt, hfov_deg=hfov, with_photos=uses_photos)
            elif mode in ("vlm", "vlm_map", "vlm_map_photo"):
                system = direct_system(map_md, args.arrive_prompt, camera=cam, hfov_deg=hfov,
                                       n_views=n_views, with_photos=uses_photos)
            if mode != "zeroshot":
                cl = cl or make_client()
            run = Run(env, policy, args, obs, info)
            if floors and len(floors["levels"]) > 1:
                run.floor_levels = floors["levels"]
            results, ended_ep = [], "done"
            for k, sub in enumerate(info["subtasks"]):
                if only is not None and k != only:
                    continue
                if sub["text"] is None:
                    results.append({"subtask": k, **sub, "ended": "skipped"})
                    continue
                run.steps = 0
                began = env.call("begin", {"subtask": k})
                geo = began["geodesic_m"]
                if "obs" in began:  # real robot: the operator carried it to this subtask's start mark
                    run.obs = began["obs"]
                    run.event("chain_reset", mark=began.get("chain_reset"))
                if args.budget_factor:
                    args.subtask_steps = max(1, math.ceil(args.budget_factor * geo / info["lin_vel_range"][1]))
                    if args.min_subtask_steps:
                        args.subtask_steps = max(args.subtask_steps, args.min_subtask_steps)
                    if args.max_subtask_steps:
                        args.subtask_steps = min(args.subtask_steps, args.max_subtask_steps)
                run.event("subtask", k=k, type=sub["type"], text=sub["text"], geodesic_m=round(geo, 2))
                try:
                    if mode == "zeroshot":
                        ended = run.zeroshot(sub["text"])
                    elif mode in ("landmark", "landmark_photo", "landmark_vlm", "landmark_vlm_photo"):
                        ended = run.landmark(cl, system, sub["text"],
                                             vlm_driver=mode in ("landmark_vlm", "landmark_vlm_photo"),
                                             photo_store=photo_store)
                    else:
                        ended = run.direct(cl, system, sub["text"], photo_store=photo_store)
                except PlannerError as exc:
                    run.event("planner_error", error=str(exc))
                    ended_ep = "planner_error"
                    break
                score = env.call("score", {"subtask": k})
                score.pop("status", None)
                results.append({"subtask": k, **sub, "ended": ended, "steps": run.steps,
                                "budget_steps": args.subtask_steps, **score})
                print(f"   -> subtask {k} {sub['type']}: {'SUCCESS' if score['success'] else 'miss'} "
                      f"{score['distance_to_goal']:.2f} m, SPL {score['spl']:.2f}, {run.steps} steps, {ended}", flush=True)
            out = {"episode": idx, "only_subtask": only, "start": start, "scene": scene, "mode": mode,
                   "policy": args.policy if mode in ("zeroshot", "landmark") else None,
                   "vlm_model": model_name() if mode != "zeroshot" else None,
                   "arrive_prompt": args.arrive_prompt, "noise": noise,
                   "hfov_deg": round(hfov, 2), "camera": cam, "budget_factor": args.budget_factor, "verify_arrival": args.verify_arrival, "final_approach": args.final_approach, "floors": args.floors, "ended": ended_ep,
                   "planner_s": round(run.planner_s, 1), "usage": usage_summary(run.usage),
                   **({"photo_lookups": getattr(run, "photo_lookups", 0)} if uses_photos else {}),
                   "subtasks": results, "log": run.log}
            with open(path, "w") as f:
                json.dump(out, f, indent=1, default=float)
    finally:
        env.close()
    summarize(args.out)


def summarize(run_dir: str):
    from glob import glob
    eps = [json.load(open(p)) for p in sorted(glob(os.path.join(run_dir, "ep*.json")) + glob(os.path.join(run_dir, "g*.json")))]
    for mode in sorted({e["mode"] for e in eps}):
        if any(e.get("usage", {}).get("calls") for e in eps if e["mode"] == mode):
            print(f"\n[{mode}]", end="")
            print_cost([e for e in eps if e["mode"] == mode])
    outages = [e for e in eps if e["ended"] == "planner_error"]
    if outages:
        print(f"\n{len(outages)} episode(s) cut short by a planner API failure, left out below")
    eps = [e for e in eps if e["ended"] != "planner_error"]
    print("\nmode       type          subtasks  success   SPL")
    for mode in sorted({e["mode"] for e in eps}):
        subs = [s for e in eps if e["mode"] == mode for s in e["subtasks"] if s["ended"] != "skipped"]
        for kind in ["all"] + sorted({s["type"] for s in subs}):
            g = [s for s in subs if kind == "all" or s["type"] == kind]
            if g:
                print(f"{mode:<10} {kind:<12} {len(g):>8}  {np.mean([s['success'] for s in g]):>7.1%}  "
                      f"{np.mean([s['spl'] for s in g]):>5.3f}")


if __name__ == "__main__":
    main()
