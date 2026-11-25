"""Offline tests for robo_nav/real/myagv_env.py: the fake robot (UDP CMDV receiver with the Pi's 0.3 s
watchdog + kinematics + synthetic sensors) driven through goat_nav's own EnvClient and Run, so the
protocol is exercised exactly as in a real trial.

  python -m pytest tests/test_myagv_env.py -q
  MYAGV_SERVER=container python -m pytest tests/test_myagv_env.py -q   # server in the fastlivo container (py3.8)
"""

import json
import math
import os
import signal
import socket
import struct
import subprocess
import sys
import time
import types
from argparse import Namespace

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "robo_nav", "real"))
import myagv_env as M  # noqa: E402

# goat_nav imports the robo_nav package, whose __init__ pulls torch/cv2 (scale_calibration, moge_cue):
# stub just those two modules, nothing goat_nav itself uses.
for _name, _attrs in (("robo_nav.scale_calibration", ("MetricScaleSolver", "MetricCue", "MetricCueType")),
                      ("robo_nav.moge_cue", ("moge_metric_cue", "moge_depth_at_pixel", "load_moge_model"))):
    _mod = types.ModuleType(_name)
    for _a in _attrs:
        setattr(_mod, _a, None)
    sys.modules.setdefault(_name, _mod)
from robo_nav.habitat import goat_nav  # noqa: E402

IN_CONTAINER = os.environ.get("MYAGV_SERVER") == "container"
WORK = os.path.join(ROOT, "sim_data", "real", "_test")
ROOM = [[-0.1, -0.1, 6.0, 0.0], [-0.1, 5.0, 6.0, 5.1], [-0.1, -0.1, 0.0, 5.1], [6.0, -0.1, 6.1, 5.1],
        [3.0, 0.0, 3.1, 3.5]]  # 6 x 5 m room, interior wall x = 3.0 from y = 0 to 3.5


def free_port() -> int:
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    p = s.getsockname()[1]
    s.close()
    return p


def write_room_pcd(path: str):
    """Synthetic FAST-LIVO2-like map of ROOM: floor + ceiling (2.8 m) + walls, binary PCD."""
    rng = np.random.default_rng(0)
    pts = []
    for z, n in ((0.0, 4000), (2.8, 4000)):
        pts.append(np.column_stack([rng.uniform(0, 6, n), rng.uniform(0, 5, n), np.full(n, z)]))
    for x0, y0, x1, y1 in ROOM:
        n = int(400 * max(x1 - x0, y1 - y0))
        pts.append(np.column_stack([rng.uniform(x0, x1, n), rng.uniform(y0, y1, n), rng.uniform(0.0, 2.8, n)]))
    xyz = np.concatenate(pts).astype(np.float32)
    head = ("# .PCD v0.7\nVERSION 0.7\nFIELDS x y z\nSIZE 4 4 4\nTYPE F F F\nCOUNT 1 1 1\n"
            f"WIDTH {len(xyz)}\nHEIGHT 1\nVIEWPOINT 0 0 0 1 0 0 0\nPOINTS {len(xyz)}\nDATA binary\n")
    with open(path, "wb") as f:
        f.write(head.encode() + xyz.tobytes())


def srv_path(p: str) -> str:
    return p.replace(ROOT, "/robo-nav") if IN_CONTAINER else p


def python_cmd():
    if IN_CONTAINER:
        return ["docker", "exec", "-e", "PYTHONPATH=/fastlivo/data/py38-deps", "fastlivo", "python3"]
    return [sys.executable]


@pytest.fixture(scope="module")
def setup():
    os.makedirs(WORK, exist_ok=True)
    pcd, grid = os.path.join(WORK, "room.pcd"), os.path.join(WORK, "grid.npz")
    write_room_pcd(pcd)
    out = subprocess.run(python_cmd() + [srv_path(os.path.join(ROOT, "robo_nav/real/myagv_env.py")), "grid",
                         "--pcd", srv_path(pcd), "--out", srv_path(grid)], capture_output=True, text=True, check=True)
    gmeta = json.loads(out.stdout.strip().splitlines()[-1])
    marks = {"S1": {"position": [1.0, 0.0, 1.0], "heading": 0.0},
             "G1": {"position": [4.5, 0.0, 1.0], "heading": 0.0},
             "G2": {"position": [1.0, 0.0, 4.0], "heading": 0.0}}
    with open(os.path.join(WORK, "marks.json"), "w") as f:
        json.dump(marks, f)
    manifest = {"scene": "fake_room", "marks": "marks.json", "grid": "grid.npz", "episodes": [
        {"episode_id": "E0_behind_wall", "start": "S1", "tasks": [{"category": "fridge", "type": "object", "goals": ["G1"]}]},
        {"episode_id": "E1_desc", "start": "S1", "tasks": [
            {"category": "mirror", "type": "description", "text": "the mirror by the door", "goals": ["G2"]}]}]}
    with open(os.path.join(WORK, "trials.json"), "w") as f:
        json.dump(manifest, f)
    return {"grid": gmeta, "manifest": os.path.join(WORK, "trials.json")}


@pytest.fixture(scope="module")
def server(setup):
    port, pi_port = free_port(), free_port()
    out_dir = os.path.join(WORK, "runs")
    cmd = python_cmd() + [srv_path(os.path.join(ROOT, "robo_nav/real/myagv_env.py")), "serve", "--fake", "--yes",
                          "--manifest", srv_path(setup["manifest"]), "--out", srv_path(out_dir),
                          "--port", str(port), "--fake_pi_port", str(pi_port), "--stale_wait_s", "1.0"]
    log = open(os.path.join(WORK, "server.log"), "w")
    proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT)
    time.sleep(2.0 if IN_CONTAINER else 1.0)
    env = goat_nav.EnvClient(f"tcp://127.0.0.1:{port}", timeout_ms=60000)
    yield env, proc, out_dir
    try:
        env.close()
    except Exception:
        pass
    proc.wait(timeout=10)
    log.close()


def run_for(env, info, obs):
    args = Namespace(subtask_steps=200, stall_steps=8)
    return goat_nav.Run(env, None, args, obs, info)


# -- pure functions ------------------------------------------------------------------------------
def test_velocity_mapping_matches_goat_nav_inverse():
    lo, hi = M.ANG_VEL_RANGE
    for deg in (-28.6, -10.0, 0.0, 16.4, 28.6):
        raw = 2 * (deg - lo) / (hi - lo) - 1  # goat_nav.Run.turn
        assert M.raw_to_vel(-1.0, raw, M.LIN_VEL_RANGE, M.ANG_VEL_RANGE) == pytest.approx((0.0, deg))
    llo, lhi = M.LIN_VEL_RANGE
    for v in (0.05, 0.1, 0.15):
        raw = 2 * (v - llo) / (lhi - llo) - 1  # goat_nav.Run.forward
        assert M.raw_to_vel(raw, 0.0, M.LIN_VEL_RANGE, M.ANG_VEL_RANGE)[0] == pytest.approx(v)
    assert M.raw_to_vel(5.0, 5.0, M.LIN_VEL_RANGE, M.ANG_VEL_RANGE) == pytest.approx((0.15, 28.6))  # clipped


def test_camera_pipeline_and_fov():
    img = np.zeros((1024, 1280, 3), np.uint8)
    img[152:872] = 200  # exactly the 16:9 center crop
    out = M.crop_resize(img)
    assert out.shape == (270, 480, 3) and out.dtype == np.uint8 and out.min() == 200
    assert M.hfov_deg(1296.90951) == pytest.approx(52.55, abs=0.05)


def test_livox_custom_msg_parse():
    pts = np.zeros(3, dtype=M.LIVOX_PT)
    pts["x"], pts["y"], pts["z"] = [1, 2, 3], [4, 5, 6], [7, 8, 9]
    frame = b"livox_frame"
    buf = struct.pack("<IIII", 7, 1, 2, len(frame)) + frame + struct.pack("<QIB3s", 123, 3, 0, b"\0\0\0")
    buf += struct.pack("<I", 3) + pts.tobytes()
    assert np.allclose(M.parse_livox_custom(buf), [[1, 4, 7], [2, 5, 8], [3, 6, 9]])


def test_stop_zone_and_blind_zone():
    a = Namespace(lidar_yaw=0.0, lidar_xyz=[0.0, 0.0, 0.3683], footprint_half=[0.155, 0.118], side_margin=0.03,
                  floor_clear=0.03, max_obstacle_z=1.2, stop_distance=0.15)
    wall = np.array([[0.25, y, 0.0] for y in np.linspace(-0.1, 0.1, 10)], np.float32)  # 0.095 m past the bumper
    n, ahead, _ = M.stop_zone(wall, a)
    assert n == 10 and ahead == pytest.approx(0.095, abs=1e-3)
    assert M.stop_zone(wall + [0.5, 0, 0], a)[0] == 0  # 0.6 m out: outside the zone
    assert M.stop_zone(wall + [0, 0.5, 0], a)[0] == 0  # beside the robot
    br = M.blind_zone_report()
    assert 0.3 < br["min_visible_z_at_stop_edge_m"] < br["min_visible_z_at_bumper_m"] < 0.37
    assert br["floor_first_visible_at_m"] == pytest.approx(3.0, abs=0.05)


def test_grid_geodesic_goes_around_wall(setup):
    g = M.Grid(os.path.join(WORK, "grid.npz"))
    f = g.field([(4.5, 1.0)])
    d = g.lookup(f, 1.0, 1.0)
    straight = 3.5
    assert setup["grid"]["floor_z"] == pytest.approx(0.0, abs=0.02)
    assert 6.0 < d < 8.0 and d > straight + 2  # around the wall end at y = 3.5 (+ inflation)
    assert g.lookup(f, 4.5, 1.0) <= 0.05 * 2 ** .5 + 1e-6  # both ends snap to cell centers


# -- protocol, through goat_nav's client -----------------------------------------------------------
def test_reset_info_and_obs(server):
    env, _, _ = server
    reply = env.call("reset", {"episode": 0})
    obs, info = reply["obs"], reply["info"]
    assert set(obs) == {"rgb"} and obs["rgb"].shape == (270, 480, 3) and obs["rgb"].dtype == np.uint8
    for k in ("episode_index", "episode_id", "scene_id", "subtasks", "habitat_time_step", "lin_vel_range",
              "ang_vel_range", "pose"):
        assert k in info
    assert tuple(info["lin_vel_range"]) == (0.0, 0.15) and tuple(info["ang_vel_range"]) == (-28.6, 28.6)
    assert info["habitat_time_step"] == 1.0 and info["scene_id"] == "fake_room"
    assert info["subtasks"] == [{"category": "fridge", "type": "object", "text": "Find the fridge."}]
    assert info["pose"]["position"] == pytest.approx([1.0, 0.0, 1.0], abs=0.02)
    assert info["hfov_deg"] == pytest.approx(52.55, abs=0.05)


def test_turn_forward_lookaround_and_scoring(server):
    env, _, out_dir = server
    reply = env.call("reset", {"episode": 0})
    run = run_for(env, reply["info"], reply["obs"])
    geo = env.call("begin", {"subtask": 0})["geodesic_m"]
    assert 6.0 < geo < 8.0
    h0 = env.call("pose")["pose"]["heading"]
    run.turn(90)
    assert run.steps == 4  # 28.6 + 28.6 + 28.6 + 4.2 deg
    turned = math.degrees(M.wrap(env.call("pose")["pose"]["heading"] - h0))
    assert turned == pytest.approx(90, abs=8)
    run.turn(-90)
    p0 = env.call("pose")["pose"]["position"]
    assert run.forward(0.5) == "done"
    p1 = env.call("pose")["pose"]["position"]
    # goat_nav.forward: 0.15 + 0.15 + 0.15, then 0.5 - 0.45 is a hair under its 0.05 m cutoff
    assert run.steps == 4 + 4 + 3
    assert math.hypot(p1[0] - p0[0], p1[2] - p0[2]) == pytest.approx(0.45, abs=0.05)
    views = run.look_around()
    assert len(views) == 8 and run.steps == 4 + 4 + 3 + 16  # 45 deg = 28.6 + 16.4
    stats = env.call("fake")["stats"]
    assert stats["max_speed"] <= 0.15 + 1e-6 and stats["seq_gaps"] == 0 and stats["bad"] == 0
    score = env.call("score", {"subtask": 0})
    assert not score["success"] and score["success_distance"] == 1.0
    assert len(score["track"]) == run.steps and score["path_m"] == pytest.approx(0.45, abs=0.1)
    img = score["final_image"]
    assert os.path.exists(ROOT + img[len("/robo-nav"):] if img.startswith("/robo-nav/") else img)
    assert set(score["success_at"]) == {"0.5", "1.0", "1.5"}


def test_success_and_spl(server):
    env, _, _ = server
    reply = env.call("reset", {"episode": 1})
    assert reply["info"]["subtasks"][0]["text"] == "the mirror by the door"
    run = run_for(env, reply["info"], reply["obs"])
    geo = env.call("begin", {"subtask": 0})["geodesic_m"]
    assert geo == pytest.approx(3.0, abs=0.15)  # straight up the free left side
    run.turn(90)
    for _ in range(3):
        run.forward(0.75)
    score = env.call("score", {"subtask": 0})
    assert score["success"] and score["distance_to_goal"] < 1.0
    assert 0.5 < score["spl"] <= 1.0


def test_stop_action(server):
    env, _, _ = server
    env.call("reset", {"episode": 0})
    info = env.call("step", {"action": "velocity_control", "action_args": {"linear_velocity": -1.0, "angular_velocity": 0.0}})["info"]
    assert info["stopped"] and not info["collided"]


def test_obstacle_estop_blocks_forward_but_not_turning(server):
    env, _, _ = server
    reply = env.call("reset", {"episode": 0})
    run = run_for(env, reply["info"], reply["obs"])
    env.call("fake", {"obstacle_ahead": 0.10})
    time.sleep(0.2)
    p0 = env.call("pose")["pose"]
    assert run.forward(1.0) == "blocked"
    p1 = env.call("pose")["pose"]
    assert math.hypot(p1["position"][0] - p0["position"][0], p1["position"][2] - p0["position"][2]) < 0.02
    run.turn(30)
    assert abs(M.wrap(env.call("pose")["pose"]["heading"] - p0["heading"])) > math.radians(20)
    env.call("fake", {"obstacle_ahead": None})


def test_real_wall_stops_before_contact(server):
    env, _, _ = server
    reply = env.call("reset", {"episode": 0})
    run = run_for(env, reply["info"], reply["obs"])
    env.call("fake", {"pose": [2.3, 1.0, 0.0]})  # facing the interior wall (x = 3.0), 0.55 m from the bumper
    time.sleep(0.2)
    how = run.forward(3.0)
    x = env.call("fake")["true_pose"][0]
    assert how == "blocked"
    gap = 3.0 - (x + 0.155)
    assert 0.0 < gap <= 0.16  # stopped inside the 0.15 m zone, never touched the wall


def test_stale_odometry_stops_and_errors(server):
    env, _, _ = server
    env.call("reset", {"episode": 0})
    env.call("fake", {"drop": {"odom": True}})
    time.sleep(0.6)
    with pytest.raises(RuntimeError, match="stale"):
        env.call("step", {"action": "velocity_control", "action_args": {"linear_velocity": 1.0, "angular_velocity": 0.0}})
    env.call("fake", {"drop": {"odom": False}})
    time.sleep(0.3)
    env.call("pose")  # still serving


def test_watchdog_stops_the_robot_between_steps(server):
    env, _, _ = server
    env.call("reset", {"episode": 0})
    trips0 = env.call("fake")["stats"]["watchdog_trips"]
    env.call("step", {"action": "velocity_control", "action_args": {"linear_velocity": 1.0, "angular_velocity": 0.0}})
    p0 = env.call("fake")["true_pose"]
    time.sleep(0.8)
    p1 = env.call("fake")["true_pose"]
    assert math.hypot(p1[0] - p0[0], p1[1] - p0[1]) < 0.01  # explicit zeros: no coasting between steps
    assert env.call("fake")["stats"]["watchdog_trips"] == trips0  # the stop came from us, not the watchdog


def test_jsonl_log(server):
    _, _, out_dir = server
    with open(os.path.join(out_dir, "steps.jsonl")) as f:
        recs = [json.loads(line) for line in f]
    kinds = {r["event"] for r in recs}
    assert {"reset", "placed", "begin", "step", "score", "error"} <= kinds
    moving = [r for r in recs if r["event"] == "step" and not r["stopped"]]
    assert all({"lin", "ang_deg", "moved_m", "collided", "estop", "pose", "ages"} <= set(r) for r in moving)


@pytest.mark.skipif(IN_CONTAINER, reason="docker exec does not forward SIGINT to the server")
def test_ctrl_c_mid_step_stops_and_exits(setup):
    port, pi_port = free_port(), free_port()
    out_dir = os.path.join(WORK, "runs_sigint")
    proc = subprocess.Popen([sys.executable, os.path.join(ROOT, "robo_nav/real/myagv_env.py"), "serve", "--fake", "--yes",
                             "--manifest", setup["manifest"], "--out", out_dir, "--port", str(port),
                             "--fake_pi_port", str(pi_port)], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    time.sleep(1.0)
    import threading
    import zmq
    ctx = zmq.Context()
    s = ctx.socket(zmq.REQ)
    s.setsockopt(zmq.LINGER, 0)
    s.connect(f"tcp://127.0.0.1:{port}")
    import pickle
    s.send(pickle.dumps({"command": "reset", "data": {"episode": 0}}, protocol=4))
    s.recv()
    s.send(pickle.dumps({"command": "step", "data": {"action": "velocity_control",
                                                     "action_args": {"linear_velocity": 1.0, "angular_velocity": 0.0}}}, protocol=4))
    threading.Timer(0.4, lambda: proc.send_signal(signal.SIGINT)).start()
    out, _ = proc.communicate(timeout=10)
    s.close()
    ctx.term()
    assert "interrupted: wheels stopped" in out
    with open(os.path.join(out_dir, "steps.jsonl")) as f:
        assert json.loads(f.readlines()[-1])["event"] == "close"


def test_no_lidar_chain_scores_by_operator_and_resets_on_failure(setup):
    """--no_lidar chained episode: marks without coordinates, route length from the manifest, operator scoring
    (--yes = no answer = failure), and a carry to the previous goal's mark before the next subtask."""
    manifest = {"scene": "chain_room", "episodes": [
        {"episode_id": "O1", "start": "S0", "tasks": [
            {"category": "fridge", "type": "object", "goals": ["G_fridge"], "route_m": 3.0},
            {"category": "lamp", "type": "description", "text": "the floor lamp", "goals": ["G_lamp"],
             "route_m": 12.0}]}]}
    path = os.path.join(WORK, "chain.json")
    with open(path, "w") as f:
        json.dump(manifest, f)
    port, pi_port = free_port(), free_port()
    out_dir = os.path.join(WORK, "runs_chain")
    import shutil
    shutil.rmtree(out_dir, ignore_errors=True)  # steps.jsonl is opened in append mode
    cmd = python_cmd() + [srv_path(os.path.join(ROOT, "robo_nav/real/myagv_env.py")), "serve", "--fake", "--yes",
                          "--no_lidar", "--manifest", srv_path(path), "--out", srv_path(out_dir),
                          "--port", str(port), "--fake_pi_port", str(pi_port), "--stale_wait_s", "1.0"]
    log = open(os.path.join(WORK, "server_chain.log"), "w")
    proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT)
    time.sleep(2.0 if IN_CONTAINER else 1.0)
    env = goat_nav.EnvClient(f"tcp://127.0.0.1:{port}", timeout_ms=60000)
    try:
        info = env.call("reset", {"episode": 0})["info"]
        assert [s["text"] for s in info["subtasks"]] == ["Find the fridge.", "the floor lamp"]
        b0 = env.call("begin", {"subtask": 0})
        assert b0["geodesic_m"] == 3.0 and "obs" not in b0  # first subtask starts where reset put it
        s0 = env.call("score", {"subtask": 0})
        assert s0["scored_by"] == "operator_tape" and s0["success"] is False and s0["goal_in_view"] is None
        assert math.isnan(s0["distance_to_goal"]) and math.isnan(s0["spl"]) and "path_m_approx" in s0
        b1 = env.call("begin", {"subtask": 1})  # subtask 0 failed -> carried to G_fridge
        assert b1["geodesic_m"] == 12.0 and b1["chain_reset"] == "G_fridge"
        assert b1["obs"]["rgb"].shape == (270, 480, 3)
    finally:
        env.close()
        proc.wait(timeout=10)
        log.close()
    with open(os.path.join(out_dir, "steps.jsonl")) as f:
        recs = [json.loads(line) for line in f]
    assert [r["placement"]["mark"] for r in recs if r["event"] == "chain_reset"] == ["G_fridge"]


def test_spin_out_ends_a_zeroshot_drive_that_only_turns(server):
    """--spin_out_steps: a policy that keeps turning in place is cut off after N steps (and off = unchanged)."""
    env, _, _ = server
    reply = env.call("reset", {"episode": 0})

    class TurnInPlace:
        def reset(self, _):
            pass

        def act(self, obs, _):  # lin = 0 m/s, ang = +28.6 deg/s
            return {"action": "velocity_control", "action_args": {"linear_velocity": -1.0, "angular_velocity": 1.0}}

    run = goat_nav.Run(env, TurnInPlace(), Namespace(subtask_steps=12, stall_steps=8, spin_out_steps=5),
                       reply["obs"], reply["info"])
    assert run.zeroshot("Find the fridge.") == "spun_out" and run.steps == 5
    run = goat_nav.Run(env, TurnInPlace(), Namespace(subtask_steps=6, stall_steps=8, spin_out_steps=0),
                       reply["obs"], reply["info"])
    assert run.zeroshot("Find the fridge.") == "step_limit" and run.steps == 6
