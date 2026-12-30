"""Tests for serve_shared non-blocking wait, anti-starvation, stale eviction, and EnvClient.close()."""

import os
import socket
import threading
import time

import pytest

from robo_nav.habitat.goat_env import serve_shared
from robo_nav.habitat.goat_nav import EnvClient


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class _FakeAgent:
    def __init__(self):
        self.state = {"pos": [0.0, 0.0, 0.0]}

    def get_state(self):
        return dict(self.state)

    def set_state(self, st, reset_sensors=False):
        self.state = dict(st)


class _FakeSim:
    def __init__(self):
        self._agent = _FakeAgent()

    def get_agent(self, idx):
        return self._agent


class _FakeEnv:
    def __init__(self, scenes_by_ep):
        self.split = "val_unseen"
        self.data = "/fake"
        self.episodes = [{"episode_id": str(i), "scene_id": f"mp3d/{sc}/{sc}.glb"}
                         for i, sc in enumerate(scenes_by_ep)]
        self.scene = None
        self.sim = _FakeSim()
        self.ep = None
        self.steps = 0
        self.sub = {}
        self.noise = None
        self.rng = None
        self.loaded_order = []

    def _load_scene(self, scene: str):
        if scene != self.scene:
            self.scene = scene
            self.loaded_order.append(os.path.basename(scene).split(".")[0])

    def reset(self, episode: int, noise=None):
        self.ep = self.episodes[episode]
        sc = os.path.normpath(os.path.join(self.data, "scene_datasets", self.ep["scene_id"]))
        self._load_scene(sc)
        self.steps = 0
        self.sim.get_agent(0).set_state({"ep": episode})
        return {"obs": {"ep": episode}, "info": {"scene_id": self.ep["scene_id"], "episode_index": episode}}

    def step(self, action):
        self.steps += 1
        return {"obs": {"step": self.steps}, "info": {"stopped": False, "collided": False, "steps": self.steps}}

    def close(self):
        pass


def test_wait_does_not_timeout_and_earliest_scene_prevents_starvation():
    """A client waiting longer than timeout_ms stays alive via 'wait' polling, and an earlier
    trailing scene loads ahead of a later majority scene so trailing retries never starve."""
    # ep 0: scene A, ep 1: scene B (trailing retry), ep 2..4: scene C (majority)
    env = _FakeEnv(["A", "B", "C", "C", "C"])
    port = _free_port()
    addr = f"tcp://127.0.0.1:{port}"
    srv = threading.Thread(target=serve_shared, args=(env, addr),
                           kwargs={"held_stale_s": 5.0, "active_stale_s": 10.0, "poll_ms": 100},
                           daemon=True)
    srv.start()
    time.sleep(0.1)

    results = {}

    def worker(name, eps, work_s):
        # timeout_ms=250 is MUCH shorter than the peer's 0.7s work time — would fail without wait polling.
        c = EnvClient(addr, timeout_ms=250, wait_poll_s=0.05)
        try:
            seen = []
            for ep in eps:
                r = c.call("reset", {"episode": ep})
                seen.append(r["info"]["episode_index"])
                if work_s:
                    time.sleep(work_s)
                    c.call("step", {"action": "noop"})
            results[name] = seen
        finally:
            c.close()

    # c0 starts first on scene A (loads A), holds it for 0.7s (nearly 3x timeout_ms), then wants C.
    # c1 arrives shortly after wanting B (ep 1, earlier than C) -> held until A finishes.
    # c2 arrives on A, finishes quickly, then wants C (ep 3) -> majority wants C (c0+c2) vs B (c1).
    t0 = threading.Thread(target=worker, args=("c0", [0, 2], 0.35))
    t0.start()
    time.sleep(0.05)
    t1 = threading.Thread(target=worker, args=("c1", [1, 4], 0.05))
    t2 = threading.Thread(target=worker, args=("c2", [0, 3], 0.05))
    t1.start()
    t2.start()

    for t in (t0, t1, t2):
        t.join(timeout=10)
        assert not t.is_alive()
    srv.join(timeout=5)
    assert not srv.is_alive()

    assert results == {"c0": [0, 2], "c1": [1, 4], "c2": [0, 3]}
    # B (ep 1) must load BEFORE C (ep 2/3) so c1 is not starved across scenes.
    assert env.loaded_order == ["A", "B", "C"]


def test_stale_held_client_evicted_and_close_after_timeout_safe():
    """A held client that vanishes without closing is evicted after held_stale_s, letting peers
    proceed; and EnvClient.close() after zmq.Again does not raise a secondary ZMQError."""
    import zmq

    env = _FakeEnv(["A", "B", "C"])
    port = _free_port()
    addr = f"tcp://127.0.0.1:{port}"
    srv = threading.Thread(target=serve_shared, args=(env, addr),
                           kwargs={"held_stale_s": 0.3, "active_stale_s": 5.0, "poll_ms": 50},
                           daemon=True)
    srv.start()
    time.sleep(0.1)

    c0 = EnvClient(addr, timeout_ms=2000, wait_poll_s=0.05)
    c0.call("reset", {"episode": 0})  # loads A

    # Raw socket registers as held on B, then abandons without polling or closing.
    ctx = zmq.Context()
    ghost = ctx.socket(zmq.REQ)
    ghost.setsockopt(zmq.LINGER, 0)
    ghost.connect(addr)
    import pickle
    ghost.send(pickle.dumps({"command": "reset", "data": {"episode": 1}}, protocol=4))
    rep = pickle.loads(ghost.recv())
    assert rep == {"status": "wait"}
    ghost.close()
    ctx.term()

    # Wait past held_stale_s so ghost is evicted; c0 moves cleanly to C (not blocked by ghost's B).
    time.sleep(0.45)
    r = c0.call("reset", {"episode": 2})
    assert r["info"]["episode_index"] == 2
    c0.close()
    srv.join(timeout=5)
    assert not srv.is_alive()
    assert env.loaded_order == ["A", "C"]

    # EnvClient.close() after a real zmq.Again timeout must not raise ZMQError.
    dead_port = _free_port()
    c_dead = EnvClient(f"tcp://127.0.0.1:{dead_port}", timeout_ms=100, wait_poll_s=0.05)
    with pytest.raises(zmq.Again):
        c_dead.call("reset", {"episode": 0})
    c_dead.close()  # should not raise ZMQError


def test_dynamic_job_queue_balances_within_scene_and_switches_cleanly():
    """serve_shared with jobs= drains all jobs in the loaded scene dynamically across fast/slow
    clients (avoiding static-shard stragglers) and loads each scene exactly once."""
    env = _FakeEnv(["A", "A", "A", "B", "B"])
    jobs = [
        {"episode": 0, "mode": "vlm", "only": None, "start": None},
        {"episode": 0, "mode": "vlm_map", "only": None, "start": None},
        {"episode": 1, "mode": "vlm", "only": None, "start": None},
        {"episode": 2, "mode": "vlm", "only": None, "start": None},
        {"episode": 2, "mode": "vlm_map", "only": None, "start": None},
        {"episode": 3, "mode": "vlm", "only": None, "start": None},
        {"episode": 4, "mode": "vlm", "only": None, "start": None},
    ]
    port = _free_port()
    addr = f"tcp://127.0.0.1:{port}"
    srv = threading.Thread(target=serve_shared, args=(env, addr),
                           kwargs={"held_stale_s": 5.0, "active_stale_s": 10.0, "poll_ms": 50, "jobs": jobs},
                           daemon=True)
    srv.start()
    time.sleep(0.1)

    done_by = {}

    def worker(name, delay_s):
        c = EnvClient(addr, timeout_ms=500, wait_poll_s=0.03)
        seen = []
        try:
            while True:
                job = c.call("next_job")["job"]
                if job is None:
                    break
                r = c.call("reset", {"episode": job["episode"]})
                assert r["info"]["episode_index"] == job["episode"]
                time.sleep(delay_s)
                c.call("step", {"action": "noop"})
                seen.append((job["episode"], job["mode"]))
        finally:
            c.close()
        done_by[name] = seen

    t_slow = threading.Thread(target=worker, args=("slow", 0.30))
    t_fast1 = threading.Thread(target=worker, args=("fast1", 0.02))
    t_fast2 = threading.Thread(target=worker, args=("fast2", 0.02))
    t_slow.start()
    time.sleep(0.03)
    t_fast1.start()
    t_fast2.start()

    for t in (t_slow, t_fast1, t_fast2):
        t.join(timeout=10)
        assert not t.is_alive()
    srv.join(timeout=5)
    assert not srv.is_alive()

    all_done = [x for xs in done_by.values() for x in xs]
    expected = [(j["episode"], j["mode"]) for j in jobs]
    assert sorted(all_done) == sorted(expected)
    assert len(all_done) == len(expected)
    # Fast workers should pick up more of scene A while slow worker is busy on one job.
    assert len(done_by["fast1"]) + len(done_by["fast2"]) > len(done_by["slow"])
    # Each scene loaded exactly once, in order.
    assert env.loaded_order == ["A", "B"]


def test_dynamic_job_queue_requeues_aborted_and_stale_client_jobs():
    """If a client closes mid-job or dies without closing, serve_shared re-queues its in-flight job."""
    import pickle
    import zmq

    env = _FakeEnv(["A", "A", "B"])
    jobs = [
        {"episode": 0, "mode": "vlm", "only": None, "start": None},
        {"episode": 1, "mode": "vlm", "only": None, "start": None},
        {"episode": 2, "mode": "vlm", "only": None, "start": None},
    ]
    port = _free_port()
    addr = f"tcp://127.0.0.1:{port}"
    srv = threading.Thread(target=serve_shared, args=(env, addr),
                           kwargs={"held_stale_s": 0.25, "active_stale_s": 0.25, "poll_ms": 40, "jobs": jobs},
                           daemon=True)
    srv.start()
    time.sleep(0.1)

    # Keep a healthy peer connected while c1 aborts and ghost vanishes, matching real K>=2 runs.
    c3 = EnvClient(addr, timeout_ms=2000, wait_poll_s=0.03)
    c1 = EnvClient(addr, timeout_ms=2000, wait_poll_s=0.03)
    j1 = c1.call("next_job")["job"]
    assert j1["episode"] == 0
    # c3 claims ep 1 (keeping the server alive when c1 aborts mid-job).
    j3_first = c3.call("next_job")["job"]
    assert j3_first["episode"] == 1
    c1.close()  # simulates crash -> finally: close() -> ep 0 re-queued

    # Client 2 (raw socket) claims the re-queued ep 0 and vanishes without closing.
    ctx = zmq.Context()
    ghost = ctx.socket(zmq.REQ)
    ghost.setsockopt(zmq.LINGER, 0)
    ghost.setsockopt(zmq.RCVTIMEO, 2000)
    ghost.connect(addr)
    ghost.send(pickle.dumps({"command": "next_job", "data": None}, protocol=4))
    j2 = pickle.loads(ghost.recv())["job"]
    assert j2["episode"] == 0
    ghost.close()
    ctx.term()

    # c3 finishes ep 1, waits until ghost is evicted and ep 0 is re-queued, then completes ep 0 and ep 2.
    completed = []
    try:
        c3.call("reset", {"episode": j3_first["episode"]})
        completed.append(j3_first["episode"])
        while True:
            j = c3.call("next_job")["job"]
            if j is None:
                break
            c3.call("reset", {"episode": j["episode"]})
            completed.append(j["episode"])
    finally:
        c3.close()
    srv.join(timeout=5)
    assert not srv.is_alive()
    assert sorted(completed) == [0, 1, 2]
    assert env.loaded_order == ["A", "B"]
