"""
myAGV + Jetson AGX Thor as a GOAT env: the real-robot twin of `robo_nav/habitat/goat_env.py`, served
over the same ZeroMQ pickle REQ/REP protocol so `robo_nav.habitat.goat_nav` runs unchanged
(zeroshot, landmark, landmark_vlm, vlm, vlm_map).

  reset        {"episode": i}           operator puts the robot on episode i's taped start mark
  step         velocity_control         normalized [-1, 1] lin/ang -> CMDV UDP at 20 Hz for DT = 1 s, then 0
  begin        {"subtask": k}           start scoring subtask k (geodesic on the occupancy grid)
  score        {"subtask": k}           result at the current pose (success @ 1.0 m, SPL, per-step track)
  teleport     {"position", "heading"}  operator places the robot at that pose (verified by odometry)
  pose
  close

Hardware path (all on the Thor):
  Hikrobot MV-CA013-21UC  /left_camera/image (1280x1024 rgb8)  -> center-crop 1280x720 -> 480x270
  Livox Mid-360           /livox/lidar (CustomMsg, raw bytes)   -> bumper stop zone (safety only)
  FAST-LIVO2              /aft_mapped_to_init (camera_init, z-up) -> pose for scoring only
  myAGV Raspberry Pi      UDP 10.42.0.1:5802, 32-byte "<4sIddd" CMDV packets (same format as
                          ~/fastlivo/ros2_ws/src/livo_nav2/scripts/cmd_vel_udp_tx.py), Pi zeroes the
                          wheels 0.3 s after the last packet.

Pose convention (what `pose` / `teleport` / marks use): position = [x, z, y] of the base in
camera_init (habitat-like order: index 1 is height), heading = yaw in rad, CCW about +z (+ = left).
Pose, LiDAR and goals never go into `obs`; `obs` is only {"rgb": (270, 480, 3) uint8}.

Frame consistency: camera_init is wherever FAST-LIVO2 started. Start FAST-LIVO2 with the robot on
the taped HOME mark (same heading) for the mapping run, for `mark`, and for every trial session, so
the grid, the marks and the live pose share one frame. `reset`/`teleport` check the placement against
the mark and refuse a misaligned session.

Runs inside the `fastlivo` container (python 3.8, ROS Noetic). Standalone on purpose: importing the
robo_nav package pulls torch. Subcommands:
  serve   the env server (live, --dry_run, or --fake for offline tests)
  check   live sensor / safety-zone check, no motion
  mark    record taped start/goal poses from FAST-LIVO2 on Enter
  grid    FAST-LIVO2 .pcd -> inflated 2D occupancy grid (.npz + .pgm preview) for geodesic scoring

  scripts/real/myagv_env.sh serve --manifest /robo-nav/sim_data/real/lab/trials.json --out /robo-nav/sim_data/real/lab/runs/day3
"""

try:  # first, before numpy/zmq/rospy: on aarch64 a late cv2 import fails ("libgomp ... static TLS block")
    import cv2
except ImportError:  # the offline fake server also runs without it (PIL fallback)
    cv2 = None

import argparse
import datetime
import heapq
import json
import logging
import math
import os
import pickle
import signal
import socket
import struct
import sys
import threading
import time
from typing import Dict, List, Optional, Tuple

import numpy as np

logger = logging.getLogger("myagv_env")

# -- locked design choices (IROS 2027 plan, Part 3) ------------------------------------------------
DT = 1.0
LIN_VEL_RANGE = (0.0, 0.15)  # m/s   (Pi bridge cap: 0.15)
ANG_VEL_RANGE = (-28.6, 28.6)  # deg/s (= 0.50 rad/s, Pi bridge cap)
MIN_ABS_LIN, MIN_ABS_ANG = 0.025, 1.0  # below both = the policy's STOP (as goat_env)
SUCCESS_DISTANCE = 1.0  # m, geodesic to the nearest goal point
EXTRA_SUCCESS = (0.5, 1.5)  # also reported
RESEND_HZ = 20.0
PI_ADDR = ("10.42.0.1", 5802)
CMDV_FMT, CMDV_MAGIC = "<4sIddd", b"CMDV"

# -- camera ----------------------------------------------------------------------------------------
SENSOR_HW = (1024, 1280)
CROP_HW = (720, 1280)  # 16:9 center crop
IMAGE_HW = (270, 480)  # what the agent sees (LightNav / habitat size)
CAMERA_YAML = "/fastlivo/catkin_ws/src/FAST-LIVO2/config/camera_pinhole.yaml"
DEFAULT_FX, DEFAULT_FY = 1296.90951, 1296.60214

# -- robot + LiDAR geometry (base_link: floor, under the footprint center, x forward, z up) --------
FOOTPRINT_HALF = (0.155, 0.118)  # myAGV 2023 ~0.31 x 0.236 m
LIDAR_XYZ = (0.0, 0.0, 0.3683)  # Mid-360 in base_link (livo_nav2 lidar_to_base_xyz, 14.5 in)
LIDAR_YAW = 0.0
MID360_MIN_ELEV_DEG = -7.0  # Mid-360 vertical FOV is -7 .. +52 deg
MID360_MIN_RANGE = 0.1
STOP_DISTANCE = 0.15  # m ahead of the front bumper
TOPICS = {"image": "/left_camera/image", "lidar": "/livox/lidar", "odom": "/aft_mapped_to_init"}

LIVOX_PT = np.dtype([("t", "<u4"), ("x", "<f4"), ("y", "<f4"), ("z", "<f4"),
                     ("r", "u1"), ("tag", "u1"), ("line", "u1")])  # 19 bytes, packed


# ==================================================================================================
# small helpers
# ==================================================================================================
def now_iso() -> str:
    return datetime.datetime.now().isoformat(timespec="milliseconds")


def wrap(a: float) -> float:
    return (a + math.pi) % (2 * math.pi) - math.pi


def raw_to_vel(raw_lin: float, raw_ang: float, lin_range, ang_range) -> Tuple[float, float]:
    """goat_env's mapping of normalized [-1, 1] actions to m/s and deg/s (clipped to [-1, 1] first)."""
    rl, ra = max(-1.0, min(1.0, float(raw_lin))), max(-1.0, min(1.0, float(raw_ang)))
    lin = lin_range[0] + (rl + 1) / 2 * (lin_range[1] - lin_range[0])
    ang = ang_range[0] + (ra + 1) / 2 * (ang_range[1] - ang_range[0])
    return lin, ang


def hfov_deg(fx: float, width: int = SENSOR_HW[1]) -> float:
    return math.degrees(2 * math.atan(width / (2 * fx)))


def read_intrinsics(path: str = CAMERA_YAML) -> Tuple[float, float]:
    fx, fy = DEFAULT_FX, DEFAULT_FY
    try:
        with open(path) as f:
            for line in f:
                k, _, v = line.partition(":")
                v = v.split("#")[0].strip()
                if k.strip() == "cam_fx":
                    fx = float(v)
                elif k.strip() == "cam_fy":
                    fy = float(v)
    except OSError:
        pass
    return fx, fy


def crop_resize(rgb: np.ndarray) -> np.ndarray:
    """1280x1024 rgb8 -> center-crop 1280x720 (16:9) -> 480x270 (area filter)."""
    h, w = rgb.shape[:2]
    ch = min(h, int(round(w * CROP_HW[0] / CROP_HW[1])))
    top = (h - ch) // 2
    crop = rgb[top:top + ch]
    if cv2 is not None:
        out = cv2.resize(crop, (IMAGE_HW[1], IMAGE_HW[0]), interpolation=cv2.INTER_AREA)
    else:
        from PIL import Image
        out = np.asarray(Image.fromarray(crop).resize((IMAGE_HW[1], IMAGE_HW[0]), Image.BOX))
    return np.ascontiguousarray(out, dtype=np.uint8)


def save_jpg(rgb: np.ndarray, path: str, quality: int = 95):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    if cv2 is not None:
        cv2.imwrite(path, rgb[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, quality])
    else:
        from PIL import Image
        Image.fromarray(rgb).save(path, quality=quality)


def blind_zone_report(lidar_xyz=LIDAR_XYZ, bumper_x=FOOTPRINT_HALF[0], stop=STOP_DISTANCE) -> dict:
    """Lowest height the Mid-360 sees at the bumper and at the far edge of the stop zone. Anything
    lower than that is invisible to the e-stop (the -7 deg low-obstacle blind zone)."""
    t = math.tan(math.radians(-MID360_MIN_ELEV_DEG))
    lx, lz = lidar_xyz[0], lidar_xyz[2]
    near, far = max(bumper_x - lx, 1e-3), max(bumper_x + stop - lx, 1e-3)
    return {"lidar_height_m": lz, "min_visible_z_at_bumper_m": round(lz - near * t, 3),
            "min_visible_z_at_stop_edge_m": round(lz - far * t, 3),
            "floor_first_visible_at_m": round(lz / t, 2)}


def stop_zone(points_lidar: np.ndarray, args) -> Tuple[int, float, float]:
    """Mid-360 points (N x 3, LiDAR frame) -> (points in the stop zone, min distance ahead of the bumper
    within the robot's corridor (any range), points ignored as self/too close). Shared by live + fake."""
    if points_lidar.size == 0:
        return 0, math.inf, 0
    p = points_lidar.astype(np.float64, copy=False)
    rng = np.linalg.norm(p, axis=1)
    p = p[np.isfinite(rng) & (rng > MID360_MIN_RANGE)]
    c, s = math.cos(args.lidar_yaw), math.sin(args.lidar_yaw)
    x = c * p[:, 0] - s * p[:, 1] + args.lidar_xyz[0]
    y = s * p[:, 0] + c * p[:, 1] + args.lidar_xyz[1]
    z = p[:, 2] + args.lidar_xyz[2]
    bx, hw = args.footprint_half[0], args.footprint_half[1] + args.side_margin
    corridor = (np.abs(y) <= hw) & (z >= args.floor_clear) & (z <= args.max_obstacle_z) & (x > bx)
    ahead = x[corridor] - bx
    n_zone = int(np.count_nonzero(ahead <= args.stop_distance))
    return n_zone, (float(ahead.min()) if ahead.size else math.inf), int(len(points_lidar) - len(p))


def parse_livox_custom(buf: bytes) -> np.ndarray:
    """livox_ros_driver2/CustomMsg serialized bytes -> N x 3 float32 (x, y, z) in the LiDAR frame."""
    (flen,) = struct.unpack_from("<I", buf, 12)  # header: seq, stamp.secs, stamp.nsecs, frame_id
    o = 16 + flen + 8 + 4 + 1 + 3  # timebase u64, point_num u32, lidar_id u8, rsvd u8[3]
    (n,) = struct.unpack_from("<I", buf, o)
    pts = np.frombuffer(buf, dtype=LIVOX_PT, count=n, offset=o + 4)
    return np.stack([pts["x"], pts["y"], pts["z"]], axis=1)


# ==================================================================================================
# CMDV UDP sender (wire format of livo_nav2/scripts/cmd_vel_udp_tx.py)
# ==================================================================================================
class CmdvSender:
    def __init__(self, addr: Optional[Tuple[str, int]], max_lin: float, max_ang_rad: float):
        self.addr, self.max_lin, self.max_ang = addr, max_lin, max_ang_rad
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM) if addr else None
        self.seq, self.sent, self.errors = 0, 0, 0
        self.last = (0.0, 0.0, 0.0)

    def send(self, vx: float, vy: float, wz: float):
        vx = max(-self.max_lin, min(self.max_lin, vx))
        vy = max(-self.max_lin, min(self.max_lin, vy))
        wz = max(-self.max_ang, min(self.max_ang, wz))
        self.seq = (self.seq + 1) & 0xFFFFFFFF
        self.last = (vx, vy, wz)
        if self.sock is None:  # --dry_run
            self.sent += 1
            return
        try:
            self.sock.sendto(struct.pack(CMDV_FMT, CMDV_MAGIC, self.seq, vx, vy, wz), self.addr)
            self.sent += 1
        except OSError as e:
            self.errors += 1
            logger.warning("CMDV send failed: %s", e)

    def zero(self, n: int = 3, gap: float = 1.0 / RESEND_HZ):
        for i in range(n):
            self.send(0.0, 0.0, 0.0)
            if i + 1 < n and gap > 0:
                time.sleep(gap)


class WheelOdomRx:
    """ODOM packets from the Pi's cmd_vel_udp_rx.py (UDP 5803, 50 Hz): x, y, yaw, vx, vy, wz of the myAGV base.
    yaw is gyro-fused and matched tape/human estimates; kept unwrapped (deg), plus measured wz (deg/s)."""

    FMT = "<4sIdddddd"

    def __init__(self, port: int):
        self.lock = threading.Lock()
        self.yaw, self.wz, self.t, self.n = None, 0.0, 0.0, 0
        self._raw = None
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self.sock.bind(("0.0.0.0", port))
        self.sock.settimeout(0.5)
        threading.Thread(target=self._run, daemon=True).start()

    def _run(self):
        size = struct.calcsize(self.FMT)
        while True:
            try:
                data, _ = self.sock.recvfrom(128)
            except socket.timeout:
                continue
            except OSError:
                return
            if len(data) != size:
                continue
            magic, _seq, _x, _y, yaw, _vx, _vy, wz = struct.unpack(self.FMT, data)
            if magic != b"ODOM":
                continue
            with self.lock:
                self.yaw = math.degrees(yaw) if self._raw is None else self.yaw + math.degrees(wrap(yaw - self._raw))
                self._raw, self.wz, self.t, self.n = yaw, math.degrees(wz), time.monotonic(), self.n + 1

    def get(self, max_age: float = 0.3) -> Optional[Tuple[float, float]]:
        """(unwrapped yaw in deg, wz in deg/s), or None if no packet in the last `max_age` s."""
        with self.lock:
            return (self.yaw, self.wz) if self.yaw is not None and time.monotonic() - self.t < max_age else None


def return_to_heading(wheel: WheelOdomRx, tx: CmdvSender, target_deg: float, max_dps: float,
                      tol_deg: float = 8.0, coast_s: float = 0.55, period: float = 0.02) -> Tuple[float, int]:
    """Turn at full speed back to `target_deg` (mod 360, shortest way) using the Pi's measured yaw and turn rate:
    stop when the remaining angle <= coast_s * |wz|, wait until |wz| < 1 deg/s, re-measure, up to 3 bursts.
    Returns (final signed error in deg, bursts used)."""
    def err_deg(y: float) -> float:
        return (target_deg - y + 540.0) % 360.0 - 180.0

    bursts = 0
    for burst in range(1, 4):
        cur = wheel.get()
        if cur is None or abs(err_deg(cur[0])) <= tol_deg:
            break
        bursts = burst
        sign = 1.0 if err_deg(cur[0]) > 0 else -1.0
        t_dead = time.monotonic() + 5.0
        try:
            while time.monotonic() < t_dead:
                cur = wheel.get()
                if cur is None:
                    break
                e, wz = err_deg(cur[0]), cur[1]
                if e * sign <= 0 or abs(e) <= max(coast_s * abs(wz) + 0.5, tol_deg * 0.5):
                    break
                tx.send(0.0, 0.0, sign * math.radians(max_dps if abs(e) > 20.0 else min(max_dps, 16.0)))
                time.sleep(period)
        finally:
            tx.zero(3)
        t_stop = time.monotonic() + 1.5
        while time.monotonic() < t_stop:
            cur = wheel.get()
            if cur is None or abs(cur[1]) < 1.0:
                break
            time.sleep(0.02)
        time.sleep(0.15)
    cur = wheel.get()
    return (err_deg(cur[0]) if cur is not None else math.nan), bursts


# ==================================================================================================
# sensors: live ROS 1 and a fake robot (offline tests)
# ==================================================================================================
class Latest:
    """Thread-safe latest sample with its receive time (time.monotonic())."""

    def __init__(self):
        self.lock = threading.Lock()
        self.value, self.t, self.count = None, 0.0, 0

    def put(self, value):
        with self.lock:
            self.value, self.t, self.count = value, time.monotonic(), self.count + 1

    def get(self):
        with self.lock:
            return self.value, self.t

    def age(self) -> float:
        with self.lock:
            return time.monotonic() - self.t if self.value is not None else math.inf


class RosSensors:
    """rospy subscribers. Odometry = FAST-LIVO2 body (Mid-360 IMU) pose; base pose subtracts the
    LiDAR lever arm in yaw (roll/pitch are ~0 with gravity alignment)."""

    def __init__(self, args):
        import rosgraph
        import rospy
        from nav_msgs.msg import Odometry
        from sensor_msgs.msg import Image
        if not rosgraph.is_master_online():  # init_node would wait forever
            need = "roscore + camera" if args.no_lidar else "roscore + livox driver + camera + FAST-LIVO2"
            raise SystemExit(f"no ROS master: start {need} in the fastlivo container")
        rospy.init_node("myagv_env", anonymous=True, disable_signals=True)
        self.args = args
        self.image, self.lidar, self.odom = Latest(), Latest(), Latest()
        self.odom_jump = None
        rospy.Subscriber(args.image_topic, Image, self._on_image, queue_size=1, buff_size=2 ** 24)
        if args.no_lidar:
            self.odom.put((0.0, 0.0, 0.0, 0.0))  # dead-reckoned from commanded (vx, wz)
        else:
            rospy.Subscriber(args.lidar_topic, rospy.AnyMsg, self._on_lidar, queue_size=1, buff_size=2 ** 24)
            rospy.Subscriber(args.odom_topic, Odometry, self._on_odom, queue_size=50)

    def _on_image(self, msg):
        if msg.encoding != "rgb8" or msg.height != SENSOR_HW[0] or msg.width != SENSOR_HW[1]:
            logger.error("camera: got %dx%d %s, want %dx%d rgb8", msg.width, msg.height, msg.encoding,
                         SENSOR_HW[1], SENSOR_HW[0])
            return
        self.image.put((msg.header.stamp.to_sec(), bytes(msg.data), msg.step))

    def _on_lidar(self, msg):
        try:
            pts = parse_livox_custom(msg._buff)
        except Exception as exc:  # wrong type on the topic (e.g. xfer_format 0 = PointCloud2)
            logger.error("lidar parse failed (need livox CustomMsg, xfer_format:=1): %s", exc)
            return
        self.lidar.put(stop_zone(pts, self.args))

    def _on_odom(self, msg):
        p, q = msg.pose.pose.position, msg.pose.pose.orientation
        yaw = math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))
        c, s = math.cos(yaw), math.sin(yaw)
        lx, ly, lz = self.args.lidar_xyz
        bx, by = p.x - (c * lx - s * ly), p.y - (s * lx + c * ly)
        pose = (bx, by, p.z - lz, yaw - self.args.lidar_yaw)
        prev, t_prev = self.odom.get()
        if prev is not None and time.monotonic() - t_prev < 0.5:
            jump = math.hypot(pose[0] - prev[0], pose[1] - prev[1])
            if jump > self.args.max_odom_jump:
                self.odom_jump = (now_iso(), jump)
                logger.error("odometry jumped %.2f m in one sample: FAST-LIVO2 may have diverged", jump)
        self.odom.put(pose)

    def frame(self) -> Optional[Tuple[float, np.ndarray]]:
        """(receive time, time.monotonic(); 1024 x 1280 x 3 rgb) of the latest camera frame."""
        v, t = self.image.get()
        if v is None:
            return None
        _stamp, data, step = v
        rgb = np.frombuffer(data, dtype=np.uint8).reshape(SENSOR_HW[0], step)[:, :SENSOR_HW[1] * 3]
        return t, rgb.reshape(SENSOR_HW[0], SENSOR_HW[1], 3)


class FakeRobot:
    """Offline stand-in for the Pi + sensors: a UDP CMDV receiver with the Pi's 0.3 s watchdog, unicycle
    kinematics with a 0.1 s velocity lag, box obstacles (2D), a synthetic camera and Mid-360 points
    sampled on the obstacles. Commands go through the real CmdvSender path."""

    def __init__(self, args, port: int):
        self.args = args
        self.boxes = [tuple(b) for b in args.fake_boxes]  # (x0, y0, x1, y1) in the world/odom frame
        self.pose = list(args.fake_start)  # x, y, yaw
        self.vel = [0.0, 0.0]
        self.cmd, self.last_rx = (0.0, 0.0), 0.0
        self.stats = {"packets": 0, "bad": 0, "seq_gaps": 0, "watchdog_trips": 0, "max_speed": 0.0}
        self.last_seq = None
        self.drop = {"odom": False, "lidar": False, "image": False}
        self.extra_obstacle: Optional[float] = None  # m ahead of the bumper (test hook)
        self.lock = threading.Lock()
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.sock.bind(("127.0.0.1", port))
        self.sock.settimeout(0.05)
        self.image, self.lidar, self.odom = Latest(), Latest(), Latest()
        self.odom_jump = None
        self.alive = True
        for target in (self._rx, self._sim):
            threading.Thread(target=target, daemon=True).start()

    def _rx(self):
        while self.alive:
            try:
                pkt = self.sock.recv(64)
            except socket.timeout:
                continue
            if len(pkt) != struct.calcsize(CMDV_FMT) or pkt[:4] != CMDV_MAGIC:
                self.stats["bad"] += 1
                continue
            _, seq, vx, _vy, wz = struct.unpack(CMDV_FMT, pkt)
            with self.lock:
                if self.last_seq is not None and seq != (self.last_seq + 1) & 0xFFFFFFFF:
                    self.stats["seq_gaps"] += 1
                self.last_seq, self.cmd, self.last_rx = seq, (vx, wz), time.monotonic()
                self.stats["packets"] += 1

    def _blocked(self, x: float, y: float) -> bool:
        r = max(self.args.footprint_half)
        return any(x0 - r < x < x1 + r and y0 - r < y < y1 + r for x0, y0, x1, y1 in self.boxes)

    def _sim(self):
        dt, tripped, tick = 0.01, False, 0
        last = time.monotonic()
        while self.alive:
            time.sleep(dt)
            tick += 1
            t = time.monotonic()
            h, last = t - last, t
            with self.lock:
                stale = t - self.last_rx > 0.3
                if stale and not tripped and self.cmd != (0.0, 0.0):
                    self.stats["watchdog_trips"] += 1
                tripped = stale
                cmd = (0.0, 0.0) if stale else self.cmd
                a = min(1.0, h / 0.1)
                self.vel = [self.vel[0] + a * (cmd[0] - self.vel[0]), self.vel[1] + a * (cmd[1] - self.vel[1])]
                self.stats["max_speed"] = max(self.stats["max_speed"], abs(self.vel[0]))
                x, y, yaw = self.pose
                nx, ny = x + self.vel[0] * h * math.cos(yaw), y + self.vel[0] * h * math.sin(yaw)
                if self._blocked(nx, ny):
                    nx, ny, self.vel[0] = x, y, 0.0
                self.pose = [nx, ny, wrap(yaw + self.vel[1] * h)]
                pose = tuple(self.pose)
            if not self.drop["odom"]:
                self.odom.put((pose[0], pose[1], 0.0, pose[2]))
            if not self.drop["lidar"] and tick % 10 == 0:  # 10 Hz, like the Mid-360
                self.lidar.put(stop_zone(self._points(pose), self.args))
            if not self.drop["image"] and tick % 10 == 0:  # 10 Hz, like the Hikrobot
                self.image.put((time.time(), pose))

    def _points(self, pose) -> np.ndarray:
        """Box edges every 2 cm at z = 0.3..0.6 m, in the LiDAR frame."""
        x, y, yaw = pose
        pts = []
        for x0, y0, x1, y1 in self.boxes:
            for xs, ys in ((np.arange(x0, x1, 0.02), None), (None, np.arange(y0, y1, 0.02))):
                if xs is not None:
                    for yy in (y0, y1):
                        pts.append(np.stack([xs, np.full_like(xs, yy)], 1))
                else:
                    for xx in (x0, x1):
                        pts.append(np.stack([np.full_like(ys, xx), ys], 1))
        w = np.concatenate(pts) if pts else np.zeros((0, 2))
        c, s = math.cos(-yaw), math.sin(-yaw)
        bx, by = w[:, 0] - x, w[:, 1] - y
        base = np.stack([c * bx - s * by, s * bx + c * by], 1)
        if self.extra_obstacle is not None:
            fx = self.args.footprint_half[0] + self.extra_obstacle
            base = np.concatenate([base, [[fx, yy] for yy in np.linspace(-0.05, 0.05, 6)]])
        base = base[np.linalg.norm(base, axis=1) < 8.0]
        lx, ly, lz = self.args.lidar_xyz
        out = []
        for z in (0.3, 0.45, 0.6):
            out.append(np.column_stack([base[:, 0] - lx, base[:, 1] - ly, np.full(len(base), z - lz)]))
        return np.concatenate(out).astype(np.float32)

    def frame(self) -> Optional[Tuple[float, np.ndarray]]:
        v, t = self.image.get()
        if v is None:
            return None
        _stamp, (x, y, yaw) = v
        img = np.zeros(SENSOR_HW + (3,), dtype=np.uint8)
        img[..., 0] = int(127 + 120 * math.cos(yaw))
        img[..., 1] = int(127 + 120 * math.sin(yaw))
        cols = (np.arange(SENSOR_HW[1]) + int(x * 400)) // 80 % 2 * 80
        img[..., 2] = cols[None, :].astype(np.uint8)
        img[SENSOR_HW[0] // 2:, :, :] //= 2  # "floor"
        return t, img

    def set_pose(self, x: float, y: float, yaw: float):
        """The fake operator carrying the robot onto a mark."""
        with self.lock:
            self.pose, self.vel = [x, y, yaw], [0.0, 0.0]

    def close(self):
        self.alive = False


# ==================================================================================================
# occupancy grid + geodesics
# ==================================================================================================
def read_pcd(path: str) -> np.ndarray:
    """x, y, z (N x 3 float64) from an ascii or binary .pcd (FAST-LIVO2 / PCL)."""
    with open(path, "rb") as f:
        header = {}
        while True:
            line = f.readline()
            if not line:
                raise ValueError(f"{path}: no DATA line")
            parts = line.decode("ascii", "replace").strip().split()
            if not parts or parts[0].startswith("#"):
                continue
            header[parts[0].upper()] = parts[1:]
            if parts[0].upper() == "DATA":
                break
        body = f.read()
    fields, sizes, types = header["FIELDS"], [int(s) for s in header["SIZE"]], header["TYPE"]
    counts = [int(c) for c in header.get("COUNT", ["1"] * len(fields))]
    n = int(header["POINTS"][0])
    mode = header["DATA"][0].lower()
    kinds = {("F", 4): "<f4", ("F", 8): "<f8", ("U", 1): "u1", ("U", 2): "<u2", ("U", 4): "<u4",
             ("I", 1): "i1", ("I", 2): "<i2", ("I", 4): "<i4"}
    if mode == "ascii":
        rows = np.array([l.split() for l in body.decode().strip().splitlines()[:n]], dtype=np.float64)
        cols, i = {}, 0
        for name, c in zip(fields, counts):
            cols[name] = rows[:, i]
            i += c
        return np.stack([cols["x"], cols["y"], cols["z"]], 1)
    if mode != "binary":
        raise ValueError(f"{path}: DATA {mode} not supported (save as binary or ascii)")
    dt = np.dtype([(name, kinds[(t, s)], (c,)) if c > 1 else (name, kinds[(t, s)])
                   for name, s, t, c in zip(fields, sizes, types, counts)])
    arr = np.frombuffer(body, dtype=dt, count=n)
    xyz = np.stack([arr["x"], arr["y"], arr["z"]], 1).astype(np.float64)
    return xyz[np.all(np.isfinite(xyz), axis=1)]


def disk_dilate(mask: np.ndarray, radius_cells: float) -> np.ndarray:
    r = int(math.ceil(radius_cells))
    if r <= 0:
        return mask.copy()
    H, W = mask.shape
    pad = np.pad(mask, r)
    out = np.zeros_like(mask)
    for dy in range(-r, r + 1):
        for dx in range(-r, r + 1):
            if dx * dx + dy * dy <= radius_cells * radius_cells + 1e-9:
                out |= pad[r + dy:r + dy + H, r + dx:r + dx + W]
    return out


def fill_holes(mask: np.ndarray) -> np.ndarray:
    """mask | the False regions not 4-connected to the border."""
    H, W = mask.shape
    outside = np.zeros_like(mask)
    stack = [(r, c) for r in range(H) for c in (0, W - 1)] + [(r, c) for c in range(W) for r in (0, H - 1)]
    while stack:
        r, c = stack.pop()
        if 0 <= r < H and 0 <= c < W and not mask[r, c] and not outside[r, c]:
            outside[r, c] = True
            stack += [(r + 1, c), (r - 1, c), (r, c + 1), (r, c - 1)]
    return ~outside


def build_grid(xyz: np.ndarray, res: float = 0.05, floor_z: Optional[float] = None,
               band: Tuple[float, float] = (0.08, 1.0), inflate: float = 0.18, fill: float = 0.25,
               blocks: Optional[List[List[float]]] = None, free_unknown: bool = False,
               ceiling_min: float = 1.8) -> dict:
    """2D grid in camera_init xy. Free = cells under floor or ceiling points (dilated by `fill`, enclosed
    holes filled) unless free_unknown; occupied = points `band` m above the floor; blocked = occupied
    inflated by the robot radius + manual boxes (mirrors / glass: x0 y0 x1 y1) + not free."""
    z = xyz[:, 2]
    if floor_z is None:
        low = z[z <= np.percentile(z, 30)]
        hist, edges = np.histogram(low, bins=np.arange(low.min(), low.max() + 0.02, 0.01))
        floor_z = float(edges[np.argmax(hist)] + 0.005)
    x0, y0 = xyz[:, 0].min() - 0.5, xyz[:, 1].min() - 0.5
    W = int(math.ceil((xyz[:, 0].max() + 0.5 - x0) / res))
    H = int(math.ceil((xyz[:, 1].max() + 0.5 - y0) / res))
    ix = ((xyz[:, 0] - x0) / res).astype(int)
    iy = ((xyz[:, 1] - y0) / res).astype(int)
    rel = z - floor_z
    occ = np.zeros((H, W), bool)
    sel = (rel >= band[0]) & (rel <= band[1])
    occ[iy[sel], ix[sel]] = True
    if free_unknown:
        free = np.ones((H, W), bool)
    else:
        # Indoor evidence: floor OR ceiling hits. The Mid-360 sees the floor only ~3 m out (-7 deg) and the
        # ceiling only ~2 m out (+52 deg), so neither alone covers the room; holes enclosed by evidence
        # (e.g. the disk under the mapping start) are filled.
        free = np.zeros((H, W), bool)
        sel = (np.abs(rel) < 0.05) | (rel > ceiling_min)
        free[iy[sel], ix[sel]] = True
        free = fill_holes(disk_dilate(free, fill / res))
    blocked = disk_dilate(occ, inflate / res) | ~free
    for b in blocks or []:
        bx0, by0, bx1, by1 = b
        c0, c1 = sorted((int((bx0 - x0) / res), int((bx1 - x0) / res)))
        r0, r1 = sorted((int((by0 - y0) / res), int((by1 - y0) / res)))
        blocked[max(r0, 0):max(r1 + 1, 0), max(c0, 0):max(c1 + 1, 0)] = True
    return {"blocked": blocked, "occupied": occ, "origin": np.array([x0, y0]), "res": res,
            "floor_z": floor_z, "inflate": inflate, "blocks": np.array(blocks or [], float).reshape(-1, 4)}


def write_pgm(path: str, grid: dict):
    """Preview: white free, grey inflation/unknown, black occupied (row 0 = max y, so north up)."""
    img = np.full(grid["blocked"].shape, 255, np.uint8)
    img[grid["blocked"]] = 160
    img[grid["occupied"]] = 0
    img = img[::-1]
    with open(path, "wb") as f:
        f.write(b"P5\n%d %d\n255\n" % (img.shape[1], img.shape[0]))
        f.write(img.tobytes())
    if cv2 is not None:  # a .png too, with the camera_init origin in red
        rgb = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
        r, c = grid["blocked"].shape[0] - 1 - int(-grid["origin"][1] / grid["res"]), int(-grid["origin"][0] / grid["res"])
        cv2.circle(rgb, (c, r), 3, (0, 0, 255), -1)
        cv2.imwrite(os.path.splitext(path)[0] + ".png", rgb)


class Grid:
    def __init__(self, path: str):
        d = np.load(path)
        self.blocked, self.origin, self.res = d["blocked"].astype(bool), d["origin"], float(d["res"])
        self.H, self.W = self.blocked.shape
        self.path = path

    def cell(self, x: float, y: float) -> Tuple[int, int]:
        return int((y - self.origin[1]) / self.res), int((x - self.origin[0]) / self.res)

    def center(self, r: int, c: int) -> Tuple[float, float]:
        return self.origin[0] + (c + 0.5) * self.res, self.origin[1] + (r + 0.5) * self.res

    def snap(self, x: float, y: float, max_m: float = 0.5) -> Optional[Tuple[int, int, float]]:
        """Nearest free cell to (x, y) within max_m: (row, col, euclidean offset m)."""
        r0, c0 = self.cell(x, y)
        k = int(math.ceil(max_m / self.res))
        best = None
        for r in range(max(r0 - k, 0), min(r0 + k + 1, self.H)):
            for c in range(max(c0 - k, 0), min(c0 + k + 1, self.W)):
                if not self.blocked[r, c]:
                    cx, cy = self.center(r, c)
                    d = math.hypot(cx - x, cy - y)
                    if d <= max_m and (best is None or d < best[2]):
                        best = (r, c, d)
        return best

    def field(self, goals_xy: List[Tuple[float, float]]) -> np.ndarray:
        """Multi-source Dijkstra (8-connected) from every goal point: geodesic distance per cell."""
        W, blocked = self.W, self.blocked.ravel()
        dist = np.full(self.H * W, math.inf)
        heap = []
        for gx, gy in goals_xy:
            s = self.snap(gx, gy)
            if s is None:
                logger.warning("goal point (%.2f, %.2f) has no free cell within 0.5 m", gx, gy)
                continue
            i = s[0] * W + s[1]
            if s[2] < dist[i]:
                dist[i] = s[2]
                heapq.heappush(heap, (s[2], i))
        if not heap:
            raise ValueError("no goal point lies near free space on the grid")
        steps = [(-1, 0, 1.0), (1, 0, 1.0), (0, -1, 1.0), (0, 1, 1.0),
                 (-1, -1, 2 ** .5), (-1, 1, 2 ** .5), (1, -1, 2 ** .5), (1, 1, 2 ** .5)]
        res, H = self.res, self.H
        dl = dist.tolist()
        bl = blocked.tolist()
        while heap:
            d, i = heapq.heappop(heap)
            if d > dl[i]:
                continue
            r, c = divmod(i, W)
            for dr, dc, w in steps:
                rr, cc = r + dr, c + dc
                if 0 <= rr < H and 0 <= cc < W:
                    j = rr * W + cc
                    if not bl[j]:
                        nd = d + w * res
                        if nd < dl[j]:
                            dl[j] = nd
                            heapq.heappush(heap, (nd, j))
        return np.array(dl).reshape(self.H, W)

    def lookup(self, field: np.ndarray, x: float, y: float) -> float:
        s = self.snap(x, y)
        return math.inf if s is None else float(field[s[0], s[1]] + s[2])


# ==================================================================================================
# the env
# ==================================================================================================
class Abort(RuntimeError):
    pass


class MyAgvEnv:
    def __init__(self, args, sensors, sender: CmdvSender):
        self.args, self.s, self.tx = args, sensors, sender
        self.lin_range = (LIN_VEL_RANGE[0], min(LIN_VEL_RANGE[1], args.max_lin))
        self.ang_range = ANG_VEL_RANGE
        self.fx, self.fy = read_intrinsics(args.camera_yaml)
        self.hfov = hfov_deg(self.fx)
        self.vfov_crop = math.degrees(2 * math.atan(CROP_HW[0] / (2 * self.fy)))
        self.manifest, self.marks, self.grid = self._load_manifest(args.manifest)
        self.ep: Optional[dict] = None
        self.ep_index = None
        self.steps = 0
        self.sub: Dict = {}
        self.out = args.out
        os.makedirs(self.out, exist_ok=True)
        self.log_f = open(os.path.join(self.out, "steps.jsonl"), "a")
        self.interrupted = False
        self.place_hook = None  # --fake: the operator stand-in that carries the robot to a mark
        self.last_success: Optional[bool] = None  # --no_lidar chains: operator-judged result of the last subtask

    # -- setup ----------------------------------------------------------------------------------
    def _load_manifest(self, path: Optional[str]):
        if not path:
            return {"scene": "real", "episodes": []}, {}, None
        with open(path) as f:
            m = json.load(f)
        base = os.path.dirname(os.path.abspath(path))
        marks = m.get("marks", {})
        if isinstance(marks, str):
            with open(os.path.join(base, marks)) as f:
                marks = json.load(f)
        grid_path = self.args.grid or m.get("grid")
        grid = Grid(os.path.join(base, grid_path)) if grid_path else None
        no_lidar = getattr(self.args, "no_lidar", False)
        for ep in m["episodes"]:
            names = [ep["start"]] + [g for t in ep["tasks"] for g in t["goals"]]
            missing = [n for n in names if n not in marks]
            if missing and no_lidar:  # taped marks have no coordinates without LiDAR: names only
                marks.update({n: {} for n in missing})
            elif missing:
                raise SystemExit(f"episode {ep['episode_id']}: marks {missing} not in the marks file")
        if grid is None and not no_lidar:
            logger.warning("no grid: distances fall back to straight lines (not geodesic)")
        return m, marks, grid

    def log(self, kind: str, **kw):
        rec = {"t": now_iso(), "event": kind, "episode": self.ep_index, "subtask": self.sub.get("k"), **kw}
        self.log_f.write(json.dumps(rec, default=float) + "\n")
        self.log_f.flush()

    def prompt(self, text: str) -> str:
        print("\n>>> " + text, flush=True)
        if self.args.yes:
            print("    (--yes: continuing)", flush=True)
            return ""
        return input("    [Enter] ").strip().lower()

    # -- sensing --------------------------------------------------------------------------------
    def ages(self) -> Dict[str, float]:
        if getattr(self.args, "no_lidar", False):
            return {"image": self.s.image.age()}
        return {"odom": self.s.odom.age(), "lidar": self.s.lidar.age(), "image": self.s.image.age()}

    def stale(self) -> Optional[str]:
        a, lim = self.ages(), self.args.stale_s
        bad = [k for k, v in a.items() if v > lim]
        if self.s.odom_jump is not None:
            return f"odometry jump {self.s.odom_jump[1]:.2f} m at {self.s.odom_jump[0]} (restart FAST-LIVO2 on HOME)"
        return ", ".join(f"{k} {a[k]:.2f}s old" for k in bad) if bad else None

    def wait_fresh(self, what: str):
        """Block (wheels stopped) until all sensors are fresh, up to --stale_wait_s, else raise."""
        t0 = time.monotonic()
        problem = self.stale()
        if problem and self.s.odom_jump is not None:
            raise Abort(problem)
        warned = False
        while problem:
            self.tx.zero(1, 0)
            if not warned:
                logger.error("%s: sensors stale (%s); wheels stopped, waiting %.0f s", what, problem, self.args.stale_wait_s)
                self.log("stale_wait", what=what, problem=problem)
                warned = True
            if time.monotonic() - t0 > self.args.stale_wait_s:
                raise Abort(f"sensors stale: {problem}")
            time.sleep(0.1)
            problem = self.stale()

    def pose_raw(self) -> Tuple[float, float, float, float]:
        v, _ = self.s.odom.get()
        if v is None:
            raise Abort("no odometry yet (is FAST-LIVO2 running?)")
        return v

    def pose(self) -> dict:
        x, y, z, yaw = self.pose_raw()
        return {"position": [float(x), float(z), float(y)], "heading": float(wrap(yaw))}

    def obstacle(self) -> Tuple[int, float]:
        v, _ = self.s.lidar.get()
        return (0, math.inf) if v is None else (v[0], v[1])

    def frame_after(self, t_mono: float, timeout: float = 1.0) -> np.ndarray:
        """Full-res frame received after t_mono (time.monotonic()), i.e. exposed after the wheels stopped.
        Receive time, not header stamp: trigger stamps may come from another clock."""
        t0 = time.monotonic()
        while True:
            f = self.s.frame()
            if f is not None and (f[0] >= t_mono or time.monotonic() - t0 > timeout):
                if f[0] < t_mono:
                    logger.warning("no camera frame newer than the stop; using one %.2f s older", t_mono - f[0])
                return f[1]
            if f is None and time.monotonic() - t0 > timeout:
                raise Abort("no camera frames (is grabImgWithTrigger running?)")
            time.sleep(0.01)

    def obs(self, t_mono: Optional[float] = None) -> dict:
        full = self.frame_after(time.monotonic() if t_mono is None else t_mono)
        self._last_full = full
        return {"rgb": crop_resize(full)}

    # -- scoring --------------------------------------------------------------------------------
    def _distance(self, x: float, y: float) -> float:
        if self.sub.get("field") is not None:
            return self.grid.lookup(self.sub["field"], x, y)
        return min((math.hypot(x - gx, y - gy) for gx, gy in self.sub["points"]), default=math.inf)

    def _track(self):
        x, y, _, _ = self.pose_raw()
        self.sub["track"].append([round(self._distance(x, y), 3), round(self.sub["path"], 3)])

    def _accumulate(self):
        if not self.sub:
            return
        x, y, _, _ = self.pose_raw()
        ax, ay = self.sub["anchor"]
        d = math.hypot(x - ax, y - ay)
        if d >= 0.01:
            self.sub["path"] += d
            self.sub["anchor"] = (x, y)

    # -- placement ------------------------------------------------------------------------------
    def _place(self, name: str, target: Tuple[float, float, float]) -> dict:
        """Operator puts the robot at target (x, y, yaw); odometry verifies it (or sets dead-reckoned pose if --no_lidar)."""
        tx, ty, tyaw = target
        if getattr(self.args, "no_lidar", False):
            self.tx.zero(3)
            self.prompt(f"Place the robot on mark '{name}': x={tx:.2f} y={ty:.2f} heading={math.degrees(tyaw):.0f} deg. "
                        f"Press Enter when it is there.")
            if self.place_hook is not None:
                self.place_hook(tx, ty, tyaw)
            self.s.odom.put((tx, ty, 0.0, tyaw))
            self.wait_fresh("placement")
            self.log("placed", mark=name, err_m=0.0, err_deg=0.0, forced=False, dead_reckoned=True)
            return {"mark": name, "err_m": 0.0, "err_deg": 0.0, "forced": False, "dead_reckoned": True}
        msg = (f"Place the robot on mark '{name}': x={tx:.2f} y={ty:.2f} heading={math.degrees(tyaw):.0f} deg "
               f"(camera_init). Press Enter when it is there.")
        while True:
            self.tx.zero(3)
            ans = self.prompt(msg)
            if self.place_hook is not None:
                self.place_hook(tx, ty, tyaw)
            self.wait_fresh("placement")
            time.sleep(0.3)
            x, y, _, yaw = self.pose_raw()
            dxy, dyaw = math.hypot(x - tx, y - ty), abs(math.degrees(wrap(yaw - tyaw)))
            ok = dxy <= self.args.place_tol_m and dyaw <= self.args.place_tol_deg
            print(f"    pose x={x:.2f} y={y:.2f} heading={math.degrees(yaw):.0f} deg: off by {dxy:.2f} m, "
                  f"{dyaw:.0f} deg -> {'OK' if ok else 'NOT on the mark'}", flush=True)
            if ok or ans == "f" or (self.args.yes and self.args.fake is False):
                self.log("placed", mark=name, err_m=dxy, err_deg=dyaw, forced=not ok)
                return {"mark": name, "err_m": round(dxy, 3), "err_deg": round(dyaw, 1), "forced": not ok}
            if self.args.yes:  # fake + --yes: nobody to move it
                raise Abort(f"robot not on mark {name} ({dxy:.2f} m, {dyaw:.0f} deg off)")
            msg = (f"Still {dxy:.2f} m / {dyaw:.0f} deg off '{name}'. Fix it and press Enter, or type f + Enter "
                   f"to accept (a large offset usually means FAST-LIVO2 was not started on HOME).")

    def _mark_xyyaw(self, name: str) -> Tuple[float, float, float]:
        m = self.marks[name]
        if "position" not in m:  # --no_lidar: a named tape mark; dead reckoning restarts at 0 there
            return 0.0, 0.0, 0.0
        return float(m["position"][0]), float(m["position"][2]), float(m["heading"])

    def ask_float(self, text: str) -> float:
        """Operator types a number (e.g. the tape-measured distance); --yes gives NaN."""
        while True:
            ans = self.prompt(text)
            if self.args.yes:
                return math.nan
            try:
                return float(ans)
            except ValueError:
                print("    please type a number in meters, e.g. 0.8", flush=True)

    def ask_yes_no(self, text: str) -> Optional[bool]:
        while True:
            ans = self.prompt(text + " [y/n]")
            if self.args.yes:
                return None
            if ans in ("y", "yes", "n", "no"):
                return ans.startswith("y")
            print("    please type y or n", flush=True)

    # -- commands -------------------------------------------------------------------------------
    def reset(self, episode: int, noise: Optional[dict] = None) -> dict:
        if noise:
            logger.warning("reset: actuation noise %s ignored on the real robot", noise)
        self.tx.zero(3)
        if self.manifest["episodes"]:
            self.ep = self.manifest["episodes"][episode]
        else:  # no manifest: a free-run episode (stationary smoke tests)
            self.ep = {"episode_id": f"free{episode}", "start": None,
                       "tasks": [{"category": "anything", "type": "object", "text": self.args.free_text, "goals": []}]}
        self.ep_index, self.steps, self.sub = episode, 0, {}
        self.last_success = None
        self.wait_fresh("reset")
        placed = self._place(self.ep["start"], self._mark_xyyaw(self.ep["start"])) if self.ep.get("start") else None
        subtasks = []
        for t in self.ep["tasks"]:
            text = t.get("text") or (f"Find the {t['category'].replace('_', ' ')}." if t["type"] == "object" else None)
            if text is None:
                raise ValueError(f"episode {self.ep['episode_id']}: {t['type']} task needs 'text'")
            subtasks.append({"category": t["category"], "type": t["type"], "text": text})
        info = {"episode_index": episode, "episode_id": self.ep["episode_id"], "scene_id": self.manifest["scene"],
                "subtasks": subtasks, "habitat_time_step": DT, "lin_vel_range": self.lin_range,
                "ang_vel_range": self.ang_range, "pose": self.pose(),
                "robot": "myagv", "hfov_deg": round(self.hfov, 2), "camera_height_m": self.args.camera_height,
                "image_hw": IMAGE_HW, "success_distance": SUCCESS_DISTANCE, "placement": placed,
                "has_look_around": getattr(self, "wheel", None) is not None}
        self.log("reset", episode_id=self.ep["episode_id"], placement=placed, pose=info["pose"])
        return {"obs": self.obs(), "info": info}

    def teleport(self, position: List[float], heading: float) -> dict:
        x, y = float(position[0]), float(position[2])
        cx, cy, _, cyaw = self.pose_raw()
        if math.hypot(cx - x, cy - y) > self.args.place_tol_m or abs(wrap(cyaw - heading)) > math.radians(self.args.place_tol_deg):
            self._place("teleport", (x, y, float(heading)))
        return {"obs": self.obs(), "pose": self.pose()}

    def begin(self, subtask: int) -> dict:
        task = self.ep["tasks"][subtask]
        reply = {}
        if getattr(self.args, "no_lidar", False) and subtask > 0 and self.last_success is False:
            # Chained episode, reset on failure: every subtask starts from the previous goal's tape mark,
            # so all modes face the same task. goat_nav takes the fresh camera frame from reply["obs"].
            prev = self.ep["tasks"][subtask - 1]["goals"]
            if prev:
                placed = self._place(prev[0], self._mark_xyyaw(prev[0]))
                self.log("chain_reset", after_failed_subtask=subtask - 1, placement=placed)
                reply["obs"] = self.obs()
                reply["chain_reset"] = prev[0]
        pts = [] if getattr(self.args, "no_lidar", False) else [self._mark_xyyaw(g)[:2] for g in task["goals"]]
        if not pts and not getattr(self.args, "no_lidar", False):
            logger.warning("subtask %d has no goal marks: free run, unscored (distances = inf)", subtask)
        x, y, _, _ = self.pose_raw()
        field = self.grid.field(pts) if (self.grid is not None and pts) else None
        self.sub = {"k": subtask, "points": pts, "field": field, "start": (x, y), "anchor": (x, y),
                    "path": 0.0, "track": []}
        geo = self._distance(x, y)
        route_m = task.get("route_m", task.get("shortest_path_m"))
        if route_m is not None and self.grid is None:
            # no occupancy grid (e.g. --no_lidar): the straight line between marks says nothing about the
            # walkable route, so the manifest's tape-measured route length sets the budget (and SPL) instead.
            geo = float(route_m)
        self.sub["geo"] = geo
        self.log("begin", goals=task["goals"], geodesic_m=geo, route_m=route_m, pose=self.pose())
        return {"geodesic_m": geo, **reply}

    def _score_by_operator(self, subtask: int) -> dict:
        """--no_lidar: the operator tape-measures the final distance and checks the goal is in view."""
        task = self.ep["tasks"][subtask]
        goal = task.get("text") or task.get("category")
        dtg = self.ask_float(f"Subtask {subtask} ended ({goal!r}). Tape-measure the chassis mark to the goal's "
                             f"front, in meters (type e.g. 0.8; 99 if nowhere near):")
        in_view = self.ask_yes_no("Is the goal visible in the robot's camera view right now?")
        ok = in_view is True and math.isfinite(dtg)
        success = ok and dtg <= SUCCESS_DISTANCE
        self.last_success = bool(success)
        return {"success": bool(success), "distance_to_goal": dtg, "goal_in_view": in_view,
                "success_at": {str(d): bool(ok and dtg <= d) for d in (EXTRA_SUCCESS[0], SUCCESS_DISTANCE, EXTRA_SUCCESS[1])},
                "scored_by": "operator_tape"}

    def score(self, subtask: int) -> dict:
        assert self.sub.get("k") == subtask, f"score({subtask}) without begin({subtask})"
        self.tx.zero(3)
        x, y, _, _ = self.pose_raw()
        dtg = self._distance(x, y)
        geo, path = self.sub["geo"], self.sub["path"]
        success = dtg < SUCCESS_DISTANCE
        spl = float(success) * geo / max(path, geo) if math.isfinite(geo) and geo > 0 else float(success)
        stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        img = os.path.join(self.out, "final", f"{self.ep['episode_id']}_s{subtask}_{stamp}.jpg")
        save_jpg(self.frame_after(time.monotonic()), img)
        out = {"success": bool(success), "distance_to_goal": dtg, "spl": spl, "path_m": path, "geodesic_m": geo,
               "pose": self.pose(), "success_distance": SUCCESS_DISTANCE, "track": self.sub["track"],
               "success_at": {str(d): bool(dtg < d) for d in (EXTRA_SUCCESS[0], SUCCESS_DISTANCE, EXTRA_SUCCESS[1])},
               "euclid_to_goal_m": min((math.hypot(x - gx, y - gy) for gx, gy in self.sub["points"]), default=math.inf),
               "final_image": img, "grid": self.grid.path if self.grid else None}
        if getattr(self.args, "no_lidar", False):
            # Pose is dead reckoning: keep it for the record (path_m is approximate), score by tape instead.
            out.update(self._score_by_operator(subtask), spl=math.nan, path_m_approx=path, euclid_to_goal_m=None)
            out.pop("path_m")
        self.log("score", **{k: v for k, v in out.items() if k != "track"})
        return out

    def step(self, action: dict) -> dict:
        a = action["action_args"]
        lin, ang = raw_to_vel(a["linear_velocity"], a["angular_velocity"], self.lin_range, self.ang_range)
        self.steps += 1
        rec = {"step": self.steps, "raw": [float(a["linear_velocity"]), float(a["angular_velocity"])],
               "lin": round(lin, 4), "ang_deg": round(ang, 2)}
        if abs(lin) < MIN_ABS_LIN and abs(ang) < MIN_ABS_ANG:
            self.tx.zero(3)
            if self.sub:
                self._track()
            self.log("step", stopped=True, **rec)
            return {"obs": self.obs(), "info": {"stopped": True, "collided": False, "steps": self.steps}}
        self.wait_fresh("step")
        x0, y0, _, yaw0 = self.pose_raw()
        wheel = getattr(self, 'wheel', None)
        wyaw0 = wheel.get() if wheel is not None else None
        estop = None
        n_zone, ahead = self.obstacle()
        if lin > 0 and n_zone >= self.args.min_obstacle_points:
            estop = f"obstacle {ahead:.2f} m ahead of the bumper"
        t_start = time.monotonic()
        t_end, period = t_start + DT, 1.0 / RESEND_HZ
        t_last = t_start
        wz = math.radians(ang) * getattr(self.args, "ang_gain", 1.0)  # --ang_gain: turn calibration
        no_lidar = getattr(self.args, "no_lidar", False)
        try:
            while estop is None:
                t = time.monotonic()
                if t >= t_end:
                    break
                problem = self.stale()
                if problem:
                    estop = "stale: " + problem
                    break
                if not no_lidar:
                    n_zone, ahead = self.obstacle()
                    if lin > 0 and n_zone >= self.args.min_obstacle_points:
                        estop = f"obstacle {ahead:.2f} m ahead of the bumper"
                        break
                self.tx.send(lin, 0.0, wz)
                if no_lidar and not self.args.dry_run and self.s is not None and not getattr(self.args, "fake", False):
                    cx, cy, cz, cyaw = self.pose_raw()
                    step_dt = min(period, max(0.0, t_end - t))
                    mid_yaw = cyaw + 0.5 * wz * step_dt
                    self.s.odom.put((cx + lin * step_dt * math.cos(mid_yaw),
                                     cy + lin * step_dt * math.sin(mid_yaw),
                                     cz, wrap(cyaw + wz * step_dt)))
                t_last = t
                self._accumulate()
                time.sleep(max(0.0, min(period, t_end - time.monotonic())))
        finally:
            self.tx.zero(3)
        if estop:
            logger.warning("step %d: e-stop: %s", self.steps, estop)
        t_stop = time.monotonic()
        settle_end = time.monotonic() + self.args.settle_s
        while time.monotonic() < settle_end:
            self._accumulate()
            time.sleep(0.02)
        self._accumulate()
        if estop and estop.startswith("stale"):
            self.wait_fresh("step (after stale e-stop)")
        wyaw1 = wheel.get() if wheel is not None else None
        if wyaw0 is not None and wyaw1 is not None:
            rec['wheel_turned_deg'] = round(wyaw1[0] - wyaw0[0], 1)
        x1, y1, _, yaw1 = self.pose_raw()
        moved = math.hypot(x1 - x0, y1 - y0)
        wanted = lin * DT
        slip = (not self.args.dry_run) and (not no_lidar) and wanted >= 0.05 and moved < self.args.collide_frac * wanted
        collided = bool(estop is not None and lin > 0) or slip
        if self.sub:
            self._track()
        rec.update(moved_m=round(moved, 3), turned_deg=round(math.degrees(wrap(yaw1 - yaw0)), 1), collided=collided,
                   estop=estop, slip=slip, lidar_zone_pts=n_zone, lidar_ahead_m=None if math.isinf(ahead) else round(ahead, 3),
                   pose=self.pose(), ages={k: round(v, 3) for k, v in self.ages().items()},
                   dtg=self.sub["track"][-1][0] if self.sub else None)
        self.log("step", stopped=False, **rec)
        return {"obs": self.obs(t_stop), "info": {"stopped": False, "collided": collided, "steps": self.steps}}

    def look_around(self, n_views: int = 8) -> dict:
        """Capture `n_views` panorama RGBs via the usual open-loop turns, then turn back to the measured starting
        heading so view 0 really is 'straight ahead' despite open-loop turn error."""
        wheel = getattr(self, "wheel", None)
        start = wheel.get() if wheel is not None else None
        views = []
        step_deg = 360.0 / int(n_views)
        lo, hi = self.ang_range
        for _ in range(int(n_views)):
            views.append(self.obs()["rgb"])
            left = step_deg
            while abs(left) > 0.5:
                d = max(min(left, hi * DT), lo * DT)
                raw = 2 * (d / DT - lo) / (hi - lo) - 1
                self.step({"action": "velocity_control", "action_args": {"linear_velocity": -1.0, "angular_velocity": raw}})
                left -= d
        err, bursts = (math.nan, 0)
        if wheel is not None and start is not None:
            after = wheel.get()
            raw_total = round(after[0] - start[0], 1) if after is not None else None
            err, bursts = return_to_heading(wheel, self.tx, start[0], abs(hi),
                                            tol_deg=self.args.turn_tol_deg, coast_s=self.args.turn_coast_s)
            self.log("look_around_return", raw_turned_deg=raw_total, final_err_deg=round(err, 1), bursts=bursts)
            logger.info("look_around: open-loop turned %s deg -> returned to view 0 (err %+.1f deg in %d burst(s))",
                        raw_total, err, bursts)
        return {"views_rgb": views, "obs": self.obs(), "info": {"steps": self.steps, "final_err_deg": err, "bursts": bursts}}

    def close(self):
        self.tx.zero(5)
        self.log("close")
        self.log_f.close()


# ==================================================================================================
# server
# ==================================================================================================
def serve(env: MyAgvEnv, address: str, fake: Optional[FakeRobot] = None):
    import zmq
    ctx = zmq.Context()
    sock = ctx.socket(zmq.REP)
    sock.setsockopt(zmq.LINGER, 0)
    sock.bind(address)
    logger.info("myAGV env on %s (%d episodes, scene %s, out %s)", address, len(env.manifest["episodes"]),
                env.manifest["scene"], env.out)
    handlers = {"reset": lambda d: env.reset(**d), "step": env.step, "begin": lambda d: env.begin(**d),
                "score": lambda d: env.score(**d), "pose": lambda d: {"pose": env.pose()},
                "teleport": lambda d: env.teleport(**d), "look_around": lambda d: env.look_around(**(d or {}))}
    if fake is not None:  # offline-test hooks, never in live mode
        def fake_cmd(d):
            d = d or {}
            for k in ("odom", "lidar", "image"):
                if k in d.get("drop", {}):
                    fake.drop[k] = bool(d["drop"][k])
            if "obstacle_ahead" in d:
                fake.extra_obstacle = d["obstacle_ahead"]
            if "pose" in d:
                with fake.lock:
                    fake.pose = list(d["pose"])
            return {"stats": dict(fake.stats), "true_pose": list(fake.pose), "sent": env.tx.sent}
        handlers["fake"] = fake_cmd
    try:
        while True:
            msg = pickle.loads(sock.recv())
            cmd = msg.get("command")
            if cmd == "close":
                env.tx.zero(3)
                sock.send(pickle.dumps({"status": "success"}, protocol=4))
                break
            try:
                if cmd not in handlers:
                    raise ValueError(f"unknown command {cmd!r}")
                reply = {"status": "success", **handlers[cmd](msg.get("data"))}
            except KeyboardInterrupt:
                raise
            except Exception as exc:  # report to the client; keep serving; wheels stopped
                env.tx.zero(3)
                logger.exception("%s failed", cmd)
                env.log("error", command=cmd, message=f"{type(exc).__name__}: {exc}")
                reply = {"status": "error", "message": f"{type(exc).__name__}: {exc}"}
            sock.send(pickle.dumps(reply, protocol=4))
    finally:
        env.close()
        sock.close()
        ctx.term()


def install_sigint(sender: CmdvSender):
    def handler(signum, frame):
        sender.zero(3, 0)  # stop the wheels first, then unwind
        raise KeyboardInterrupt
    signal.signal(signal.SIGINT, handler)
    signal.signal(signal.SIGTERM, handler)


# ==================================================================================================
# CLI
# ==================================================================================================
def add_robot_args(p):
    p.add_argument("--image_topic", default=TOPICS["image"])
    p.add_argument("--lidar_topic", default=TOPICS["lidar"])
    p.add_argument("--odom_topic", default=TOPICS["odom"])
    p.add_argument("--camera_yaml", default=CAMERA_YAML)
    p.add_argument("--lidar_xyz", type=float, nargs=3, default=list(LIDAR_XYZ), help="Mid-360 in base_link (m)")
    p.add_argument("--lidar_yaw", type=float, default=LIDAR_YAW, help="Mid-360 yaw in base_link (rad)")
    p.add_argument("--footprint_half", type=float, nargs=2, default=list(FOOTPRINT_HALF), help="half length, half width (m)")
    p.add_argument("--side_margin", type=float, default=0.03)
    p.add_argument("--stop_distance", type=float, default=STOP_DISTANCE)
    p.add_argument("--floor_clear", type=float, default=0.03, help="ignore points below this height (floor)")
    p.add_argument("--max_obstacle_z", type=float, default=1.2)
    p.add_argument("--min_obstacle_points", type=int, default=5)
    p.add_argument("--no_lidar", action="store_true",
                   help="RGB-only mode (no Mid-360 or FAST-LIVO2): dead-reckon pose from commanded velocities")
    p.add_argument("--max_odom_jump", type=float, default=0.5, help="m between odometry samples = LIO failure")


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("serve", help="the GOAT env server")
    add_robot_args(p)
    p.add_argument("--port", type=int, default=5560)
    p.add_argument("--bind", default="127.0.0.1", help="pickle over ZMQ: keep it on localhost / an SSH tunnel")
    p.add_argument("--manifest", help="trials JSON (scene, marks, grid, episodes); none = free-run, unscored")
    p.add_argument("--grid", help="override the manifest's grid .npz")
    p.add_argument("--out", required=True, help="steps.jsonl + final/*.jpg")
    p.add_argument("--pi", default=f"{PI_ADDR[0]}:{PI_ADDR[1]}")
    p.add_argument("--wheel_odom", type=int, default=0, metavar="PORT",
                   help="receive Pi wheel/gyro ODOM packets on this UDP port (5803): logs wheel_turned_deg "
                        "and returns look_around to its measured starting heading; 0 = off")
    p.add_argument("--turn_tol_deg", type=float, default=8.0, help="look_around return tolerance (deg)")
    p.add_argument("--turn_coast_s", type=float, default=0.55, help="look_around return coast time (s)")
    p.add_argument("--ang_gain", type=float, default=1.0,
                   help="multiply every turn command sent to the base (calibration: on concrete the myAGV turned 402 deg for 360 commanded -> 0.90). The reported ang_deg stays the policy's command.")
    p.add_argument("--max_lin", type=float, default=LIN_VEL_RANGE[1], help=f"<= {LIN_VEL_RANGE[1]} (smoke tests: 0.08)")
    p.add_argument("--camera_height", type=float, default=None, help="measured lens height above the floor (m), logged")
    p.add_argument("--stale_s", type=float, default=0.4)
    p.add_argument("--stale_wait_s", type=float, default=10.0)
    p.add_argument("--settle_s", type=float, default=0.25)
    p.add_argument("--collide_frac", type=float, default=0.5, help="moved < frac x commanded = collided")
    p.add_argument("--place_tol_m", type=float, default=0.15)
    p.add_argument("--place_tol_deg", type=float, default=10.0)
    p.add_argument("--free_text", default="Explore the room.", help="task text when there is no manifest")
    p.add_argument("--dry_run", action="store_true", help="real sensors, no CMDV packets (stationary test)")
    p.add_argument("--yes", action="store_true", help="never wait for the operator (fake / dry runs)")
    p.add_argument("--fake", action="store_true", help="offline: fake Pi + sensors on 127.0.0.1:--fake_pi_port")
    p.add_argument("--fake_pi_port", type=int, default=15802)
    p.add_argument("--fake_start", type=float, nargs=3, default=[1.0, 1.0, 0.0])
    p.add_argument("--fake_boxes", type=float, nargs=4, action="append", default=None,
                   help="fake obstacle x0 y0 x1 y1 (repeat); default: a 6 x 5 m room with one wall")

    p = sub.add_parser("check", help="live sensor + safety-zone check, no motion")
    add_robot_args(p)
    p.add_argument("--seconds", type=float, default=5.0)

    p = sub.add_parser("mark", help="record taped marks from FAST-LIVO2 odometry on Enter")
    add_robot_args(p)
    p.add_argument("--marks", required=True, help="marks JSON (created or extended)")
    p.add_argument("names", nargs="*", help="mark names to record in order (else asks for each)")

    p = sub.add_parser("grid", help=".pcd -> inflated 2D occupancy grid")
    p.add_argument("--pcd", required=True)
    p.add_argument("--out", required=True, help=".npz (a .pgm preview is written next to it)")
    p.add_argument("--res", type=float, default=0.05)
    p.add_argument("--floor_z", type=float, default=None, help="default: the dominant low z")
    p.add_argument("--band", type=float, nargs=2, default=[0.08, 1.0], help="obstacle heights above the floor")
    p.add_argument("--inflate", type=float, default=0.18, help="robot radius (m)")
    p.add_argument("--fill", type=float, default=0.25, help="dilate floor/ceiling evidence (m)")
    p.add_argument("--ceiling_min", type=float, default=1.8, help="points this high above the floor = ceiling evidence")
    p.add_argument("--block", type=float, nargs=4, action="append", metavar=("X0", "Y0", "X1", "Y1"),
                   help="manual blocked box, e.g. the virtual room behind a mirror / glass (repeat)")
    p.add_argument("--free_unknown", action="store_true", help="treat unobserved cells as free")

    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    if args.cmd == "grid":
        g = build_grid(read_pcd(args.pcd), args.res, args.floor_z, tuple(args.band), args.inflate, args.fill,
                       args.block, args.free_unknown, args.ceiling_min)
        np.savez_compressed(args.out, **g)
        write_pgm(os.path.splitext(args.out)[0] + ".pgm", g)
        H, W = g["blocked"].shape
        print(json.dumps({"out": args.out, "cells": [H, W], "res": args.res, "origin": g["origin"].tolist(),
                          "floor_z": round(g["floor_z"], 3), "free_pct": round(100 * float((~g["blocked"]).mean()), 1),
                          "occupied_cells": int(g["occupied"].sum()), "blocks": len(args.block or [])}))
        return

    if args.cmd in ("check", "mark") or (args.cmd == "serve" and not args.fake):
        sensors = RosSensors(args)
    fake = None
    if args.cmd == "serve" and args.fake:
        if args.fake_boxes is None:
            args.fake_boxes = [[-0.1, -0.1, 6.0, 0.0], [-0.1, 5.0, 6.0, 5.1], [-0.1, -0.1, 0.0, 5.1],
                               [6.0, -0.1, 6.1, 5.1], [3.0, 0.0, 3.1, 3.5]]
        fake = sensors = FakeRobot(args, args.fake_pi_port)

    if args.no_lidar:
        logger.warning("--no_lidar active: NO proximity e-stop and pose is dead-reckoned from commanded velocity. "
                       "Supervise the robot directly (Ctrl-C zeroes wheels; Pi watchdog stops in 0.3 s).")
    else:
        br = blind_zone_report(args.lidar_xyz, args.footprint_half[0], args.stop_distance)
        logger.warning("Mid-360 blind zone (-7 deg): in the stop zone it only sees obstacles taller than %.2f-%.2f m; "
                       "the floor is first visible %.1f m out. Low obstacles (shoes, cables, chair bases) are NOT "
                       "e-stopped -- clear them from the course.", br["min_visible_z_at_stop_edge_m"],
                       br["min_visible_z_at_bumper_m"], br["floor_first_visible_at_m"])

    if args.cmd == "check":
        keys = ("image",) if args.no_lidar else ("image", "lidar", "odom")
        t0 = time.monotonic()
        c0 = {k: getattr(sensors, k).count for k in keys}
        time.sleep(args.seconds)
        dt = time.monotonic() - t0
        rates = {k: round((getattr(sensors, k).count - c0[k]) / dt, 1) for k in c0}
        zone = None if args.no_lidar else sensors.lidar.get()[0]
        fx, fy = read_intrinsics(args.camera_yaml)
        odom = sensors.odom.get()[0]
        print(json.dumps({"no_lidar": bool(args.no_lidar), "rates_hz": rates,
                          "ages_s": {k: round(getattr(sensors, k).age(), 3) for k in c0},
                          "stop_zone_points": zone[0] if zone else None,
                          "nearest_ahead_m": None if not zone or math.isinf(zone[1]) else round(zone[1], 3),
                          "pose_xy_yawdeg": None if odom is None else [round(odom[0], 3), round(odom[1], 3), round(math.degrees(odom[3]), 1)],
                          "hfov_deg": round(hfov_deg(fx), 2),
                          "blind_zone": None if args.no_lidar else br}, indent=1))
        return

    if args.cmd == "mark":
        marks = {}
        if os.path.exists(args.marks):
            with open(args.marks) as f:
                marks = json.load(f)
        queue = list(args.names)
        print("Drive/carry the robot onto each taped mark (FAST-LIVO2 started on HOME), then press Enter.")
        while True:
            name = queue.pop(0) if queue else input("\nmark name (empty = done): ").strip()
            if not name:
                break
            input(f"  robot on '{name}'? [Enter]")
            samples, t0 = [], time.monotonic()
            while time.monotonic() - t0 < 1.0:
                if sensors.odom.age() < 0.3:
                    samples.append(sensors.odom.get()[0])
                time.sleep(0.05)
            if len(samples) < 5:
                print("  no fresh odometry; is FAST-LIVO2 running? not recorded")
                continue
            s = np.array(samples)
            spread = float(np.hypot(s[:, 0] - s[:, 0].mean(), s[:, 1] - s[:, 1].mean()).max())
            yaw = math.atan2(np.sin(s[:, 3]).mean(), np.cos(s[:, 3]).mean())
            marks[name] = {"position": [float(s[:, 0].mean()), float(s[:, 2].mean()), float(s[:, 1].mean())],
                           "heading": float(yaw), "spread_m": round(spread, 4), "t": now_iso()}
            with open(args.marks, "w") as f:
                json.dump(marks, f, indent=1)
            print(f"  {name}: x={s[:, 0].mean():.3f} y={s[:, 1].mean():.3f} heading={math.degrees(yaw):.1f} deg "
                  f"(spread {spread * 100:.1f} cm{' -- robot moving?' if spread > 0.02 else ''}) -> {args.marks}")
        return

    # serve
    if args.max_lin > LIN_VEL_RANGE[1]:
        parser.error(f"--max_lin is capped at {LIN_VEL_RANGE[1]} m/s")
    host, port = args.pi.rsplit(":", 1)
    addr = None if args.dry_run else (("127.0.0.1", args.fake_pi_port) if args.fake else (host, int(port)))
    sender = CmdvSender(addr, min(args.max_lin, LIN_VEL_RANGE[1]), math.radians(ANG_VEL_RANGE[1]) + 1e-6)
    install_sigint(sender)
    env = MyAgvEnv(args, sensors, sender)
    if getattr(args, "wheel_odom", 0) and not args.dry_run:
        env.wheel = WheelOdomRx(args.wheel_odom)
        t0 = time.monotonic()
        while env.wheel.get() is None and time.monotonic() - t0 < 3:
            sender.send(0.0, 0.0, 0.0)  # the Pi streams ODOM to whoever sends CMDV
            time.sleep(0.05)
        if env.wheel.get() is None:
            raise SystemExit(f"--wheel_odom: no ODOM packets from the Pi on UDP {args.wheel_odom} "
                             "(is cmd_vel_udp_rx.py running?)")
        logger.info("wheel odom: Pi yaw %.1f deg on UDP %d (look_around will return to view 0)",
                    env.wheel.get()[0], args.wheel_odom)
    if fake is not None:
        env.place_hook = fake.set_pose
    logger.info("camera: HFOV %.1f deg (fx %.1f), 16:9 crop VFOV %.1f deg; speed cap %.2f m/s, %.1f deg/s; %s",
                env.hfov, env.fx, env.vfov_crop, env.lin_range[1], env.ang_range[1],
                "DRY RUN (no CMDV)" if args.dry_run else f"CMDV -> {addr[0]}:{addr[1]}")
    if not args.fake:
        t0 = time.monotonic()
        while env.stale() and time.monotonic() - t0 < 15:
            time.sleep(0.2)
        if env.stale():
            need = "roscore and grabImgWithTrigger" if args.no_lidar else "livox, camera and FAST-LIVO2"
            raise SystemExit(f"sensors not ready after 15 s: {env.stale()} -- start {need} first")
    try:
        serve(env, f"tcp://{args.bind}:{args.port}", fake)
    except KeyboardInterrupt:
        logger.warning("interrupted: wheels stopped")
    finally:
        sender.zero(5)
        if fake:
            fake.close()


if __name__ == "__main__":
    main()
