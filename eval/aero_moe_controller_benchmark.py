#!/usr/bin/env python3
"""Batch evaluation of baseline AERO or AERO Flow on the real SO3 chain.

For every trial this script starts exactly the processes used by the manual
workflow: ``simulator_attitude_control.launch.py``, ``sensor_simulator_cuda``
and ``test_yopo_ros2_moe.py``.  It records ``/sim/odom`` to a rosbag, calls
``bag_to_csv.py`` and ``nearest_distance_from_ply.py``, and writes a single
``trials.csv`` plus per-scene success-rate summaries.

The CUDA sensor mirrors the base map in x/y.  Therefore the primary OI and
collision status use the same mirrored coordinates; ``oi_raw_ply_m`` is kept
only to reproduce legacy direct-PLY post-processing.


python eval/aero_moe_controller_benchmark.py     --checkpoint saved/YopoDROMoE_27/epoch150.pth     --scene forest     --map-index 0     --trials-per-scene 5     --num-experts 8     --rviz     --output-dir outputs/aero_moe_controller_benchmark/yopo_dromoe27_e150_forest_5trials

"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import random
import signal
import subprocess
import sys
import time
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import yaml
from scipy.spatial import cKDTree

# 计划检查/命令构造/指标单测不必启动 ROS，也不要求事先 source 工作空间。
# 真正批量飞行时 main 会明确检查依赖，绝不以假 ROS 节点执行仿真。
try:
    import rclpy
    from nav_msgs.msg import Odometry
    from rclpy.node import Node
    from sensor_msgs.msg import PointCloud2
    from sensor_msgs_py import point_cloud2
    from std_msgs.msg import String
    ROS_IMPORT_ERROR = None
except ImportError as exc:
    rclpy = None
    Node = object
    ROS_IMPORT_ERROR = str(exc)


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = Path(__file__).with_name("aero_moe_controller_eval.yaml")
# The legacy AERO repository does not contain its own CSV/PLY post-processors.
# Reuse the shared, read-only utilities from the sibling AERO_FLOW repository;
# all benchmark outputs themselves stay below ``AERO/outputs``.
POSTPROCESS_ROOT = REPO_ROOT.parent / "AERO_FLOW" / "data_process"


@dataclass(frozen=True)
# 一次 trial 的固定输入：场景、地图编号、重复试验编号、起点、终点。
# 同一地图跑 200 次是 200 次重复试验，不等于测试 200 张不同地图。
class TrialSpec:
    scene: str
    map_index: int
    trial_id: int
    start: tuple[float, float, float]
    goal: tuple[float, float, float]


@dataclass
class TrialClock:
    """准备与飞行分别使用单调墙钟；运动一旦开始，悬停不会重置计时。"""
    started: float
    startup_timeout: float
    flight_timeout: float
    motion_threshold: float
    motion_started: float | None = None

    def expired(self, now: float) -> str | None:
        if self.motion_started is None:
            return "startup_timeout" if now - self.started >= self.startup_timeout else None
        return "timeout" if now - self.motion_started >= self.flight_timeout else None

    def observe_motion(self, speed: float, now: float) -> None:
        if self.motion_started is None and self.expired(now) is None and speed > self.motion_threshold:
            self.motion_started = now

    def durations(self, now: float) -> dict[str, float | None]:
        return {
            "startup_wait_s": (self.motion_started if self.motion_started is not None else now) - self.started,
            "flight_elapsed_wall_s": None if self.motion_started is None else now - self.motion_started,
        }


def resolve(value: str | Path) -> Path:
    path = Path(value).expanduser()
    return path if path.is_absolute() else (REPO_ROOT / path).resolve()


def finite(value: float | None) -> float | None:
    return float(value) if value is not None and math.isfinite(float(value)) else None


def metric_stats(values: list[Any]) -> dict[str, float | int | None]:
    """Sample statistics; variance is zero for one available trial."""
    # None/空值/NaN/Inf 不参与数值统计；count 是该指标的有效 trial 数，不一定等于总轮数。
    valid = np.asarray(
        [float(value) for value in values if value not in (None, "") and math.isfinite(float(value))],
        dtype=np.float64,
    )
    if not len(valid):
        return {"count": 0, "mean": None, "std": None, "variance": None}
    # ddof=1 使用样本方差（分母 n-1）；只有一个有效结果时按这里的约定记方差 0。
    variance = float(np.var(valid, ddof=1)) if len(valid) > 1 else 0.0
    return {"count": int(len(valid)), "mean": float(np.mean(valid)), "std": float(math.sqrt(variance)), "variance": variance}


def write_csv(path: Path, rows: list[dict[str, Any]], fields: list[str] | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    names = fields or sorted({key for row in rows for key in row})
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=names)
        writer.writeheader()
        writer.writerows(rows)


def read_csv(path: Path) -> list[dict[str, str]]:
    if not path.is_file():
        return []
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


class Process:
    def __init__(self, name: str, command: list[str], cwd: Path, log_path: Path, env: dict[str, str]):
        self.name, self.command, self.cwd, self.log_path, self.env = name, command, cwd, log_path, env
        # cv2 导入时会注入其自带 Qt 的路径；系统 RViz 必须使用系统 Qt 插件。
        # 仅清理 RViz 子进程的副本，不修改父进程或规划/传感器进程的环境。
        if name == "rviz":
            self.env = dict(env)
            for key in ("QT_QPA_PLATFORM_PLUGIN_PATH", "QT_QPA_FONTDIR"):
                if "/cv2/qt/" in self.env.get(key, "").replace("\\", "/"):
                    self.env.pop(key)
        self.popen: subprocess.Popen[bytes] | None = None
        self.stream: Any = None

    def start(self) -> None:
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self.stream = self.log_path.open("wb")
        self.stream.write(("COMMAND: " + " ".join(self.command) + "\n").encode())
        self.stream.flush()
        # 每个子进程独立日志、独立进程组；start_new_session 便于结束它及其启动的后代。
        self.popen = subprocess.Popen(
            self.command, cwd=self.cwd, env=self.env, stdout=self.stream,
            stderr=subprocess.STDOUT, start_new_session=True,
        )

    def alive(self) -> bool:
        return self.popen is not None and self.popen.poll() is None

    def stop(self) -> None:
        if self.popen is not None and self.popen.poll() is None:
            try:
                # 先模拟 Ctrl+C 给节点和 rosbag 收尾机会，只有等待超时才升级为强制终止。
                os.killpg(self.popen.pid, signal.SIGINT)
                self.popen.wait(timeout=12.0 if self.name == "rosbag" else 6.0)
            except (ProcessLookupError, subprocess.TimeoutExpired):
                try:
                    os.killpg(self.popen.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                self.popen.wait(timeout=3.0)
        if self.stream is not None:
            self.stream.close()
            self.stream = None


class RealDynamicsMonitor(Node):
    """Online readiness/collision monitor for the real controller chain."""

    def __init__(self, odom_topic: str, map_topic: str, status_topic: str) -> None:
        super().__init__("aero_moe_controller_evaluator")
        # KD-tree 用于高效查询位置到障碍点云的最近距离，不是模型输入特征或 ESDF。
        self.online_tree: cKDTree | None = None
        self.exact_tree: cKDTree | None = None
        self.map_points: np.ndarray | None = None
        self.latest_odom: Odometry | None = None
        self.dynamic_distance = None
        self.fixed_height_m = None
        self.height_tolerance_m = .2
        self.height_violation = False
        self.latest_position: np.ndarray | None = None
        self.latest_velocity: np.ndarray | None = None
        self.stable_since: float | None = None
        self.resolution_m: float | None = None
        self.origin_xy: np.ndarray | None = None
        self.grid_size_xy: np.ndarray | None = None
        self.active = False
        self.trial_clock: TrialClock | None = None
        self.goal = np.zeros(3, dtype=np.float64)
        self.arrival_radius = 5.0
        self.collision_radius = 0.5
        self.status: str | None = None
        self.planner_status: str | None = None
        self.hold_since: float | None = None
        self.safety_hold_observed = False
        self.collision_detected = False
        self.first_collision_oi_m: float | None = None
        self.terminate_on_collision = False
        # 初值无穷大表示还没收到可测距离；最终通过 finite() 转 None，不能当成安全通过。
        self.min_oi = math.inf
        self.min_raw_oi = math.inf
        self.create_subscription(PointCloud2, map_topic, self._map_callback, 1)
        self.create_subscription(Odometry, odom_topic, self._odom_callback, 50)
        self.create_subscription(String, status_topic, self._status_callback, 10)

    def configure(self, resolution_m: float) -> None:
        if resolution_m <= 0:
            raise ValueError("sensor resolution must be positive")
        self.resolution_m = float(resolution_m)

    def reset(self) -> None:
        self.online_tree = self.exact_tree = None
        self.map_points = None
        self.latest_odom = None
        self.dynamic_distance = None
        self.fixed_height_m = None
        self.height_violation = False
        self.latest_position = self.latest_velocity = None
        self.stable_since = None
        self.origin_xy = self.grid_size_xy = None
        self.active = False
        self.trial_clock = None
        self.status = self.planner_status = None
        self.hold_since = None
        self.safety_hold_observed = False
        self.collision_detected = False
        self.first_collision_oi_m = None
        self.min_oi = self.min_raw_oi = math.inf

    def _map_callback(self, msg: PointCloud2) -> None:
        if self.online_tree is not None:
            return
        try:
            raw = point_cloud2.read_points(msg, field_names=("x", "y", "z"), skip_nans=True)
            if isinstance(raw, np.ndarray) and raw.dtype.names:
                points = np.column_stack([raw[key] for key in ("x", "y", "z")]).astype(np.float32, copy=False)
            else:
                points = np.asarray(list(raw), dtype=np.float32)
        except Exception as exc:
            self.get_logger().error(f"cannot parse map: {exc}")
            return
        if points.ndim != 2 or not len(points):
            return
        self.map_points = np.ascontiguousarray(points)
        bounds_min = self.map_points[:, :2].min(axis=0).astype(np.float64)
        bounds_max = self.map_points[:, :2].max(axis=0).astype(np.float64)
        if self.resolution_m is not None:
            self.origin_xy = bounds_min
            self.grid_size_xy = np.ceil((bounds_max - bounds_min + 0.002) / self.resolution_m).astype(np.int64)
        # A paper result must not depend on an approximate collision tree.
        # Build it once per restarted trial, then all online collision events
        # and offline OI values use the same complete occupied point cloud.
        # 保留完整点云，不下采样；构树占用启动时间，所以总墙钟耗时通常明显大于 T_run。
        self.exact_tree = cKDTree(self.map_points)
        self.online_tree = self.exact_tree
        self.get_logger().info(f"map ready with {len(self.map_points):,} exact points")

    def _status_callback(self, msg: String) -> None:
        # 旧节点发送纯字符串，新 Student 发送 JSON；普通输入超时悬停不是安全筛选失败。
        status = msg.data
        try:
            decoded = json.loads(status)
            if isinstance(decoded, dict):
                status = decoded.get("status", "unknown")
        except (ValueError, TypeError):
            pass
        self.planner_status = status
        if self.active and status == "safety_hold":
            self.hold_since = self.hold_since or time.monotonic()
            self.safety_hold_observed = True
        else:
            self.hold_since = None

    # 模拟器在 x/y 方向镜像重复地图；将世界坐标折回原图，才能查到实际可见的障碍距离。
    # 这里只改变距离查询坐标，轨迹长度仍用真实世界坐标计算。
    def _fold(self, points: np.ndarray) -> np.ndarray:
        output = np.asarray(points, dtype=np.float64).copy()
        if self.origin_xy is None or self.grid_size_xy is None or self.resolution_m is None:
            return output
        for axis in range(2):
            length = int(self.grid_size_xy[axis])
            if length <= 1:
                output[..., axis] = self.origin_xy[axis]
                continue
            # 一个镜像周期是“正向一遍 + 反向一遍”，折返后坐标落在原始地图范围。
            period = 2.0 * (length - 1)
            coordinate = np.mod((output[..., axis] - self.origin_xy[axis]) / self.resolution_m, period)
            coordinate = np.where(coordinate > length - 1, period - coordinate, coordinate)
            output[..., axis] = self.origin_xy[axis] + coordinate * self.resolution_m
        return output

    def _exact(self) -> cKDTree | None:
        if self.exact_tree is None and self.map_points is not None:
            self.get_logger().info("building exact collision KD-tree")
            self.exact_tree = cKDTree(self.map_points)
        return self.exact_tree

    def _distance(self, position: np.ndarray, exact: bool = False, raw: bool = False) -> float | None:
        tree = self._exact() if exact else self.online_tree
        if tree is None:
            return None
        query = np.asarray(position, dtype=np.float64) if raw else self._fold(np.asarray(position, dtype=np.float64))
        result = float(tree.query(query, k=1)[0])
        if not raw and self.dynamic_distance is not None and self.latest_odom is not None:
            stamp = self.latest_odom.header.stamp
            result = min(result, float(self.dynamic_distance.query(position, stamp.sec + stamp.nanosec*1.e-9)))
        return result

    def _odom_callback(self, msg: Odometry) -> None:
        self.latest_odom = msg
        self.latest_position = np.array(
            [msg.pose.pose.position.x, msg.pose.pose.position.y, msg.pose.pose.position.z], dtype=np.float64
        )
        self.latest_velocity = np.array(
            [msg.twist.twist.linear.x, msg.twist.twist.linear.y, msg.twist.twist.linear.z], dtype=np.float64
        )
        if not self.active or self.status is not None:
            return
        if self.trial_clock is not None:
            now = time.monotonic()
            # 先检查期限，防止超时之后收到的到达回调将失败改成成功。
            expired = self.trial_clock.expired(now)
            if expired is not None:
                self.status = expired
                return
            self.trial_clock.observe_motion(float(np.linalg.norm(self.latest_velocity)), now)
        p = self.latest_position
        if getattr(self, "fixed_height_m", None) is not None and abs(p[2]-self.fixed_height_m)>self.height_tolerance_m:
            self.height_violation = True
            self.status = "height_violation"
            return
        distance = self._distance(p)
        raw_distance = self._distance(p, raw=True)
        if distance is not None:
            self.min_oi = min(self.min_oi, distance)
            self.min_raw_oi = min(self.min_raw_oi, raw_distance if raw_distance is not None else math.inf)
            if distance <= self.collision_radius:
                self.collision_detected = True
                if self.first_collision_oi_m is None:
                    self.first_collision_oi_m = float(distance)
                if self.terminate_on_collision:
                    self.status = "collision"
                    return
        if np.linalg.norm(p - self.goal) <= self.arrival_radius:
            self.status = "success"

    def ready(self) -> bool:
        return self.online_tree is not None and self.latest_odom is not None

    def stable_at_reset(
        self, start: tuple[float, float, float], position_tolerance_m: float,
        speed_tolerance_mps: float, duration_sec: float,
    ) -> bool:
        """Require a continuous settled interval before a policy may start."""
        if self.latest_position is None or self.latest_velocity is None:
            self.stable_since = None
            return False
        position_error = float(np.linalg.norm(self.latest_position - np.asarray(start, dtype=np.float64)))
        speed = float(np.linalg.norm(self.latest_velocity))
        if position_error <= position_tolerance_m and speed <= speed_tolerance_mps:
            self.stable_since = self.stable_since or time.monotonic()
            return time.monotonic() - self.stable_since >= duration_sec
        self.stable_since = None
        return False

    def begin(
        self, goal: tuple[float, float, float], arrival_radius: float, collision_radius: float,
        terminate_on_collision: bool,
    ) -> None:
        self.goal = np.asarray(goal, dtype=np.float64)
        self.arrival_radius, self.collision_radius = float(arrival_radius), float(collision_radius)
        self.terminate_on_collision = bool(terminate_on_collision)
        self.active, self.status, self.hold_since = True, None, None
        self.min_oi = self.min_raw_oi = math.inf
        self.safety_hold_observed = False
        self.collision_detected = False
        self.first_collision_oi_m = None

    def safety_hold(self, timeout_sec: float) -> bool:
        return self.active and self.hold_since is not None and time.monotonic() - self.hold_since >= timeout_sec

    def offline_metrics(self, odom_csv: Path, goal: tuple[float, float, float], motion_threshold: float) -> dict[str, Any]:
        # 离线从 rosbag 导出的所有里程计采样计算；这可能包含在线监视器未处理到的采样。
        rows = read_csv(odom_csv)
        if len(rows) < 2 or self._exact() is None:
            return {"samples": len(rows), "oi_m": None, "oi_raw_ply_m": None, "average_jerk_mps3": None,
                    "trajectory_length_m": None, "trajectory_time_s": None, "time_to_success_s": None,
                    "average_speed_mps": None,
                    "legacy_jerk_mean": None, "legacy_smoothness_total": None}
        t = np.asarray([float(row["t"]) for row in rows], dtype=np.float64)
        p = np.asarray([[float(row[key]) for key in ("px", "py", "pz")] for row in rows], dtype=np.float64)
        v = np.asarray([[float(row[key]) for key in ("vx", "vy", "vz")] for row in rows], dtype=np.float64)
        w = np.asarray([[float(row[key]) for key in ("wx", "wy", "wz")] for row in rows], dtype=np.float64)
        tree = self._exact()
        assert tree is not None
        # OI 取整份 CSV 的最小距离，包括开始运动前/到达后若仍录到的数据，不裁成下面 TL 的窗口。
        static_distance = tree.query(self._fold(p), k=1)[0]
        oi = float(np.min(static_distance))
        if self.dynamic_distance is not None:
            # The dynamic exporter records header stamps, shared with the depth renderer.
            if any("t_bag" not in row for row in rows):
                raise ValueError("Dynamic metrics require the header-stamped odometry exporter")
            moving_distance = self.dynamic_distance.query(p, t, require_started=bool(
                np.any(p[:, 0] >= self.dynamic_distance.scene["activation_x_m"])))
            combined = np.minimum(static_distance, moving_distance)
            oi = float(combined.min())
            elapsed = self.dynamic_distance.elapsed(t)
            write_csv(odom_csv.with_name("trajectory_dynamic_distance.csv"), [dict(
                t=float(stamp), dynamic_elapsed_s=float(phase), static_distance_m=float(ds),
                moving_signed_distance_m=float(dm), combined_distance_m=float(dc))
                for stamp, phase, ds, dm, dc in zip(t, elapsed, static_distance, moving_distance, combined)])
        oi_raw = float(np.min(tree.query(p, k=1)[0]))
        speed = np.linalg.norm(v, axis=1)
        goal_array = np.asarray(goal, dtype=np.float64)
        # 速度首次超过阈值定义开始运动；不是模型启动时刻，也不是录包起点。
        starts = np.flatnonzero(speed > motion_threshold)
        reached = np.flatnonzero(np.linalg.norm(p - goal_array, axis=1) <= self.arrival_radius)
        # Match the legacy post-process convention: start at the first moving
        # sample.  For a failed trajectory, integrate until its final bag
        # sample, so TL/trajectory time/AS remain available for every trial.
        start_index = int(starts[0]) if len(starts) else 0
        after = reached[reached >= start_index]
        reached_goal = bool(len(after))
        # 到达则截到首次进入目标半径；未到达则截到记录末尾，失败轨迹也保留效率指标。
        end_index = int(after[0]) if reached_goal else len(p) - 1
        trajectory_time = max(0.0, float(t[end_index] - t[start_index]))
        # TL 是相邻位置点欧氏距离之和，不是起终点的直线距离，也不是规划候选长度。
        trajectory_length = float(np.linalg.norm(np.diff(p[start_index:end_index + 1], axis=0), axis=1).sum())
        # AS=TL/T_run，不是瞬时速度的简单平均；分母是轨迹时间而非进程总运行时间。
        average_speed = trajectory_length / trajectory_time if trajectory_time > 1e-9 else 0.0
        time_to_success = trajectory_time if reached_goal else None
        dt = np.diff(t)
        # AJ 对速度做两次时间差分得到 jerk；先排除重复时间戳和过大的采样间隔。
        # 当前 AJ 同样使用全 CSV 的可用差分区间，未用 start_index/end_index 裁剪。
        valid = (dt > 1e-5) & (dt < 0.2)
        average_jerk = None
        if valid.sum() >= 2:
            acceleration = np.diff(v, axis=0)[valid] / dt[valid, None]
            acceleration_time = t[1:][valid]
            da = np.diff(acceleration, axis=0)
            dta = np.diff(acceleration_time)
            usable = dta > 1e-5
            if usable.any():
                average_jerk = float(np.mean(np.linalg.norm(da[usable] / dta[usable, None], axis=1)))
        # Exact legacy calculation in nearest_distance_from_ply.py: it uses
        # odometry angular velocity columns wx/wy/wz with a fixed 0.02 s.
        # legacy_* 保留旧工具的角速度差分口径供追溯，不应替代上面的线运动 AJ 指标。
        legacy_jerk = legacy_smoothness = None
        if len(w) >= 2:
            j = np.empty_like(w)
            j[0], j[-1] = (w[1] - w[0]) / 0.02, (w[-1] - w[-2]) / 0.02
            if len(w) > 2:
                j[1:-1] = (w[2:] - w[:-2]) / 0.02
            norm = np.linalg.norm(j, axis=1)
            legacy_jerk, legacy_smoothness = float(norm.mean()), float(np.sum(norm ** 2) * 0.02)
        folded_rows = [dict(row) for row in rows]
        folded = self._fold(p)
        for row, point in zip(folded_rows, folded):
            row["px"], row["py"], row["pz"] = map(float, point)
        write_csv(odom_csv.with_name("trajectory_simulator_folded.csv"), folded_rows)
        altitude = {}
        if getattr(self, "fixed_height_m", None) is not None:
            from policy.aero_flow_height import height_metrics
            altitude = height_metrics(p[:, 2], self.fixed_height_m, self.height_tolerance_m)
        return {**altitude, "samples": len(rows), "oi_m": oi, "oi_raw_ply_m": oi_raw, "average_jerk_mps3": average_jerk,
                "trajectory_length_m": trajectory_length, "trajectory_time_s": trajectory_time,
                "time_to_success_s": time_to_success, "average_speed_mps": average_speed,
                "legacy_jerk_mean": legacy_jerk, "legacy_smoothness_total": legacy_smoothness}


def load_config(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as stream:
        cfg = yaml.safe_load(stream)
    for key in ("experiment", "scenes", "flight", "metrics", "planner", "runtime", "simulator"):
        if key not in cfg:
            raise ValueError(f"missing config section: {key}")
    cfg["flight"].setdefault("startup_timeout_sec", 180.0)
    return cfg


def make_plan(cfg: dict[str, Any], trials: int) -> list[TrialSpec]:
    goal = tuple(float(value) for value in cfg["flight"]["goal"])
    specs: list[TrialSpec] = []
    # 按配置选场景/地图；下面 trial 循环只改变重复编号，不会自动切下一张地图。
    for scene in cfg["scenes"]:
        # A globally configured start is convenient for maps that share a
        # free reset point, while generated scenes may need an explicit,
        # map-specific collision-free override.
        # 场景自己的 start 优先于 flight.start；只改 --map-index 不会自动清除这个起点覆盖。
        start = tuple(float(value) for value in scene.get("start", cfg["flight"]["start"]))
        if len(start) != 3:
            raise ValueError(f"scene start must contain XYZ coordinates: {scene}")
        for trial in range(trials):
            specs.append(TrialSpec(str(scene["name"]), int(scene["map_index"]), trial, start, goal))
    return specs


def seed_for(cfg: dict[str, Any], spec: TrialSpec) -> int:
    # 把基础种子与场景/map/trial 一起哈希，避免所有试验复用同一条噪声序列。
    text = f"{cfg['experiment']['seed']}:{spec.scene}:{spec.map_index}:{spec.trial_id}".encode()
    return int.from_bytes(hashlib.sha256(text).digest()[:4], "little")


def sensor_config(cfg: dict[str, Any], spec: TrialSpec, output: Path) -> Path:
    template = resolve(cfg["simulator"]["sensor_config_template"])
    with template.open(encoding="utf-8") as stream:
        content = yaml.safe_load(stream)
    cloud = resolve(cfg["simulator"]["dataset_root"]) / spec.scene / f"pointcloud-{spec.map_index}.ply"
    if not cloud.is_file():
        raise FileNotFoundError(f"missing point cloud: {cloud}")
    # 传感器读取指定 PLY；临时配置写在本次输出目录，不改 Simulator 原配置文件。
    content.update({"random_map": False, "ply_file": str(cloud), "seed": spec.map_index})
    if cfg.get("dynamic_scene"):
        dynamic = cfg["dynamic_scene"]
        trial_dir = output / "trials" / f"{spec.scene}_map{spec.map_index}_trial{spec.trial_id:02d}"
        content.update(dynamic_scene_file=str(resolve(dynamic["scene_file"])),
                       dynamic_speed_scale=float(dynamic["speed_scale"]),
                       dynamic_timing_file=str(trial_dir / "dynamic_timing.json"), render_lidar=False)
    if cfg["planner"].get("mode") == "student":
        content["odom_topic"] = cfg["simulator"]["odom_topic"]
        content["depth_topic"] = cfg["simulator"].get("depth_topic", "/depth_image")
    path = output / "sensor_configs" / f"{spec.scene}_map{spec.map_index}_trial{spec.trial_id:02d}.yaml"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as stream:
        yaml.safe_dump(content, stream, sort_keys=False)
    return path


def wait_for(node: Node, predicate: Any, timeout: float, processes: list[Process]) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        # 等待时仍处理 ROS 回调，否则地图/里程计永远不会更新，predicate 也就无法成立。
        rclpy.spin_once(node, timeout_sec=0.1)
        if predicate():
            return True
        if any(not process.alive() for process in processes):
            return False
    return False


def assert_clean_ros_graph(node: Node, timeout_sec: float = 10.0, ctrl_topic: str | None = None) -> None:
    """Refuse to overlap a batch trial with manually launched flight nodes."""
    # Query through this process' rclpy context. The ``ros2 node list`` CLI
    # depends on the ROS daemon and can hang even though DDS itself is healthy.
    protected = {
        "/quadrotor_simulator_so3", "/network_controller_node", "/sensor_simulator_node", "/yopo_flow_net",
        "/yopo_net",
        "/aero_flow_student",
    }
    deadline = time.monotonic() + timeout_sec
    # 新 Student 评测给 DDS 留出发现时间，并检查任意名字的控制发布者。
    discovery_end = time.monotonic() + min(1.0, timeout_sec) if ctrl_topic else 0.
    conflict: list[str] = []
    while True:
        rclpy.spin_once(node, timeout_sec=0.2)
        active = {
            (f"{namespace.rstrip('/')}/{name}" if namespace != "/" else f"/{name}")
            for name, namespace in node.get_node_names_and_namespaces()
        }
        conflict = sorted(active & protected)
        if ctrl_topic and node.count_publishers(ctrl_topic) > 0:
            conflict.append(f"publisher:{ctrl_topic}")
        if (not conflict and time.monotonic() >= discovery_end) or time.monotonic() >= deadline:
            break
    if conflict:
        raise RuntimeError(
            "existing manual flight node(s) detected: " + ", ".join(conflict) +
            ". Stop the old Controller/Sensor/Flow processes before starting a batch run."
        )


def run_postprocess(cfg: dict[str, Any], spec: TrialSpec, output: Path, trial_dir: Path, monitor: RealDynamicsMonitor) -> dict[str, Any]:
    # 后处理顺序：bag -> 轨迹 CSV -> 原图距离诊断 -> 模拟器镜像距离及正式指标。
    bag = trial_dir / "bag"
    odom_csv = trial_dir / "trajectory.csv"
    post_log = trial_dir / "postprocess.log"
    commands = [
        [sys.executable, str(REPO_ROOT / "data_process/generalization_maps/dynamic_scene/bag_to_csv.py"
                            if cfg.get("dynamic_scene") else POSTPROCESS_ROOT / "bag_to_csv.py"), "--bag", str(bag), "--topic",
         str(cfg["simulator"]["odom_topic"]), "--out", str(odom_csv)],
        [sys.executable, str(POSTPROCESS_ROOT / "nearest_distance_from_ply.py"),
         str(resolve(cfg["simulator"]["dataset_root"]) / spec.scene / f"pointcloud-{spec.map_index}.ply"),
         "--csv", str(odom_csv), "--out", str(trial_dir / "trajectory_raw_ply_distance.csv"),
         "--safe", str(cfg["metrics"]["collision_radius_m"])],
    ]
    with post_log.open("wb") as stream:
        for command in commands:
            completed = subprocess.run(command, cwd=REPO_ROOT, stdout=stream, stderr=subprocess.STDOUT, check=False)
            if completed.returncode:
                raise RuntimeError(f"postprocess failed ({completed.returncode}): {' '.join(command)}")
    values = monitor.offline_metrics(
        odom_csv, spec.goal, float(cfg["flight"]["motion_speed_threshold_mps"])
    )
    folded = trial_dir / "trajectory_simulator_folded.csv"
    with post_log.open("ab") as stream:
        command = [sys.executable, str(POSTPROCESS_ROOT / "nearest_distance_from_ply.py"),
                   str(resolve(cfg["simulator"]["dataset_root"]) / spec.scene / f"pointcloud-{spec.map_index}.ply"),
                   "--csv", str(folded), "--out", str(trial_dir / "trajectory_simulator_distance.csv"),
                   "--safe", str(cfg["metrics"]["collision_radius_m"])]
        completed = subprocess.run(command, cwd=REPO_ROOT, stdout=stream, stderr=subprocess.STDOUT, check=False)
    if completed.returncode:
        raise RuntimeError("folded nearest-distance postprocess failed")
    return values | {"bag_dir": str(bag), "trajectory_csv": str(odom_csv), "postprocess_log": str(post_log)}


def build_planner_command(cfg: dict[str, Any], spec: TrialSpec, checkpoint: Path, planner_stats: Path) -> list[str]:
    """仅构造命令、不启动进程；旧 AERO/旧 Flow 与新 Student 明确隔离。"""
    planner = cfg["planner"]
    # Student 调用 test_aero_flow_ros2.py；原 AERO/旧 Flow 调用另一个 ROS 入口，权重格式也不同。
    if planner.get("mode") == "student":
        command = [sys.executable, "-u", str(REPO_ROOT / "test_aero_flow_ros2.py"),
            "--checkpoint", str(checkpoint), "--device", str(planner.get("device", "cuda:0")),
            "--num-samples", str(planner.get("num_samples", 8)),
            "--noise-mode", str(planner.get("noise_mode", "fresh")),
            "--seed", str(seed_for(cfg, spec)), "--planner-stats", str(planner_stats),
            "--initial-goal", *map(str, spec.goal),
            "--arrival-radius", str(cfg["flight"]["arrival_radius_m"]),
            "--ctrl-topic", str(planner["ctrl_topic"]),
            "--odom-topic", str(cfg["simulator"]["odom_topic"]),
            "--depth-topic", str(cfg["simulator"].get("depth_topic", "/depth_image")),
            "--status-topic", str(cfg["simulator"]["planner_status_topic"]),
            "--sensor-timeout", str(planner.get("sensor_timeout_sec", .5)),
            "--ctrl-dt", str(planner.get("ctrl_dt_sec", .02)),
            "--pitch-angle-deg", str(planner.get("pitch_angle_deg", 0.)),
            "--world-frame", str(planner.get("world_frame", "world")),
            "--visualize", str(int(bool(cfg["runtime"].get("use_rviz", False)))),
            "--verbose", "1"]
        if planner.get("deterministic_sde", False):
            command.append("--deterministic-sde")
        if float(planner.get("safety_cost_weight", 0.0)) > 0.0:
            command += ["--safety-cost-weight", str(planner["safety_cost_weight"])]
        if float(planner.get("vertical_penalty_weight", 0.0)) > 0.0:
            command += ["--vertical-penalty-weight", str(planner["vertical_penalty_weight"])]
        if planner.get("plan_from_reference", False):
            command.append("--plan-from-reference")
        if planner.get("fixed_height_m") is not None:
            command += ["--fixed-height", str(planner["fixed_height_m"]),
                        "--height-kp", str(planner.get("height_kp",6.2)),
                        "--height-kd", str(planner.get("height_kd",4.)),
                        "--height-accel-limit", str(planner.get("height_accel_limit_mps2",4.))]
        return command
    # sys.executable 继承启动 benchmark 的 Python（通常是 aero 环境）；-u 让日志及时刷新。
    command = [sys.executable, "-u", str(REPO_ROOT / "test_yopo_ros2_moe.py"),
        "--weight", str(checkpoint),
        "--initial-goal", *map(str, spec.goal),
        "--ctrl-topic", str(planner["ctrl_topic"]),
        "--num-experts", str(planner["num_experts"]),
        "--visualize", "0", "--verbose", "0",
        "--scene", spec.scene, "--subscene", f"map{spec.map_index}",
        "--run-id", f"trial{spec.trial_id:02d}",
        "--planner-mode", str(planner.get("mode", "baseline")),
        "--planner-seed", str(seed_for(cfg, spec)), "--planner-stats", str(planner_stats)]
    if planner.get("mode", "baseline") == "flow":
        command.extend([
            "--flow-checkpoint", str(resolve(planner["flow_checkpoint"])),
            "--cost-checkpoint", str(resolve(planner["cost_checkpoint"])),
            "--selection-policy", str(planner.get("selection_policy", "cost_head_only"))])
    return command


def launch_trial(cfg: dict[str, Any], monitor: RealDynamicsMonitor, spec: TrialSpec, checkpoint: Path, output: Path) -> dict[str, Any]:
    sensor_cfg = sensor_config(cfg, spec, output)
    with sensor_cfg.open(encoding="utf-8") as stream:
        resolution = float(yaml.safe_load(stream)["resolution"])
    # 每轮清掉上一轮地图、碰撞标志和最小距离，避免旧状态污染新 trial。
    monitor.reset()
    monitor.configure(resolution)
    if cfg["planner"].get("fixed_height_m") is not None:
        monitor.fixed_height_m = float(cfg["planner"]["fixed_height_m"])
        monitor.height_tolerance_m = float(cfg["metrics"].get("height_tolerance_m", .2))
    trial_dir = output / "trials" / f"{spec.scene}_map{spec.map_index}_trial{spec.trial_id:02d}"
    if cfg["planner"].get("mode") == "student" and trial_dir.exists():
        # Ctrl+C 的未完成 trial 不会写入 trials.csv；重试前保留其 bag/log，避免 rosbag 拒绝已有目录。
        archive = output / "interrupted_attempts" / f"{trial_dir.name}_{time.time_ns()}"
        archive.parent.mkdir(parents=True, exist_ok=True)
        trial_dir.rename(archive)
        print(f"保留未完成 trial 的旧文件：{archive}", flush=True)
    if cfg.get("dynamic_scene"):
        from data_process.generalization_maps.dynamic_scene.motion import DynamicDistance
        monitor.dynamic_distance = DynamicDistance(resolve(cfg["dynamic_scene"]["scene_file"]),
                                                    trial_dir / "dynamic_timing.json",
                                                    cfg["dynamic_scene"]["speed_scale"])
    env = dict(os.environ)
    env["AERO_SIM_CONFIG"] = str(sensor_cfg)
    sim = cfg["simulator"]
    planner = cfg["planner"]
    # 此种子传给规划节点；起点/地图来自 spec，不会因为改变 seed 而自动随机化。
    seed = seed_for(cfg, spec)
    controller = Process("controller", [str(x) for x in sim["controller_command"]] + [
        f"init_x:={spec.start[0]}", f"init_y:={spec.start[1]}", f"init_z:={spec.start[2]}"],
        resolve(sim["controller_root"]), trial_dir / "controller.log", env)
    sensor = Process("sensor", [str(x) for x in sim["sensor_command"]], resolve(sim["sensor_root"]), trial_dir / "sensor.log", env)
    planner_stats = trial_dir / "planner_stats.json"
    planner_command = build_planner_command(cfg, spec, checkpoint, planner_stats)
    is_student = planner.get("mode") == "student"
    aero = Process("aero_flow" if planner.get("mode") in ("flow", "student") else "aero_moe", planner_command,
        REPO_ROOT, trial_dir / ("aero_flow.log" if is_student else "aero_moe.log"), env)
    bag = Process("rosbag", ["ros2", "bag", "record", "--storage", str(cfg["runtime"]["rosbag_storage"]), "-o",
        str(trial_dir / "bag"), *[str(x) for x in cfg["runtime"]["rosbag_topics"]]], REPO_ROOT, trial_dir / "rosbag.log", env)
    processes = [controller, sensor, aero, bag]
    visualization = None
    if cfg["runtime"].get("use_rviz") and cfg["runtime"].get("rviz_visualizer_command"):
        visualization_command = list(cfg["runtime"]["rviz_visualizer_command"]) + [
            "--start", *map(str, spec.start), "--goal", *map(str, spec.goal)]
        visualization = Process("flight_visualization", visualization_command,
                                REPO_ROOT, trial_dir / "visualization.log", env)
    started = time.monotonic()
    reason: str | None = None
    bag_started = False
    trial_clock = None
    trial_finished = None
    try:
        if bool(cfg["runtime"].get("reject_existing_nodes", True)):
            assert_clean_ros_graph(monitor, ctrl_topic=planner["ctrl_topic"] if is_student else None)
        if visualization is not None:
            visualization.start()
        # 先启动动力学/控制器和传感器，等地图、里程计及起点稳定后再启动神经规划器。
        controller.start()
        sensor.start()
        ready_timeout = max(float(cfg["metrics"]["map_wait_timeout_sec"]), float(cfg["metrics"]["odom_wait_timeout_sec"]))
        if not wait_for(monitor, monitor.ready, ready_timeout, [controller, sensor]):
            reason = "startup_failure"
        elif not wait_for(
            monitor,
            lambda: monitor.stable_at_reset(
                spec.start,
                float(cfg["runtime"]["preflight_position_tolerance_m"]),
                float(cfg["runtime"]["preflight_speed_threshold_mps"]),
                float(cfg["runtime"]["preflight_stable_duration_sec"]),
            ),
            float(cfg["runtime"]["preflight_timeout_sec"]),
            [controller, sensor],
        ):
            # 起点持续稳定条件未通过，此轮不执行规划，相关飞行指标可能为 None。
            reason = "preflight_unstable"
        else:
            if bool(cfg["runtime"]["record_rosbag"]):
                # 提前录包以覆盖完整飞行；这也是 OI 可能受到起始悬停点影响的原因。
                bag.start()
                bag_started = True
                time.sleep(0.4)
            # 从这里开启在线碰撞/到达监视；碰撞是否立即终止由 terminate_on_collision 决定。
            monitor.begin(
                spec.goal, float(cfg["flight"]["arrival_radius_m"]), float(cfg["metrics"]["collision_radius_m"]),
                bool(cfg["metrics"].get("terminate_on_collision", False)),
            )
            trial_clock = TrialClock(time.monotonic(), float(cfg["flight"].get("startup_timeout_sec", 180.0)),
                                     float(cfg["flight"]["timeout_sec"]),
                                     float(cfg["flight"]["motion_speed_threshold_mps"]))
            monitor.trial_clock = trial_clock
            aero.start()
            # 加载模型、预热和等待运动只占准备预算；飞行预算从首个运动回调开始。
            # 旧 planner_engagement_delay_sec 保留配置兼容，但不再参与计时。
            while monitor.status is None:
                reason = trial_clock.expired(time.monotonic())
                if reason is not None:
                    break
                rclpy.spin_once(monitor, timeout_sec=0.1)
                if bag_started and not bag.alive():
                    reason = "rosbag_process_exit"
                    break
                if not controller.alive() or not sensor.alive():
                    reason = "simulator_process_exit"
                    break
                if not aero.alive():
                    reason = "planner_process_exit"
                    break
                if (
                    bool(cfg["metrics"].get("terminate_on_safety_hold", False))
                    and monitor.safety_hold(float(cfg["metrics"]["safety_hold_timeout_sec"]))
                ):
                    reason = "safety_hold"
                    break
    except Exception as exc:
        reason = f"exception:{type(exc).__name__}:{exc}"
    finally:
        trial_finished = time.monotonic()
        monitor.active = False
        # 先停规划，再关闭 rosbag 写完记录，最后关闭传感器/仿真器，之后才能离线读取文件。
        aero.stop()
        bag.stop()
        sensor.stop()
        controller.stop()
        if visualization is not None:
            if visualization.popen is not None and not visualization.alive():
                print(f"RViz display helper exited; see {visualization.log_path}", flush=True)
            visualization.stop()
        time.sleep(float(cfg["runtime"].get("inter_trial_settle_sec", 0.0)))
    terminal_status = monitor.status or reason or "timeout"
    # 此处 success 只是在线终止原因“到达”；最终安全成功还要排除过程中检测到的碰撞。
    reached_goal = terminal_status == "success"
    # A collision is retained as the final outcome for success-rate reporting,
    # even if the vehicle subsequently reaches the goal during full-course
    # continuation.  ``reached_goal`` preserves that diagnostic separately.
    status = "collision" if monitor.collision_detected else terminal_status
    result: dict[str, Any] = {
        "status": status,
        "success": int(reached_goal and not monitor.collision_detected),
        "reached_goal": int(reached_goal),
        "collision_detected": int(monitor.collision_detected),
        "first_collision_oi_m": monitor.first_collision_oi_m,
        "safety_hold_observed": int(monitor.safety_hold_observed),
        "elapsed_wall_s": time.monotonic() - started,
        "planner_mode": str(planner.get("mode", "baseline")),
        "selection_policy": str(planner.get("selection_policy", "baseline")),
        "trial_dir": str(trial_dir),
    }
    result.update(trial_clock.durations(trial_finished) if trial_clock is not None else
                  {"startup_wait_s": None, "flight_elapsed_wall_s": None})
    # 推理耗时不从轨迹 CSV 推算，而是读取规划节点自己写出的统计文件。
    if planner_stats.is_file():
        try:
            planner_values = json.loads(planner_stats.read_text())
            for key in ("frames", "fallback_frames", "fallback_ratio",
                        "selected_raw_oor_frames", "selected_raw_oor_ratio",
                        "inference_ms_mean", "inference_ms_max", "callback_ms_mean", "callback_ms_max",
                        "planning_failures", "active_control_ticks", "input_hold_ticks",
                        "arrived_hold_ticks", "publisher_conflict_ticks"):
                # 加 planner_ 前缀后进入 trials.csv；没提供的字段保留 None，summary 会跳过缺失值。
                result[f"planner_{key}"] = planner_values.get(key)
        except (OSError, ValueError) as exc:
            result["planner_stats_error"] = f"{type(exc).__name__}:{exc}"
    elif is_student:
        result["planner_stats_error"] = "planner_stats.json missing (planner may not have started successfully)"
    if bag_started and (trial_dir / "bag" / "metadata.yaml").is_file():
        try:
            result.update(run_postprocess(cfg, spec, output, trial_dir, monitor))
        except Exception as exc:
            result["postprocess_error"] = f"{type(exc).__name__}:{exc}"
    elif bag_started and is_student:
        result["postprocess_error"] = "rosbag metadata.yaml missing"
    # 动态场景对使用此入口的所有规划器统一执行离线碰撞覆盖。
    # 旧静态条件仍保留原来的 Student 行为。
    if is_student or cfg.get("dynamic_scene"):
        # 离线全 bag 可能比在线回调看到更小的间距，不能出现 OI<=阈值却 success=1。
        if result.get("oi_m") is not None and result["oi_m"] <= cfg["metrics"]["collision_radius_m"]:
            result.update(status="collision", success=0, collision_detected=1)
        result["metrics_valid"] = int(result.get("oi_m") is not None and not result.get("postprocess_error"))
        if cfg.get("dynamic_scene") and not result["metrics_valid"] and result["success"]:
            # 缺失时间基准/轨迹时，不能把未经动态碰撞核验的到达报告为安全成功。
            result.update(status="invalid_dynamic_metrics", success=0)
    if cfg["planner"].get("fixed_height_m") is not None:
        if getattr(monitor,"height_violation",False) or result.get("height_violation"):
            result.update(status="height_violation", success=0, height_violation=1)
        elif result.get("height_max_error_m") is None and result["success"]:
            result.update(status="invalid_height_metrics", success=0)
    result.update({"scene": spec.scene, "map_index": spec.map_index, "trial_id": spec.trial_id, "start_x": spec.start[0],
                   "start_y": spec.start[1], "start_z": spec.start[2], "goal_x": spec.goal[0], "goal_y": spec.goal[1],
                   "goal_z": spec.goal[2], "planner_seed": seed, "checkpoint": str(checkpoint), "sensor_config": str(sensor_cfg)})
    return result


def summarize(rows: list[dict[str, Any]], output: Path) -> list[dict[str, Any]]:
    # 同场景同地图合并统计；每条 row 对应一次完整 trial，不是一次网络前向。
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[f"{row['scene']}_map{row['map_index']}"].append(row)
    summary = []
    for scene, values in sorted(grouped.items()):
        # 安全成功与到达分别计数，因此“撞过但到达”的 trial 只进入 reached。
        ok = [row for row in values if int(row.get("success", 0)) == 1]
        reached = [row for row in values if int(row.get("reached_goal", 0)) == 1]
        row: dict[str, Any] = {
            "scene": scene,
            "trials": len(values),
            "success_count": len(ok),
            "success_rate": len(ok) / len(values),
            "reached_goal_count": len(reached),
            "reached_goal_rate": len(reached) / len(values),
        }
        # 单独报告排除起飞前未稳定轮次的比例，保留原始全轮次统计。
        eligible = [item for item in values if item.get("status") != "preflight_unstable"]
        row["preflight_unstable_count"] = len(values) - len(eligible)
        row["trials_excluding_preflight_unstable"] = len(eligible)
        for source, label in (("success", "success"), ("reached_goal", "reached_goal")):
            count = sum(int(item.get(source, 0)) == 1 for item in eligible)
            row[f"{label}_count_excluding_preflight_unstable"] = count
            row[f"{label}_rate_excluding_preflight_unstable"] = count / len(eligible) if eligible else None
        if any("metrics_valid" in item for item in values):
            row["metrics_valid_count"] = sum(int(item.get("metrics_valid") or 0) for item in values)
            row["postprocess_error_count"] = sum(bool(item.get("postprocess_error")) for item in values)
        for statistic, value in metric_stats([item.get("success") for item in values]).items():
            row[f"success_binary_{statistic}"] = value
        # All-trial statistics retain partial/failed flights, as requested.
        # 这里按 trial 聚合。推理耗时取各轮 inference_ms_mean 再平均，不按各轮帧数加权。
        for source, label in (
            ("oi_m", "oi_m_all_trials"),
            ("average_jerk_mps3", "average_jerk_mps3_all_trials"),
            ("trajectory_length_m", "trajectory_length_m_all_trials"),
            ("trajectory_time_s", "trajectory_time_s_all_trials"),
            ("average_speed_mps", "average_speed_mps_all_trials"),
            ("legacy_smoothness_total", "legacy_smoothness_total_all_trials"),
            ("planner_selected_raw_oor_ratio", "planner_selected_raw_oor_ratio_all_trials"),
            ("planner_inference_ms_mean", "planner_inference_ms_mean_all_trials"),
            ("planner_inference_ms_max", "planner_inference_ms_max_all_trials"),
            ("planner_callback_ms_mean", "planner_callback_ms_mean_all_trials"),
            ("planner_input_hold_ticks", "planner_input_hold_ticks_all_trials"),
        ):
            for statistic, value in metric_stats([item.get(source) for item in values]).items():
                row[f"{label}_{statistic}"] = value
        # TS is defined only when the target is reached.  This includes a
        # reached-but-collided trial; safety success remains separately above.
        for statistic, value in metric_stats([item.get("time_to_success_s") for item in reached]).items():
            row[f"time_to_success_s_reached_goal_{statistic}"] = value
        summary.append(row)
    write_csv(output / "summary_by_scene.csv", summary)
    (output / "summary.json").write_text(json.dumps({"scenes": summary}, indent=2), encoding="utf-8")
    return summary


# TS 仅统计到达轮次；其他指标保留有效的失败轮次，字段 n 表示有效指标数。
DISPLAY_METRICS = (
    ("OI_m", "oi_m", "oi_m_all_trials"),
    ("AJ_mps3", "average_jerk_mps3", "average_jerk_mps3_all_trials"),
    ("TL_m", "trajectory_length_m", "trajectory_length_m_all_trials"),
    ("TS_s", "time_to_success_s", "time_to_success_s_reached_goal"),
    ("AS_mps", "average_speed_mps", "average_speed_mps_all_trials"),
    ("PT_ms", "planner_inference_ms_mean", "planner_inference_ms_mean_all_trials"),
)


def format_metric(value: Any) -> str:
    return "N/A" if value in (None, "") or finite(float(value)) is None else f"{float(value):.4f}"


def print_rates(row: dict[str, Any]) -> None:
    print(f"{row['scene']}: {row['success_count']}/{row['trials']}, "
          f"成功率={100.0 * float(row['success_rate']):.2f}%, "
          f"到达率={100.0 * float(row['reached_goal_rate']):.2f}%")
    success_rate = row["success_rate_excluding_preflight_unstable"]
    reached_rate = row["reached_goal_rate_excluding_preflight_unstable"]
    success_text = "N/A" if success_rate is None else f"{100.0 * float(success_rate):.2f}%"
    reached_text = "N/A" if reached_rate is None else f"{100.0 * float(reached_rate):.2f}%"
    print(f"  排除 preflight_unstable（{row['preflight_unstable_count']} 轮）: "
          f"{row['success_count_excluding_preflight_unstable']}/{row['trials_excluding_preflight_unstable']}, "
          f"成功率={success_text}, 到达率={reached_text}")


def print_trial(row: dict[str, Any], summary: list[dict[str, Any]], name: str = "AERO-Flow") -> None:
    """每轮只输出本次指标；成功率/到达率基于同场景同地图已完成的轮次。"""
    print(f"\n{name} closed-loop evaluation (current trial)")
    scene = f"{row['scene']}_map{row['map_index']}"
    print_rates(next(item for item in summary if item["scene"] == scene))
    for label, source, _ in DISPLAY_METRICS:
        value = row.get(source)
        if label == "TS_s" and not int(row.get("reached_goal", 0)):
            value = None
        print(f"  {label}: {format_metric(value)}")
    print(f"  准备等待: {format_metric(row.get('startup_wait_s'))} s; "
          f"飞行计时: {format_metric(row.get('flight_elapsed_wall_s'))} s")
    print(f"  status={row['status']}; log: {row['trial_dir']}", flush=True)


def print_summary(summary: list[dict[str, Any]], name: str = "AERO") -> None:
    """批次结束后统一输出均值与样本标准差，方差仍保存在 summary 文件。"""
    print(f"\n{name} closed-loop evaluation (mean ± sample std)")
    for row in summary:
        print_rates(row)
        for label, _, prefix in DISPLAY_METRICS:
            mean, std = row.get(f"{prefix}_mean"), row.get(f"{prefix}_std")
            count = row.get(f"{prefix}_count", 0)
            value = "N/A" if mean is None else f"{float(mean):.4f} ± {float(std):.4f}"
            print(f"  {label}: {value} (n={count})")
    print("  TS_s 仅统计到达轮次；其他指标包含有效的失败轮次。", flush=True)


def main(argv=None, *, default_config=DEFAULT_CONFIG, student_only=False) -> int:
    # 兼容 python eval/xxx.py 与 python -m eval.xxx；纯配置帮助不依赖 ROS。
    if str(REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(REPO_ROOT))
    from eval.aero_flow_benchmark_config import validate_student_config, preflight_student_files, prepare_student_output
    parser = argparse.ArgumentParser(description=("one-step AERO-Flow Student controller benchmark" if student_only
                                                  else "AERO MoE/Flow real-controller batch benchmark"))
    parser.add_argument("--config", type=Path, default=default_config)
    parser.add_argument("--checkpoint", type=Path, required=True,
                        help=("精简推理 checkpoint（推荐）或旧完整训练 checkpoint" if student_only
                              else "模型权重；Student 支持精简推理或完整训练 checkpoint"))
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--scene", action="append")
    parser.add_argument("--map-index", type=int)
    parser.add_argument("--trials-per-scene", type=int)
    parser.add_argument("--num-experts", type=int, help=argparse.SUPPRESS if student_only else
                        "must match the selected original-AERO checkpoint")
    parser.add_argument("--planner-mode", choices=("student",) if student_only else ("baseline", "flow", "student"))
    parser.add_argument("--device", help="Student 推理设备，例如 cuda:0")
    parser.add_argument("--flight-timeout", type=float, help="从首次运动开始的飞行墙钟上限，默认 60 s")
    parser.add_argument("--startup-timeout", type=float, help="规划器启动至首次运动的等待上限，默认 180 s")
    parser.add_argument("--num-samples", type=int, help="Student 每 primitive 的采样数")
    parser.add_argument("--noise-mode", choices=("fresh", "fixed"))
    parser.add_argument("--deterministic-sde", action="store_true", default=None,
                        help="使用 SDE Student 的确定性推理模式")
    parser.add_argument("--safety-cost-weight", type=float, default=None,
                        help="可选：Student 选优叠加 c_safe 权重 alpha（默认 0.0）")
    parser.add_argument("--vertical-penalty-weight", type=float, default=None,
                        help="可选：Student 选优高度偏离惩罚权重 beta_z（默认 0.0）")
    parser.add_argument("--seed", type=int, help="实验基础种子；各 scene/map/trial 派生独立种子")
    parser.add_argument("--max-preflight-retries", type=int, default=None,
                        help="未正常启动（preflight_unstable/startup_failure/rosbag_process_exit）时的自动重试次数")
    parser.add_argument("--flow-checkpoint", type=Path, help=argparse.SUPPRESS if student_only else "legacy Flow weights")
    parser.add_argument("--cost-checkpoint", type=Path, help=argparse.SUPPRESS if student_only else "legacy CostHead weights")
    parser.add_argument("--selection-policy", choices=(
        "cost_head_only", "cost_head_oor_reject",
        "cost_head_oor_reject_aero_fallback"), help=argparse.SUPPRESS if student_only else "legacy Flow selection")
    parser.add_argument("--rviz", action="store_true", help="keep one RViz instance open for the entire batch")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    cfg = load_config(args.config.expanduser().resolve())
    if args.scene:
        wanted = set(args.scene)
        cfg["scenes"] = [item for item in cfg["scenes"] if str(item["name"]) in wanted]
        if wanted - {str(item["name"]) for item in cfg["scenes"]}:
            raise ValueError(f"unknown scene(s): {sorted(wanted)}")
    # 未传 --map-index 时保留 YAML 的地图编号；--scene forest 本身并不等于 map0。
    if args.map_index is not None:
        if args.map_index < 0:
            raise ValueError("map-index must be non-negative")
        for item in cfg["scenes"]:
            item["map_index"] = args.map_index
    # num_experts 是原 AERO 的 MoE 专家数；Student 的 K 使用 --num-samples，勿混淆。
    if args.num_experts is not None:
        if args.num_experts < 1:
            raise ValueError("num-experts must be positive")
        cfg["planner"]["num_experts"] = args.num_experts
    if args.planner_mode is not None:
        cfg["planner"]["mode"] = args.planner_mode
    if args.flow_checkpoint is not None:
        cfg["planner"]["flow_checkpoint"] = str(args.flow_checkpoint)
    if args.cost_checkpoint is not None:
        cfg["planner"]["cost_checkpoint"] = str(args.cost_checkpoint)
    if args.selection_policy is not None:
        cfg["planner"]["selection_policy"] = args.selection_policy
    for name in ("device", "num_samples", "noise_mode", "deterministic_sde",
                 "safety_cost_weight", "vertical_penalty_weight"):
        if getattr(args, name) is not None:
            cfg["planner"][name] = getattr(args, name)
    for flag, key in (("flight_timeout", "timeout_sec"), ("startup_timeout", "startup_timeout_sec")):
        if getattr(args, flag) is not None:
            cfg["flight"][key] = getattr(args, flag)
    for key in ("timeout_sec", "startup_timeout_sec", "motion_speed_threshold_mps"):
        if not math.isfinite(float(cfg["flight"][key])) or float(cfg["flight"][key]) <= 0:
            raise ValueError(f"flight.{key} 必须是有限正数")
    if args.seed is not None:
        cfg["experiment"]["seed"] = args.seed
    if args.max_preflight_retries is not None:
        if args.max_preflight_retries < 0:
            raise ValueError("max-preflight-retries must be non-negative")
        cfg["runtime"]["max_preflight_retries"] = args.max_preflight_retries
    if args.rviz:
        cfg["runtime"]["use_rviz"] = True
    planner_mode = str(cfg["planner"].get("mode", "baseline"))
    if planner_mode not in ("baseline", "flow", "student") or (student_only and planner_mode != "student"):
        raise ValueError("新入口要求 planner.mode=student；旧入口支持 baseline/flow/student")
    if planner_mode != "student" and cfg["planner"].get("deterministic_sde", False):
        parser.error("--deterministic-sde requires planner.mode=student")
    if planner_mode == "student":
        validate_student_config(cfg)
        if any(value is not None for value in (args.num_experts, args.flow_checkpoint, args.cost_checkpoint, args.selection_policy)):
            parser.error("Student 从统一 checkpoint 读取结构，不接受旧 num-experts/flow-checkpoint/cost-checkpoint/selection-policy")
    display_name = "AERO-Flow" if planner_mode in ("flow", "student") else "AERO"
    checkpoint = args.checkpoint.expanduser().resolve()
    if not checkpoint.is_file():
        raise FileNotFoundError(checkpoint)
    if planner_mode == "flow":
        for key in ("flow_checkpoint", "cost_checkpoint"):
            if key not in cfg["planner"]:
                raise ValueError(f"flow planner requires planner.{key}")
            if not resolve(cfg["planner"][key]).is_file():
                raise FileNotFoundError(resolve(cfg["planner"][key]))
    trials = int(args.trials_per_scene if args.trials_per_scene is not None else cfg["experiment"]["trials_per_scene"])
    if trials < 1:
        raise ValueError("trials-per-scene must be positive")
    if args.output_dir:
        output = args.output_dir.expanduser().resolve()
    else:
        run_name = (f"{checkpoint.parent.name}_{checkpoint.stem}" if planner_mode == "student" else
                    checkpoint.stem if planner_mode == "baseline" else Path(cfg["planner"]["cost_checkpoint"]).stem)
        output = resolve(cfg["experiment"]["output_dir"]) / run_name
    plan = make_plan(cfg, trials)
    # benchmark 的 dry-run 只列计划、不启动进程；与 ROS 节点“订阅但不发控制”的 dry-run 不同。
    if args.dry_run:
        print(f"准备等待上限={cfg['flight']['startup_timeout_sec']:g} s；飞行上限={cfg['flight']['timeout_sec']:g} s（首次运动起算）")
        for x in plan:
            print(f"{x.scene} map={x.map_index} trial={x.trial_id}: {x.start} -> {x.goal}")
        if planner_mode == "student":
            print("首轮 Student 命令：", " ".join(build_planner_command(cfg, plan[0], checkpoint, output / "planner_stats.json")))
            print(f"总计 {len(plan)} 轮；输出：{output}；未启动进程或创建输出文件。")
        return 0
    if rclpy is None:
        raise RuntimeError(f"ROS2 依赖不可用，请 source ROS 和 Controller/Simulator：{ROS_IMPORT_ERROR}")
    if not os.environ.get("AMENT_PREFIX_PATH"):
        raise RuntimeError("source ROS Humble and the Controller/Simulator workspaces before running")
    if planner_mode == "student":
        preflight_student_files(cfg, plan)
        checkpoint = prepare_student_output(cfg, checkpoint, output, args.resume or bool(cfg["experiment"].get("resume")))
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "trial_plan.csv", [{"scene": x.scene, "map_index": x.map_index, "trial_id": x.trial_id,
              "start_x": x.start[0], "start_y": x.start[1], "start_z": x.start[2], "goal_x": x.goal[0],
              "goal_y": x.goal[1], "goal_z": x.goal[2]} for x in plan])
    old = read_csv(output / "trials.csv") if args.resume or bool(cfg["experiment"].get("resume")) else []
    # 续测依据 trials.csv 中的场景/map/trial 键跳过；失败但已写入 CSV 的轮次也视为已完成。
    done = {(x["scene"], int(x["map_index"]), int(x["trial_id"])) for x in old}
    if planner_mode == "student":
        planned = {(x.scene, x.map_index, x.trial_id) for x in plan}
        if done - planned:
            raise ValueError("已有 trial 不在本次计划中；不能缩小 trials-per-scene 后混入旧统计")
    rows: list[dict[str, Any]] = [dict(x) for x in old]
    rclpy.init()
    monitor = RealDynamicsMonitor(cfg["simulator"]["odom_topic"], cfg["simulator"]["map_topic"], cfg["simulator"]["planner_status_topic"])
    viewer: Process | None = None
    try:
        if planner_mode == "student":
            # 有人工进程时整个批次直接退出，不把 80 次启动冲突写成模型失败。
            assert_clean_ros_graph(monitor, ctrl_topic=cfg["planner"]["ctrl_topic"])
        if args.rviz or bool(cfg["runtime"].get("use_rviz")):
            viewer = Process(
                "rviz", ["rviz2", "-d", str(resolve(cfg["runtime"]["rviz_config"]))],
                REPO_ROOT, output / "rviz.log", dict(os.environ),
            )
            viewer.start()
        batch_started, completed_now = time.monotonic(), 0
        for index, spec in enumerate(plan, 1):
            key = (spec.scene, spec.map_index, spec.trial_id)
            if key in done:
                print(f"[{index}/{len(plan)}] skip {key}")
                continue
            print(f"[{index}/{len(plan)}] {spec.scene} map={spec.map_index} trial={spec.trial_id}: {spec.start} -> {spec.goal}", flush=True)
            max_retries = int(cfg["runtime"].get("max_preflight_retries", 0))
            retryable = ("preflight_unstable", "startup_failure", "rosbag_process_exit")
            row = launch_trial(cfg, monitor, spec, checkpoint, output)
            for attempt in range(1, max_retries + 1):
                if row.get("status") not in retryable:
                    break
                print(f"[{index}/{len(plan)}] {spec.scene} map={spec.map_index} trial={spec.trial_id} "
                      f"status={row.get('status')}，自动重试 ({attempt}/{max_retries})", flush=True)
                row = launch_trial(cfg, monitor, spec, checkpoint, output)
            rows.append(row)
            # Persist completed flight results before optional GUI work, so an
            # interruption during screenshot capture never loses a finished trial.
            write_csv(output / "trials.csv", rows)
            capture_command = cfg["runtime"].get("rviz_screenshot_command")
            if viewer is not None and capture_command:
                # The completed trial's markers remain in RViz after its owned
                # publishers stop. Capture before the next trial clears them.
                screenshot = Path(row["trial_dir"]) / "rviz_final.png"
                try:
                    if not viewer.alive():
                        raise RuntimeError("RViz window was closed before capture")
                    subprocess.run([
                        *map(str, capture_command), "--pid", str(viewer.popen.pid),
                        "--output", str(screenshot)], cwd=REPO_ROOT, env=viewer.env,
                        check=True, capture_output=True, text=True, timeout=20.)
                    row["rviz_screenshot"] = str(screenshot)
                    print(f"已保存 RViz 当前视角：{screenshot}", flush=True)
                except (OSError, RuntimeError, subprocess.SubprocessError) as exc:
                    detail = getattr(exc, "stderr", None) or str(exc)
                    row["rviz_screenshot_error"] = str(detail).strip()[-1000:]
                    print(f"RViz 截图未保存：{row['rviz_screenshot_error']}", flush=True)
            # 每完成一轮立即保存，Ctrl+C 后已完成的试验仍可续用，不必等整个批次结束。
            write_csv(output / "trials.csv", rows)
            current_summary = summarize(rows, output)
            print_trial(row, current_summary, display_name)
            completed_now += 1
            remaining = sum((x.scene, x.map_index, x.trial_id) not in done for x in plan[index:])
            # ETA 基于本次已完成 trial 的总墙钟时间，包含重启、等待、飞行和后处理。
            elapsed = time.monotonic() - batch_started
            print(f"  本次已用 {elapsed/60:.1f} min，剩余 {remaining} 轮，预计还需 "
                  f"{elapsed/completed_now*remaining/60:.1f} min（含启动/后处理）", flush=True)
    except KeyboardInterrupt:
        print("interrupted; use --resume to continue", file=sys.stderr)
        return 130
    finally:
        if viewer is not None:
            viewer.stop()
        monitor.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
    final_summary = summarize(rows, output)
    print_summary(final_summary, display_name)
    print(f"completed benchmark: {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
