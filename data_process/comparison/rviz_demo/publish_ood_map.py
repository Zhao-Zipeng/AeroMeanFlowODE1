#!/usr/bin/env python3
"""Show one generated OOD PLY map in RViz (static visualization only, no Simulator/Controller)."""
from __future__ import annotations

import argparse
import array
import json
import math
import os
from pathlib import Path
import shlex
import shutil
import signal
import subprocess
import tempfile

import numpy as np
import yaml

BASE = Path(__file__).resolve().parent.parent
MAPS = {
    "forest": (
        BASE / "maps/forest/pointcloud-0.ply",
        "Scene 1: Forest (100 Scaled & Tilted 3D Trees)",
        94,
        ("31; 133; 91", "232; 188; 86"),
    ),
    "dense_clutter": (
        BASE / "maps/dense_clutter/pointcloud-0.ply",
        "Scene 2: Dense-Clutter (Verticals + Overhangs)",
        95,
        ("28; 108; 178", "124; 212; 245"),
    ),
    "inclines": (
        BASE / "maps/inclines/pointcloud-0.ply",
        "Scene 3: Inclines (3D Tilted Cross-Poles)",
        93,
        ("72; 82; 110", "178; 190; 210"),
    ),
}
PLY_TYPES = {
    "float": "f4", "float32": "f4", "double": "f8", "float64": "f8",
    "char": "i1", "int8": "i1", "uchar": "u1", "uint8": "u1",
    "short": "i2", "int16": "i2", "ushort": "u2", "uint16": "u2",
    "int": "i4", "int32": "i4", "uint": "u4", "uint32": "u4",
}
START = np.array([0.0, 0.0, 2.0])
GOAL = np.array([100.0, 0.0, 2.0])
VIEW_X = (-10.0, 110.0)
VIEW_Y = (-30.0, 30.0)
RESOLUTION = 0.1


def read_header(stream):
    if stream.readline().strip() != b"ply":
        raise ValueError("Input is not a PLY file")
    count, properties, format_name, first, element = None, [], None, None, None
    while True:
        raw = stream.readline()
        if not raw:
            raise ValueError("Truncated PLY header")
        tokens = raw.decode("ascii").strip().split()
        if not tokens:
            continue
        if tokens[0] == "end_header":
            break
        if tokens[0] == "format":
            format_name = tokens[1]
        elif tokens[0] == "element":
            element = tokens[1]
            first = first or element
            if element == "vertex":
                count = int(tokens[2])
        elif tokens[0] == "property" and element == "vertex":
            if tokens[1] == "list" or tokens[1] not in PLY_TYPES:
                raise ValueError("Only scalar PLY vertex properties are supported")
            properties.append((tokens[2], PLY_TYPES[tokens[1]]))
    if first != "vertex" or not count or not {"x", "y", "z"}.issubset(dict(properties)):
        raise ValueError("PLY must begin with nonempty XYZ vertices")
    if format_name not in ("binary_little_endian", "binary_big_endian", "ascii"):
        raise ValueError(f"Unsupported PLY format: {format_name}")
    return count, properties, format_name, stream.tell()


def read_points(path: Path, sample_only: bool = False):
    with path.open("rb") as stream:
        count, properties, format_name, offset = read_header(stream)
        amount = min(count, 32) if sample_only else count
        if format_name == "ascii":
            values = np.loadtxt(stream, max_rows=amount, ndmin=2)
            names = [name for name, _ in properties]
            points = values[:, [names.index(axis) for axis in ("x", "y", "z")]]
        else:
            endian = "<" if format_name == "binary_little_endian" else ">"
            dtype = np.dtype([(name, endian + kind) for name, kind in properties])
            if path.stat().st_size < offset + count * dtype.itemsize:
                raise ValueError("PLY vertex payload is shorter than its header")
            values = np.fromfile(stream, dtype=dtype, count=amount)
            points = np.column_stack([values[axis] for axis in ("x", "y", "z")])
        if len(points) != amount or not np.isfinite(points).all():
            raise ValueError("PLY vertices are truncated or nonfinite")
        return np.ascontiguousarray(points, dtype=np.float32), count


def thin_points(points: np.ndarray, voxel_size: float, max_points: int) -> np.ndarray:
    if voxel_size > 0 and len(points) > 0:
        origin = points.min(axis=0)
        idx = np.floor((points - origin) / voxel_size).astype(np.int64)
        dims = idx.max(axis=0) + 1
        keys = (idx[:, 0] + dims[0] * (idx[:, 1] + dims[1] * idx[:, 2])).astype(np.uint64)
        _, first_idx = np.unique(keys, return_index=True)
        points = points[first_idx]
    if max_points and len(points) > max_points:
        indices = np.linspace(0, len(points) - 1, max_points, dtype=np.int64)
        points = points[indices]
    return np.ascontiguousarray(points, dtype=np.float32)


def split_ground(points: np.ndarray):
    quantized = np.rint(points[:, 2] * 100).astype(np.int32)
    levels, counts = np.unique(quantized, return_counts=True)
    ground_z = float(levels[np.argmax(counts)]) / 100.0
    mask = np.abs(points[:, 2] - ground_z) <= 0.015
    return points[~mask], points[mask], ground_z


def axis_images(origin: float, size: int, resolution: float, interval):
    first = math.ceil((interval[0] - origin) / resolution - 0.5)
    last = math.floor((interval[1] - origin) / resolution - 0.5)
    period = 2 * (size - 1)
    images = []
    for sign in (1, -1):
        bmin, bmax = (0, size - 1) if sign == 1 else (-(size - 1), 0)
        kmin = math.ceil((first - bmax) / period)
        kmax = math.floor((last - bmin) / period)
        images.extend((sign, k * period) for k in range(kmin, kmax + 1))
    return images, first, last


def expand_mirrored(points, bounds, resolution, max_points,
                    x_interval=VIEW_X, y_interval=VIEW_Y):
    origin = bounds[0].astype(np.float64)
    r32 = np.float32(resolution)
    size = np.ceil((bounds[1] - bounds[0] + np.float32(0.002)) / r32).astype(np.int64)
    indices = np.floor((points + np.float32(0.001) - bounds[0]) / r32).astype(np.int64)
    x_images, xfirst, xlast = axis_images(origin[0], int(size[0]), resolution, x_interval)
    y_images, yfirst, ylast = axis_images(origin[1], int(size[1]), resolution, y_interval)
    nx, ny = xlast - xfirst + 1, ylast - yfirst + 1
    tiles = []
    for xsign, xoffset in x_images:
        ix = xsign * indices[:, 0] + xoffset
        xmask = (ix >= xfirst) & (ix <= xlast)
        for ysign, yoffset in y_images:
            iy = ysign * indices[:, 1] + yoffset
            keep = xmask & (iy >= yfirst) & (iy <= ylast)
            if not keep.any():
                continue
            key = (ix[keep] - xfirst) + nx * ((iy[keep] - yfirst) + ny * indices[keep, 2])
            tiles.append(key.astype(np.uint64))
    keys = np.unique(np.concatenate(tiles))
    occupied_count = len(keys)
    if max_points and len(keys) > max_points:
        keys = keys[np.linspace(0, len(keys) - 1, max_points, dtype=np.int64)]
    keys = keys.astype(np.int64)
    world_indices = np.column_stack((keys % nx + xfirst, (keys // nx) % ny + yfirst, keys // (nx * ny)))
    world_points = (origin + (world_indices + 0.5) * resolution).astype(np.float32)
    return world_points, {
        "grid_size_xyz": size.tolist(),
        "mirror_period_xy_m": (2 * (size[:2] - 1) * resolution).tolist(),
        "world_x_bounds_m": list(x_interval),
        "world_y_bounds_m": list(y_interval),
        "occupied_cells_before_cap": occupied_count,
    }


def cloud_message(points, stamp=None):
    from sensor_msgs.msg import PointCloud2, PointField
    from std_msgs.msg import Header
    values = np.empty((len(points), 4), dtype="<f4")
    values[:, :3], values[:, 3] = points, points[:, 2]
    payload = array.array("B")
    payload.frombytes(values.tobytes())
    header = Header(frame_id="world")
    if stamp is not None:
        header.stamp = stamp
    return PointCloud2(
        header=header, height=1, width=len(points),
        fields=[PointField(name=name, offset=4 * i, datatype=PointField.FLOAT32, count=1)
                for i, name in enumerate(("x", "y", "z", "intensity"))],
        is_bigendian=False, point_step=16, row_step=16 * len(points),
        data=payload, is_dense=True,
    )


def info_markers(points, stamp, show_endpoints=True):
    from geometry_msgs.msg import Point
    from visualization_msgs.msg import Marker, MarkerArray
    bounds_min, bounds_max = points.min(axis=0), points.max(axis=0)
    outline = Marker()
    outline.header.frame_id, outline.header.stamp = "world", stamp
    outline.ns, outline.id, outline.type, outline.action = "field_outline", 0, Marker.LINE_STRIP, Marker.ADD
    outline.pose.orientation.w = 1.0
    outline.scale.x = 0.15
    outline.color.r, outline.color.g, outline.color.b, outline.color.a = 0.18, 0.29, 0.36, 1.0
    for x, y in ((bounds_min[0], bounds_min[1]), (bounds_max[0], bounds_min[1]),
                 (bounds_max[0], bounds_max[1]), (bounds_min[0], bounds_max[1]),
                 (bounds_min[0], bounds_min[1])):
        outline.points.append(Point(x=float(x), y=float(y), z=0.05))
    clear = Marker()
    clear.header = outline.header
    clear.pose.orientation.w = 1.0
    clear.action = Marker.DELETEALL
    markers = [clear, outline]
    endpoints = ((1, START, (0.12, 0.42, 0.88)), (2, GOAL, (0.90, 0.20, 0.17))) if show_endpoints else ()
    for marker_id, position, color in endpoints:
        if not np.all(position[:2] >= bounds_min[:2]) or not np.all(position[:2] <= bounds_max[:2]):
            continue
        endpoint = Marker()
        endpoint.header = outline.header
        endpoint.ns, endpoint.id, endpoint.type, endpoint.action = "flight_endpoints", marker_id, Marker.SPHERE, Marker.ADD
        endpoint.pose.orientation.w = 1.0
        endpoint.pose.position = Point(x=float(position[0]), y=float(position[1]), z=float(position[2]))
        endpoint.scale.x = endpoint.scale.y = endpoint.scale.z = 2.0
        endpoint.color.r, endpoint.color.g, endpoint.color.b, endpoint.color.a = *color, 1.0
        markers.append(endpoint)
    return MarkerArray(markers=markers)


def rviz_config(map_name: str, base_only: bool = False):
    config = yaml.safe_load((BASE / "rviz_demo/ood_map.rviz").read_text(encoding="utf-8"))
    _, _, _, (min_col, max_col) = MAPS[map_name]
    obstacles = next(d for d in config["Visualization Manager"]["Displays"] if d["Name"] == "Obstacles")
    obstacles["Min Color"] = min_col
    obstacles["Max Color"] = max_col
    if base_only:
        camera = config["Visualization Manager"]["Views"]["Current"]
        camera["Focal Point"] = {"X": 0, "Y": 0, "Z": 4}
        camera["Distance"] = 90
    return config


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("map", choices=tuple(MAPS))
    parser.add_argument("--voxel-size", type=float, default=0.15, help="display voxel size in metres; 0 disables")
    parser.add_argument("--max-points", type=int, default=800000, help="display point cap; 0 disables")
    parser.add_argument("--base-only", action="store_true", help="show just the 60x60m base PLY without mirror expansion")
    parser.add_argument("--ros-domain-id", type=int, help="default: forest=94, dense_clutter=95, inclines=93")
    parser.add_argument("--hide-endpoints", action="store_true", help="hide start/goal spheres")
    parser.add_argument("--no-rviz", action="store_true", help="publish only; keep this terminal running")
    parser.add_argument("--software-rendering", action="store_true", help="RViz uses software OpenGL")
    parser.add_argument("--check-only", action="store_true", help="check PLY header/sample and ROS message layout only")
    args = parser.parse_args()

    path, title, default_domain, _ = MAPS[args.map]
    domain = default_domain if args.ros_domain_id is None else args.ros_domain_id
    if not path.is_file():
        parser.error(f"Missing PLY: {path} (run generate_ood_scenes.py first)")

    os.environ["ROS_DOMAIN_ID"], os.environ["ROS_LOCALHOST_ONLY"] = str(domain), "1"
    points, source_count = read_points(path, sample_only=args.check_only)
    if args.check_only:
        message = cloud_message(points)
        assert message.point_step == 16 and len(message.data) == message.row_step
        print(json.dumps({
            "map": args.map,
            "title": title,
            "ply": str(path),
            "declared_vertices": source_count,
            "checked_sample_points": len(points),
            "frame": message.header.frame_id,
            "ros_domain_id": domain,
            "mirror_expansion": not args.base_only,
            "start_xyz_m": START.tolist(),
            "goal_xyz_m": GOAL.tolist(),
        }, ensure_ascii=False))
        return 0

    source_bounds = np.stack((points.min(axis=0), points.max(axis=0)))
    if args.base_only:
        points = thin_points(points, args.voxel_size, args.max_points)
        bounds_points, expansion = source_bounds, None
    else:
        points = thin_points(points, args.voxel_size, 0)
        points, expansion = expand_mirrored(points, source_bounds, RESOLUTION, args.max_points)
        bounds_points = np.array([
            [VIEW_X[0], VIEW_Y[0], source_bounds[0, 2]],
            [VIEW_X[1], VIEW_Y[1], source_bounds[1, 2]],
        ])
    obstacles, ground, ground_z = split_ground(points)

    import rclpy
    from rclpy.executors import ExternalShutdownException
    from rclpy.node import Node
    from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy
    from sensor_msgs.msg import PointCloud2
    from visualization_msgs.msg import MarkerArray

    runtime_parent = BASE / "rviz_demo/runtime"
    runtime_parent.mkdir(parents=True, exist_ok=True)
    runtime = Path(tempfile.mkdtemp(prefix=f"{args.map}_{os.getpid()}_", dir=runtime_parent))
    for variable, directory in (("ROS_LOG_DIR", "ros_logs"), ("ROS_HOME", "ros_home"),
                                ("XDG_CONFIG_HOME", "xdg_config"), ("XDG_CACHE_HOME", "xdg_cache")):
        location = runtime / directory
        location.mkdir()
        os.environ[variable] = str(location)
    runtime_config = runtime / "ood_map.rviz"
    runtime_config.write_text(yaml.safe_dump(rviz_config(args.map, args.base_only), sort_keys=False), encoding="utf-8")

    rviz = None
    node = None
    rclpy.init(args=[])
    try:
        node = Node("comparison_ood_map_viewer")
        qos = QoSProfile(
            depth=1, history=HistoryPolicy.KEEP_LAST,
            reliability=ReliabilityPolicy.RELIABLE, durability=DurabilityPolicy.TRANSIENT_LOCAL,
        )
        publishers = [
            node.create_publisher(PointCloud2, "/comparison/obstacles", qos),
            node.create_publisher(PointCloud2, "/comparison/ground", qos),
            node.create_publisher(MarkerArray, "/comparison/map_info", qos),
        ]
        stamp = node.get_clock().now().to_msg()
        messages = [
            cloud_message(obstacles, stamp),
            cloud_message(ground, stamp),
            info_markers(bounds_points, stamp, show_endpoints=not args.hide_endpoints),
        ]
        for publisher, message in zip(publishers, messages):
            publisher.publish(message)
        print(
            f"{title}: source={source_count:,}, display={len(points):,}, "
            f"obstacles={len(obstacles):,}, ground={len(ground):,}, ground_z={ground_z:g}m",
            flush=True,
        )
        print(f"ROS_DOMAIN_ID={domain}; Fixed Frame=world; runtime: {runtime}", flush=True)
        if expansion:
            print("Simulator mirror layout:", json.dumps(expansion), flush=True)
        if not args.no_rviz:
            executable = shutil.which("rviz2")
            if not executable:
                raise RuntimeError("rviz2 is not on PATH; source /opt/ros/humble/setup.bash")
            rviz_env = dict(os.environ)
            for variable in ("QT_QPA_PLATFORM_PLUGIN_PATH", "QT_QPA_FONTDIR"):
                if "/cv2/qt/" in rviz_env.get(variable, "").replace("\\", "/"):
                    rviz_env.pop(variable)
            if args.software_rendering:
                rviz_env["LIBGL_ALWAYS_SOFTWARE"] = "1"
            rviz = subprocess.Popen(
                [executable, "-d", str(runtime_config)], cwd=runtime,
                env=rviz_env, start_new_session=True,
            )
            while rclpy.ok() and rviz.poll() is None:
                rclpy.spin_once(node, timeout_sec=0.25)
            if rviz.returncode not in (None, 0):
                raise RuntimeError(f"RViz exited with code {rviz.returncode}")
        else:
            variables = ("ROS_DOMAIN_ID", "ROS_LOCALHOST_ONLY", "ROS_LOG_DIR", "ROS_HOME",
                         "XDG_CONFIG_HOME", "XDG_CACHE_HOME")
            env_prefix = " ".join(f"{k}={shlex.quote(os.environ[k])}" for k in variables)
            print("Open another terminal:", env_prefix, shlex.join(["rviz2", "-d", str(runtime_config)]), flush=True)
            rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        if rviz is not None and rviz.poll() is None:
            os.killpg(rviz.pid, signal.SIGINT)
            try:
                rviz.wait(timeout=5)
            except subprocess.TimeoutExpired:
                os.killpg(rviz.pid, signal.SIGTERM)
                rviz.wait(timeout=5)
        if node is not None:
            node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
