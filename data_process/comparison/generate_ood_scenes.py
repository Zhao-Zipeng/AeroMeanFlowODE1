#!/usr/bin/env python3
"""Generate 3 benchmark PLY maps in data_process/comparison/maps/ (AERO-MPPI Fig. 5 aligned).

All maps strictly match the Simulator CUDA depth renderer contract:
- Domain: x in [-30, 30], y in [-30, 30], z in [0, 12..15], voxel resolution = 0.1 m
- Binary little-endian float32 XYZ PLY (compatible with sensor_simulator_cuda & RViz2)
- Strict exact cKDTree clearance audit on the simulator's mirror-folded world coordinates
  for BOTH start=(0, 0, 2) and goal=(100, 0, 2), guaranteeing obstacle clearance >> 0.5 m
  (collision radius = 0.5 m; nearest point in full cloud is strictly the z=0 ground at 2.0 m).

Three complementary benchmark scenes (calibrated for 0.5 m collision radius):
1. forest        : ~190 randomly scaled & tilted real 3D trees from Simulator/src/pointcloud/tree.ply (tree_dist=4.2 m)
2. dense_clutter : High-density multi-scale vertical columns (min_gap=2.35 m) + mid-air overhang beams (Fig. 5b)
3. inclines      : 350 randomly tilted 3D cross-poles / diagonal beams (Fig. 5c)
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

BASE = Path(__file__).resolve().parent
ROOT = BASE.parent.parent
MAPS_DIR = BASE / "maps"
TREE_PLY = ROOT.parent / "Simulator/src/pointcloud/tree.ply"

X_LEN = 60.0
Y_LEN = 60.0
Z_MAX = 15.0
RES = 0.1
ORIGIN = np.array([-X_LEN / 2.0, -Y_LEN / 2.0, 0.0], dtype=np.float64)
NX = int(round(X_LEN / RES)) + 1
NY = int(round(Y_LEN / RES)) + 1
NZ = int(round(Z_MAX / RES)) + 1
GRID_SIZE = np.array([NX, NY], dtype=np.int64)

START = np.array([0.0, 0.0, 2.0], dtype=np.float64)
GOAL = np.array([100.0, 0.0, 2.0], dtype=np.float64)
COLLISION_RADIUS_M = 0.50


def fold_xy(points: np.ndarray) -> np.ndarray:
    """Exact inverse of Simulator CUDA symmetric mirror indexing (period = 2*(N-1)*res)."""
    output = np.asarray(points, dtype=np.float64).copy()
    for axis in range(2):
        period = 2.0 * (int(GRID_SIZE[axis]) - 1)
        coord = np.mod((output[..., axis] - ORIGIN[axis]) / RES, period)
        output[..., axis] = ORIGIN[axis] + np.where(
            coord > GRID_SIZE[axis] - 1, period - coord, coord
        ) * RES
    return output


def read_xyz_ply(path: Path) -> np.ndarray:
    scalar_types = {
        "float": "f4", "float32": "f4", "double": "f8", "float64": "f8",
        "char": "i1", "int8": "i1", "uchar": "u1", "uint8": "u1",
        "short": "i2", "int16": "i2", "ushort": "u2", "uint16": "u2",
        "int": "i4", "int32": "i4", "uint": "u4", "uint32": "u4",
    }
    with path.open("rb") as stream:
        if stream.readline().strip() != b"ply":
            raise ValueError(f"Not a PLY file: {path}")
        props, count, fmt, elem, first = [], None, None, None, None
        while True:
            raw = stream.readline()
            if not raw:
                raise ValueError("Truncated PLY header")
            parts = raw.decode("ascii").strip().split()
            if not parts:
                continue
            if parts[0] == "end_header":
                break
            if parts[0] == "format":
                fmt = parts[1]
            elif parts[0] == "element":
                elem = parts[1]
                first = first or elem
                if elem == "vertex":
                    count = int(parts[2])
            elif parts[0] == "property" and elem == "vertex":
                props.append((parts[2], scalar_types[parts[1]]))
        if fmt in ("binary_little_endian", "binary_big_endian"):
            endian = "<" if fmt == "binary_little_endian" else ">"
            dtype = np.dtype([(n, endian + k) for n, k in props])
            verts = np.fromfile(stream, dtype=dtype, count=count)
            pts = np.column_stack([verts[a] for a in ("x", "y", "z")])
        elif fmt == "ascii":
            names = [n for n, _ in props]
            verts = np.loadtxt(stream, max_rows=count, ndmin=2)
            pts = verts[:, [names.index(a) for a in ("x", "y", "z")]]
        else:
            raise ValueError(f"Unsupported PLY format: {fmt}")
    return np.ascontiguousarray(pts, dtype=np.float64)


def write_ply_xyz(path: Path, points: np.ndarray) -> None:
    pts = np.ascontiguousarray(points, dtype="<f4")
    if pts.ndim != 2 or pts.shape[1] != 3 or len(pts) == 0:
        raise ValueError(f"Expected non-empty [N,3] points, got {pts.shape}")
    path.parent.mkdir(parents=True, exist_ok=True)
    header = (
        "ply\n"
        "format binary_little_endian 1.0\n"
        f"element vertex {len(pts)}\n"
        "property float x\n"
        "property float y\n"
        "property float z\n"
        "end_header\n"
    ).encode("ascii")
    with path.open("wb") as stream:
        stream.write(header)
        pts.tofile(stream)


def rotation_xyz(roll_deg: float, pitch_deg: float, yaw_deg: float) -> np.ndarray:
    r, p, y = np.deg2rad([roll_deg, pitch_deg, yaw_deg])
    rx = np.array([[1.0, 0.0, 0.0], [0.0, math.cos(r), -math.sin(r)], [0.0, math.sin(r), math.cos(r)]])
    ry = np.array([[math.cos(p), 0.0, math.sin(p)], [0.0, 1.0, 0.0], [-math.sin(p), 0.0, math.cos(p)]])
    rz = np.array([[math.cos(y), -math.sin(y), 0.0], [math.sin(y), math.cos(y), 0.0], [0.0, 0.0, 1.0]])
    return rz @ ry @ rx


def voxelize_and_finalize(
    obstacle_chunks: list[np.ndarray],
    safe_cylinders: list[tuple[np.ndarray, float]],
    add_ground: bool = True,
    z_cap: float = Z_MAX,
    ceiling_z: float | None = None,
) -> np.ndarray:
    """Clip to bounds, carve guaranteed safe cylinders around start & folded goal, add ground/ceiling, deduplicate."""
    if ceiling_z is not None:
        z_cap = min(z_cap, float(ceiling_z))
    obs = np.concatenate(obstacle_chunks, axis=0) if obstacle_chunks else np.zeros((0, 3), dtype=np.float64)
    in_bounds = (
        (obs[:, 0] >= -X_LEN / 2.0) & (obs[:, 0] <= X_LEN / 2.0)
        & (obs[:, 1] >= -Y_LEN / 2.0) & (obs[:, 1] <= Y_LEN / 2.0)
        & (obs[:, 2] >= RES) & (obs[:, 2] <= z_cap)
    )
    obs = obs[in_bounds]

    for center, radius in safe_cylinders:
        dx = obs[:, 0] - center[0]
        dy = obs[:, 1] - center[1]
        obs = obs[(dx * dx + dy * dy) > (radius * radius)]

    chunks = [obs]
    if add_ground:
        gx = np.arange(-X_LEN / 2.0, X_LEN / 2.0 + 1e-6, 0.2)
        gy = np.arange(-Y_LEN / 2.0, Y_LEN / 2.0 + 1e-6, 0.2)
        xx, yy = np.meshgrid(gx, gy, indexing="ij")
        ground = np.column_stack((xx.ravel(), yy.ravel(), np.zeros(xx.size, dtype=np.float64)))
        chunks.append(ground)
    if ceiling_z is not None:
        cx = np.arange(-X_LEN / 2.0, X_LEN / 2.0 + 1e-6, 0.2)
        cy = np.arange(-Y_LEN / 2.0, Y_LEN / 2.0 + 1e-6, 0.2)
        cxx, cyy = np.meshgrid(cx, cy, indexing="ij")
        ceiling = np.column_stack((cxx.ravel(), cyy.ravel(), np.full(cxx.size, float(ceiling_z), dtype=np.float64)))
        chunks.append(ceiling)

    all_pts = np.concatenate(chunks, axis=0)
    idx = np.rint((all_pts - ORIGIN) / RES).astype(np.int64)
    valid = (
        (idx[:, 0] >= 0) & (idx[:, 0] < NX)
        & (idx[:, 1] >= 0) & (idx[:, 1] < NY)
        & (idx[:, 2] >= 0) & (idx[:, 2] < NZ)
    )
    idx = idx[valid]
    keys = (idx[:, 0] + NX * (idx[:, 1] + NY * idx[:, 2])).astype(np.uint64)
    uniq = np.unique(keys)
    ux = (uniq % NX).astype(np.float64)
    uy = ((uniq // NX) % NY).astype(np.float64)
    uz = (uniq // (NX * NY)).astype(np.float64)
    pts = ORIGIN + np.column_stack((ux, uy, uz)) * RES
    return pts.astype(np.float32)


def audit_endpoint_clearance(pts: np.ndarray, min_obstacle_clearance_m: float = 2.0) -> dict:
    """Exact 3D cKDTree clearance check at start=(0,0,2) and mirror-folded goal=(100,0,2)."""
    folded = fold_xy(np.stack((START, GOAL), axis=0))
    obs = pts[pts[:, 2] > 0.05]
    tree_obs = cKDTree(obs)
    tree_all = cKDTree(pts)
    d_obs = tree_obs.query(folded, workers=1)[0]
    d_all = tree_all.query(folded, workers=1)[0]
    # Also verify no obstacle lies inside the 0.15 m preflight hover box + 0.5 m collision radius
    if float(d_obs[0]) < min_obstacle_clearance_m:
        raise RuntimeError(
            f"Start clearance violated! obstacle_dist={d_obs[0]:.3f}m < {min_obstacle_clearance_m}m"
        )
    if float(d_obs[1]) < min_obstacle_clearance_m:
        raise RuntimeError(
            f"Goal (folded {folded[1].tolist()}) clearance violated! "
            f"obstacle_dist={d_obs[1]:.3f}m < {min_obstacle_clearance_m}m"
        )
    if float(d_all[0]) <= COLLISION_RADIUS_M or float(d_all[1]) <= COLLISION_RADIUS_M:
        raise RuntimeError(f"Endpoint intersects collision radius {COLLISION_RADIUS_M}m: {d_all}")
    return {
        "folded_start_xyz": folded[0].round(3).tolist(),
        "folded_goal_xyz": folded[1].round(3).tolist(),
        "start_obstacle_clearance_m": round(float(d_obs[0]), 4),
        "start_full_clearance_m": round(float(d_all[0]), 4),
        "goal_obstacle_clearance_m": round(float(d_obs[1]), 4),
        "goal_full_clearance_m": round(float(d_all[1]), 4),
        "collision_radius_m": COLLISION_RADIUS_M,
        "safe_at_start_and_goal": True,
    }


def sample_cylinder_surface(
    p0: np.ndarray,
    axis: np.ndarray,
    length: float,
    radius: float,
    step: float = RES,
) -> np.ndarray:
    axis = axis / np.linalg.norm(axis)
    ref = np.array([0.0, 0.0, 1.0]) if abs(axis[2]) < 0.9 else np.array([1.0, 0.0, 0.0])
    u = np.cross(axis, ref)
    u /= np.linalg.norm(u)
    v = np.cross(axis, u)

    n_len = max(2, int(math.ceil(length / step)) + 1)
    n_ang = max(12, int(math.ceil(2.0 * math.pi * radius / step)))
    t_vals = np.linspace(0.0, length, n_len)
    ang_vals = np.linspace(0.0, 2.0 * math.pi, n_ang, endpoint=False)
    tt, aa = np.meshgrid(t_vals, ang_vals, indexing="ij")
    ca, sa = np.cos(aa).ravel()[:, None], np.sin(aa).ravel()[:, None]
    pts = (
        p0[None, :]
        + tt.ravel()[:, None] * axis[None, :]
        + radius * (ca * u[None, :] + sa * v[None, :])
    )
    if radius >= step:
        r_vals = np.arange(0.0, radius, step)
        rr, aa_cap = np.meshgrid(r_vals, ang_vals, indexing="ij")
        rad_off = rr.ravel()[:, None] * (
            np.cos(aa_cap).ravel()[:, None] * u[None, :] + np.sin(aa_cap).ravel()[:, None] * v[None, :]
        )
        pts = np.concatenate((pts, p0[None, :] + rad_off, p0[None, :] + length * axis[None, :] + rad_off), axis=0)
    return pts


def generate_forest(seed: int = 202, tree_dist: float = 4.2, ceiling_z: float | None = None) -> tuple[np.ndarray, dict]:
    """Scene 1: Realistic 3D Forest (AERO-MPPI Fig. 5a aligned; calibrated tree_dist=4.2 m -> ~190 trees)."""
    if not TREE_PLY.is_file():
        raise FileNotFoundError(f"Missing Simulator tree model: {TREE_PLY}")
    source = read_xyz_ply(TREE_PLY)
    rng = np.random.default_rng(seed)
    folded = fold_xy(np.stack((START, GOAL), axis=0))
    clearance_3d = 2.5  # Strict 3D obstacle clearance around start & folded goal (>> 0.5 m)

    n_x = int(X_LEN // tree_dist)
    n_y = int(Y_LEN // tree_dist)
    cell_x = X_LEN / n_x
    cell_y = Y_LEN / n_y
    chunks = []
    placed = 0

    for ix in range(n_x):
        for iy in range(n_y):
            scale = float(rng.uniform(0.55, 1.0))
            roll = float(rng.uniform(-10.0, 10.0))
            pitch = float(rng.uniform(-10.0, 10.0))
            yaw = float(rng.uniform(0.0, 360.0))
            tree = (source @ rotation_xyz(roll, pitch, yaw).T) * scale
            tree[:, 2] -= float(tree[:, 2].min())

            lo = np.maximum(
                ORIGIN[:2] + np.array([ix * cell_x, iy * cell_y]),
                ORIGIN[:2] - tree[:, :2].min(axis=0) + RES,
            )
            hi = np.minimum(
                ORIGIN[:2] + np.array([(ix + 1) * cell_x, (iy + 1) * cell_y]),
                -ORIGIN[:2] - tree[:, :2].max(axis=0) - RES,
            )
            if np.any(lo >= hi):
                continue

            band = tree[(tree[:, 2] >= START[2] - clearance_3d - RES) & (tree[:, 2] <= START[2] + clearance_3d + RES)]
            accepted = False
            for _ in range(80):
                xy = rng.uniform(lo, hi)
                if len(band):
                    shifted = band + np.array([xy[0], xy[1], 0.0])
                    if any(float(np.min(np.linalg.norm(shifted - ep, axis=1))) < clearance_3d + 0.15 for ep in folded):
                        continue
                accepted = True
                break
            if not accepted:
                continue
            tree[:, :2] += xy
            chunks.append(tree)
            placed += 1

    # No hard cylinder carving needed because every tree was placed cleanly outside clearance_3d;
    # still enforce 2.2 m safety net on final voxelized cloud.
    safe_cylinders = [(folded[0], 2.2), (folded[1], 2.2)]
    pts = voxelize_and_finalize(chunks, safe_cylinders, add_ground=True, z_cap=Z_MAX, ceiling_z=ceiling_z)
    audit = audit_endpoint_clearance(pts, min_obstacle_clearance_m=2.1)
    meta = {
        "scene": "forest",
        "description": f"Realistic 3D Forest (~{placed} randomly scaled/tilted trees, AERO-MPPI Fig. 5a)",
        "seed": seed,
        "tree_dist_m": tree_dist,
        "tree_count": placed,
        "scale_range": [0.55, 1.0],
        "tilt_deg_range": [-10.0, 10.0],
        "points": int(len(pts)),
        "clearance_audit": audit,
    }
    return pts, meta


def generate_dense_clutter(
    seed: int = 303,
    n_pillars: int = 190,
    n_beams: int = 35,
    min_gap: float = 2.35,
    ceiling_z: float | None = None,
) -> tuple[np.ndarray, dict]:
    """Scene 2: High-density multi-scale vertical columns + mid-air overhang beams (AERO-MPPI Fig. 5b)."""
    rng = np.random.default_rng(seed)
    folded = fold_xy(np.stack((START, GOAL), axis=0))
    chunks = []
    centers = []
    radii = []
    attempts = 0
    while len(centers) < n_pillars and attempts < n_pillars * 40:
        attempts += 1
        cx = float(rng.uniform(-X_LEN / 2.0 + 1.0, X_LEN / 2.0 - 1.0))
        cy = float(rng.uniform(-Y_LEN / 2.0 + 1.0, Y_LEN / 2.0 - 1.0))
        r = float(rng.uniform(0.25, 0.85))
        if (math.hypot(cx - folded[0, 0], cy - folded[0, 1]) < 3.5 + r
                or math.hypot(cx - folded[1, 0], cy - folded[1, 1]) < 3.0 + r):
            continue
        ok = True
        for (px, py), pr in zip(centers, radii):
            if math.hypot(cx - px, cy - py) < (r + pr + min_gap):
                ok = False
                break
        if ok:
            centers.append((cx, cy))
            radii.append(r)
            h_min = max(6.0, float(ceiling_z)) if ceiling_z is not None else 6.0
            h = float(rng.uniform(h_min, 10.5))
            chunks.append(sample_cylinder_surface(
                np.array([cx, cy, 0.0]), np.array([0.0, 0.0, 1.0]), h, r))

    beam_placed = 0
    for _ in range(n_beams):
        bx = float(rng.uniform(-X_LEN / 2.0 + 3.0, X_LEN / 2.0 - 3.0))
        by = float(rng.uniform(-Y_LEN / 2.0 + 3.0, Y_LEN / 2.0 - 3.0))
        if (math.hypot(bx - folded[0, 0], by - folded[0, 1]) < 5.0
                or math.hypot(bx - folded[1, 0], by - folded[1, 1]) < 4.5):
            continue
        bz = float(rng.uniform(2.6, 4.8))
        yaw = float(rng.uniform(0.0, math.pi))
        blen = float(rng.uniform(2.5, 5.0))
        brad = float(rng.uniform(0.18, 0.30))
        axis = np.array([math.cos(yaw), math.sin(yaw), 0.0])
        p0 = np.array([bx, by, bz]) - 0.5 * blen * axis
        chunks.append(sample_cylinder_surface(p0, axis, blen, brad))
        beam_placed += 1

    safe_cylinders = [(folded[0], 3.5), (folded[1], 3.0)]
    pts = voxelize_and_finalize(chunks, safe_cylinders, add_ground=True, z_cap=12.0, ceiling_z=ceiling_z)
    audit = audit_endpoint_clearance(pts, min_obstacle_clearance_m=2.8)
    meta = {
        "scene": "dense_clutter",
        "description": "High-density multi-scale vertical columns + mid-air overhang beams (AERO-MPPI Fig. 5b)",
        "seed": seed,
        "pillar_count": len(centers),
        "min_gap_m": min_gap,
        "beam_count": beam_placed,
        "points": int(len(pts)),
        "clearance_audit": audit,
    }
    return pts, meta


def generate_inclines(seed: int = 101, count: int = 350, ceiling_z: float | None = None) -> tuple[np.ndarray, dict]:
    """Scene 3: 3D tilted cross-poles / inclined beams (AERO-MPPI Fig. 5c)."""
    rng = np.random.default_rng(seed)
    folded = fold_xy(np.stack((START, GOAL), axis=0))
    chunks = []
    n_side = int(math.ceil(math.sqrt(count)))
    cell = X_LEN / n_side
    placed = 0
    for ix in range(n_side):
        for iy in range(n_side):
            if placed >= count:
                break
            cx = -X_LEN / 2.0 + (ix + rng.uniform(0.1, 0.9)) * cell
            cy = -Y_LEN / 2.0 + (iy + rng.uniform(0.1, 0.9)) * cell
            tilt_deg = rng.uniform(22.0, 62.0)
            yaw_deg = rng.uniform(0.0, 360.0)
            tilt = math.radians(tilt_deg)
            yaw = math.radians(yaw_deg)
            axis = np.array([
                math.sin(tilt) * math.cos(yaw),
                math.sin(tilt) * math.sin(yaw),
                math.cos(tilt),
            ], dtype=np.float64)
            radius = rng.uniform(0.18, 0.42)
            z0 = 0.0 if rng.random() < 0.72 else rng.uniform(0.8, 3.8)
            length = rng.uniform(5.5, 11.0)
            p0 = np.array([cx, cy, z0], dtype=np.float64)
            pole_pts = sample_cylinder_surface(p0, axis, length, radius)
            # Drop intact poles that intrude into the takeoff/goal launch zones (avoids half-sliced stumps
            # right on the takeoff ring such as the (3.2, -1.4) slanted pole).
            d_start = np.hypot(pole_pts[:, 0] - folded[0, 0], pole_pts[:, 1] - folded[0, 1])
            d_goal = np.hypot(pole_pts[:, 0] - folded[1, 0], pole_pts[:, 1] - folded[1, 1])
            if float(d_start.min()) < 4.6 or float(d_goal.min()) < 3.5:
                continue
            chunks.append(pole_pts)
            placed += 1

    safe_cylinders = [(folded[0], 4.5), (folded[1], 3.5)]
    pts = voxelize_and_finalize(chunks, safe_cylinders, add_ground=True, z_cap=12.0, ceiling_z=ceiling_z)
    audit = audit_endpoint_clearance(pts, min_obstacle_clearance_m=3.4)
    meta = {
        "scene": "inclines",
        "description": "3D randomly tilted interlocking poles/beams (AERO-MPPI Fig. 5c)",
        "seed": seed,
        "obstacle_count": placed,
        "tilt_deg_range": [22.0, 62.0],
        "radius_m_range": [0.18, 0.42],
        "points": int(len(pts)),
        "clearance_audit": audit,
    }
    return pts, meta


def save_preview_figure(scenes_pts: list[tuple[str, str, np.ndarray, dict]], out_png: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    folded = fold_xy(np.stack((START, GOAL), axis=0))
    fig, axes = plt.subplots(2, 3, figsize=(16, 9.5), dpi=160)
    cmaps = ["YlGn", "winter", "viridis"]
    for col, ((name, title, pts, meta), cmap) in enumerate(zip(scenes_pts, cmaps)):
        obs = pts[pts[:, 2] > 0.15]
        if len(obs) > 120000:
            obs = obs[np.linspace(0, len(obs) - 1, 120000, dtype=np.int64)]
        ax_top = axes[0, col]
        flight_band = obs[(obs[:, 2] >= 0.4) & (obs[:, 2] <= 5.0)]
        ax_top.scatter(flight_band[:, 0], flight_band[:, 1], c=flight_band[:, 2],
                       cmap=cmap, s=0.45, alpha=0.68, vmin=0.4, vmax=5.0, rasterized=True)
        ax_top.scatter([folded[0, 0]], [folded[0, 1]], c="lime", edgecolors="black", s=95, zorder=10,
                       label=f"Start (0,0,2) clr={meta['clearance_audit']['start_obstacle_clearance_m']:.2f}m")
        ax_top.scatter([folded[1, 0]], [folded[1, 1]], c="gold", edgecolors="black", marker="*", s=150, zorder=10,
                       label=f"Goal fold (-20,0,2) clr={meta['clearance_audit']['goal_obstacle_clearance_m']:.2f}m")
        ax_top.set_xlim(-30, 30)
        ax_top.set_ylim(-30, 30)
        ax_top.set_aspect("equal")
        ax_top.set_title(f"({chr(97+col)}) {title}\nTop-Down (0.4m <= z <= 5.0m)", fontsize=10.5, fontweight="bold")
        ax_top.set_xlabel("X (m)")
        if col == 0:
            ax_top.set_ylabel("Y (m)")
        ax_top.legend(loc="upper left", fontsize=7.5, framealpha=0.88)
        ax_top.grid(True, alpha=0.25)

        ax_side = axes[1, col]
        corridor = obs[np.abs(obs[:, 1]) <= 4.0]
        ax_side.scatter(corridor[:, 0], corridor[:, 2], c=corridor[:, 1],
                        cmap="coolwarm", s=0.6, alpha=0.7, vmin=-4.0, vmax=4.0, rasterized=True)
        ax_side.axhline(2.0, color="green", linestyle="--", linewidth=1.0, alpha=0.8, label="Nominal flight z=2m")
        ax_side.set_xlim(-30, 30)
        ax_side.set_ylim(0, 11)
        ax_side.set_title(f"Side Slice (|Y| <= 4m) — {len(pts):,} pts", fontsize=9.5)
        ax_side.set_xlabel("X (m)")
        if col == 0:
            ax_side.set_ylabel("Z (m)")
            ax_side.legend(loc="upper right", fontsize=8)
        ax_side.grid(True, alpha=0.25)

    fig.suptitle("AeroDualFlow 3 Benchmark Environments (AERO-MPPI Fig. 5 Aligned, Verified Start/Goal Clearance >> 0.5m)",
                 fontsize=12.5, fontweight="bold")
    fig.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png)
    plt.close(fig)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--forest-dist", type=float, default=4.2)
    parser.add_argument("--dense-pillars", type=int, default=190)
    parser.add_argument("--dense-beams", type=int, default=35)
    parser.add_argument("--dense-min-gap", type=float, default=2.35)
    parser.add_argument("--inclines-count", type=int, default=350)
    parser.add_argument("--seed-offset", type=int, default=0)
    parser.add_argument("--map-index", type=int, default=0)
    parser.add_argument("--ceiling-z", type=float, default=None)
    parser.add_argument("--output-dir", type=Path, default=MAPS_DIR)
    args = parser.parse_args()

    out_root = args.output_dir.resolve()
    builders = [
        ("forest", "Forest (Scaled & Tilted 3D Trees)",
         lambda: generate_forest(seed=202 + args.seed_offset, tree_dist=args.forest_dist, ceiling_z=args.ceiling_z)),
        ("dense_clutter", "Dense-Clutter (Verticals + Overhangs)",
         lambda: generate_dense_clutter(
             seed=303 + args.seed_offset, n_pillars=args.dense_pillars,
             n_beams=args.dense_beams, min_gap=args.dense_min_gap, ceiling_z=args.ceiling_z)),
        ("inclines", "Inclines (3D Tilted Cross-Poles)",
         lambda: generate_inclines(seed=101 + args.seed_offset, count=args.inclines_count, ceiling_z=args.ceiling_z)),
    ]

    manifest = {}
    scenes_pts = []
    for name, title, fn in builders:
        pts, meta = fn()
        out_ply = out_root / name / f"pointcloud-{args.map_index}.ply"
        write_ply_xyz(out_ply, pts)
        meta["ply"] = str(out_ply)
        meta["map_index"] = args.map_index
        if args.ceiling_z is not None:
            meta["ceiling_z"] = float(args.ceiling_z)
        meta["bounds_min"] = pts.min(axis=0).round(3).tolist()
        meta["bounds_max"] = pts.max(axis=0).round(3).tolist()
        manifest[name] = meta
        scenes_pts.append((name, title, pts, meta))
        ca = meta["clearance_audit"]
        print(
            f"[GENERATED] {name:14s} (map={args.map_index}, ceil={args.ceiling_z}) -> {out_ply} ({len(pts):,} pts) | "
            f"start_obs_clr={ca['start_obstacle_clearance_m']:.2f}m (full={ca['start_full_clearance_m']:.2f}m) | "
            f"goal_obs_clr={ca['goal_obstacle_clearance_m']:.2f}m (full={ca['goal_full_clearance_m']:.2f}m)",
            flush=True,
        )

    manifest_name = "manifest.json" if args.map_index == 0 else f"manifest_map{args.map_index}.json"
    preview_name = "ood_scenes_preview.png" if args.map_index == 0 else f"ood_scenes_preview_map{args.map_index}.png"
    (out_root / manifest_name).write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    preview_png = out_root / preview_name
    save_preview_figure(scenes_pts, preview_png)
    print(f"[PREVIEW]   {preview_png}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
