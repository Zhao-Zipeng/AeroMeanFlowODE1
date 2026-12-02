#!/usr/bin/env python3
"""Visualize every recorded flight in one closed-loop benchmark directory.

The script reads existing ``trials.csv`` and per-trial ``trajectory.csv`` files.
It does not load a policy, start ROS, or modify benchmark measurements.

Example, from the repository root:

    python outputs/visualize_test_trajectories.py \
        outputs/AeroMeanFlow_8/best_forest_50

By default, one four-panel overview plus standalone XY, XZ, YZ, and 3-D views
are produced for each scene/map/start/goal group under
``<benchmark>/trajectory_visualization`` in PNG, PDF, and SVG formats.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
import tempfile
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import cm, colors
from matplotlib.lines import Line2D
import numpy as np


POSITION_COLUMNS = ("px", "py", "pz")
VELOCITY_COLUMNS = ("vx", "vy", "vz")


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def as_bool(value: str | None) -> bool:
    return str(value).strip().lower() in {"1", "true", "yes"}


def finite_float(row: dict[str, str], key: str) -> float:
    value = float(row[key])
    if not math.isfinite(value):
        raise ValueError(f"non-finite {key}")
    return value


def parse_trials(specification: str | None) -> set[int] | None:
    """Parse values such as ``0,2,5-9``; None means every recorded trial."""
    if specification is None:
        return None
    result: set[int] = set()
    for item in specification.split(","):
        item = item.strip()
        if not item:
            continue
        if "-" in item:
            start_text, end_text = item.split("-", 1)
            start, end = int(start_text), int(end_text)
            if start > end:
                raise ValueError(f"reversed trial range: {item}")
            result.update(range(start, end + 1))
        else:
            result.add(int(item))
    if not result:
        raise ValueError("--trials selected no trial IDs")
    return result


def local_trajectory_path(root: Path, row: dict[str, str]) -> Path:
    trial_id = int(row["trial_id"])
    local = root / "trials" / f"{row['scene']}_map{int(row['map_index'])}_trial{trial_id:02d}" / "trajectory.csv"
    if local.is_file():
        return local
    recorded = row.get("trajectory_csv", "").strip()
    if recorded:
        recorded_path = Path(recorded).expanduser()
        candidates = [recorded_path] if recorded_path.is_absolute() else [root / recorded_path, recorded_path]
        for candidate in candidates:
            if candidate.is_file():
                return candidate
    raise FileNotFoundError("trajectory.csv missing")


def load_trajectory(path: Path, goal: np.ndarray, *, window: str,
                    motion_threshold: float, arrival_radius: float) -> tuple[np.ndarray, np.ndarray, dict]:
    rows = read_csv(path)
    required = ("t", *POSITION_COLUMNS, *VELOCITY_COLUMNS)
    samples = np.asarray([[float(row[key]) for key in required] for row in rows], dtype=np.float64)
    if len(samples) < 2:
        raise ValueError("fewer than two trajectory samples")
    if not np.isfinite(samples).all():
        raise ValueError("non-finite trajectory sample")
    if np.any(np.diff(samples[:, 0]) < 0):
        raise ValueError("timestamps run backwards")
    begin, end = 0, len(samples) - 1
    reached = False
    if window == "flight":
        speed = np.linalg.norm(samples[:, 4:7], axis=1)
        moving = np.flatnonzero(speed > motion_threshold)
        if not len(moving):
            raise ValueError("no motion above threshold")
        begin = int(moving[0])
        arrivals = np.flatnonzero(np.linalg.norm(samples[:, 1:4] - goal, axis=1) <= arrival_radius)
        arrivals = arrivals[arrivals >= begin]
        reached = bool(len(arrivals))
        if reached:
            end = int(arrivals[0])
    if end <= begin:
        raise ValueError("selected trajectory window has fewer than two samples")
    positions = samples[begin:end + 1, 1:4]
    speeds = np.linalg.norm(samples[begin:end + 1, 4:7], axis=1)
    return positions, speeds, {
        "raw_samples": len(samples),
        "plotted_samples": len(positions),
        "start_index": begin,
        "end_index": end,
        "window_seconds": float(samples[end, 0] - samples[begin, 0]),
        "arrival_found": reached if window == "flight" else None,
    }


def load_benchmark(root: Path, *, selected_trials: set[int] | None, window: str,
                   motion_threshold: float | None, arrival_radius: float | None):
    trial_table = root / "trials.csv"
    if not trial_table.is_file():
        raise FileNotFoundError(f"missing {trial_table}")
    config_path = root / "effective_config.json"
    configuration = json.loads(config_path.read_text(encoding="utf-8")) if config_path.is_file() else {}
    flight = configuration.get("flight", {})
    threshold = float(motion_threshold if motion_threshold is not None
                      else flight.get("motion_speed_threshold_mps", 0.005))
    radius = float(arrival_radius if arrival_radius is not None else flight.get("arrival_radius_m", 5.0))
    collision_radius = float(configuration.get("metrics", {}).get("collision_radius_m", 0.5))
    if threshold < 0 or radius <= 0 or not np.isfinite([threshold, radius]).all():
        raise ValueError("motion threshold must be >= 0 and arrival radius must be > 0")

    groups: dict[tuple, list[dict]] = defaultdict(list)
    report = {"benchmark": str(root), "window": window, "motion_threshold_mps": threshold,
              "arrival_radius_m": radius, "collision_radius_m": collision_radius,
              "recorded_trials": 0, "included": [], "skipped": []}
    seen: set[tuple[str, int, int]] = set()
    for row in read_csv(trial_table):
        report["recorded_trials"] += 1
        trial_id = int(row["trial_id"])
        key = (row["scene"], int(row["map_index"]), trial_id)
        if key in seen:
            raise ValueError(f"duplicate trial row: {key}")
        seen.add(key)
        basic = {"scene": key[0], "map_index": key[1], "trial_id": trial_id,
                 "status": row.get("status", "unknown")}
        if selected_trials is not None and trial_id not in selected_trials:
            report["skipped"].append({**basic, "reason": "trial filter"})
            continue
        try:
            if row.get("metrics_valid", "").strip().lower() in {"0", "false"}:
                raise ValueError("benchmark marked metrics invalid")
            start = tuple(finite_float(row, f"start_{axis}") for axis in "xyz")
            goal = tuple(finite_float(row, f"goal_{axis}") for axis in "xyz")
            path = local_trajectory_path(root, row)
            positions, speeds, info = load_trajectory(
                path, np.asarray(goal), window=window, motion_threshold=threshold, arrival_radius=radius)
            oi_text = row.get("oi_m", "").strip()
            clearance = float(oi_text) if oi_text else float("nan")
            duration_text = row.get("trajectory_time_s", "").strip()
            duration = float(duration_text) if duration_text else info["window_seconds"]
            success = as_bool(row.get("success"))
            collision = as_bool(row.get("collision_detected"))
            group = (key[0], key[1], start, goal)
            record = {**basic, "positions": positions, "speeds": speeds, "success": success,
                      "collision": collision, "clearance_m": clearance, "duration_s": duration,
                      "trajectory_csv": str(path), **info}
            groups[group].append(record)
            serializable = {k: v for k, v in record.items() if k not in {"positions", "speeds"}}
            if not math.isfinite(serializable["clearance_m"]):
                serializable["clearance_m"] = None
            report["included"].append(serializable)
        except (OSError, ValueError, KeyError) as error:
            report["skipped"].append({**basic, "reason": str(error)})
    return groups, report


def scalar_values(trials: list[dict], color_by: str) -> tuple[np.ndarray, str, str]:
    if color_by == "trial":
        return np.asarray([t["trial_id"] for t in trials], dtype=float), "Trial ID", "viridis"
    if color_by == "time":
        return np.asarray([t["duration_s"] for t in trials], dtype=float), "Flight time (s)", "plasma"
    return np.asarray([t["clearance_m"] for t in trials], dtype=float), "Minimum clearance OI (m)", "viridis"


def safe_norm(values: np.ndarray) -> colors.Normalize:
    finite = values[np.isfinite(values)]
    if not len(finite):
        return colors.Normalize(0.0, 1.0)
    low, high = float(finite.min()), float(finite.max())
    if math.isclose(low, high):
        delta = max(abs(low) * 0.05, 0.05)
        low, high = low - delta, high + delta
    return colors.Normalize(low, high)


def downsample(points: np.ndarray, limit: int) -> np.ndarray:
    if len(points) <= limit:
        return points
    indices = np.linspace(0, len(points) - 1, limit, dtype=int)
    return points[indices]


def atomic_save(fig, path: Path, *, dpi: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix=path.stem + ".", suffix=path.suffix,
                                     delete=False) as stream:
        temporary = Path(stream.name)
    try:
        fig.savefig(temporary, format=path.suffix.lstrip("."), dpi=dpi,
                    bbox_inches="tight", pad_inches=0.12, facecolor="white")
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def evidence_text(trials: list[dict], collision_radius: float, window: str) -> str:
    successful = sum(t["success"] for t in trials)
    collisions = sum(t["collision"] for t in trials)
    clearances = np.asarray([t["clearance_m"] for t in trials], dtype=float)
    finite_clearances = clearances[np.isfinite(clearances)]
    clearance_text = (f"OI min/median: {finite_clearances.min():.3f}/{np.median(finite_clearances):.3f} m"
                      if len(finite_clearances) else "OI unavailable")
    window_text = "motion to first goal-radius entry" if window == "flight" else "full odometry record"
    return (f"n={len(trials)} · success {successful}/{len(trials)} · collisions {collisions} · "
            f"{clearance_text} · collision radius {collision_radius:.2f} m\n"
            f"Window: {window_text} · raw recorded samples, no smoothing or interpolation")


def legend_handles(trials: list[dict]) -> list[Line2D]:
    handles = [Line2D([], [], marker="o", linestyle="", color="#D2673D", label="Start"),
               Line2D([], [], marker="*", linestyle="", color="#243645", markersize=10, label="Goal")]
    if any(not t["success"] for t in trials):
        handles.append(Line2D([], [], color="#667380", linestyle="--", label="Unsuccessful trial"))
    return handles


def trajectory_style(trial: dict, value: float, cmap, norm: colors.Normalize) -> dict:
    return {
        "color": cmap(norm(value)) if math.isfinite(value) else "#9AA4AD",
        "linestyle": "-" if trial["success"] else "--",
        "linewidth": 1.15 if trial["success"] else 1.45,
        "alpha": 0.56 if trial["success"] else 0.9,
    }


def save_figure_formats(fig, output_stem: Path, formats: list[str], dpi: int) -> list[str]:
    written = []
    for extension in formats:
        path = output_stem.with_suffix("." + extension)
        atomic_save(fig, path, dpi=dpi)
        written.append(str(path.resolve()))
    plt.close(fig)
    return written


def plot_group(group: tuple, trials: list[dict], output_stem: Path, *, color_by: str,
               formats: list[str], dpi: int, max_points: int, collision_radius: float,
               window: str) -> list[str]:
    scene, map_index, start, goal = group
    values, colorbar_label, cmap_name = scalar_values(trials, color_by)
    norm, cmap = safe_norm(values), plt.get_cmap(cmap_name)
    fig = plt.figure(figsize=(14.2, 9.0))
    # Reserve explicit header and colorbar lanes. Automatic constrained layout
    # tends to overlap the long evidence subtitle with panel headings.
    grid = fig.add_gridspec(2, 2, left=.065, right=.875, bottom=.075, top=.825,
                           wspace=.19, hspace=.27, width_ratios=(1.05, 1.0),
                           height_ratios=(1.0, 1.0))
    ax_xy = fig.add_subplot(grid[0, 0])
    ax_xz = fig.add_subplot(grid[0, 1])
    ax_yz = fig.add_subplot(grid[1, 0])
    ax_3d = fig.add_subplot(grid[1, 1], projection="3d")
    axes_2d = [(ax_xy, 0, 1, "Top view", "X (m)", "Y (m)"),
               (ax_xz, 0, 2, "Side view", "X (m)", "Z (m)"),
               (ax_yz, 1, 2, "Cross-track view", "Y (m)", "Z (m)")]

    for trial, value in zip(trials, values):
        points = downsample(trial["positions"], max_points)
        style = trajectory_style(trial, value, cmap, norm)
        for axis, horizontal, vertical, *_ in axes_2d:
            axis.plot(points[:, horizontal], points[:, vertical], **style, rasterized=False)
        ax_3d.plot(points[:, 0], points[:, 1], points[:, 2], **style)

    for axis, horizontal, vertical, title, xlabel, ylabel in axes_2d:
        axis.scatter(start[horizontal], start[vertical], marker="o", s=52, color="#D2673D",
                     edgecolor="white", linewidth=.7, zorder=5)
        axis.scatter(goal[horizontal], goal[vertical], marker="*", s=110, color="#243645",
                     edgecolor="white", linewidth=.6, zorder=5)
        axis.set(title=title, xlabel=xlabel, ylabel=ylabel)
        axis.grid(alpha=.18, linewidth=.7)
        axis.margins(.035)
    ax_3d.scatter(*start, marker="o", s=38, color="#D2673D", depthshade=False)
    ax_3d.scatter(*goal, marker="*", s=80, color="#243645", depthshade=False)
    ax_3d.set(title="3D overview (display axes compressed)", xlabel="X (m)", ylabel="Y (m)", zlabel="Z (m)")
    ax_3d.view_init(elev=24, azim=-61)
    # The route is about 100 m long but only a few metres high. An equal-scale
    # 3-D box becomes unreadably flat, so only the display box is compressed;
    # tick values and trajectory coordinates remain physical metres.
    ax_3d.set_box_aspect((2.25, 1.25, .9))

    mappable = cm.ScalarMappable(norm=norm, cmap=cmap)
    mappable.set_array([])
    colorbar_axis = fig.add_axes([.91, .19, .018, .56])
    colorbar = fig.colorbar(mappable, cax=colorbar_axis)
    colorbar.set_label(colorbar_label)
    ax_xy.legend(handles=legend_handles(trials), loc="best", frameon=False)
    fig.suptitle(f"All closed-loop trajectories · {scene} map {map_index}", fontsize=18,
                 fontweight="bold", y=.975)
    fig.text(.5, .925, evidence_text(trials, collision_radius, window),
             ha="center", va="top", fontsize=10, color="#526171")
    return save_figure_formats(fig, output_stem, formats, dpi)


def plot_standalone_views(group: tuple, trials: list[dict], output_base: Path, *, color_by: str,
                          formats: list[str], dpi: int, max_points: int,
                          collision_radius: float, window: str) -> dict[str, list[str]]:
    """Export each projection as its own publication-ready figure."""
    scene, map_index, start, goal = group
    values, colorbar_label, cmap_name = scalar_values(trials, color_by)
    norm, cmap = safe_norm(values), plt.get_cmap(cmap_name)
    subtitle = evidence_text(trials, collision_radius, window)
    views = (
        ("top_view", 0, 1, "Top view (XY)", "X (m)", "Y (m)"),
        ("side_view", 0, 2, "Side view (XZ)", "X (m)", "Z (m)"),
        ("cross_track_view", 1, 2, "Cross-track view (YZ)", "Y (m)", "Z (m)"),
    )
    written: dict[str, list[str]] = {}

    for slug, horizontal, vertical, title, xlabel, ylabel in views:
        fig, axis = plt.subplots(figsize=(10.2, 6.4))
        fig.subplots_adjust(left=.10, right=.84, bottom=.12, top=.77)
        for trial, value in zip(trials, values):
            points = downsample(trial["positions"], max_points)
            axis.plot(points[:, horizontal], points[:, vertical],
                      **trajectory_style(trial, value, cmap, norm))
        axis.scatter(start[horizontal], start[vertical], marker="o", s=58, color="#D2673D",
                     edgecolor="white", linewidth=.7, zorder=5)
        axis.scatter(goal[horizontal], goal[vertical], marker="*", s=125, color="#243645",
                     edgecolor="white", linewidth=.6, zorder=5)
        axis.set(xlabel=xlabel, ylabel=ylabel)
        axis.grid(alpha=.18, linewidth=.7)
        axis.margins(.035)
        axis.legend(handles=legend_handles(trials), loc="best", frameon=False)
        colorbar_axis = fig.add_axes([.88, .18, .022, .52])
        colorbar = fig.colorbar(cm.ScalarMappable(norm=norm, cmap=cmap), cax=colorbar_axis)
        colorbar.set_label(colorbar_label)
        fig.suptitle(f"{title} · {scene} map {map_index}", fontsize=18,
                     fontweight="bold", y=.965)
        fig.text(.47, .885, subtitle, ha="center", va="top", fontsize=10, color="#526171")
        written[slug] = save_figure_formats(
            fig, output_base.with_name(f"{output_base.name}_{slug}"), formats, dpi)

    fig = plt.figure(figsize=(10.2, 7.2))
    fig.subplots_adjust(left=.03, right=.84, bottom=.07, top=.79)
    axis = fig.add_subplot(111, projection="3d")
    for trial, value in zip(trials, values):
        points = downsample(trial["positions"], max_points)
        axis.plot(points[:, 0], points[:, 1], points[:, 2],
                  **trajectory_style(trial, value, cmap, norm))
    axis.scatter(*start, marker="o", s=48, color="#D2673D", depthshade=False)
    axis.scatter(*goal, marker="*", s=95, color="#243645", depthshade=False)
    axis.set(xlabel="X (m)", ylabel="Y (m)", zlabel="Z (m)")
    axis.view_init(elev=24, azim=-61)
    axis.set_box_aspect((2.25, 1.25, .9))
    axis.legend(handles=legend_handles(trials), loc="upper left", frameon=False)
    colorbar_axis = fig.add_axes([.88, .18, .022, .52])
    colorbar = fig.colorbar(cm.ScalarMappable(norm=norm, cmap=cmap), cax=colorbar_axis)
    colorbar.set_label(colorbar_label)
    fig.suptitle(f"3D view · {scene} map {map_index}", fontsize=18,
                 fontweight="bold", y=.965)
    fig.text(.45, .885, subtitle + "\nDisplay box compressed; coordinates remain physical metres.",
             ha="center", va="top", fontsize=10, color="#526171")
    written["3d_view"] = save_figure_formats(
        fig, output_base.with_name(f"{output_base.name}_3d_view"), formats, dpi)
    return written


def safe_name(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9_-]+", "_", value).strip("_") or "trajectory_group"


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("benchmark", type=Path, help="Directory containing trials.csv and trials/*/trajectory.csv")
    parser.add_argument("--output-dir", type=Path,
                        help="Default: <benchmark>/trajectory_visualization")
    parser.add_argument("--window", choices=("flight", "full"), default="flight",
                        help="flight trims stationary preflight and samples after first goal-radius entry")
    parser.add_argument("--trials", help="Optional trial IDs, e.g. 0,2,5-9")
    parser.add_argument("--color-by", choices=("clearance", "trial", "time"), default="clearance")
    parser.add_argument("--formats", nargs="+", choices=("png", "pdf", "svg"),
                        default=("png", "pdf", "svg"))
    parser.add_argument("--motion-threshold", type=float, help="Override effective_config value (m/s)")
    parser.add_argument("--arrival-radius", type=float, help="Override effective_config value (m)")
    parser.add_argument("--max-points", type=int, default=1200,
                        help="Maximum plotted samples per trial; metrics still use recorded values")
    parser.add_argument("--dpi", type=int, default=180)
    parser.add_argument("--overview-only", action="store_true",
                        help="Produce only the existing four-panel overview")
    args = parser.parse_args(argv)
    if args.dpi <= 0 or args.max_points < 2:
        parser.error("--dpi must be positive and --max-points must be at least 2")
    try:
        selected = parse_trials(args.trials)
    except ValueError as error:
        parser.error(str(error))
    root = args.benchmark.expanduser().resolve()
    output = (args.output_dir.expanduser().resolve() if args.output_dir
              else root / "trajectory_visualization")

    plt.rcParams.update({
        "font.family": "serif", "font.serif": ["Times New Roman", "Liberation Serif", "DejaVu Serif"],
        "font.size": 10.5, "axes.titlesize": 13, "axes.titleweight": "bold",
        "axes.labelsize": 11, "text.color": "#243645", "axes.labelcolor": "#243645",
        "axes.edgecolor": "#AEB9C2", "xtick.color": "#64717D", "ytick.color": "#64717D",
        "axes.spines.top": False, "axes.spines.right": False,
        "svg.fonttype": "none", "pdf.fonttype": 42, "savefig.facecolor": "white",
    })
    groups, report = load_benchmark(root, selected_trials=selected, window=args.window,
                                    motion_threshold=args.motion_threshold,
                                    arrival_radius=args.arrival_radius)
    output.mkdir(parents=True, exist_ok=True)
    report["color_by"] = args.color_by
    report["figures"] = []
    for group, trials in sorted(groups.items()):
        scene, map_index, start, goal = group
        stem = output / safe_name(f"{scene}_map{map_index}_all_trajectories")
        paths = plot_group(group, trials, stem, color_by=args.color_by, formats=list(args.formats),
                           dpi=args.dpi, max_points=args.max_points,
                           collision_radius=report["collision_radius_m"], window=args.window)
        standalone = {}
        if not args.overview_only:
            base = output / safe_name(f"{scene}_map{map_index}_all_trajectories")
            standalone = plot_standalone_views(
                group, trials, base, color_by=args.color_by, formats=list(args.formats),
                dpi=args.dpi, max_points=args.max_points,
                collision_radius=report["collision_radius_m"], window=args.window)
        report["figures"].append({"scene": scene, "map_index": map_index,
                                  "start": start, "goal": goal, "trials": len(trials),
                                  "files": paths, "standalone_views": standalone})
        view_note = " + XY/XZ/YZ/3D standalone views" if standalone else ""
        print(f"{scene}/map{map_index}: plotted {len(trials)} trials -> {stem.name}{view_note}")
    report_path = output / "report.json"
    with tempfile.NamedTemporaryFile(dir=output, prefix="report.", suffix=".json", mode="w",
                                     encoding="utf-8", delete=False) as stream:
        temporary = Path(stream.name)
        json.dump(report, stream, ensure_ascii=False, indent=2, allow_nan=False)
    temporary.replace(report_path)
    print(f"Included {len(report['included'])}/{report['recorded_trials']} trials; "
          f"skipped {len(report['skipped'])}. Report: {report_path}")
    if not groups:
        parser.exit(1, "No plottable trajectory groups; inspect report.json for skip reasons.\n")


if __name__ == "__main__":
    main()
