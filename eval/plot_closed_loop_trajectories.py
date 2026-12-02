#!/usr/bin/env python3
"""Plot recorded benchmark flights, without ROS, Torch, or model loading.

Example (run from the repository root):
  python eval/plot_closed_loop_trajectories.py \
    --run AERO-Flow outputs/AeroFlow_13/best_forest_50_1 \
    --output-dir outputs/AeroFlow_13/best_forest_50_1/trajectory_plots

Repeat --run LABEL DIRECTORY to overlay algorithms. Each scene/map/start/goal
gets its own PNG and PDF. report.json lists every included/skipped trial.
"""

import argparse
import csv
import json
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def coordinates(row, prefix):
    result = tuple(float(row[f"{prefix}_{axis}"]) for axis in "xyz")
    if not np.isfinite(result).all():
        raise ValueError(f"non-finite {prefix} coordinates")
    return result


def trajectory_path(root, row):
    # Prefer the selected directory over stale absolute paths in copied runs.
    local = root / "trials" / (
        f"{row['scene']}_map{row['map_index']}_trial{int(row['trial_id']):02d}"
    ) / "trajectory.csv"
    if local.is_file():
        return local
    raw = row.get("trajectory_csv", "")
    if raw:
        path = Path(raw).expanduser()
        for candidate in ([path] if path.is_absolute() else [root / path, path]):
            if candidate.is_file():
                return candidate
    raise FileNotFoundError("trajectory.csv missing")


def load_window(path, goal, motion_threshold, arrival_radius, window="flight"):
    rows = read_csv(path)
    columns = ("t", "px", "py", "pz", "vx", "vy", "vz")
    samples = np.asarray([[float(row[k]) for k in columns] for row in rows], dtype=float)
    if len(samples) < 2:
        raise ValueError("fewer than two samples")
    if not np.isfinite(samples).all():
        raise ValueError("non-finite odometry; skipped without connecting across gaps")
    if np.any(np.diff(samples[:, 0]) < 0):
        raise ValueError("odometry timestamps run backwards")
    positions = samples[:, 1:4]
    begin, end = 0, len(samples) - 1
    reached = False
    if window == "flight":
        moving = np.flatnonzero(np.linalg.norm(samples[:, 4:7], axis=1) > motion_threshold)
        if not len(moving):
            raise ValueError("no motion above threshold")
        begin = int(moving[0])
        arrivals = np.flatnonzero(np.linalg.norm(positions - goal, axis=1) <= arrival_radius)
        arrivals = arrivals[arrivals >= begin]
        reached = bool(len(arrivals))
        if reached:
            end = int(arrivals[0])
    if end <= begin:
        raise ValueError("flight window has fewer than two samples")
    # Preserve recording order, including reversals along X. No interpolation.
    return positions[begin:end + 1], {
        "raw_samples": len(samples), "plotted_samples": end - begin + 1,
        "start_index": begin, "end_index": end,
        "window_seconds": float(samples[end, 0] - samples[begin, 0]),
        "arrival_found_in_window": reached if window == "flight" else None,
    }


def collect_run(label, directory, *, scene=None, map_index=None, window="flight",
                only_success=False, motion_threshold=None, arrival_radius=None):
    root = Path(directory).expanduser().resolve()
    rows = read_csv(root / "trials.csv")
    config_path = root / "effective_config.json"
    config = json.loads(config_path.read_text()) if config_path.is_file() else {}
    flight = config.get("flight", {})
    threshold = motion_threshold if motion_threshold is not None else float(
        flight.get("motion_speed_threshold_mps", .005))
    radius = arrival_radius if arrival_radius is not None else float(flight.get("arrival_radius_m", 5.))
    if not np.isfinite([threshold, radius]).all() or threshold < 0 or radius <= 0:
        raise ValueError("motion threshold must be >= 0 and arrival radius > 0")
    report = {"label": label, "directory": str(root), "recorded_trials": len(rows),
              "motion_threshold_mps": threshold, "arrival_radius_m": radius,
              "included": [], "skipped": []}
    trajectories = []
    seen = set()
    for row in rows:
        key = (row["scene"], int(row["map_index"]), int(row["trial_id"]))
        if key in seen:
            raise ValueError(f"duplicate trial in {root}: {key}")
        seen.add(key)
        item = {"scene": key[0], "map_index": key[1], "trial_id": key[2],
                "status": row.get("status", "unknown")}
        success = row.get("success", "").lower() in ("1", "true")
        if (scene is not None and key[0] != scene) or (map_index is not None and key[1] != map_index):
            report["skipped"].append({**item, "reason": "scene/map filter"})
            continue
        if only_success and not success:
            report["skipped"].append({**item, "reason": "success-only filter"})
            continue
        try:
            if row.get("metrics_valid", "").lower() in ("0", "false"):
                raise ValueError("benchmark marked metrics invalid")
            start, goal = coordinates(row, "start"), coordinates(row, "goal")
            path = trajectory_path(root, row)
            points, info = load_window(path, np.asarray(goal), threshold, radius, window)
        except (OSError, ValueError, KeyError) as error:
            report["skipped"].append({**item, "reason": str(error)})
            continue
        report["included"].append({**item, "trajectory_csv": str(path), **info})
        trajectories.append({"group": (key[0], key[1], start, goal), "label": label,
                             "points": points, "success": success})
    return trajectories, report


def plot_group(group, trajectories, labels, output, *, window, mark_failures, dpi):
    scene, map_index, start, goal = group
    palette = ["#2468b4", "#ed995e", "#399764", "#ad6ab6", "#cf5959", "#8a775d"]
    colors = {label: palette[i % len(palette)] for i, label in enumerate(labels)}
    fig, axes = plt.subplots(1, 2, figsize=(14.5, 5.6), constrained_layout=True)
    handles = []
    for label in labels:
        flights = [t for t in trajectories if t["label"] == label]
        if not flights:
            continue
        for trial in flights:
            p = trial["points"]
            style = "--" if mark_failures and not trial["success"] else "-"
            for ax, vertical in zip(axes, (1, 2)):
                ax.plot(p[:, 0], p[:, vertical], color=colors[label], alpha=.38,
                        linewidth=1.05, linestyle=style)
        handles.append(Line2D([], [], color=colors[label], linewidth=1.8,
                              label=f"{label} (n={len(flights)})"))
    if mark_failures and any(not t["success"] for t in trajectories):
        handles.append(Line2D([], [], color="#555555", linestyle="--", label="Unsuccessful trial"))
    axes[0].set(title="Top view: all plotted flights", xlabel="X (m)", ylabel="Y (m)")
    axes[1].set(title="Altitude along the route", xlabel="X (m)", ylabel="Altitude Z (m)")
    for ax in axes:
        ax.grid(alpha=.24)
        ax.tick_params(labelsize=11)
        ax.xaxis.label.set_size(13)
        ax.yaxis.label.set_size(13)
        ax.title.set_size(15)
    axes[0].legend(handles=handles, loc="best", fontsize=10)
    window_text = "flight window only" if window == "flight" else "full odometry record"
    fig.suptitle(f"{scene.capitalize()} map {map_index} | {window_text}\n"
                 f"Start {start} → Goal {goal}", fontsize=15)
    try:
        fig.savefig(output, dpi=dpi)
        fig.savefig(output.with_suffix(".pdf"))
    finally:
        plt.close(fig)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", nargs=2, action="append", required=True, metavar=("LABEL", "DIRECTORY"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/trajectory_plots"))
    parser.add_argument("--scene", help="Optional scene name, e.g. forest")
    parser.add_argument("--map-index", type=int)
    parser.add_argument("--window", choices=("flight", "full"), default="flight")
    parser.add_argument("--only-success", action="store_true", help="Default includes failed flights with valid recordings")
    parser.add_argument("--mark-failures", action="store_true", help="Draw unsuccessful trials with dashed lines")
    parser.add_argument("--motion-threshold", type=float, help="Override each run's recorded motion threshold (m/s)")
    parser.add_argument("--arrival-radius", type=float, help="Override each run's recorded arrival radius (m)")
    parser.add_argument("--dpi", type=int, default=180)
    args = parser.parse_args(argv)
    labels = [label for label, _ in args.run]
    if len(set(labels)) != len(labels):
        parser.error("each --run must have a unique label")
    if args.dpi <= 0:
        parser.error("--dpi must be positive")
    groups, reports = {}, []
    for label, directory in args.run:
        trials, report = collect_run(label, directory, scene=args.scene, map_index=args.map_index,
                                     window=args.window, only_success=args.only_success,
                                     motion_threshold=args.motion_threshold, arrival_radius=args.arrival_radius)
        reports.append(report)
        for trial in trials:
            groups.setdefault(trial["group"], []).append(trial)
        print(f"{label}: plotted {len(trials)}/{report['recorded_trials']}; "
              f"skipped {len(report['skipped'])}")
        for item in report["skipped"]:
            print(f"  {item['scene']}/map{item['map_index']}/trial{item['trial_id']}: {item['reason']}")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    outputs, names = [], {}
    for group, trials in sorted(groups.items()):
        base = re.sub(r"[^\w-]+", "_", f"{group[0]}_map{group[1]}")
        names[base] = names.get(base, 0) + 1
        suffix = "" if names[base] == 1 else f"_route{names[base]}"
        path = args.output_dir / f"{base}{suffix}_trajectories.png"
        plot_group(group, trials, labels, path, window=args.window,
                   mark_failures=args.mark_failures, dpi=args.dpi)
        outputs.append({"scene": group[0], "map_index": group[1], "start": group[2], "goal": group[3],
                        "png": str(path.resolve()), "pdf": str(path.with_suffix('.pdf').resolve())})
        print(f"Saved {path}")
    report_path = args.output_dir / "report.json"
    report_path.write_text(json.dumps({"window": args.window, "runs": reports, "figures": outputs},
                                      indent=2, ensure_ascii=False), encoding="utf-8")
    if not groups:
        parser.exit(1, f"No plottable trajectories; see {report_path}\n")


if __name__ == "__main__":
    main()
