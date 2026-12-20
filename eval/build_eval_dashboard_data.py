#!/usr/bin/env python3
"""Aggregate closed-loop benchmark metrics (completed & live-running) for the web dashboard."""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import time
from pathlib import Path
from typing import Any

import numpy as np

AERO_ROOT = Path("/home/zp/AERO/AERO_FLOW/AeroMeanFlowODE1")
COMP_ROOT = AERO_ROOT / "data_process/comparison"
YOPO_ROOT = Path("/home/zp/AERO/AERO_FLOW/YOPO")
SEQ_PROGRESS = Path("/home/zp/AERO/AERO_FLOW/YOPO_Sequence_Dataset/runs/aero_6mps_v1/progress.json")
OUT_DIR = Path("/home/zp/AERO/AERO_FLOW/YOPO_Sequence_Dataset/reports/visualizations/eval_dashboard")

# Ordered list of curated runs to always surface (plus auto-discovery of any new outputs/AeroDualFlow_*)
CURATED_RUNS = [
    ("YOPO (YopoDROMoE_98 基准)", "yopo", COMP_ROOT / "YOPO"),
    ("ViTFly (ViTLSTM 对比基线)", "baseline", COMP_ROOT / "vitfly"),
    ("NavRL (CBF 0.75m 对比基线)", "baseline", COMP_ROOT / "NavRL"),
    ("IPD-MPC (Static 180s 对比基线)", "baseline", COMP_ROOT / "IPD-MPC"),
    ("YOPO_1 (epoch50 基准)", "yopo", YOPO_ROOT / "outputs/ood_3scenes_50"),
    ("AeroDualFlow_2 best (α=1.0, βz=0.35)", "ablation", AERO_ROOT / "outputs/AeroDualFlow_2_ablation_cs10_bz035"),
    ("AeroDualFlow_2 best (α=0.0, βz=0.25)", "ablation", AERO_ROOT / "outputs/AeroDualFlow_2_ablation_bz025"),
    ("AeroDualFlow_2 best (原选优 α=0, βz=0)", "aerodualflow", AERO_ROOT / "outputs/AeroDualFlow_2_inclines_clean_best"),
    ("AeroDualFlow_2 ep140 (新版 inclines)", "aerodualflow", AERO_ROOT / "outputs/AeroDualFlow_2_inclines_clean_ep140"),
    ("AeroDualFlow_2 ep140 (3场景 150轮, 旧inclines)", "aerodualflow", AERO_ROOT / "outputs/AeroDualFlow_2"),
    ("AeroCSDE_100ep (旧基线 10轮校准)", "baseline", AERO_ROOT / "outputs/aero_dual_flow_ood/AeroCSDE_ode_decay03_100ep_calibrated_10"),
    ("AeroDualFlow_1 (3 m/s 历史数据 150轮)", "legacy", AERO_ROOT / "outputs/AeroDualFlow_1"),
]


def _safe_float(v: Any) -> float | None:
    if v is None or v == "":
        return None
    try:
        x = float(v)
        return x if math.isfinite(x) else None
    except (TypeError, ValueError):
        return None


def _norm_scene(name: str) -> str:
    s = str(name).strip()
    if s.endswith("_map0"):
        s = s[:-5]
    return s


def _mean_std(vals: list[float]) -> tuple[float | None, float | None]:
    if not vals:
        return None, None
    arr = np.asarray(vals, dtype=np.float64)
    mean = float(arr.mean())
    std = float(arr.std(ddof=1)) if len(arr) > 1 else 0.0
    return mean, std


def _read_z_stats(trial_dir: Path) -> tuple[float | None, float | None]:
    tpath = trial_dir / "trajectory.csv"
    if not tpath.is_file():
        return None, None
    try:
        zs: list[float] = []
        with tpath.open("r", encoding="utf-8") as fh:
            reader = csv.DictReader(fh)
            for row in reader:
                z = _safe_float(row.get("pz"))
                if z is not None:
                    zs.append(z)
        if not zs:
            return None, None
        return float(max(zs)), float(sum(zs) / len(zs))
    except Exception:
        return None, None


_Z_CACHE: dict[str, tuple[float, float | None, float | None]] = {}


def _cached_z_stats(trial_dir: Path) -> tuple[float | None, float | None]:
    tpath = trial_dir / "trajectory.csv"
    key = str(tpath)
    try:
        mtime = tpath.stat().st_mtime
    except OSError:
        return None, None
    hit = _Z_CACHE.get(key)
    if hit is not None and hit[0] == mtime:
        return hit[1], hit[2]
    zmax, zmean = _read_z_stats(trial_dir)
    _Z_CACHE[key] = (mtime, zmax, zmean)
    return zmax, zmean


def parse_run(label: str, group: str, run_dir: Path) -> dict[str, Any] | None:
    if not run_dir.is_dir():
        return None
    trials_csv = run_dir / "trials.csv"
    plan_csv = run_dir / "trial_plan.csv"
    eff_cfg_path = run_dir / "effective_config.json"

    eff_cfg: dict[str, Any] = {}
    if eff_cfg_path.is_file():
        try:
            eff_cfg = json.loads(eff_cfg_path.read_text(encoding="utf-8"))
        except Exception:
            eff_cfg = {}

    planned_by_scene: dict[str, int] = {}
    if plan_csv.is_file():
        try:
            with plan_csv.open("r", encoding="utf-8") as fh:
                for row in csv.DictReader(fh):
                    sc = _norm_scene(row.get("scene", ""))
                    if sc:
                        planned_by_scene[sc] = planned_by_scene.get(sc, 0) + 1
        except Exception:
            pass

    rows_by_scene: dict[str, list[dict[str, Any]]] = {}
    latest_mtime = 0.0
    if trials_csv.is_file():
        try:
            latest_mtime = max(latest_mtime, trials_csv.stat().st_mtime)
            with trials_csv.open("r", encoding="utf-8") as fh:
                for row in csv.DictReader(fh):
                    sc = _norm_scene(row.get("scene", ""))
                    if sc:
                        rows_by_scene.setdefault(sc, []).append(row)
        except Exception:
            pass

    # Detect live status: planned > done and directory updated in last 180s
    trials_root = run_dir / "trials"
    if trials_root.is_dir():
        try:
            latest_mtime = max(latest_mtime, trials_root.stat().st_mtime)
        except OSError:
            pass

    all_scenes = sorted(set(planned_by_scene.keys()) | set(rows_by_scene.keys()))
    if not all_scenes:
        return None

    planner_cfg = eff_cfg.get("planner", {}) if isinstance(eff_cfg, dict) else {}
    alpha = _safe_float(planner_cfg.get("safety_cost_weight")) or 0.0
    beta_z = _safe_float(planner_cfg.get("vertical_penalty_weight")) or 0.0
    ckpt = str(eff_cfg.get("checkpoint", ""))
    ckpt_short = "/".join(Path(ckpt).parts[-2:]) if ckpt else ""

    scene_stats: dict[str, Any] = {}
    total_done = 0
    total_planned = 0

    for sc in all_scenes:
        rows = rows_by_scene.get(sc, [])
        planned = planned_by_scene.get(sc, len(rows))
        total_done += len(rows)
        total_planned += planned

        succ = 0
        reached = 0
        pre = 0
        col = 0
        ois: list[float] = []
        ajs: list[float] = []
        tls: list[float] = []
        tss: list[float] = []
        ass: list[float] = []
        pts: list[float] = []
        zmaxs: list[float] = []
        zmeans: list[float] = []
        trial_items: list[dict[str, Any]] = []

        for idx, r in enumerate(rows):
            status = str(r.get("status", "")).strip()
            if status == "success":
                succ += 1
            elif status == "preflight_unstable":
                pre += 1
            elif status == "collision":
                col += 1
            rg = str(r.get("reached_goal", "")).strip().lower() in ("1", "true", "yes")
            if rg:
                reached += 1

            oi = _safe_float(r.get("oi_m"))
            aj = _safe_float(r.get("average_jerk_mps3"))
            tl = _safe_float(r.get("trajectory_length_m"))
            ts = _safe_float(r.get("trajectory_time_s"))
            aspd = _safe_float(r.get("average_speed_mps"))
            pt = _safe_float(r.get("planner_inference_ms_mean"))

            tdir_raw = r.get("trial_dir") or ""
            if not tdir_raw and r.get("bag_dir"):
                tdir_raw = str(Path(str(r["bag_dir"])).parent)
            tdir = Path(tdir_raw) if tdir_raw else (run_dir / "trials" / f"{sc}_map0_trial{idx:02d}")
            zmax, zmean = _cached_z_stats(tdir) if status != "preflight_unstable" else (None, None)

            if status != "preflight_unstable":
                if oi is not None:
                    ois.append(oi)
                if aj is not None:
                    ajs.append(aj)
                if tl is not None:
                    tls.append(tl)
                if rg and ts is not None:
                    tss.append(ts)
                if aspd is not None:
                    ass.append(aspd)
                if pt is not None:
                    pts.append(pt)
                if zmax is not None:
                    zmaxs.append(zmax)
                if zmean is not None:
                    zmeans.append(zmean)

            trial_items.append({
                "idx": idx,
                "status": status,
                "oi": round(oi, 3) if oi is not None else None,
                "tl": round(tl, 1) if tl is not None else None,
                "ts": round(ts, 2) if ts is not None else None,
                "aj": round(aj, 2) if aj is not None else None,
                "pt": round(pt, 2) if pt is not None else None,
                "zmax": round(zmax, 2) if zmax is not None else None,
            })

        n = len(rows)
        valid_n = max(0, n - pre)
        oi_m, oi_s = _mean_std(ois)
        aj_m, aj_s = _mean_std(ajs)
        tl_m, tl_s = _mean_std(tls)
        ts_m, ts_s = _mean_std(tss)
        as_m, as_s = _mean_std(ass)
        pt_m, pt_s = _mean_std(pts)
        zm_m, zm_s = _mean_std(zmaxs)
        za_m, _ = _mean_std(zmeans)

        scene_stats[sc] = {
            "done": n,
            "planned": planned,
            "success": succ,
            "collision": col,
            "preflight_unstable": pre,
            "valid_trials": valid_n,
            "sr_raw": (succ / n) if n else None,
            "sr_valid": (succ / valid_n) if valid_n else None,
            "arrival_valid": (reached / valid_n) if valid_n else None,
            "oi_mean": oi_m, "oi_std": oi_s,
            "aj_mean": aj_m, "aj_std": aj_s,
            "tl_mean": tl_m, "tl_std": tl_s,
            "ts_mean": ts_m, "ts_std": ts_s,
            "as_mean": as_m, "as_std": as_s,
            "pt_mean": pt_m, "pt_std": pt_s,
            "zmax_mean": zm_m, "zmax_std": zm_s,
            "zmean_mean": za_m,
            "trials": trial_items,
        }

    is_live = (total_done < total_planned) and (time.time() - latest_mtime < 300.0)
    return {
        "id": run_dir.name,
        "label": label,
        "group": group,
        "path": str(run_dir),
        "checkpoint": ckpt_short,
        "alpha": alpha,
        "beta_z": beta_z,
        "is_live": is_live,
        "total_done": total_done,
        "total_planned": total_planned,
        "updated_at": latest_mtime,
        "scenes": scene_stats,
    }


def collect_all() -> dict[str, Any]:
    runs: list[dict[str, Any]] = []
    seen_paths: set[str] = set()

    for label, group, path in CURATED_RUNS:
        res = parse_run(label, group, path)
        if res is not None:
            runs.append(res)
            seen_paths.add(str(path.resolve()))

    # Auto-discover any additional AeroDualFlow_* output folders
    out_root = AERO_ROOT / "outputs"
    if out_root.is_dir():
        for child in sorted(out_root.iterdir()):
            if not child.is_dir() or not child.name.startswith("AeroDualFlow_"):
                continue
            rpath = str(child.resolve())
            if rpath in seen_paths:
                continue
            res = parse_run(child.name, "aerodualflow", child)
            if res is not None:
                runs.append(res)
                seen_paths.add(rpath)

    seq_info = None
    if SEQ_PROGRESS.is_file():
        try:
            seq_info = json.loads(SEQ_PROGRESS.read_text(encoding="utf-8"))
        except Exception:
            seq_info = None

    return {
        "generated_at": time.time(),
        "generated_at_str": time.strftime("%Y-%m-%d %H:%M:%S"),
        "collision_radius_m": 0.50,
        "runs": runs,
        "collector_6mps": {
            "accepted": seq_info.get("accepted_total") if isinstance(seq_info, dict) else None,
            "target": seq_info.get("target_total") if isinstance(seq_info, dict) else None,
            "accept_rate": seq_info.get("accept_rate") if isinstance(seq_info, dict) else None,
        } if seq_info else None,
    }


def write_snapshot(out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = collect_all()
    tmp = out_path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, out_path)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=OUT_DIR / "data.json")
    ap.add_argument("--watch", type=float, default=0.0, help="If >0, refresh every N seconds")
    args = ap.parse_args()
    if args.watch > 0:
        while True:
            try:
                write_snapshot(args.out)
            except Exception as exc:
                print(f"[warn] refresh failed: {exc}", flush=True)
            time.sleep(args.watch)
    else:
        write_snapshot(args.out)
        print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
