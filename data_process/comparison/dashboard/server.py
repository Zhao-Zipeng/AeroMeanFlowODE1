#!/usr/bin/env python3
"""Live local web dashboard for all running and completed AERO/OOD evaluations.

Zero third-party dependencies (Python 3 stdlib only). Serves on 0.0.0.0:8788.
Auto-discovers:
  - Currently running benchmark & data-collection processes (PID, ROS_DOMAIN_ID, output-dir)
  - All comparison baselines under data_process/comparison/{vitfly,NavRL,IPD-MPC,YOPO}
  - All recent evaluation runs under AeroMeanFlowODE1/outputs/
"""
from __future__ import annotations

import argparse
import csv
import http.server
import json
import math
import os
import re
import socketserver
import subprocess
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

COMP_DIR = Path("/home/zp/AERO/AERO_FLOW/AeroMeanFlowODE1/data_process/comparison")
AERO_OUTPUTS_DIR = Path("/home/zp/AERO/AERO_FLOW/AeroMeanFlowODE1/outputs")

BASELINE_SLOTS = [
    ("vitfly", "ViTFly (ViTLSTM)", COMP_DIR / "vitfly"),
    ("NavRL", "NavRL (CBF 0.75m)", COMP_DIR / "NavRL"),
    ("IPD-MPC", "IPD-MPC (Static 1.5m/s)", COMP_DIR / "IPD-MPC"),
    ("YOPO", "YOPO (YopoDROMoE_98)", COMP_DIR / "YOPO"),
]


def _safe_float(val: Any) -> float | None:
    if val is None or val == "":
        return None
    try:
        x = float(val)
        return x if math.isfinite(x) else None
    except (TypeError, ValueError):
        return None


def _safe_int(val: Any) -> int | None:
    x = _safe_float(val)
    return int(round(x)) if x is not None else None


def _mean_std(vals: list[float]) -> tuple[float | None, float | None]:
    n = len(vals)
    if n == 0:
        return None, None
    mean = sum(vals) / n
    if n == 1:
        return mean, 0.0
    var = sum((v - mean) ** 2 for v in vals) / (n - 1)
    return mean, math.sqrt(max(0.0, var))


def read_proc_env_ros(pid: int) -> dict[str, str]:
    info: dict[str, str] = {}
    try:
        raw = Path(f"/proc/{pid}/environ").read_bytes()
        for item in raw.split(b"\x00"):
            if b"=" in item:
                k, v = item.split(b"=", 1)
                ks = k.decode("utf-8", "ignore")
                if ks in ("ROS_DOMAIN_ID", "ROS_LOCALHOST_ONLY", "RMW_IMPLEMENTATION"):
                    info[ks] = v.decode("utf-8", "ignore")
    except Exception:
        pass
    return info


def get_system_stats() -> dict[str, Any]:
    stats: dict[str, Any] = {"timestamp": time.strftime("%Y-%m-%d %H:%M:%S")}
    try:
        load1, load5, load15 = os.getloadavg()
        stats["cpu_cores"] = os.cpu_count() or 1
        stats["load_avg"] = [round(load1, 2), round(load5, 2), round(load15, 2)]
    except Exception:
        pass
    try:
        meminfo = {}
        for line in Path("/proc/meminfo").read_text().splitlines():
            parts = line.split()
            if len(parts) >= 2:
                meminfo[parts[0].rstrip(":")] = int(parts[1])
        total_gb = meminfo.get("MemTotal", 0) / (1024 * 1024)
        avail_gb = meminfo.get("MemAvailable", 0) / (1024 * 1024)
        stats["ram_total_gb"] = round(total_gb, 1)
        stats["ram_used_gb"] = round(total_gb - avail_gb, 1)
        stats["ram_avail_gb"] = round(avail_gb, 1)
    except Exception:
        pass
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=name,utilization.gpu,memory.used,memory.total,temperature.gpu,power.draw",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            timeout=2,
        ).strip()
        if out:
            p = [x.strip() for x in out.splitlines()[0].split(",")]
            stats["gpu"] = {
                "name": p[0],
                "util_pct": _safe_float(p[1]),
                "mem_used_mib": _safe_float(p[2]),
                "mem_total_mib": _safe_float(p[3]),
                "temp_c": _safe_float(p[4]),
                "power_w": _safe_float(p[5]),
            }
    except Exception:
        pass
    return stats


def _extract_arg(cmdline: str, flag: str) -> str | None:
    m = re.search(rf"{re.escape(flag)}\s+([^\s]+)", cmdline)
    return m.group(1) if m else None


def _resolve_output_dir(cmdline: str) -> str | None:
    out = _extract_arg(cmdline, "--output-dir")
    if not out:
        return None
    p = Path(out)
    if p.is_absolute():
        return str(p.resolve())
    if "vitfly" in cmdline:
        return str((Path("/home/zp/vitfly") / p).resolve())
    if "navrl" in cmdline.lower():
        return str((Path("/home/zp/NavRL") / p).resolve())
    if "Intent-MPC" in cmdline:
        return str((Path("/home/zp/Intent-MPC") / p).resolve())
    if "yopo_aero_benchmark" in cmdline:
        return str((Path("/home/zp/AERO/AERO_FLOW/AERO") / p).resolve())
    if "yopo_controller_benchmark" in cmdline:
        return str((Path("/home/zp/AERO/AERO_FLOW/YOPO") / p).resolve())
    if "aero_flow_controller_benchmark" in cmdline:
        return str((Path("/home/zp/AERO/AERO_FLOW/AeroMeanFlowODE1") / p).resolve())
    return out


def discover_running_processes() -> list[dict[str, Any]]:
    procs: list[dict[str, Any]] = []
    try:
        out = subprocess.check_output(
            ["ps", "-eo", "pid,etime,%cpu,%mem,args", "--no-headers"],
            text=True,
            timeout=2,
        )
    except Exception:
        return procs

    patterns = (
        ("eval", "vitfly_controller_benchmark.py", "ViTFly"),
        ("eval", "navrl_controller_benchmark", "NavRL"),
        ("eval", "Intent-MPC/aero_bridge/benchmark.py", "IPD-MPC"),
        ("eval", "yopo_aero_benchmark.py", "YOPO (AERO)"),
        ("eval", "yopo_controller_benchmark.py", "YOPO"),
        ("eval", "aero_flow_controller_benchmark.py", "AeroDualFlow"),
        ("eval", "aero_moe_controller_benchmark.py", "AeroMoE"),
        ("collect", "collect_6mps.py", "Dataset Collection"),
    )
    for line in out.splitlines():
        line = line.strip()
        if not line:
            continue
        parts = line.split(None, 4)
        if len(parts) < 5:
            continue
        pid_s, etime, cpu, mem, cmd = parts
        if "dashboard/server.py" in cmd or "grep" in cmd:
            continue
        matched = None
        for kind, needle, label in patterns:
            if needle in cmd:
                matched = (kind, label)
                break
        if not matched:
            continue
        pid = int(pid_s)
        ros = read_proc_env_ros(pid)
        out_dir = _resolve_output_dir(cmd) if matched[0] == "eval" else None
        procs.append(
            {
                "pid": pid,
                "kind": matched[0],
                "label": matched[1],
                "etime": etime,
                "cpu_pct": _safe_float(cpu),
                "mem_pct": _safe_float(mem),
                "ros_domain_id": ros.get("ROS_DOMAIN_ID", "-"),
                "ros_localhost_only": ros.get("ROS_LOCALHOST_ONLY", "-"),
                "output_dir": out_dir,
                "checkpoint": _extract_arg(cmd, "--checkpoint"),
                "scene_filter": _extract_arg(cmd, "--scene"),
                "trials_per_scene": _safe_int(_extract_arg(cmd, "--trials-per-scene")),
                "cmd": cmd,
            }
        )
    return procs


def _read_planned_counts(run_dir: Path) -> tuple[int, dict[str, int]]:
    plan_csv = run_dir / "trial_plan.csv"
    per_scene: Counter[str] = Counter()
    if plan_csv.is_file():
        try:
            with plan_csv.open("r", newline="", encoding="utf-8", errors="ignore") as f:
                for row in csv.DictReader(f):
                    scene = (row.get("scene") or "").strip()
                    if scene:
                        per_scene[scene] += 1
            if per_scene:
                return sum(per_scene.values()), dict(per_scene)
        except Exception:
            pass
    return 0, {}


def _summarize_rows(rows: list[dict[str, str]]) -> dict[str, Any]:
    total = len(rows)
    statuses = Counter()
    success_cnt = 0
    reached_cnt = 0
    preflight_unstable = 0
    valid_cnt = 0

    speeds: list[float] = []
    times_all: list[float] = []
    times_success: list[float] = []
    lengths: list[float] = []
    ois: list[float] = []
    jerks: list[float] = []
    infer_ms: list[float] = []

    for r in rows:
        st = (r.get("status") or "unknown").strip()
        statuses[st] += 1
        if st == "preflight_unstable":
            preflight_unstable += 1
        succ = _safe_int(r.get("success")) == 1
        reach = _safe_int(r.get("reached_goal")) == 1
        if succ:
            success_cnt += 1
        if reach:
            reached_cnt += 1

        mv = _safe_int(r.get("metrics_valid"))
        is_valid = (mv == 1) if mv is not None else (st != "preflight_unstable")
        if is_valid:
            valid_cnt += 1
            for src, dst in (
                ("average_speed_mps", speeds),
                ("trajectory_time_s", times_all),
                ("trajectory_length_m", lengths),
                ("oi_m", ois),
                ("average_jerk_mps3", jerks),
                ("planner_inference_ms_mean", infer_ms),
            ):
                v = _safe_float(r.get(src))
                if v is not None:
                    dst.append(v)
            if reach:
                ts = _safe_float(r.get("time_to_success_s")) or _safe_float(r.get("trajectory_time_s"))
                if ts is not None:
                    times_success.append(ts)

    denom_excl = max(0, total - preflight_unstable)
    spd_m, spd_s = _mean_std(speeds)
    t_all_m, t_all_s = _mean_std(times_all)
    ts_m, ts_s = _mean_std(times_success)
    len_m, len_s = _mean_std(lengths)
    oi_m, oi_s = _mean_std(ois)
    jrk_m, jrk_s = _mean_std(jerks)
    inf_m, inf_s = _mean_std(infer_ms)

    return {
        "trials": total,
        "valid_trials": valid_cnt,
        "preflight_unstable": preflight_unstable,
        "success_count": success_cnt,
        "success_rate": (success_cnt / total) if total else None,
        "success_rate_excl_preflight": (success_cnt / denom_excl) if denom_excl else None,
        "reached_goal_count": reached_cnt,
        "reached_goal_rate": (reached_cnt / total) if total else None,
        "avg_speed_mps": spd_m,
        "avg_speed_std": spd_s,
        "flight_time_s": t_all_m,
        "flight_time_std": t_all_s,
        "time_to_success_s": ts_m,
        "time_to_success_std": ts_s,
        "traj_length_m": len_m,
        "traj_length_std": len_s,
        "oi_m": oi_m,
        "oi_std": oi_s,
        "avg_jerk": jrk_m,
        "avg_jerk_std": jrk_s,
        "infer_ms": inf_m,
        "infer_std": inf_s,
        "statuses": dict(statuses),
    }


def parse_eval_run(
    run_id: str,
    title: str,
    group: str,
    run_dir: Path,
    running_by_dir: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    resolved = str(run_dir.resolve()) if run_dir.exists() else str(run_dir)
    proc = running_by_dir.get(resolved)
    planned_total, planned_by_scene = _read_planned_counts(run_dir)

    rows: list[dict[str, str]] = []
    trials_csv = run_dir / "trials.csv"
    mtime = 0.0
    if trials_csv.is_file():
        mtime = trials_csv.stat().st_mtime
        try:
            with trials_csv.open("r", newline="", encoding="utf-8", errors="ignore") as f:
                rows = list(csv.DictReader(f))
        except Exception:
            rows = []
    elif run_dir.exists():
        mtime = run_dir.stat().st_mtime

    by_scene_rows: dict[str, list[dict[str, str]]] = defaultdict(list)
    for r in rows:
        sc = (r.get("scene") or "unknown").strip()
        by_scene_rows[sc].append(r)

    scenes_out: dict[str, Any] = {}
    all_scene_names = list(dict.fromkeys(list(planned_by_scene.keys()) + list(by_scene_rows.keys())))
    for sc in all_scene_names:
        s = _summarize_rows(by_scene_rows.get(sc, []))
        s["planned"] = planned_by_scene.get(sc, s["trials"])
        scenes_out[sc] = s

    overall = _summarize_rows(rows)
    done = len(rows)
    if planned_total == 0:
        planned_total = done

    has_summary = (run_dir / "summary.json").is_file() or (run_dir / "summary_by_scene.csv").is_file()
    if proc:
        state = "running"
    elif planned_total > 0 and done >= planned_total:
        state = "done"
    elif has_summary and done > 0:
        state = "done"
    elif done > 0:
        state = "partial"
    else:
        state = "empty"

    recent_trials = []
    for r in rows[-12:][::-1]:
        recent_trials.append(
            {
                "scene": r.get("scene", ""),
                "trial_id": _safe_int(r.get("trial_id")),
                "status": r.get("status", ""),
                "success": _safe_int(r.get("success")),
                "reached_goal": _safe_int(r.get("reached_goal")),
                "speed": _safe_float(r.get("average_speed_mps")),
                "time_s": _safe_float(r.get("trajectory_time_s")),
                "length_m": _safe_float(r.get("trajectory_length_m")),
                "oi_m": _safe_float(r.get("oi_m")),
                "infer_ms": _safe_float(r.get("planner_inference_ms_mean")),
            }
        )

    return {
        "id": run_id,
        "title": title,
        "group": group,
        "path": str(run_dir),
        "resolved_path": resolved,
        "state": state,
        "done": done,
        "planned": planned_total,
        "mtime": mtime,
        "updated_at": time.strftime("%m-%d %H:%M:%S", time.localtime(mtime)) if mtime else "-",
        "proc": proc,
        "overall": overall,
        "scenes": scenes_out,
        "recent_trials": recent_trials,
    }


def collect_snapshot() -> dict[str, Any]:
    procs = discover_running_processes()
    running_by_dir: dict[str, dict[str, Any]] = {}
    for p in procs:
        if p.get("output_dir"):
            running_by_dir[p["output_dir"]] = p

    runs: list[dict[str, Any]] = []
    seen_resolved: set[str] = set()

    # 1. The 4 main comparison baselines
    for slot_id, title, path in BASELINE_SLOTS:
        if path.exists():
            res = str(path.resolve())
            seen_resolved.add(res)
            runs.append(parse_eval_run(slot_id, title, "comparison", path, running_by_dir))

    # 2. Any running eval processes whose output_dir isn't already listed
    for p in procs:
        od = p.get("output_dir")
        if od and od not in seen_resolved:
            seen_resolved.add(od)
            p_path = Path(od)
            runs.append(
                parse_eval_run(
                    f"live_{p['pid']}",
                    p_path.name,
                    "aero_eval",
                    p_path,
                    running_by_dir,
                )
            )

    # 3. Recent evaluation runs in AeroMeanFlowODE1/outputs (depth 1 and 2)
    candidates: list[Path] = []
    if AERO_OUTPUTS_DIR.is_dir():
        for child in AERO_OUTPUTS_DIR.iterdir():
            if not child.is_dir():
                continue
            if (child / "trials.csv").is_file() or (child / "trial_plan.csv").is_file():
                candidates.append(child)
            else:
                for sub in child.iterdir():
                    if sub.is_dir() and (
                        (sub / "trials.csv").is_file() or (sub / "trial_plan.csv").is_file()
                    ):
                        candidates.append(sub)

    candidates.sort(key=lambda d: d.stat().st_mtime, reverse=True)
    for c in candidates[:20]:
        res = str(c.resolve())
        if res in seen_resolved:
            continue
        seen_resolved.add(res)
        rel = str(c.relative_to(AERO_OUTPUTS_DIR))
        runs.append(parse_eval_run(f"aero_{rel}", rel, "aero_eval", c, running_by_dir))

    return {
        "system": get_system_stats(),
        "processes": procs,
        "runs": runs,
    }


HTML_PAGE = r"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>AERO 对比实验 & 后台评测实时看板</title>
<style>
  :root {
    --bg: #0b0f17;
    --panel: #131a26;
    --panel2: #1a2333;
    --border: #263248;
    --text: #e6edf7;
    --muted: #8fa1bc;
    --accent: #4f9cff;
    --green: #2dd4bf;
    --yellow: #fbbf24;
    --red: #f87171;
    --purple: #a78bfa;
  }
  * { box-sizing: border-box; }
  body {
    margin: 0;
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, "PingFang SC", "Microsoft YaHei", sans-serif;
    background: var(--bg);
    color: var(--text);
    line-height: 1.45;
  }
  header {
    position: sticky; top: 0; z-index: 20;
    background: rgba(11,15,23,0.92);
    backdrop-filter: blur(8px);
    border-bottom: 1px solid var(--border);
    padding: 12px 22px;
    display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between; gap: 12px;
  }
  header h1 { margin: 0; font-size: 18px; font-weight: 600; display: flex; align-items: center; gap: 10px; }
  .dot-live {
    width: 9px; height: 9px; border-radius: 50%; background: var(--green);
    box-shadow: 0 0 10px var(--green); display: inline-block;
    animation: pulse 1.8s infinite;
  }
  @keyframes pulse { 0%,100% { opacity: 1; } 50% { opacity: 0.35; } }
  .toolbar { display: flex; align-items: center; gap: 10px; font-size: 13px; color: var(--muted); }
  button {
    background: var(--panel2); color: var(--text); border: 1px solid var(--border);
    padding: 6px 12px; border-radius: 7px; cursor: pointer; font-size: 13px;
  }
  button:hover { border-color: var(--accent); color: #fff; }
  button.active { background: var(--accent); border-color: var(--accent); color: #06101f; font-weight: 600; }

  main { max-width: 1520px; margin: 0 auto; padding: 18px 22px 48px; display: flex; flex-direction: column; gap: 18px; }
  .grid-4 { display: grid; grid-template-columns: repeat(auto-fit, minmax(220px, 1fr)); gap: 12px; }
  .card {
    background: var(--panel); border: 1px solid var(--border); border-radius: 12px; padding: 14px 16px;
  }
  .card h2 {
    margin: 0 0 12px; font-size: 15px; font-weight: 600;
    display: flex; align-items: center; justify-content: space-between; gap: 10px;
  }
  .stat-label { font-size: 12px; color: var(--muted); }
  .stat-val { font-size: 22px; font-weight: 700; margin-top: 4px; }
  .stat-sub { font-size: 12px; color: var(--muted); margin-top: 2px; }

  .tabs { display: flex; flex-wrap: wrap; gap: 8px; }
  .badge {
    display: inline-flex; align-items: center; gap: 5px;
    padding: 2px 8px; border-radius: 999px; font-size: 11px; font-weight: 600;
  }
  .b-run { background: rgba(79,156,255,0.16); color: var(--accent); border: 1px solid rgba(79,156,255,0.4); }
  .b-done { background: rgba(45,212,191,0.15); color: var(--green); border: 1px solid rgba(45,212,191,0.38); }
  .b-part { background: rgba(251,191,36,0.15); color: var(--yellow); border: 1px solid rgba(251,191,36,0.38); }
  .b-coll { background: rgba(167,139,250,0.15); color: var(--purple); border: 1px solid rgba(167,139,250,0.38); }
  .b-empty { background: rgba(143,161,188,0.12); color: var(--muted); border: 1px solid var(--border); }

  table { width: 100%; border-collapse: collapse; font-size: 13px; }
  th, td { padding: 9px 10px; border-bottom: 1px solid var(--border); text-align: left; white-space: nowrap; }
  th { color: var(--muted); font-weight: 600; font-size: 12px; background: rgba(255,255,255,0.02); }
  tr:hover td { background: rgba(79,156,255,0.05); }
  .table-wrap { overflow-x: auto; }
  .num { font-variant-numeric: tabular-nums; text-align: right; }
  .good { color: var(--green); font-weight: 600; }
  .warn { color: var(--yellow); font-weight: 600; }
  .bad { color: var(--red); font-weight: 600; }

  .pbar {
    width: 110px; height: 7px; background: #1e293b; border-radius: 99px; overflow: hidden; display: inline-block; vertical-align: middle; margin-right: 6px;
  }
  .pbar > span { display: block; height: 100%; background: linear-gradient(90deg, var(--accent), var(--green)); }

  .sr-bar {
    width: 72px; height: 7px; background: #1e293b; border-radius: 99px; overflow: hidden; display: inline-block; vertical-align: middle; margin-right: 6px;
  }
  .sr-bar > span { display: block; height: 100%; }

  .detail-row { background: #0e1420; }
  .detail-box { padding: 10px 6px; white-space: normal; }
  .mono { font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace; font-size: 12px; color: var(--muted); }
  .filter-input {
    background: var(--panel2); color: var(--text); border: 1px solid var(--border);
    padding: 6px 10px; border-radius: 7px; font-size: 13px; width: 220px;
  }
  .clickable { cursor: pointer; }
</style>
</head>
<body>
<header>
  <h1><span class="dot-live" id="liveDot"></span> AERO 对比实验 &amp; 底层评测实时看板</h1>
  <div class="toolbar">
    <span id="lastUpdated">加载中...</span>
    <button id="toggleAuto" class="active">自动刷新: 5s</button>
    <button id="btnRefresh">立即刷新</button>
  </div>
</header>

<main>
  <!-- 1. System Telemetry -->
  <section class="grid-4" id="sysCards"></section>

  <!-- 2. Active Processes -->
  <section class="card">
    <h2>
      <span>当前后台运行中的评测与采集进程</span>
      <span class="stat-label" id="procCount"></span>
    </h2>
    <div class="table-wrap">
      <table>
        <thead>
          <tr>
            <th>类型</th><th>PID</th><th>ROS_DOMAIN_ID</th><th>已运行时长</th>
            <th class="num">CPU%</th><th class="num">MEM%</th><th>输出目录 / 参数</th>
          </tr>
        </thead>
        <tbody id="procBody"></tbody>
      </table>
    </div>
  </section>

  <!-- 3. Scene-by-Scene Comparison Table -->
  <section class="card">
    <h2>
      <span>三场景对比指标（实时从 trials.csv 聚合）</span>
      <div class="tabs" id="sceneTabs"></div>
    </h2>
    <div style="margin-bottom:10px; display:flex; flex-wrap:wrap; gap:10px; align-items:center;">
      <label style="font-size:12px; color:var(--muted); display:flex; align-items:center; gap:5px;">
        <input type="checkbox" id="chkOnlyComparison" /> 仅显示 4 个基线对比方法（取消勾选可同屏对比 AeroDualFlow）
      </label>
      <label style="font-size:12px; color:var(--muted); display:flex; align-items:center; gap:5px;">
        <input type="checkbox" id="chkOnlyRunning" /> 仅显示运行中
      </label>
      <input class="filter-input" id="searchBox" placeholder="按名称筛选方法 / 实验..." />
    </div>
    <div class="table-wrap">
      <table>
        <thead>
          <tr>
            <th>方法 / 实验</th>
            <th>状态</th>
            <th>进度</th>
            <th class="num">成功率 SR</th>
            <th class="num">剔除起飞不稳 SR</th>
            <th class="num">到达率</th>
            <th class="num">均速 (m/s)</th>
            <th class="num">到达用时 / 飞行时间 (s)</th>
            <th class="num">最小净空 OI (m)</th>
            <th class="num">平均 Jerk</th>
            <th class="num">推理耗时 (ms)</th>
            <th>状态分布</th>
          </tr>
        </thead>
        <tbody id="compareBody"></tbody>
      </table>
    </div>
    <div class="stat-sub" style="margin-top:8px;">提示：点击任意一行可展开该实验最近 12 轮的逐轮明细。最小净空 OI &lt; 0.50m 标红（碰撞阈值 0.50m）。</div>
  </section>
</main>

<script>
let DATA = null;
let ACTIVE_SCENE = "all";
let AUTO_REFRESH = true;
let EXPANDED = new Set();

const fmt = (v, d=2) => (v === null || v === undefined || Number.isNaN(v)) ? "-" : Number(v).toFixed(d);
const fmtPct = (v) => (v === null || v === undefined || Number.isNaN(v)) ? "-" : (v * 100).toFixed(1) + "%";

function srClass(v) {
  if (v === null || v === undefined) return "";
  if (v >= 0.85) return "good";
  if (v >= 0.40) return "warn";
  return "bad";
}
function oiClass(v) {
  if (v === null || v === undefined) return "";
  if (v >= 0.65) return "good";
  if (v >= 0.50) return "warn";
  return "bad";
}
function stateBadge(state) {
  if (state === "running") return '<span class="badge b-run">● RUNNING</span>';
  if (state === "done") return '<span class="badge b-done">✓ DONE</span>';
  if (state === "partial") return '<span class="badge b-part">◐ PARTIAL</span>';
  return '<span class="badge b-empty">EMPTY</span>';
}

function renderSystem(sys, procs) {
  const gpu = sys.gpu || {};
  const runningEvals = procs.filter(p => p.kind === "eval").length;
  const runningColl = procs.filter(p => p.kind === "collect").length;
  const vramPct = gpu.mem_total_mib ? ((gpu.mem_used_mib / gpu.mem_total_mib) * 100).toFixed(0) : "-";
  document.getElementById("sysCards").innerHTML = `
    <div class="card">
      <div class="stat-label">GPU (${gpu.name || "N/A"})</div>
      <div class="stat-val">${gpu.util_pct ?? "-"}% <span style="font-size:14px;color:var(--muted);font-weight:500;">${gpu.temp_c ?? "-"}°C</span></div>
      <div class="stat-sub">VRAM: ${gpu.mem_used_mib ?? "-"} / ${gpu.mem_total_mib ?? "-"} MiB (${vramPct}%) · ${gpu.power_w ?? "-"}W</div>
    </div>
    <div class="card">
      <div class="stat-label">CPU Load (${sys.cpu_cores ?? "-"} Cores)</div>
      <div class="stat-val">${sys.load_avg ? sys.load_avg[0] : "-"}</div>
      <div class="stat-sub">1m / 5m / 15m: ${sys.load_avg ? sys.load_avg.join(" / ") : "-"}</div>
    </div>
    <div class="card">
      <div class="stat-label">系统内存</div>
      <div class="stat-val">${sys.ram_used_gb ?? "-"} / ${sys.ram_total_gb ?? "-"} GB</div>
      <div class="stat-sub">可用内存: ${sys.ram_avail_gb ?? "-"} GB</div>
    </div>
    <div class="card">
      <div class="stat-label">后台活跃任务</div>
      <div class="stat-val">${runningEvals} <span style="font-size:14px;color:var(--muted);font-weight:500;">评测</span> · ${runningColl} <span style="font-size:14px;color:var(--muted);font-weight:500;">采集</span></div>
      <div class="stat-sub">更新时间: ${sys.timestamp || "-"}</div>
    </div>
  `;
}

function renderProcs(procs) {
  document.getElementById("procCount").textContent = `共 ${procs.length} 个进程`;
  const tbody = document.getElementById("procBody");
  if (!procs.length) {
    tbody.innerHTML = '<tr><td colspan="7" style="color:var(--muted);text-align:center;">当前无运行中的评测或采集进程</td></tr>';
    return;
  }
  tbody.innerHTML = procs.map(p => {
    const badge = p.kind === "eval"
      ? `<span class="badge b-run">${p.label}</span>`
      : `<span class="badge b-coll">${p.label}</span>`;
    const target = p.output_dir
      ? `<span class="mono">${p.output_dir}</span>`
      : `<span class="mono">${p.cmd.slice(0, 110)}${p.cmd.length > 110 ? "..." : ""}</span>`;
    return `<tr>
      <td>${badge}</td>
      <td class="mono">${p.pid}</td>
      <td><span class="badge b-done">DOMAIN ${p.ros_domain_id}</span></td>
      <td class="mono">${p.etime}</td>
      <td class="num">${fmt(p.cpu_pct, 1)}</td>
      <td class="num">${fmt(p.mem_pct, 1)}</td>
      <td>${target}</td>
    </tr>`;
  }).join("");
}

function renderSceneTabs(runs) {
  const sceneSet = new Set(["forest", "dense_clutter", "inclines"]);
  runs.forEach(r => Object.keys(r.scenes || {}).forEach(s => sceneSet.add(s)));
  const tabs = ["all", ...Array.from(sceneSet)];
  const labels = { all: "全部场景汇总", forest: "forest (森林)", dense_clutter: "dense_clutter (密柱)", inclines: "inclines (斜杆)" };
  document.getElementById("sceneTabs").innerHTML = tabs.map(t =>
    `<button class="${ACTIVE_SCENE === t ? "active" : ""}" onclick="setScene('${t}')">${labels[t] || t}</button>`
  ).join("");
}

function setScene(sc) {
  ACTIVE_SCENE = sc;
  renderAll();
}

function toggleExpand(id) {
  if (EXPANDED.has(id)) EXPANDED.delete(id);
  else EXPANDED.add(id);
  renderCompare();
}

function renderCompare() {
  if (!DATA) return;
  const onlyComp = document.getElementById("chkOnlyComparison").checked;
  const onlyRun = document.getElementById("chkOnlyRunning").checked;
  const q = document.getElementById("searchBox").value.trim().toLowerCase();

  const rows = [];
  for (const r of DATA.runs) {
    if (onlyComp && r.group !== "comparison") continue;
    if (onlyRun && r.state !== "running") continue;
    if (q && !r.title.toLowerCase().includes(q) && !r.id.toLowerCase().includes(q)) continue;

    let m, done, planned;
    if (ACTIVE_SCENE === "all") {
      m = r.overall;
      done = r.done;
      planned = r.planned;
    } else {
      m = (r.scenes || {})[ACTIVE_SCENE];
      if (!m) continue;
      done = m.trials;
      planned = m.planned || m.trials;
    }

    const pct = planned > 0 ? Math.min(100, Math.round((done / planned) * 100)) : 0;
    const srPct = m.success_rate !== null ? Math.round(m.success_rate * 100) : 0;
    const srColor = m.success_rate >= 0.85 ? "var(--green)" : (m.success_rate >= 0.4 ? "var(--yellow)" : "var(--red)");
    const stSummary = Object.entries(m.statuses || {}).map(([k,v]) => `${k}:${v}`).join(" · ") || "-";
    const timeDisp = m.time_to_success_s !== null
      ? `${fmt(m.time_to_success_s, 2)} ± ${fmt(m.time_to_success_std, 2)}`
      : `${fmt(m.flight_time_s, 2)} ± ${fmt(m.flight_time_std, 2)} (all)`;

    const domainTag = r.proc ? ` <span class="mono">[D${r.proc.ros_domain_id}]</span>` : "";
    const groupTag = r.group === "comparison"
      ? `<span class="badge b-coll" style="margin-right:6px;">Baseline</span>`
      : `<span class="badge b-empty" style="margin-right:6px;">AERO</span>`;

    rows.push(`<tr class="clickable" onclick="toggleExpand('${r.id}')">
      <td>${groupTag}<strong>${r.title}</strong>${domainTag}</td>
      <td>${stateBadge(r.state)}</td>
      <td><span class="pbar"><span style="width:${pct}%"></span></span><span class="mono">${done}/${planned}</span></td>
      <td class="num ${srClass(m.success_rate)}">
        <span class="sr-bar"><span style="width:${srPct}%;background:${srColor}"></span></span>
        ${fmtPct(m.success_rate)} (${m.success_count}/${m.trials})
      </td>
      <td class="num ${srClass(m.success_rate_excl_preflight)}">${fmtPct(m.success_rate_excl_preflight)}</td>
      <td class="num">${fmtPct(m.reached_goal_rate)}</td>
      <td class="num">${fmt(m.avg_speed_mps, 2)} ± ${fmt(m.avg_speed_std, 2)}</td>
      <td class="num">${timeDisp}</td>
      <td class="num ${oiClass(m.oi_m)}">${fmt(m.oi_m, 3)} ± ${fmt(m.oi_std, 3)}</td>
      <td class="num">${fmt(m.avg_jerk, 2)}</td>
      <td class="num">${fmt(m.infer_ms, 2)}</td>
      <td class="mono">${stSummary}</td>
    </tr>`);

    if (EXPANDED.has(r.id)) {
      const trialsHtml = (r.recent_trials || []).map(t => `
        <tr>
          <td>${t.scene}</td>
          <td class="num">#${t.trial_id ?? "-"}</td>
          <td>${t.status}</td>
          <td class="num ${t.success ? "good" : "bad"}">${t.success ? "YES" : "NO"}</td>
          <td class="num">${fmt(t.speed, 2)}</td>
          <td class="num">${fmt(t.time_s, 2)}</td>
          <td class="num">${fmt(t.length_m, 1)}</td>
          <td class="num ${oiClass(t.oi_m)}">${fmt(t.oi_m, 3)}</td>
          <td class="num">${fmt(t.infer_ms, 2)}</td>
        </tr>
      `).join("") || '<tr><td colspan="9" class="mono">暂无已完成轮次</td></tr>';

      rows.push(`<tr class="detail-row"><td colspan="12" class="detail-box">
        <div class="mono" style="margin-bottom:6px;">路径: ${r.resolved_path} · 最后更新: ${r.updated_at}</div>
        <table>
          <thead><tr>
            <th>场景</th><th class="num">轮次</th><th>状态</th><th class="num">成功</th>
            <th class="num">均速(m/s)</th><th class="num">用时(s)</th><th class="num">轨长(m)</th>
            <th class="num">OI(m)</th><th class="num">推理(ms)</th>
          </tr></thead>
          <tbody>${trialsHtml}</tbody>
        </table>
      </td></tr>`);
    }
  }

  document.getElementById("compareBody").innerHTML = rows.length
    ? rows.join("")
    : '<tr><td colspan="12" style="color:var(--muted);text-align:center;">该筛选条件下暂无数据</td></tr>';
}

function renderAll() {
  if (!DATA) return;
  renderSystem(DATA.system, DATA.processes);
  renderProcs(DATA.processes);
  renderSceneTabs(DATA.runs);
  renderCompare();
  document.getElementById("lastUpdated").textContent = "上次刷新: " + (DATA.system.timestamp || "-");
}

async function fetchData() {
  try {
    const res = await fetch("/api/status", { cache: "no-store" });
    DATA = await res.json();
    renderAll();
  } catch (err) {
    document.getElementById("lastUpdated").textContent = "刷新失败: " + err;
  }
}

document.getElementById("btnRefresh").onclick = fetchData;
document.getElementById("chkOnlyComparison").onchange = renderCompare;
document.getElementById("chkOnlyRunning").onchange = renderCompare;
document.getElementById("searchBox").oninput = renderCompare;
document.getElementById("toggleAuto").onclick = function() {
  AUTO_REFRESH = !AUTO_REFRESH;
  this.classList.toggle("active", AUTO_REFRESH);
  this.textContent = AUTO_REFRESH ? "自动刷新: 5s" : "自动刷新: 已暂停";
  document.getElementById("liveDot").style.opacity = AUTO_REFRESH ? "1" : "0.25";
};

fetchData();
setInterval(() => { if (AUTO_REFRESH) fetchData(); }, 5000);
</script>
</body>
</html>
"""


class DashboardHandler(http.server.BaseHTTPRequestHandler):
    def log_message(self, format: str, *args: Any) -> None:
        return  # Keep logs quiet

    def do_GET(self) -> None:
        if self.path.startswith("/api/status"):
            payload = json.dumps(collect_snapshot(), ensure_ascii=False).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)
        else:
            body = HTML_PAGE.encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)


class ReusableTCPServer(socketserver.ThreadingMixIn, socketserver.TCPServer):
    allow_reuse_address = True
    daemon_threads = True


def main() -> None:
    parser = argparse.ArgumentParser(description="Live web dashboard for AERO evaluations")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8788)
    args = parser.parse_args()
    with ReusableTCPServer((args.host, args.port), DashboardHandler) as httpd:
        print(f"AERO Eval Dashboard listening on http://{args.host}:{args.port}", flush=True)
        httpd.serve_forever()


if __name__ == "__main__":
    main()
