#!/usr/bin/env bash
set -eo pipefail

cd /home/zp/AERO/AERO_FLOW/AeroMeanFlowODE1
source /opt/ros/humble/setup.bash
source ../Controller/install/setup.bash
source ../Simulator/install/setup.bash
set -u

PY=/home/zp/.conda/envs/aero/bin/python
OUT=outputs/sde_experiments/stage4_closed_loop
S4_ODE=saved/AeroCSDE_ode_decay03_100ep/best_inference.pt
S4_PROP41=saved/AeroCSDE_prop41_decay00_100ep/best_inference.pt

mkdir -p "${OUT}"

for ckpt in "${S4_ODE}" "${S4_PROP41}"; do
  if [[ ! -f "${ckpt}" ]]; then
    echo "[ERROR] Missing checkpoint: ${ckpt}" >&2
    exit 1
  fi
done

run_eval() {
  local tag="$1"
  local ckpt="$2"
  local scene="$3"
  local trials="$4"
  shift 4
  local outdir="${OUT}/${tag}_${scene}_${trials}"
  if [[ -f "${outdir}/summary.json" ]]; then
    echo "[SKIP] ${tag} | scene=${scene} (${trials}t) already exists at ${outdir}/summary.json"
  else
    echo "============================================================"
    echo "[Stage 4 Closed-Loop] Starting ${tag} | scene=${scene} | trials=${trials} | extra=$*"
    echo "============================================================"
    "${PY}" eval/aero_flow_controller_benchmark.py \
      --checkpoint "${ckpt}" \
      --scene "${scene}" \
      --trials-per-scene "${trials}" \
      --output-dir "${outdir}" \
      "$@"
  fi
  "${PY}" -c "
import json
from pathlib import Path
s = json.loads(Path('${outdir}/summary.json').read_text())['scenes'][0]
print(f'[SUMMARY] ${tag} {s[\"scene\"]} ({s[\"trials\"]}t): success={s[\"success_rate\"]*100:.1f}% ({s[\"success_count\"]}/{s[\"trials\"]}) | reached={s[\"reached_goal_rate\"]*100:.1f}% | OI={s[\"oi_m_all_trials_mean\"]:.3f}m | AJ={s[\"average_jerk_mps3_all_trials_mean\"]:.3f} | speed={s[\"average_speed_mps_all_trials_mean\"]:.2f}m/s | infer={s[\"planner_inference_ms_mean_all_trials_mean\"]:.2f}ms | rawOOR={s[\"planner_selected_raw_oor_ratio_all_trials_mean\"]*100:.1f}%')
"
}

# Phase A: Decisive complementary scenes first (forest + cave, 20 trials each)
for scene in forest cave; do
  run_eval S4_ode_contract_sde "${S4_ODE}" "${scene}" 20
  run_eval S4_prop41_contract_sde "${S4_PROP41}" "${scene}" 20
done

# Phase B: Remaining 2 static scenes (Pillar + wall, 20 trials each)
for scene in Pillar wall; do
  run_eval S4_ode_contract_sde "${S4_ODE}" "${scene}" 20
  run_eval S4_prop41_contract_sde "${S4_PROP41}" "${scene}" 20
done

# Phase C: Deterministic-SDE (xi=0) ablation on forest & cave for flagship S4_ode_contract
for scene in forest cave; do
  run_eval S4_ode_contract_det "${S4_ODE}" "${scene}" 20 --deterministic-sde
done

# Auto-compile Stage 4 closed-loop markdown report
"${PY}" - <<'PYEOF'
import json
from pathlib import Path

out = Path("outputs/sde_experiments/stage4_closed_loop")
order = [
    ("forest", "S4_ode_contract_sde"),
    ("forest", "S4_prop41_contract_sde"),
    ("forest", "S4_ode_contract_det"),
    ("cave", "S4_ode_contract_sde"),
    ("cave", "S4_prop41_contract_sde"),
    ("cave", "S4_ode_contract_det"),
    ("Pillar", "S4_ode_contract_sde"),
    ("Pillar", "S4_prop41_contract_sde"),
    ("wall", "S4_ode_contract_sde"),
    ("wall", "S4_prop41_contract_sde"),
]

lines = [
    "# Stage 4 `S4_contract`（收缩锚点扰动）四场景 ROS2 闭环评测报告",
    "",
    "| 场景 | 模型 | 无碰成功率 | 到达率 | OI (m) | AJ (m/s³) | 速度 (m/s) | 推理 (ms) | rawOOR |",
    "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
]

by_model = {}
for scene, tag in order:
    p = out / f"{tag}_{scene}_20" / "summary.json"
    if not p.is_file():
        continue
    s = json.loads(p.read_text())["scenes"][0]
    lines.append(
        f"| `{s['scene']}` | `{tag}` | "
        f"{s['success_rate']*100:.1f}% ({s['success_count']}/{s['trials']}) | "
        f"{s['reached_goal_rate']*100:.1f}% | "
        f"{s['oi_m_all_trials_mean']:.3f} | "
        f"{s['average_jerk_mps3_all_trials_mean']:.3f} | "
        f"{s['average_speed_mps_all_trials_mean']:.2f} | "
        f"{s['planner_inference_ms_mean_all_trials_mean']:.2f} | "
        f"{s['planner_selected_raw_oor_ratio_all_trials_mean']*100:.1f}% |"
    )
    by_model.setdefault(tag, []).append(s)

for tag in ("S4_ode_contract_sde", "S4_prop41_contract_sde"):
    rows = by_model.get(tag, [])
    if len(rows) == 4:
        tot_s = sum(r["success_count"] for r in rows)
        tot_t = sum(r["trials"] for r in rows)
        avg_r = sum(r["reached_goal_rate"] for r in rows) / 4 * 100
        avg_oi = sum(r["oi_m_all_trials_mean"] for r in rows) / 4
        avg_aj = sum(r["average_jerk_mps3_all_trials_mean"] for r in rows) / 4
        avg_sp = sum(r["average_speed_mps_all_trials_mean"] for r in rows) / 4
        avg_in = sum(r["planner_inference_ms_mean_all_trials_mean"] for r in rows) / 4
        avg_oor = sum(r["planner_selected_raw_oor_ratio_all_trials_mean"] for r in rows) / 4 * 100
        lines.append(
            f"| **四场景均值** | **`{tag}`** | "
            f"**{tot_s/tot_t*100:.2f}% ({tot_s}/{tot_t})** | "
            f"**{avg_r:.2f}%** | **{avg_oi:.3f}** | **{avg_aj:.3f}** | "
            f"**{avg_sp:.2f}** | **{avg_in:.2f}** | **{avg_oor:.1f}%** |"
        )

(out / "REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
print(f"Wrote {out / 'REPORT.md'}")
PYEOF

echo "=== Stage 4 Closed-Loop Benchmarks Completed ==="
