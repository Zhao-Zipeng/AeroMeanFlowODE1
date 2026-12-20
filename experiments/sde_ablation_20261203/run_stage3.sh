#!/usr/bin/env bash
set -eo pipefail

cd /home/zp/AERO/AERO_FLOW/AeroMeanFlowODE1
source /opt/ros/humble/setup.bash
source ../Controller/install/setup.bash
source ../Simulator/install/setup.bash
set -u

PY=/home/zp/.conda/envs/aero/bin/python
OUT=outputs/sde_experiments/stage3_closed_loop
S5=saved/AeroSDE0JVP_stage2_100ep/best_inference.pt
S4=saved/AeroSDEMeanFlow_stage2_100ep/best_inference.pt

run_eval() {
  local tag="$1"
  local ckpt="$2"
  local scene="$3"
  local trials="$4"
  shift 4
  local outdir="${OUT}/${tag}_${scene}_${trials}"
  echo "============================================================"
  echo "[Stage 3] Starting ${tag} | scene=${scene} | trials=${trials} | extra=$*"
  echo "============================================================"
  "${PY}" eval/aero_flow_controller_benchmark.py \
    --checkpoint "${ckpt}" \
    --scene "${scene}" \
    --trials-per-scene "${trials}" \
    --output-dir "${outdir}" \
    "$@"
  "${PY}" -c "
import json
from pathlib import Path
s = json.loads(Path('${outdir}/summary.json').read_text())['scenes'][0]
print(f'[SUMMARY] ${tag} {s[\"scene\"]} ({s[\"trials\"]}t): success={s[\"success_rate\"]*100:.1f}% ({s[\"success_count\"]}/{s[\"trials\"]}) | reached={s[\"reached_goal_rate\"]*100:.1f}% | OI={s[\"oi_m_all_trials_mean\"]:.3f}m | AJ={s[\"average_jerk_mps3_all_trials_mean\"]:.3f} | speed={s[\"average_speed_mps_all_trials_mean\"]:.2f}m/s | infer={s[\"planner_inference_ms_mean_all_trials_mean\"]:.2f}ms | rawOOR={s[\"planner_selected_raw_oor_ratio_all_trials_mean\"]*100:.1f}%')
"
}

# Phase A: forest (20 trials) for fast apples-to-apples readout
run_eval S5_sde "${S5}" forest 20
run_eval S5_ode "${S5}" forest 20 --deterministic-sde
run_eval S4_sde "${S4}" forest 20

# Phase B: remaining 3 static scenes (cave, Pillar, wall, 20 trials each)
for scene in cave Pillar wall; do
  run_eval S5_sde "${S5}" "${scene}" 20
  run_eval S5_ode "${S5}" "${scene}" 20 --deterministic-sde
  run_eval S4_sde "${S4}" "${scene}" 20
done

echo "=== Stage 3 All 4-Scene Closed-Loop Benchmarks Completed ==="
