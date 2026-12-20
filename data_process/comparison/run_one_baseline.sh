#!/usr/bin/env bash
# Run a single baseline benchmark in the foreground on its dedicated ROS2 domain.
# Usage: bash run_one_baseline.sh <vitfly|NavRL|IPD-MPC|YOPO>
set -eo pipefail

METHOD="${1:-}"
COMP_DIR="/home/zp/AERO/AERO_FLOW/AeroMeanFlowODE1/data_process/comparison"
CFG_DIR="$COMP_DIR/configs"
LOG_DIR="$COMP_DIR/logs"
mkdir -p "$LOG_DIR"

export ROS_LOCALHOST_ONLY=1
export RMW_IMPLEMENTATION=rmw_cyclonedds_cpp
export PYTHONDONTWRITEBYTECODE=1

case "$METHOD" in
  vitfly)
    mkdir -p /home/zp/vitfly/outputs/ood_3scenes_50
    ln -sfn /home/zp/vitfly/outputs/ood_3scenes_50 "$COMP_DIR/vitfly"
    export ROS_DOMAIN_ID=211
    source /opt/ros/humble/setup.bash
    source /home/zp/AERO/AERO_FLOW/Controller/install/local_setup.bash
    source /home/zp/AERO/AERO_FLOW/Simulator/install/local_setup.bash
    cd /home/zp/vitfly
    exec /home/zp/.conda/envs/aero/bin/python -B -u eval/vitfly_controller_benchmark.py \
      --config "$CFG_DIR/vitfly_ood_3scenes_50.yaml" \
      --checkpoint /home/zp/vitfly/models/ViTLSTM_model.pth \
      --output-dir outputs/ood_3scenes_50 \
      --ros-domain-id 211 --resume > "$LOG_DIR/vitfly.log" 2>&1
    ;;
  NavRL)
    mkdir -p /home/zp/NavRL/outputs/ood_3scenes_50
    ln -sfn /home/zp/NavRL/outputs/ood_3scenes_50 "$COMP_DIR/NavRL"
    export ROS_DOMAIN_ID=212
    exec bash /home/zp/NavRL/aero_benchmark/run.sh \
      --config "$CFG_DIR/navrl_ood_3scenes_50.yaml" \
      --output-dir outputs/ood_3scenes_50 \
      --depth-safety-radius 0.75 --depth-safety-mode cbf \
      --goal-distance-cap 0 --obstacle-inflation 0 \
      --trials-per-scene 50 --flight-timeout 60 --resume > "$LOG_DIR/NavRL.log" 2>&1
    ;;
  IPD-MPC)
    mkdir -p /home/zp/Intent-MPC/aero_bridge/outputs/ood_3scenes_50
    ln -sfn /home/zp/Intent-MPC/aero_bridge/outputs/ood_3scenes_50 "$COMP_DIR/IPD-MPC"
    export ROS_DOMAIN_ID=213
    exec bash /home/zp/Intent-MPC/aero_bridge/run.sh \
      --config "$CFG_DIR/ipd_mpc_ood_3scenes_50.yaml" \
      --output-dir aero_bridge/outputs/ood_3scenes_50 \
      --trials-per-scene 50 --flight-timeout 180 --resume > "$LOG_DIR/IPD-MPC.log" 2>&1
    ;;
  YOPO)
    mkdir -p /home/zp/AERO/AERO_FLOW/AERO/outputs/ood_3scenes_50_yopo98
    ln -sfn /home/zp/AERO/AERO_FLOW/AERO/outputs/ood_3scenes_50_yopo98 "$COMP_DIR/YOPO"
    export ROS_DOMAIN_ID=214
    source /opt/ros/humble/setup.bash
    source /home/zp/AERO/AERO_FLOW/Controller/install/local_setup.bash
    source /home/zp/AERO/AERO_FLOW/Simulator/install/local_setup.bash
    cd /home/zp/AERO/AERO_FLOW/AERO
    exec /home/zp/.conda/envs/aero/bin/python -B -u eval/yopo_aero_benchmark.py \
      --config "$CFG_DIR/yopo_ood_3scenes_50.yaml" \
      --algorithm yopo \
      --checkpoint /home/zp/AERO/AERO_FLOW/AERO/saved/YopoDROMoE_98/epoch100.pth \
      --output-dir outputs/ood_3scenes_50_yopo98 \
      --trials-per-scene 50 --resume > "$LOG_DIR/YOPO.log" 2>&1
    ;;
  *)
    echo "Usage: $0 <vitfly|NavRL|IPD-MPC|YOPO>" >&2
    exit 1
    ;;
esac
