#!/usr/bin/env bash
# Launch ViTFly, NavRL, IPD-MPC, and YOPO in parallel on isolated ROS2 domains (211-214).
# Zero interference with background data collection (141-146) and AeroDualFlow eval (201-202).
set -eo pipefail

COMP_DIR="/home/zp/AERO/AERO_FLOW/AeroMeanFlowODE1/data_process/comparison"
CFG_DIR="$COMP_DIR/configs"
LOG_DIR="$COMP_DIR/logs"
mkdir -p "$LOG_DIR"

# Create output dirs in each repo (required by each repo's local_path guardrail)
# and symlink them directly under comparison/{vitfly,NavRL,IPD-MPC,YOPO}.
mkdir -p /home/zp/vitfly/outputs/ood_3scenes_50
mkdir -p /home/zp/NavRL/outputs/ood_3scenes_50
mkdir -p /home/zp/Intent-MPC/aero_bridge/outputs/ood_3scenes_50
mkdir -p /home/zp/AERO/AERO_FLOW/YOPO/outputs/ood_3scenes_50

ln -sfn /home/zp/vitfly/outputs/ood_3scenes_50 "$COMP_DIR/vitfly"
ln -sfn /home/zp/NavRL/outputs/ood_3scenes_50 "$COMP_DIR/NavRL"
ln -sfn /home/zp/Intent-MPC/aero_bridge/outputs/ood_3scenes_50 "$COMP_DIR/IPD-MPC"
ln -sfn /home/zp/AERO/AERO_FLOW/YOPO/outputs/ood_3scenes_50 "$COMP_DIR/YOPO"

# 1. ViTFly (ROS_DOMAIN_ID=211)
setsid bash -c "
  set -e
  source /opt/ros/humble/setup.bash
  source /home/zp/AERO/AERO_FLOW/Controller/install/local_setup.bash
  source /home/zp/AERO/AERO_FLOW/Simulator/install/local_setup.bash
  export ROS_DOMAIN_ID=211
  export ROS_LOCALHOST_ONLY=1
  export RMW_IMPLEMENTATION=rmw_cyclonedds_cpp
  export PYTHONDONTWRITEBYTECODE=1
  cd /home/zp/vitfly
  exec /home/zp/.conda/envs/aero/bin/python -B -u eval/vitfly_controller_benchmark.py \
    --config '$CFG_DIR/vitfly_ood_3scenes_50.yaml' \
    --checkpoint /home/zp/vitfly/models/ViTLSTM_model.pth \
    --output-dir outputs/ood_3scenes_50 \
    --ros-domain-id 211 --resume
" > "$LOG_DIR/vitfly.log" 2>&1 < /dev/null &
echo "Launched vitfly (PID=$!, ROS_DOMAIN_ID=211)"

# 2. NavRL CBF-0.75m (ROS_DOMAIN_ID=212)
setsid bash -c "
  set -e
  export ROS_DOMAIN_ID=212
  export ROS_LOCALHOST_ONLY=1
  export RMW_IMPLEMENTATION=rmw_cyclonedds_cpp
  exec bash /home/zp/NavRL/aero_benchmark/run.sh \
    --config '$CFG_DIR/navrl_ood_3scenes_50.yaml' \
    --output-dir outputs/ood_3scenes_50 \
    --depth-safety-radius 0.75 --depth-safety-mode cbf \
    --goal-distance-cap 0 --obstacle-inflation 0 \
    --trials-per-scene 50 --flight-timeout 60 --resume
" > "$LOG_DIR/NavRL.log" 2>&1 < /dev/null &
echo "Launched NavRL (PID=$!, ROS_DOMAIN_ID=212)"

# 3. IPD-MPC (ROS_DOMAIN_ID=213)
setsid bash -c "
  set -e
  export ROS_DOMAIN_ID=213
  export ROS_LOCALHOST_ONLY=1
  export RMW_IMPLEMENTATION=rmw_cyclonedds_cpp
  exec bash /home/zp/Intent-MPC/aero_bridge/run.sh \
    --config '$CFG_DIR/ipd_mpc_ood_3scenes_50.yaml' \
    --output-dir aero_bridge/outputs/ood_3scenes_50 \
    --trials-per-scene 50 --flight-timeout 180 --resume
" > "$LOG_DIR/IPD-MPC.log" 2>&1 < /dev/null &
echo "Launched IPD-MPC (PID=$!, ROS_DOMAIN_ID=213)"

# 4. YOPO (ROS_DOMAIN_ID=214)
setsid bash -c "
  set -e
  source /opt/ros/humble/setup.bash
  source /home/zp/AERO/AERO_FLOW/Controller/install/local_setup.bash
  source /home/zp/AERO/AERO_FLOW/Simulator/install/local_setup.bash
  export ROS_DOMAIN_ID=214
  export ROS_LOCALHOST_ONLY=1
  export RMW_IMPLEMENTATION=rmw_cyclonedds_cpp
  export PYTHONDONTWRITEBYTECODE=1
  cd /home/zp/AERO/AERO_FLOW/YOPO
  exec /home/zp/.conda/envs/aero/bin/python -B -u eval/yopo_controller_benchmark.py \
    --config '$CFG_DIR/yopo_ood_3scenes_50.yaml' \
    --checkpoint /home/zp/AERO/AERO_FLOW/YOPO/saved/YOPO_1/epoch50.pth \
    --output-dir outputs/ood_3scenes_50 \
    --trials-per-scene 50 --resume
" > "$LOG_DIR/YOPO.log" 2>&1 < /dev/null &
echo "Launched YOPO (PID=$!, ROS_DOMAIN_ID=214)"
