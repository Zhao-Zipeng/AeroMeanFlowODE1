#!/usr/bin/env bash
# Static OOD PLY viewing in RViz2. No Controller/Simulator or policy process is started.
# Usage:
#   bash data_process/comparison/view_ood_map.sh forest
#   bash data_process/comparison/view_ood_map.sh dense_clutter
#   bash data_process/comparison/view_ood_map.sh inclines
# Optional flags: --base-only  --check-only  --no-rviz  --software-rendering
set -euo pipefail
COMPARISON_VIEW_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
set +u
source /opt/ros/humble/setup.bash
set -u
export PYTHONDONTWRITEBYTECODE=1
exec /home/zp/.conda/envs/aero/bin/python -B \
  "$COMPARISON_VIEW_ROOT/rviz_demo/publish_ood_map.py" "$@"
