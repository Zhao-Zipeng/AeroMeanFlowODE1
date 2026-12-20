#!/usr/bin/env bash
# Quick progress & health check for the 4 baseline OOD benchmarks.
COMP_DIR="/home/zp/AERO/AERO_FLOW/AeroMeanFlowODE1/data_process/comparison"
echo "=== Running Benchmark Processes ==="
ps -ef | grep -E "vitfly_controller_benchmark|navrl_controller_benchmark|Intent-MPC/aero_bridge/benchmark|yopo_controller_benchmark|yopo_aero_benchmark" | grep -v grep || echo "(none)"

echo ""
echo "=== Completed Trials (out of 150) ==="
for name in vitfly NavRL IPD-MPC YOPO; do
  csv="$COMP_DIR/$name/trials.csv"
  if [ -f "$csv" ]; then
    n=$(( $(wc -l < "$csv") - 1 ))
    echo "  $name: $n / 150"
  else
    echo "  $name: 0 / 150 (initializing)"
  fi
done

echo ""
echo "=== Recent Log Tails ==="
for name in vitfly NavRL IPD-MPC YOPO; do
  echo "--- $name ---"
  tail -n 3 "$COMP_DIR/logs/$name.log" 2>/dev/null || echo "(no log)"
done
