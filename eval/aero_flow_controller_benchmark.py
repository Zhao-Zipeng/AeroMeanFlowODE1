#!/usr/bin/env python3
"""当前单步 Student 的 SO3 闭环批量评测入口。

复用原 AERO 的地图/重启/rosbag/OI/AJ/TL/TS/AS 实现，保证指标口径可对照。
默认配置不是旧 aero_flow_controller_eval.yaml（那是多步 Flow + CostHead）。
本脚本会自动启动并关闭每轮模拟器、深度传感器和 Student；不要手动再启动它们。
--checkpoint 可直接传入精简推理文件，也兼容旧完整训练 checkpoint。
"""

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# 这里只是共享评测器的 Student 专用入口；指标实现和进程管理都在被导入的 main 所在文件。
from eval.aero_moe_controller_benchmark import main


if __name__ == "__main__":
    # student_only=True 限制不能切换 baseline；评 AERO 应直接运行 aero_moe_controller_benchmark.py。
    raise SystemExit(main(default_config=Path(__file__).with_name("aero_flow_student_controller_eval.yaml"),
                          student_only=True))
