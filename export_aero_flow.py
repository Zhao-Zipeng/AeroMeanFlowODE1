"""导出 AERO-Flow 推理权重：去除优化器、训练历史和 RNG，保持策略张量不变。

旧的大 checkpoint 只需在转换时加载一次；后续评测直接使用输出的小文件。
例如：python export_aero_flow.py --checkpoint saved/AeroFlow_13/best_step_0251000.pt \
    --output saved/AeroFlow_13/best_inference.pt
"""

import argparse
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parent


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True, help="已有 AERO-Flow 训练或推理文件，只读")
    parser.add_argument("--output", type=Path, required=True, help="精简推理文件路径，例如 best_inference.pt")
    parser.add_argument("--overwrite", action="store_true", help="允许替换已有输出；始终禁止覆盖源文件")
    args = parser.parse_args(argv)
    source, destination = (path.expanduser() if path.expanduser().is_absolute() else ROOT / path.expanduser()
                           for path in (args.checkpoint, args.output))
    if not source.is_file():
        parser.error(f"找不到源 checkpoint：{source}")
    print(f"读取源 checkpoint（旧文件可能需要几十秒）：{source}", flush=True)
    from policy.aero_flow_checkpoint import export_inference_checkpoint
    try:
        report = export_inference_checkpoint(source, destination, overwrite=args.overwrite)
    except (ValueError, FileExistsError) as error:
        parser.error(str(error))
    print(json.dumps(report, indent=2, ensure_ascii=False), flush=True)
    print("导出完成，全部策略张量一致。评测/ROS 使用 --checkpoint 指向输出文件；"
          "断点续训仍使用完整 checkpoint。", flush=True)
    return report


if __name__ == "__main__":
    main()
