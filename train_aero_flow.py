"""AERO-MeanFlow / AERO-Flow 共用正式入口，对应 train_yopo.py；具体训练逻辑见 policy/aero_flow_train.py。

MeanFlow 示例：python train_aero_flow.py --config config/aero_meanflow.yaml
旧对照路径：python train_aero_flow.py --config config/aero_flow.yaml
可追加 --batch-size 32 --backbone-mode full --lambda-mf 1.0 等覆盖项。
这里只解析参数、设置种子和启动 trainer，不拼接 Phase 7–11 脚本。

阅读路线：main -> AeroFlowTrainer.train -> train_one_epoch -> train_batch。
调试配置用 --check-config；短流程用 --max-updates 10 --wandb-mode disabled。
后者仍加载真实数据/地图并做初始、结束验证，不能在无 CUDA 时替代正式训练。
"""

import argparse
from dataclasses import fields
import random
from pathlib import Path

import numpy as np
import torch

from config.aero_flow_config import AeroFlowConfig, ROOT


def parser():
    """所有 AeroFlowConfig 字段均可用 --字段名（下划线改连字符）覆盖 YAML。"""
    result = argparse.ArgumentParser(description=__doc__)
    # 不传 --config 时仍用旧 aero_flow.yaml；训练 MeanFlow 要显式指定新配置。
    result.add_argument("--config", default=str(ROOT / "config/aero_flow.yaml"))
    result.add_argument("--resume", default=None, help="本流程 checkpoint；续训默认自动创建下一个编号目录")
    choices = {"method": ("distill", "meanflow", "sde_meanflow"), "initialization": ("warm_start", "aero_only"),
               "trajectory_weighting": ("softmin", "harmonic"),
               "backbone_mode": ("frozen", "partial", "full"),
               "sde_diffusion_mode": ("zero", "fixed", "learned"),
               "sde_terminal_mode": ("jvp", "zero_jvp"),
               "depth_input_mode": ("linear", "log_metric"),
               "wandb_mode": ("online", "offline", "disabled")}
    # fields 逐项读取配置类，所以新增配置字段后一般不用再手写一个命令行参数。
    for field in fields(AeroFlowConfig):
        flags = ["--" + field.name.replace("_", "-")]
        # SUPPRESS 的意思是：用户没传这个参数时，args 中根本不生成这个键。
        # 这样不会用命令行默认值意外覆盖 YAML，例如 YAML 的 k_train=16。
        options = dict(dest=field.name, default=argparse.SUPPRESS,
                       help=f"覆盖配置 {field.name}；未指定时保留 YAML/类默认值")
        if field.name == "init_checkpoint":
            options["help"] = "完整 AERO-Flow 权重初始化新实验，不恢复训练状态；不可与 --resume 同用"
        if isinstance(field.default, bool):
            if field.name == "progress_bar":
                flags.append("--progress")  # 保留原 --no-progress，也支持显式开启。
            # 布尔参数会同时生成 --xxx 和 --no-xxx；不能写成 --xxx False。
            options["action"] = argparse.BooleanOptionalAction
        else:
            # 当前可空字段均为字符串；显式 null 可清除 YAML 中的可选路径/名称。
            if field.default is None:
                options["type"] = lambda value: None if value == "null" else value
            else:
                options["type"] = type(field.default)
            if field.name in choices:
                options["choices"] = choices[field.name]
        result.add_argument(*flags, **options)
    result.add_argument("--check-config", action="store_true", help="只检查配置并打印，不加载数据/模型或创建输出")
    return result


def main(argv=None):
    """先合并配置，再校验最终值；只有正式训练分支才加载模型、地图和数据。"""
    argument_parser = parser()
    args = argument_parser.parse_args(argv)
    # vars 把 argparse 命名空间变成字典；这里仅保留属于训练配置的覆盖项。
    overrides = {key: value for key, value in vars(args).items()
                 if key not in ("config", "resume", "check_config")}
    # 例如 YAML 写 warm_start、CLI 提供 --flow-checkpoint 时，必须合并后再检查配对。
    configuration = AeroFlowConfig.from_yaml(args.config, overrides=overrides)
    # 必须在合并 YAML 后检查；--check-config 也不能接受互斥的两种启动方式。
    if args.resume is not None and configuration.init_checkpoint is not None:
        argument_parser.error("--resume and --init-checkpoint are mutually exclusive")
    # 此分支提前 return，是核对最终 K、学习率、路径的轻量入口，不会开始训练。
    if args.check_config:
        import json
        print(json.dumps(configuration.to_dict(), ensure_ascii=False, indent=2))
        return
    from policy.aero_flow_train import AeroFlowTrainer, require_training_cuda
    require_training_cuda(configuration.device)
    # 主 RNG 控制初始化；MeanFlow 的目标/时间采样和 t=1 噪声各有独立 RNG。
    # 两个 RNG 仍沿用 fm_generator/student_generator 名称，验证不消费它们。
    random.seed(configuration.seed)
    np.random.seed(configuration.seed)
    torch.manual_seed(configuration.seed)
    torch.cuda.manual_seed_all(configuration.seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    # cudnn.deterministic 不是所有 CUDA 算子的逐位确定性保证（如 ESDF grid_sample backward）。
    # 构造器创建网络和优化器；train() 才加载数据、分配实验目录并进入循环。
    trainer = AeroFlowTrainer(configuration)
    trainer.train(resume=Path(args.resume).resolve() if args.resume else None)


if __name__ == "__main__":
    main()
