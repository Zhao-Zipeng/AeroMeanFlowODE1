"""新训练流程的 checkpoint、身份校验和只读审计，不依赖阶段脚本入口。

best.pt / epochN.pth / final.pt 保存续训状态，逐步历史单独留在 JSON 日志中。
*_inference.pt 只保存策略张量和必要配置，不保存优化器、训练历史或 RNG。
distill policy 包含 AERO、Teacher、Student；meanflow policy 只有 AERO 和 MeanFlow head。
两种方法使用独立格式标识，禁止互相续训/初始化；旧 distill checkpoint 仍可加载。
当前仅覆盖 best.pt，不再生成 best_step_*.pt；仍兼容旧快照的不可变 best 引用。
回退旧轮次时若 best.pt 已被后续训练覆盖，则重新建立该续训分支的 best。
读取旧文件只读；新实验/续训创建新编号目录，不在旧 run 上继续覆盖写入。
"""

import hashlib
import copy
import json
import os
from pathlib import Path
import re
import shutil
import tempfile
import time

import torch

from config.config import cfg
from policy.flow_v2_dataset import file_sha256


# 这是文件内容的格式标识；.pt 与 .pth 只是扩展名，不能单凭后缀判断能否续训。
FORMAT = "aero-flow-one-step-ec-v1"
INFERENCE_FORMAT = "aero-flow-one-step-ec-inference-v1"
MEANFLOW_FORMAT = "aero-meanflow-ec-v1"
MEANFLOW_INFERENCE_FORMAT = "aero-meanflow-ec-inference-v1"
SDE_MEANFLOW_FORMAT = "aero-sde-meanflow-ec-v1"
SDE_MEANFLOW_INFERENCE_FORMAT = "aero-sde-meanflow-ec-inference-v1"
ALL_FORMATS = (FORMAT, INFERENCE_FORMAT, MEANFLOW_FORMAT, MEANFLOW_INFERENCE_FORMAT,
               SDE_MEANFLOW_FORMAT, SDE_MEANFLOW_INFERENCE_FORMAT)


def training_format(method):
    """为不同网络结构选择训练文件标识，防止把旧 Student/MeanFlow 与 SDE-MeanFlow 混用续训。"""
    if method == "sde_meanflow":
        return SDE_MEANFLOW_FORMAT
    return MEANFLOW_FORMAT if method == "meanflow" else FORMAT


def artifact_method(artifact):
    """格式与配置必须一致；历史文件缺少 method 时只允许按旧 distill 解释。"""
    fmt = artifact["format"]
    if fmt in (SDE_MEANFLOW_FORMAT, SDE_MEANFLOW_INFERENCE_FORMAT):
        expected = "sde_meanflow"
    elif fmt in (MEANFLOW_FORMAT, MEANFLOW_INFERENCE_FORMAT):
        expected = "meanflow"
    else:
        expected = "distill"
    if artifact["configuration"].get("method", "distill") != expected:
        raise ValueError("Checkpoint format/method mismatch")
    return expected



def create_run_directory(configuration):
    """与 AERO trial 目录相同的编号方式；mkdir 原子占位，支持同时启动多个 run。"""
    if configuration.run_dir is not None:
        directory = configuration.path("run_dir")
        # 显式 run_dir 必须尚不存在；exist_ok=False 防止覆盖已有实验。
        directory.mkdir(parents=True, exist_ok=False)
        return directory
    base = configuration.path("save_dir")
    base.mkdir(parents=True, exist_ok=True)
    # 调和排序训练独立编号，从 1 开始；AeroDualFlow（method=sde_meanflow）按 AeroDualFlow_1, AeroDualFlow_2 ... 顺序保存。
    is_sde = configuration.method == "sde_meanflow"
    is_tio = configuration.method == "meanflow" and configuration.trajectory_weighting == "harmonic"
    if is_sde:
        prefix = "AeroDualFlow"
    else:
        prefix = "AeroMeanFlowTIO" if is_tio else "AeroMeanFlow" if configuration.method == "meanflow" else "AeroFlow"
    indices = []
    for entry in base.iterdir():
        match = re.fullmatch(rf"{prefix}_(\d+)", entry.name)
        if match:
            indices.append(int(match.group(1)))
    # 删除中间目录不会回填旧编号；TIO/SDE 从 1 开始，历史方法从 0 开始。
    index = max(indices, default=0 if (is_tio or is_sde) else -1) + 1
    while True:
        directory = base / f"{prefix}_{index}"
        try:
            directory.mkdir(exist_ok=False)
            return directory
        except FileExistsError:
            # 另一进程抢先使用了同一编号，只推进编号，不复用或覆盖已有目录。
            index += 1


def state_sha256(state):
    """对有序 tensor 名称、类型、形状及内容计算 SHA，包含非参数 buffers（如 BN）。"""
    digest = hashlib.sha256()
    # 排序保证字典插入顺序不影响哈希；名字、形状、dtype、内容都进入摘要。
    for name, tensor in sorted(state.items()):
        value = tensor.detach().cpu().contiguous()
        digest.update(f"{name}:{value.dtype}:{tuple(value.shape)}".encode())
        digest.update(value.numpy().tobytes())
    return digest.hexdigest()


def cache_inventory(directory):
    """轻量只读审计：metadata/manifest 内容 SHA + npz 名称/大小/mtime。

    不将这项检查宣称为所有 npz 内容的密码学验证；每次读取还会校验 fingerprint。
    """
    directory = Path(directory)
    result = {name: file_sha256(directory / name) for name in ("metadata.yaml", "manifest.json")}
    for split in ("train", "val"):
        count = size = signature = 0
        with os.scandir(directory / split) as entries:
            for entry in entries:
                if entry.is_file() and entry.name.endswith(".npz"):
                    stat = entry.stat()
                    signature ^= int.from_bytes(hashlib.sha256(
                        f"{entry.name}:{stat.st_size}:{stat.st_mtime_ns}".encode()).digest(), "big")
                    count += 1
                    size += stat.st_size
        result[split] = {"count": count, "size": size, "name_size_mtime_sha256": f"{signature:064x}"}
    return result


def atomic_json(path, value):
    """拒绝 NaN/Inf；完整写好临时文件后再替换，避免读到半截 JSON。

    保证正常运行中的原子可见性，不宣称停电后的 fsync 级持久性。
    """
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
    temporary.replace(path)


def copy_checkpoint(source, destination):
    """原子复制完整权重；续训时保留源实验的可用 best。"""
    destination = Path(destination)
    temporary = destination.with_suffix(destination.suffix + ".tmp")
    shutil.copyfile(source, temporary)
    temporary.replace(destination)


def safe_load(path):
    """只读取已知权重格式；不通过 weights_only=False 放开任意 pickle 对象执行。"""
    # 旧正式 Flow checkpoint 包含 TorchVersion；只白名单此已知数据类型。
    with torch.serialization.safe_globals([torch.torch_version.TorchVersion]):
        return torch.load(path, map_location="cpu", weights_only=True)


def _atomic_torch_save(path, artifact, *, overwrite=True):
    """同目录临时文件写完再发布；导出默认用原子不覆盖方式保护已有文件。"""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix=path.name + ".", suffix=".tmp",
                                     delete=False) as stream:
        temporary = Path(stream.name)
    try:
        torch.save(artifact, temporary)
        if overwrite:
            temporary.replace(path)
        else:
            # 相比 exists() 后 replace()，link 在其他进程同时创建目标时也不会覆盖。
            os.link(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _inference_artifact(artifact, source=None):
    """显式字段白名单，防止未来新增训练字段再次膨胀部署文件。"""
    if artifact.get("format") not in ALL_FORMATS:
        raise ValueError("Expected an AERO-Flow training or inference checkpoint")
    configuration = artifact["configuration"]
    method = artifact_method(artifact)
    policy = artifact["policy"]
    if not policy or not all(isinstance(value, torch.Tensor) for value in policy.values()):
        raise ValueError("Checkpoint policy must contain named tensors")
    inference_cfg = {"student_hidden_dim": configuration["student_hidden_dim"],
                     "backbone_mode": configuration.get("backbone_mode", "frozen"),
                     "method": method,
                     "meanflow_time_embed_dim": configuration.get("meanflow_time_embed_dim", 64)}
    if method == "sde_meanflow":
        for key in ("sde_hidden_dim", "sde_lookahead_dt", "sde_rho", "sde_sigma_init",
                    "sde_gain_min", "sde_gain_max", "sde_diffusion_mode", "sde_terminal_mode",
                    "decoupled_critic", "critic_dropout",
                    "output_bound_mode", "output_bound_margin"):
            if key in configuration:
                inference_cfg[key] = configuration[key]
    for key in ("depth_input_mode", "temporal_frames", "temporal_num_heads", "temporal_attention_mode",
                "use_multiscale_depth", "use_spatial_context", "backbone_train_bn"):
        if key in configuration:
            inference_cfg[key] = configuration[key]
    result = {
        "format": (SDE_MEANFLOW_INFERENCE_FORMAT if method == "sde_meanflow" else
                   MEANFLOW_INFERENCE_FORMAT if method == "meanflow" else INFERENCE_FORMAT),
        # 部署只需要还原架构；loss 系数、优化器、训练随机数以及训练期专属 edge_aux_decoder 均不进入推理文件。
        "configuration": inference_cfg,
        "runtime_configuration": copy.deepcopy(artifact["runtime_configuration"]),
        # CPU 张量使部署文件独立于保存时的 CUDA 设备编号；过滤训练期辅助轮廓解码器权重。
        "policy": {name: value.detach().cpu() for name, value in policy.items()
                   if not name.startswith("edge_aux_decoder.")},
        "identity": copy.deepcopy(artifact.get("identity", {})),
        "source": copy.deepcopy(source if source is not None else artifact.get("source", {})),
    }
    if "reference_aero_sha256" in artifact:
        result["reference_aero_sha256"] = artifact["reference_aero_sha256"]
    return result


def save_inference_checkpoint(path, trainer):
    """训练时直接导出当前策略，不读取或序列化逐步 history/优化器状态。"""
    artifact = _inference_artifact({
        "format": training_format(trainer.configuration.method), "configuration": trainer.configuration.to_dict(),
        "runtime_configuration": json.loads(json.dumps(cfg._data)),
        "policy": trainer.policy.state_dict(), "identity": trainer.identity,
        "reference_aero_sha256": trainer.reference_aero_sha256,
    }, source={"global_step": trainer.progress["global_step"], "format": training_format(trainer.configuration.method)})
    _atomic_torch_save(path, artifact)


def export_inference_checkpoint(source, destination, overwrite=False):
    """一次性转换旧训练文件；源文件只读，目标默认拒绝覆盖。"""
    source, destination = Path(source).expanduser().resolve(), Path(destination).expanduser().resolve()
    if source == destination or (destination.exists() and source.samefile(destination)):
        raise ValueError("Inference output must differ from the source checkpoint")
    if destination.exists() and not overwrite:
        raise FileExistsError(f"Output already exists: {destination}; use --overwrite explicitly")
    started = time.perf_counter()
    # 保持同一个已打开文件句柄，best.pt 被训练原子替换时仍读取同一份快照。
    with source.open("rb") as stream:
        source_bytes = os.fstat(stream.fileno()).st_size
        artifact = safe_load(stream)
        load_seconds = time.perf_counter() - started
        stream.seek(0)
        digest = hashlib.sha256()
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    metadata = {"checkpoint": str(source), "checkpoint_sha256": digest.hexdigest(),
                "format": artifact.get("format"),
                "global_step": artifact.get("progress", {}).get(
                    "global_step", artifact.get("source", {}).get("global_step"))}
    inference = _inference_artifact(artifact, source=metadata)
    policy_hash = state_sha256(inference["policy"])
    _atomic_torch_save(destination, inference, overwrite=overwrite)
    # 只重读小文件核对所有策略张量；不需要再次解析大的源 checkpoint。
    exported = safe_load(destination)
    if exported["format"] != inference["format"] or state_sha256(exported["policy"]) != policy_hash:
        raise RuntimeError("Exported policy verification failed")
    return {"source": str(source), "output": str(destination), "source_bytes": source_bytes,
            "output_bytes": destination.stat().st_size, "source_step": metadata["global_step"],
            "policy_sha256": policy_hash, "policy_tensors_identical": True,
            "source_load_seconds": load_seconds, "elapsed_seconds": time.perf_counter() - started}


def load_fm_teacher(policy, path, expected_identity):
    """显式 warm_start 对照专用：只加载纯 FM Teacher，不加载旧 Student/CostHead。"""
    artifact = safe_load(path)
    if artifact.get("phase") != "7.10C-gpu-pure-fm-full":
        raise ValueError("warm_start requires a formal pure-FM Phase 7.10C checkpoint")
    for key in ("aero_checkpoint_sha256", "target_v2_generation_fingerprint_sha256",
                "target_v2_manifest_sha256"):
        if artifact.get("identity", {}).get(key) != expected_identity[key]:
            raise ValueError(f"Teacher checkpoint identity mismatch: {key}")
    policy.flow_head.load_state_dict(artifact["flow_head"], strict=True)
    return {"path": str(Path(path).resolve()), "file_sha256": file_sha256(path),
            "flow_sha256": state_sha256(policy.flow_head.state_dict())}


def load_initial_weights(policy, path, reference_aero_sha256):
    """完整策略作为新实验起点；不读取到 trainer 的优化器、历史、进度或 RNG 中。"""
    artifact = safe_load(path)
    if artifact.get("format") not in ALL_FORMATS:
        raise ValueError("init_checkpoint requires an AERO-Flow e/c Student checkpoint")
    if artifact_method(artifact) != policy.method:
        raise ValueError("Initialization method mismatch")
    if artifact["runtime_configuration"] != json.loads(json.dumps(cfg._data)):
        raise ValueError("Initialization trajectory configuration mismatch")
    valid_refs = {reference_aero_sha256}
    if getattr(policy, "base_aero_sha256", None) is not None:
        valid_refs.add(policy.base_aero_sha256)
    if artifact.get("reference_aero_sha256", reference_aero_sha256) not in valid_refs:
        raise ValueError("Initialization original AERO reference mismatch")
    # 旧 yopo_head 不应被微调；它与建缓存时的原始参考保持一致。
    head = {key[len("aero.yopo_head."):]: value for key, value in artifact["policy"].items()
            if key.startswith("aero.yopo_head.")}
    if state_sha256(head) != state_sha256(policy.aero.yopo_head.state_dict()):
        raise ValueError("Initialization changed the original yopo_head")
    # 允许从单帧 linear 权重热启动多帧/log_metric/edge_aux 模型，并显式打印非严格初始化模块。
    state_to_load = dict(artifact["policy"])
    conv1_key = "aero.image_backbone.cnn.conv1.weight"
    if (conv1_key in state_to_load and conv1_key in policy.state_dict()
            and state_to_load[conv1_key].shape[1] == 1
            and policy.state_dict()[conv1_key].shape[1] == 3):
        state_to_load[conv1_key] = state_to_load[conv1_key].repeat(1, 3, 1, 1) / 3.0
    # 剔除目标模型不存在的辅助解码器键
    if getattr(policy, "edge_aux_decoder", None) is None:
        state_to_load = {k: v for k, v in state_to_load.items() if not k.startswith("edge_aux_decoder.")}
    incompatible = policy.load_state_dict(state_to_load, strict=False)
    allowed_missing_prefixes = ("temporal_memory.", "edge_aux_decoder.")
    bad_missing = [k for k in incompatible.missing_keys if not k.startswith(allowed_missing_prefixes)]
    if bad_missing or incompatible.unexpected_keys:
        raise RuntimeError(
            f"Initialization weight mismatch: missing={bad_missing}, unexpected={incompatible.unexpected_keys}"
        )
    if incompatible.missing_keys:
        print(f"[init_checkpoint] Newly initialized modules ({len(incompatible.missing_keys)} tensors): "
              f"{sorted({k.split('.')[0] for k in incompatible.missing_keys})}", flush=True)
    return {"path": str(Path(path).resolve()), "file_sha256": file_sha256(path),
            "source_step": artifact.get("progress", {}).get(
                "global_step", artifact.get("source", {}).get("global_step")),
            "identity": artifact.get("identity", {})}


def save_checkpoint(path, trainer):
    """存策略、现有 Adam、训练位置及 RNG；MeanFlow 不保存 Teacher/Teacher Adam。"""
    artifact = {
        "format": training_format(trainer.configuration.method), "configuration": trainer.configuration.to_dict(),
        # 转成普通 Python 类型，避免旧 YAML 的 ScalarFloat 进入 pickle。
        "runtime_configuration": json.loads(json.dumps(cfg._data)),
        # state_dict 包含参数和 buffer；即使 AERO 不训练，也会存入完整推理模型中。
        "identity": trainer.identity, "policy": trainer.policy.state_dict(),
        # MeanFlow 只有一个 Adam（可含 head/主干两个参数组）；旧路径另存 Teacher Adam。
        # 仅加载网络无法恢复 Adam 动量，所以 init_checkpoint 与 resume 含义不同。
        **({"optimizer_flow": trainer.optimizer_flow.state_dict()} if trainer.optimizer_flow is not None else {}),
        "optimizer_student": trainer.optimizer_student.state_dict(),
        **({"ema_params": {k: v.detach().cpu() for k, v in trainer.ema_params.items()}}
           if getattr(trainer, "ema_params", None) is not None else {}),
        "progress": trainer.progress, "best_selected_cost": trainer.best_selected_cost,
        # history 只用于诊断，已有独立 JSON；续训的优化器/RNG/样本位置不依赖它。
        # 新目录从恢复点记录本次日志，旧目录日志保留，不把几十万条历史重复打包。
        "best_checkpoint": trainer.best_checkpoint, "history_scope": "current_run",
        "frozen_sha256": trainer.frozen_sha256,
        "reference_aero_sha256": trainer.reference_aero_sha256,
        "initialization_source": trainer.initialization_source,
        # meanflow_rng: 缓存目标/epsilon/t；student_rng: t=1 的候选噪声。
        # 两者都要恢复；验证使用单独 RNG，不改变这里保存的序列。
        ("meanflow_rng" if trainer.configuration.method in ("meanflow", "sde_meanflow") else "fm_rng"): trainer.fm_generator.get_state(),
        **({"sde_rng": trainer.sde_generator.get_state()} if getattr(trainer, "sde_generator", None) is not None else {}),
        "student_rng": trainer.student_generator.get_state(),
        "torch_rng": torch.get_rng_state(),
        "cuda_rng": torch.cuda.get_rng_state_all() if trainer.device.type == "cuda" else [],
    }
    _atomic_torch_save(path, artifact)


def load_checkpoint(path, trainer):
    """先验证数据/配置/冻结参数身份，再恢复状态；不静默改变 loss 或训练采样。

    epochs 可以增加；batch_size、学习率、K、目标权重等必须与原 run 一致。
    恢复测试保证受控 CPU 环境下下一步一致，不承诺 CUDA ESDF 反传逐位确定。
    """
    artifact = safe_load(path)
    if artifact.get("format") in (INFERENCE_FORMAT, MEANFLOW_INFERENCE_FORMAT, SDE_MEANFLOW_INFERENCE_FORMAT):
        raise ValueError("Inference checkpoint cannot resume training: optimizer/RNG/progress are absent; "
                         "use a full best.pt/epochN.pth/final.pt, or --init-checkpoint for a new run")
    if artifact.get("format") != training_format(trainer.configuration.method):
        raise ValueError("Not an AERO-Flow e/c Student checkpoint")
    artifact_method(artifact)
    # 路径相同不等于内容相同：此处对比数据、冻结表示和诊断噪声的身份摘要。
    if artifact["identity"] != trainer.identity:
        raise ValueError("Resume dataset/representation/diagnostics identity mismatch")
    if artifact["runtime_configuration"] != json.loads(json.dumps(cfg._data)):
        raise ValueError("Resume trajectory/architecture configuration mismatch")
    # 允许延长训练、改变日志位置和 worker 数；不静默更换目标函数或采样设置。
    # 白名单内配置可以续训时改变；白名单外字段必须与原 checkpoint 相同。
    # 改 K、学习率、loss 权重或 backbone_mode 应以 --init-checkpoint 启动新实验。
    # init 仍要求同方法且参数形状匹配；改 hidden_dim/time_embed_dim 不能直接严格加载旧 head。
    mutable = {"epochs", "run_dir", "save_dir", "progress_bar", "num_workers", "log_interval", "eval_interval",
               "save_interval", "gradient_interval", "max_updates", "flow_checkpoint", "initialization", "init_checkpoint"}
    # 兼容接入 W&B 之前的 checkpoint；日志设置改变不影响训练语义。
    mutable.update(key for key in trainer.configuration.to_dict() if key.startswith("wandb_"))
    old_defaults = {"backbone_mode": "frozen", "backbone_lr": 1e-5,
                    "trajectory_weighting": "softmin",
                    "method": "distill", "lambda_mf": 1.0, "meanflow_time_embed_dim": 64,
                    "meanflow_time_steps": 0, "meanflow_adaptive_power": 0.2, "meanflow_epsilon": 1e-4,
                    "sde_hidden_dim": 128, "sde_lookahead_dt": 0.10, "sde_rho": 1.0,
                    "sde_sigma_init": 1.0, "sde_gain_min": 0.1, "sde_gain_max": 3.0,
                    "sde_beta": 0.2, "sde_diffusion_mode": "learned", "sde_terminal_mode": "jvp",
                    "sde_cost_quantile": 0.5, "sde_cost_drift_weight": 0.5, "sde_cost_diff_weight": 0.5,
                    "sde_anchor_noise_std": 0.0,
                    "sde_anchor_noise_prob": 0.5 if artifact["configuration"].get("sde_anchor_noise_std", 0.0) == 0.0 else 1.0,
                    "sde_anchor_decay": 0.0,
                    "lambda_sde_drift": 1.0,
                    "lambda_sde_diff": 0.2, "lambda_sde_follow": 0.5,
                    "lambda_disp": 0.0, "disp_tau": 0.5,
                    "vertical_goal_weight": 0.0, "vertical_goal_deadzone_m": 0.0, "lambda_oor": 0.0, "oor_margin": 0.95,
                    "lr_schedule": "constant", "lr_min_ratio": 0.05, "lr_warmup_steps": 0, "ema_decay": 0.0,
                    "weight_decay": 0.0, "critic_dropout": 0.0, "best_selection_metric": "selected_true_cost",
                    "depth_input_mode": "linear", "lambda_edge_aux": 0.0, "edge_aux_sobel_weight": 1.0,
                    "temporal_frames": 1, "temporal_num_heads": 4,
                    "temporal_attention_mode": "pixel", "sequence_min_speed_mps": 0.0,
                    "temporal_history_dropout": 0.2, "sequence_dataset_dir": "",
                    "output_bound_mode": "none", "output_bound_margin": 0.80,
                    "safety_cost_scale": 1.0, "use_group_dro": False,
                    "dro_step_size": 0.05, "dro_num_groups": 4, "dro_min_weight": 0.05,
                    "online_state_randomization": False, "online_state_prob": 0.85}
    for key, value in trainer.configuration.to_dict().items():
        if key not in mutable and artifact["configuration"].get(key, old_defaults.get(key)) != value:
            raise ValueError(f"Resume configuration mismatch: {key}")
    frozen = {key[len("aero."):]: value for key, value in artifact["policy"].items()
              if key.startswith("aero.")}
    frozen_hash = state_sha256(trainer.policy.frozen_aero_state(frozen))
    if frozen_hash != artifact["frozen_sha256"]:
        raise ValueError("Resume checkpoint modified the frozen AERO modules")
    if not artifact.get("initialization_source") and frozen_hash != trainer.frozen_sha256:
        raise ValueError("Resume checkpoint changed the frozen AERO reference")
    if artifact.get("reference_aero_sha256", trainer.reference_aero_sha256) != trainer.reference_aero_sha256:
        raise ValueError("Resume original AERO reference mismatch")
    # 以其他完整策略初始化过的实验，即使当前全冻结，也需要原始 AERO 独立对照。
    if artifact.get("initialization_source") and trainer.reference_aero is None:
        trainer.reference_aero = copy.deepcopy(trainer.policy.aero).requires_grad_(False).eval()
    trainer.policy.load_state_dict(artifact["policy"], strict=True)
    trainer.frozen_sha256 = frozen_hash
    trainer.initialization_source = artifact.get("initialization_source")
    if trainer.optimizer_flow is not None:
        trainer.optimizer_flow.load_state_dict(artifact["optimizer_flow"])
    trainer.optimizer_student.load_state_dict(artifact["optimizer_student"])
    if getattr(trainer, "ema_params", None) is not None and "ema_params" in artifact:
        trainer.ema_params = {
            k: v.to(device=trainer.device, dtype=trainer.ema_params[k].dtype)
            for k, v in artifact["ema_params"].items() if k in trainer.ema_params
        }
    # safe_load 先放 CPU；load_state_dict 负责参数复制/优化器状态迁移，RNG 状态保持 ByteTensor。
    # 恢复 RNG 状态是接着之前的序列往下抽样，不是重新 manual_seed 从序列开头抽。
    trainer.fm_generator.set_state(artifact["meanflow_rng" if trainer.configuration.method in ("meanflow", "sde_meanflow") else "fm_rng"])
    if getattr(trainer, "sde_generator", None) is not None and "sde_rng" in artifact:
        trainer.sde_generator.set_state(artifact["sde_rng"])
    trainer.student_generator.set_state(artifact["student_rng"])
    torch.set_rng_state(artifact["torch_rng"])
    if trainer.device.type == "cuda":
        torch.cuda.set_rng_state_all(artifact["cuda_rng"])
    # 同时恢复样本位置，才不会重复/漏掉当前 epoch 中已经训练的观测。
    trainer.progress = artifact["progress"]
    trainer.best_selected_cost = artifact["best_selected_cost"]
    trainer.best_checkpoint = artifact["best_checkpoint"]
    if trainer.best_checkpoint:
        # 整个 run 目录移动/复制后，优先定位同目录内的 best。
        sibling = Path(path).resolve().parent / Path(trainer.best_checkpoint).name
        if sibling.is_file():
            trainer.best_checkpoint = str(sibling)
        if Path(trainer.best_checkpoint).name == "best.pt":
            # best.pt 会覆盖更新：恢复旧 epoch 时不能带入未来的 best 权重，
            # 也不能将旧的 best 分数配给另一份模型。优化器/RNG/进度仍照常恢复，
            # 仅在历史 best 已不可获得时，由训练入口的首次验证重新建立 best。
            best = safe_load(trainer.best_checkpoint) if Path(trainer.best_checkpoint).is_file() else None
            if (best is None
                    or best["progress"]["global_step"] > trainer.progress["global_step"]
                    or best["best_selected_cost"] != trainer.best_selected_cost):
                print("原 best.pt 已更新或缺失；将从恢复点重新记录本次续训的 best。", flush=True)
                trainer.best_checkpoint = None
                trainer.best_selected_cost = None
    # 兼容旧完整文件；新快照无需依赖源日志存在即可精确继续数值训练。
    trainer.history = artifact.get("history", {"training": [], "evaluation": [], "gradient_conflict": []})
    trainer.history_scope = "includes_source_checkpoint" if "history" in artifact else "current_run"
    trainer.policy.train()
    return artifact
