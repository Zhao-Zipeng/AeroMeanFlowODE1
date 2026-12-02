"""AERO-MeanFlow / 原 AERO-Flow 共用训练配置；不修改原 AERO 的 traj_opt.yaml。

训练超参数属于本文件/YAML；物理尺度、代价定义和 Teacher 架构仍来自 traj_opt.yaml。
优先级：类默认值 < YAML < 显式 CLI 覆盖值，最后统一 validate。
validate 只检查配置契约，不加载 checkpoint、数据或验证 CUDA 是否可用。
MeanFlow 应加载 aero_meanflow.yaml；这里的 method 默认值仍为 distill，以兼容旧实验。
所有 dataclass 字段自动成为 CLI 参数，例如 backbone_lr -> --backbone-lr。
"""

from dataclasses import asdict, dataclass, fields
import math
from pathlib import Path

from ruamel.yaml import YAML


ROOT = Path(__file__).resolve().parents[1]


@dataclass
class AeroFlowConfig:
    """单次实验配置；实际生效的完整内容会写入 run/configuration.json。"""
    # 默认从头训练 Flow/Student；AERO 来源同时定义缓存目标和原始基线的身份。
    # warm_start 仅用于显式对照实验，必须由使用者提供 Flow checkpoint。
    # 输入文件：AERO 权重必须匹配生成 Target V2 缓存时的权重，不能随意替换。
    aero_checkpoint: str = "saved/YopoDROMoE_27/epoch150.pth"
    method: str = "distill"  # distill 保留原路径；meanflow 为单网络直接训练
    lambda_mf: float = 1.0  # MeanFlow identity 的外层权重；旧 distill 分支不使用
    meanflow_time_embed_dim: int = 64  # 流时间编码宽度，偶数且 >=2；改变它会改变权重形状
    meanflow_time_steps: int = 0  # 0: 连续 U[0,1)；正数 N: {1/N,...,1}
    meanflow_adaptive_power: float = 0.2  # 自适应权重 (MSE+epsilon)^(-power)，0 关闭加权
    meanflow_epsilon: float = 1e-4  # 防止自适应权重在小误差附近发散；不是噪声标准差
    flow_checkpoint: str | None = None  # 仅旧 Teacher warm_start 使用；MeanFlow 必须为 null
    initialization: str = "aero_only"  # 原 AERO 初始化表征；新 head 按架构规则初始化
    # 同方法完整/推理权重用于新实验初始化；不恢复 optimizer/history，也不是 --resume。
    # 此路径不会改变 aero_checkpoint 所记录的原 AERO 参考和缓存目标来源。
    init_checkpoint: str | None = None
    cache_dir: str = "flow_targets_v2_full"  # 冻结的加权目标缓存，不在训练中重新生成
    diagnostic_dir: str = "outputs/flow_phase7_10B"  # 固定诊断样本清单及噪声，验证时只读
    save_dir: str = "saved"  # harmonic: AeroMeanFlowTIO_1 起；softmin: AeroMeanFlow_N；distill: AeroFlow_N
    run_dir: str | None = None  # 可选：显式指定一个尚不存在的完整 run 目录
    device: str = "cuda:0"  # 正式训练只支持 CUDA；CPU 仅供注入解析代价的测试
    seed: int = 42  # 初始化/epoch 排列种子，不替换缓存 observation_seed
    epochs: int = 5  # 续训也表示总轮数，不是额外增加的轮数
    batch_size: int = 64  # 观测数量；实际轨迹候选数量是 B * 15 * K
    num_workers: int = 4  # 调试 __getitem__ 可设 0，让异常在主进程直接显示
    flow_lr: float = 1e-4  # 仅旧 Teacher Adam 使用；MeanFlow 不使用此学习率
    student_lr: float = 3e-4  # MeanFlow head（旧分支为 Student）的 Adam 学习率；无 scheduler
    # MeanFlow 三项联合 loss 可更新选定表征层；旧 FM 只更新 Teacher head。
    # frozen 保持旧行为；partial/full 的具体可训练层由网络定义，BN 统计保持固定。
    backbone_mode: str = "frozen"  # 类默认；实际 YAML/CLI 可覆盖为 partial 或 full
    backbone_lr: float = 1e-5  # 同一个 Adam 中解冻主干参数组的学习率；冻结时没有该组
    student_hidden_dim: int = 256  # MeanFlow/Student 三层共享 MLP 的宽度，不是 AERO 图像特征维数
    k_train: int = 4  # 每个方向的 t=1 规划候选数；MF 分布监督每个方向另外只抽一个目标
    k_eval: int = 8  # 评估候选数；从固定噪声取前缀，超过源数量时确定性补充
    euler_steps: int = 4  # 仅旧 Teacher 的 Euler 步数；MeanFlow 不执行积分
    # 均为初始实验值，不宣称经过新 Student 架构的调参验证。
    # 三个外层项：meanflow 用 lambda_mf*MF，distill 用 lambda_distill*蒸馏，
    # 二者均再加 trajectory_weight*轨迹 + score_weight*评分系统。
    # 评分系统内部还含 lambda_rank / lambda_safe / lambda_safe_rank，属于第二层权重。
    lambda_distill: float = 1.0  # 仅旧 Student 蒸馏使用，MeanFlow 忽略
    trajectory_weight: float = 1.0  # 对生成终端的真实轨迹成本求导；不使用预测 c 代替
    trajectory_weighting: str = "softmin"  # 旧配置保持 SoftMin；MeanFlow YAML 启用 harmonic
    score_weight: float = 1.0  # 评分回归/排序系统的总系数，内部权重见下方
    lambda_rank: float = 0.1  # 总成本排序在 score_system 内的系数
    lambda_safe: float = 0.5  # 安全预测回归系数，不是 YOPOLoss 的避障权重 wc
    lambda_safe_rank: float = 0.1  # 安全预测排序系数
    tau_plan: float = 0.2  # 仅 trajectory_weighting=softmin 使用；harmonic 无规划温度
    tau_rank: float = 0.2  # 每个观测的全部 15*K 总成本排序温度
    tau_safe: float = 0.2  # 每个观测的全部 15*K 安全成本排序温度
    log_interval: int = 100  # 以下 interval 单位均为 iteration/global_step，不是 epoch
    eval_interval: int = 1000  # 固定 train 400 / val 200，非全量验证
    save_interval: int = 5000  # 当前仅定期写日志；step 快照已暂停，epoch 每 20 轮保存
    gradient_interval: int = 1000  # 独立诊断 MF（旧路径为蒸馏）与轨迹梯度是否冲突
    gradient_batch_size: int = 2  # 梯度诊断观测数，减小可节约显存
    progress_bar: bool = True  # 终端显示总训练/epoch/验证进度与 ETA
    # W&B 默认在线记录；无网络机器显式选择 offline，单元测试使用 disabled。
    wandb_project: str = "AERO-Flow"  # MeanFlow YAML 覆盖为 AERO-MeanFlow
    wandb_entity: str | None = None  # W&B 账号/团队空间
    wandb_run_name: str | None = None  # null 则用自动创建的实验目录名
    wandb_group: str | None = None  # 把不同种子/参数的实验归入同一对照组
    wandb_mode: str = "online"  # offline 仅本地缓存；disabled 不启动 SDK
    wandb_log_interval: int = 10  # 训练曲线窗口长度，按样本数加权平均，不是只取末批
    # 0 表示不截断；用于 GPU smoke，不允许将完整训练自动降级为 CPU。
    max_updates: int = 0  # 全局总步数上限；续训时不是追加步数

    def validate(self):
        """尽早拒绝含糊初始化、非有限权重和会写入只读输入目录的路径。"""
        if self.method not in ("distill", "meanflow"):
            raise ValueError("method must be distill or meanflow")
        if self.trajectory_weighting not in ("softmin", "harmonic"):
            raise ValueError("trajectory_weighting must be softmin or harmonic")
        if self.trajectory_weighting == "harmonic" and self.method != "meanflow":
            raise ValueError("harmonic trajectory_weighting requires method=meanflow")
        if self.method == "meanflow" and self.initialization == "warm_start":
            raise ValueError("MeanFlow has no FM Teacher; warm_start is not supported")
        if self.initialization not in ("warm_start", "aero_only"):
            raise ValueError("initialization must be warm_start or aero_only")
        if self.init_checkpoint is not None:
            if not isinstance(self.init_checkpoint, str) or not self.init_checkpoint.strip():
                raise ValueError("init_checkpoint must be a non-empty path or null")
            if self.initialization == "warm_start" or self.flow_checkpoint is not None:
                raise ValueError("init_checkpoint cannot be combined with warm_start or flow_checkpoint")
        if self.initialization == "warm_start" and not self.flow_checkpoint:
            raise ValueError("warm_start requires an explicit flow_checkpoint")
        if self.initialization == "aero_only" and self.flow_checkpoint is not None:
            raise ValueError("aero_only trains Flow from scratch; flow_checkpoint must be null")
        if self.backbone_mode not in ("frozen", "partial", "full"):
            raise ValueError("backbone_mode must be frozen, partial or full")
        if self.wandb_mode not in ("online", "offline", "disabled"):
            raise ValueError("wandb_mode must be online, offline or disabled")
        if not isinstance(self.progress_bar, bool):
            raise ValueError("progress_bar must be true or false")
        if not isinstance(self.wandb_project, str) or not self.wandb_project.strip():
            raise ValueError("wandb_project must be a non-empty string")
        positive_ints = ("epochs", "batch_size", "student_hidden_dim", "k_train", "k_eval",
                         "euler_steps", "log_interval", "eval_interval", "save_interval",
                         "gradient_interval", "gradient_batch_size", "wandb_log_interval",
                         "meanflow_time_embed_dim")
        # bool 是 Python 的 int 子类，因此先拒绝 bool，避免把 true 误当作 K=1。
        for key in positive_ints + ("num_workers", "max_updates", "seed", "meanflow_time_steps"):
            value = getattr(self, key)
            minimum = 1 if key in positive_ints else 0
            if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
                raise ValueError(f"{key} must be an integer >= {minimum}")
        if self.meanflow_time_embed_dim < 2 or self.meanflow_time_embed_dim % 2:
            raise ValueError("meanflow_time_embed_dim must be even and >= 2")
        # main 使用 np.random.seed，不能接受 torch 虽支持、但 NumPy 不支持的超大 seed。
        if self.seed >= 2 ** 32:
            raise ValueError("seed must be < 2**32 for NumPy initialization")
        for key in ("flow_lr", "student_lr", "backbone_lr", "lambda_distill", "trajectory_weight",
                    "score_weight", "lambda_rank", "lambda_safe", "lambda_safe_rank",
                    "tau_plan", "tau_rank", "tau_safe", "lambda_mf",
                    "meanflow_adaptive_power", "meanflow_epsilon"):
            value = float(getattr(self, key))
            if not math.isfinite(value) or value < 0:
                raise ValueError(f"Invalid {key}: {value}")
            setattr(self, key, value)
        for key in ("flow_lr", "student_lr", "backbone_lr", "tau_plan", "tau_rank", "tau_safe", "meanflow_epsilon"):
            if getattr(self, key) <= 0:
                raise ValueError(f"{key} must be positive")
        # 输出目录检查在这里完成，防止日志/新权重写进训练输入目录。
        destination = self.path("run_dir" if self.run_dir is not None else "save_dir").resolve()
        protected = [self.path("cache_dir"), self.path("diagnostic_dir"),
                     self.path("aero_checkpoint").parent]
        if self.flow_checkpoint is not None:
            protected.append(self.path("flow_checkpoint").parent)
        if self.init_checkpoint is not None:
            protected.append(self.path("init_checkpoint").parent)
        if any(destination == path.resolve() or path.resolve() in destination.parents for path in protected):
            raise ValueError("run_dir must be outside read-only caches and source checkpoint directories")
        return self

    def path(self, name):
        """数据/权重/输出相对路径锚定仓库根目录，不随终端当前目录改变。"""
        value = getattr(self, name)
        if value is None:
            raise ValueError(f"No path configured for {name}")
        path = Path(value).expanduser()
        return path if path.is_absolute() else ROOT / path

    def to_dict(self):
        """转成普通字典，供 JSON、W&B 和 checkpoint 保存实验设置。"""
        return asdict(self)

    @classmethod
    def from_yaml(cls, path, overrides=None):
        """加载并合并后只校验一次；不把 []、false、0 等误当成空配置。"""
        with Path(path).open(encoding="utf-8") as stream:
            values = YAML(typ="safe").load(stream)
        if values is None:
            values = {}
        if not isinstance(values, dict):
            raise ValueError("Configuration must be a mapping")
        # 字典解包时右侧同名键覆盖左侧：命令行显式值 > YAML；缺失项由 dataclass 默认值补齐。
        values = {**values, **(overrides or {})}
        # 键名拼错直接报错，避免参数看起来修改了、实际却没有生效。
        unknown = set(values) - {field.name for field in fields(cls)}
        if unknown:
            raise ValueError(f"Unknown AERO-Flow configuration: {sorted(unknown)}")
        return cls(**values).validate()
