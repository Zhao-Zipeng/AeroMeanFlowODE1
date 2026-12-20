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
    method: str = "distill"  # distill 保留原路径；meanflow 为单网络直接训练；sde_meanflow 为 Action-Local SDE 引导生成
    lambda_mf: float = 1.0  # MeanFlow identity（或 SDE 0-JVP 端点回归）的外层权重；旧 distill 分支不使用
    meanflow_time_embed_dim: int = 64  # 流时间编码宽度，偶数且 >=2；改变它会改变权重形状
    meanflow_time_steps: int = 0  # 0: 连续 U[0,1)；正数 N: {1/N,...,1}
    meanflow_adaptive_power: float = 0.2  # 自适应权重 (MSE+epsilon)^(-power)，0 关闭加权
    meanflow_epsilon: float = 1e-4  # 防止自适应权重在小误差附近发散；不是噪声标准差
    # Action-Local SDE 引导生成配置（仅 method=sde_meanflow 生效，不影响旧实验）
    sde_hidden_dim: int = 128  # SDE 漂移与扩散头宽度
    sde_lookahead_dt: float = 0.10  # 物理前视时长（秒），用于早段参考加速度提议
    sde_rho: float = 1.0  # 漂移步长权限因子（SDE_Policy Eq. 4）
    sde_sigma_init: float = 1.0  # 初始有效扩散尺度（m/s^2，即 sigma_psi * sqrt(dt)）
    sde_gain_min: float = 0.1  # 有界扩散增益下界 G_min
    sde_gain_max: float = 3.0  # 有界扩散增益上界 G_max
    sde_beta: float = 0.2  # 熵障系数 beta in [0, 1)；0 退化为无正则 NLL
    sde_diffusion_mode: str = "learned"  # zero: 仅漂移；fixed: 固定扩散；learned: 状态自适应扩散
    sde_terminal_mode: str = "jvp"  # jvp: 条件 MeanFlow+JVP；zero_jvp: Action-Local 0-JVP 端点回归
    sde_cost_quantile: float = 0.5  # 在线真实代价正优势分位阈值 q
    sde_cost_drift_weight: float = 0.5  # 在线代价优势漂移项相对离线漂移项的系数
    sde_cost_diff_weight: float = 0.5  # L_diff 中在线代价残差与离线多目标残差的混合比例
    sde_anchor_noise_std: float = 0.0  # 可选训练期锚点收缩扰动标准差（m/s^2，Prop. 4.1 / ODE Eq. 7）
    sde_anchor_noise_prob: float = 0.5  # 锚点收缩扰动概率 p in [0, 1]；未扰动样本保持干净流形并校准 L_diff_off
    sde_anchor_decay: float = 0.0  # 锚点扰动几何衰减率 rho in [0, 1)；0 为一步拉回，>0 为柔和收缩
    lambda_sde_drift: float = 1.0  # L_drift 外层权重
    lambda_sde_diff: float = 0.2  # 熵障扩散校准 L_diff 外层权重
    lambda_sde_follow: float = 0.5  # 早段动作跟随损失 L_follow 外层权重
    lambda_disp: float = 0.0  # >0 时启用 Diffuse-and-Disperse (Wang & He 2025) 隐层分散正则（零推理开销）
    disp_tau: float = 0.5  # Dispersive Loss InfoNCE-L2 温度 tau > 0
    vertical_goal_weight: float = 0.0  # >0 时对终点世界系高度偏离 goal_z 施加常驻 Smooth-L1 惩罚（堵死爬天捷径）
    vertical_goal_deadzone_m: float = 0.0  # >0 时在 |end_z - goal_z| <= deadzone 内零惩罚（释放 3D 越障同时堵死爬天）
    safety_cost_scale: float = 1.0  # >1 时放大 YOPOLoss 的可微 ESDF 安全代价（同时作用于轨迹梯度与评分标签，默认 1.0 完全兼容）
    output_bound_mode: str = "none"  # none: 保持旧无界输出+clamp；soft_tanh: C^2 光滑有界映射消除 89% 边界死梯度
    output_bound_margin: float = 0.80  # soft_tanh 恒等区间边界 m in (0, 1)
    use_group_dro: bool = False  # True 时启用按环境 (cave/forest/pillar/wall) 动态加权的 Group-DRO
    dro_step_size: float = 0.01  # Group-DRO 指数梯度步长 eta
    dro_num_groups: int = 4  # 环境分组数（默认 4）
    dro_min_weight: float = 0.05  # Group-DRO 最小环境权重下限（防止简单环境坍缩为 0）
    online_state_randomization: bool = False  # True 时对在线 ESDF 轨迹与 Critic 分支每步重新随机采样 (v,a,goal)，消除静态缓存过拟合
    online_state_prob: float = 0.85  # 在线分支使用重新随机采样的 (v,a,goal) 的样本比例，位于 [0, 1]
    lambda_oor: float = 0.0  # >0 时对 |e| > oor_margin 施加软越界二次惩罚（消除 clamp(-1,1) 死梯度）
    oor_margin: float = 0.95  # 软越界正则内边距，位于 (0, 1]
    # AeroDualFlow 表征升级（默认关闭以 100% 兼容历史单帧实验与权重）
    depth_input_mode: str = "linear"  # linear: 原单通道线性深度；log_metric: 3 通道对数度量深度
    backbone_train_bn: bool = False  # True 时允许解冻的视觉主干在训练期更新 BN 统计量以适配新深度输入
    use_multiscale_depth: bool = False  # True 时从 ResNet layer2/layer3 回流 Max+Avg 多尺度近障特征
    use_spatial_context: bool = False  # True 时在 fusion_moe 后启用 15-token 空间自注意力交互
    decoupled_critic: bool = False  # True 时将评分头拆为独立 TrajectoryCriticHead（输入物理终点+3中途点）
    critic_dropout: float = 0.0  # TrajectoryCriticHead 隐层 Dropout 概率（0.0 保持旧行为）
    depth_noise_std: float = 0.0  # 训练期输入深度高斯测量噪声标准差（归一化深度空间，真实代价仍用干净值）
    depth_dropout_prob: float = 0.0  # 训练期输入深度随机丢点概率（模拟细杆/深度空洞闪烁）
    state_vel_noise_std: float = 0.0  # 训练期输入速度观测高斯噪声标准差（m/s）
    lambda_edge_aux: float = 0.0  # >0 时启用训练期 Edge-Aware 轮廓辅助重建损失（部署零开销）
    edge_aux_sobel_weight: float = 1.0  # 轮廓辅助重建中 Sobel 梯度 L1 项相对 MSE 项的权重
    temporal_frames: int = 1  # 1: 纯单帧；>1: 启用 PoseAwareTemporalMemory 位姿感知多帧记忆
    temporal_num_heads: int = 4  # 位姿感知 Cross-Attention 头数
    temporal_attention_mode: str = "pixel"  # pixel: 旧版原位1D注意力；spatiotemporal: Multi-Frame 2.0 全时空15->60注意力
    temporal_history_dropout: float = 0.2  # 训练期随机丢弃历史帧概率（防多帧因果混淆）
    temporal_only: bool = False  # True 时冻结热启底座（主干/多尺度/空间注意力/生成头/评分头），仅训练 temporal_memory 残差适配器
    sequence_min_speed_mps: float = 0.0  # >0 时在序列训练集中过滤低速/悬停刹车帧（|v| < 阈值）
    sequence_dataset_dir: str = ""  # 非空时使用 AeroFlowSequenceData 读取序列数据集（如 YOPO_Sequence_Dataset）
    flow_checkpoint: str | None = None  # 仅旧 Teacher warm_start 使用；MeanFlow 必须为 null
    initialization: str = "aero_only"  # 原 AERO 初始化表征；新 head 按架构规则初始化
    # 同方法完整/推理权重用于新实验初始化；不恢复 optimizer/history，也不是 --resume。
    # 此路径不会改变 aero_checkpoint 所记录的原 AERO 参考和缓存目标来源。
    init_checkpoint: str | None = None
    cache_dir: str = "flow_targets_v2_full"  # 冻结的加权目标缓存，不在训练中重新生成
    diagnostic_dir: str = "outputs/flow_phase7_10B"  # 固定诊断样本清单及噪声，验证时只读
    save_dir: str = "saved"  # sde_meanflow: AeroDualFlow_1 起；harmonic: AeroMeanFlowTIO_1 起；softmin: AeroMeanFlow_N；distill: AeroFlow_N
    run_dir: str | None = None  # 可选：显式指定一个尚不存在的完整 run 目录
    device: str = "cuda:0"  # 正式训练只支持 CUDA；CPU 仅供注入解析代价的测试
    seed: int = 42  # 初始化/epoch 排列种子，不替换缓存 observation_seed
    epochs: int = 5  # 续训也表示总轮数，不是额外增加的轮数
    batch_size: int = 64  # 观测数量；实际轨迹候选数量是 B * 15 * K
    num_workers: int = 4  # 调试 __getitem__ 可设 0，让异常在主进程直接显示
    flow_lr: float = 1e-4  # 仅旧 Teacher Adam 使用；MeanFlow 不使用此学习率
    student_lr: float = 3e-4  # MeanFlow head（旧分支为 Student）的 Adam/AdamW 学习率
    weight_decay: float = 0.0  # >0 时 student 优化器切换为 AdamW 并施加权重衰减（0.0 保持原 Adam）
    lr_schedule: str = "constant"  # constant: 保持旧行为；cosine: 带可选 warmup 的余弦退火
    lr_min_ratio: float = 0.05  # cosine 退火末期学习率比例，位于 (0, 1]
    lr_warmup_steps: int = 0  # cosine 线性预热步数（>= 0）
    ema_decay: float = 0.0  # 0: 关闭；(0, 1): 维护可训练参数 EMA 并在验证与推理导出时使用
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
    score_underestimate_weight: float = 1.0  # >1 时对 pred < target（低估轨迹/安全代价）施加非对称加权，抑制 120 候选乐观偏置
    lambda_rank: float = 0.1  # 总成本排序在 score_system 内的系数
    lambda_safe: float = 0.5  # 安全预测回归系数，不是 YOPOLoss 的避障权重 wc
    lambda_safe_rank: float = 0.1  # 安全预测排序系数
    tau_plan: float = 0.2  # 仅 trajectory_weighting=softmin 使用；harmonic 无规划温度
    tau_rank: float = 0.2  # 每个观测的全部 15*K 总成本排序温度
    tau_safe: float = 0.2  # 每个观测的全部 15*K 安全成本排序温度
    log_interval: int = 100  # 以下 interval 单位均为 iteration/global_step，不是 epoch
    eval_interval: int = 1000  # 固定 train 400 / val 200，非全量验证
    best_selection_metric: str = "selected_true_cost"  # selected_true_cost: 旧规则；safety_score_guarded: 联合防评分过拟合与乐观偏置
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
        if self.method not in ("distill", "meanflow", "sde_meanflow"):
            raise ValueError("method must be distill, meanflow or sde_meanflow")
        if self.trajectory_weighting not in ("softmin", "harmonic"):
            raise ValueError("trajectory_weighting must be softmin or harmonic")
        if self.trajectory_weighting == "harmonic" and self.method not in ("meanflow", "sde_meanflow"):
            raise ValueError("harmonic trajectory_weighting requires method=meanflow or sde_meanflow")
        if self.method in ("meanflow", "sde_meanflow") and self.initialization == "warm_start":
            raise ValueError("MeanFlow/SDE-MeanFlow has no FM Teacher; warm_start is not supported")
        if self.sde_diffusion_mode not in ("zero", "fixed", "learned"):
            raise ValueError("sde_diffusion_mode must be zero, fixed or learned")
        if self.sde_terminal_mode not in ("jvp", "zero_jvp"):
            raise ValueError("sde_terminal_mode must be jvp or zero_jvp")
        if self.output_bound_mode not in ("none", "soft_tanh"):
            raise ValueError("output_bound_mode must be none or soft_tanh")
        if self.depth_input_mode not in ("linear", "log_metric"):
            raise ValueError("depth_input_mode must be linear or log_metric")
        if self.temporal_attention_mode not in ("pixel", "spatiotemporal"):
            raise ValueError("temporal_attention_mode must be pixel or spatiotemporal")
        if self.depth_input_mode == "log_metric" and self.backbone_mode == "frozen" and self.init_checkpoint is None:
            raise ValueError("depth_input_mode=log_metric requires backbone_mode=partial or full (unless init_checkpoint is provided)")
        for flag in ("backbone_train_bn", "use_multiscale_depth", "use_spatial_context",
                     "decoupled_critic", "temporal_only", "use_group_dro",
                     "online_state_randomization"):
            if not isinstance(getattr(self, flag), bool):
                raise ValueError(f"{flag} must be true or false")
        if not (0.0 <= float(self.online_state_prob) <= 1.0):
            raise ValueError("online_state_prob must be in [0, 1]")
        if self.temporal_only:
            if self.temporal_frames <= 1:
                raise ValueError("temporal_only=true requires temporal_frames > 1")
            if self.backbone_mode != "frozen" or self.backbone_train_bn:
                raise ValueError("temporal_only=true requires backbone_mode=frozen and backbone_train_bn=false")
            if self.init_checkpoint is None:
                raise ValueError("temporal_only=true requires init_checkpoint")
        if self.backbone_train_bn and self.backbone_mode == "frozen":
            raise ValueError("backbone_train_bn=true requires backbone_mode=partial or full")
        if self.decoupled_critic and self.method != "sde_meanflow":
            raise ValueError("decoupled_critic=true requires method=sde_meanflow")
        if not isinstance(self.sequence_dataset_dir, str):
            raise ValueError("sequence_dataset_dir must be a string")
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
        if self.lr_schedule not in ("constant", "cosine"):
            raise ValueError("lr_schedule must be constant or cosine")
        if self.best_selection_metric not in ("selected_true_cost", "safety_score_guarded"):
            raise ValueError("best_selection_metric must be selected_true_cost or safety_score_guarded")
        if self.wandb_mode not in ("online", "offline", "disabled"):
            raise ValueError("wandb_mode must be online, offline or disabled")
        if not isinstance(self.progress_bar, bool):
            raise ValueError("progress_bar must be true or false")
        if not isinstance(self.wandb_project, str) or not self.wandb_project.strip():
            raise ValueError("wandb_project must be a non-empty string")
        positive_ints = ("epochs", "batch_size", "student_hidden_dim", "k_train", "k_eval",
                         "euler_steps", "log_interval", "eval_interval", "save_interval",
                         "gradient_interval", "gradient_batch_size", "wandb_log_interval",
                         "meanflow_time_embed_dim", "sde_hidden_dim",
                         "temporal_frames", "temporal_num_heads", "dro_num_groups")
        # bool 是 Python 的 int 子类，因此先拒绝 bool，避免把 true 误当作 K=1。
        for key in positive_ints + ("num_workers", "max_updates", "seed", "meanflow_time_steps", "lr_warmup_steps"):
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
                    "score_weight", "score_underestimate_weight", "lambda_rank", "lambda_safe", "lambda_safe_rank",
                    "tau_plan", "tau_rank", "tau_safe", "lambda_mf",
                    "meanflow_adaptive_power", "meanflow_epsilon",
                    "sde_lookahead_dt", "sde_rho", "sde_sigma_init", "sde_gain_min", "sde_gain_max",
                    "sde_beta", "sde_cost_quantile", "sde_cost_drift_weight", "sde_cost_diff_weight",
                    "sde_anchor_noise_std", "sde_anchor_noise_prob", "sde_anchor_decay",
                    "lambda_sde_drift", "lambda_sde_diff", "lambda_sde_follow",
                    "lambda_disp", "disp_tau",
                    "vertical_goal_weight", "vertical_goal_deadzone_m", "safety_cost_scale",
                    "output_bound_margin", "dro_step_size", "dro_min_weight", "lambda_oor", "oor_margin",
                    "lr_min_ratio", "ema_decay", "sequence_min_speed_mps",
                    "weight_decay", "critic_dropout",
                    "depth_noise_std", "depth_dropout_prob", "state_vel_noise_std",
                    "lambda_edge_aux", "edge_aux_sobel_weight", "temporal_history_dropout"):
            value = float(getattr(self, key))
            if not math.isfinite(value) or value < 0:
                raise ValueError(f"Invalid {key}: {value}")
            setattr(self, key, value)
        for key in ("flow_lr", "student_lr", "backbone_lr", "tau_plan", "tau_rank", "tau_safe",
                    "meanflow_epsilon", "sde_lookahead_dt", "sde_rho", "sde_sigma_init",
                    "sde_gain_min", "sde_gain_max", "disp_tau", "score_underestimate_weight", "safety_cost_scale"):
            if getattr(self, key) <= 0:
                raise ValueError(f"{key} must be positive")
        if not (self.sde_gain_min < 1.0 < self.sde_gain_max):
            raise ValueError("sde_gain_min < 1.0 < sde_gain_max is required")
        if not (0.0 <= self.sde_beta < 1.0):
            raise ValueError("sde_beta must lie in [0, 1)")
        if not (0.0 <= self.sde_cost_quantile < 1.0):
            raise ValueError("sde_cost_quantile must lie in [0, 1)")
        if not (0.0 <= self.sde_cost_diff_weight <= 1.0):
            raise ValueError("sde_cost_diff_weight must lie in [0, 1]")
        if not (0.0 <= self.sde_anchor_noise_prob <= 1.0):
            raise ValueError("sde_anchor_noise_prob must lie in [0, 1]")
        if not (0.0 <= self.sde_anchor_decay < 1.0):
            raise ValueError("sde_anchor_decay must lie in [0, 1)")
        if not (0.0 <= self.temporal_history_dropout < 1.0):
            raise ValueError("temporal_history_dropout must lie in [0, 1)")
        if not (0.0 <= self.depth_dropout_prob < 1.0):
            raise ValueError("depth_dropout_prob must lie in [0, 1)")
        if not (0.0 <= self.critic_dropout < 1.0):
            raise ValueError("critic_dropout must lie in [0, 1)")
        if not (0.0 < self.oor_margin <= 1.0):
            raise ValueError("oor_margin must lie in (0, 1]")
        if not (0.0 < self.output_bound_margin < 1.0):
            raise ValueError("output_bound_margin must lie in (0, 1)")
        if not (0.0 <= self.dro_min_weight < 1.0 / max(self.dro_num_groups, 1)):
            raise ValueError("dro_min_weight must lie in [0, 1/dro_num_groups)")
        if not (0.0 < self.lr_min_ratio <= 1.0):
            raise ValueError("lr_min_ratio must lie in (0, 1]")
        if not (0.0 <= self.ema_decay < 1.0):
            raise ValueError("ema_decay must lie in [0, 1)")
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
