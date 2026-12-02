# AERO-MeanFlow

AERO-MeanFlow 是基于预训练 AERO 感知表征的单步条件轨迹生成与评分方法，面向无人机局部运动规划。
模型输入深度图、速度、加速度和目标方向，在多个空间方向上生成候选轨迹终端，并预测每个候选的成本；
在线选择预测成本最低的候选，通过五次多项式（Poly5）生成控制参考。

训练使用一个 MeanFlow 生成网络，联合学习**目标分布、真实轨迹优化和候选评分**。
当前实现采用 fixed-b=0 的 MeanFlow Identity 参数化，无独立 Teacher、蒸馏训练或 Q-learning。
推理只需一次 AERO 特征编码和一次 MeanFlow head 前向计算。

## 快速开始

在准备好下文的环境、预训练权重和数据后，在仓库根目录运行：

```bash
conda activate aero

# 核对最终配置，不加载模型或数据，也不启动训练。
python train_aero_flow.py --config config/aero_meanflow.yaml --check-config

# 开始训练，实验自动保存到 saved/AeroMeanFlowTIO_N/，N 从 1 开始。
python train_aero_flow.py --config config/aero_meanflow.yaml
```

**训练 AERO-MeanFlow 必须显式指定 `--config config/aero_meanflow.yaml`。**
目前共用入口的默认配置仍是历史方法配置。本文所有训练示例都已指定 MeanFlow 配置。
脚本名中的 `aero_flow`、内部属性 `student_head` 和参数 `student_lr` 是沿用的接口命名；
在 `method: meanflow` 下，它们对应本文的 MeanFlow 网络与训练流程。

## 网络与规划流程

1. **条件编码。** 预训练 AERO 图像网络与 MoE 融合深度图和物理状态，输出条件特征 `h=[B,C,3,5]`，对应 15 个方向 primitive。
2. **候选生成。** 每个方向的条件特征、几何编码、九维噪声和时间编码输入共享的三层 SiLU MLP。
3. **联合输出。** 同一共享网络输出终端参数 `e`、总成本预测 `c` 和辅助安全成本预测 `c_safe`。
4. **轨迹选择。** 默认每个方向生成 `K=8` 个候选，共 120 个；在全部候选中按 `c` 取最小。
5. **控制参考。** 将选中终端解码为物理位置、速度和加速度，结合当前状态构造 Poly5 轨迹。

终端的九维归一化表示为：

```text
[delta_yaw, delta_pitch, radius, vx, vy, vz, ax, ay, az]
```

前三维通过 primitive 几何解码为终端位置。终端分支直接输出 raw 参数，物理解码时 clamp 到 `[-1,1]`；
两个评分分支使用 softplus 输出非负成本。`c` 已学习包含安全项的总成本，选优时直接使用 `c`。

当前 MeanFlow YAML 使用 `backbone_mode: full`，允许联合损失更新图像主干与 MoE。
也可选择 `partial`（仅微调 ResNet layer4、output_layer 和 MoE）或 `frozen`（冻结 AERO 表征）。
三种模式都固定旧 `yopo_head` 和 BatchNorm 运行统计。

## 训练目标

训练数据来自固定的 Target V2 加权多目标缓存。每个有效方向按缓存权重抽取一个目标终端 `a`，
同时采样高斯噪声 `epsilon` 和流时间 `t`。这里 `t=0` 为数据端，`t=1` 为噪声端，流时间与物理飞行时间无关。

### 1. MeanFlow 分布学习

网络采用 `g(h,z,t)=z-u(h,z,0,t)` 参数化，u 为平均速度；仅在 `t=1` 时 g 直接表示生成终端。
构造插值和 MeanFlow Identity 回归目标：

```text
z_t = (1-t) * a + t * epsilon
v = epsilon - a
D_t g = ∂g/∂t + (∂g/∂z) * v
y = clip(stopgrad(z_t + (t - 1) * v - t * D_t g), -5, 5)

m = mean_9D((g(h,z_t,t) - y)^2)
L_meanflow = mean_valid(stopgrad((m + 1e-4)^(-0.2)) * m)
```

实现通过 `torch.func.jvp` 计算方向导数，整个回归目标和自适应权重停止梯度。
条件 `h` 在流时间求导时固定；主干可训练时，预测侧仍向其传播梯度。
当前 identity 回归目标在停止梯度后限幅到 `[-5,5]`。将 `meanflow_adaptive_power` 设为 0 可关闭自适应加权。

默认连续采样 `t ∈ [0,1)`；`meanflow_time_steps: N` 可改为从 `{1/N,...,1}` 采样。
该参数控制训练时间采样，部署始终使用 `t=1` 的单步输出。

### 2. 可微轨迹优化

另采样每个方向的 K 条噪声，在部署端点生成候选 `e_k=g(h,epsilon_k,1)`，
解码后用真实可微轨迹成本监督：

```text
J = J_smooth + J_safe + J_goal
# 每个方向内将真实成本升序排列；i=1 为最好候选。
H_K = sum_i(1 / i)
w_(i) = stopgrad(1 / (i * H_K))
L_trajectory = mean_batch,primitive(sum_K(w * J))
```

当前 MeanFlow YAML 默认 `trajectory_weighting: harmonic`。它使用 TailRL 的有限阶 Best-of-k
调和组合思想，对可微真实成本直接求路径导数；没有引入策略 log-likelihood 或 PPO。
同成本样本平分该名次段权重，全平局时使用均匀权重。K=8 时前三名合计约 67.5%，所有有效候选均参与。
该目标在每个方向内对应 `sum_m E[min(J_1,...,J_m)] / (m*H_K)`，m=1,...,K。
推导与适用边界见 [TailRL 可行性分析](ccfa-workfiles/reviews/aeromeanflow/tailrl-feasibility.md)。

原 SoftMin 对照通过 `--trajectory-weighting softmin` 启用，权重为 `stopgrad(softmax_K(-J/tau_plan))`。
缺少该字段的旧 YAML 仍默认 SoftMin；`harmonic` 仅用于 `method: meanflow`，不使用 `tau_plan`。
两种方式的轨迹 loss 数值口径不同，对比模型应使用相同定义的真实选中成本、oracle、regret 和闭环指标。

三个成本已包含 `config/traj_opt.yaml` 中的物理权重，分别衡量平滑性、避障和目标到达。
随机中间时间的输出仅用于分布学习，轨迹优化使用 `t=1` 的实际候选。

### 3. 成本回归与排序

真实成本作为停止梯度的标签，监督总成本和安全成本预测，并在每个观测的全部 `15*K` 个候选上进行 listwise 排序：

```text
L_score = SmoothL1(c, stopgrad(J))
L_safe = SmoothL1(c_safe, stopgrad(J_safe))
L_score_system = L_score + 0.1*L_rank + 0.5*L_safe + 0.1*L_safe_rank

L_total = lambda_mf*L_meanflow
        + trajectory_weight*L_trajectory
        + score_weight*L_score_system
```

三个外层权重当前均为 1，排序温度 `tau_rank/tau_safe` 均为 0.2；SoftMin 对照的 `tau_plan` 为 0.2。
每个 iteration 执行一次联合反向传播和一次 Adam 更新；可训练主干使用同一优化器中的独立学习率参数组。

## 环境与训练资源

现有本地环境为 `aero`。正式训练需要 CUDA，以及支持 `torch.func.jvp` 的 PyTorch；
还使用 NumPy、SciPy、OpenCV、ruamel.yaml、Open3D、Rich 和 W&B。
`requirements.txt` 保留了历史依赖约束，安装前需结合实际 Python、GPU 和 CUDA 环境核对。
ROS2 仿真需要 Humble 及配套的 Controller/Simulator 工作空间。

以下资源需单独准备，不包含在代码仓库中：

| 默认路径 | 用途 |
|---|---|
| `saved/YopoDROMoE_27/epoch150.pth` | 预训练 AERO 权重，以及 Target V2 的来源身份 |
| `flow_targets_v2_full/` | 观测对应的加权多目标终端缓存 |
| `outputs/flow_phase7_10B/` | 固定诊断清单 `diagnostic_manifest.json` 和噪声 `diagnostic_noise.pt` |
| `../DATASET/` | 场景深度图、姿态及构建 ESDF 所需地图 |

训练会校验缓存元数据、权重 SHA、样本 fingerprint 和成本定义。修改物理成本或归一化尺度时，需同步核对缓存兼容性。
独立推理文件已包含所需网络权重；推理无需加载训练缓存或 ESDF，但需要匹配训练时的 `traj_opt.yaml`。

## 当前配置

下表是 `config/aero_meanflow.yaml` 与配置类合并后的关键值。
生效优先级为：配置类默认值 < YAML < 显式命令行参数。

| 参数 | 当前值 | 含义 |
|---|---|---|
| `method` | `meanflow` | 启用 MeanFlow 训练路径 |
| `initialization` | `aero_only` | 使用 AERO 表征初始化，新建 MeanFlow head |
| `backbone_mode` | `full` | 微调图像主干和 MoE |
| `epochs` / `batch_size` | `5` / `64` | 总轮数 / 每批观测数 |
| `num_workers` | `4` | 数据加载进程数 |
| `student_lr` / `backbone_lr` | `2e-4` / `1e-5` | MeanFlow head / 主干学习率 |
| `student_hidden_dim` / `meanflow_time_embed_dim` | `256` / `64` | 共享 MLP / 时间编码宽度 |
| `k_train` / `k_eval` | `8` / `8` | 每个方向的训练 / 评估候选数 |
| `trajectory_weighting` | `harmonic` | 按真实成本排名使用调和权重；`softmin` 为旧方法对照 |
| `meanflow_time_steps` | `0` | 连续流时间采样 |
| `meanflow_adaptive_power` / `meanflow_epsilon` | `0.2` / `1e-4` | 分布损失自适应加权参数 |
| `lambda_mf` / `trajectory_weight` / `score_weight` | `1` / `1` / `1` | 三项联合损失权重 |
| `wandb_project` / `wandb_mode` | `AERO-MeanFlowTIO` / `online` | TIO 独立日志项目 / 记录模式 |

更完整的参数解释见 [MeanFlow 代码阅读与命令行参数](docs/AERO_MeanFlow_Code_Reading_Guide.md)。

## 训练、续训与权重导出

100 轮训练示例：

```bash
wandb login
python train_aero_flow.py --config config/aero_meanflow.yaml \
  --epochs 100 --batch-size 64 --wandb-mode online
```

无网络时可设 `--wandb-mode offline`，无需 W&B 时设为 `disabled`。
短流程调试仍加载真实数据、地图并执行初始及结束验证，需要 CUDA：

```bash
python train_aero_flow.py --config config/aero_meanflow.yaml \
  --batch-size 2 --num-workers 0 --max-updates 10 \
  --gradient-interval 5 --wandb-mode disabled
```

当前 harmonic 训练自动创建 `saved/AeroMeanFlowTIO_1/`、`saved/AeroMeanFlowTIO_2/` 等目录，
W&B 默认运行名与目录名一致；按已有最大编号递增，不覆盖或回填历史编号。
SoftMin 对照仍使用 `AeroMeanFlow_N`。显式 `--run-dir` / `--wandb-run-name` 可覆盖默认命名。
固定验证改善时覆盖更新 `best.pt` 和 `best_inference.pt`，不再保存 `best_step_*.pt` 历史快照；
每完成 20 轮保存 `epochN.pth`，训练结束保存 `final.pt`；这些时机还会导出对应的 `*_inference.pt`。
`save_interval` 当前仅控制日志落盘，周期 step 模型快照已暂停。

续训示例（将实验编号和文件名替换为实际值）：

```bash
python train_aero_flow.py --config config/aero_meanflow.yaml \
  --resume saved/AeroMeanFlowTIO_1/final.pt --epochs 100
```

`epochs` 表示训练到的总轮数；`max_updates` 表示全局总步数上限。
续训恢复网络、Adam、随机数状态和数据位置，默认在新的编号目录保存。
须保留原实验的 batch、学习率、K、损失权重及主干模式等配置。旧断点仍需其引用的 `best_step_*.pt`。
新断点引用 `best.pt`；回退到旧轮次时，若该文件已被后续训练覆盖或缺失，会从恢复点重新记录 best，
网络、Adam、随机数和训练进度仍从指定断点恢复。
如需调整这些超参数，可用同结构 MeanFlow 权重通过 `--init-checkpoint` 开始新实验，该选项与 `--resume` 互斥。
`trajectory_weighting` 同样必须匹配。续训缺少该字段的旧 checkpoint 时，添加 `--trajectory-weighting softmin`；
从旧模型切换到 harmonic 应使用 `--init-checkpoint`，将其记录为新实验。推理权重格式与在线选优保持兼容。

训练快照用于续训，推理文件仅保留策略张量和必要配置，不能用于 `--resume`。
如需手动导出：

```bash
python export_aero_flow.py --checkpoint saved/AeroMeanFlowTIO_1/best.pt \
  --output saved/AeroMeanFlowTIO_1/best_inference.pt
```

输出已存在时默认拒绝覆盖；新训练已自动导出时无需重复执行。

## 日志与模型选择

默认 W&B 记录 train/val 的 `meanflow_total`、`meanflow`、`trajectory`、`score_system`，
以及 `trajectory_component/smooth`、`safe`、`goal`，共 14 条 loss 曲线。
轨迹三分量采用相同的所选规划权重，三项之和等于 `trajectory`，尚未乘外层 `trajectory_weight`。
本地 train/val loss 诊断同时记录 `planning/top1_weight`、`planning/top3_weight` 和
`planning/effective_candidates`（`1/sum(w²)`，权重有效数，不表示不同运动模式数）。
完整诊断保存在本地 JSON；`policy/aero_flow_logging.py` 中的 `LOG_DETAILED_METRICS` 可开启更详细的 W&B 曲线。

定期验证使用固定 train400/val200 诊断子集，**不等同于全量验证**。
`best.pt` 按固定验证集上“预测成本 c 选中候选的真实总成本均值”选择。
除分布损失外，还应结合选择成本、regret、候选覆盖与多样性、raw OOR 和闭环成功率判断模型质量。

## 推理与 ROS2 仿真

先使用已有 MeanFlow checkpoint 检查离线加载与一次推理：

```bash
python test_aero_flow_ros2.py \
  --checkpoint saved/AeroMeanFlowTIO_1/best_inference.pt --check-model --device cpu
```

该命令不创建 ROS 节点。启动仿真前，按 [ROS2 环境与模拟器指南](docs/AERO_Flow_ROS2_Testing.md)
准备模拟器、传感器和 RViz，并 source ROS 与配套工作空间，然后运行：

```bash
python test_aero_flow_ros2.py --checkpoint saved/AeroMeanFlowTIO_1/best_inference.pt
```

加载器根据 checkpoint 格式恢复 MeanFlow 架构。默认目标为 `[100,0,2]`；
`--wait-for-goal` 等待 RViz 目标，`--dry-run` 仅可视化候选，`--num-samples 8` 设置每个方向的候选数。

批量闭环评测复用同一部署接口。先关闭手动启动的模拟器、传感器和规划节点，评测器会管理每轮进程：

```bash
python eval/aero_flow_controller_benchmark.py \
  --checkpoint saved/AeroMeanFlowTIO_1/best_inference.pt \
  --scene forest --trials-per-scene 5 \
  --output-dir outputs/aero_meanflow_controller_benchmark/amf0_best_forest_5
```

默认配置为 `eval/aero_flow_student_controller_eval.yaml`，其中 `student` 为共用部署接口的名称。
去掉 `--scene` 并设 `--trials-per-scene 20` 可运行四个场景共 80 轮。
支持 `--dry-run` 检查计划、`--rviz` 显示过程及 `--resume` 续测。
评测记录 OI/AJ/TL/TS/AS、安全成功率、raw OOR、推理耗时及输入悬停统计；
流程细节见 [闭环评测指南](docs/AERO_Flow_Controller_Benchmark.md)，使用时将示例权重替换为 MeanFlow 文件。

## 源码与文档

| 文件 | 作用 |
|---|---|
| `train_aero_flow.py` | 参数合并、配置检查与训练入口 |
| `config/aero_meanflow.yaml` | 当前 MeanFlow 实验配置 |
| `config/aero_flow_config.py` | 共用配置定义与校验 |
| `policy/aero_flow_network.py` | AERO 表征、主干微调范围及 MeanFlow 架构加载 |
| `policy/models/meanflow_head.py` | 带时间编码的共享生成与评分网络 |
| `loss/meanflow_loss.py` | MeanFlow Identity、JVP 及联合目标 |
| `loss/aero_flow_loss.py` | 共用轨迹与评分损失 |
| `policy/aero_flow_train.py` | 单优化器更新、固定验证及训练生命周期 |
| `policy/aero_flow_dataset.py` | Target V2 身份检查与可恢复采样 |
| `policy/aero_flow_checkpoint.py` | MeanFlow 快照、续训及推理导出 |
| `policy/aero_flow_logging.py` | W&B 曲线与指标整理 |
| `eval/aero_flow_metrics.py` | 分布、评分与规划诊断 |
| `test_aero_flow_ros2.py` | MeanFlow 权重的离线检查与 ROS2 入口 |
| `tests/test_aero_meanflow.py` | MeanFlow 数学契约及训练生命周期测试 |

- [AERO-MeanFlow 实现说明](docs/AERO_MeanFlow_Implementation.md)：参数化来源、公式、实现差异及验证范围。
- [MeanFlow 代码阅读与命令行参数](docs/AERO_MeanFlow_Code_Reading_Guide.md)：源码阅读顺序、参数分类与覆盖示例。
- [闭环轨迹绘图](docs/Plot_Closed_Loop_Trajectories.md)：评测结果的轨迹可视化。

仓库保留历史对照代码与文档；本文描述 `method: meanflow`。历史方法的配置和完整策略 checkpoint 不可直接用于 MeanFlow 续训。

## 验证范围

2026-09-23 调和排序接入：配置、MeanFlow、原训练接口、日志及新增数学测试共 78 项，77 项通过、1 项跳过。
覆盖子集目标/梯度等价、平局对称性、有效掩码、有限差分、旧 SoftMin 续训兼容与模式切换拒绝，
以及 harmonic 训练/验证/续训/推理导出生命周期。该检查使用 CPU 解析安全场，未执行真实地图 GPU 训练。

可在 `aero` 环境运行以下回归测试：

```bash
python -m unittest tests.test_harmonic_planning tests.test_aero_meanflow tests.test_aero_flow_config \
  tests.test_aero_flow_backbone tests.test_aero_flow_unified \
  tests.test_aero_flow_logging tests.test_aero_flow_controller_benchmark \
  tests.test_plot_closed_loop_trajectories
```

2026-09-16 本地验证：上述 110 项测试中 109 项通过、1 项跳过，MeanFlow 配置检查通过。
MeanFlow 测试覆盖 identity 符号、JVP 有限差分、stop-gradient、损失与梯度边界、
主干微调、随机数隔离、断点下一步一致性及导出加载。CPU 测试使用解析安全场，测试结果不代表真实地图闭环性能。

实际实验需关注：物理解码 clamp 会截断越界维度的梯度，辅助安全评分不构成硬约束；
原 ESDF 对有效域外采样点的惩罚为零，评估时应结合地图范围与碰撞结果。
当前默认损失权重仍需实验调优，方法效果和 GPU 实时性能应通过真实训练与多场景闭环评测确认。
