# AERO-Flow 单步 e/c Student：实现与阅读指南

本文对应最终确定的方案：Flow Teacher 只通过 FM 更新；单步 Student 从同一个共享特征
同时输出终端 `e` 和成本 `c`，由蒸馏、原 AERO 轨迹成本和评分监督共同训练。
这与早先 `prompt_all.txt` 中「FM/Planning 交替更新 Flow」的方案不同，以本文及新代码为准。

最新逐项检查、已修复问题、ESDF 域外风险及断点阅读路线见
[代码检查与调试指南](AERO_Flow_Code_Audit_and_Debug.md)。

## 文件与阅读顺序

| 原 AERO 职责 | 新文件 | 负责的内容 |
|---|---|---|
| `train_yopo.py` | `train_aero_flow.py` | 配置、命令行、随机种子、CUDA 检查和启动 |
| `yopo_trainer.py` | `policy/aero_flow_train.py` | 两次 optimizer step、epoch、评估、日志和保存 |
| `yopo_network_moe.py` | `policy/aero_flow_network.py` | 冻结 representation、Teacher、Student、推理 |
| `models/head.py` | `policy/models/aero_flow_head.py` | Student 共享 MLP 与 e/c/safety 输出分支 |
| `yopo_dataset.py` 的训练适配 | `policy/aero_flow_dataset.py` | Target V2 身份、固定诊断集、可恢复的数据顺序 |
| trainer 内的 loss 组合 | `loss/aero_flow_loss.py` | 蒸馏、轨迹、评分、ranking 和梯度诊断 |
| 配置 | `config/aero_flow_config.py`、`config/aero_flow.yaml` | 类型、默认值、校验和可编辑参数 |
| 保存/加载 | `policy/aero_flow_checkpoint.py` | 完整 checkpoint、RNG、只读审计、恢复 |
| 评估 | `eval/aero_flow_metrics.py` | Teacher、Student 分布及最终选择指标 |
| W&B 管理 | `policy/aero_flow_logging.py` | 损失分解、窗口汇总、自定义横轴和 run 生命周期 |
| 终端进度 | `policy/aero_flow_progress.py` | Rich 总进度、epoch 进度、验证进度和 ETA |
| 测试 | `tests/test_aero_flow_unified.py` | 梯度、坐标、采样、checkpoint、完整循环 |

建议先读入口，再读 `AeroFlowTrainer.train_batch()` 与
`forward_and_compute_loss()`，最后读 head 和 loss。模块、类及关键梯度边界带中文注释。

没有改动原 AERO 入口、旧 Phase 训练脚本、Flow architecture、StateTransform、Poly5、
SafetyLoss、成本权重或 Target V2。新模块调用已有通用数学/数据函数，不 import 阶段训练入口。
`FullTargetV2Dataset`、`PrimitiveFlowGenerator`、`canonical_true_planning_cost` 等已验证实现
继续复用，避免为文件改名而复制两份坐标和地图查询逻辑。

## 网络结构与输出

```text
Depth + physical body State
    -> frozen AERO image/state backbone + fusion MoE
    -> condition [B,C,3,5]

训练 Teacher：condition + Target V2 -> L_FM -> Flow optimizer

配对蒸馏：相同 condition、primitive 和 z [B,15,K,9]
    -> Flow Euler sampler（no_grad）-> teacher_e
    -> Student shared_trunk
          -> e_branch    -> e      [B,15,K,9]
          -> c_branch    -> c      [B,15,K]
          -> safe_branch -> c_safe [B,15,K]

推理：Student e/c -> global argmin(c) -> 选中 physical terminal
```

Student 不是原冻结 deterministic head 的继续训练；它是新的噪声条件网络。
每个 primitive 的 K 个候选均有自己的 c。即使没有将 e 再输入一个独立 CostHead，
共享的 condition/noise 特征仍对应同一次生成的 e/c。

`c = softplus(c_branch(hidden))` 直接预测 YOPOLoss 已加权总成本。
`c_safe` 是辅助安全成本预测，只通过共享层影响总成本学习；不再加到 c 上，
不继承旧 CandidateCostHead 的 feasibility penalty，避免成本被重复计算。
旧 Phase 9/11 CostHead checkpoint 因架构不同不加载。

Teacher 与 Student 都保留 raw normalized 9D：
`delta_yaw, delta_pitch, radius, vx, vy, vz, ax, ay, az`。
蒸馏比较 raw/raw；物理解码都经过同一 `clamp(-1,1)`。
Student 不额外使用 tanh，越界维度仍通过 raw 蒸馏收到梯度；raw OOR 独立报告。

## Loss 与梯度

Teacher 保持原有加权有效 target 采样、Gaussian x0、uniform t 和线性 FM 路径。
只有 `optimizer_flow` 更新 `flow_head.*`。

Student 使用以下目标，全部 regression 为 mean reduction：

```python
L_distill = MSE(student_e_raw, stopgrad(teacher_e_raw))
J = canonical_true_planning_cost(student_e_raw)
L_trajectory = per_primitive_detached_softmin(J.total, tau_plan)

L_score = SmoothL1(c, stopgrad(J.total))
L_rank = global_15K_listwise_cross_entropy(c, stopgrad(J.total))
L_safe = SmoothL1(c_safe, stopgrad(J.safe))
L_safe_rank = global_15K_listwise_cross_entropy(c_safe, stopgrad(J.safe))

L_score_system = L_score + 0.1 * L_rank + 0.5 * L_safe + 0.1 * L_safe_rank
L_student = lambda_distill * L_distill \
          + loss_weight[0] * L_trajectory \
          + loss_weight[1] * L_score_system
```

轨迹损失继续调用 StateTransform、世界坐标转换、原 Poly5/YOPOLoss。
不同 primitive 分别计算候选 SoftMin，然后对 primitive 求均值。
SoftMin weights detach，真实成本不 detach；score label detach。

| Loss | Teacher | Student shared_trunk | e_branch | c_branch | safe_branch |
|---|---|---|---|---|---|
| FM | 更新 | 无 | 无 | 无 | 无 |
| Distillation | 无 | 更新 | 更新 | 无 | 无 |
| Trajectory | 无 | 更新 | 更新 | 无 | 无 |
| Total regression/ranking | 无 | 更新 | 不直接更新 | 更新 | 无 |
| Safety regression/ranking | 无 | 更新 | 不直接更新 | 无 | 更新 |

**允许 score loss 更新 Student 共享层。** 它会间接影响下次生成的 e，这与原 AERO
共享 e/c head 一致。没有额外的独立 CandidateCost optimizer。

一个 iteration：提取冻结 condition → FM step → 用更新后的 Teacher 重新采样 →
Student 联合 loss → 一次 Student backward/step。Teacher sampler 与 Student 共用同一 z；
Student 不反传多步 Euler 图。两个 Adam 参数集合完全不重叠。
所有 AERO 参数与 buffers（包括 BatchNorm）保持冻结，即使调用 `policy.train()`。

## 默认配置与初始化

- 5 epochs；batch 64；K_train=4，K_eval=8；Teacher Euler=4。
- Flow Adam lr=1e-4；Student Adam lr=3e-4；无 scheduler、无梯度累积。
- lambda_distill=1，trajectory_weight=1，score_weight=1；三个温度初始均为 0.2。
- **默认 `aero_only`**：仅加载 AERO epoch150，Teacher/Student 全部随机初始化。
- `flow_checkpoint: null`：默认不加载旧 Flow 权重，也不依赖 Phase 7.10C checkpoint。
- 可选 `warm_start` 仅供对照实验：必须显式提供纯 FM Teacher checkpoint，Student 仍随机初始化。
- 两种模式都依赖冻结 Target V2；不重新生成 teacher target。

这里的“从头训练”指新增 Flow Teacher 和 Student（含 e/c 分支），不指重训冻结 AERO
representation。Target V2 是监督数据缓存，不是初始化权重；Phase 7.10B 文件仅提供固定
diagnostic observation/noise，不会加载它的 Flow 网络权重。

这些是第一轮实验起点，不是已经验证收敛的超参数。可选预训练模式不加载已接受 Planning
refinement 的 Phase 8 Flow，以便 Teacher 的初始身份明确为纯 FM。

## 数据、验证与 checkpoint

正式 train/val 基于 `FullTargetV2Dataset`，保持 deterministic observation，与缓存
sample ID、fingerprint、primitive valid mask 和 target weights 对齐。
启动时校验 AERO checkpoint SHA、Target manifest SHA、原成本/坐标配置。
训练前后比较缓存 inventory 和冻结 AERO 全部参数/buffers SHA。
Inventory 检查 npz 名称、大小、mtime，并不宣称对所有 npz 内容执行了完整 SHA 扫描。

评估复用 Phase 7.10B 固定 train 400 / val 200 observation 与 noise，Teacher 与 Student
共用 noise。报告 FM、D_FT、weighted D_TF、diversity、OOR、Teacher/Student oracle、
Student selected cost、regret、AERO gain、ranking 和分环境 safety。
现阶段它是固定诊断集验证，不是全量 validation 或未见场景测试。

最佳模型按 **validation mean Student selected true cost** 选择，不按 regret 单独选择。
Safety 与 distribution 持续报告；尚未标定 hard gate 阈值，代码不自动把 best 解释为安全通过。
Safety gap 相对 total-cost oracle，pure safety regret 相对最安全候选，二者分开记录。

每 1000 updates，在固定小训练 batch 上测 Student distillation/trajectory 梯度。
记录 cosine、两项原始及加权梯度范数；mean/median/P10/P90 和负 cosine 比例沿诊断时间汇总，
不把一次 batch cosine 伪装成逐样本分布。零梯度的 cosine 记为 null。

默认以仓库 `saved/` 为父目录，按已有最大编号加一创建 `AeroFlow_0`、`AeroFlow_1` 等目录，
与原 AERO 的 trial 目录一致。不同进程同时启动时使用原子 mkdir 占位，不覆盖已有 run。
`save_dir: saved` 控制父目录，`run_dir: null` 表示自动编号；也可通过 `--run-dir` 指定一个
尚不存在的完整目录。W&B 未指定名称时直接使用实际的 `AeroFlow_N`。

每个完整 epoch 保存 `epoch1.pth`、`epoch2.pth` 等；未完成的 epoch 不生成对应文件。
这些 `.pth` 保存完整训练 checkpoint（模型、optimizer、RNG 等），可直接用于新入口的
`--resume` 或 `AeroFlowNetwork.from_checkpoint()`；不是原 AERO 的裸 state_dict 文件。
此外保留 update 0（resume 为 resume_start）、周期 step checkpoint、best、final，
以及 configuration、parameters、training_log、flow_metrics、planning_metrics、cost_metrics、
selection_metrics、safety_metrics、gradient_conflict_metrics、run_summary JSON。
训练日志持久化于验证、周期保存和结束时，控制台按 log_interval 打印。

完整 checkpoint 包含 AERO、Teacher、Student、两个 Adam、FM/Student 独立 RNG、
Torch RNG、epoch/已消费样本 offset、历史指标和 best 位置。
每个 epoch 的排列由 seed+epoch 独立确定；resume 不依赖 DataLoader 已预取多少样本。
允许尾部不足 batch_size 的 batch；续训同样自动分配下一个编号目录，旧 best 会复制到新 run。
`best.pt` 是当前最佳的便利副本；恢复记录引用不可变的 `best_step_*.pt`，避免恢复旧 step 时
误用后来训练覆盖的 best。恢复时需要记录引用的旧 best 文件仍然存在；不能静默更改 loss、
采样、batch size 或物理配置。
同一平台下 CPU 单元测试验证了续训下一步的参数与连续训练逐项一致；跨硬件不保证位级一致。

## 执行命令

在项目根目录和已安装项目依赖的环境执行。配置检查不要求 CUDA：

```bash
python train_aero_flow.py --check-config
python -m unittest tests.test_aero_flow_unified -v
```

RTX 5090 上先做一个有界 smoke（依旧使用真实数据/地图和固定诊断集）：

```bash
python train_aero_flow.py --batch-size 32 --max-updates 10 --gradient-interval 5
```

正式训练默认从头初始化 Flow/Student：

```bash
python train_aero_flow.py
```

若显存不足，可显式加 `--batch-size 32`；程序不自动重试或切换到 CPU。

终端默认显示 Rich 动态进度条：总训练的已完成/总 step、当前 epoch 的 batch 进度、
百分比、已用时间和预计剩余时间。训练中的固定 train/val 验证另有样本进度条。
初始验证完成后才启动总训练计时；每个训练 step 完成其梯度诊断、验证和保存工作后推进，
因此速度估计会反映已经发生的这些开销。ETA 需要几个 step 才能估计，随速度波动更新，
不包含尚未进行的初始数据/ESDF 构建或最后收尾时间。
每轮结束还会打印该轮本次用时；续训从保存的 epoch/offset/global_step 继续显示，
设置 max_updates 的短训练则按实际 step 上限显示总进度。
用 `--no-progress` 或 `progress_bar: false` 可关闭；输出重定向到文件时自动关闭动态刷新，
仍保留普通 loss 与 epoch 时间日志。

从 batch=64 的正式 run 续训示例（epoch 数表示总目标 epoch）：

```bash
python train_aero_flow.py \
  --resume saved/AeroFlow_0/epoch1.pth --epochs 5
```

推理示例，无需旧 AERO/Phase checkpoint、数据集或 ESDF：

```python
from policy.aero_flow_network import AeroFlowNetwork

policy = AeroFlowNetwork.from_checkpoint("saved/AeroFlow_0/best.pt", "cuda:0")
result = policy.inference(depth, state, num_samples=8)
terminal = result["selected_terminal"]  # [B,9]，body-frame [pT,vT,aT]
```

depth 为 `[B,1,96,160]`；state 为 physical body-frame `[B,9]`，均需放在同一设备。
推理需保持 checkpoint 原有 `traj_opt.yaml` 配置，加载器会检查一致性。
每次推理默认重新采样 noise；可传入固定 `[B,15,K,9]` noise 复现选择。

## 验证范围与限制

当前环境：PyTorch 2.7.0+cu128，`torch.cuda.is_available() == False`。
本轮实现与 CPU 测试不包含正式 GPU training，不产生性能改善或收敛结论。
CPU 测试使用原 StateTransform、Poly5 矩阵和 YOPOLoss，但用解析位置场替代真实 ESDF 查询。
CUDA 测试在不可用时明确 skip；正式入口明确拒绝 CPU fallback。

已执行新测试与相关 Phase 8/9 回归测试共 54 项：51 项通过，3 项因 CUDA 不可用跳过。
另外实际读取并校验了 train 360000 / val 40000 的索引、固定 400/200 diagnostic manifest，
以及两个 split 的首条固定样本与 target fingerprint；未启动正式数据上的训练更新。

单元测试覆盖：原 AERO 加载与冻结、optimizer 分区、FM/Student 单步隔离、共享 score 梯度、
标签 detach、配对 noise 与 fresh Teacher forward、15×K shape、global ranking、SoftMin、
实际坐标/多项式路径、推理不调用 Teacher、梯度诊断、warm-start 身份、只读 inventory、
checkpoint round-trip、下一步精确恢复和带验证/保存的合成小数据完整训练生命周期。

需在 GPU 实验后进一步判断：蒸馏和轨迹梯度的比例、Student 多样性是否保留、safety 辅助监督
是否改善实际 c 排序、与原 AERO 的真实收益，以及不同初始化/随机种子的稳定性。
训练入口不引入 DRO、ROS、在线地图查询或自动发布；不覆盖旧 Phase 实验。
独立的 Student ROS2 仿真入口现为 `test_aero_flow_ros2.py`，详见
[ROS2 测试说明](AERO_Flow_ROS2_Testing.md)。训练进程本身仍不会发布控制指令。

## W&B：Loss 与子 Loss 管理

配置默认启用 `wandb_mode: online`、项目 `AERO-Flow`。本地 JSON 日志仍然保存。
W&B 接收标量、超参数、数据身份和审计结果，不自动上传 checkpoint、地图或数据集。

```bash
wandb login
python train_aero_flow.py \
  --wandb-project AERO-Flow --wandb-run-name ec-scratch-seed42 \
  --wandb-group ec-v1 --wandb-mode online --wandb-log-interval 10
```

无网络时将 `--wandb-mode online` 改为 `offline`，稍后可对输出目录内的具体
`wandb/offline-run-*` 目录执行 `wandb sync <该目录>`。`disabled` 完全关闭 SDK。
W&B 账户/团队可用 `--wandb-entity` 指定；不要把 API key 写进配置或代码。

| W&B metric 前缀（训练） | 内容 |
|---|---|
| `train/loss/fm` | Teacher 的原始 FM MSE |
| `train/loss/student_total` | 实际反向传播的 Student 总 loss |
| `train/loss/distill`、`trajectory`、`score_system` | 三个顶层原始目标 |
| `train/loss/score`、`ranking`、`safety`、`safety_ranking` | 评分系统四个子目标 |
| `train/loss/weighted/*` | 乘上全部相应系数后，对 Student 总 loss 的贡献 |
| `train/loss/trajectory_component/{safe,smooth,goal}` | 同一组 detached SoftMin 权重下的轨迹子项 |
| `train/loss/candidate_cost/{safe,smooth,goal,total}` | 全部 Student 候选真实成本的均值，不是 SoftMin loss |
| `train/loss/fm_dimension/*`、`distill_dimension/*` | normalized 9D 的逐维 MSE，九项平均等于相应 MSE |
| `train/fm_gradient_norm`、`student_gradient_norm` | 两次更新的梯度范数 |
| `train/lr/*`、`epoch`、`fm_updates`、`student_updates` | 学习率与训练进度 |

轨迹的 safe/smooth/goal 已包含原 YOPOLoss 的内部成本权重；三项之和等于 `trajectory`。
`weighted/trajectory_component/*` 额外包含外层 trajectory_weight。
不要把 `safety`（预测回归误差）与 `trajectory_component/safe`（轨迹真实安全成本）混淆。
顶层加权 distill、trajectory、score_system 之和等于 student_total；不要再重复叠加其子项。
原始 ws/wc/wg、速度缩放后的有效成本权重、各 lambda/温度均保存在 W&B run config 中。

训练曲线默认每 10 次 iteration 记录窗口内按样本数加权的均值，设
`--wandb-log-interval 1` 可逐步记录。最后不足一个窗口的记录在验证/退出时刷新；
跳过的 FM 更新不会被记录成零 loss。

`val/loss/*` 与 `diagnostic_train/loss/*` 保存固定 val/train 诊断集的完整损失分解，
与随机训练 batch 的 `train/loss/*` 分开。验证损失使用 K_eval=8，训练使用 K_train=4，
因此 ranking cross entropy 及 SoftMin 数值受候选数影响，不能直接按绝对值判断泛化差距。
验证还同步 selection、ranking、safety、distribution、planning 及分环境指标。
完整验证 loss 同时保存在本地 `validation_loss_metrics.json`。

`gradient/*` 记录固定小 batch 的蒸馏/轨迹梯度冲突。所有曲线以 `train/step` 为自定义
横轴，避免同一步多次记录训练/验证/梯度时被 W&B 内部步数规则丢弃。
这种横轴配置使用 SDK 的 `define_metric(step_metric=...)`，参见
[W&B 官方自定义横轴文档](https://docs.wandb.ai/models/track/log/customize-logging-axes)。

新目录续训会创建新的 W&B run，并从 checkpoint global_step 开始记录，保存 resume_source。
可用同一个 `wandb_group` 比较各段训练；不会自动覆盖旧 W&B run 的历史。
接入 W&B 前的 checkpoint 仍可恢复；允许续训时更改项目、名称、模式和记录间隔。
运行时生成 `wandb_run.json`，记录 run ID、名称、本地目录及在线 URL；正常或异常退出均关闭 run。

W&B 专项测试：

```bash
python -m unittest tests.test_aero_flow_logging tests.test_aero_flow_unified -v
```

本次 W&B 接入验证：38 项测试中 37 项通过、1 项 CUDA 测试跳过；实际 W&B 0.28.2
离线 SDK 已成功生成 `.wandb` 记录及 run metadata，并完成关闭。未启动在线训练或上传实验。
