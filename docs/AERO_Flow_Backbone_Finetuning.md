# AERO-Flow 主干微调与 yopo_head 流程

这次增加 `frozen / partial / full` 三种主干模式，让 Student 的训练损失可以更新指定的图像特征层和 MoE。默认仍为 `frozen`。旧 `yopo_head` 在三种模式下都保持冻结；在线仍由 Student 一次前向输出候选终端和成本。

解冻是否改善闭环避障需要实验确认。它能改变输入 Student 的特征表示，也会使 Teacher 接收的特征分布变化；单纯增加可训练参数不保证成功率提高。

## 1. 先区分两个 head 和两套 AERO 特征

| 对象 | 作用 | 这次是否训练 |
|---|---|---|
| 原 AERO 的 `aero.yopo_head` | 给 15 个 primitive 各输出一个终端和成本 | 始终冻结，不进入 Student 损失图 |
| 新 `student_head` | 给每个 primitive 的每条噪声输出 `e / c / c_safe` | 始终训练 |
| 新 `flow_head`，即 Teacher | 从噪声经过多步积分生成蒸馏目标 | 只通过 FM 损失训练 |
| 工作策略的图像主干和 `fusion_moe` | 将深度图和状态变成 Teacher/Student 使用的 condition | 由 `backbone_mode` 决定 |
| 独立的原 AERO 参考模型 | 为诊断保留固定 AERO 终端、评分和真实成本对照 | 整个模型冻结 |

**冻结旧 head 的权重，不等于原 AERO 的输出保持不变。** 如果把它接在已经变化的主干后面，输入 condition 变了，输出也会变。因此诊断中的原 AERO 对照必须使用独立固定的主干、MoE 和旧 head，不能把工作策略的新特征送给旧 head 后仍称为固定 baseline。

当前状态分支 `state_backbone` 是无参数的 `nn.Sequential()`；状态仍经过原有的归一化和 primitive 坐标变换。这里所说的“主干微调”不改变状态单位、primitive 排列、轨迹时长或真实成本定义。

## 2. 旧 yopo_head 在原 AERO 训练中确实参与优化

原 AERO 的完整路径是：

```mermaid
flowchart LR
    D[深度图] --> E[图像主干]
    S[速度 / 加速度 / 相对目标] --> N[归一化与 primitive 变换]
    E --> M[MoE 融合]
    N --> M
    M --> H[旧 yopo_head]
    H --> A[15 个终端 e]
    H --> C[15 个成本 c]
    A --> P[原 StateTransform / Poly5]
    P --> J[真实轨迹成本 J]
    J --> L[轨迹损失]
    J --> T[detach 后作为成本标签]
    T --> R[评分损失]
    C --> R
```

旧 head 的终端输出经过 `tanh`，成本经过 `softplus`。原训练优化器包含整套策略参数：轨迹损失通过终端与多项式反传到旧 head 和特征层；评分损失通过 `c` 反传到旧 head 和特征层。成本标签端 detach，避免把监督标签当成可优化输出。

因此，“旧 `yopo_head` 不训练”只适用于新的 AERO-Flow 流程，不能套到原 AERO 的训练。相关入口见 [yopo_trainer.py](../policy/yopo_trainer.py) 的 `forward_and_compute_loss` 和 [yopo_network_moe.py](../policy/yopo_network_moe.py) 的 `forward_baseline`。

## 3. 离线 Target V2：原 AERO 提供参照，缓存不会随解冻更新

```mermaid
flowchart LR
    O[离线观测与地图] --> A[固定原 AERO / 旧 yopo_head]
    A --> R[原 AERO 终端与真实成本]
    R --> P[AERO 周围 / anchor / Sobol 候选]
    P --> J[候选解码与真实轨迹成本评估]
    J --> Q[相对 AERO 的质量筛选 / 多样性选择]
    R --> Q
    Q --> V[Target V2 缓存]
    V --> F[训练时为 FM 抽取目标]
```

Target V2 按 primitive 保存目标终端、权重和有效 mask。当前全量构建器对采样提案计算真实轨迹成本，再进行质量与多样性筛选，并没有对每条提案做梯度轨迹优化。质量门限来自固定原 AERO 的真实轨迹成本；没有合格提案时可退回原 AERO 终端。这些标签是在既定观测、地图和代价定义下离线生成的，不是每个训练 iteration 重新计算的“当前最优答案”。

解冻只改变观测到 condition 的映射，继续读取原缓存，不重写缓存或原 AERO checkpoint。缓存的来源身份必须与所选原 AERO、数据和物理配置保持一致。缓存质量、地图代价或观测覆盖存在的问题，不会因解冻自动消失。

实现入口：[flow_targets_v2.py](../policy/flow_targets_v2.py)。

## 4. 每个 iteration：先更新 Teacher，再更新 Student 和指定主干

```mermaid
flowchart TD
    O[当前 batch 的深度图与物理状态] --> E[工作策略图像主干与 MoE]
    E --> C[condition]
    C --> CD[detach condition]
    V[Target V2 抽样 / FM 噪声与时间] --> FM[FM 损失]
    CD --> FM
    FM --> FU[只更新 flow_head]
    FU --> T[更新后的 Teacher 多步采样]
    CD --> T
    Z[配对高斯噪声] --> T
    Z --> S[Student 输出 e / c / c_safe]
    C --> S
    T --> TD[detach Teacher 终端]
    TD --> LD[终端蒸馏损失]
    S --> LD
    S --> J[e 解码 / Poly5 / 真实成本 J]
    J --> LP[可微轨迹损失]
    J --> JL[detach 总成本与安全成本标签]
    JL --> LC[成本回归与排序损失]
    S --> LC
    LD --> U[联合 Student 损失]
    LP --> U
    LC --> U
    U --> SU[更新 Student 与模式允许的主干参数]
```

一轮的梯度边界如下：

| 步骤 | 可更新的参数 | 不更新的参数 |
|---|---|---|
| FM step | `flow_head` | 工作主干、MoE、Student、旧 head、固定参考模型 |
| Student step，`frozen` | `student_head` | 全部 AERO 参数、Teacher、固定参考模型 |
| Student step，`partial/full` | `student_head` 与指定图像层、MoE | Teacher、旧 head、其余冻结层、固定参考模型 |

FM 使用 detach 的特征。Teacher 的积分与蒸馏标签不建立反向图；Student 不通过 Euler 步骤优化 Teacher。Student 分支保留 condition 的梯度，联合损失才可能更新解冻层。

Student 总损失仍是：

```text
L_student = lambda_distill * L_distill
          + trajectory_weight * L_trajectory
          + score_weight * L_score_system
```

`L_trajectory` 来自解码后真实成本 `J`，在每个 primitive 内对 K 条候选做 SoftMin 加权；权重 detach，J 保留梯度。评分系统以 `J.detach()` 和安全成本的 detached 副本训练回归与排序；预测端 `c/c_safe` 经共享 Student 层仍能反传到可训练主干。在线 `c` 已表示总成本，不再额外加 `c_safe`。

两个优化器分别负责 Teacher step 和 Student step。解冻主干使用 Student 优化器中的独立参数组、学习率 `backbone_lr`；Student 自身仍使用 `student_lr`。`global_step` 每完成一次双步骤 iteration 加 1。

实现入口：[aero_flow_train.py](../policy/aero_flow_train.py)、[aero_flow_network.py](../policy/aero_flow_network.py)、[aero_flow_loss.py](../loss/aero_flow_loss.py)。

## 5. 三种模式精确解冻什么

| `--backbone-mode` | 图像主干可训练层 | MoE | 旧 `yopo_head` |
|---|---|---|---|
| `frozen`，默认 | 无 | 冻结 | 冻结 |
| `partial` | ResNet `layer4` 与 `output_layer` 投影 | 训练 | 冻结 |
| `full` | 全部图像主干 | 训练 | 冻结 |

三种模式均固定 BatchNorm 的 running mean、running variance 和批次计数，避免训练数据重新估计这些统计量。解冻块中可学习的 BatchNorm 仿射参数与 running statistics 是两回事：统计量固定并不要求把该块所有参数重新冻结。

建议先比较 `frozen` 和 `partial`。`full` 作为同条件第三组，用来检验扩大解冻范围的收益与代价。`backbone_lr=1e-5` 是本次实验起点，并非已经验证的最佳学习率。

## 6. 以相同完整 checkpoint 开三个新实验

`--init-checkpoint` 表示用 AERO-Flow checkpoint 的模型权重初始化新实验；训练格式与推理格式均可作为来源。工作主干、Teacher 和 Student 均继承已有权重，按新配置设置解冻范围和优化器。它不恢复旧 optimizer 动量、训练 RNG、epoch/offset 或 `global_step`，新实验从第 0 步开始记录；`--epochs` 表示新实验的轮数。

`--resume` 才表示恢复已有训练状态。它必须匹配原实验的配置与优化器契约，不能与 `--init-checkpoint` 混用。要把已有 frozen 模型改为 partial/full 做对照，应使用 `--init-checkpoint`，不能把更改参数组伪装成原实验的 resume。新输出目录不能覆盖初始化来源目录。

[aero_flow_partial.yaml](../config/aero_flow_partial.yaml) 只列出本次变化的字段。加载器不支持 `extends`：未列字段来自 `AeroFlowConfig` 类默认值，**不会自动继承或合并另一份 YAML**。例如这里继承的 Student 学习率为 `3e-4`，而 `aero_flow.yaml` 显式设置为 `2e-4`；对照实验可传 `--student-lr 0.0002` 统一。请使用 `--check-config` 核对完整生效配置。

先只检查配置，不启动训练：

```bash
python train_aero_flow.py \
  --config config/aero_flow_partial.yaml \
  --init-checkpoint saved/AeroFlow_6/best.pt \
  --backbone-mode partial --backbone-lr 1e-5 \
  --k-train 8 --k-eval 8 \
  --check-config
```

以下是三组正式训练命令模板；本文列出命令不代表已经启动训练。所有组都从同一个 `saved/AeroFlow_6/best.pt` 开始，使用相同 seed、K 和其他训练参数，不能先训练一组再用那组结果初始化下一组。

```bash
python train_aero_flow.py \
  --config config/aero_flow_partial.yaml \
  --init-checkpoint saved/AeroFlow_6/best.pt \
  --backbone-mode frozen --backbone-lr 1e-5 \
  --k-train 8 --k-eval 8 --seed 42 \
  --run-dir saved/AeroFlow_ablation_frozen \
  --wandb-group backbone_ablation

python train_aero_flow.py \
  --config config/aero_flow_partial.yaml \
  --init-checkpoint saved/AeroFlow_6/best.pt \
  --backbone-mode partial --backbone-lr 1e-5 \
  --k-train 8 --k-eval 8 --seed 42 \
  --run-dir saved/AeroFlow_ablation_partial \
  --wandb-group backbone_ablation

python train_aero_flow.py \
  --config config/aero_flow_partial.yaml \
  --init-checkpoint saved/AeroFlow_6/best.pt \
  --backbone-mode full --backbone-lr 1e-5 \
  --k-train 8 --k-eval 8 --seed 42 \
  --run-dir saved/AeroFlow_ablation_full \
  --wandb-group backbone_ablation
```

这些 `run-dir` 应是尚不存在的新目录；重复实验换新名字。省略 `--run-dir` 则沿用自动分配 `saved/AeroFlow_N` 的行为。后续闭环对照统一使用 `--num-samples 8`，并固定地图、起终点、trial 种子、控制参数及评测版本。

## 7. 在线仍只有 Student，没有 Teacher 积分或旧 head 选路

```mermaid
flowchart LR
    O[新深度图与无人机状态] --> E[checkpoint 中的图像主干与 MoE]
    E --> C[condition]
    C --> S[Student 单步前向]
    Z[每个 primitive 的 K 条噪声] --> S
    S --> EC[e 与总成本 c]
    EC --> I[全部 15*K 中选最小 c]
    I --> D[选中 e 限幅 / 原 StateTransform 解码]
    D --> W[旋转与位置平移到世界系]
    W --> P[Poly5 轨迹]
    P --> U[控制参考]
```

完整 checkpoint 保存的 Teacher 不参与这个在线路径。旧 `yopo_head` 和固定原 AERO 参考模型也不参与 Student 选路。主干解冻后的权重随 checkpoint 一起部署；ROS 推理统一使用评估模式。

`num_samples=8` 意味着 15×8=120 个候选，并不是 MoE 有 8 个专家。增大 K 会扩大候选池，也会增加从成本估计误差中选出错误低分候选的机会；它不替代生成质量或排序质量的验证。

实现入口：[aero_flow_ros_adapter.py](../policy/aero_flow_ros_adapter.py)、[aero_flow_ros_node.py](../policy/aero_flow_ros_node.py)。

## 8. 实验中需要重点看什么

- **Teacher 的特征漂移。** FM 对主干 detach 只限制当前步的梯度；Student 更新主干后，下个 batch 的 Teacher 输入仍然改变。比较 FM 验证误差、Teacher 候选真实成本与蒸馏误差，避免只看 Student 总 loss。
- **生成与排序分开评估。** 同一候选池中，最小真实 J 的候选衡量可达到的生成质量；按预测 c 选中候选的真实 J 衡量实际选择质量。若前者改善而后者恶化，应优先处理评分，而不是继续扩大解冻范围或 K。
- **旧特征遗忘。** partial/full 允许改变原 AERO 表示。检查固定诊断集及不同地图的表现；固定 AERO 对照必须保持原权重，不能随工作主干一起变化。
- **越界与硬限幅。** Student 的 raw e 仍可能超出 `[-1,1]`，真实轨迹解码继续限幅。超界维度的轨迹梯度可能被限幅截断；本次解冻没有修改这个损失机制。持续记录 raw 越界率及各维蒸馏误差。
- **真实闭环成功率。** 最终仍以相同评测协议下的无碰撞到达率判断收益。训练损失降低、预测成本降低或到达率提高，都不能单独替代安全成功率。
- **资源与训练稳定性。** 解冻会保留更多图像特征反向图并增加梯度和优化器状态；K 从 4 到 8 也会增加候选成本计算量。需要调整 batch size 时，三组同步调整，并记录更新数与已见观测数。

本次机制没有增加在线硬安全筛选，也没有更改地图 ESDF、YOPOLoss 权重、终端解码或 ROS 控制计时。若这些环节本身造成失败，需要独立实验定位。

## 9. 训练状态与推理权重分开保存

训练恢复需要优化器、随机数状态和训练进度；在线推理只需要模型及其配置。现在两类文件分别保存，避免每次启动 ROS 节点都加载训练动量和不断增长的历史日志。

| 文件 | 保存内容与用途 | `--resume` | `--init-checkpoint` |
|---|---|---|---|
| 新 `best.pt`、`epochN.pth`、`final.pt` | 完整策略张量、两个优化器、RNG、进度、最佳结果与必要身份；用于继续训练 | 支持 | 支持，重新创建优化器和进度 |
| `best_inference.pt`、`epochN_inference.pt`、`final_inference.pt` | 完整策略张量和必要配置、身份；不含 optimizer、RNG 或训练历史 | 不支持，会明确拒绝 | 支持，重新创建优化器和进度 |
| 旧版完整 checkpoint | 仍兼容原有模型、优化器和历史结构 | 支持 | 支持 |

这里的“推理权重”是去除训练状态后的文件，**仍保留完整 policy 张量，包括 Teacher 参数**。本次没有裁剪 Teacher 网络参数或更改 Student 数值路径；Teacher 在线仍不执行。文件小不等于网络每帧计算量发生变化。

新训练 checkpoint 不再嵌入完整 `history`。训练进度、优化器动量与 RNG 仍可恢复，因此去掉历史列表不等于重新开始训练。日志保存在各自 run 目录；恢复后的新目录记录本次运行段，原目录保留之前的日志。比较跨恢复过程的曲线时应结合来源目录与新目录，不能把新目录的日志长度当成全部已完成训练步数。

从旧版含 `history` 的文件恢复时，为兼容原有行为仍继承该历史；`parameters.json` 和 `run_summary.json` 中的 `history_scope` 会标记为 `includes_source_checkpoint`。从新版文件恢复则标记为 `current_run`，不要求源日志存在。

自动保存规则为：

| 保存时机 | 训练恢复文件 | 推理文件 |
|---|---|---|
| 验证出现更好的结果 | 保留不可变 `best_step_XXXXXXX.pt`，更新 `best.pt` 别名 | 更新 `best_inference.pt` |
| 每完成 20 个 epoch | `epoch20.pth`、`epoch40.pth` 等 | `epoch20_inference.pt`、`epoch40_inference.pt` 等 |
| 训练结束 | `final.pt` | `final_inference.pt` |
| 初始化、恢复起点 | `update_0.pt`、`resume_start.pt` | 不为这些快照自动导出，可按需手动转换 |

当前代码已暂停周期 `step_*.pt` 保存，`save_interval` 仅触发日志落盘；本次修改保留这一设置。

已经启动的训练进程不会自动重新加载修改后的 Python 源码。它继续按启动时的逻辑保存；之后新启动或恢复的进程才使用新的保存机制。可以在现有训练继续运行时，选取已经完成的不可变快照导出推理文件。

### 将已有模型转换为推理文件

转换入口为 [export_aero_flow.py](../export_aero_flow.py)。转换读取已有文件，生成新的推理文件，不更新模型权重或原训练状态：

```bash
python export_aero_flow.py \
  --checkpoint saved/AeroFlow_13/best_step_0251000.pt \
  --output saved/AeroFlow_13/best_inference.pt
```

该示例固定使用 step 251000 的模型。训练继续时，`best.pt` 可能被替换，所以转换运行中实验应优先选择 `best_step_*.pt` 或已完成的 `epochN.pth`；不要读取还在写入的 `.tmp` 文件。示例生成的 `best_inference.pt` 也不会自动追随旧训练进程后续更新的 `best.pt`，需要在选择新的稳定快照后再次转换。

已有不同输出时默认拒绝覆盖；确认需要将输出替换为新来源时，显式加 `--overwrite`。若要永久保留某个 step 的部署版本，可以将输出改为 `best_step_0251000_inference.pt`。

### 推理与恢复分别使用哪个文件

模型加载检查优先使用推理文件：

```bash
python test_aero_flow_ros2.py \
  --checkpoint saved/AeroFlow_13/best_inference.pt \
  --num-samples 8 --check-model
```

`--check-model` 加载模型并预热，不创建 ROS 节点或发布控制指令。正式评测也可以把 `--checkpoint` 指向同一个推理文件；旧完整 checkpoint 仍可作为推理输入，只是会读取其中额外的训练状态。

需要继续同一优化过程时，使用对应训练文件 `best.pt`、`epochN.pth` 或 `final.pt` 传给 `train_aero_flow.py --resume`，并提供与来源兼容的训练配置。不能将 `best_inference.pt` 传给 `--resume`，因为它没有可恢复的优化器和 RNG。

需要以该模型为起点开新实验时，两种格式都可以传给 `--init-checkpoint`；仍遵守第 6 节的新实验语义，不恢复旧优化器和训练计步。它不能与 `--resume` 同时使用。
