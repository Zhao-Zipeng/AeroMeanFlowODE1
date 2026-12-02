# AeroMeanFlowTIO：当前方法逻辑总结

本文总结本次会话中已接入代码的 harmonic 训练方案。公式描述当前方法，性能收益属于待验证假设；不将代数测试或接口测试视为真实飞行结果。

## 1. 核心定位

AeroMeanFlowTIO 面向无人机局部轨迹规划：在深度观测、当前状态和目标条件下，通过一步 MeanFlow 生成多个候选，用调和排序的真实轨迹成本进行训练，再由学习到的评分器在部署时选出一条执行。

中心问题是：**在固定候选数量和一步生成预算下，怎样让候选池包含更多可用的优质轨迹，并可靠地选出其中较好的一条？**

当前方法由三个相互配合的部分组成：

| 部分 | 主要作用 | 对应问题 |
| --- | --- | --- |
| MeanFlow 分布学习 | 学习缓存中的条件多目标轨迹分布 | 候选从哪里来 |
| harmonic 轨迹优化 | 按质量排名分配真实成本梯度 | 如何改善生成候选 |
| 成本预测与排序 | 学习候选的成本和相对优劣 | 部署如何选中好轨迹 |

TIO 是当前实验系列标识；本文不额外赋予未经约定的英文全称。

## 2. 输入、输出与部署流程

输入包括深度图、当前速度/加速度和目标信息。预训练 AERO 图像主干与 MoE 输出对应 3×5 空间方向的条件特征。

每个方向的条件特征、方向几何、9D 高斯噪声和时间编码输入共享 MeanFlow head。生成终端表示为：

```text
[delta_yaw, delta_pitch, radius, vx, vy, vz, ax, ay, az]
```

同一共享网络还输出总成本预测 c 和辅助安全成本预测 c_safe。终端经 clamp、几何解码及五次多项式构造，得到物理轨迹。

默认每个方向 K=8，共 15×8=120 个候选。部署过程为：

```text
深度图、状态、目标
    → AERO 条件特征
    → 一步 MeanFlow 生成 15×K 个候选，同时预测成本
    → 在全部候选中选择预测总成本最低者
    → 解码终端并构造 Poly5 控制参考
```

选优依据是预测总成本 c。辅助安全预测不与 c 再相加，也没有在当前接口中构成硬安全过滤。

## 3. 训练目标与当前参数

用户当前使用的参数对应：

\[
L_{\mathrm{total}}=0.5L_{\mathrm{MF}}+L_{\mathrm{harm}}+L_{\mathrm{score}}.
\]

三个系数是外层权重，不表示三类梯度的实际占比。各项数值尺度、梯度范数和方向都会影响最终更新。

| 参数 | 当前运行命令中的值 | 含义 |
| --- | --- | --- |
| epochs | 100 | 训练总轮数 |
| batch_size | 64 | 每批观测数 |
| backbone_mode | full | 微调图像主干与 MoE；旧输出头和 BN 统计仍按实现冻结 |
| student_lr / backbone_lr | 2e-4 / 1e-5 | 生成评分网络 / 可训练主干学习率 |
| k_train / k_eval | 8 / 8 | 每方向训练 / 固定验证候选数 |
| trajectory_weighting | harmonic | 调和排序成本归约 |
| lambda_mf | 0.5 | MeanFlow 分布损失外层权重 |
| trajectory_weight / score_weight | 1.0 / 1.0 | 轨迹 / 评分系统外层权重 |
| meanflow_time_steps | 50 | 训练流时间离散采样网格 |

这里是用户命令的生效设置，不是 YAML 全部默认值；命令行覆盖 YAML。

## 4. MeanFlow：学习多解分布与一步生成

训练数据来自固定的 Target V2 加权多目标缓存。每个有效方向按缓存权重随机抽取一个目标 a，不是始终选择最优目标，也不先将多个目标平均成一个终端。

采样独立高斯噪声 epsilon 和流时间 t，构造：

\[
z_t=(1-t)a+t\epsilon,\qquad v=\epsilon-a.
\]

采用 fixed-b=0 的直接生成参数化，通过 MeanFlow identity 和 JVP 构造停止梯度的回归目标。中间时间用于分布监督；部署端点为：

\[
e_\theta=g_\theta(h,\epsilon,1).
\]

`meanflow_time_steps=50` 表示从 `{1/50,2/50,...,1}` 抽取训练时间，每次只抽一个值。它不表示推理迭代 50 次，部署仍是一步生成。

MeanFlow 让任务成本优化继续受到缓存目标分布的约束，有助于保留多解结构；它不是严格的模式保持保证。

参数化相关来源：[One-Step Generative Policies with Q-Learning: A Reformulation of MeanFlow](https://arxiv.org/abs/2511.13035)。当前工程使用真实局部轨迹成本，没有 Q 网络、Bellman 目标或独立 Teacher。

## 5. 真实轨迹成本：优化当前生成的候选

分布监督之外，另采样 K 条部署噪声，在 t=1 生成候选，并解码计算：

\[
J=J_{\mathrm{smooth}}+J_{\mathrm{safe}}+J_{\mathrm{goal}}.
\]

三个成本分别衡量平滑、避障和目标引导，其物理权重沿用原 YOPOLoss。J 保留从轨迹到终端、再到生成网络的梯度。

在 batch=64、15 个方向、K=8 时，每批生成 7680 条用于轨迹优化的候选。它们是局部候选轨迹，不是 7680 次完整飞行 rollout。

harmonic 使用这些当前生成候选的真实 J 排序，不使用预测评分 c 排序，也不修改缓存目标采样权重。

## 6. harmonic 的具体作用

### 6.1 排序与加权

每个方向内，将 K 条真实成本升序排列：

\[
J_{(1)}\le J_{(2)}\le\cdots\le J_{(K)}.
\]

第 1 名最好。令：

\[
H_K=\sum_{i=1}^{K}\frac1i,\qquad w_{(i)}=\frac{1}{iH_K}.
\]

轨迹损失为：

\[
L_{\mathrm{harm}}=\frac1{BP}\sum_{b,p}\sum_{i=1}^{K}w_{b,p,(i)}J_{b,p,(i)}.
\]

其中 P=15。排名与权重停止梯度，真实成本保留梯度。

K=8 时，权重从好到差约为：

```text
[0.3679, 0.1840, 0.1226, 0.0920, 0.0736, 0.0613, 0.0526, 0.0460]
```

前三名合计约 67.5%，其余候选仍有改善信号。这些权重是成本梯度系数，不是部署选择概率，也不是固定噪声槽的权重。

### 6.2 梯度如何进入网络

\[
\nabla_\theta L_{\mathrm{harm}}=\frac1{BP}\sum_{b,p,i}w_{b,p,(i)}\nabla_\theta J_{b,p,(i)}.
\]

梯度沿 `J → Poly5 轨迹 → 终端 e → 生成网络` 回传。当前较好的候选获得更大系数，其他候选仍参与成本优化。

不同候选共享网络参数，所以正权重不保证每条轨迹更新后都变好。候选梯度可能冲突，MF 和评分梯度也会共同影响更新。

### 6.3 平局与有效性

同成本样本平分对应名次段的权重；全平局时使用均匀权重。该规则与终端分支零初始化兼容，避免固定样本索引获得优待。

非有限成本直接报错。有效候选 mask 表示数值有效，不表示无碰撞。若存在部分无效候选，按每组有效候选数计算调和归一化。

`tau_plan` 在 harmonic 模式下不起作用。`trajectory_weight` 仍控制整个轨迹项相对 MF 与评分损失的强度。

## 7. 为什么 1/rank 对应多个 Best-of-k 目标

固定观测与方向，定义：

\[
F_m(\theta)=\mathbb E\left[\min_{i=1,\ldots,m}J_i\right].
\]

它表示从当前生成分布抽 m 条轨迹后，真实最优轨迹的期望成本。目标为：

\[
F_{\mathrm{harm},K}=\frac1{H_K}\sum_{m=1}^{K}\frac{F_m}{m}.
\]

有限预算的调和组合思想来自 [TailRL 第 4.1 节](https://arxiv.org/html/2609.02987v1#S4.SS1)。这里在可微成本上重新推导路径导数，不直接套用原文的 score-function advantage。

一次采样 K 条，对所有大小为 m 的子集平均最小成本，可得到 F_m 的样本估计。排序后的组合系数满足：

\[
\sum_{m=1}^{K-i+1}\frac1m\frac{\binom{K-i}{m-1}}{\binom Km}=\frac1i.
\]

因此，多预算子集目标恰好化为：

\[
\widehat F_{\mathrm{harm},K}=\sum_{i=1}^{K}\frac{J_{(i)}}{iH_K}.
\]

这使用了排序子集估计原理，相关来源为 [PKPO 第 3.1 节](https://arxiv.org/html/2505.15201v1#S3.SS1)。实现只需要一次排序，无需枚举子集。

直观例子：三个候选 A、B、C 按成本从好到差排列。B 虽然不是整组赢家，但在不包含 A 的子集中可以成为赢家；C 在只抽到自己时也有价值。调和组合因而给所有排名分配正权重。

理论解释依赖固定条件下的独立采样，以及可微性、允许交换求导与期望等条件。成本可积时有限阶目标可定义；不直接声称它等于无界成本上的无限阶 log-tail 目标。

## 8. 与原 SoftMin 的差异

原 AeroMeanFlow 已经使用全部候选进行 SoftMin 成本优化：

\[
w_i^{\mathrm{soft}}=\operatorname{sg}\left[\frac{e^{-J_i/\tau}}{\sum_je^{-J_j/\tau}}\right].
\]

因此，本次新增点不是“首次使用非赢家样本”，而是更换梯度分配与目标解释。

| 方面 | SoftMin | harmonic |
| --- | --- | --- |
| 权重依据 | 成本差与温度 | 真实成本排名 |
| 成本差增大 | 权重可能指数集中 | 无平局时排名系数不变 |
| 规划温度 | 使用 tau_plan | 不使用 |
| 较差候选 | 权重可能极小 | 保留倒数排名权重 |
| 成本接近 | 接近均匀 | 仍偏向较好排名；精确平局对称处理 |

对示例成本 `[0.1,0.3,0.5,0.8]`：

| 成本 | SoftMin，tau=0.2 | harmonic |
| --- | ---: | ---: |
| 0.1 | 0.6521 | 0.48 |
| 0.3 | 0.2399 | 0.24 |
| 0.5 | 0.0883 | 0.16 |
| 0.8 | 0.0197 | 0.12 |

harmonic 在此例中把更多梯度系数分配给后续候选。但它不总比 SoftMin 更均匀；当所有成本接近时，反而可能更集中。

排名权重不依赖成本差，不意味着整体优化对成本尺度不敏感：J 的值及路径梯度仍进入总目标。

## 9. 评分系统与训练—推理连接

评分器学习总成本回归、安全成本回归及候选间排序。真实成本作为评分标签时 detach，评分预测仍可经共享层影响网络。

当前评分系统为：

\[
L_{\mathrm{score}}=L_{\mathrm{reg}}+0.1L_{\mathrm{rank}}+0.5L_{\mathrm{safe}}+0.1L_{\mathrm{safe\ rank}}.
\]

评分监督继续覆盖全部候选，排序归一化跨每个观测的全部 15K 条候选。

部署时：

\[
(p^*,i^*)=\arg\min_{p,i}c_{p,i}.
\]

真实选中成本可以分解为：

\[
J_{\mathrm{selected}}=J_{\mathrm{oracle}}+\mathrm{selection\ regret}.
\]

harmonic 希望改善候选池；评分器需要将这种改善转化为实际选中轨迹的收益。仅 oracle 变好而评分误差变大，未必改善闭环表现。

## 10. 适用边界与研究定位

1. **高质量多个样本不等于不同运动模式。** 同一绕障通道中的多条相似轨迹也能占据全部高排名；当前损失没有显式模式识别或排斥机制。
2. **各方向内部优化与全局部署选优不同。** 当前对每个方向的 K 个样本分别加权，保持了方向内训练信号；不能把固定从 15 个方向各抽 K 条当成单一分布的 15K 个 iid 样本。
3. **较差候选仍会消耗优化能力。** 若它们可以改善，这可能扩大可用候选池；若长期不可用，也可能拖慢最佳候选优化。
4. **尾部质量目标不是硬安全约束。** 数值有效不等于无碰撞；clamp 和真实成本定义中的边界仍影响梯度。低成本必须确实对应可执行轨迹。
5. **多预算加权和改善不保证所有预算同时改善。** 共享参数可能造成目标冲突；K_train=8 的有限阶解释不自动保证 K_eval>8 的收益。
6. **局部成本改善不等于完整任务成功。** 仍需考虑重规划、评分误差和闭环执行。

推荐的贡献表述：**在一步条件轨迹生成中，通过有限阶 Best-of-k 调和组合指导真实成本优化，使多个有价值的候选共同接受训练，并利用学习到的评分器支持固定预算下的在线选优。**

当前实现体现了目标与工程适配；不声称新创了尾似然原则、首次使用多候选训练，或已经证明多模态保持。

## 11. 训练日志应如何理解

新增本地诊断为：

| 指标 | 含义 |
| --- | --- |
| planning/top1_weight | 最大候选权重 |
| planning/top3_weight | 三个最大权重之和 |
| planning/effective_candidates | 1/sum(w^2)，权重集中程度 |

K=8、无平局且全部有效时，上述值约为 `0.3679、0.6746、4.836`，基本由权重规则决定。它们用于检查实现及比较 SoftMin，不能证明候选质量或模式覆盖提高。当前 W&B 精简模式不默认展示全部细项，本地记录保留这些指标。

不同轨迹归约的 loss 数值不可直接比较。应采用统一口径观察候选真实成本、oracle、预测选中真实成本、selection regret、可行候选覆盖和闭环安全成功率。

## 12. 当前运行命令与实验命名

在项目根目录运行：

```bash
conda activate aero

python train_aero_flow.py \
  --config config/aero_meanflow.yaml \
  --epochs 100 \
  --batch-size 64 \
  --device cuda:0 \
  --backbone-mode full \
  --student-lr 2e-4 \
  --backbone-lr 1e-5 \
  --k-train 8 \
  --k-eval 8 \
  --trajectory-weighting harmonic \
  --lambda-mf 0.5 \
  --trajectory-weight 1.0 \
  --score-weight 1.0 \
  --meanflow-time-steps 50 \
  --wandb-project AERO-MeanFlowTIO \
  --wandb-mode online
```

当前 harmonic 训练的自动保存目录与 W&B 默认运行名为 `AeroMeanFlowTIO_1、AeroMeanFlowTIO_2…`，从 1 开始、按已有最大编号递增。W&B project 为 `AERO-MeanFlowTIO`。目录内仍使用 `best.pt`、`epochN.pth`、`final.pt` 等文件名。

SoftMin 对照将 `--trajectory-weighting harmonic` 改为 `softmin`；其自动目录沿用 `AeroMeanFlow_N`。W&B project 由 YAML/CLI 单独决定，并不随加权模式自动切换。

不指定 resume 或 init-checkpoint 时，从 AERO 预训练表征初始化并新建 MeanFlow head。续训必须保持加权模式一致；旧 checkpoint 缺少该字段时按 SoftMin 解释。切换损失应使用 init-checkpoint 开始新实验。

## 13. 实现位置与已有验证范围

| 文件 | 作用 |
| --- | --- |
| [meanflow_head.py](../policy/models/meanflow_head.py) | 共享生成与评分网络 |
| [meanflow_loss.py](../loss/meanflow_loss.py) | 分布监督、部署端点生成、联合损失 |
| [flow_planning.py](../policy/flow_planning.py) | 真实成本、SoftMin 和调和排序归约 |
| [aero_flow_loss.py](../loss/aero_flow_loss.py) | 根据配置选轨迹项，合成评分损失与诊断 |
| [aero_flow_config.py](../config/aero_flow_config.py) | 配置与模式校验 |
| [aero_meanflow.yaml](../config/aero_meanflow.yaml) | 当前默认方法与 W&B project |
| [aero_flow_checkpoint.py](../policy/aero_flow_checkpoint.py) | 自动命名、续训检查、导出 |
| [aero_flow_network.py](../policy/aero_flow_network.py) | 推理全局最低预测成本选择 |

本次会话先前已完成调和归约的子集目标与梯度核对、平局对称性、有效掩码、有限差分，以及训练/验证/续训/导出接口测试。相关 CPU 测试使用解析安全场，不代表真实地图 GPU 训练或闭环收益；本文不报告未经读取核对的新训练结果。

