# AERO-Flow：从数据构建到单步部署的完整流程、实验复盘与建议

整理日期：2026-09-08。项目：`/home/zp/AERO/AERO_FLOW/AERO_1`。

本文依据当前代码、冻结 Target V2 元数据、已有阶段审计报告、`saved/AeroFlow_0` 训练记录及 forest/map0 五轮闭环结果整理。本文仅新增说明文档，没有更改训练、数据、损失、OI 阈值或启动新实验。

## 1. 总结：这个思路是否合适？

**适合作为一个值得继续验证的研究方案，目前已经完成训练到模拟器部署的工程闭环；但尚不足以认定它在安全性、未见地图泛化或综合性能上优于原 AERO。**

核心思想可以概括为：

> 先用原 AERO 和可计算轨迹成本，构建每个 primitive 的高质量、多候选终端分布；用 Flow Matching Teacher 学习该分布，再让一个噪声条件的单步 Student 同时输出终端参数与成本，接受蒸馏、可微轨迹优化和评分监督。部署只运行 Student，选择预测成本最低的候选并生成控制轨迹。

该设计兼顾了三个目标：多候选表达、任务成本优化、单步部署速度。当前主要瓶颈更可能位于 Student 的目标平衡、候选评分与训练/闭环数据和安全定义的差异，而不只是 Flow 积分步数。

阅读本文时始终区分：

| 名称 | 实际含义 | 不等同于 |
|---|---|---|
| Target V2 / `q_V2` | 离线构建的有限加权终端目标集合 | 已训练好的神经网络权重 |
| Flow Teacher | 通过 FM 学习 `q_V2` 的速度场网络 | 原 AERO、在线安全检查器 |
| Student | 从条件和噪声直接输出 `e/c/c_safe` 的新网络 | 旧 AERO head、旧独立 CostHead |
| “真实成本” `J` | 当前程序定义的可微轨迹代价 | 无偏真实世界回报、碰撞真值 |
| OOR | 原始归一化参数越界 | 碰撞率、NaN、控制指令越界率 |
| safety-success | 满足当前 OI 阈值且到达目标 | 精确几何接触判定或实飞安全保证 |

## 2. 方案如何从最早的 AERO 演变而来？

### 2.1 原 AERO

原 AERO 的主结构是：深度图和状态经过表征网络，形成 3×5 共 15 个 primitive 条件；每个 primitive 生成一个确定性终端和一个成本，按成本选出一条。

原训练并非必须依赖人工标注的整段专家轨迹：终端可以通过可微多项式解码及轨迹成本获得训练信号，评分分支学习预测相应成本。

### 2.2 早期 Flow 阶段与当前最终方案的区别

早期 Phase 7–11 分别验证了目标构建、Flow 拟合、规划优化、独立候选评分和离线/在线集成。`prompt_all.txt` 中还曾提出 FM/Planning 交替更新 Flow、Cost 分支独立更新的方案。

**当前最终训练不是那个方案，也不是按顺序执行所有 Phase 脚本。**

| 项目 | 早期分阶段/交替 Flow 方案 | 当前统一 Student 方案 |
|---|---|---|
| 分布网络 | Flow | Flow Teacher |
| 轨迹 loss 更新谁 | 曾直接更新 Flow | 只更新 Student |
| 成本预测 | 曾使用独立 CandidateCostHead | Student 共享特征上的 `c/c_safe` 分支 |
| 在线生成 | 多步 Flow 采样 | Student 单次前向 |
| 优化器 | 取决于历史阶段 | Teacher Adam、Student Adam 各一个 |
| 正式入口 | 多个历史训练入口 | `train_aero_flow.py` |

历史报告中的“尚未 GPU 训练”“建议进入下一 Phase”等文字，是当时状态，不代表当前统一训练仍停留在那里。

### 2.3 与 Flow Q-Learning 的关系

FQL 将分布拟合交给 Flow，将价值优化与蒸馏交给独立单步策略，从而避免在部署时执行多步生成。当前方法借鉴的是这种职责划分。不同之处是：本项目直接通过已知地图下的轨迹成本优化 Student，并用成本监督训练评分分支；没有 Bellman/TD 更新，不是完整的 FQL actor-critic 复现，也不应把 `c` 称为学到的长期 Q 值。[原论文：Park、Li、Levine，Flow Q-Learning](https://arxiv.org/html/2502.02538v2)

## 3. 数据集究竟改动了什么？

### 3.1 原始数据没有变成一套在线采集的新轨迹数据

当前正式路径复用 `../DATASET` 中的深度图、位姿和环境点云。主要扩展发生在数据读取方式、观测身份固定，以及每条观测关联的终端分布缓存。

数据规模为：

| 层次 | 内容/规模 |
|---|---|
| 环境类别 | cave、forest、Pillar、wall |
| 子场景 | 每类 10 个，共 40 个 environment-scene 组合 |
| 原始观测总数 | 400,000 |
| 完整训练集 | 360,000 |
| 完整验证集 | 40,000 |
| 固定训练诊断集 | 400，每个 environment-scene 抽 10 条 |
| 固定验证诊断集 | 200，每个 environment-scene 抽 5 条 |

原始组织大致为：

```text
../DATASET/<environment>/
  0/ ... 9/                  深度 PNG
  pose-0.csv ... pose-9.csv   与图像对应的位置、四元数
  pointcloud-0.ply ...        场景障碍点云
```

文件读取见 [YOPODataset](../policy/yopo_dataset.py)。代码在每个 scene 内对图像与位姿一起按 90%/10%、`random_state=0` 划分。

**重要限制：这是同一地图内部的样本划分，不是训练地图与测试地图完全分离。** 固定 val200 是 val40000 的子集，不能解释为 40,000 条全量验证，更不能解释为未见地图测试。

### 3.2 状态和目标由“每次随机生成”改为“每条缓存观测固定”

原读取逻辑会随机生成速度、加速度和相对目标。若某张图的目标缓存生成后，下一次读取又换了速度/目标，缓存标签就不再对应当前输入。

因此，Flow 数据路径使用：

```text
环境/场景/图像名 → 稳定 sample_id
sample_id + observation_seed → 样本专用随机数种子
固定的深度、位置、旋转、速度、加速度、相对目标 → observation fingerprint
```

当前 `observation_seed=42`。同一图像对应的随机状态与目标跨 epoch 保持一致，训练时改变样本顺序和网络噪声，而不是偷偷改变缓存标签所对应的输入。

四元数从文件的 `wxyz` 转为 SciPy 所需的 `xyzw`。状态生成继续使用原项目的采样及坐标约定，包括生成相对目标时的姿态处理；并没有将缓存文件名当作足够的标签身份。

确定性路径还按需读取图像，而不是初始化时把所有深度图都解码到内存。训练深度使用最近邻 resize 到 96×160，并由 16-bit PNG 数值除以 65535 得到归一化输入。

这个改动有合理性，也有代价：**缓存一致性增强，但每张图不再在每个 epoch 看到新的状态/目标组合。** 后续可考虑每图多组固定状态、增量缓存或离线扩充，而不能直接取消确定性开关继续使用旧标签。

### 3.3 Target V1 为什么发展为 V2？

历史检查发现了两个不同的问题：

1. 仅从候选中挑“相对低成本且多样”的目标，不保证这些目标优于该 primitive 原来的 AERO 输出；均匀混合权重仍可能给较差候选分配质量。
2. 旧 SafetyLoss 按当前候选组决定局部 ESDF 裁剪区域，导致同一轨迹的安全成本可能随 chunk size、候选顺序或同组其他候选变化。

前置修复将安全查询改成固定 environment-scene 的完整 ESDF 域，使候选成本不再依赖同行候选。随后 V2 在多样性筛选之前加入 AERO 相对质量门槛。

见 [Phase 7.7 成本一致性审计](Flow_Phase7_7.md)、[Phase 7.8 Target V2](Flow_Phase7_8.md)。注意：这项修复不等于修复了所有 ESDF 域外/镜像/碰撞几何问题。

### 3.4 当前完整 Target V2 的构建算法

对每条固定观测的每个 primitive，执行以下操作：

1. 用冻结 AERO 得到原始参考终端 `e_AERO`，解码并计算该 primitive 的参考成本 `J_AERO`。
2. 生成 M=256 个归一化 proposal：64 个 AERO-centered、64 个 anchor-centered、128 个 Sobol。
3. 前两类是在中心附近加噪声并截断到 `[-1,1]`；Sobol 在归一化空间覆盖。这里是 proposal 生成与筛选，不是每个 proposal 都运行一个独立迭代优化器。
4. 对所有 proposal 使用相同坐标变换、Poly5 和成本定义计算 `J_j`。
5. 仅保留满足下式的有效候选：

   $$J_j \le J_{\mathrm{AERO}}+\epsilon,\qquad \epsilon=10^{-6}.$$

   代码使用与参考成本相同 dtype 的加法和比较；不能把 float32 阈值比较换成另一套 float64 差值判定。

6. 合格池为空时，只保存原 AERO 作为唯一 fallback，权重为 1。
7. 非空时按成本预选最多 20 个，再选最多 8 个不同终端。第一条最低成本，后续结合描述子 `[p(T/2), p(T), v(T)]` 的最小距离与成本：归一化距离减 `0.2×归一化成本`。
8. 对实际选中的 R 个目标分配权重：

   $$w_j=0.8\frac{\exp(-(J_j-J_{\min})/0.5)}{\sum_{l=1}^{R}\exp(-(J_l-J_{\min})/0.5)}+\frac{0.2}{R}.$$

质量门槛比较的是**同一 primitive 的原 AERO 终端成本**，不是该观测全局 AERO winner 的成本。它也不是无碰撞门槛：当原 AERO 本身不安全时，“不劣于 AERO”仍可能不安全。

实际 R 可以为 1–8，不能复制目标强行填满。填充位 mask=false、weight=0。数据中的 `aero_fallback` 是离线标签保底，**不是在线 Student 自动回退到 AERO**。

实现：[目标选择与验证](../policy/flow_targets_v2.py)、[完整缓存构建器](../data_process/build_flow_targets_v2_full.py)。

### 3.5 缓存字段、规模和身份

缓存目录 `flow_targets_v2_full/` 含 `train/`、`val/`、`metadata.yaml`、`manifest.json`。每个 observation 一个 NPZ，主要字段如下：

| 字段 | 单条观测形状 | 用途 |
|---|---|---|
| `target_params` | `[15,8,9]` | 归一化终端目标 |
| `target_weights` / `valid_mask` | `[15,8]` | 加权目标分布与填充 mask |
| `primitive_valid` / `num_valid_targets` | `[15]` | primitive 有效性与真实 R |
| `target_costs` | `[15,8,3]` | 三项已加权参考成本 |
| `target_source` / `fallback_mask` | `[15,8]` / `[15]` | 来源及离线保底标记 |
| `sample_id` / fingerprint | 标识信息 | 防止缓存与输入错配 |

M=256 是建库 proposal 数；R_max=8 是缓存目标槽位；K_train=4 是 Student 训练采样数；K_eval=8 是固定评估采样数。它们是不同概念。

完整建库共覆盖 6,000,000 个 observation-primitive 组、约 1.536 billion 个 proposal 评估，并不等于增加了 6,000,000 条独立观测。

当前冻结缓存的 M=256 以 [metadata.yaml](../flow_targets_v2_full/metadata.yaml) 为准。`traj_opt.yaml` 中旧通用 `flow_target.seed_num=64` 不能用来推断已生成完整 V2 的 M；正式 Student 训练是读缓存，不按这个旧值重新生成目标。

历史完整审计报告给出的 train/val 情况：

- Quality Gate 违规概率质量均为 0。
- 平均期望成本改善约 0.2021 / 0.2036，相对各 primitive 的 AERO 参考。
- R≥2 的组约 56.0% / 56.1%，fallback 组约 29.7% / 29.7%。
- 有效目标数不足 8、权重不均匀都是真实分布特点，不是坏数据。

以上是 [Phase 7.10A-R2 历史全量审计](Flow_Phase7_10A_R2.md) 的结论；本次文档整理没有重新扫描 400,000 个 NPZ。当前训练会核对元数据、manifest、源 AERO 和成本配置，并在每次读取时校验 sample ID、fingerprint 与缓存形状/权重。

## 4. 终端参数怎样变成实际轨迹？

网络原始输出：

$$e=[\Delta\psi,\Delta\theta,\rho,v_x,v_y,v_z,a_x,a_y,a_z]\in\mathbb R^9.$$

前三维不是世界系 xyz，而是 primitive 对应的角度偏移和半径参数。后六维也是 primitive 坐标系下的归一化速度/加速度。

处理顺序为：

```text
raw normalized e
  → clamp(-1,1)
  → 原 StateTransform：primitive 参数 → body-frame pT/vT/aT
  → rotation 转到 world；位置额外加起点平移
  → 给定起终点 p/v/a 与固定 T
  → 三轴五次多项式
```

当前半径范围 0–10 m，v/a 解码尺度为 6，轨迹时长：

$$T=\frac{2\,\text{radio_range}}{\text{vel_max_train}}=\frac{10}{6}\approx1.667\ \mathrm s.$$

每轴多项式 `p(t)=a0+a1*t+...+a5*t^5` 满足起终点位置、速度、加速度共六个约束。部署以新深度帧持续重规划，不是每次完整执行 1.667 s 才重新推理。

必须保持 primitive 的图像网格顺序与 lattice 逆序映射一致，不能只根据 `[15,...]` 的维度相同就认定物理索引一致。

`vel_max_train=6` 不是整条轨迹速度模长永远≤6 的硬约束；对终端参数 clamp 也不保证轨迹中间没有速度、加速度或净空违规。

## 5. 当前网络结构：Teacher 和 Student 分开训练

```text
深度图 + 物理状态 [v, a, 相对目标]
                │
       冻结 AERO representation
                │
      condition [B,73,3,5]
                │
       ┌────────┴─────────────────┐
       │                          │
 Flow Teacher                  单步 Student
 学习 q_V2                     condition + z + geometry
 只接受 FM                     共享 3×256 MLP
       │                          │
 Euler(condition,z)          ┌────┼─────┐
       │                     e    c   c_safe
    stop-gradient            │    │      │
       └────── 蒸馏 ─────────┘    │      │
                         轨迹成本/评分监督

在线：只有冻结 representation + Student → argmin(c) → Poly5 → 控制
```

冻结模块包括 image backbone、state backbone、fusion/MoE、原 AERO head；当前 state backbone 是无学习参数的 identity 路径。冻结也覆盖 BatchNorm buffers，不只是 `requires_grad=False`。

Teacher 和 Student 没有共享可训练参数；Student 的几何 buffer 从相同几何值克隆，不是共用 Teacher 的 embedding 网络。

Student 对每个 `(condition, primitive, z)` 输出一组对应的 `e/c/c_safe`：

- `e`: `[B,15,K,9]`，线性输出，无额外 tanh。
- `c`: `[B,15,K]`，softplus，预测已加权轨迹总成本。
- `c_safe`: `[B,15,K]`，softplus，辅助预测安全子成本。

让 e/c 从同一共享特征输出，与原 AERO 的联合输出思路一致，是合理的扩展。它不等价于一个可对任意外部轨迹 `e_external` 打分的通用 `c(h,e)` 网络；当前评分只和同一次条件/噪声生成的候选配对。

在线不把 `c_safe` 再加到 c 上，因为 c 的监督已包含安全成本。当前没有基于 `c_safe` 的硬安全 gate。

## 6. Loss 公式与梯度边界

### 6.1 Teacher：仅 Flow Matching

对每个有效 observation-primitive，按缓存 w 抽一个目标 `x1`，另抽 Gaussian `x0` 与均匀时间 t：

$$x_0\sim\mathcal N(0,I),\quad x_1\sim q_{V2}(\cdot\mid h),\quad t\sim U[0,1],$$
$$x_t=(1-t)x_0+tx_1,$$
$$L_{FM}=\mathbb E\left[\frac{1}{9}\|v_\theta(x_t,t,h)-(x_1-x_0)\|_2^2\right].$$

代码对元素取 MSE mean、对有效 primitive 汇总。缓存权重通过目标抽样起作用，不再重复乘一次同样的目标权重。FM 的每组目标抽样数是 1，与 Student 的 K_train=4 不同。

Teacher Euler 使用 `x_(n+1)=x_n+v_theta(x_n,t_n,h)/N` 生成配对蒸馏终端，默认 N=4。该采样在 no_grad 下完成，Student 不反向穿过 Euler 图。

### 6.2 真正参与规划的成本 J

每条 Student 轨迹重新计算：

$$J=J_{\mathrm{smooth}}+J_{\mathrm{safe}}+J_{\mathrm{goal}}.$$

三项在传入 Student loss 前已乘实际权重。原配置 ws=10、wc=0.1、wg=0.1 经速度尺度换算后：

| 子成本 | 实际系数 | 基本内容 |
|---|---:|---|
| smooth | `10/6^5≈0.001286` | jerk 平方积分 |
| safe | `0.1*6=0.6` | 30 个位置采样的 ESDF 距离指数惩罚及积分 |
| goal | `0.1` | 目标方向投影误差，近目标时加入侧向偏离惩罚 |

安全点代价为 `exp(-(d-d0)/r)`，当前 d0=1.2、r=0.6。训练 ESDF 体素为 0.2 m，与传感器 0.1 m 占据格不同。`d0=1.2` 是软代价参数，不是碰撞半径。

原始 `target_costs` 是离线标签生成时的参考成本；Student 生成新候选后会重新算 J，不能直接用旧目标成本监督一个不同的候选。

### 6.3 Student：蒸馏 + 轨迹 + 评分系统

蒸馏比较 raw/raw：

$$L_D=\operatorname{MSE}(e_S,\operatorname{sg}(e_T)).$$

Teacher 和 Student 使用同一份条件与噪声 z，是为了学习对应的噪声到终端映射。不能把 Teacher 独立随机抽取的一条终端随意与 Student 的另一份噪声配对，否则会改变蒸馏问题，并可能使 MSE 更偏向预测条件平均值。

每个 primitive 内按当前 K 个候选做 SoftMin 加权：

$$w_{bik}=\operatorname{sg}\left[\operatorname{softmax}_{k}(-J_{bik}/\tau_{plan})\right],$$
$$L_T=\operatorname{mean}_{b,i}\sum_k w_{bik}J_{bik}.$$

这里 weights detach、J 保留梯度。这不是所有候选简单平均，也不是对 15K 个候选全局只取一条做轨迹训练。

评分回归：

$$L_C=\operatorname{SmoothL1}(c,\operatorname{sg}(J)),$$
$$L_S=\operatorname{SmoothL1}(c_{safe},\operatorname{sg}(J_{safe})).$$

总成本排序在每个观测的全部 15K 候选上构造：

$$p=\operatorname{sg}[\operatorname{softmax}(-J/\tau_{rank})],\quad
q=\operatorname{softmax}(-c/\tau_{rank}),\quad L_R=-\sum_j p_j\log q_j.$$

安全排序同理，以安全真值/预测及 `tau_safe` 构造 `L_SR`。交叉熵存在目标分布熵，不应期待它必然收敛到零。

最终：

$$L_{score\ system}=L_C+\lambda_{rank}L_R+\lambda_{safe}L_S+\lambda_{safe\ rank}L_{SR},$$
$$L_{Student}=\lambda_{distill}L_D+w_{trajectory}L_T+w_{score}L_{score\ system}.$$

对应原问题的 `loss_weight[0]*trajectory_loss + loss_weight[1]*score_loss`，新实现保留这一外层结构，但 score 部分扩展成评分系统，并额外加上蒸馏项。

| 损失 | Teacher | Student 共享层 | e 分支 | c 分支 | c_safe 分支 |
|---|---|---|---|---|---|
| FM | 更新 | — | — | — | — |
| 蒸馏 | — | 更新 | 更新 | — | — |
| 轨迹成本 | — | 更新 | 更新 | — | — |
| 总成本回归/排序 | — | 更新 | 不直接更新 | 更新 | — |
| 安全回归/排序 | — | 更新 | 不直接更新 | — | 更新 |

`score_label.detach()` 只切断标签一侧，不阻断评分分支到 Student 共享层的梯度。评分仍会间接改变下次的终端输出。这是当前明确采用的设计，不是训练意外泄漏。

## 7. 一个 iteration、一个 run 怎样执行？

```python
batch = load_observation_and_frozen_targets()
h = frozen_aero_representation(batch)          # 不更新 AERO

optimizer_flow.zero_grad()
fm_loss = flow_matching_loss(h, batch.targets)
fm_loss.backward()
optimizer_flow.step()                         # 只更新 Teacher

z = sample_student_noise(B, 15, K_train, 9)
with no_grad():
    teacher_e = teacher.sample(h, z, euler_steps)  # 使用刚更新后的 Teacher

prediction = student(h, z)                    # 同条件、同 primitive、同噪声
costs = decode_and_evaluate(prediction.e, batch)
student_loss = distill_plus_trajectory_plus_score(prediction, teacher_e, costs)
optimizer_student.zero_grad()
student_loss.backward()
optimizer_student.step()                      # 只更新 Student
global_step += 1                              # 不是加 2
```

这是单个 run 内持续共同训练、分离 optimizer 的方案。默认没有先把 Teacher 预训练若干 epoch 再启动 Student，也没有 Teacher EMA 或额外 warmup。

“从头训练”指 Teacher/Student 随机初始化。预训练 AERO 表征依然加载 `saved/YopoDROMoE_27/epoch150.pth`。默认 `initialization=aero_only`、`flow_checkpoint=null`；固定诊断目录中的 Phase 名字不意味着加载该 Phase 网络。

## 8. 当前参数、日志与权重管理

### 8.1 参数基线

| 参数 | 基线值 | 作用/注意点 |
|---|---:|---|
| epochs | YAML 默认 5；AeroFlow_0 实跑 100 | CLI 可覆盖 |
| batch_size / seed | 64 / 42 | 单因素对照先固定 |
| flow_lr / student_lr | 1e-4 / 3e-4 | 分别控制两个 Adam |
| euler_steps | 4 | Teacher 蒸馏采样，不增加 Student 在线步数 |
| k_train / k_eval | 4 / 8 | 固定 diagnostics 当前要求 K_eval=8 |
| Student hidden | 256，3 层共享 MLP | 改结构需要新实验 |
| lambda_distill / trajectory_weight / score_weight | 1 / 1 / 1 | 系数相同不等于梯度相同 |
| lambda_rank / lambda_safe / lambda_safe_rank | 0.1 / 0.5 / 0.1 | 属于评分系统，不是物理 wc |
| tau_plan / tau_rank / tau_safe | 0.2 / 0.2 / 0.2 | 前者 primitive 内，后两者全局 |
| eval / gradient interval | 1000 / 1000 steps | 梯度默认只取固定 2 条样本 |
| save_interval | 5000 steps | 另有 epoch/best 保存 |
| 调度/AMP/梯度裁剪 | 当前无 | 不要把未来建议当作已实现功能 |

### 8.2 W&B 与终端

W&B 记录原始损失、加权贡献、轨迹子项、FM/蒸馏九维误差、分布、评分、选择、安全及梯度诊断，以 `train/step` 对齐。不同 loss 权重实验之间不能只比较 `student_total` 大小。

终端 `FM=` 为 Teacher loss；`distill=` 为 Student raw 终端蒸馏；`trajectory=` 为 SoftMin 轨迹损失；`score=` 为总成本回归本身，**不是整个 score_system**。

Rich 进度条显示总 step/epoch/验证进度和 ETA。运行日志与缓存检查有开销，ETA 不是纯前向速度。

### 8.3 保存与恢复

每个新实验/恢复实验自动创建下一个 `saved/AeroFlow_N/`。完整 snapshot 包括冻结 AERO、Teacher、Student、两个 Adam、训练进度和 RNG。

- `update_0.pt`：初始化状态；`epochN.pth`：完整完成该 epoch 后的快照。
- `step_*.pt`：周期快照；`best_step_*.pt`：不可变选优记录。
- `best.pt`：当前最佳的方便别名；`final.pt`：完成 run 的最终状态。
- `configuration.json`、`run_summary.json`、各类 metrics JSON：实验身份和诊断。

best 按固定 val200 的平均 `J_selected_true` 最小选出，不按闭环成功率、FM 或 OOR 单独选择。best 不是安全认证。

`--resume` 严格恢复原训练，不能顺便更改 lr/K/loss/euler_steps。epochs 可增加且表示总目标轮数。想改变超参数微调，需要另加明确的加载模式；目前已给出的调参命令都是新的从头实验，不是微调。

运行时间较长时应注意存储：目前基线 `training_log.json` 已达约 GB 量级，历史列表与 checkpoint 也可能增长。后续可设计增量日志/保存瘦身，但必须保持现有恢复语义和旧实验可追溯性。

## 9. 单次 ROS 部署和多轮评测

### 9.1 在线路径

`test_aero_flow_ros2.py` 加载统一 checkpoint，只在线调用冻结 representation 和 Student。默认每个 primitive K=8，共 120 候选，以 c 全局 argmin 选中一条。展平索引为 `primitive_index*K+sample_index`。

输入 `/sim/odom` 和 `/depth_image`。深度要求米制 32FC1，20 m 截断、最近邻 resize、8-bit inpaint。它与离线 PNG 的预处理并不逐位相同，应作为训练/部署一致性事项持续检查。

默认用测量位置/速度和最近参考加速度作为起点；完成坐标变换和 Poly5 后，通过 `/so3_control/pos_cmd` 向 SO3 控制器发布参考。控制目标周期 0.02 s；实际频率要测量，不能由设置值证明。

使用 `.eval()` 推理，保留 checkpoint 的原轨迹配置；不能照搬旧程序通过 `cfg.train=False` 改变速度尺度。

默认初始目标 `[100,0,2]`、到达半径 5 m、每帧 fresh noise。坏输入、轨迹过期或输入超时会切换位置悬停参考；它不是已验证的急停器。Ctrl+C 退出单个规划器也不是急停/降落命令。

### 9.2 批量评测

当前入口为 `eval/aero_flow_controller_benchmark.py`，配置为 `eval/aero_flow_student_controller_eval.yaml`。旧 `aero_flow_controller_eval.yaml` 属于多步 Flow + 独立 CostHead，不能加载当前 Student 方案。

每轮自动执行：准备地图 YAML → 启动动力学/控制器及传感器 → 等地图和起点稳定 → 开 rosbag → 启动 Student → 等到达/超时 → 停止本轮进程 → 导出轨迹和计算指标 → 更新汇总。

批量入口自己管理进程，运行前关闭手动启动的模拟器/传感器/规划器。它只清理自己启动的进程组，不会替用户杀掉已有进程。

输出保存逐轮数据、summary、日志、rosbag、固定权重副本与身份记录。续测核对模型内容和配置；输入源 best.pt 在训练中更新也不会改变已经冻结的本批模型。不同终端仍可能共用同一 GPU，训练和正式性能评测应错开。

### 9.3 OI 与其他指标

设 `p_i` 为录制的实际机体中心位置，`q_j` 为地图点云，F 为当前评测实现的镜像坐标折叠：

$$OI=\min_i\min_j\|F(p_i)-q_j\|_2.$$

| 指标 | 当前解释 |
|---|---|
| safety-success | 到达且未违反碰撞距离阈值 |
| reached-goal | 是否进入目标半径，与是否违反净空要求分开 |
| OI | 整个录制片段的最小中心到点云距离 |
| AJ | 实测线速度按 bag 时间差两次差分后的 jerk 模长均值 |
| TL / T_run / AS | 首次运动至到达/结束的长度、时间及长度/时间 |
| TS_goal | 到达轨迹的移动时间，碰撞后到达也保留 |
| selected raw OOR | 所选 raw e 任一维超界的成功规划帧比例 |

OI/AJ 当前使用完整 bag，TL/AS/TS 使用相应裁剪区间；启停附近的录制尾段需留意。AJ 不是训练的解析 jerk² 积分。`var` 是样本方差，`n` 是有效轮数；“每轮比例的平均”不同于跨轮按总帧数加权。

### 9.4 OI 的临界值与未解决的定义问题

根据当前动力学源码，arm_length=0.26 m、prop_radius=0.062 m，旋翼外缘距中心的估算为 0.322 m。它不包含完整机身/起落架的几何核验。RViz mesh 的 2 倍显示缩放不参与碰撞计算。

当前建议保留 0.50 m 作为工程评测安全阈值，意味着相对上述旋翼尺度预留约 0.178 m，但这不是已证明的实际桨尖净空。

以下限制必须披露，不能用单纯改大/改小阈值代替修复：

1. 动力学没有树木/墙壁接触力和机体网格碰撞响应，只有简单地面限制。评测 `collision` 本质是净空阈值违规，不是引擎返回的接触事件。
2. OI 查询原始点云，传感器使用 0.1 m 占据体素。原始点不保证处于体素中心，不能直接将半体素对角线 0.0866 m 当成严格误差上界。
3. 传感器先 floor 成体素索引再镜像，评测器折叠连续坐标后查点云，两者在镜像边界等位置并不严格等价。传感器底部占据规则也不一定由 PLY 最近距离覆盖。
4. 50 Hz 里程计在约 5.45 m/s 时相邻位置间隔约 0.109 m，可能漏掉两帧之间的最小净空；实际丢帧时更需检查。

后续应统一占据格/镜像/地面，再计算机体到障碍几何的距离，并进行分段或连续碰撞检查。当前 KD-tree 查点本身可以精确，但不能据此宣称整套地图距离是精确碰撞真值。

## 10. 目前已有结果支持什么、不支持什么？

### 10.1 统一训练基线 AeroFlow_0

依据 [run_summary](../saved/AeroFlow_0/run_summary.json)：100 epochs、562500 updates 已完成，RTX 5090、PyTorch 2.7.0+cu128，记录用时约 6.45 h。Teacher/Student 都从随机初始化开始，冻结 AERO 和 Target V2 inventory 检查未变化。

best 在 step 348000，约第 62 轮；它与 forest 五轮评测的固定权重副本哈希一致。在固定 val200、K=8 条件下：

| 指标 | best checkpoint |
|---|---:|
| Teacher 原始参数元素 OOR | 1.49% |
| Student 原始参数元素 OOR | 11.54% |
| Student 所选候选任一维 OOR | 73.5% |
| 所选候选 primitive-frame vx 参数 OOR | 51.5% |
| 所选候选半径参数 OOR | 25.0% |
| Student 候选 oracle 平均真实成本 | 1.5435 |
| Student selected 平均真实成本 | 1.7098 |
| selection regret | 0.1663 |
| 原 AERO selected 平均真实成本 | 1.9226 |

Student 在这组固定诊断条件的平均 selected 成本优于 AERO；该结论不能直接外推成闭环安全成功率或未见地图优势。oracle 是拥有真实成本后的理想候选选择，不是部署算法。

后期（step≥100000）463 条小批量梯度诊断中，轨迹/蒸馏梯度范数比例中位数约 20.6，负 cosine 比例约 98.7%。诊断默认只看固定 2 条训练样本，并且没有比较 score 梯度，所以不能把它当作全数据或三项任务完整的梯度结论。

最后一轮 selected 成本约 1.7408，比最佳略差，而 FM 仍有小幅改善。这说明不同训练指标不必同步最优，不能仅靠延长训练认定闭环一定改善，也不能只凭这一个现象判定过拟合。

### 10.2 forest/map0 五轮闭环

| 指标 | 结果（均值±样本标准差） |
|---|---|
| safety-success | 3/5，60% |
| reached-goal | 5/5，100% |
| OI | 0.4828±0.3316 m |
| AJ | 2.2671±0.0531 m/s³ |
| TL | 109.0150±6.8367 m |
| T_run / TS_goal | 20.0080±1.2823 s |
| AS | 5.4511±0.1602 m/s |
| selected raw OOR | 0.6413±0.0280 |
| Student inference | 3.0377±0.1370 ms |

五轮 OI 分别约 0.0089、0.7305、0.6549、0.2622、0.7576 m。仅按这些 OI 用 0.322/0.4/0.5/0.6 m 重新判定，仍是 3/5 通过；本批两次失败不是 0.49 m 附近的擦线问题。

推理时间包含 Student 计算、选择和 CPU 返回，不是纯 GPU kernel 时间，也不是整条传感器到执行器链路延迟。

可以说：真实 GPU 上的 Student 模拟器接入可运行，能够多次到达目标。不能说：已经证明碰撞为零、优于同条件 AERO、或适合直接实飞。本文不替尚未分析的其他场景/调参 run 宣布结果。

### 10.3 软件验证范围

最近一次代码回归共 122 项，118 通过、4 项因测试沙箱无法访问 CUDA 跳过；其中本次新增批量评测相关定向组合为 31 项通过。真实 GPU 训练/飞行证据来自上述实际运行，与离线 mock 测试分开。

本次文档整理没有重新跑全量训练、全量缓存审计或这组完整单元测试。历史 CPU-only 报告不否定后续已有的 GPU 运行记录。

## 11. 合理性、风险与改进优先级

### 11.1 已经合理的设计选择

- 保留 AERO 的终端参数化和可微解码，缩小改动面，便于与基线定位差异。
- V2 先质量筛选后考虑多样性，避免把明显差的目标仅因“多样”加入主要监督。
- 固定观测身份与缓存校验，避免隐蔽的输入/标签错配。
- Teacher 只学分布、Student 承担轨迹优化和单步部署，梯度边界清楚。
- 候选 e/c 一一对应，而不是给同一 primitive 的不同候选错误复用同一个成本。
- 用 selected true cost 而非仅 oracle/regret 选优，并保留 AERO 对照及分环境诊断。
- 工程上有 W&B、进度条、完整权重、固定噪声诊断、批量自动重启和可追溯输出。

### 11.2 不能忽视的局限

**A. 缓存质量保证不会自动传递到神经网络输出。** V2 门槛只约束已保存的有限目标。Teacher 有拟合/积分误差，Student 有蒸馏误差且主动接受任务优化；推理时也没有重执行 Quality Gate。

**B. clamp 是一个明确的优化边界。** raw e 越界后，解码后的轨迹可能不再随该维 raw 值变化，轨迹梯度在严格越界区域为零；蒸馏仍有梯度。Student 的高 OOR 值得诊断，但 OOR 降低不是安全成功的充分条件。评分标签本来就由同样 clamp 后的轨迹算出，不能仅因存在 clamp 就声称评分标签与轨迹必然错配。

**C. 成本定义本身可能被优化利用。** 当前 ESDF 有效域外查询代价被置零，不表示域外安全。候选独立的完整场查询修复了 batch 依赖问题，却没有解决这个边界漏洞。训练 ESDF、传感器占据图、评测点云三个对象也不是严格相同的障碍表示。

**D. 评分与候选生成存在共同变化。** e 和 c 共享网络，标签随生成候选改变。加大 score_weight 会同时加大共享层评分梯度，不能当作只改善独立 scorer 的无副作用改动。

**E. 多候选不等于真正多模态优势。** 更多 K 可能只是更多相近或被 clamp 到相同位置的候选，也可能让低估成本的异常候选更容易胜出。需要结合分布覆盖、有效多样性、oracle、selected 和净空分析。

**F. 数据和测试覆盖不足。** 固定每图一种状态/目标、同地图内划分、单一场景少量闭环重复，都不足以支持泛化和安全的强结论。真实闭环访问的状态可能偏离离线采样分布。

### 11.3 建议按以下顺序推进

| 优先级 | 工作 | 目的 |
|---|---|---|
| P0：正式结论前 | 统一 OI 与占据图/镜像/地面规则、检查时间裁剪和离散漏检 | 保证“安全成功率”口径可靠 |
| P0：训练语义审计 | 核查 ESDF 域外零惩罚；若修复，版本化新成本并重建相关目标/标签与对照 | 防止优化模型利用无效安全信号 |
| P1：先做的调参 | lambda_distill、student_lr 单因素对照 | 检验 Student 偏离与更新幅度假设 |
| P1：选择诊断 | lambda_rank 对照，分环境 selected/oracle/safety gap | 区分候选不好与选错候选 |
| P2：采样/积分 | 固定 Teacher 比较 Euler 4/8/16，再考虑 K_train 4/8 | 判断积分误差和候选覆盖是否值得更多算力 |
| P2：数据扩展 | 每图多状态/目标、未见地图留出、闭环失败状态再采集 | 改善泛化和闭环分布偏移 |
| P3：方法改动 | Teacher warmup/EMA、学习率调度、边界 penalty、独立 c(h,e)、安全筛选 | 单独版本、单独消融，不伪装成纯超参数变化 |

针对 raw OOR，可优先记录 `max(0,abs(e)-1)` 的分维均值/P95/最大值，区分 1.001 与 3.0 的越界。若增加边界 penalty 或 tanh，应重新审视 raw 蒸馏空间、可达参数范围和饱和梯度，而不是只追求日志中 OOR=0。

Teacher 当前与 Student 从零同步更新，早期 Teacher 目标可能不成熟。预热或 EMA 有研究价值，但不是当前已有行为，且不能在第一轮单因素调参里与多个 loss 修改混在一起。

### 11.4 要证明 Flow/蒸馏“有必要”，还需要哪些对照？

- 原 AERO，同起点/地图/目标/控制链路和指标定义。
- 当前完整 Teacher+Student 方法。
- 去掉蒸馏的噪声 Student，仅轨迹+评分训练：检验 Flow Teacher 的额外价值。
- 只蒸馏、不进行 Student 轨迹优化的对照：检验任务优化的收益与风险。
- 同 Student 权重的不同部署 K，对照更多候选是否真实改善安全/选择。
- 更丰富观测与新地图测试；不能只在已经参与调参的 forest/map0 上反复选择赢家。

这些实验是建议，不是已有结果。多种子训练与每种子多次闭环需要分层报告，不能把同一权重的 20 次飞行当作 20 次独立训练复现。

## 12. 可执行工作流与实验命令

### 12.1 环境与只读配置检查

```bash
conda activate aero
cd /home/zp/AERO/AERO_FLOW/AERO_1
python train_aero_flow.py --check-config
```

训练不需要启动 ROS。复现实验需要本地 AERO 权重、原始 DATASET、冻结 V2 和固定 diagnostics；仅克隆 GitHub 代码并不自动获得这些资源。

现有 V2 已冻结，当前调学习率/蒸馏权重不需要重建缓存。不要为“从头训练”删除或重建旧缓存；若成本/观测/表征改变，应使用独立新缓存版本和对应元数据。

### 12.2 基线与三组第一阶段对照

基线 A0 是已完成的 AeroFlow_0，不必为了下面三组重复训练。若要复现：

```bash
python train_aero_flow.py --config config/aero_flow.yaml \
  --epochs 100 --batch-size 64 --seed 42 \
  --initialization aero_only --max-updates 0 \
  --wandb-mode online --wandb-group AEROFlow_ablation_v1 \
  --wandb-run-name A0_baseline_seed42
```

A1：仅将蒸馏系数从 1 增为 3。

```bash
python train_aero_flow.py --config config/aero_flow.yaml \
  --epochs 100 --batch-size 64 --seed 42 \
  --initialization aero_only --max-updates 0 --lambda-distill 3.0 \
  --wandb-mode online --wandb-group AEROFlow_ablation_v1 \
  --wandb-run-name A1_distill3_seed42
```

A2：仅将蒸馏系数从 1 增为 10。

```bash
python train_aero_flow.py --config config/aero_flow.yaml \
  --epochs 100 --batch-size 64 --seed 42 \
  --initialization aero_only --max-updates 0 --lambda-distill 10.0 \
  --wandb-mode online --wandb-group AEROFlow_ablation_v1 \
  --wandb-run-name A2_distill10_seed42
```

A3：仅将 Student lr 从 3e-4 降为 1e-4，蒸馏仍为基线的 1。

```bash
python train_aero_flow.py --config config/aero_flow.yaml \
  --epochs 100 --batch-size 64 --seed 42 \
  --initialization aero_only --max-updates 0 --student-lr 0.0001 \
  --wandb-mode online --wandb-group AEROFlow_ablation_v1 \
  --wandb-run-name A3_studentlr1e-4_seed42
```

这些命令依赖 `config/aero_flow.yaml` 仍为本文基线，运行前用 `--check-config` 查看。全部创建新的自动编号目录，不加 `--resume`；run 名称帮助识别实验，但不能预先断言某个实验必定对应 AeroFlow_1/2/3。

单卡建议逐组运行。短训练可初筛，但当前 best 约在第 62 轮，不能根据前 20 轮把慢收敛方案永久淘汰。最终比较应固定预算，并报告实际 wall time。

后续 A4 可只改 `lambda_rank=0.3`，A5 可只改 `euler_steps=8`。当前 CLI 没有 `--lambda-rank`/`--euler-steps`，需复制基线为独立 YAML 并只修改对应字段，再用 `--config` 指向它；本文未创建这些配置，也未宣布它们已运行。

### 12.3 单模型加载与 ROS 看效果

```bash
python test_aero_flow_ros2.py \
  --checkpoint saved/AeroFlow_0/best.pt --check-model
```

`--check-model` 不创建 ROS 节点。手动闭环时，按 [单次 ROS 指南](AERO_Flow_ROS2_Testing.md) 启动原动力学、sensor 和 RViz，再启动新 Student。不要让新旧规划器同时发布同一控制话题。

### 12.4 批量闭环实验

先停止手动仿真/规划进程，然后准备 ROS 环境：

```bash
conda activate aero
source /opt/ros/humble/setup.bash
source /home/zp/AERO/AERO_FLOW/Controller/install/setup.bash
source /home/zp/AERO/AERO_FLOW/Simulator/install/setup.bash
cd /home/zp/AERO/AERO_FLOW/AERO_1
```

只检查计划，不启动进程或创建输出：

```bash
python eval/aero_flow_controller_benchmark.py \
  --checkpoint saved/AeroFlow_0/best.pt \
  --scene forest --trials-per-scene 5 --dry-run
```

四个配置场景各 20 轮，共 80 轮；将 checkpoint 和输出目录替换为对应实验，禁止不同模型混用结果目录：

```bash
python eval/aero_flow_controller_benchmark.py \
  --checkpoint saved/AeroFlow_0/best.pt --trials-per-scene 20 \
  --output-dir outputs/aero_flow_student_controller_benchmark/af0_best_all_20
```

`--rviz` 可看过程但改变负载；`--resume` 可续测同一模型/配置。默认 YAML 已启用续测。批量 `--dry-run` 仅打印计划，单次节点 `--dry-run` 则连接 ROS 可视化但不输出控制，两者含义不同。

正式成功率比较之前应处理第 9.4 节的指标定义问题；现有实现可继续做同版本探索性对照，但应标注版本与限制。详细目录、指标与中断恢复说明见 [批量指南](AERO_Flow_Controller_Benchmark.md)。

## 13. 从头阅读代码的推荐顺序

| 阅读顺序 | 文件 | 重点 |
|---|---|---|
| 1 | [train_aero_flow.py](../train_aero_flow.py) | CLI、配置合并、seed、训练启动 |
| 2 | [aero_flow.yaml](../config/aero_flow.yaml) / [配置类](../config/aero_flow_config.py) | 有效参数、默认值、约束 |
| 3 | [yopo_dataset.py](../policy/yopo_dataset.py) | 原图/位姿、划分与固定观测 |
| 4 | [flow_targets_v2.py](../policy/flow_targets_v2.py) / [flow_v2_dataset.py](../policy/flow_v2_dataset.py) | 目标选择、mask、权重和身份 |
| 5 | [aero_flow_dataset.py](../policy/aero_flow_dataset.py) | 正式 full split、固定诊断、可恢复样本顺序 |
| 6 | [aero_flow_network.py](../policy/aero_flow_network.py) | 冻结 AERO、两个新网络、在线推理 |
| 7 | [flow_head.py](../policy/models/flow_head.py) / [Student head](../policy/models/aero_flow_head.py) | FM 速度场与单步 e/c/c_safe |
| 8 | [aero_flow_loss.py](../loss/aero_flow_loss.py) / [flow_planning.py](../policy/flow_planning.py) | loss、detach、SoftMin、真实成本 |
| 9 | [aero_flow_train.py](../policy/aero_flow_train.py) | 两次 step、评估、梯度诊断 |
| 10 | [aero_flow_checkpoint.py](../policy/aero_flow_checkpoint.py) / [日志模块](../policy/aero_flow_logging.py) | 断点、身份、W&B |
| 11 | [aero_flow_metrics.py](../eval/aero_flow_metrics.py) | Teacher/Student/oracle/selected 口径 |
| 12 | [test_aero_flow_ros2.py](../test_aero_flow_ros2.py) / [adapter](../policy/aero_flow_ros_adapter.py) / [node](../policy/aero_flow_ros_node.py) | 输入处理、物理坐标、控制与悬停 |
| 13 | [批量入口](../eval/aero_flow_controller_benchmark.py) / [共享评测实现](../eval/aero_moe_controller_benchmark.py) | 进程管理、地图距离、轨迹后处理 |

复用原 StateTransform、Poly5 和成本数学是有意的，不应为了文件命名风格复制出第二套坐标/代价实现。复用也不意味着这些历史数学或地图边界已无风险，审计结果优先于旧文档的笼统“已验证”描述。

## 14. 最后建议：如何判断下一阶段真正有进展？

不要以“训练跑完、FM 更低、候选更多、推理更快、OOR 更低”中的任意一个单独作为方法成功标准。

正式报告可将本方法称为“质量约束目标分布监督下的单步蒸馏式多候选轨迹规划”，并明确这里的“质量约束”作用于离线目标集，而不是在线轨迹的硬安全保证。论文贡献需要实验支持，不能仅凭引入 Flow/Teacher/Student 名称认定方法创新已得到证明。

一个更完整的验收顺序是：

1. 数据与标签身份一致，训练/验证/测试划分明确，成本与碰撞定义已知且版本一致。
2. Teacher 的拟合误差、覆盖和边界随训练改善，Euler 精度有受控对照。
3. Student 在不严重损失覆盖的前提下改善候选真实成本，评分能够兑现候选池的改善。
4. 同条件闭环安全成功率和 OI 改善，没有靠明显降低速度、扩大到达半径或改变阈值取得表面收益。
5. 改善能在多个地图、多个训练种子和重复飞行中复现，并报告代价、延迟与失败案例。

**最终评价：方案的分工和实现路线是合理的，现有代码足以支持下一轮受控实验；当前最需要的是可信的安全/泛化评测与针对性消融，而不是同时调整大量参数或直接宣称 Flow 比 AERO 更安全。**
