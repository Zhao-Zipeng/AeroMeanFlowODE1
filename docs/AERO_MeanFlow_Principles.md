# AERO-MeanFlow 原理与训练逻辑

本文解释当前 AERO-MeanFlow 的生成思路、MeanFlow 损失推导，以及它与轨迹和评分损失的关系。公式对应已修正的 `loss/meanflow_loss.py`。

## 1. 整体目标：一步生成候选轨迹，再评分选择

当前方法的目标是：输入环境和无人机状态，从不同噪声出发，一次生成多组候选终端参数，解码成轨迹，并选择预测成本最低的候选执行。

```text
深度图 + 无人机状态
        ↓
AERO 主干提取环境特征 h
        ↓
环境特征 h + 多组高斯噪声 + 时间 t=1
        ↓
MeanFlow 生成与评分网络
        ├── 九维终端参数 → 轨迹解码 → 候选轨迹
        └── 候选成本评分 ─────────→ 选择预测成本最低的轨迹
```

网络生成的是九维终端参数，整条轨迹由已有解码模块构造。

这里的噪声不是传感器误差，而是生成不同候选方案的输入。同一个场景输入不同噪声，可以产生不同候选轨迹；能否形成有用的多样性，需要通过训练和实验验证。

我们希望学习的是“当前环境下合理终端参数的条件分布”，而不仅是每个场景对应的一个固定答案。

## 2. 为什么不直接让噪声回归随机目标？

假设某个场景有两个合理方案：从障碍物左侧绕行，或者从右侧绕行。

如果每次独立抽取噪声和目标，直接优化：

$$
\mathbb{E}_{a,\epsilon\mid h}\left[\|G(h,\epsilon)-a\|^2\right],
$$

那么噪声与目标之间没有稳定的配对关系。在这种独立采样的平方误差目标下，模型容易忽略噪声，趋向输出条件均值。两个绕行方案的平均结果不一定是一条安全轨迹。

Flow 的训练方式是在目标和噪声之间构造不同程度的混合状态，学习噪声分布与目标分布之间的连续变换。

$$
z_t=(1-t)a+t\epsilon.
$$

| 符号 | 当前工程中的含义 |
| --- | --- |
| $h$ | 环境和无人机状态的条件特征 |
| $a$ | 从 Target V2 缓存中按权重抽取的九维目标参数 |
| $\epsilon$ | 高斯噪声，与目标独立采样 |
| $t$ | 生成过程中的时间，不是无人机的物理飞行时间 |
| $z_t$ | 目标与噪声的混合状态 |
| $u$ | 生成流在一个时间区间内的平均速度 |
| $g$ | 当前 MeanFlow 网络预测的重参数化输出 |

时间方向为：

- $t=0$：$z_t=a$，输入位于目标端。
- $t=1$：$z_t=\epsilon$，输入位于噪声端。
- 中间时刻：输入同时包含目标信息和噪声。

中间状态为分布学习提供训练信号，避免把任务简单变成独立噪声与随机目标之间的直接回归。

## 3. 普通 Flow Matching 与 MeanFlow 的区别

### 3.1 普通 FM：学习瞬时速度

普通 Flow Matching 学习的是：当前在这个位置、这个时间，应该朝哪个方向移动？

在上述线性插值约定下，一对目标与噪声给出的速度监督为：

$$
v_{\mathrm{sample}}=\epsilon-a.
$$

模型利用大量这样的采样对学习条件速度场。生成时通常需要从噪声端向目标端多次预测速度并积分：

```text
噪声 → 中间状态 → 中间状态 → …… → 目标端
```

这里的速度是九维生成参数空间中的变化速度，不是无人机的物理飞行速度。

### 3.2 MeanFlow：学习一个区间的平均速度

MeanFlow 学习的是：从目标端到当前时刻，整个生成路径区间的平均速度是多少？

当前采用固定起始时间 $b=0$ 的形式，记平均速度为：

$$
u(z_t,0,t).
$$

如果知道这段路径的平均速度，就能用“时间跨度乘以平均速度”得到位移：

$$
\hat a=z_t-t\,u(z_t,0,t).
$$

部署时从噪声端出发，$t=1$，得到：

$$
\boxed{\hat a=\epsilon-u(\epsilon,0,1)}.
$$

因此，一次预测平均速度就可以完成一步生成。

这里“平均”的是生成路径上的速度，不是把左绕与右绕两条物理轨迹求平均。

## 4. 为什么当前网络预测的是 g，而不是 u？

当前工程采用 MeanFlowQL 的重参数化：

$$
\boxed{g(h,z_t,t)=z_t-u(h,z_t,0,t)}.
$$

这相当于用 $g$ 表达同一个平均速度函数，而网络直接预测 $g$。

部署时 $z_t=\epsilon$ 且 $t=1$，因此：

$$
g(h,\epsilon,1)=\epsilon-u(h,\epsilon,0,1)=\hat a.
$$

网络输出就是候选终端参数，不需要再执行 `epsilon-g`，也不需要多步 Euler 积分。

```python
e = head.terminal(condition, noise, t=1)
```

需要区分两个表达式：

$$
\underbrace{z_t-t\,u}_{\text{从当前时刻返回目标端}}
\qquad\text{与}\qquad
\underbrace{g=z_t-u}_{\text{网络采用的参数化}}.
$$

它们在 $t=1$ 时相同，中间时刻一般不同。因此，中间时刻的 $g$ 不能总被解释为“预测的干净目标”。当前代码只将 $t=1$ 的输出用于物理轨迹优化。

## 5. MeanFlow identity 如何得到训练目标？

### 5.1 从平均速度的定义出发

为了推导方便，暂时省略条件 $h$。沿生成流的路径 $z_\tau$，平均速度满足：

$$
t\,u(z_t,0,t)=\int_0^t v(z_\tau,\tau)\,d\tau.
$$

对时间求总导数：

$$
u+tD_tu=v.
$$

整理得到 MeanFlow identity：

$$
\boxed{u=v-tD_tu}.
$$

它用瞬时速度和平均速度自身的变化率约束平均速度，使训练不必先显式求出完整路径积分。

这里的理论推导使用流的瞬时速度场；实际训练使用采样对的 $\epsilon-a$ 作为速度监督估计。不能把一个随机配对的直线路径等同于模型最终学到的完整生成流，也不能要求每个噪声精确还原本次随机抽到的目标。

### 5.2 将 u 改写为网络预测的 g

由 $g=z_t-u$，可得：

$$
u=z_t-g,\qquad D_tu=v-D_tg.
$$

代入 MeanFlow identity：

$$
z_t-g=v-t(v-D_tg).
$$

整理得到：

$$
g=z_t+(t-1)v-tD_tg.
$$

对应的未限幅 identity 目标是：

$$
\boxed{y=\operatorname{stopgrad}\left[z_t+(t-1)v-tD_tg\right]}.
$$

当前实现额外将停止梯度后的目标限幅到 `[-5,5]`，减弱极端导数造成的目标值影响；这不是新增轨迹越界损失。

当前实现为：

```python
z = (1 - t) * target + t * noise
velocity = noise - target

prediction, derivative = torch.func.jvp(
    lambda x, time: head.terminal(condition, x, time),
    (z, t),
    (velocity, torch.ones_like(t)),
)

regression_target = (
    z + (t - 1) * velocity - t * derivative
).detach().clamp(-5.0, 5.0)
```

### 5.3 JVP 算的是什么？

沿插值路径移动时，网络输入位置和时间同时变化，因此：

$$
D_tg=\frac{\partial g}{\partial z}v+\frac{\partial g}{\partial t}.
$$

第一项表示输入位置变化带来的输出变化，第二项表示时间输入变化带来的输出变化。`torch.func.jvp` 计算的就是两者之和，不需要显式构造完整 Jacobian 矩阵。

条件特征 $h$ 在这个流时间求导中固定，但这不意味着训练时冻结主干。如果主干允许训练，预测侧仍可通过 $h$ 向主干反向传播。

### 5.4 为什么不能写成 a - t D_t g？

根据插值定义：

$$
z_t=a+tv,\qquad a=z_t-tv.
$$

因此：

$$
z_t+(t-1)v=a+(2t-1)v,
$$

一般不等于 $a$。把它换成 $a$ 会漏掉整个 $(2t-1)v$ 项。

例如 $a=2$、$\epsilon=10$、$t=0.25$ 时，$z_t=4$、$v=8$，有：

$$
z_t+(t-1)v=4-6=-2\neq 2.
$$

只有 $t=0.5$ 或 $v=0$ 时，这个错误替换才恰好不改变结果。当前回归测试因此覆盖了多个非 $0.5$ 的时间点。

## 6. 为什么回归目标需要 detach？

每次更新可以理解为四步：

1. 用当前网络计算预测 $g$。
2. 用当前网络的导数构造 identity 回归目标 $y$。
3. 将 $y$ 暂时固定。
4. 更新网络，使预测靠近这个目标。

`detach()` 对应第 3 步：本次反向传播只更新预测侧，不对目标侧的网络导数继续反向求导。

但目标并不是永久固定的。下一次更新时，网络参数改变，导数和目标都会重新计算。

实际损失使用限幅后的目标 $y_c=\operatorname{clip}(y,-5,5)$。对每个有效 primitive，代码先平均九维平方误差：

$$
m=\frac{1}{9}\sum_{j=1}^{9}(g_j-y_{c,j})^2.
$$

再计算自适应权重并归约：

$$
L_{\mathrm{MF}}=\operatorname{mean}_{\mathrm{valid}}
\left[\operatorname{stopgrad}\left((m+\varepsilon_w)^{-p}\right)m\right].
$$

其中 $\varepsilon_w$ 是数值稳定常数，与高斯噪声 $\epsilon$ 不同。当前默认 $\varepsilon_w=10^{-4}$、$p=0.2$；设置 `meanflow_adaptive_power: 0` 可得到普通 MSE。

权重停止梯度后，仅调整当前误差对梯度的贡献。`meanflow` 是加权损失，`meanflow_raw_mse` 是对限幅后目标的未加权误差，二者不应混为一谈。

## 7. 三项损失如何共同训练同一个网络？

训练中，同一个网络有两种调用方式：

```text
分布学习分支：
    缓存目标 a + 噪声 ε + 随机时间 t
        → 混合状态 z_t
        → 网络预测 g 和 JVP
        → MeanFlow identity 损失

轨迹与评分分支：
    独立的多组噪声 + 时间 t=1
        → 候选终端参数与评分
        → 可微轨迹解码和真实成本
        → trajectory 损失 + score 损失
```

两个分支共享生成网络参数。它们不是两个 Teacher/Student 网络。

| 损失 | 主要职责 | 监督来源 |
| --- | --- | --- |
| $L_{\mathrm{MF}}$ | 学习合理终端分布，训练一步生成能力 | 缓存目标、噪声、时间和 identity |
| $L_{\mathrm{trajectory}}$ | 使实际生成的轨迹更平滑、更安全、更接近目标 | 可微的真实轨迹成本 |
| $L_{\mathrm{score}}$ | 学习候选成本，帮助推理时选择轨迹 | 停止梯度后的真实成本标签 |

### 7.1 轨迹损失

部署端点生成的候选解码后，计算：

$$
J=J_{\mathrm{smooth}}+J_{\mathrm{safe}}+J_{\mathrm{goal}}.
$$

这些成本包含原有物理权重。每个方向的多个候选采用 SoftMin 权重：

$$
w_k=\operatorname{stopgrad}\left(\operatorname{softmax}_k(-J_k/\tau_{\mathrm{plan}})\right),
$$

$$
L_{\mathrm{trajectory}}=\operatorname{mean}_{B,P}\sum_k w_kJ_k.
$$

权重停止梯度，但成本 $J_k$ 保留梯度，所以轨迹质量可以通过解码模块直接影响生成网络。当前没有新增越界损失。

### 7.2 评分损失

评分网络预测候选总成本和辅助安全成本，并接受成本回归与排序监督。

真实成本作为评分标签时会停止梯度，避免通过改变标签来降低评分误差。评分预测仍可更新共享网络特征。

推理时按预测总成本选择候选，不再额外叠加一次辅助安全评分。

### 7.3 总损失

$$
\boxed{
L=\lambda_{\mathrm{MF}}L_{\mathrm{MF}}
+\lambda_{\mathrm{traj}}L_{\mathrm{trajectory}}
+\lambda_{\mathrm{score}}L_{\mathrm{score}}
}.
$$

三项损失在同一个参数状态下计算，通过一次联合反向传播和一次优化器更新训练。评分系统内部的回归、排序和安全分项属于 $L_{\mathrm{score}}$，不是额外的第四类外层目标。

## 8. 与原 AERO-FLOW 的关系

原来的训练思路是：FM Teacher 学分布，Student 模仿 Teacher，同时接受轨迹与评分训练。

当前思路是：同一个生成网络直接接受 MeanFlow 分布监督，并接受轨迹与评分训练。

```text
原 AERO-FLOW：
    缓存目标 → FM Teacher → 蒸馏 → Student
                                    ↑
                               轨迹与评分训练

当前 AERO-MeanFlow：
    缓存目标 → MeanFlow identity → 同一个生成网络
                                       ↑
                                  轨迹与评分训练
```

主要改变是训练结构：去掉独立 Teacher 和配对蒸馏环节，将分布学习与实际轨迹优化放到同一个生成网络中。

旧 Student 本来也是一步推理，因此不能仅凭换成 MeanFlow 就宣称在线推理更快。效果、训练开销和多样性都需要对照实验验证。

当前工程借用了 MeanFlowQL 的生成学习方法，没有引入 Q 网络或 Bellman loss。

## 9. 应该怎样理解 MeanFlow loss 的变化？

MeanFlow loss 的目标依赖当前网络的导数，会随训练更新。因此，它不一定像固定标签回归的损失一样持续下降。

分析曲线时，应结合以下信息：

- `meanflow`：自适应加权后的 identity 损失。
- `meanflow_raw_mse`：对限幅后目标的未加权误差；不能直接等同于历史未限幅目标的 MSE。
- `meanflow_jvp_rms`：沿流时间的导数大小。
- trajectory 及其 smooth、safe、goal 分项。
- 验证集上选中轨迹的真实成本、候选多样性及闭环表现。

之前的实现漏掉了回归目标中的 $(2t-1)v$ 项，所以旧训练曲线不能直接作为正确 MeanFlow 实现的实验结论。修正公式是重新分析稳定性的前提，但不意味着修正后所有损失都会单调下降。

验证本次修正时，建议从原 AERO 权重新建实验，不传 `--resume` 或旧 MeanFlow 的 `--init-checkpoint`。旧 MeanFlow 权重结构仍能加载，但它们是在错误目标下训练的。

## 10. 代码阅读位置与参考资料

| 文件 | 主要内容 |
| --- | --- |
| `loss/meanflow_loss.py` | 插值、JVP、identity 目标和联合损失入口 |
| `policy/models/meanflow_head.py` | 条件生成网络、时间编码及评分分支 |
| `loss/aero_flow_loss.py` | 轨迹与评分目标的组合 |
| `policy/flow_planning.py` | 终端参数解码及真实轨迹成本 |
| `policy/aero_flow_train.py` | 训练更新、验证与诊断 |
| `config/aero_meanflow.yaml` | MeanFlow 训练配置 |
| `tests/test_aero_meanflow.py` | 公式、梯度边界和训练链路测试 |

参考资料：

- [MeanFlowQL 论文：One-Step Generative Policies with Q-Learning: A Reformulation of MeanFlow](https://arxiv.org/html/2511.13035v1)，重点看公式（6）—（8）和（14）—（18）。
- [MeanFlowQL 官方训练实现](https://github.com/HiccupRL/MeanFlowQL/blob/main/agents/meanflowql.py)。
- 本工程 `docs/AERO_MeanFlow_Implementation.md`：实现细节、训练命令及差异说明。
- 本工程 `docs/AERO_MeanFlow_Code_Reading_Guide.md`：代码阅读顺序与命令行参数。
