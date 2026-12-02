# AERO-MeanFlow 实现说明

## 设计判断

这一改造适合当前工程：已有 Target V2 加权多目标分布、可微 Poly5 轨迹成本以及候选评分监督，
可以用同一个条件生成网络同时接受三类训练信号。独立 FM Teacher 和噪声配对蒸馏不再必要。

采用用户提供的 [MeanFlowQL](https://github.com/HiccupRL/MeanFlowQL) 中 fixed-b=0 的 MeanFlow
Identity 参数化，参考 `agents/meanflowql.py`，审阅版本
`3fab100a40a1069e5e6f6fcd24e489a1998cc276`。对应论文
[One-Step Generative Policies with Q-Learning: A Reformulation of MeanFlow](https://arxiv.org/abs/2511.13035)。
这里移植其生成学习方法；现有数据不是 RL transition，本实现没有 Q 网络或 Bellman loss。

这是一种有待实验验证的结构改造，不代表已证明优于旧方法。旧 Student 本来也是一步推理，
因此本次主要简化训练结构；训练效率还取决于 JVP 开销，不能直接宣称在线提速。

## 网络和三个外层损失

深度图、物理状态输入原 AERO 表征，得到 `h=[B,C,3,5]`。配置类默认冻结 AERO，
当前 `aero_meanflow.yaml` 已选择 `full` 主干微调、`k_train: 8`；也支持 `partial`。
旧 yopo_head 和 BatchNorm buffers 始终冻结。最终配置可用 `--check-config` 核对。

`AeroMeanFlowHead` 输入条件 h、primitive 几何、九维参数 z 和时间 t。
时间经过正弦编码和 MLP，与其余输入拼接后进入三层 SiLU MLP；共享特征输出
`g/e`、`c`、`c_safe` 三个分支。e 不加 tanh，两个成本分支使用 softplus。
e 分支末层采用参考实现的零初始化，因此第 0 步原始终端相同；多样性需要训练形成。

为复用部署接口和原有优化器管理，生成 head 在容器中的属性仍叫 `student_head`，
学习率仍叫 `student_lr`；MeanFlow 模式不存在 `flow_head` 或独立 Teacher 参数。

每个有效 primitive 从缓存的八个目标按已有权重抽一个 a，另取独立高斯噪声 ε：

\[
z_t=(1-t)a+t\epsilon,\qquad v=\epsilon-a.
\]

这里 **t=0 是数据，t=1 是噪声**，与原 FM 代码的时间方向相反。
条件 h 在流时间求导时保持不变：

\[
D_tg_\theta=\partial_tg_\theta+(\partial_zg_\theta)v,
\qquad y=\operatorname{clip}\left(\operatorname{stopgrad}[z_t+(t-1)v-tD_tg_\theta],-5,5\right).
\]

这里采用论文的 `g=z_t-u` 参数化，u 是区间 `[0,t]` 的平均速度。
由 `u=v-t*D_t u` 和 `D_t u=v-D_t g` 得到上述目标；中间时刻的 g 不是直接的干净终端预测。
代数上 `a=z_t-t*v`，所以 `z_t+(t-1)*v=a+(2*t-1)*v`，不能将其替换为 a。
推导得到的 identity 目标在停止梯度后额外限幅到 `[-5,5]`，作为数值稳定处理。

实现用 `torch.func.jvp` 计算 `(z,t)` 沿 `(v,1)` 的导数，随后 detach 整个 y，
不对目标侧 JVP 反向求导。评分分支不参加 JVP。若主干解冻，h 仍可从预测侧得到梯度；
“流时间求导时 h 不变”不等于把 h 从训练图 detach。

对九维误差先取均值，再平均有效 primitive，使用参考实现的自适应权重：

\[
m=\operatorname{mean}_{9D}(g_\theta(z_t,t,h)-y)^2,\qquad
L_{\mathrm{MF}}=\mathbb E[\operatorname{stopgrad}((m+10^{-4})^{-0.2})m].
\]

`meanflow_adaptive_power: 0` 可关闭该权重，得到普通 MSE；默认 0.2。
每次分布监督每个 primitive 只抽一个 a，与 `k_train` 无关。
随机时间默认连续 U[0,1)，`meanflow_time_steps: N>0` 可切换为 `{1/N,...,1}`。
全无效目标 batch 会明确报错，不伪造分布监督。

独立取 K 条噪声，在**部署端点**一步生成：

\[
e_k=g_\theta(\epsilon_k,1,h).
\]

g 已经是终端输出，不再做 `epsilon-g`，也不执行 Euler 积分。
随机中间时间的 g 不当作物理终端优化。只对上面的 e 解码计算真实轨迹成本：

\[
J=J_{\mathrm{smooth}}+J_{\mathrm{safe}}+J_{\mathrm{goal}},\quad
w_{(i)}=\operatorname{stopgrad}\left(\frac{1}{iH_K}\right),\quad H_K=\sum_{i=1}^K\frac1i,\quad
L_{\mathrm{traj}}=\operatorname{mean}_{B,P}\sum_k w_kJ_k.
\]

当前 YAML 使用 `trajectory_weighting: harmonic`，每个方向内按真实成本从小到大排序，
同成本的候选平分对应名次段的权重，全平局时均匀更新。该归约来自有限阶 Best-of-k
调和组合在可微成本上的子集估计；推理仍使用预测总成本在全部 15K 候选上选优。
详细推导与边界见 [分析文档](../ccfa-workfiles/reviews/aeromeanflow/tailrl-feasibility.md)。
它不计算策略 log-likelihood，也不直接使用 TailRL 的中心化 advantage。

`--trajectory-weighting softmin` 保留原 `stopgrad(softmax_K(-J/tau_plan))` 对照。
旧配置和缺少该字段的旧训练 checkpoint 按 SoftMin 解释；续训必须保持该字段一致。
切换轨迹目标时应通过 `--init-checkpoint` 启动新实验。harmonic 不使用 `tau_plan`。

三个 J 的物理权重、坐标变换和地图代价仍来自原 YOPOLoss，没有新增越界项。
评分系统复用原定义：

\[
L_{\mathrm{score\ system}}=
\mathrm{SmoothL1}(c,\operatorname{sg}(J))
+\lambda_{\mathrm{rank}}L_{\mathrm{rank}}
+\lambda_{\mathrm{safe}}\mathrm{SmoothL1}(c_{\mathrm{safe}},\operatorname{sg}(J_{\mathrm{safe}}))
+\lambda_{\mathrm{safe\ rank}}L_{\mathrm{safe\ rank}}.
\]

排序在一个观测的全部 `15*K` 候选上计算，评分标签 detach；评分预测仍更新共享层。
最终唯一 backward 的损失为：

\[
\boxed{L=\lambda_{\mathrm{MF}}L_{\mathrm{MF}}
+\lambda_{\mathrm{traj}}L_{\mathrm{traj}}
+\lambda_{\mathrm{score}}L_{\mathrm{score\ system}}.}
\]

三个外层默认系数均为 1。日志还包含各项分解，不能把所有日志数值再求和。
每个 iteration 只有一次 Adam step；若解冻主干，也在这次 step 中用单独学习率更新。

## 边界和参考实现差异

- **没有新增越界损失。** 物理解码处保留原 `clamp(-1,1)`，原始参数的 OOR 仍作为诊断。
  OOR 是归一化参数越界，既不是碰撞率，也不是新增训练目标。
- 使用本工程的小型条件 MLP，不复制参考仓库的 DiT。
- 保留原目标采样权重、真实轨迹成本及评分监督，不使用 Q-learning 目标。
- 没有 consistency loss、EMA Teacher 或蒸馏 loss。
- 与参考实现一致，将 MFI 回归目标限幅到 `[-5,5]`；只限幅目标，不限幅预测侧输出。
  该处理与物理解码限幅不同。需要观察 `meanflow_raw_mse`、`meanflow_jvp_rms` 和梯度范数，
  本实现会对非有限 loss/梯度报错，不静默跳过坏更新。

## 训练、续训、部署

训练相关源码已有中文注释；文件阅读顺序、完整参数分类和 CLI 覆盖示例见
[代码阅读与命令行参数](AERO_MeanFlow_Code_Reading_Guide.md)。

使用已有 `aero` Python 环境（需要支持 `torch.func.jvp` 的 PyTorch）：

```bash
conda activate aero
python train_aero_flow.py --config config/aero_meanflow.yaml --check-config
python train_aero_flow.py --config config/aero_meanflow.yaml
```

默认继续使用原 AERO checkpoint、Target V2 缓存和固定 train400/val200 诊断集。
W&B 默认为 online，无网络时显式设置 `--wandb-mode offline` 或 `disabled`。
新目录自动为 `saved/AeroMeanFlow_0`、`AeroMeanFlow_1` 等。

真实数据短流程（仍需 CUDA、缓存和地图，也执行初始/结束固定验证）：

```bash
python train_aero_flow.py --config config/aero_meanflow.yaml \
  --max-updates 10 --num-workers 0 --wandb-mode disabled
```

继续训练，N 替换为实际实验编号：

```bash
python train_aero_flow.py --config config/aero_meanflow.yaml \
  --resume saved/AeroMeanFlow_N/final.pt --epochs 10
```

续训恢复 Adam、目标/端点采样 RNG 和数据 offset，在新编号目录保存，不覆盖旧实验。
公式修正前的实验使用了错误的 MFI 目标，其 loss 数值不能与修正后直接比较。
验证本次修正应从原 AERO checkpoint 新建实验（不传 `--resume` 或 `--init-checkpoint`）；
旧 MeanFlow 权重结构仍可加载，但续训会切换训练目标，不代表同一目标下的连续实验。
`max_updates` 是全局总步数上限。只想初始化新实验时使用 `--init-checkpoint`，不与 resume 同用。
旧 FM/Student checkpoint 与 MeanFlow 结构不同，不能互相续训或作为完整策略初始化。
MeanFlow 与旧方法使用独立 checkpoint 格式；旧方法的历史文件仍兼容。

`best_inference.pt`、`final_inference.pt` 已由训练自动导出，不含优化器。
现有 `AeroFlowNetwork.from_checkpoint` 和 `StudentPlanner.load` 根据格式恢复正确架构；
ROS 仍可使用 `test_aero_flow_ros2.py`，将其 `--checkpoint` 指向 MeanFlow 推理文件即可。
推理仅运行一次 h 编码和一次 MeanFlow head，按 c 全局选最小，不叠加辅助 c_safe。
旧对照实验继续使用 `--config config/aero_flow.yaml`。

## 日志与验证范围

W&B 默认保留 train/val 两组核心曲线：`meanflow_total`、`meanflow`、`trajectory`、
`score_system`，以及 `trajectory_component/smooth`、`trajectory_component/safe`、
`trajectory_component/goal`，共 14 条 loss 曲线。轨迹三分量使用同一组 SoftMin 权重，
已含原 YOPOLoss 物理权重，三项之和等于 `trajectory`（浮点误差除外），尚未乘外层
`trajectory_weight`。其他细分 loss、加权贡献、固定训练子集、梯度和其他诊断
暂停上传，完整数据仍写入本地 JSON。要恢复完整 W&B 曲线，可将
`policy/aero_flow_logging.py` 的 `LOG_DETAILED_METRICS` 改为 `True`。
最佳选中真实成本仍保存在 W&B summary，不再单独上传该曲线。

`meanflow` 是自适应加权分布损失，`meanflow_raw_mse` 是对限幅后目标的未加权误差，
`weighted/meanflow`、`weighted/trajectory`、`weighted/score_system` 是三个外层贡献。
验证分布字段为 `meanflow`，不伪造 Teacher 指标；梯度冲突比较 MFI 与轨迹项。
验证和梯度诊断使用独立 RNG，不改变后续训练的采样序列。
best 仍按固定验证集上“预测 c 选中轨迹的真实成本均值”选择。

新增 `tests/test_aero_meanflow.py` 从平均速度 identity 独立核对回归目标及 stop-gradient，
并验证恒定速度场在多个时间（包括非 0.5 时刻）上的零残差与 t=1 生成端点；还覆盖 JVP 有限差分、
三个损失与梯度边界、冻结/微调范围、随机数隔离、断点下一步一致性、导出加载和完整短训练生命周期。
CPU 测试使用解析安全场，不替代真实 ESDF、GPU 训练及闭环测试。

建议先与原方法对照同种子、同 K、同训练步数下的选中真实成本、分布覆盖、多样性和 raw OOR，
再比较多种子的闭环成功率。轨迹项与分布项可能竞争，三个默认系数还没有经过本方法调参。
