# AERO-Flow 代码阅读与调试导航

这份导航对应当前 `train_aero_flow.py` 单步 Student 流程，以及 AERO/Student 的 ROS2 闭环评测。源码中的中文注释解释具体语句；这里说明跨文件调用关系。旧 `train_flow_*`、分阶段实验、真实飞行适配脚本有各自入口，不要将它们的默认值直接套进当前流程。

## 1. 建议按这个顺序阅读

| 顺序 | 文件与函数 | 要弄懂的问题 |
|---|---|---|
| 1 | [train_aero_flow.py](../train_aero_flow.py)：`parser/main` | 命令行怎样覆盖 YAML？训练从哪里启动？ |
| 2 | [aero_flow_config.py](../config/aero_flow_config.py)：`AeroFlowConfig` | 哪些是训练参数？哪些属于物理配置？ |
| 3 | [aero_flow_dataset.py](../policy/aero_flow_dataset.py)：`AeroFlowData` | 一个 batch 有什么？固定诊断噪声从哪里来？ |
| 4 | [aero_flow_train.py](../policy/aero_flow_train.py)：`train_batch` | Teacher 与 Student 按什么顺序更新？ |
| 5 | [aero_flow_network.py](../policy/aero_flow_network.py) | 冻结 AERO、Teacher、Student 如何连接？ |
| 6 | [aero_flow_head.py](../policy/models/aero_flow_head.py)：`forward` | 73 维特征、9 维噪声、4 维方向如何生成 e/c？ |
| 7 | [aero_flow_loss.py](../loss/aero_flow_loss.py)：`student_objective` | 每项损失监督什么？梯度流向哪里？ |
| 8 | [flow_planning.py](../policy/flow_planning.py)、[state_transform.py](../policy/state_transform.py) | 归一化终端怎样转成物理轨迹成本？ |
| 9 | [aero_flow_checkpoint.py](../policy/aero_flow_checkpoint.py) | best、final、epoch 保存了什么？怎样恢复？ |
| 10 | [aero_flow_ros_adapter.py](../policy/aero_flow_ros_adapter.py)、[aero_flow_ros_node.py](../policy/aero_flow_ros_node.py) | 网络输出怎样变成控制参考？ |
| 11 | [aero_moe_controller_benchmark.py](../eval/aero_moe_controller_benchmark.py) | 一轮评测怎样启动、结束、统计？ |

## 2. 先分清 15、K、R、9 和 73

| 符号 | 当前含义 | 例子 |
|---|---|---|
| B | 一个 batch 的观测数量 | `batch_size=64` 时通常 B=64，最后一个 batch 可更小 |
| P=15 | 3×5 特征网格上的 primitive 数量 | 每个位置对应一个方向，并不是输入特征只有 15 维 |
| C=73 | 当前 AERO condition 的通道数 | 64 个图像特征通道 + 9 个状态特征通道，经 MoE 融合 |
| K | 每个 primitive 的噪声/候选数量 | K=4 时每个观测共 60 条候选 |
| R | 每个 primitive 的缓存目标槽位数 | 当前 Target V2 的 R=8，与部署 K 独立 |
| D=9 | 每条噪声或 raw 终端向量的维度 | 不能把它理解为九条候选 |

**K 表示采样数量，不是噪声标准差，也不是 MoE 专家数量。** 噪声在终端参数空间采样，不是向深度图加高斯扰动。

当 B=64、K=4 时：

```text
depth         [64, 1, 96, 160]   归一化深度图
state         [64, 9]           物理速度、加速度、相对目标
condition     [64, 73, 3, 5]     冻结 AERO 的融合特征
noise         [64, 15, 4, 9]     每个 primitive 四条九维标准高斯噪声
MLP input     [64, 15, 4, 86]    73 特征 + 9 噪声 + 4 方向编码
e             [64, 15, 4, 9]     raw 归一化终端参数
c / c_safe    [64, 15, 4]        每条候选各有自己的评分
true cost J   [64, 15, 4]        通过轨迹与地图计算的真实代价
```

K 改变候选维度，不改变共享 MLP 的权重形状；能接收不同 K 不代表不同 K 的训练、测试效果必然相同。

## 3. 三个地方分别控制 K

| 使用阶段 | 参数 | 生效位置 |
|---|---|---|
| 训练 batch 的 Student 候选和配对 Teacher 采样 | `--k-train` | `forward_and_compute_loss` |
| 训练期间固定 train/val 子集验证 | `--k-eval` | `AeroFlowData.noises` |
| ROS 单步推理与闭环评测 | `--num-samples` | `StudentPlanner` |

例如核对“训练 K=4、训练中验证 K=4”的最终配置，可以先执行：

```bash
python train_aero_flow.py --k-train 4 --k-eval 4 --check-config
```

此命令只检查配置。正式训练去掉 `--check-config`，并补上自己的其他训练参数。闭环评测还要显式传 `--num-samples 4`，不会因为权重的训练 K=4 就自动改为 4。

Teacher 的 FM 学习另从每个有效 primitive 的 R 个缓存目标中抽一个目标。这一步的目标抽样数，不随 `k_train` 变成 K 个。

## 4. 一个训练 batch 的调用链

```mermaid
flowchart TD
    A[DataLoader 提供 batch] --> B[冻结 AERO 提取 condition]
    B --> C[FM: 缓存目标 + 独立随机噪声和流时间]
    C --> D[FM backward / Teacher Adam.step]
    D --> E[更新后的 Teacher 用配对 noise 采样终端]
    B --> F[Student 用相同 condition 和配对 noise 输出 e/c/c_safe]
    E --> G[终端蒸馏损失]
    F --> G
    F --> H[e 解码成轨迹 / 计算真实成本 J]
    H --> I[保留梯度的规划损失]
    H --> J[detach J 作为评分标签]
    F --> K[评分回归与排序损失]
    J --> K
    G --> L[Student 总损失]
    I --> L
    K --> L
    L --> M[一次 backward / Student Adam.step]
```

Teacher 只接收 FM 梯度。Student 从 Teacher 学习生成结果，同时用真实规划成本和评分监督训练自身。冻结的 AERO 不接收任何训练梯度。

`global_step` 每完成一个 batch 加 1，并不是每调用一次 `optimizer.step` 就加 1。FM 没有有效缓存目标时会跳过更新，所以 `fm_updates` 可能小于 `student_updates`。

Student 总损失为：

```text
score_system = score
             + lambda_rank * ranking
             + lambda_safe * safety
             + lambda_safe_rank * safety_ranking

student_total = lambda_distill * distill
              + trajectory_weight * trajectory
              + score_weight * score_system
```

`terms` 中还有加权贡献、分维度误差和诊断指标；不要把整个字典再相加，否则会重复计算。

## 5. 读张量代码时常见的几种操作

| 写法 | 本项目中的具体作用 |
|---|---|
| `flatten(2)` | 将 condition 的 3×5 网格合并成 15 个位置 |
| `transpose/permute` | 调整维度顺序，不改变数值；要留意候选与评分是否同步调整 |
| `unsqueeze/None` | 插入大小为 1 的维度，准备广播 |
| `expand` | 广播同一特征或方向编码，不重新生成 K 份独立特征 |
| `cat(..., dim=-1)` | 沿最后一维拼接特征、噪声、方向 |
| `detach()` | 保留数值，切断该路径的梯度；不等于复制或归零 |
| `clamp(-1,1)` | 将 raw 参数限制到物理解码范围，边界外梯度为零 |
| `argmin` | 成本越小越好，返回最小值的下标，而非最小值本身 |
| `gather` / batch 高级索引 | 每个观测取自己的选中候选，避免把不同观测混在一起 |
| `.item()` | 单元素 Tensor 转 Python 标量，便于日志；CUDA 上可能涉及同步 |
| `zero_grad(set_to_none=True)` | 清除旧梯度，便于检查是否有非预期模块收到新梯度 |
| `backward()` / `step()` | 前者计算梯度，后者才修改模型参数 |

## 6. raw 参数、物理终端、轨迹不是同一个东西

`e[..., :3]` 是归一化的偏航偏移、俯仰偏移和半径参数，不是米制 x/y/z。后六维是 primitive 坐标系中归一化的速度和加速度。

`StateTransform` 完成限幅、角度/半径换算以及 primitive 到 body 的旋转后，得到物理 `[pT,vT,aT]`。随后将 body 终端转到 world：位置要旋转并加起点，速度/加速度只旋转。

`Poly5Solver` 使用起终点的位置、速度、加速度，构造每轴五次多项式。网络不直接输出整段轨迹上的所有采样点，也不直接输出电机控制量。

在线按 `c` 从全部 15×K 条候选中选一条。`c` 已代表总成本，`c_safe` 是辅助监督分支，选择时不再把它加到 `c` 上。当前 Student 在线路径没有额外调用 Teacher、ESDF 或真实成本排序器。

## 7. 推荐断点与观察项

| 想检查什么 | 下断点位置 | 优先观察 |
|---|---|---|
| 参数是否生效 | `main` 合并配置之后 | `configuration.k_train/k_eval`、路径、loss 权重 |
| 是否读错数据 | `AeroFlowData.__init__` | manifest、样本 identity、noise.shape |
| 一次迭代更新谁 | `train_batch` 中两个 step 前后 | `progress`、两个 head 的参数/grad |
| 特征形状 | `AeroFlowStudentHead.forward` | `condition/tokens/noise/geometry/hidden.shape` |
| Teacher 标签能否反传 | `forward_student_loss` | `teacher_e.requires_grad` 应为 False |
| 真实成本是否接错 | `canonical_true_planning_cost` | 候选的 B/K/15 排列、map_groups、三项成本 |
| 为什么选择这条轨迹 | `AeroFlowNetwork.inference` | `c.flatten(1)`、index、primitive/sample 下标 |
| 为什么 best 更新 | `evaluate_and_save` | val 的 `J_selected_true.mean` 与旧 best |
| 为什么悬停 | `AeroFlowNode.control_pub` | active 条件、last_odom、last_depth、polynomials |
| 为什么到达仍失败 | `launch_trial` 结束汇总处 | reached_goal、collision_detected、离线 oi_m |
| 为什么没推理耗时 | `launch_trial` 读取统计处 | 每轮 planner_stats.json 及 inference_ms_mean |

调试数据加载可用 `--num-workers 0`；关闭 W&B 可用 `--wandb-mode disabled`。正式训练仍需要 CUDA 和真实数据，`--max-updates` 不会绕过初始/结束验证。

## 8. 保存和评估的几个易混点

- 当前 `save_interval` 定期写日志；`step_*.pt` 的保存语句已暂停。完整训练每 20 轮保存一个 `epochN.pth`。
- `best.pt` 根据固定验证集上“预测评分选中的轨迹的真实成本均值”更新。它不是按闭环成功率选出来的。
- `final.pt` 是本次训练结束状态，不保证是最好模型。
- 完整 checkpoint 含 AERO、Teacher、Student、两套 Adam、RNG、训练位置和完整历史，后期文件可能随 history 增长。
- 训练中验证使用固定 train 400 / val 200 观测。闭环评测则真正运行传感器、规划器、控制器和仿真器，不能直接把两类指标混成一张表。
- `reached_goal=1` 只表示到达；碰撞后继续飞行也可能到达，此时 `success=0`。
- 当前 OI、AJ 使用全录包数据，TL/T_run 使用运动开始至到达或末尾的窗口。源码已标明，不能假设所有指标统计时间段完全相同。
- 当前 Student 有额外的离线 OI 失败覆盖，原 AERO 没有走这段逻辑；本次只注释说明，没有改评测规则。
- `Planner inference` 是先求每轮平均帧耗时，再对有效轮次求均值和标准差；`n` 表示有效轮数。AERO 包含 gate 统计等自身调用开销，两条路径的计时范围相近但操作并非完全相同。
- benchmark 的 `--dry-run` 只检查试验计划；`test_aero_flow_ros2.py --dry-run` 会创建订阅节点，只是不发布控制，两个入口的含义不同。
