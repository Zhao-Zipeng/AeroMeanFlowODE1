# 新 Student 的 ROS2 仿真测试

入口：`test_aero_flow_ros2.py`。适配代码：`policy/aero_flow_ros_adapter.py`；
ROS 回调和控制发布：`policy/aero_flow_ros_node.py`。三个文件均有中文注释。

这是针对当前 so3 模拟器的单步 Student 测试，不是旧 Phase 8 Flow + Phase 11 CostHead，
也不是直接实飞入口。不要把新 `best.pt` 交给旧 `test_yopo_ros2.py` 加载。
不需要重新训练，也不需要额外提供 AERO/Teacher/CostHead 权重；新完整 checkpoint 已包含模型。

## 先做不会发布控制的检查

```bash
cd /home/zp/AERO/AERO_FLOW/AERO_1
conda activate aero
python test_aero_flow_ros2.py --checkpoint saved/AeroFlow_0/best.pt --check-model --device cpu
```

检查模式不导入 ROS、不创建节点、不发布任何话题，只加载 checkpoint 并完成一次单步推理。
正常输出候选数 120、轨迹时间约 1.667 秒、选中终端 shape=[9]。
有 CUDA 时也可把 `--device cpu` 改成 `--device cuda:0` 检查设备兼容性。
不能根据零状态检查输出的 c 值评价闭环飞行效果。

## 四个终端启动

以下路径已按本机工作空间列出。若你的终端已经 source 过对应环境，可以省略重复 source。
测试前关闭旧的 AERO/Flow **规划节点**，不要让两个规划器向同一个控制话题发送指令。
为避免训练争抢 GPU 造成推理延迟，正式性能评估应与大负载训练错开；本脚本不会停止训练。

### 终端 1：控制器与动力学模拟器

```bash
source /opt/ros/humble/setup.bash
source /home/zp/AERO/AERO_FLOW/Controller/install/setup.bash
ros2 launch so3_quadrotor_simulator simulator_attitude_control.launch.py
```

### 终端 2：传感器模拟器

```bash
source /opt/ros/humble/setup.bash
source /home/zp/AERO/AERO_FLOW/Simulator/install/setup.bash
ros2 run sensor_simulator sensor_simulator_cuda
```

### 终端 3：RViz

```bash
source /opt/ros/humble/setup.bash
rviz2 -d /home/zp/AERO/AERO_FLOW/AERO_1/aero.rviz
```

### 终端 4：新 Student 规划节点

```bash
conda activate aero
source /opt/ros/humble/setup.bash
source /home/zp/AERO/AERO_FLOW/Controller/install/setup.bash
source /home/zp/AERO/AERO_FLOW/Simulator/install/setup.bash
cd /home/zp/AERO/AERO_FLOW/AERO_1
python test_aero_flow_ros2.py --checkpoint saved/AeroFlow_0/best.pt
```

默认会在收到有效传感器输入后向 `[100,0,2]` 规划并输出控制。若希望先观察再点目标，使用：

```bash
python test_aero_flow_ros2.py --checkpoint saved/AeroFlow_0/best.pt --wait-for-goal
```

RViz 选择 **2D Goal Pose**。目标 x/y 来自点击位置，高度沿用原节点固定 2 m；
可用 `--goal-height 3` 修改点击目标的高度。`--initial-goal X Y Z` 设置启动目标。
默认到达判定为距离目标小于 5 m，可通过 `--arrival-radius` 修改（比较基线时需一致）。

## 只显示轨迹，不接管控制

```bash
python test_aero_flow_ros2.py --checkpoint saved/AeroFlow_0/best.pt --dry-run
```

`--dry-run` 仍连接 ROS、订阅深度/里程计并发布可视化，但**不创建 PositionCommand 发布器**。
必须停掉该进程，再运行不带 `--dry-run` 的命令才会接管控制。
这个模式不控制无人机，因此参考加速度没有真实闭环更新，不能当作闭环评估结果。

## RViz 及终端看什么

保持 Fixed Frame=`world`。当前 `aero.rviz` 已有以下两个 PointCloud2 显示：

| 话题 | 内容 |
|---|---|
| `/yopo_net/trajs_visual` | 15*K 条 Student 轨迹，intensity 是预测总成本 c（越小越优） |
| `/yopo_net/best_traj_visual` | 当前按 c 全局选中的一条轨迹 |
| `/aero_flow/planner_status` | JSON 格式规划诊断：帧数、耗时、winner、预测成本、raw OOR 等 |

没有订阅者时不生成相应点云，`--visualize 0` 可关闭所有轨迹可视化以测量更接近部署的耗时。
图上的强度是**预测成本**，不是在线 ESDF 真实成本；本节点不加载 ESDF，也不进行碰撞真值判定。
状态消息是 JSON，不兼容旧 Phase 的纯字符串假设；请用新增的
[Student 批量评测入口](AERO_Flow_Controller_Benchmark.md)，不要直接套用旧 Flow 配置。
单次节点可加 `--planner-stats /tmp/student_stats.json` 保存全帧 OOR/耗时/控制状态计数；
批量入口会自动为每轮指定统计文件。

终端每秒打印一次：frame 数、网络推理耗时、整个深度回调耗时、所选成本和 primitive/sample ID。
比较模型应在同一场景、起点、目标和传感器设置下重复运行，记录成功率、碰撞、时间、路径长度。
训练 loss 和固定验证 best 不代替这些闭环指标。

## 输入、推理与控制契约

- 深度话题 `/depth_image` 必须为模拟器米制 `32FC1`，支持行 padding 和大小端。
  保留原 20 m 截断、最近邻 resize、8-bit inpaint；不猜测真实相机 16UC1 单位。
- 状态为物理 v/a/相对目标，默认从测量位置/速度规划，参考加速度沿用上一条控制参考。
  世界速度通过原 `R_wc=R_wb @ R_bc` 转换；默认安装角 0，可用 `--pitch-angle-deg` 配置。
- Student 内部只归一化一次；终端 p/v/a 只旋转到 world，且平移只加给 p。
- 每个 primitive 默认 K=8，总 120 候选，按原始 `c` 取全局 argmin；不再次叠加 c_safe。
- **不设置 cfg.train=False**：保留原训练速度尺度 6 和时长约 1.667 秒，加载检查仍严格执行。
  网络通过 `.eval()` 进入推理模式；当前不支持仅改 `velocity` 就重新缩放部署速度。
- 每帧默认抽新噪声，专用随机数生成器 seed=0；预热不消耗飞行噪声序列。
  `--noise-mode fixed` 可让所有帧使用同一组噪声做诊断，但这是不同的采样策略，应记录下来。
- 控制目标周期 0.02 秒，沿用三轴 Poly5Solver 和 calculate_yaw。
  单线程回调保证数据不会交叉修改，但较慢推理会延迟控制 timer；50 Hz 是设定值，不是实测保证。

## 输入异常与注意事项

无效深度、过期输入（默认 0.5 秒）、无轨迹、到达目标或轨迹时间耗尽时，停止继续采样旧轨迹，
发布位置悬停参考：零速度/加速度，trajectory_flag=EMPTY。当前 NetworkControl 对 EMPTY 使用位置控制分支。
位置参考取最近有效位置并保持，不是已验证的紧急制动；长时间失去里程计时仍需人工处理。
单线程执行期间的长时间阻塞也无法由同一线程的 timer 即时打断。

节点每秒检查控制话题发布者；发现其他发布者时暂停自身控制输出并警告，不关闭其他进程。
DDS 发现有延迟，因此该检查不能替代启动前关闭旧规划节点。Ctrl+C 结束节点不是急停/降落指令；
控制器可能保留最后参考，停止测试时还应按原模拟器流程停止或重置系统。

若没有轨迹，先检查：

```bash
ros2 topic hz /sim/odom
ros2 topic hz /depth_image
ros2 topic info /so3_control/pos_cmd --verbose
```

若 quadrotor_msgs 导入失败，确认 source 了 Controller/install/setup.bash；
若时间戳报错，确认传感器和节点使用同一时钟/use_sim_time。话题参数支持
`--odom-topic`、`--depth-topic`、`--goal-topic`、`--ctrl-topic`，完整列表见 `--help`。

## 验证范围

新增离线测试覆盖深度行步长/字节序、坏帧、物理状态旋转、Poly5 边界、120 候选与 winner 对齐、
Teacher 不在线执行、预热 RNG、dry-run 无控制发布器、正常控制/悬停/到达/新目标/多发布者等。

```bash
python -m unittest tests.test_aero_flow_ros_adapter tests.test_aero_flow_ros_node -v
```

已用本机真实 `saved/AeroFlow_0/best.pt` 完成 CPU 离线检查，并在 source 现有 ROS 工作空间后
验证节点/消息导入。尚未运行实际 ROS 闭环飞行或 GPU 实时性能测试，不能把 mock 回调测试称为飞行验证。

新增 15 项测试全部通过；与训练及底层函数回归测试合计 106 项，102 项通过、4 项因 CUDA 不可用跳过。
