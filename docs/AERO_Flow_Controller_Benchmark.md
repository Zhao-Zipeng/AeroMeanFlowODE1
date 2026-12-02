# 单步 Student 批量闭环评测

当前入口是 `eval/aero_flow_controller_benchmark.py`，默认读取
`eval/aero_flow_student_controller_eval.yaml`。只传入一份统一训练得到的 Student checkpoint。
原 `aero_moe_controller_benchmark.py` / `aero_moe_controller_eval.yaml` 保留用于 AERO 对照；
原 `aero_flow_controller_eval.yaml` 是旧多步 Flow + 独立 CostHead，不用于本方法。

## 运行前

关闭手动启动的动力学模拟器、控制器、sensor、旧 AERO/Flow/Student 节点。
批量脚本会自己启动并关闭它们，不需要先运行原来的三个 ROS 启动命令。
它只清理自己创建的子进程组，不会替你杀掉已有进程；发现冲突会拒绝开始。
这是模拟器评测，不是实飞入口。

```bash
conda activate aero
source /opt/ros/humble/setup.bash
source /home/zp/AERO/AERO_FLOW/Controller/install/setup.bash
source /home/zp/AERO/AERO_FLOW/Simulator/install/setup.bash
cd /home/zp/AERO/AERO_FLOW/AERO_1
```

依赖原本可运行的 Controller/Simulator、`../DATASET/<scene>/pointcloud-0.ply`，以及共享的
`../AERO_FLOW/data_process/bag_to_csv.py` 和 `nearest_distance_from_ply.py`。
沿用原后处理程序，需要其 Python/ROS 依赖可用；未将这些外部工程复制进当前仓库。
ROS 的 `AERO_SIM_CONFIG` 和启动位置参数沿用原批量脚本，不改模拟器源配置。

先只检查计划和即将使用的参数（不启动进程、不加载 GPU、不创建结果文件）：

```bash
python eval/aero_flow_controller_benchmark.py \
  --checkpoint saved/AeroFlow_0/best.pt \
  --scene forest --map-index 0 --trials-per-scene 5 --dry-run
```

注意：批量入口 `--dry-run` 是**只打印计划**；单次 `test_aero_flow_ros2.py --dry-run`
则会订阅 ROS 并可视化，但不发布控制。这两个参数作用不同。
计划检查只验证参数和源权重文件存在，不证明权重可加载；模型检查可单独使用：

```bash
python test_aero_flow_ros2.py --checkpoint saved/AeroFlow_0/best.pt --check-model
```

## 先跑 forest 5 轮

```bash
python eval/aero_flow_controller_benchmark.py \
  --checkpoint saved/AeroFlow_0/best.pt \
  --scene forest --map-index 0 --trials-per-scene 5 \
  --output-dir outputs/aero_flow_student_controller_benchmark/af0_best_forest_5
```

想看飞行过程，加 `--rviz`：脚本打开一个贯穿整个批次的 RViz，并开启 Student 候选/优选轨迹显示。
正式比较耗时建议关闭 RViz，AERO/Student 两边使用相同的可视化和 GPU 负载条件。
不要与大负载训练同时做性能比较，脚本不会停止你的训练。

## 全部场景各 20 轮，共 80 轮

```bash
python eval/aero_flow_controller_benchmark.py \
  --checkpoint saved/AeroFlow_0/best.pt \
  --trials-per-scene 20 \
  --output-dir outputs/aero_flow_student_controller_benchmark/af0_best_all_20
```

默认场景 cave、forest、Pillar、wall，map=0；名字大小写需一致。
`--scene` 可重复传入选择多个已配置场景。其他 map 可以用 `--map-index`，
但原 forest 起点是针对 map0 选的，换地图前应确认起点自由空间并修改配置。
默认目标 `[100,0,2]`、到达半径 5 m、碰撞阈值 0.5 m、超时 60 s，均与原 AERO 配置一致。
每轮使用 15×8=120 条候选，全局最小预测 c 选轨迹，无在线 Teacher、ESDF 或独立 CostHead。
`--num-samples 4`、`--noise-mode fixed`、`--seed 42`、`--device cuda:0` 可覆盖配置。
模型结构、速度尺度从 checkpoint 读取，不再传 `--num-experts` 或旧 Flow/Cost 权重。

每轮流程：生成专用 sensor YAML → 启动控制器/传感器 → 等地图/里程计 →
起点稳定保持 3 s → 开始 rosbag → 启动 Student → 到达/超时/进程异常 →
停止本轮子进程 → 后处理 → 保存结果及累计摘要。终端会打印 `[i/N]`、每轮指标和剩余时间估计。
宽限时间沿用旧实现：Student 进程启动后先等待 2 s，然后才开始 60 s 超时计时；
模型加载很慢也可能占用该时间，不是从第一次成功推理精确起计。

## 指标口径

| 字段 | 含义 |
|---|---|
| `success` / success_rate | 在时限内到达，且未检测到碰撞；碰撞后到达仍是失败 |
| `reached_goal` | 是否进入目标 5 m 半径，单独保留与碰撞无关的到达情况 |
| `oi_m` | 全录制轨迹最小中心到障碍点云距离；使用 sensor 的 x/y 镜像折叠坐标 |
| `oi_raw_ply_m` | 不折叠坐标的旧 PLY 距离，仅作为兼容诊断，不能替代主 OI |
| `average_jerk_mps3`（AJ） | 里程计线速度按 bag 时间差两次差分，取 jerk 模长均值；不是角速度差分 |
| `trajectory_length_m`（TL） | 从首次速度 >0.005 m/s 至到达/最后记录的轨迹长度 |
| `trajectory_time_s`（T_run） | 与 TL 同一时间段；失败轨迹也保留 |
| `average_speed_mps`（AS） | TL/T_run |
| `time_to_success_s`（TS_goal） | 到达轨迹的移动时间；碰撞后到达也有值，是否安全看 success |
| `metrics_valid` | 是否成功得到离线 OI；为 0 的 trial 必须检查日志，不能当成完整指标 |

沿用原算法，OI/AJ 包含完整 bag（可能包含启停附近悬停），TL/AS/TS 按上表裁剪。
bag 的接收时间并非严格仿真时钟，AJ 对采样抖动、速度噪声敏感，不是解析 Poly5 jerk。
`legacy_jerk_mean`/`legacy_smoothness_total` 沿用旧角速度差分公式，仅作历史兼容。
点云距离阈值也不是几何网格碰撞或连续时间安全证明。
默认碰撞后继续记录直到到达/超时，保留整段飞行；离线发现 OI≤阈值会将 success 保守改为 0。
若与历史 AERO 结果对比，也应核查是否有 OI≤阈值却被旧在线回调漏判的历史条目。

新诊断来自 **所有成功接受的规划帧**，不是每秒打印的那一小部分日志：

- `planner_selected_raw_oor_frames/ratio`：所选 raw e 任一维 |e|>1 的帧数/比例，物理解码仍 clamp；不是碰撞率。
- `planner_inference_ms_mean/max`：含 Student、候选选择和 CPU 返回；不是单纯 GPU kernel 时间。
- `planner_callback_ms_mean/max`：从深度回调开始到规划及可视化完成，统计/状态输出之前。
- `planner_planning_failures`：进入规划后异常或完成时输入过期的帧数；预检查直接跳过的帧不计入。
- `planner_active_control_ticks`、`planner_input_hold_ticks`、`planner_arrived_hold_ticks`：实际发布的控制状态计数。
- `planner_publisher_conflict_ticks`：检测到其他控制发布者而暂停输出的回调次数。

输入悬停包含首次等待有效轨迹，不能直接解释为规划失败；到达悬停单独统计。
ticks 不是秒数，不能简单乘 0.02 声称为实测时长。当前没有旧 Flow 的 safety gate 或 AERO fallback。
各场景摘要对每轮的数值计算 mean/std/variance，标准差采用样本标准差；耗时摘要是“每轮均值的均值”，
OOR 摘要是“每轮比例的均值”，不是跨所有轮按帧数加权的比率。

## 输出与续测

输出目录有 `trial_plan.csv`、`trials.csv`、`summary_by_scene.csv`、`summary.json`、
`effective_config.json`、`benchmark_identity.json` 和一份 `checkpoint_snapshot.pt`。
冻结副本约等于原 checkpoint 大小，整个批次所有 trial 都加载它，避免训练更新 best.pt 导致模型混用。
每轮目录 `trials/forest_map0_trial00/` 保存 `bag/`、`trajectory.csv`、镜像/原始距离 CSV、
`planner_stats.json`、`controller.log`、`sensor.log`、`aero_flow.log`、`rosbag.log`、`postprocess.log`。
规划统计每秒原子保存，正常退出再保存最终值；被强杀时可能缺最近一秒，`final=false` 表示不是最终快照。

同一命令加 `--resume` 可以继续，默认 YAML 已启用续测；权重内容、场景、起终点、采样策略等必须一致。
允许增加 `trials-per-scene`，不能缩小到不包含已记录 trial。启用 RViz 会改变实际工作负载，
因此续测也要求该参数一致；需要改变时使用新的输出目录。
如果源 `best.pt` 已更新，应使用原目录的 `checkpoint_snapshot.pt` 作为 `--checkpoint` 并显式指定原输出目录续测。
有记录的失败 trial 不自动重跑或删掉，以免抬高成功率；Ctrl+C 的未记录 trial 重跑前，
旧文件会移到 `interrupted_attempts/` 保留，不删除已有 bag。
若出现 startup_failure/planner_process_exit/postprocess_error，先检查对应日志；启动失败仍计入结果，
不能把基础设施错误未经说明地当成模型性能。摘要同时报告离线 OI 有效轮数。

## 本次验证范围

```bash
python -m unittest tests.test_aero_flow_controller_benchmark \
  tests.test_aero_flow_ros_node tests.test_aero_flow_ros_adapter -q
```

覆盖新命令与真实 CLI 匹配、旧入口保留、独立种子、错误参数、只读计划、断点身份、全帧统计、
状态消息解析，以及原 ROS adapter/节点回调。开发适配时未启动真实批量仿真或发布控制；
这些离线检查不等同于多轮闭环飞行验证。

本次定向测试 31 项通过；也已在 source 本机 ROS 环境后检查 ROS/消息导入、四张 map0、
后处理脚本路径和米制深度/安装角契约，未初始化 ROS 节点。
