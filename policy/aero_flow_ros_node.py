"""Student 的 ROS2 仿真节点：输入话题 -> 单步推理 -> Poly5 -> PositionCommand。

只由 test_aero_flow_ros2.py 在完成配置/权重检查后导入。与旧节点一样使用单线程 executor；
不继承旧节点，避免其 DSN/旧 Flow 权重加载、重复归一化及 cfg.train=False 的副作用。
这是模拟器接口，不包含真实飞行所需的完整安全控制系统。
"""

import json
import time

import numpy as np
from scipy.spatial.transform import Rotation
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy
from nav_msgs.msg import Odometry
from geometry_msgs.msg import PoseStamped
from sensor_msgs.msg import Image, PointCloud2, PointField
from std_msgs.msg import Header, String
from quadrotor_msgs.msg import PositionCommand
import sensor_msgs_py.point_cloud2 as point_cloud2

from policy.aero_flow_ros_adapter import (decode_depth_image, preprocess_depth, physical_observation,
                                         terminals_to_world, make_polynomials, sample_trajectories)
from policy.poly_solver import calculate_yaw
from policy.aero_flow_planner_stats import PlannerStatistics
from policy.aero_flow_height import project_height, height_acceleration


class AeroFlowNode(Node):
    """默认与原模拟器一致：测量状态规划、50 Hz 控制、goal=(100,0,2)、到达半径 5 m。"""

    def __init__(self, args, planner):
        super().__init__("aero_flow_student")
        self.args, self.planner = args, planner
        self.fixed_height = args.fixed_height
        self.goal = np.asarray(args.initial_goal, dtype=float)
        if self.fixed_height is not None:
            self.goal[2] = self.fixed_height
        self.goal_ready = not args.wait_for_goal
        # R_bc 表示相机/规划坐标系到机体的安装旋转；R_wb 来自里程计姿态。
        self.rotation_bc = Rotation.from_euler("ZYX", [0., args.pitch_angle_deg, 0.], degrees=True).as_matrix()
        # 这些 None 是“还没收到有效观测”的标志，不能用全零状态代替。
        self.position = self.velocity = self.rotation_wb = self.reference = None
        self.last_odom = self.last_depth = self.plan_started = None
        self.polynomials = None
        self.hold_position = None
        self.arrived = False
        self.last_yaw = 0.
        self.frames = 0
        self.last_result = {}
        self.log_times = {}
        self.publisher_conflict = False
        self.last_graph_check = float("-inf")
        self.statistics = PlannerStatistics()
        self.last_control_status = None
        self.last_control_status_time = float("-inf")

        # depth=1 避免耗时推理后处理旧帧；BEST_EFFORT 能订阅可靠和尽力交付的传感器发布者。
        sensor_qos = QoSProfile(depth=1, reliability=ReliabilityPolicy.BEST_EFFORT,
                                history=HistoryPolicy.KEEP_LAST)
        # 订阅只注册回调；真正收到消息后才更新状态，构造节点不意味着已有传感器数据。
        self.create_subscription(Odometry, args.odom_topic, self.callback_odometry, sensor_qos)
        self.create_subscription(Image, args.depth_topic, self.callback_depth, sensor_qos)
        self.create_subscription(PoseStamped, args.goal_topic, self.callback_goal, 1)
        self.best_pub = self.create_publisher(PointCloud2, "/yopo_net/best_traj_visual", 1)
        self.all_pub = self.create_publisher(PointCloud2, "/yopo_net/trajs_visual", 1)
        self.status_pub = self.create_publisher(String, args.status_topic, 1)
        # dry-run 根本不创建控制发布器，可与现有系统一起只观察预测；不向控制器发任何消息。
        self.ctrl_pub = None if args.dry_run else self.create_publisher(PositionCommand, args.ctrl_topic, 1)
        # 深度回调负责重新规划，timer 负责沿当前轨迹取控制参考；两者频率不同。
        self.create_timer(args.ctrl_dt, self.control_pub)
        if args.planner_stats is not None:
            self.create_timer(1., self.save_planner_stats)
        self.get_logger().info(
            f"Student ready: K={planner.num_samples}, T={planner.duration:.3f}s, "
            f"noise={args.noise_mode}, {'仅可视化/不发布控制' if args.dry_run else '控制输出启用'}；"
            f"订阅 {args.odom_topic} / {args.depth_topic}")
        self.get_logger().warning("请关闭旧 AERO/Flow 规划节点；本入口仅用于模拟器。")
        if self.fixed_height is not None:
            self.get_logger().info(f"固定高度模式：z_ref={self.fixed_height:g} m；轨迹投影＋垂直 PD 反馈")

    def warn(self, key, message):
        """坏帧可能高频出现，按原因每两秒最多警告一次，不淹没终端。"""
        now = time.monotonic()
        if now - self.log_times.get(key, float("-inf")) >= 2.:
            self.get_logger().warning(message)
            self.log_times[key] = now

    def message_fresh(self, message):
        """非零 ROS 时间戳也要检查，避免新收到的其实是队列中的过期数据。

        零 stamp 兼容旧模拟器；传感器与节点需使用同一种 ROS 时钟（use_sim_time 一致）。
        接收间隔 watchdog 另用 monotonic，避免系统时钟校准影响超时逻辑。
        """
        stamp = message.header.stamp.sec + message.header.stamp.nanosec * 1e-9
        now = self.get_clock().now().nanoseconds * 1e-9
        return stamp == 0. or abs(now - stamp) <= self.args.sensor_timeout

    def callback_odometry(self, message):
        """假设 /sim/odom 的线速度为世界系，与原模拟器节点一致。"""
        try:
            if message.header.frame_id and message.header.frame_id != self.args.world_frame:
                raise ValueError(f"odom frame={message.header.frame_id}，需要 {self.args.world_frame}；此节点不隐式做 TF")
            if not self.message_fresh(message):
                raise ValueError("里程计时间戳过期/时钟不一致")
            p, v, q = message.pose.pose.position, message.twist.twist.linear, message.pose.pose.orientation
            position, velocity = np.array([p.x, p.y, p.z]), np.array([v.x, v.y, v.z])
            quaternion = np.array([q.x, q.y, q.z, q.w])
            if not np.isfinite(np.r_[position, velocity, quaternion]).all() or np.linalg.norm(quaternion) < 1e-8:
                raise ValueError("里程计含非有限值或无效四元数")
            rotation = Rotation.from_quat(quaternion)
        except ValueError as error:
            self.last_odom = None
            self.polynomials = None
            self.warn("odom", str(error))
            return
        # 只有通过验证的数据才替换最新状态；last_odom 记录接收时刻，用于超时判断。
        self.position, self.velocity, self.rotation_wb = position, velocity, rotation.as_matrix()
        self.last_odom = time.monotonic()
        if self.reference is None:
            # reference 三行是 [p,v,a]；首次没有加速度参考，因此用零初始化，之后由控制回调更新。
            self.reference = np.stack((position, velocity, np.zeros(3)))
            self.last_yaw = float(rotation.as_euler("ZYX")[0])
        if self.goal_ready and not self.arrived and np.linalg.norm(position - self.goal) < self.args.arrival_radius:
            self.arrived = True
            self.polynomials = None
            self.hold_position = None
            self.get_logger().info("Arrive：进入位置悬停参考，等待新的 RViz Goal。")

    def callback_goal(self, message):
        """沿用旧 2D Goal：x/y 来自 RViz，高度由 --goal-height 指定（默认 2 m）。"""
        if message.header.frame_id and message.header.frame_id != self.args.world_frame:
            self.warn("goal_frame", f"目标坐标系必须是 {self.args.world_frame}，本节点不隐式做 TF")
            return
        goal = np.array([message.pose.position.x, message.pose.position.y,
                         self.args.goal_height if self.fixed_height is None else self.fixed_height])
        if not np.isfinite(goal).all():
            self.warn("goal", "忽略非有限目标点")
            return
        self.goal, self.goal_ready, self.arrived = goal, True, False
        self.polynomials, self.hold_position = None, None
        self.planner.reset_memory()
        if self.position is not None:
            self.reference = np.stack((self.position, self.velocity, np.zeros(3)))
        self.get_logger().info(f"新目标：{goal.tolist()}")

    def odom_ready(self, now):
        return self.last_odom is not None and now - self.last_odom <= self.args.sensor_timeout

    def callback_depth(self, message):
        """每帧规划：物理状态 -> Student -> 世界终端 -> 新 Poly5，控制 timer 单独采样。"""
        started = time.monotonic()
        if not self.goal_ready or self.arrived or not self.odom_ready(started):
            return
        try:
            if not self.message_fresh(message):
                raise ValueError("深度图时间戳过期/时钟不一致")
            depth = preprocess_depth(decode_depth_image(message), self.planner.height, self.planner.width)
            # 矩阵从右向左作用：规划系 -> 机体系 -> 世界系，得到终端转换需要的总旋转。
            rotation_wc = self.rotation_wb @ self.rotation_bc
            # 从测量位置/速度规划，但加速度沿用最近控制参考，与原节点默认神经控制方式一致。
            start = self.reference.copy() if self.args.plan_from_reference else np.stack(
                (self.position, self.velocity, self.reference[2]))
            state = physical_observation(*start, self.goal, rotation_wc)
            # 这段计时围住 planner.plan，包含输入张量准备、特征/Student 推理与结果转 CPU。
            # 上面的深度预处理和下面的世界系变换、Poly5 求解不在 inference_ms 内。
            infer_started = time.monotonic()
            result = self.planner.plan(
                depth, state, world_pos=start[0], rotation_wc=rotation_wc,
                goal_z=float(self.goal[2]), timestamp=started,
                return_all=bool(self.args.visualize))
            inference_ms = (time.monotonic() - infer_started) * 1000.
            # 推理太慢时不让一个已经过时的状态生成新控制轨迹。
            if not self.odom_ready(time.monotonic()) or time.monotonic() - started > self.args.sensor_timeout:
                raise ValueError("推理完成时输入已超时；请检查 GPU 占用和回调耗时")
            # 网络选中的是局部物理终端；加上当前起点并旋转后，才能给世界系控制器使用。
            terminal = terminals_to_world(result["selected_terminal"][None], rotation_wc, start[0])[0]
            # Preserve the original model input/selection, then constrain the executed world trajectory.
            # Learned costs refer to original 3D candidates; this is an explicit deployment variant.
            start = project_height(start, self.fixed_height)
            terminal = project_height(terminal, self.fixed_height)
            polynomials = make_polynomials(start, terminal, self.planner.duration)
        except Exception as error:
            self.statistics.failures += 1
            self.polynomials = None
            self.last_depth = None
            self.warn("planning", f"本帧规划失败，切换悬停参考：{type(error).__name__}: {error}")
            return

        # 只有本帧完整规划成功才替换旧轨迹；从这一时刻开始计算轨迹执行的 elapsed。
        self.polynomials, self.plan_started = polynomials, time.monotonic()
        self.last_depth, self.hold_position = started, None
        self.frames += 1
        self.last_result = {"frames": self.frames, "inference_ms": inference_ms,
                            **{key: result[key] for key in ("selected_index", "primitive_index", "sample_index",
                                                           "selected_cost", "selected_raw_oor")}}
        # 可视化失败不能让正确的控制规划也失败；两个职责分开处理。
        try:
            self.visualize(start, rotation_wc, result)
        except Exception as error:
            self.warn("visualization", f"轨迹显示失败（控制规划仍有效）：{error}")
        # 回调整体耗时包含预处理、推理、Poly5 和可视化，因此通常大于 inference_ms。
        callback_ms = (time.monotonic() - started) * 1000.
        self.statistics.record(result["selected_raw_oor"], inference_ms, callback_ms)
        self.last_result["callback_ms"] = callback_ms
        self.publish_status("planning")
        if self.args.verbose and time.monotonic() - self.log_times.get("timing", float("-inf")) >= 1.:
            self.get_logger().info(
                f"frames={self.frames}, infer={inference_ms:.1f}ms, "
                f"callback={(time.monotonic()-started)*1000:.1f}ms, "
                f"c={result['selected_cost']:.4f}, primitive={result['primitive_index']}, "
                f"sample={result['sample_index']}, raw_oor={result['selected_raw_oor']}")
            self.log_times["timing"] = time.monotonic()

    def publish_status(self, status):
        message = String()
        message.data = json.dumps({"mode": "one_step_student", "status": status,
                                   "dry_run": self.args.dry_run, **self.last_result}, allow_nan=False)
        self.status_pub.publish(message)

    def save_planner_stats(self, final=False):
        """批量评测读取此文件；写盘失败仅告警，不能中断控制。无输出参数时不写文件。"""
        if self.args.planner_stats is None:
            return
        try:
            self.statistics.write(self.args.planner_stats, {
                "mode": "one_step_student", "teacher_used_online": False, "final": final,
                "num_samples": self.planner.num_samples, "noise_mode": self.args.noise_mode,
                "seed": self.args.seed, "dry_run": self.args.dry_run,
                "fixed_height_m": self.fixed_height,
                "height_projection_after_selection": self.fixed_height is not None,
                "cost_scope": "original_3d_candidates",
            })
        except (OSError, ValueError) as error:
            self.warn("stats", f"规划统计保存失败：{error}")

    def record_control_status(self, status, now):
        """每个控制回调计数；状态变化立即通知、相同状态最多每秒两次。"""
        self.statistics.controls[status] += 1
        if status != self.last_control_status or now - self.last_control_status_time >= .5:
            self.publish_status(status)
            self.last_control_status, self.last_control_status_time = status, now

    def control_pub(self):
        """50 Hz 目标 timer，按真实经过时间采样；不把延迟回调误当固定 0.02 秒。

        故障/到达/轨迹过期时发布零速度、零加速度的位置悬停参考，EMPTY 标志让现有
        NetworkControl 走位置控制分支。不是已验证的急停器，传感器完全失效时仍需人工介入。
        """
        if self.ctrl_pub is None or self.position is None:
            return
        now = time.monotonic()
        # DDS 发现有延迟，不能仅在 __init__ 检查；运行中每秒再查一次。
        if now - self.last_graph_check >= 1.:
            self.last_graph_check = now
            self.publisher_conflict = self.count_publishers(self.args.ctrl_topic) > 1
        if self.publisher_conflict:
            self.record_control_status("publisher_conflict", now)
            self.warn("publisher", f"{self.args.ctrl_topic} 存在其他发布者；本节点暂停控制，先关闭旧规划节点")
            return  # 不再额外发布“悬停”与另一个规划器争夺同一控制器。
        # 所有条件满足才执行轨迹：目标有效、未到达、输入新鲜、轨迹存在且仍在有效时长内。
        active = (self.goal_ready and not self.arrived and self.odom_ready(now)
                  and self.last_depth is not None and now - self.last_depth <= self.args.sensor_timeout
                  and self.polynomials is not None and self.plan_started is not None
                  and 0. <= now - self.plan_started < self.planner.duration)
        if active:
            elapsed = now - self.plan_started
            # 外层取 p/v/a，内层取 x/y/z，多项式在同一实际 elapsed 下采样得到 [3,3]。
            reference = np.array([[getattr(poly, method)(elapsed) for poly in self.polynomials]
                                  for method in ("get_position", "get_velocity", "get_acceleration")])
            yaw, yaw_dot = calculate_yaw(reference[1], self.goal-reference[0], self.last_yaw, self.args.ctrl_dt)
        else:
            self.polynomials = None
            if self.hold_position is None:
                self.hold_position = self.position.copy()
            # 无有效轨迹时锁定首次进入悬停时的位置，速度/加速度参考设零。
            reference = np.stack((self.hold_position, np.zeros(3), np.zeros(3)))
            yaw, yaw_dot = self.last_yaw, 0.
            if self.goal_ready and not self.arrived:
                self.warn("hold", "暂无新鲜有效轨迹，正在发布位置悬停参考（检查深度、里程计或推理错误）")
        if self.fixed_height is not None:
            reference = project_height(reference, self.fixed_height)
            if active:
                # READY ignores position/velocity in the installed NetworkControl; supply z feedback.
                reference[2, 2] = height_acceleration(self.fixed_height, self.position[2], self.velocity[2],
                    self.args.height_kp, self.args.height_kd, self.args.height_accel_limit)
            # EMPTY already uses controller position feedback, so its feedforward az remains zero.
        if not np.isfinite(reference).all() or not np.isfinite([yaw, yaw_dot]).all():
            self.polynomials = None
            self.warn("command", "拒绝发布非有限控制指令")
            return
        message = PositionCommand()
        message.header.stamp = self.get_clock().now().to_msg()
        message.header.frame_id = self.args.world_frame
        # 控制器依靠 READY/EMPTY 区分轨迹跟踪与位置保持；只设速度为零并不等价。
        message.trajectory_flag = (message.TRAJECTORY_STATUS_READY if active else message.TRAJECTORY_STATUS_EMPTY)
        for vector, values in zip((message.position, message.velocity, message.acceleration), reference):
            vector.x, vector.y, vector.z = map(float, values)
        message.yaw, message.yaw_dot = float(yaw), float(yaw_dot)
        # 保存这次输出供下一次规划/航向平滑使用；它是控制参考，不是实际测量状态。
        self.reference, self.last_yaw = reference, float(yaw)
        self.ctrl_pub.publish(message)
        self.record_control_status("active" if active else "arrived_hold" if self.arrived else
                                   "waiting_goal" if not self.goal_ready else "input_hold", now)

    def visualize(self, start, rotation_wc, result):
        """复用原 RViz 两个 PointCloud2 话题；全部候选 intensity=c，越小越优。"""
        if not self.args.visualize:
            return
        header = Header()
        header.stamp, header.frame_id = self.get_clock().now().to_msg(), self.args.world_frame
        if self.best_pub.get_subscription_count() > 0:
            times = np.linspace(0., self.planner.duration, 21)
            xyz = np.stack([poly.get_position(times) for poly in self.polynomials], axis=-1).astype(np.float32)
            self.best_pub.publish(point_cloud2.create_cloud_xyz32(header, xyz))
        if self.all_pub.get_subscription_count() > 0:
            terminals = terminals_to_world(result["terminals"], rotation_wc, start[0])
            terminals = project_height(terminals, self.fixed_height)
            xyz = sample_trajectories(start, terminals, self.planner.duration)
            points = np.column_stack((xyz, np.repeat(result["scores"], 21))).astype(np.float32)
            fields = [PointField(name=name, offset=4*i, datatype=PointField.FLOAT32, count=1)
                      for i, name in enumerate(("x", "y", "z", "intensity"))]
            self.all_pub.publish(point_cloud2.create_cloud(header, fields, points))
