"""新单步 Student 的 ROS2 仿真入口；不要使用旧 test_yopo_ros2.py 加载此权重。

先检查（不导入 ROS、不发布控制）：
  python test_aero_flow_ros2.py --checkpoint saved/AeroFlow_0/best.pt --check-model --device cpu
只显示轨迹：同一命令去掉 --check-model --device cpu，加 --dry-run。
正式仿真：python test_aero_flow_ros2.py --checkpoint saved/AeroFlow_0/best.pt
--checkpoint 支持精简推理文件和旧完整训练 checkpoint；精简文件可减少模型加载时间。
详见 docs/AERO_Flow_ROS2_Testing.md；本入口仅面向已知模拟器，不用于直接实飞。
"""

import argparse
import json
import math
from pathlib import Path


ROOT = Path(__file__).resolve().parent


def parser():
    """--help 不需要 ROS 环境；默认保留旧模拟器话题、目标点与控制周期。"""
    result = argparse.ArgumentParser(description=__doc__)
    result.add_argument("--checkpoint", "--weight", default="saved/AeroFlow_0/best.pt",
                        help="精简推理 checkpoint（推荐）或旧完整训练 checkpoint")
    result.add_argument("--device", default="cuda:0")
    # 这里控制部署 K；不自动继承训练配置的 k_train/k_eval，做一致性实验时要显式设置。
    result.add_argument("--num-samples", type=int, default=8, help="每个 primitive 候选数，默认共 120 条")
    result.add_argument("--seed", type=int, default=0)
    result.add_argument("--noise-mode", choices=("fresh", "fixed"), default="fresh")
    result.add_argument("--deterministic-sde", action="store_true",
                        help="关闭 SDE 的 3 维动作噪声，并跨帧复用由 seed 生成的终点噪声")
    result.add_argument("--safety-cost-weight", type=float, default=0.0,
                        help="可选：选优时叠加的 c_safe 保守权重 alpha（score = c + alpha*c_safe）")
    result.add_argument("--vertical-penalty-weight", type=float, default=0.0,
                        help="可选：选优时对终点世界系高度偏离 |z_T - goal_z| 的惩罚权重 beta_z")
    result.add_argument("--check-model", action="store_true", help="只检查权重和一次推理，不创建 ROS 节点")
    result.add_argument("--dry-run", action="store_true", help="订阅传感器并可视化，不创建控制发布器")
    result.add_argument("--wait-for-goal", action="store_true", help="等待 RViz Goal 后才开始规划")
    result.add_argument("--initial-goal", type=float, nargs=3, default=(100., 0., 2.), metavar=("X", "Y", "Z"))
    result.add_argument("--goal-height", type=float, default=2., help="RViz 2D Goal 的目标高度，不约束整段轨迹")
    result.add_argument("--fixed-height", type=float, default=None,
                        help="可选：将执行轨迹投影到此世界系高度，并对垂直加速度增加高度反馈")
    result.add_argument("--height-kp", type=float, default=6.2)
    result.add_argument("--height-kd", type=float, default=4.)
    result.add_argument("--height-accel-limit", type=float, default=4., help="垂直反馈加速度限幅 m/s²")
    result.add_argument("--arrival-radius", type=float, default=5.)
    result.add_argument("--pitch-angle-deg", type=float, default=0., help="沿用旧 R_bc 安装俯仰约定")
    result.add_argument("--plan-from-reference", action="store_true", help="默认从测量位置/速度规划，与旧神经控制模式一致")
    result.add_argument("--sensor-timeout", type=float, default=.5, help="输入超时后停止续算旧轨迹，发悬停参考")
    result.add_argument("--ctrl-dt", type=float, default=.02)
    result.add_argument("--visualize", type=int, choices=(0, 1), default=1)
    result.add_argument("--verbose", type=int, choices=(0, 1), default=1)
    result.add_argument("--odom-topic", default="/sim/odom")
    result.add_argument("--depth-topic", default="/depth_image")
    result.add_argument("--goal-topic", default="/goal_pose")
    result.add_argument("--ctrl-topic", default="/so3_control/pos_cmd")
    result.add_argument("--world-frame", default="world")
    result.add_argument("--status-topic", default="/aero_flow/planner_status")
    result.add_argument("--planner-stats", type=Path, help="可选：全帧规划统计 JSON，每秒及正常退出时保存")
    return result


def main(argv=None):
    # 先解析本脚本参数，剩余部分交给 ROS；拼错的非 ROS 参数会在下面被拒绝。
    args, ros_args = parser().parse_known_args(argv)
    # ROS 参数必须显式放在 --ros-args 后，避免拼错 CLI 时被默默忽略。
    if ros_args and ros_args[0] != "--ros-args":
        parser().error(f"未知参数：{' '.join(ros_args)}")
    if args.num_samples < 1 or not 0 <= args.seed < 2**32:
        parser().error("num-samples 必须 >=1，seed 必须在 [0,2**32) 内")
    for name in ("arrival_radius", "sensor_timeout", "ctrl_dt"):
        if not math.isfinite(getattr(args, name)) or getattr(args, name) <= 0:
            parser().error(f"{name} 必须为有限正数")
    for name in ("safety_cost_weight", "vertical_penalty_weight"):
        val = getattr(args, name)
        if not math.isfinite(val) or val < 0:
            parser().error(f"{name} 必须为有限非负数")
    if not all(math.isfinite(value) for value in (*args.initial_goal, args.goal_height, args.pitch_angle_deg)):
        parser().error("目标和安装角必须有限")
    if args.fixed_height is not None:
        if not math.isfinite(args.fixed_height) or args.fixed_height <= 0:
            parser().error("fixed-height 必须为有限正数")
        for name in ("height_kp", "height_kd", "height_accel_limit"):
            if not math.isfinite(getattr(args,name)) or getattr(args,name)<=0:
                parser().error(f"{name} 必须为有限正数")
        args.initial_goal = [*args.initial_goal[:2], args.fixed_height]
        args.goal_height = args.fixed_height
    checkpoint = Path(args.checkpoint).expanduser()
    checkpoint = checkpoint if checkpoint.is_absolute() else ROOT / checkpoint
    if not checkpoint.is_file():
        parser().error(f"找不到新 AERO-Flow 权重：{checkpoint}")

    from policy.aero_flow_ros_adapter import StudentPlanner
    print(f"加载 Student：{checkpoint}", flush=True)
    planner = StudentPlanner.load(checkpoint, args.device, num_samples=args.num_samples,
                                  seed=args.seed, noise_mode=args.noise_mode,
                                  deterministic_sde=args.deterministic_sde,
                                  safety_cost_weight=args.safety_cost_weight,
                                  vertical_penalty_weight=args.vertical_penalty_weight)
    # 先做一次独立预热再创建 ROS 节点；预热结果不计入正式 trial 的推理耗时。
    check = planner.warm_up()
    print(json.dumps({"device": str(planner.device), "candidates": 15 * args.num_samples,
                      "deterministic_sde": bool(args.deterministic_sde),
                      "trajectory_seconds": planner.duration, "selected_cost": check["selected_cost"],
                      "selected_terminal_shape": list(check["selected_terminal"].shape),
                      "teacher_used_online": False}, ensure_ascii=False), flush=True)
    if args.check_model:
        print("模型检查通过；未创建 ROS 节点或发布控制指令。")
        return

    # 延迟导入，离线模型检查与 --help 不依赖 rclpy/自定义 ROS 消息。
    try:
        import rclpy
        from policy.aero_flow_ros_node import AeroFlowNode
    except ImportError as error:
        raise SystemExit("ROS2 依赖不可用。请 source /opt/ros/humble/setup.bash 和 "
                         "../Controller/install/setup.bash、../Simulator/install/setup.bash，"
                         f"然后使用兼容的 aero Python 环境。原始错误：{error}") from error
    rclpy.init(args=ros_args)
    node = None
    try:
        # 此处才真正订阅话题、创建 timer；此前加载模型不会向控制器发送指令。
        node = AeroFlowNode(args, planner)
        rclpy.spin(node)  # 单线程：回调不会交叉修改轨迹；慢推理会延迟控制，需要观察耗时。
    except KeyboardInterrupt:
        pass
    finally:
        if node is not None:
            # 正常结束或 Ctrl+C 时补写最终统计；强制杀进程只能依赖此前的周期保存。
            node.save_planner_stats(final=True)
            node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
