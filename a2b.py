#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import math
import argparse
import rospy

from geometry_msgs.msg import PoseStamped
from mavros_msgs.msg import State
from mavros_msgs.srv import CommandBool, SetMode


# python3 a2b.py --ax 5.5 --ay 0 --az 1.0 --bx 5.5 --by 5 --bz 1.0 --time_to_a 6.0 --time_to_b 8.0
# 用于通知 takeoff 节点退出
# 如果你的工程中 PositionCommand 来自 quadrotor_msgs，则使用 quadrotor_msgs
# 如果你的工程中是本地 control_msg.py，则自动 fallback
try:
    from quadrotor_msgs.msg import PositionCommand
except ImportError:
    from control_msg import PositionCommand


class FlyAToBNode:
    def __init__(self, args):
        rospy.init_node("fly_a_to_b_node")

        self.args = args

        self.current_state = State()
        self.current_pose = None

        self.state_sub = rospy.Subscriber(
            "/mavros/state",
            State,
            self.state_callback,
            queue_size=10
        )

        self.pose_sub = rospy.Subscriber(
            "/mavros/local_position/pose",
            PoseStamped,
            self.pose_callback,
            queue_size=10
        )

        # 真正控制 PX4 OFFBOARD 的 MAVROS setpoint
        self.setpoint_pub = rospy.Publisher(
            "/mavros/setpoint_position/local",
            PoseStamped,
            queue_size=10
        )

        # 用于通知 takeoff 节点退出的 topic
        self.pos_cmd_pub = rospy.Publisher(
            self.args.pos_cmd_topic,
            PositionCommand,
            queue_size=10
        )

        rospy.loginfo("Waiting for MAVROS services...")
        rospy.wait_for_service("/mavros/cmd/arming")
        rospy.wait_for_service("/mavros/set_mode")

        self.arming_client = rospy.ServiceProxy(
            "/mavros/cmd/arming",
            CommandBool
        )

        self.set_mode_client = rospy.ServiceProxy(
            "/mavros/set_mode",
            SetMode
        )

        self.rate = rospy.Rate(args.rate)

    def state_callback(self, msg):
        self.current_state = msg

    def pose_callback(self, msg):
        self.current_pose = msg

    def make_pose(self, x, y, z, yaw=0.0):
        pose = PoseStamped()
        pose.header.stamp = rospy.Time.now()
        pose.header.frame_id = "map"

        pose.pose.position.x = x
        pose.pose.position.y = y
        pose.pose.position.z = z

        pose.pose.orientation.x = 0.0
        pose.pose.orientation.y = 0.0
        pose.pose.orientation.z = math.sin(yaw / 2.0)
        pose.pose.orientation.w = math.cos(yaw / 2.0)

        return pose

    def make_pos_cmd(self, x, y, z, yaw=0.0):
        """
        构造 /aero/pos_cmd 消息。
        这里主要用于通知 takeoff 节点：后续控制程序已经启动，可以退出。
        """
        cmd = PositionCommand()

        if hasattr(cmd, "header"):
            cmd.header.stamp = rospy.Time.now()
            cmd.header.frame_id = "map"

        if hasattr(cmd, "trajectory_id"):
            cmd.trajectory_id = 1

        if hasattr(cmd, "trajectory_flag"):
            cmd.trajectory_flag = 1

        if hasattr(cmd, "position"):
            cmd.position.x = x
            cmd.position.y = y
            cmd.position.z = z

        if hasattr(cmd, "velocity"):
            cmd.velocity.x = 0.0
            cmd.velocity.y = 0.0
            cmd.velocity.z = 0.0

        if hasattr(cmd, "acceleration"):
            cmd.acceleration.x = 0.0
            cmd.acceleration.y = 0.0
            cmd.acceleration.z = 0.0

        if hasattr(cmd, "jerk"):
            cmd.jerk.x = 0.0
            cmd.jerk.y = 0.0
            cmd.jerk.z = 0.0

        if hasattr(cmd, "yaw"):
            cmd.yaw = yaw

        if hasattr(cmd, "yaw_dot"):
            cmd.yaw_dot = 0.0

        return cmd

    def publish_pose(self, pose):
        pose.header.stamp = rospy.Time.now()
        self.setpoint_pub.publish(pose)

    def publish_handover_pos_cmd(self, pose, num=20):
        """
        发布 /aero/pos_cmd，通知 takeoff 节点退出。
        同时继续发布 /mavros/setpoint_position/local，避免 OFFBOARD setpoint 空窗。
        """
        rospy.logwarn(
            "Publishing %s to notify takeoff node to stop...",
            self.args.pos_cmd_topic
        )

        x = pose.pose.position.x
        y = pose.pose.position.y
        z = pose.pose.position.z

        for _ in range(num):
            if rospy.is_shutdown():
                return

            # 关键：发布 /aero/pos_cmd 的同时，也继续发布 MAVROS 悬停 setpoint
            self.publish_pose(pose)

            cmd = self.make_pos_cmd(
                x=x,
                y=y,
                z=z,
                yaw=self.args.yaw
            )

            self.pos_cmd_pub.publish(cmd)
            self.rate.sleep()

        rospy.logwarn("Handover PositionCommand published.")

    def distance_to_target(self, target_pose):
        if self.current_pose is None:
            return float("inf")

        cx = self.current_pose.pose.position.x
        cy = self.current_pose.pose.position.y
        cz = self.current_pose.pose.position.z

        tx = target_pose.pose.position.x
        ty = target_pose.pose.position.y
        tz = target_pose.pose.position.z

        return math.sqrt(
            (cx - tx) ** 2 +
            (cy - ty) ** 2 +
            (cz - tz) ** 2
        )

    def wait_for_connection_and_pose(self):
        rospy.loginfo("Waiting for FCU connection...")

        while not rospy.is_shutdown() and not self.current_state.connected:
            self.rate.sleep()

        rospy.loginfo("FCU connected.")

        rospy.loginfo("Waiting for local position...")

        while not rospy.is_shutdown() and self.current_pose is None:
            self.rate.sleep()

        rospy.loginfo("Local position received.")

    def send_initial_setpoints(self, target_pose, num=100):
        """
        连续发布 setpoint，确保本节点已经开始接管 OFFBOARD setpoint。
        """
        rospy.loginfo("Sending initial MAVROS setpoints...")

        for _ in range(num):
            if rospy.is_shutdown():
                return

            self.publish_pose(target_pose)
            self.rate.sleep()

    def set_offboard_and_arm(self, hold_pose):
        """
        确保 PX4 处于 OFFBOARD 且 armed。
        如果 takeoff 节点已经完成 OFFBOARD + arm，这里会很快通过。
        """
        last_request = rospy.Time.now()

        while not rospy.is_shutdown():
            self.publish_pose(hold_pose)

            now = rospy.Time.now()

            if self.current_state.mode != "OFFBOARD" and \
                    (now - last_request > rospy.Duration(2.0)):

                try:
                    res = self.set_mode_client(
                        base_mode=0,
                        custom_mode="OFFBOARD"
                    )

                    if res.mode_sent:
                        rospy.loginfo("OFFBOARD mode enabled.")
                    else:
                        rospy.logwarn("Failed to set OFFBOARD mode.")

                except rospy.ServiceException as e:
                    rospy.logerr("Set mode service call failed: %s", str(e))

                last_request = now

            elif not self.current_state.armed and \
                    (now - last_request > rospy.Duration(2.0)):

                try:
                    res = self.arming_client(True)

                    if res.success:
                        rospy.loginfo("Vehicle armed.")
                    else:
                        rospy.logwarn("Failed to arm vehicle.")

                except rospy.ServiceException as e:
                    rospy.logerr("Arming service call failed: %s", str(e))

                last_request = now

            if self.current_state.mode == "OFFBOARD" and self.current_state.armed:
                rospy.loginfo("Vehicle is in OFFBOARD mode and armed.")
                break

            self.rate.sleep()

    def hold_position(self, hold_pose, hold_time):
        rospy.loginfo("Holding position for %.1f seconds...", hold_time)

        start_time = rospy.Time.now()

        while not rospy.is_shutdown():
            self.publish_pose(hold_pose)

            if (rospy.Time.now() - start_time).to_sec() > hold_time:
                break

            self.rate.sleep()

    def fly_to_timed(self, target_pose, duration, name="target"):
        """
        按指定时间 duration 从当前位置飞到目标点。
        方法：当前位置 -> 目标点线性插值，连续发布中间 setpoint。

        注意：
        1. duration 太短时，PX4 可能受 MPC_XY_VEL_MAX / MPC_ACC_HOR 限制而跟不上；
        2. 时间结束后，会继续发布最终目标点，等待飞机真正收敛到目标附近。
        """
        if duration <= 0.0:
            rospy.logwarn(
                "Duration for %s <= 0. Fallback to direct target publishing.",
                name
            )
            self.fly_to_direct(target_pose, name=name)
            return

        while not rospy.is_shutdown() and self.current_pose is None:
            self.rate.sleep()

        start_x = self.current_pose.pose.position.x
        start_y = self.current_pose.pose.position.y
        start_z = self.current_pose.pose.position.z

        target_x = target_pose.pose.position.x
        target_y = target_pose.pose.position.y
        target_z = target_pose.pose.position.z

        dx = target_x - start_x
        dy = target_y - start_y
        dz = target_z - start_z

        total_dist = math.sqrt(dx * dx + dy * dy + dz * dz)
        desired_speed = total_dist / duration if duration > 1e-6 else 0.0

        rospy.loginfo(
            "Timed flight to %s: duration=%.2f s, distance=%.2f m, desired_speed=%.2f m/s",
            name,
            duration,
            total_dist,
            desired_speed
        )

        start_time = rospy.Time.now()

        while not rospy.is_shutdown():
            elapsed = (rospy.Time.now() - start_time).to_sec()

            ratio = elapsed / duration
            ratio = max(0.0, min(1.0, ratio))

            x = start_x + ratio * dx
            y = start_y + ratio * dy
            z = start_z + ratio * dz

            interp_pose = self.make_pose(
                x,
                y,
                z,
                self.args.yaw
            )

            self.publish_pose(interp_pose)

            dist_to_final = self.distance_to_target(target_pose)

            rospy.loginfo_throttle(
                1.0,
                "Flying to %s: elapsed=%.2f/%.2f s, ratio=%.2f, dist_to_final=%.3f m",
                name,
                elapsed,
                duration,
                ratio,
                dist_to_final
            )

            if elapsed >= duration:
                break

            self.rate.sleep()

        rospy.loginfo(
            "Timed segment to %s finished. Settling at final target...",
            name
        )

        settle_start = rospy.Time.now()

        while not rospy.is_shutdown():
            self.publish_pose(target_pose)

            dist = self.distance_to_target(target_pose)

            rospy.loginfo_throttle(
                1.0,
                "Settling at %s: distance=%.3f m",
                name,
                dist
            )

            if dist < self.args.reach_thresh:
                rospy.loginfo("Reached %s.", name)
                break

            if self.args.settle_timeout > 0:
                settle_elapsed = (rospy.Time.now() - settle_start).to_sec()

                if settle_elapsed > self.args.settle_timeout:
                    rospy.logwarn(
                        "Settle timeout at %s. Current distance: %.3f m",
                        name,
                        dist
                    )
                    break

            self.rate.sleep()

    def fly_to_direct(self, target_pose, name="target"):
        """
        备用模式：直接发布目标点，让 PX4 自己决定速度。
        """
        rospy.loginfo(
            "Direct flying to %s: x=%.2f, y=%.2f, z=%.2f",
            name,
            target_pose.pose.position.x,
            target_pose.pose.position.y,
            target_pose.pose.position.z
        )

        start_time = rospy.Time.now()

        while not rospy.is_shutdown():
            self.publish_pose(target_pose)

            dist = self.distance_to_target(target_pose)

            rospy.loginfo_throttle(
                1.0,
                "Distance to %s: %.3f m",
                name,
                dist
            )

            if dist < self.args.reach_thresh:
                rospy.loginfo("Reached %s.", name)
                break

            if self.args.timeout > 0:
                elapsed = (rospy.Time.now() - start_time).to_sec()

                if elapsed > self.args.timeout:
                    rospy.logwarn(
                        "Timeout while flying to %s. Current distance: %.3f m",
                        name,
                        dist
                    )
                    break

            self.rate.sleep()

    def run(self):
        self.wait_for_connection_and_pose()

        # 目标 A、B
        pose_a = self.make_pose(
            self.args.ax,
            self.args.ay,
            self.args.az,
            self.args.yaw
        )

        pose_b = self.make_pose(
            self.args.bx,
            self.args.by,
            self.args.bz,
            self.args.yaw
        )

        # 关键：
        # 交接阶段不要直接发布 A 点，而是先读取当前位置作为 handover 悬停点。
        current_x = self.current_pose.pose.position.x
        current_y = self.current_pose.pose.position.y
        current_z = self.current_pose.pose.position.z

        handover_pose = self.make_pose(
            current_x,
            current_y,
            current_z,
            self.args.yaw
        )

        rospy.loginfo(
            "Handover hold pose: x=%.2f, y=%.2f, z=%.2f",
            current_x,
            current_y,
            current_z
        )

        # Step 1：先发布当前位置悬停 setpoint，确保本节点接管 MAVROS setpoint。
        self.send_initial_setpoints(
            handover_pose,
            num=self.args.initial_setpoints
        )

        # Step 2：发布 /aero/pos_cmd 通知 takeoff 节点退出。
        # 同时继续发布 handover_pose，避免 setpoint 空窗。
        if self.args.publish_handover:
            self.publish_handover_pos_cmd(
                handover_pose,
                num=self.args.handover_msgs
            )

        # Step 3：交接后继续在当前位置悬停一小段时间，确保 takeoff 节点已经退出。
        self.hold_position(
            handover_pose,
            self.args.handover_hold
        )

        # Step 4：确认当前节点处于 OFFBOARD 控制状态。
        self.set_offboard_and_arm(handover_pose)

        # Step 5：按指定时间飞向 A 点。
        self.fly_to_timed(
            pose_a,
            self.args.time_to_a,
            name="Point A"
        )

        # Step 6：在 A 点悬停。
        self.hold_position(pose_a, self.args.hold_a)

        # Step 7：按指定时间飞向 B 点。
        self.fly_to_timed(
            pose_b,
            self.args.time_to_b,
            name="Point B"
        )

        # Step 8：在 B 点悬停。
        self.hold_position(pose_b, self.args.hold_b)

        rospy.loginfo("Mission finished. Holding at Point B.")

        while not rospy.is_shutdown():
            self.publish_pose(pose_b)
            self.rate.sleep()


def parse_args():
    parser = argparse.ArgumentParser(
        description="Fly UAV from current hover point to A and then B with safe handover and timed motion."
    )

    parser.add_argument("--ax", type=float, default=0.0, help="Point A x")
    parser.add_argument("--ay", type=float, default=0.0, help="Point A y")
    parser.add_argument("--az", type=float, default=1.0, help="Point A z")

    parser.add_argument("--bx", type=float, default=1.0, help="Point B x")
    parser.add_argument("--by", type=float, default=0.0, help="Point B y")
    parser.add_argument("--bz", type=float, default=1.0, help="Point B z")

    parser.add_argument("--yaw", type=float, default=0.0, help="Yaw angle in rad")

    parser.add_argument(
        "--rate",
        type=float,
        default=20.0,
        help="Setpoint publish rate"
    )

    parser.add_argument(
        "--reach_thresh",
        type=float,
        default=0.15,
        help="Reach threshold in meters"
    )

    parser.add_argument(
        "--timeout",
        type=float,
        default=20.0,
        help="Timeout for direct waypoint mode, 0 means no timeout"
    )

    parser.add_argument(
        "--settle_timeout",
        type=float,
        default=5.0,
        help="Extra time to wait for reaching target after timed segment"
    )

    parser.add_argument(
        "--time_to_a",
        type=float,
        default=5.0,
        help="Desired time to reach Point A in seconds"
    )

    parser.add_argument(
        "--time_to_b",
        type=float,
        default=5.0,
        help="Desired time to reach Point B in seconds"
    )

    parser.add_argument(
        "--hold_a",
        type=float,
        default=2.0,
        help="Hold time at point A"
    )

    parser.add_argument(
        "--hold_b",
        type=float,
        default=5.0,
        help="Hold time at point B"
    )

    parser.add_argument(
        "--pos_cmd_topic",
        type=str,
        default="/aero/pos_cmd",
        help="Topic used to notify takeoff node to exit"
    )

    parser.add_argument(
        "--initial_setpoints",
        type=int,
        default=40,
        help="Number of initial MAVROS setpoints at current hover pose before handover"
    )

    parser.add_argument(
        "--handover_msgs",
        type=int,
        default=20,
        help="Number of /aero/pos_cmd messages to publish for handover"
    )

    parser.add_argument(
        "--handover_hold",
        type=float,
        default=1.0,
        help="Hold current position after handover before flying to Point A"
    )

    parser.add_argument(
        "--no_publish_handover",
        action="store_true",
        help="Do not publish /aero/pos_cmd handover message"
    )

    args = parser.parse_args()

    args.publish_handover = not args.no_publish_handover

    return args


if __name__ == "__main__":
    args = parse_args()

    try:
        node = FlyAToBNode(args)
        node.run()
    except rospy.ROSInterruptException:
        pass
