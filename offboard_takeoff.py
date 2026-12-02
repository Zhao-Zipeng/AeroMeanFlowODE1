#!/usr/bin/env python3
# -*- coding: utf-8 -*-


# python3 offboard_takeoff.py --height 1.0

import rospy
import argparse
import math

from geometry_msgs.msg import PoseStamped
from mavros_msgs.msg import State
from mavros_msgs.srv import CommandBool, CommandBoolRequest
from mavros_msgs.srv import SetMode, SetModeRequest


class OffboardTakeoff:
    def __init__(
        self,
        takeoff_height=1.0,
        rate_hz=20.0,
        pos_cmd_topic="/aero/pos_cmd",
        reach_thresh=0.10,
        stable_time=1.0,
        exit_on_pos_cmd=True
    ):
        rospy.init_node("offboard_takeoff_node")

        self.takeoff_height = takeoff_height
        self.rate = rospy.Rate(rate_hz)

        self.reach_thresh = reach_thresh
        self.stable_time = stable_time
        self.exit_on_pos_cmd = exit_on_pos_cmd

        self.current_state = State()
        self.current_pose = None

        # 是否已经收到后续控制程序的 PositionCommand
        self.pos_cmd_received = False
        self.pos_cmd_time = None

        self.state_sub = rospy.Subscriber(
            "/mavros/state",
            State,
            self.state_cb,
            queue_size=10
        )

        self.pose_sub = rospy.Subscriber(
            "/mavros/local_position/pose",
            PoseStamped,
            self.pose_cb,
            queue_size=10
        )

        self.local_pos_pub = rospy.Publisher(
            "/mavros/setpoint_position/local",
            PoseStamped,
            queue_size=10
        )

        # 这里只需要判断 /aero/pos_cmd 有没有消息，不需要解析消息内容
        # 因此用 rospy.AnyMsg，避免必须 import quadrotor_msgs/PositionCommand
        self.pos_cmd_sub = rospy.Subscriber(
            pos_cmd_topic,
            rospy.AnyMsg,
            self.pos_cmd_cb,
            queue_size=1
        )

        rospy.loginfo("Listening for external PositionCommand on: %s", pos_cmd_topic)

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

    def state_cb(self, msg):
        self.current_state = msg

    def pose_cb(self, msg):
        self.current_pose = msg

    def pos_cmd_cb(self, msg):
        if not self.pos_cmd_received:
            rospy.logwarn("Received external PositionCommand. Handover requested.")
        self.pos_cmd_received = True
        self.pos_cmd_time = rospy.Time.now()

    def wait_for_fcu_connection(self):
        rospy.loginfo("Waiting for FCU connection...")

        while not rospy.is_shutdown() and not self.current_state.connected:
            self.rate.sleep()

        rospy.loginfo("FCU connected.")

    def wait_for_local_pose(self):
        rospy.loginfo("Waiting for local position...")

        while not rospy.is_shutdown() and self.current_pose is None:
            self.rate.sleep()

        rospy.loginfo("Local position received.")

    def make_target_pose(self, x, y, z, yaw=0.0):
        pose = PoseStamped()
        pose.header.frame_id = "map"
        pose.header.stamp = rospy.Time.now()

        pose.pose.position.x = x
        pose.pose.position.y = y
        pose.pose.position.z = z

        pose.pose.orientation.x = 0.0
        pose.pose.orientation.y = 0.0
        pose.pose.orientation.z = math.sin(yaw / 2.0)
        pose.pose.orientation.w = math.cos(yaw / 2.0)

        return pose

    def publish_pose(self, pose):
        pose.header.stamp = rospy.Time.now()
        self.local_pos_pub.publish(pose)

    def set_offboard_mode(self):
        req = SetModeRequest()
        req.base_mode = 0
        req.custom_mode = "OFFBOARD"

        try:
            res = self.set_mode_client(req)
            return res.mode_sent
        except rospy.ServiceException as e:
            rospy.logerr("SetMode service failed: %s", str(e))
            return False

    def arm_vehicle(self):
        req = CommandBoolRequest()
        req.value = True

        try:
            res = self.arming_client(req)
            return res.success
        except rospy.ServiceException as e:
            rospy.logerr("Arming service failed: %s", str(e))
            return False

    def run(self):
        self.wait_for_fcu_connection()
        self.wait_for_local_pose()

        start_x = self.current_pose.pose.position.x
        start_y = self.current_pose.pose.position.y
        target_z = self.takeoff_height

        rospy.loginfo(
            "Takeoff target: x=%.2f, y=%.2f, z=%.2f",
            start_x,
            start_y,
            target_z
        )

        target_pose = self.make_target_pose(
            x=start_x,
            y=start_y,
            z=target_z,
            yaw=0.0
        )

        # PX4 要求进入 OFFBOARD 前必须先连续收到 setpoint
        rospy.loginfo("Publishing initial setpoints...")

        for _ in range(100):
            if rospy.is_shutdown():
                return
            self.publish_pose(target_pose)
            self.rate.sleep()

        last_request = rospy.Time.now()

        rospy.loginfo("Trying to switch to OFFBOARD and arm...")

        while not rospy.is_shutdown():
            self.publish_pose(target_pose)

            now = rospy.Time.now()

            if self.current_state.mode != "OFFBOARD" and \
                    (now - last_request > rospy.Duration(2.0)):

                if self.set_offboard_mode():
                    rospy.loginfo("OFFBOARD mode enabled.")
                else:
                    rospy.logwarn("Failed to enable OFFBOARD mode.")

                last_request = now

            elif not self.current_state.armed and \
                    (now - last_request > rospy.Duration(2.0)):

                if self.arm_vehicle():
                    rospy.loginfo("Vehicle armed.")
                else:
                    rospy.logwarn("Failed to arm vehicle.")

                last_request = now

            if self.current_state.mode == "OFFBOARD" and self.current_state.armed:
                rospy.loginfo("Vehicle is armed and in OFFBOARD mode.")
                break

            self.rate.sleep()

        rospy.loginfo("Taking off and holding position...")

        reach_start_time = None
        takeoff_reached = False

        while not rospy.is_shutdown():
            # 起飞节点在退出前必须持续发布悬停 setpoint
            self.publish_pose(target_pose)

            if self.current_pose is not None:
                current_z = self.current_pose.pose.position.z
                z_error = abs(current_z - target_z)

                rospy.loginfo_throttle(
                    1.0,
                    "Current z: %.2f m, target z: %.2f m, z_error: %.3f m, pos_cmd_received: %s",
                    current_z,
                    target_z,
                    z_error,
                    str(self.pos_cmd_received)
                )

                # 判断是否到达起飞高度
                if z_error < self.reach_thresh:
                    if reach_start_time is None:
                        reach_start_time = rospy.Time.now()

                    stable_duration = (rospy.Time.now() - reach_start_time).to_sec()

                    if stable_duration >= self.stable_time and not takeoff_reached:
                        takeoff_reached = True
                        rospy.loginfo(
                            "Takeoff height reached and stable for %.2f s.",
                            stable_duration
                        )
                else:
                    reach_start_time = None

            # 只有起飞完成后，收到 /aero/pos_cmd 才退出
            if takeoff_reached and self.exit_on_pos_cmd and self.pos_cmd_received:
                rospy.logwarn(
                    "External /aero/pos_cmd detected after takeoff. "
                    "Shutting down takeoff node and handing over control."
                )
                return

            self.rate.sleep()


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--height",
        type=float,
        default=1.0,
        help="Takeoff height in meters"
    )

    parser.add_argument(
        "--rate",
        type=float,
        default=20.0,
        help="Setpoint publish rate"
    )

    parser.add_argument(
        "--pos_cmd_topic",
        type=str,
        default="/aero/pos_cmd",
        help="External PositionCommand topic used for handover"
    )

    parser.add_argument(
        "--reach_thresh",
        type=float,
        default=0.10,
        help="Height threshold for takeoff completion"
    )

    parser.add_argument(
        "--stable_time",
        type=float,
        default=1.0,
        help="Required stable time at takeoff height"
    )

    parser.add_argument(
        "--no_exit_on_pos_cmd",
        action="store_true",
        help="Do not exit when external pos_cmd is received"
    )

    args = parser.parse_args()

    node = OffboardTakeoff(
        takeoff_height=args.height,
        rate_hz=args.rate,
        pos_cmd_topic=args.pos_cmd_topic,
        reach_thresh=args.reach_thresh,
        stable_time=args.stable_time,
        exit_on_pos_cmd=not args.no_exit_on_pos_cmd
    )

    node.run()


if __name__ == "__main__":
    main()
