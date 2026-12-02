#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import math
import rospy
from geometry_msgs.msg import TwistStamped
from control_msg import PositionCommand


def clamp(x, lo, hi):
    return max(lo, min(hi, x))


def step_towards(cur, target, max_step):
    if target > cur + max_step:
        return cur + max_step
    if target < cur - max_step:
        return cur - max_step
    return target


class YopoBridgeStableVelocity:
    def __init__(self):
        rospy.init_node("yopo_to_mavros_bridge_stable_velocity", anonymous=False)

        # ---------------- params ----------------
        self.pub_rate = rospy.get_param("~pub_rate", 30.0)          # 固定发布频率
        self.cmd_timeout = rospy.get_param("~cmd_timeout", 0.20)    # YOPO命令超时后刹停

        # 先保守一点，跑稳后再慢慢加
        self.speed_scale = rospy.get_param("~speed_scale", 0.35)

        self.max_vx = rospy.get_param("~max_vx", 0.8)
        self.max_vy = rospy.get_param("~max_vy", 0.8)
        self.max_vz = rospy.get_param("~max_vz", 0.4)

        self.max_ax = rospy.get_param("~max_ax", 1.0)   # 速度变化率限制（相当于加速度限幅）
        self.max_ay = rospy.get_param("~max_ay", 1.0)
        self.max_az = rospy.get_param("~max_az", 0.8)

        self.max_yaw_rate = rospy.get_param("~max_yaw_rate", 0.6)   # rad/s
        self.max_yaw_acc = rospy.get_param("~max_yaw_acc", 1.0)     # rad/s^2

        self.vxy_deadband = rospy.get_param("~vxy_deadband", 0.05)
        self.vz_deadband = rospy.get_param("~vz_deadband", 0.03)
        self.yaw_speed_gate = rospy.get_param("~yaw_speed_gate", 0.15)

        self.use_z = rospy.get_param("~use_z", True)

        # 低通滤波系数，越大越平滑，响应越慢
        self.alpha = rospy.get_param("~alpha", 0.25)

        # ---------------- ROS I/O ----------------
        self.vel_pub = rospy.Publisher(
            "/mavros/setpoint_velocity/cmd_vel",
            TwistStamped,
            queue_size=20
        )

        self.yopo_sub = rospy.Subscriber(
            "/yopo/pos_cmd",
            PositionCommand,
            self.yopo_cmd_callback,
            queue_size=20
        )

        # ---------------- state ----------------
        self.latest_cmd = None
        self.last_rx_time = rospy.Time(0)

        self.target_vx = 0.0
        self.target_vy = 0.0
        self.target_vz = 0.0
        self.target_yaw_rate = 0.0

        self.cmd_vx = 0.0
        self.cmd_vy = 0.0
        self.cmd_vz = 0.0
        self.cmd_yaw_rate = 0.0

        self.timer = rospy.Timer(rospy.Duration(1.0 / self.pub_rate), self.publish_timer_cb)

        rospy.loginfo("Stable YOPO -> MAVROS velocity bridge started.")

    def yopo_cmd_callback(self, msg: PositionCommand):
        self.latest_cmd = msg
        self.last_rx_time = rospy.Time.now()

        # 1) 从YOPO取速度
        vx = msg.velocity.x * self.speed_scale
        vy = msg.velocity.y * self.speed_scale
        vz = msg.velocity.z * self.speed_scale if self.use_z else 0.0

        # 2) 限速
        vx = clamp(vx, -self.max_vx, self.max_vx)
        vy = clamp(vy, -self.max_vy, self.max_vy)
        vz = clamp(vz, -self.max_vz, self.max_vz)

        # 3) 死区
        if math.hypot(vx, vy) < self.vxy_deadband:
            vx, vy = 0.0, 0.0
        if abs(vz) < self.vz_deadband:
            vz = 0.0

        # 4) yaw抑制：速度太小时，不要一边原地转一边不走
        speed_norm = math.sqrt(vx * vx + vy * vy + vz * vz)
        if speed_norm < self.yaw_speed_gate:
            yaw_rate = 0.0
        else:
            yaw_rate = clamp(msg.yaw_dot, -self.max_yaw_rate, self.max_yaw_rate)

        self.target_vx = vx
        self.target_vy = vy
        self.target_vz = 0
        self.target_yaw_rate = yaw_rate

    def publish_timer_cb(self, event):

        if event.last_real is None:
            dt = 1.0 / self.pub_rate
        else:
            dt = (event.current_real - event.last_real).to_sec()
            if dt <= 0.0:
                dt = 1.0 / self.pub_rate

        now = rospy.Time.now()
        fresh = (self.latest_cmd is not None) and ((now - self.last_rx_time).to_sec() <= self.cmd_timeout)

        # 若YOPO命令超时，平滑刹停
        if not fresh:
            self.target_vx = 0.0
            self.target_vy = 0.0
            self.target_vz = 0.0
            self.target_yaw_rate = 0.0

        # 1) 先做加速度限幅（限制相邻周期变化）
        vx_limited = step_towards(self.cmd_vx, self.target_vx, self.max_ax * dt)
        vy_limited = step_towards(self.cmd_vy, self.target_vy, self.max_ay * dt)
        vz_limited = step_towards(self.cmd_vz, self.target_vz, self.max_az * dt)
        yaw_limited = step_towards(self.cmd_yaw_rate, self.target_yaw_rate, self.max_yaw_acc * dt)

        # 2) 再做一层低通滤波
        self.cmd_vx = (1.0 - self.alpha) * self.cmd_vx + self.alpha * vx_limited
        self.cmd_vy = (1.0 - self.alpha) * self.cmd_vy + self.alpha * vy_limited
        self.cmd_vz = (1.0 - self.alpha) * self.cmd_vz + self.alpha * vz_limited
        self.cmd_yaw_rate = (1.0 - self.alpha) * self.cmd_yaw_rate + self.alpha * yaw_limited

        # 3) 发布给MAVROS
        twist_msg = TwistStamped()
        twist_msg.header.stamp = now

        # 注意：frame_id 只是标注，不决定MAVROS使用哪个坐标系
        # 真正起作用的是 /mavros/setpoint_velocity/mav_frame
        twist_msg.header.frame_id = "map"

        twist_msg.twist.linear.x = self.cmd_vx
        twist_msg.twist.linear.y = self.cmd_vy
        twist_msg.twist.linear.z = self.cmd_vz

        twist_msg.twist.angular.x = 0.0
        twist_msg.twist.angular.y = 0.0
        twist_msg.twist.angular.z = self.cmd_yaw_rate

        self.vel_pub.publish(twist_msg)

        rospy.loginfo_throttle(
            1.0,
            f"[bridge] cmd_vel = "
            f"({self.cmd_vx:.2f}, {self.cmd_vy:.2f}, {self.cmd_vz:.2f}), "
            f"yaw_rate = {self.cmd_yaw_rate:.2f}"
        )


if __name__ == "__main__":
    try:
        YopoBridgeStableVelocity()
        rospy.spin()
    except rospy.ROSInterruptException:
        pass