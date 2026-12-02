import rospy
import std_msgs.msg
from nav_msgs.msg import Odometry
from geometry_msgs.msg import PoseStamped, TwistStamped
from cv_bridge import CvBridge
from threading import Lock
from sensor_msgs.msg import PointCloud2, PointField, Image
from sensor_msgs import point_cloud2

import cv2
import os
import time
import torch
import numpy as np
import argparse
from scipy.spatial.transform import Rotation as R

from config.config import cfg
from control_msg import PositionCommand
from policy.yopo_network import YopoNetwork
from policy.yopo_network_moe import YopoNetworkMoEV2
from policy.poly_solver import *
from policy.state_transform import *
# from mav_planning_msgs.msgs import PolynomialTrajectory
# from control_msg.msg import PositionCommand
from mavros_msgs.msg import PositionTarget


try:
    from torch2trt import TRTModule
except ImportError:
    print("tensorrt not found.")


class YopoNet:
    def __init__(self, config, weight):
        self.config = config
        rospy.init_node('yopo_net', anonymous=False)

        # --- 新增代码：用于文件日志记录 ---
        # self.log_counter = 0
        # self.log_limit = 500
        # self.log_file = open("test4_log.txt", "w")
        # --- 结束新增代码 ---

        # load params
        cfg["train"] = False
        self.height = cfg['image_height']
        self.width = cfg['image_width']
        self.min_dis, self.max_dis = 0.04, 20.0
        self.scale = {'435': 0.001, 'simulation': 1.0}.get(self.config['env'], 1.0)
        # （因为 D435 输出的深度单位是 毫米，要乘以 0.001 变成 米）
        self.goal = np.array(self.config['goal'])
        self.plan_from_reference = self.config['plan_from_reference']
        self.use_trt = self.config['use_tensorrt']
        self.verbose = self.config['verbose']
        self.visualize = self.config['visualize']
        self.Rotation_bc = R.from_euler('ZYX', [0, self.config['pitch_angle_deg'], 0], degrees=True).as_matrix()
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        
        # 存储图像
        self.save_dir = "output_depth/frames"
        os.makedirs(self.save_dir, exist_ok=True)
        self.frame_idx = 1  # 从1开始

        # variables
        self.bridge = CvBridge()
        self.odom = Odometry()
        self.odom_init = False
        self.last_yaw = 0.0
        self.ctrl_dt = 0.02
        self.ctrl_time = None
        self.desire_init = False
        self.arrive = False
        self.desire_pos = None
        self.desire_vel = None
        self.desire_acc = None
        self.optimal_poly_x = None
        self.optimal_poly_y = None
        self.optimal_poly_z = None
        self.lock = Lock()
        self.last_control_msg = None
        self.state_transform = StateTransform()
        self.lattice_primitive = LatticePrimitive.get_instance()
        self.traj_time = self.lattice_primitive.segment_time

        # eval
        self.time_forward = 0.0
        self.time_process = 0.0
        self.time_prepare = 0.0
        self.time_interpolation = 0.0
        self.time_visualize = 0.0
        self.count = 0

        self.num_experts = 8  # set number of experts for MoE model    

        # Load Network
        if self.use_trt:
            self.policy = TRTModule()
            self.policy.load_state_dict(torch.load(weight))
        else:
            state_dict = torch.load(weight, weights_only=True)
            # self.policy = YopoNetwork()
            self.policy = YopoNetworkMoEV2(
                observation_dim=9,
                output_dim=10,
                hidden_state=64,
                num_experts=self.num_experts,
                k_experts=2,
            )
            self.policy.load_state_dict(state_dict)
            self.policy = self.policy.to(self.device)
            self.policy.eval()
        self.warm_up()

        # ros publisher
        self.lattice_traj_pub = rospy.Publisher("/yopo_net/lattice_trajs_visual", PointCloud2, queue_size=1)
        self.best_traj_pub = rospy.Publisher("/yopo_net/best_traj_visual", PointCloud2, queue_size=1)
        self.all_trajs_pub = rospy.Publisher("/yopo_net/trajs_visual", PointCloud2, queue_size=1)
        self.ctrl_pub = rospy.Publisher(self.config["ctrl_topic"], PositionTarget, queue_size=1)
        # ros subscriber
        self.odom_sub = rospy.Subscriber(self.config['odom_topic'], Odometry, self.callback_odometry, queue_size=1)
        self.depth_sub = rospy.Subscriber(self.config['depth_topic'], Image, self.callback_depth, queue_size=1)
        self.goal_sub = rospy.Subscriber("/move_base_simple/goal", PoseStamped, self.callback_set_goal, queue_size=1)
        # ros timer
        rospy.sleep(1.0)  # wait connection...
        self.timer_ctrl = rospy.Timer(rospy.Duration(self.ctrl_dt), self.control_pub)
        print("YOPO Net Node Ready!")
        rospy.spin()

    def callback_set_goal(self, data):
        self.goal = np.asarray([data.pose.position.x, data.pose.position.y, 0.4])
        self.arrive = False
        print(f"New Goal: ({data.pose.position.x:.1f}, {data.pose.position.y:.1f})")

    # the first frame
    def callback_odometry(self, data):
        self.odom = data
        if not self.desire_init:
            self.desire_pos = np.array((self.odom.pose.pose.position.x, self.odom.pose.pose.position.y, self.odom.pose.pose.position.z))
            self.desire_vel = np.array((self.odom.twist.twist.linear.x, self.odom.twist.twist.linear.y, self.odom.twist.twist.linear.z))
            self.desire_acc = np.array((0.0, 0.0, 0.0))
            ypr = R.from_quat([self.odom.pose.pose.orientation.x, self.odom.pose.pose.orientation.y,
                               self.odom.pose.pose.orientation.z, self.odom.pose.pose.orientation.w]).as_euler('ZYX', degrees=False)
            self.last_yaw = ypr[0]
        self.odom_init = True

        pos = np.array((self.odom.pose.pose.position.x, self.odom.pose.pose.position.y, self.odom.pose.pose.position.z))
        if np.linalg.norm(pos - self.goal) < 2 and not self.arrive:
            print("Arrive!")
            self.arrive = True

    def process_odom(self):
        # Rwb -> Rwc -> Rcw
        Rotation_wb = R.from_quat([self.odom.pose.pose.orientation.x, self.odom.pose.pose.orientation.y,
                                   self.odom.pose.pose.orientation.z, self.odom.pose.pose.orientation.w]).as_matrix()
        self.Rotation_wc = np.dot(Rotation_wb, self.Rotation_bc)
        Rotation_cw = self.Rotation_wc.T

        # vel and acc
        vel_w = self.desire_vel if self.plan_from_reference else np.array([self.odom.twist.twist.linear.x, self.odom.twist.twist.linear.y, self.odom.twist.twist.linear.z])
        vel_c = np.dot(Rotation_cw, vel_w)
        acc_w = self.desire_acc
        acc_c = np.dot(Rotation_cw, acc_w)

        # goal_dir
        goal_w = self.goal - self.desire_pos
        goal_c = np.dot(Rotation_cw, goal_w)

        obs = np.concatenate((vel_c, acc_c, goal_c), axis=0).astype(np.float32)
        obs_norm = self.state_transform.normalize_obs(torch.from_numpy(obs[None, :]))
        return obs_norm.to(self.device, non_blocking=True)

    @torch.inference_mode()
    def callback_depth(self, data):
        if not self.odom_init:
            return

        # ===== 1. read depth explicitly by encoding =====
        try:
            depth = self.bridge.imgmsg_to_cv2(data, desired_encoding="passthrough")
        except Exception as e:
            print(f"[ERROR] cv_bridge failed: {e}")
            return

        depth = np.asarray(depth)

        if data.encoding == "16UC1":
            # D435i: uint16 depth, usually in mm
            depth = depth.astype(np.float32) * 0.001   # mm -> m
        elif data.encoding == "32FC1":
            # simulation depth camera: float depth in meters
            depth = depth.astype(np.float32)
        else:
            print(f"[ERROR] Unsupported depth encoding: {data.encoding}")
            return

        time0 = time.time()

        # ===== 2. sanitize invalid values before resize =====
        depth[~np.isfinite(depth)] = np.nan
        depth[(depth <= 0.0)] = np.nan

        # ===== 3. keep aspect ratio first, then resize =====
        src_h, src_w = depth.shape[:2]
        dst_h, dst_w = self.height, self.width
        src_aspect = src_w / src_h
        dst_aspect = dst_w / dst_h

        if abs(src_aspect - dst_aspect) > 1e-6:
            if src_aspect > dst_aspect:
                # source too wide -> crop width
                new_w = int(round(src_h * dst_aspect))
                x0 = (src_w - new_w) // 2
                depth = depth[:, x0:x0 + new_w]
            else:
                # source too tall -> crop height
                new_h = int(round(src_w / dst_aspect))
                y0 = (src_h - new_h) // 2
                depth = depth[y0:y0 + new_h, :]

        if depth.shape[0] != dst_h or depth.shape[1] != dst_w:
            depth = cv2.resize(depth, (dst_w, dst_h), interpolation=cv2.INTER_NEAREST)
        
        # ===== 4. clip in meter domain =====
        invalid_mask = np.isnan(depth) | (depth < self.min_dis)
        depth = np.clip(depth, self.min_dis, self.max_dis)

        # ===== 5. normalize to [0,1] =====
        depth = depth / self.max_dis

        # ===== 6. fill invalid pixels =====
        # keep your original inpaint style for now
        depth_u8 = np.uint8(np.clip(depth, 0, 1) * 255)
        mask_u8 = np.uint8(invalid_mask)
        depth_u8 = cv2.inpaint(depth_u8, mask_u8, 1, cv2.INPAINT_NS)
        depth = depth_u8.astype(np.float32) / 255.0

        depth = depth.reshape(1, 1, dst_h, dst_w)

        # ===== optional: save debug image =====
        if not self.arrive:
            ts = time.strftime("%Y%m%d-%H%M%S")
            img8 = (np.clip(depth[0, 0], 0, 1) * 255).astype(np.uint8)
            cv2.imwrite(os.path.join(self.save_dir, f"{self.frame_idx}_{ts}.png"), img8)
            self.frame_idx += 1

        # ===== 7. inference =====
        time1 = time.time()
        depth_input = torch.from_numpy(depth).to(self.device, non_blocking=True)
        obs_norm = self.process_odom()
        obs_input = self.state_transform.prepare_input(obs_norm).to(self.device, non_blocking=True)

        time2 = time.time()
        endstate_pred, score_pred = self.policy(depth_input, obs_input)
        endstate_pred = endstate_pred.cpu().numpy()
        score_pred = score_pred.cpu().numpy()
        time3 = time.time()

        # ===== 8. post-process =====
        endstate, score = self.process_output(endstate_pred, score_pred, return_all_preds=self.visualize)
        endstate_c = endstate.reshape(-1, 3, 3).transpose(0, 2, 1)
        endstate_w = np.matmul(self.Rotation_wc, endstate_c)

        action_id = np.argmin(score_pred) if self.visualize else 0
        with self.lock:
            start_pos = self.desire_pos if self.plan_from_reference else np.array((
                self.odom.pose.pose.position.x,
                self.odom.pose.pose.position.y,
                self.odom.pose.pose.position.z
            ))
            start_vel = self.desire_vel if self.plan_from_reference else np.array((
                self.odom.twist.twist.linear.x,
                self.odom.twist.twist.linear.y,
                self.odom.twist.twist.linear.z
            ))

            self.optimal_poly_x = Poly5Solver(
                start_pos[0], start_vel[0], self.desire_acc[0],
                endstate_w[action_id, 0, 0] + start_pos[0],
                endstate_w[action_id, 0, 1],
                endstate_w[action_id, 0, 2],
                self.traj_time
            )
            self.optimal_poly_y = Poly5Solver(
                start_pos[1], start_vel[1], self.desire_acc[1],
                endstate_w[action_id, 1, 0] + start_pos[1],
                endstate_w[action_id, 1, 1],
                endstate_w[action_id, 1, 2],
                self.traj_time
            )
            self.optimal_poly_z = Poly5Solver(
                start_pos[2], start_vel[2], self.desire_acc[2],
                endstate_w[action_id, 2, 0] + start_pos[2],
                endstate_w[action_id, 2, 1],
                endstate_w[action_id, 2, 2],
                self.traj_time
            )
            self.ctrl_time = 0.0

        time4 = time.time()
        self.visualize_trajectory(score_pred, endstate_w)
        time5 = time.time()

        if self.verbose:
            self.time_interpolation += (time1 - time0)
            self.time_prepare += (time2 - time1)
            self.time_forward += (time3 - time2)
            self.time_process += (time4 - time3)
            self.time_visualize += (time5 - time4)
            self.count += 1
            print(
                f"Time Consuming:"
                f"depth-interpolation: {1000 * self.time_interpolation / self.count:.2f}ms; "
                f"data-prepare: {1000 * self.time_prepare / self.count:.2f}ms; "
                f"network-inference: {1000 * self.time_forward / self.count:.2f}ms; "
                f"post-process: {1000 * self.time_process / self.count:.2f}ms; "
                f"visualize-trajectory: {1000 * self.time_visualize / self.count:.2f}ms"
            )

    # @torch.inference_mode()
    # def callback_depth(self, data):
    #     if not self.odom_init: return

    #     # 1. Depth Image Process
    #     try:
    #         depth = self.bridge.imgmsg_to_cv2(data, "32FC1")
    #         # 优先使用 cv_bridge 将 ROS 图像转换为 OpenCV 浮点深度图（米），单通道 float32
    #     except Exception as e1:
    #         try:
    #             assert data.encoding == "32FC1", f"Expected encoding '32FC1', got {data.encoding}"
    #             # 兜底：若 cv_bridge 失败，强制检查消息编码是否为 32FC1
    #             depth = np.frombuffer(data.data, dtype=np.float32).reshape(data.height, data.width)
    #             # 直接从二进制缓冲读取为 float32，并按 (H,W) 重塑
    #         except  Exception as e2:
    #             print(f"\033[91mBoth cv_bridge and numpy fallback failed:\ncv_bridge error: {e1}\nnumpy error: {e2}\033[0m")
    #             print("Possible solutions may be found at https://github.com/TJU-Aerial-Robotics/YOPO/issues/2")
    #             return

    #     time0 = time.time()
    #     if depth.shape[0] != self.height or depth.shape[1] != self.width:
    #         depth = cv2.resize(depth, (self.width, self.height), interpolation=cv2.INTER_NEAREST)
    #         # 尺寸不匹配则重采样到网络期望分辨率；对深度图用最近邻插值，避免无意义的平均/平滑
    #     depth = np.minimum(depth * self.scale, self.max_dis) / self.max_dis
    #     # 将深度进行线性缩放并归一化到 [0,1]：
    #     # 1) 先按 self.scale 缩放（单位/标定变化）
    #     # 2) 上截断到 max_dis（远处当作最大深度）
    #     # 3) 再除以 max_dis，得到 0~1 的相对深度

    #     # interpolated the nan value (experiment shows that treating nan directly as 0 produces similar results)
    #     nan_mask = np.isnan(depth) | (depth < self.min_dis / self.max_dis)
    #     # 构建无效掩码：包括 NaN 和小于最小有效距离(min_dis) 的像素（已是归一化域）
    #     interpolated_image = cv2.inpaint(np.uint8(depth * 255), np.uint8(nan_mask), 1, cv2.INPAINT_NS)
    #     # 对无效像素做图像修补（Navier-Stokes 法），但 inpaint 仅支持 8-bit；
    #     # 因此将归一化深度乘 255 转为 uint8，掩码也转为 0/1 的 8-bit
    #     interpolated_image = interpolated_image.astype(np.float32) / 255.0
    #     # 修补结果再还原到 0~1 的 float32 表示
    #     depth = interpolated_image.reshape([1, 1, self.height, self.width])
    #     # 增加批次和通道维度，形成 NCHW（N=1, C=1）供网络前向使用

    #     # cv2.imshow("1", depth[0][0])
    #     # cv2.waitKey(1)
        
    #     # 测试收集depth image
    #     if not self.arrive:
    #         ts = time.strftime("%Y%m%d-%H%M%S")
    #         img8 = (np.clip(depth[0,0], 0, 1) * 255).astype(np.uint8)
    #         cv2.imwrite(os.path.join(self.save_dir, f"{self.frame_idx}_{ts}.png"), img8)
    #         self.frame_idx += 1

        
    #     # 2. YOPO Network Inference
    #     # input prepare
    #     time1 = time.time()
    #     depth_input = torch.from_numpy(depth).to(self.device, non_blocking=True)  # (non_blocking: copying speed 3x)
    #     obs_norm = self.process_odom()
    #     obs_input = self.state_transform.prepare_input(obs_norm)
    #     obs_input = obs_input.to(self.device, non_blocking=True)
    #     # torch.cuda.synchronize()

    #     time2 = time.time()
    #     # Forward (TensorRT: inference speed increased by 5x)
    #     endstate_pred, score_pred = self.policy(depth_input, obs_input)
    #     endstate_pred, score_pred = endstate_pred.cpu().numpy(), score_pred.cpu().numpy()
    #     time3 = time.time()

    #     # 3. Post-Processing
    #     # Replacing PyTorch operation on CUDA with NumPy operation on CPU (speed increased by 10x)
    #     endstate, score = self.process_output(endstate_pred, score_pred, return_all_preds=self.visualize)
    #     # Vectorization: transform the prediction(P V A in body frame) to the world frame with the attitude (without the position)
    #     endstate_c = endstate.reshape(-1, 3, 3).transpose(0, 2, 1)  # [N, 9] -> [N, 3, 3] -> [px vx ax, py vy ay, pz vz az]
    #     endstate_w = np.matmul(self.Rotation_wc, endstate_c)

    #     action_id = np.argmin(score_pred) if self.visualize else 0
    #     with self.lock:  # Python3.8: threads are scheduled using time slices, add the lock to ensure safety
    #         start_pos = self.desire_pos if self.plan_from_reference else np.array((self.odom.pose.pose.position.x, self.odom.pose.pose.position.y, self.odom.pose.pose.position.z))
    #         start_vel = self.desire_vel if self.plan_from_reference else np.array((self.odom.twist.twist.linear.x, self.odom.twist.twist.linear.y, self.odom.twist.twist.linear.z))
    #         self.optimal_poly_x = Poly5Solver(start_pos[0], start_vel[0], self.desire_acc[0], endstate_w[action_id, 0, 0] + start_pos[0],
    #                                           endstate_w[action_id, 0, 1], endstate_w[action_id, 0, 2], self.traj_time)
    #         self.optimal_poly_y = Poly5Solver(start_pos[1], start_vel[1], self.desire_acc[1], endstate_w[action_id, 1, 0] + start_pos[1],
    #                                           endstate_w[action_id, 1, 1], endstate_w[action_id, 1, 2], self.traj_time)
    #         self.optimal_poly_z = Poly5Solver(start_pos[2], start_vel[2], self.desire_acc[2], endstate_w[action_id, 2, 0] + start_pos[2],
    #                                           endstate_w[action_id, 2, 1], endstate_w[action_id, 2, 2], self.traj_time)
    #         self.ctrl_time = 0.0
    #     time4 = time.time()
    #     self.visualize_trajectory(score_pred, endstate_w)
    #     time5 = time.time()

    #     if self.verbose:
    #         self.time_interpolation = self.time_interpolation + (time1 - time0)
    #         self.time_prepare = self.time_prepare + (time2 - time1)
    #         self.time_forward = self.time_forward + (time3 - time2)
    #         self.time_process = self.time_process + (time4 - time3)
    #         self.time_visualize = self.time_visualize + (time5 - time4)
    #         self.count = self.count + 1
    #         print(f"Time Consuming:"
    #               f"depth-interpolation: {1000 * self.time_interpolation / self.count:.2f}ms;"
    #               f"data-prepare: {1000 * self.time_prepare / self.count:.2f}ms; "
    #               f"network-inference: {1000 * self.time_forward / self.count:.2f}ms; "
    #               f"post-process: {1000 * self.time_process / self.count:.2f}ms;"
    #               f"visualize-trajectory: {1000 * self.time_visualize / self.count:.2f}ms")

    # def control_pub(self, _timer):
    #     # 临时屏蔽 ctrl_time 判定，直接发一个悬停 setpoint 看 PX4 是否响应
    #     control_msg = PositionTarget()
    #     control_msg.header.stamp = rospy.Time.now()
    #     control_msg.coordinate_frame = PositionTarget.FRAME_LOCAL_NED
    #     control_msg.type_mask = (
    #         PositionTarget.IGNORE_VX  |
    #         PositionTarget.IGNORE_VY  |
    #         PositionTarget.IGNORE_VZ  |
    #         PositionTarget.IGNORE_AFX |
    #         PositionTarget.IGNORE_AFY |
    #         PositionTarget.IGNORE_AFZ |
    #         PositionTarget.IGNORE_YAW_RATE
    #     )

    #     control_msg.position.x = 0.0
    #     control_msg.position.y = 0.0
    #     control_msg.position.z = 2.5
    #     control_msg.yaw = 0.0

    #     self.ctrl_pub.publish(control_msg)

    def control_pub(self, _timer):
        if self.ctrl_time is None or self.ctrl_time > self.traj_time:
            return
        if self.arrive and self.last_control_msg is not None:
            self.desire_init = False   # ready for next rollout
            self.ctrl_pub.publish(self.last_control_msg)
            return
        
        with self.lock:  # Python3.8: threads are scheduled using time slices, add the lock to ensure safety and publish frequency
            self.ctrl_time += self.ctrl_dt
            control_msg = PositionTarget()
            control_msg.header.stamp = rospy.Time.now()
            control_msg.coordinate_frame = control_msg.FRAME_LOCAL_NED
            control_msg.type_mask = 0
            control_msg.position.x = self.optimal_poly_x.get_position(self.ctrl_time)
            control_msg.position.y = self.optimal_poly_y.get_position(self.ctrl_time)
            control_msg.position.z = self.optimal_poly_z.get_position(self.ctrl_time)
            control_msg.velocity.x = self.optimal_poly_x.get_velocity(self.ctrl_time)
            control_msg.velocity.y = self.optimal_poly_y.get_velocity(self.ctrl_time)
            control_msg.velocity.z = 0
            control_msg.acceleration_or_force.x = self.optimal_poly_x.get_acceleration(self.ctrl_time)
            control_msg.acceleration_or_force.y = self.optimal_poly_y.get_acceleration(self.ctrl_time)
            control_msg.acceleration_or_force.z = 0
            self.desire_pos = np.array([control_msg.position.x, control_msg.position.y, control_msg.position.z])
            self.desire_vel = np.array([control_msg.velocity.x, control_msg.velocity.y, control_msg.velocity.z])
            self.desire_acc = np.array([control_msg.acceleration_or_force.x, control_msg.acceleration_or_force.y, control_msg.acceleration_or_force.z])
            goal_dir = self.goal - self.desire_pos
            yaw, yaw_dot = calculate_yaw(self.desire_vel, goal_dir, self.last_yaw, self.ctrl_dt)
            self.last_yaw = yaw
            control_msg.yaw = yaw
            control_msg.yaw_rate = yaw_dot
            self.desire_init = True
            self.last_control_msg = control_msg
            print(control_msg)
            self.ctrl_pub.publish(control_msg)
            
        # with self.lock:
        #     self.ctrl_time += 10 * self.ctrl_dt 
        #     control_msg = PositionCommand()
        #     control_msg.header.stamp = rospy.Time.now()
        #     control_msg.trajectory_flag = control_msg.TRAJECTORY_STATUS_READY
        #     control_msg.position.x = self.optimal_poly_x.get_position(self.ctrl_time)
        #     control_msg.position.y = self.optimal_poly_y.get_position(self.ctrl_time)
        #     control_msg.position.z = self.optimal_poly_z.get_position(self.ctrl_time)
        #     control_msg.velocity.x = self.optimal_poly_x.get_velocity(self.ctrl_time)
        #     control_msg.velocity.y = self.optimal_poly_y.get_velocity(self.ctrl_time)
        #     control_msg.velocity.z = self.optimal_poly_z.get_velocity(self.ctrl_time)
        #     control_msg.acceleration.x = self.optimal_poly_x.get_acceleration(self.ctrl_time)
        #     control_msg.acceleration.y = self.optimal_poly_y.get_acceleration(self.ctrl_time)
        #     control_msg.acceleration.z = self.optimal_poly_z.get_acceleration(self.ctrl_time)
        #     self.desire_pos = np.array([control_msg.position.x, control_msg.position.y, control_msg.position.z])
        #     self.desire_vel = np.array([control_msg.velocity.x, control_msg.velocity.y, control_msg.velocity.z])
        #     self.desire_acc = np.array([control_msg.acceleration.x, control_msg.acceleration.y, control_msg.acceleration.z])
        #     goal_dir = self.goal - self.desire_pos
        #     yaw, yaw_dot = calculate_yaw(self.desire_vel, goal_dir, self.last_yaw, self.ctrl_dt)
        #     self.last_yaw = yaw
        #     control_msg.yaw = yaw
        #     control_msg.yaw_dot = yaw_dot
        #     self.desire_init = True
        #     self.last_control_msg = control_msg
        #     # rospy.loginfo("-------- CCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCC -----------------")
        #     # rospy.loginfo(str(control_msg)) # 同样，打印转换后的完整消息内容
        #     self.ctrl_pub.publish(control_msg)

            # # --- 新增代码：记录发布的控制指令 ---
            # pub_log_msg = (f"PUBLISH - pos_cmd to /yopo/pos_cmd with position "
            #                f"x:{control_msg.position.x:.3f}, "
            #                f"y:{control_msg.position.y:.3f}, "
            #                f"z:{control_msg.position.z:.3f}")
            # self.log_to_file(pub_log_msg)
            # # --- 结束新增代码 ---

    # # --- 新增代码：日志记录函数 ---
    # def log_to_file(self, message):
    #     """通用日志记录函数"""
    #     if self.log_counter < self.log_limit:
    #         # 在每条日志前加上时间戳和计数
    #         log_entry = f"[Msg #{self.log_counter + 1} at {rospy.Time.now().to_sec():.4f}] {message}\n"
    #         self.log_file.write(log_entry)
    #         self.log_counter += 1
    #         if self.log_counter == self.log_limit:
    #             rospy.loginfo("Reached 500 messages, closing test3_log.txt.")
    #             self.log_file.close()
    # # --- 结束新增代码 ---

    def process_output(self, endstate_pred, score_pred, return_all_preds=False):
        endstate_pred = endstate_pred.reshape(9, self.lattice_primitive.traj_num).T
        score_pred = score_pred.reshape(self.lattice_primitive.traj_num)

        if not return_all_preds:
            action_id = np.argmin(score_pred)
            lattice_id = self.lattice_primitive.traj_num - 1 - action_id
            endstate = self.state_transform.pred_to_endstate_cpu(endstate_pred[action_id, :][np.newaxis, :], lattice_id)
            score = score_pred[action_id]
        else:
            score = score_pred
            endstate = self.state_transform.pred_to_endstate_cpu(endstate_pred, torch.arange(self.lattice_primitive.traj_num-1, -1, -1))

        return endstate, score

    def visualize_trajectory(self, pred_score, pred_endstate):
        dt = self.traj_time / 20.0
        start_pos = self.desire_pos if self.plan_from_reference else np.array((self.odom.pose.pose.position.x, self.odom.pose.pose.position.y, self.odom.pose.pose.position.z))
        start_vel = self.desire_vel if self.plan_from_reference else np.array((self.odom.twist.twist.linear.x, self.odom.twist.twist.linear.y, self.odom.twist.twist.linear.z))
        # best predicted trajectory
        if self.best_traj_pub.get_num_connections() > 0:
            t_values = np.arange(0, self.traj_time, dt)
            points_array = np.stack((
                self.optimal_poly_x.get_position(t_values),
                self.optimal_poly_y.get_position(t_values),
                self.optimal_poly_z.get_position(t_values)
            ), axis=-1)
            header = std_msgs.msg.Header()
            header.stamp = rospy.Time.now()
            header.frame_id = 'map'
            point_cloud_msg = point_cloud2.create_cloud_xyz32(header, points_array)
            self.best_traj_pub.publish(point_cloud_msg)
        # lattice primitive
        if self.visualize and self.lattice_traj_pub.get_num_connections() > 0:
            lattice_endstate = self.lattice_primitive.lattice_pos_node.cpu().numpy()
            lattice_endstate = np.dot(lattice_endstate, self.Rotation_wc.T)
            zero_state = np.zeros_like(lattice_endstate)
            lattice_poly_x = Polys5Solver(start_pos[0], start_vel[0], self.desire_acc[0],
                                          lattice_endstate[:, 0] + start_pos[0], zero_state[:, 0], zero_state[:, 0], self.traj_time)
            lattice_poly_y = Polys5Solver(start_pos[1], start_vel[1], self.desire_acc[1],
                                          lattice_endstate[:, 1] + start_pos[1], zero_state[:, 1], zero_state[:, 1], self.traj_time)
            lattice_poly_z = Polys5Solver(start_pos[2], start_vel[2], self.desire_acc[2],
                                          lattice_endstate[:, 2] + start_pos[2], zero_state[:, 2], zero_state[:, 2], self.traj_time)
            t_values = np.arange(0, self.traj_time, dt)
            points_array = np.stack((
                lattice_poly_x.get_position(t_values),
                lattice_poly_y.get_position(t_values),
                lattice_poly_z.get_position(t_values)
            ), axis=-1)
            header = std_msgs.msg.Header()
            header.stamp = rospy.Time.now()
            header.frame_id = 'map'
            point_cloud_msg = point_cloud2.create_cloud_xyz32(header, points_array)
            self.lattice_traj_pub.publish(point_cloud_msg)
        # all predicted trajectories
        if self.visualize and self.all_trajs_pub.get_num_connections() > 0:
            all_poly_x = Polys5Solver(start_pos[0], start_vel[0], self.desire_acc[0],
                                      pred_endstate[:, 0, 0] + start_pos[0], pred_endstate[:, 0, 1], pred_endstate[:, 0, 2], self.traj_time)
            all_poly_y = Polys5Solver(start_pos[1], start_vel[1], self.desire_acc[1],
                                      pred_endstate[:, 1, 0] + start_pos[1], pred_endstate[:, 1, 1], pred_endstate[:, 1, 2], self.traj_time)
            all_poly_z = Polys5Solver(start_pos[2], start_vel[2], self.desire_acc[2],
                                      pred_endstate[:, 2, 0] + start_pos[2], pred_endstate[:, 2, 1], pred_endstate[:, 2, 2], self.traj_time)
            t_values = np.arange(0, self.traj_time, dt)
            points_array = np.stack((
                all_poly_x.get_position(t_values),
                all_poly_y.get_position(t_values),
                all_poly_z.get_position(t_values)
            ), axis=-1)
            scores = np.repeat(pred_score, t_values.size)
            points_array = np.column_stack((points_array, scores))
            header = std_msgs.msg.Header()
            header.stamp = rospy.Time.now()
            header.frame_id = 'map'
            fields = [PointField('x', 0, PointField.FLOAT32, 1), PointField('y', 4, PointField.FLOAT32, 1),
                      PointField('z', 8, PointField.FLOAT32, 1), PointField('intensity', 12, PointField.FLOAT32, 1)]
            point_cloud_msg = point_cloud2.create_cloud(header, fields, points_array)
            self.all_trajs_pub.publish(point_cloud_msg)

    def warm_up(self):
        depth = torch.zeros((1, 1, self.height, self.width), dtype=torch.float32, device=self.device)
        obs = torch.zeros((1, 9), dtype=torch.float32, device=self.device)
        obs = self.state_transform.prepare_input(obs)
        endstate_pred, score_pred = self.policy(depth, obs)
        _ = self.state_transform.pred_to_endstate(endstate_pred)


def parser():
    parser = argparse.ArgumentParser()
    parser.add_argument("--use_tensorrt", type=int, default=0, help="use tensorrt or not")
    parser.add_argument("--trial", type=int, default=27, help="trial number")
    parser.add_argument("--epoch", type=int, default=150, help="epoch number")
    return parser


if __name__ == "__main__":
    args = parser().parse_args()
    base_dir = os.path.dirname(os.path.abspath(__file__))
    weight = "yopo_trt.pth" if args.use_tensorrt else base_dir + "/saved/YopoDROMoE_{}/epoch{}.pth".format(args.trial, args.epoch)
    print("load weight from:", weight)

    settings = {'use_tensorrt': args.use_tensorrt,
                'goal': [16, 0, 0.4],      # 目标点位置
                'env': 'simulation',     # 深度图来源 ('435' or 'simulation', 和深度单位有关)
                'pitch_angle_deg': -0,   # 相机俯仰角(仰为负)
                'odom_topic': '/mavros/local_position/odom',                   # 里程计话题
                'depth_topic': '/camera/depth/image_raw',               # 深度图话题
                'ctrl_topic': '/mavros/setpoint_raw/local',        # 控制器话题
                'plan_from_reference': False,   # 从参考状态规划？位置控制器: True, 神经网络直接控制: False
                'verbose': False,               # 打印耗时？
                'visualize': True               # 可视化所有轨迹？(实飞改为False节省计算)
                }
    YopoNet(settings, weight)
