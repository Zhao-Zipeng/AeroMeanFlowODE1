"""ROS2 execution node for the original AERO MoE teacher policy.

This is a ROS2 port of ``test_yopo_ros_moe_gate.py``.  It intentionally keeps
the original AERO policy, primitive/state transforms, and checkpoint format so
that its safe rollouts can be used as teacher episodes for A2A data collection.
"""

import rclpy
from rclpy.node import Node
import std_msgs.msg
from nav_msgs.msg import Odometry
from geometry_msgs.msg import PoseStamped
from cv_bridge import CvBridge
from threading import Lock
from sensor_msgs.msg import PointCloud2, PointField, Image
import sensor_msgs_py.point_cloud2 as point_cloud2

import cv2
import json
import os
import time
import torch
import numpy as np
import argparse
from scipy.spatial.transform import Rotation as R

from config.config import cfg
from quadrotor_msgs.msg import PositionCommand
from policy.yopo_network import YopoNetwork
from policy.yopo_network_moe import YopoNetworkMoEV2, YopoNetworkMoE
from policy.poly_solver import *
from policy.state_transform import *
from policy.flow_checkpoint import load_aero_checkpoint
from policy.flow_online_planner import (FrozenFlowOnlinePlanner,
                                        load_deployment_heads)
from policy.generate_then_select import POLICY_A, POLICY_B, POLICY_C

try:
    from torch2trt import TRTModule
except ImportError:
    print("tensorrt not found.")

# ===== Grad-CAM 工具 =====
class GradCAMForYopo:
    def __init__(self, model, target_layer):
        """
        model: YopoNetworkMoEV2 实例
        target_layer: 比如 model.fusion_moe.output_proj
        """
        self.model = model
        self.model.eval()
        self.target_layer = target_layer

        self.activations = None  # A^k
        self.gradients = None    # d y / d A^k

        def fwd_hook(module, inp, out):
            # out: [B, C, H, W]
            self.activations = out

        def bwd_hook(module, grad_in, grad_out):
            # grad_out[0]: [B, C, H, W]
            self.gradients = grad_out[0]

        self.target_layer.register_forward_hook(fwd_hook)
        self.target_layer.register_backward_hook(bwd_hook)

    def generate(self, depth, obs, mode="mean"):
        """
        depth: [1, 1, H, W] torch.float32, device 与 model 一致
        obs:   [1, obs_dim] 或 [1, obs_dim, H, W]，与 model.forward 一致
        mode:  "mean" 或 "max" – score 聚合方式
        """
        # 允许梯度
        self.model.zero_grad(set_to_none=True)

        endstate, score = self.model(depth, obs)  # score: [1, Hs, Ws]

        if mode == "mean":
            y = score.mean()
        elif mode == "max":
            y = score.max()
        else:
            raise ValueError("mode must be 'mean' or 'max'")

        y.backward()

        grads = self.gradients[0]      # [C, Hc, Wc]
        acts  = self.activations[0]    # [C, Hc, Wc]

        weights = grads.mean(dim=(1, 2))          # [C]
        cam = (weights[:, None, None] * acts).sum(dim=0)  # [Hc, Wc]
        cam = torch.relu(cam)

        cam -= cam.min()
        if cam.max() > 0:
            cam /= cam.max()

        return cam.detach().cpu().numpy()


def depth_to_three_channel(depth_np, vmin=None, vmax=None):
    """
    depth_np: [H, W] float
    返回: BGR 三通道 uint8，便于叠加热力图
    """
    if vmin is None:
        vmin = np.nanmin(depth_np)
    if vmax is None:
        vmax = np.nanmax(depth_np)
    depth_norm = (depth_np - vmin) / (vmax - vmin + 1e-8)
    depth_norm = np.clip(depth_norm, 0, 1)
    depth_u8 = (depth_norm * 255).astype(np.uint8)
    depth_color = cv2.applyColorMap(depth_u8, cv2.COLORMAP_BONE)  # 灰白底色
    return depth_color  # BGR


def overlay_cam_on_depth(depth_bgr, cam, alpha=0.5):
    """
    depth_bgr: [H, W, 3] uint8
    cam:       [h, w] np.float32 in [0,1]
    """
    H, W, _ = depth_bgr.shape
    cam_resized = cv2.resize(cam, (W, H))
    heat = (cam_resized * 255).astype(np.uint8)
    heat = cv2.applyColorMap(heat, cv2.COLORMAP_JET)

    overlay = cv2.addWeighted(depth_bgr, 1 - alpha, heat, alpha, 0)
    return overlay
# ===== Grad-CAM 工具结束 =====


class YopoNet(Node):
    def __init__(self, config, weight):
        super().__init__('yopo_net')
        self.config = config
        # load params
        cfg["train"] = False
        self.height = cfg['image_height']
        self.width = cfg['image_width']
        self.min_dis, self.max_dis = 0.04, 20.0
        self.scale = {'435': 0.001, 'simulation': 1.0}.get(self.config['env'], 1.0)
        self.goal = np.array(self.config['goal'])
        self.plan_from_reference = self.config['plan_from_reference']
        self.use_trt = self.config['use_tensorrt']
        self.verbose = self.config['verbose']
        self.visualize = self.config['visualize']
        self.Rotation_bc = R.from_euler('ZYX', [0, self.config['pitch_angle_deg'], 0], degrees=True).as_matrix()
        self.device = "cuda" if torch.cuda.is_available() else "cpu"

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
        # 独立于 verbose 的评测计数；普通日志关闭时仍记录 Planner inference。
        self.inference_frames = 0
        self.inference_ms_sum = 0.0
        self.inference_ms_max = 0.0

        # 专家数量决定 MoE 结构，要与权重匹配；并不是每个 primitive 的高斯噪声数量。
        self.num_experts = self.config["num_experts"]
        self.planner_mode = self.config.get("planner_mode", "baseline")
        if self.planner_mode not in ("baseline", "flow"):
            raise ValueError("planner_mode must be baseline or flow")
        self.flow_planner = None
        self.flow_provenance = None
        self.flow_frame_count = 0
        self.flow_fallback_count = 0
        self.flow_selected_oor_count = 0
        # ===== MoE gate statistics =====
        self.scene = self.config.get("scene", "unknown")
        self.subscene = self.config.get("subscene", "default")
        self.run_id = self.config.get("run_id", "run1")

        # 原 AERO 当前还会收集路由器 gate 统计；其开销包含在相应的推理调用中。
        self.collect_gates = (not self.use_trt) and self.planner_mode == "baseline"
        self.gate_save_root = self.config.get("gate_save_dir", "./gate_stats")

        # 每个大类环境单独建文件夹
        self.gate_save_dir = os.path.join(self.gate_save_root, self.scene)
        os.makedirs(self.gate_save_dir, exist_ok=True)

        self.gate_top1_counts = np.zeros(self.num_experts, dtype=np.int64)

        # 新增：top-2 统计，因为你的模型 k_experts=2
        self.gate_top2_counts = np.zeros(self.num_experts, dtype=np.int64)

        self.gate_weight_sum = np.zeros(self.num_experts, dtype=np.float64)
        self.gate_sample_count = 0
        self.gate_frame_count = 0

        # Load Network
        if self.planner_mode == "flow":
            if self.use_trt:
                raise ValueError("Flow planner does not support the legacy TensorRT path")
            self.policy = load_aero_checkpoint(
                weight, torch.device(self.device), use_flow_matching=True)
            self.flow_provenance = load_deployment_heads(
                self.policy, self.config["flow_checkpoint"],
                self.config["cost_checkpoint"])
            self.flow_planner = FrozenFlowOnlinePlanner(
                self.policy, self.config["selection_policy"],
                self.config["planner_seed"])
        elif self.use_trt:
            self.policy = TRTModule()
            self.policy.load_state_dict(torch.load(weight))
        else:
            state_dict = torch.load(weight, weights_only=True)
            # self.policy = YopoNetwork()
            # self.policy = YopoNetworkMoE(
            #         observation_dim=9,
            #         output_dim=10,
            #         hidden_state=64,
            #         num_experts=self.num_experts,      # 从4个专家开始
            #         k_experts=2,        # Top-2激活
            #         use_moe=True,
            #     )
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


            # if not self.use_trt:
            #     # Grad-CAM 只在非 TensorRT 模式启用
            #     self.gradcam = GradCAMForYopo(
            #         self.policy,
            #         self.policy.fusion_moe.output_proj  # target layer
            #     )
            #     self.gradcam_counter = 0
            #     self.gradcam_every_n = 1  # 每 10 帧做一次 Grad-CAM，可按需要改
            #     self.gradcam_pub = rospy.Publisher("/yopo_net/gradcam_depth", Image, queue_size=1)
            # else:
            #     self.gradcam = None


        self.warm_up()

        # ROS2 publishers/subscribers match the current Controller and
        # sensor_simulator topics. RViz publishes goals on /goal_pose.
        self.lattice_traj_pub = self.create_publisher(PointCloud2, "/yopo_net/lattice_trajs_visual", 1)
        self.best_traj_pub = self.create_publisher(PointCloud2, "/yopo_net/best_traj_visual", 1)
        self.all_trajs_pub = self.create_publisher(PointCloud2, "/yopo_net/trajs_visual", 1)
        self.ctrl_pub = self.create_publisher(PositionCommand, self.config["ctrl_topic"], 1)
        self.odom_sub = self.create_subscription(Odometry, self.config['odom_topic'], self.callback_odometry, 1)
        self.depth_sub = self.create_subscription(Image, self.config['depth_topic'], self.callback_depth, 1)
        self.goal_sub = self.create_subscription(PoseStamped, self.config['goal_topic'], self.callback_set_goal, 1)
        self.timer_ctrl = self.create_timer(self.ctrl_dt, self.control_pub)
        self.get_logger().info(
            f"AERO planner node ready: mode={self.planner_mode}, "
            f"selection={self.config.get('selection_policy', 'baseline')}")

    def update_gate_statistics(self, gates):
        """
        gates: MoE router output.
        支持常见形状:
        [B, E, H, W], [B, H, W, E], [B, N, E], [B, E]
        其中 E = num_experts.
        """
        if gates is None:
            return

        if isinstance(gates, (tuple, list)):
            gates = gates[0]

        if isinstance(gates, dict):
            # 根据你的 YopoMoEFusionBlock 返回内容调整 key
            for key in ["gates", "gate", "weights", "routing_weights", "router_weights"]:
                if key in gates:
                    gates = gates[key]
                    break
            else:
                print("[GateStats] Cannot find gate weights in dict:", gates.keys())
                return

        gates = gates.detach()

        E = self.num_experts

        # 统一整理成 [num_samples, num_experts]
        if gates.ndim == 4:
            # [B, E, H, W]
            if gates.shape[1] == E:
                gates_flat = gates.permute(0, 2, 3, 1).reshape(-1, E)
            # [B, H, W, E]
            elif gates.shape[-1] == E:
                gates_flat = gates.reshape(-1, E)
            else:
                print("[GateStats] Unsupported 4D gates shape:", tuple(gates.shape))
                return

        elif gates.ndim == 3:
            # [B, N, E]
            if gates.shape[-1] == E:
                gates_flat = gates.reshape(-1, E)
            # [B, E, N]
            elif gates.shape[1] == E:
                gates_flat = gates.permute(0, 2, 1).reshape(-1, E)
            else:
                print("[GateStats] Unsupported 3D gates shape:", tuple(gates.shape))
                return

        elif gates.ndim == 2:
            # [B, E] or [N, E]
            if gates.shape[-1] == E:
                gates_flat = gates.reshape(-1, E)
            else:
                print("[GateStats] Unsupported 2D gates shape:", tuple(gates.shape))
                return

        elif gates.ndim == 1:
            if gates.numel() == E:
                gates_flat = gates.reshape(1, E)
            else:
                print("[GateStats] Unsupported 1D gates shape:", tuple(gates.shape))
                return
        else:
            print("[GateStats] Unsupported gates ndim:", gates.ndim)
            return

        # top-1 expert frequency
        top1 = torch.argmax(gates_flat, dim=-1).detach().cpu().numpy()
        top1_counts = np.bincount(top1, minlength=E)
        self.gate_top1_counts += top1_counts

        # top-2 expert activation frequency
        # 因为你的 MoE 设置是 k_experts=2，所以这个比只看 top-1 更合理
        topk = min(2, E)
        top2 = torch.topk(gates_flat, k=topk, dim=-1).indices.detach().cpu().numpy()
        top2 = top2.reshape(-1)
        top2_counts = np.bincount(top2, minlength=E)
        self.gate_top2_counts += top2_counts

        # mean gate weight
        self.gate_weight_sum += gates_flat.sum(dim=0).detach().cpu().numpy()

        self.gate_sample_count += gates_flat.shape[0]
        self.gate_frame_count += 1


        # # top-1 expert
        # top1 = torch.argmax(gates_flat, dim=-1).detach().cpu().numpy()
        # counts = np.bincount(top1, minlength=E)

        # self.gate_top1_counts += counts
        # self.gate_weight_sum += gates_flat.sum(dim=0).detach().cpu().numpy()
        # self.gate_sample_count += gates_flat.shape[0]
        # self.gate_frame_count += 1

    def save_gate_statistics(self):
        if self.gate_sample_count == 0:
            print("[GateStats] No gate statistics collected.")
            return

        top1_freq = self.gate_top1_counts / max(self.gate_top1_counts.sum(), 1)

        # top2_activation 表示：某 expert 被纳入 top-2 的比例
        # 注意它每一行加起来约等于 2，而不是 1
        top2_activation = self.gate_top2_counts / max(self.gate_sample_count, 1)

        mean_weight = self.gate_weight_sum / max(self.gate_sample_count, 1)

        save_name = f"gate_stats_{self.scene}_{self.subscene}_{self.run_id}.npz"
        save_path = os.path.join(self.gate_save_dir, save_name)

        np.savez(
            save_path,
            scene=self.scene,
            subscene=self.subscene,
            run_id=self.run_id,
            top1_counts=self.gate_top1_counts,
            top1_freq=top1_freq,
            top2_counts=self.gate_top2_counts,
            top2_activation=top2_activation,
            mean_weight=mean_weight,
            frame_count=self.gate_frame_count,
            sample_count=self.gate_sample_count,
        )

        print(f"[GateStats] Saved gate statistics to: {save_path}")
        print(f"[GateStats] scene={self.scene}, subscene={self.subscene}, run_id={self.run_id}")
        print(f"[GateStats] top1_freq       = {top1_freq}")
        print(f"[GateStats] top2_activation = {top2_activation}")
        print(f"[GateStats] mean_weight     = {mean_weight}")

    # 退出时写 planner_stats.json，由 benchmark 读入 trials.csv；旧结果未记录则无法从 TL/T_run 反推。
    def save_planner_statistics(self):
        path = self.config.get("planner_stats")
        if not path:
            return
        if self.planner_mode == "baseline":
            output = {
                "planner_mode": self.planner_mode,
                "frames": self.inference_frames,
                "inference_ms_mean": self.inference_ms_sum / self.inference_frames if self.inference_frames else None,
                "inference_ms_max": self.inference_ms_max if self.inference_frames else None,
                "inference_scope": "input preparation through CPU decoded/selected terminal; excludes depth preprocessing and Poly5",
            }
        else:
            output = {
                "planner_mode": self.planner_mode,
                "selection_policy": self.config["selection_policy"],
                "planner_seed": self.config["planner_seed"],
                "frames": self.flow_frame_count,
                "fallback_frames": self.flow_fallback_count,
                "fallback_ratio": self.flow_fallback_count / max(self.flow_frame_count, 1),
                "selected_raw_oor_frames": self.flow_selected_oor_count,
                "selected_raw_oor_ratio": self.flow_selected_oor_count / max(self.flow_frame_count, 1),
                "provenance": self.flow_provenance,
            }
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        with open(path, "w", encoding="utf-8") as stream:
            json.dump(output, stream, indent=2)

    @torch.no_grad()
    def infer_body_endstates(self, depth_input, obs_input):
        """Return deployable body-frame endstates and matching display scores."""
        if self.planner_mode == "flow":
            result = self.flow_planner.plan(depth_input, obs_input)
            self.flow_frame_count += depth_input.shape[0]
            self.flow_fallback_count += int(result["uses_aero_fallback"].sum().item())
            selected_oor = torch.zeros_like(result["uses_flow"])
            uses_flow = result["uses_flow"]
            if uses_flow.any():
                flat_oor = result["raw_candidate_any_oor"].flatten(1)
                index = result["flow_index"].clamp_min(0)
                selected_oor = flat_oor.gather(1, index[:, None]).squeeze(1) & uses_flow
            self.flow_selected_oor_count += int(selected_oor.sum().item())
            return (result["selected_endstate"].cpu().numpy(),
                    result["selected_score"].cpu().numpy())

        # 这一分支取得额外 gates 用于分析专家使用情况，轨迹输出仍由原 AERO policy 产生。
        if self.collect_gates:
            endstate_pred, score_pred, gates = self.policy(
                depth_input, obs_input, return_gates=True)
            self.update_gate_statistics(gates)
        else:
            endstate_pred, score_pred = self.policy(depth_input, obs_input)
        # 把 GPU 输出转为 CPU NumPy 时会等待相关 CUDA 计算完成，随后再做 CPU 解码/候选选择。
        endstate_pred = endstate_pred.cpu().numpy()
        score_pred = score_pred.cpu().numpy()
        return self.process_output(
            endstate_pred, score_pred, return_all_preds=self.visualize)

    def callback_set_goal(self, data):
        self.goal = np.asarray([data.pose.position.x, data.pose.position.y, 2])
        self.arrive = False
        self.get_logger().info(f"New goal: ({data.pose.position.x:.1f}, {data.pose.position.y:.1f})")
    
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
        if np.linalg.norm(pos - self.goal) < 5 and not self.arrive:
            self.get_logger().info("Arrive!")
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
        if not self.odom_init: return

        # 1. Depth Image Process
        try:
            depth = self.bridge.imgmsg_to_cv2(data, "32FC1")
        except Exception as e1:
            try:
                assert data.encoding == "32FC1", f"Expected encoding '32FC1', got {data.encoding}"
                depth = np.frombuffer(data.data, dtype=np.float32).reshape(data.height, data.width)
            except  Exception as e2:
                self.get_logger().error(
                    f"Both cv_bridge and numpy fallback failed: cv_bridge={e1}; numpy={e2}"
                )
                return

        time0 = time.time()
        if depth.shape[0] != self.height or depth.shape[1] != self.width:
            depth = cv2.resize(depth, (self.width, self.height), interpolation=cv2.INTER_NEAREST)
        depth = np.minimum(depth * self.scale, self.max_dis) / self.max_dis

        # interpolated the nan value (experiment shows that treating nan directly as 0 produces similar results)
        nan_mask = np.isnan(depth) | (depth < self.min_dis / self.max_dis)
        interpolated_image = cv2.inpaint(np.uint8(depth * 255), np.uint8(nan_mask), 1, cv2.INPAINT_NS)
        interpolated_image = interpolated_image.astype(np.float32) / 255.0
        depth_2d = interpolated_image.copy()      # <<< 新增：H×W，用来画图
        depth = interpolated_image.reshape([1, 1, self.height, self.width])
        # cv2.imshow("1", depth[0][0])
        # cv2.waitKey(1)

        # 2. YOPO Network Inference
        # input prepare
        time1 = time.time()
        # 正式 inference 计时从输入准备开始，结束于 infer_body_endstates 返回；与 verbose 的旧 time_forward 范围不同。
        inference_started = time.monotonic()
        depth_input = torch.from_numpy(depth).to(self.device, non_blocking=True)  # (non_blocking: copying speed 3x)
        obs_norm = self.process_odom()
        obs_input = self.state_transform.prepare_input(obs_norm)
        obs_input = obs_input.to(self.device, non_blocking=True)
        # torch.cuda.synchronize()

        # # ========= 2.1 正常控制用前向（不需要梯度，放在 no_grad 里） =========
        # time2 = time.time()
        # with torch.no_grad():
        #     endstate_pred, score_pred = self.policy(depth_input, obs_input)
        # endstate_pred_np = endstate_pred.cpu().numpy()
        # score_pred_np = score_pred.cpu().numpy()
        # time3 = time.time()

        # # ========= 2.2 可选：做 Grad-CAM 可视化 =========
        # if self.gradcam is not None and self.visualize:
        #     self.gradcam_counter += 1
        #     if self.gradcam_counter % self.gradcam_every_n == 0:
        #         # 这里重新跑一遍带梯度的 forward
        #         cam = self.gradcam.generate(depth_input, obs_input, mode="mean")

        #         depth_bgr = depth_to_three_channel(depth_2d)
        #         overlay = overlay_cam_on_depth(depth_bgr, cam, alpha=0.5)

        #         # 发布 ROS 图像，或者用 cv2.imshow
        #         try:
        #             img_msg = self.bridge.cv2_to_imgmsg(overlay, encoding="bgr8")
        #             img_msg.header.stamp = rospy.Time.now()
        #             self.gradcam_pub.publish(img_msg)
        #         except Exception as e:
        #             print("gradcam publish error:", e)
        #         # 也可以调试时打开窗口
        #         # cv2.imshow("gradcam_depth", overlay)
        #         # cv2.waitKey(1)
        # # ========= Grad-CAM 结束 =========
        # # 后面继续用 endstate_pred_np / score_pred_np 做轨迹规划
        # endstate, score = self.process_output(endstate_pred_np, score_pred_np, return_all_preds=self.visualize)

        time2 = time.time()
        # Forward (TensorRT: inference speed increased by 5x)
        # endstate_pred, score_pred = self.policy(depth_input, obs_input)
        # endstate_pred, score_pred = endstate_pred.cpu().numpy(), score_pred.cpu().numpy()

        endstate, score_pred = self.infer_body_endstates(depth_input, obs_input)
        # CPU outputs above wait for CUDA completion. Include input preparation,
        # matching Student planner.plan's scope; exclude depth preprocessing/Poly5.
        inference_ms = (time.monotonic() - inference_started) * 1000.0
        self.inference_frames += 1
        self.inference_ms_sum += inference_ms
        self.inference_ms_max = max(self.inference_ms_max, inference_ms)
        
        time3 = time.time()
        # 3. Post-Processing
        # Replacing PyTorch operation on CUDA with NumPy operation on CPU (speed increased by 10x)
        # # Vectorization: transform the prediction(P V A in body frame) to the world frame with the attitude (without the position)
        # 先把每条九维 [p,v,a] 变为三行 [x,y,z]、三列 [p,v,a]，以便左乘旋转矩阵。
        endstate_c = endstate.reshape(-1, 3, 3).transpose(0, 2, 1)  # [N, 9] -> [N, 3, 3] -> [px vx ax, py vy ay, pz vz az]
        endstate_w = np.matmul(self.Rotation_wc, endstate_c)
        
        # ###########################
        # action_id = np.argmin(score_pred_np) if self.visualize else 0 ########
        # ################################
        
        # 关闭全候选可视化时，process_output 已选好唯一候选，因此这里直接取下标 0。
        action_id = np.argmin(score_pred) if self.visualize else 0
        
        with self.lock:  # Python3.8: threads are scheduled using time slices, add the lock to ensure safety
            start_pos = self.desire_pos if self.plan_from_reference else np.array((self.odom.pose.pose.position.x, self.odom.pose.pose.position.y, self.odom.pose.pose.position.z))
            start_vel = self.desire_vel if self.plan_from_reference else np.array((self.odom.twist.twist.linear.x, self.odom.twist.twist.linear.y, self.odom.twist.twist.linear.z))
            self.optimal_poly_x = Poly5Solver(start_pos[0], start_vel[0], self.desire_acc[0], endstate_w[action_id, 0, 0] + start_pos[0],
                                              endstate_w[action_id, 0, 1], endstate_w[action_id, 0, 2], self.traj_time)
            self.optimal_poly_y = Poly5Solver(start_pos[1], start_vel[1], self.desire_acc[1], endstate_w[action_id, 1, 0] + start_pos[1],
                                              endstate_w[action_id, 1, 1], endstate_w[action_id, 1, 2], self.traj_time)
            self.optimal_poly_z = Poly5Solver(start_pos[2], start_vel[2], self.desire_acc[2], endstate_w[action_id, 2, 0] + start_pos[2],
                                              endstate_w[action_id, 2, 1], endstate_w[action_id, 2, 2], self.traj_time)
            self.ctrl_time = 0.0
        time4 = time.time()
        # ####################################
        # self.visualize_trajectory(score_pred_np, endstate_w)
        # ####################################

        self.visualize_trajectory(score_pred, endstate_w)

        time5 = time.time()
        # 4. Print Time Consuming
        if self.verbose:
            self.time_interpolation = self.time_interpolation + (time1 - time0)
            self.time_prepare = self.time_prepare + (time2 - time1)
            self.time_forward = self.time_forward + (time3 - time2)
            self.time_process = self.time_process + (time4 - time3)
            self.time_visualize = self.time_visualize + (time5 - time4)
            self.count = self.count + 1
            print(f"Time Consuming:"
                  f"depth-interpolation: {1000 * self.time_interpolation / self.count:.2f}ms;"
                  f"data-prepare: {1000 * self.time_prepare / self.count:.2f}ms; "
                  f"network-inference: {1000 * self.time_forward / self.count:.2f}ms; "
                  f"post-process: {1000 * self.time_process / self.count:.2f}ms;"
                  f"visualize-trajectory: {1000 * self.time_visualize / self.count:.2f}ms")

    def control_pub(self):
        if self.ctrl_time is None or self.ctrl_time > self.traj_time:
            return
        if self.arrive and self.last_control_msg is not None:
            self.desire_init = False   # ready for next rollout
            self.last_control_msg.trajectory_flag = self.last_control_msg.TRAJECTORY_STATUS_EMPTY
            self.ctrl_pub.publish(self.last_control_msg)
            return

        with self.lock:  # Python3.8: threads are scheduled using time slices, add the lock to ensure safety and publish frequency
            # 旧 AERO 按每次回调固定增加 dt；Student 节点使用 monotonic 实际经过时间，读代码时注意区别。
            self.ctrl_time += self.ctrl_dt
            control_msg = PositionCommand()
            control_msg.header.stamp = self.get_clock().now().to_msg()
            control_msg.trajectory_flag = control_msg.TRAJECTORY_STATUS_READY
            control_msg.position.x = self.optimal_poly_x.get_position(self.ctrl_time)
            control_msg.position.y = self.optimal_poly_y.get_position(self.ctrl_time)
            control_msg.position.z = self.optimal_poly_z.get_position(self.ctrl_time)
            control_msg.velocity.x = self.optimal_poly_x.get_velocity(self.ctrl_time)
            control_msg.velocity.y = self.optimal_poly_y.get_velocity(self.ctrl_time)
            control_msg.velocity.z = self.optimal_poly_z.get_velocity(self.ctrl_time)
            control_msg.acceleration.x = self.optimal_poly_x.get_acceleration(self.ctrl_time)
            control_msg.acceleration.y = self.optimal_poly_y.get_acceleration(self.ctrl_time)
            control_msg.acceleration.z = self.optimal_poly_z.get_acceleration(self.ctrl_time)
            self.desire_pos = np.array([control_msg.position.x, control_msg.position.y, control_msg.position.z])
            self.desire_vel = np.array([control_msg.velocity.x, control_msg.velocity.y, control_msg.velocity.z])
            self.desire_acc = np.array([control_msg.acceleration.x, control_msg.acceleration.y, control_msg.acceleration.z])
            goal_dir = self.goal - self.desire_pos
            yaw, yaw_dot = calculate_yaw(self.desire_vel, goal_dir, self.last_yaw, self.ctrl_dt)
            self.last_yaw = yaw
            control_msg.yaw = yaw
            control_msg.yaw_dot = yaw_dot
            self.desire_init = True
            self.last_control_msg = control_msg
            # print(control_msg)
            self.ctrl_pub.publish(control_msg)

    def process_output(self, endstate_pred, score_pred, return_all_preds=False):
        # 网络输出按图像网格展平为 15 个终端；下面再转换成对应 lattice 的物理终端。
        endstate_pred = endstate_pred.reshape(9, self.lattice_primitive.traj_num).T
        score_pred = score_pred.reshape(self.lattice_primitive.traj_num)

        if not return_all_preds:
            action_id = np.argmin(score_pred)
            # 图像网格顺序与 lattice 编号相反，15 个 primitive 时使用 14-action_id。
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
        if self.best_traj_pub.get_subscription_count() > 0:
            t_values = np.arange(0, self.traj_time, dt)
            points_array = np.stack((
                self.optimal_poly_x.get_position(t_values),
                self.optimal_poly_y.get_position(t_values),
                self.optimal_poly_z.get_position(t_values)
            ), axis=-1)
            header = std_msgs.msg.Header()
            header.stamp = self.get_clock().now().to_msg()
            header.frame_id = 'world'
            point_cloud_msg = point_cloud2.create_cloud_xyz32(header, points_array)
            self.best_traj_pub.publish(point_cloud_msg)
        # lattice primitive
        if self.visualize and self.lattice_traj_pub.get_subscription_count() > 0:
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
            header.stamp = self.get_clock().now().to_msg()
            header.frame_id = 'world'
            point_cloud_msg = point_cloud2.create_cloud_xyz32(header, points_array)
            self.lattice_traj_pub.publish(point_cloud_msg)
        # all predicted trajectories
        if self.visualize and self.all_trajs_pub.get_subscription_count() > 0:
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
            header.stamp = self.get_clock().now().to_msg()
            header.frame_id = 'world'
            fields = [
                PointField(name='x', offset=0, datatype=PointField.FLOAT32, count=1),
                PointField(name='y', offset=4, datatype=PointField.FLOAT32, count=1),
                PointField(name='z', offset=8, datatype=PointField.FLOAT32, count=1),
                PointField(name='intensity', offset=12, datatype=PointField.FLOAT32, count=1),
            ]
            point_cloud_msg = point_cloud2.create_cloud(header, fields, points_array)
            self.all_trajs_pub.publish(point_cloud_msg)

    def warm_up(self):
        depth = torch.zeros((1, 1, self.height, self.width), dtype=torch.float32, device=self.device)
        obs = torch.zeros((1, 9), dtype=torch.float32, device=self.device)
        obs = self.state_transform.prepare_input(obs)
        if self.planner_mode == "flow":
            self.flow_planner.plan(depth, obs)
            self.flow_frame_count = 0
            self.flow_fallback_count = 0
            self.flow_selected_oor_count = 0
        else:
            endstate_pred, score_pred = self.policy(depth, obs)
            _ = self.state_transform.pred_to_endstate(endstate_pred)


def parser():
    parser = argparse.ArgumentParser()
    parser.add_argument("--use_tensorrt", type=int, default=0, help="use tensorrt or not")
    parser.add_argument("--trial", type=int, default=27, help="trial number")
    parser.add_argument("--epoch", type=int, default=150, help="epoch number")
    parser.add_argument("--weight", type=str, default="", help="explicit MoE checkpoint path")
    parser.add_argument("--goal-topic", type=str, default="/goal_pose")
    parser.add_argument("--ctrl-topic", type=str, default="/so3_control/pos_cmd")
    parser.add_argument(
        "--initial-goal", type=float, nargs=3, metavar=("X", "Y", "Z"),
        default=(100.0, 0.0, 2.0),
        help="safe initial goal used before the first /goal_pose message arrives",
    )
    parser.add_argument("--num-experts", type=int, default=8, help="must match the selected MoE checkpoint")
    parser.add_argument("--visualize", type=int, default=1)
    parser.add_argument("--verbose", type=int, default=0)
    parser.add_argument("--planner-mode", choices=("baseline", "flow"), default="baseline")
    parser.add_argument("--flow-checkpoint", type=str, default="outputs/flow_phase8_plan/flow_plan_best.pt")
    parser.add_argument("--cost-checkpoint", type=str, default="outputs/flow_phase11_safety_cost/safety_cost_best.pt")
    parser.add_argument("--selection-policy", choices=(POLICY_A, POLICY_B, POLICY_C), default=POLICY_A)
    parser.add_argument("--planner-seed", type=int, default=0)
    parser.add_argument("--planner-stats", type=str, default="")
    # scene 表示大类环境：cave / forest / pillar / wall
    parser.add_argument("--scene", type=str, default="unknown",
                        help="environment category, e.g., cave, forest, pillar, wall")

    # subscene 表示具体子场景：wall_01 / wall_02 / ...
    parser.add_argument("--subscene", type=str, default="default",
                        help="subscene id, e.g., cave_01, forest_03, wall_10")

    # 可选：如果同一个子场景跑多次，可以用 run_id 区分
    parser.add_argument("--run-id", "--run_id", dest="run_id", type=str, default="run1",
                        help="run id for repeated rollouts")
    return parser


def main(args=None):
    parsed_args = parser().parse_args(args=args)
    base_dir = os.path.dirname(os.path.abspath(__file__))
    if parsed_args.weight:
        weight = parsed_args.weight
    elif parsed_args.use_tensorrt:
        weight = os.path.join(base_dir, "yopo_trt.pth")
    else:
        weight = os.path.join(base_dir, "saved", f"YopoDROMoE_{parsed_args.trial}", f"epoch{parsed_args.epoch}.pth")
    if not os.path.isfile(weight):
        raise FileNotFoundError(f"Teacher checkpoint not found: {weight}")
    print("load weight from:", weight)

    rclpy.init(args=None)

    settings = {'use_tensorrt': parsed_args.use_tensorrt,
                'goal': list(parsed_args.initial_goal),
                'env': 'simulation',
                'pitch_angle_deg': -0,
                'odom_topic': '/sim/odom',
                'depth_topic': '/depth_image',
                'ctrl_topic': parsed_args.ctrl_topic,
                'goal_topic': parsed_args.goal_topic,
                'plan_from_reference': False,
                'verbose': bool(parsed_args.verbose),
                'visualize': bool(parsed_args.visualize),
                'num_experts': max(1, parsed_args.num_experts),
                'planner_mode': parsed_args.planner_mode,
                'flow_checkpoint': parsed_args.flow_checkpoint,
                'cost_checkpoint': parsed_args.cost_checkpoint,
                'selection_policy': parsed_args.selection_policy,
                'planner_seed': parsed_args.planner_seed,
                'planner_stats': parsed_args.planner_stats,

                # gate statistics
                'scene': parsed_args.scene,
                'subscene': parsed_args.subscene,
                'run_id': parsed_args.run_id,
                'gate_save_dir': base_dir + "/gate_stats",
                }
    yopo_node = YopoNet(settings, weight)
    try:
        rclpy.spin(yopo_node)
    finally:
        yopo_node.save_gate_statistics()
        yopo_node.save_planner_statistics()
        yopo_node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
