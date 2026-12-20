"""AERO-Flow 正式 trainer，结构对应原 YopoTrainer。

阅读顺序：__init__ -> train_batch -> forward_and_compute_loss -> train/eval_one_epoch。
distill: 一个 iteration 有两个 optimizer.step：FM Teacher step、联合 Student e/c step。
meanflow: 一个 iteration 仅一次联合 MeanFlow/轨迹/评分 step，没有 Teacher 或蒸馏。
student_head/optimizer_student/student_generator 为兼容旧接口保留的内部名称；
meanflow 模式中对应唯一生成网络及其一步输出噪声。fm_generator 用于 MFI 目标采样。
没有多阶段脚本拼接，没有通过 Euler 反向传播的 Planning step。

关键张量：condition [B,C,3,5]；配对 noise/终端 [B,15,K,9]；候选成本 [B,15,K]。
progress.epoch 为已完成轮数（从 0 开始）；offset 为当前轮已消费的观测数；
global_step 为完成的 batch/iteration 数；MeanFlow 每步一次更新，旧蒸馏路径每步两次。
数据/ESDF 只在正式入口构建，CPU 测试用注入的解析场，不代表完整 GPU 验证。
"""

from collections import defaultdict
from contextlib import contextmanager
import copy
import math
from pathlib import Path
import time

import torch

from config.config import cfg
from eval.aero_flow_metrics import evaluate_collected, summary
from loss.aero_flow_loss import (canonical_true_planning_cost, flow_matching_loss,
                                 fm_dimension_losses, forward_student_loss, gradient_pair_metrics)
from policy.aero_flow_checkpoint import (atomic_json, cache_inventory, copy_checkpoint, create_run_directory, load_checkpoint,
                                         export_inference_checkpoint, load_fm_teacher, load_initial_weights,
                                         save_checkpoint, save_inference_checkpoint, state_sha256)
from policy.aero_flow_dataset import AeroFlowData
from policy.aero_flow_logging import AeroFlowWandbLogger
from policy.aero_flow_network import (AeroFlowNetwork, extract_representation_kwargs,
                                      extract_sde_kwargs)
from policy.aero_flow_progress import AeroFlowProgress
from policy.aero_flow_sequence_dataset import AeroFlowSequenceData
from policy.flow_trainer import batch_to_device
from policy.models.depth_representation import depth_to_log_metric
from loss.meanflow_loss import forward_meanflow_loss
from loss.sde_meanflow_loss import forward_sde_meanflow_loss


def require_training_cuda(device):
    """正式训练必须有 CUDA；设置当前设备，使旧 YOPOLoss 的 cuda 默认设备与策略一致。"""
    device = torch.device(device)
    if device.type != "cuda" or not torch.cuda.is_available():
        raise RuntimeError("正式 AERO-Flow 训练需要 CUDA；不会用 CPU 替代。CPU 仅运行 tests。")
    torch.cuda.set_device(device)
    return device


def _checked_gradient_norms(modules):
    gradients, sizes = [], []
    for module in modules:
        group = [p.grad for p in module.parameters() if p.grad is not None]
        if not group:
            raise FloatingPointError("Missing or non-finite trainable gradients")
        gradients.extend(group)
        sizes.append(len(group))
    # 从参数归约时就使用 float64，以免有限的 float32 大梯度在求平方时溢出。
    norms = torch.stack(torch._foreach_norm(gradients, 2.0, dtype=torch.float64))
    group_norms = torch.stack([part.norm() for part in norms.split(sizes)]).tolist()
    # 一次设备读取，同时保留训练日志中的 head 和 backbone 各自的范数。
    if not math.isfinite(math.hypot(*group_norms)):
        raise FloatingPointError("Missing or non-finite trainable gradients")
    return group_norms


class AeroFlowTrainer:
    """生成训练协调器；MeanFlow 单优化器，旧蒸馏路径双优化器。"""
    def __init__(self, configuration, policy=None, objective=None):
        self.configuration = configuration.validate()
        # 后续所有分支只依据这两个标志；sde_meanflow 复用单优化器、无 Teacher 的 MeanFlow 生命周期。
        self.is_sde_meanflow = configuration.method == "sde_meanflow"
        self.is_meanflow = configuration.method in ("meanflow", "sde_meanflow")
        self.device = torch.device(configuration.device)
        # 注入 policy/objective 仅用于独立 CPU 合约测试，正式入口必须经过 CUDA 检查。
        if policy is None or objective is None:
            require_training_cuda(self.device)
        sde_kwargs = extract_sde_kwargs(configuration) if self.is_sde_meanflow else None
        rep_kwargs = extract_representation_kwargs(configuration)
        self.policy = policy if policy is not None else AeroFlowNetwork.from_aero_checkpoint(
            configuration.path("aero_checkpoint"), self.device, configuration.student_hidden_dim,
            configuration.method, configuration.meanflow_time_embed_dim, sde_kwargs=sde_kwargs,
            **rep_kwargs)
        if self.policy.method != configuration.method:
            raise ValueError("Policy/configuration method mismatch")
        self.policy.configure_backbone(configuration.backbone_mode)
        # 外层 train() 会开启 Teacher/Student 训练模式，但 AeroFlowNetwork.train 已保证 AERO 保持 eval。
        self.policy = self.policy.to(self.device).train()
        # 参考副本不注册进部署 policy，不增加在线推理开销；它始终代表建缓存时的原 AERO。
        self.reference_aero_sha256 = state_sha256(self.policy.aero.state_dict())
        self.reference_aero = (copy.deepcopy(self.policy.aero).requires_grad_(False).eval()
                               if configuration.backbone_mode != "frozen" or configuration.init_checkpoint else None)
        self.initialization_source = None
        if configuration.init_checkpoint:
            self.initialization_source = load_initial_weights(
                self.policy, configuration.path("init_checkpoint"), self.reference_aero_sha256)
        if objective is None:
            from loss.loss_function import YOPOLoss
            objective = YOPOLoss()
        self.yopo_loss = objective
        # 与原 AERO 名称兼容；实际 loss 使用 configuration 中同一组系数，
        # 调参请修改配置，不要只在调试器里修改这个列表（列表不是 loss 的数据源）。
        self.loss_weight = [configuration.trajectory_weight, configuration.score_weight]
        # MeanFlow 只创建 optimizer_student，管理生成 head 与可选解冻主干两组参数。
        # 旧 distill 另建 optimizer_flow，两个 Adam 参数无重叠。
        self.optimizer_flow = (None if self.is_meanflow else
                               torch.optim.Adam(self.policy.flow_head.parameters(), lr=configuration.flow_lr))
        if configuration.temporal_only:
            for module in (
                self.policy.aero,
                self.policy.student_head,
                getattr(self.policy, "multiscale_fusion", None),
                getattr(self.policy, "spatial_context", None),
                getattr(self.policy, "edge_aux_decoder", None),
            ):
                if module is not None:
                    module.requires_grad_(False).eval()
            if getattr(self.policy, "temporal_memory", None) is None:
                raise ValueError("temporal_only=true requires policy.temporal_memory")
            student_params = list(self.policy.temporal_memory.parameters())
        else:
            student_params = list(self.policy.student_head.parameters())
            if getattr(self.policy, "multiscale_fusion", None) is not None:
                student_params.extend(self.policy.multiscale_fusion.parameters())
            if getattr(self.policy, "spatial_context", None) is not None:
                student_params.extend(self.policy.spatial_context.parameters())
            if getattr(self.policy, "temporal_memory", None) is not None:
                student_params.extend(self.policy.temporal_memory.parameters())
            if getattr(self.policy, "edge_aux_decoder", None) is not None:
                student_params.extend(self.policy.edge_aux_decoder.parameters())
        student_groups = [{"params": student_params, "lr": configuration.student_lr}]
        backbone_parameters = [p for p in self.policy.aero.parameters() if p.requires_grad]
        if backbone_parameters:
            student_groups.append({"params": backbone_parameters, "lr": configuration.backbone_lr})
        if configuration.weight_decay > 0.0:
            self.optimizer_student = torch.optim.AdamW(
                student_groups, lr=configuration.student_lr, weight_decay=configuration.weight_decay)
        else:
            self.optimizer_student = torch.optim.Adam(student_groups, lr=configuration.student_lr)
        self.base_student_lrs = [group["lr"] for group in self.optimizer_student.param_groups]
        self.total_lr_steps = 0
        self.ema_params = (
            {name: p.detach().clone() for name, p in self.policy.named_parameters() if p.requires_grad}
            if configuration.ema_decay > 0.0 else None
        )
        # 用 Python 对象 id 比较参数是否重叠，比比较参数名称更直接。
        flow_ids = ({id(p) for group in self.optimizer_flow.param_groups for p in group["params"]}
                    if self.optimizer_flow is not None else set())
        student_ids = {id(p) for group in self.optimizer_student.param_groups for p in group["params"]}
        if flow_ids & student_ids:
            raise ValueError("Teacher/Student optimizers must not overlap")
        trainable_ids = {id(p) for p in self.policy.parameters() if p.requires_grad}
        if trainable_ids != flow_ids | student_ids:
            raise ValueError("Unexpected trainable modules outside Teacher/Student")
        # 两条独立随机数流：fm_generator 在 MeanFlow 中抽缓存目标、epsilon 和随机 t；
        # student_generator 抽 t=1 的 K 条候选噪声。改变 K 不会改变分布目标抽样序列。
        self.fm_generator = torch.Generator(device=self.device).manual_seed(configuration.seed + 1)
        self.student_generator = torch.Generator(device=self.device).manual_seed(configuration.seed + 2)
        self.sde_generator = (torch.Generator(device=self.device).manual_seed(configuration.seed + 3)
                              if self.is_sde_meanflow else None)
        self.obs_generator = torch.Generator(device=self.device).manual_seed(configuration.seed + 4)
        # SHA 同时覆盖 AERO 参数和 buffers；结束时检查冻结模块是否被意外修改。
        self.frozen_sha256 = state_sha256(self.policy.frozen_aero_state())
        self.identity = {}
        # epoch=0、offset=0 表示尚未开始第一轮；global_step=0 表示尚未完成任何训练 batch。
        self.progress = {"epoch": 0, "offset": 0, "global_step": 0, "fm_updates": 0, "student_updates": 0}
        # MeanFlow 不统计 Teacher 更新；student_updates 为旧接口保留，与 meanflow_updates 同增。
        if self.is_meanflow:
            self.progress.pop("fm_updates")
            self.progress["meanflow_updates"] = 0
        self.best_selected_cost = None
        self.best_checkpoint = None
        # history 只持久化到独立 JSON 日志，不再打包进训练或推理 checkpoint。
        self.history = {"training": [], "evaluation": [], "gradient_conflict": []}
        self.history_scope = "current_run"
        self.data = None
        self.wandb_logger = None
        self.progress_display = None
        if getattr(configuration, "use_group_dro", False):
            n_g = int(configuration.dro_num_groups)
            self.dro_group_weights = torch.full((n_g,), 1.0 / n_g, device=self.device, dtype=torch.float32)
        else:
            self.dro_group_weights = None

    def _perturb_observation(self, batch):
        """仅在训练期施加物理一致的观测扰动；真实代价/监督标签始终使用干净 batch。"""
        depth = batch["depth"]
        state = batch["state"]
        if not self.policy.training:
            return depth, state
        d_std = float(getattr(self.configuration, "depth_noise_std", 0.0))
        d_drop = float(getattr(self.configuration, "depth_dropout_prob", 0.0))
        v_std = float(getattr(self.configuration, "state_vel_noise_std", 0.0))
        if d_std > 0.0 or d_drop > 0.0:
            depth = depth.clone()
            if d_std > 0.0:
                noise = torch.randn(depth.shape, device=depth.device, dtype=depth.dtype,
                                    generator=self.obs_generator) * d_std
                depth = (depth + noise).clamp(0.0, 1.0)
            if d_drop > 0.0:
                keep = (torch.rand(depth.shape, device=depth.device, dtype=depth.dtype,
                                   generator=self.obs_generator) >= d_drop)
                depth = depth.masked_fill(~keep, 0.0)
        if v_std > 0.0:
            state = state.clone()
            v_noise = torch.randn((state.shape[0], 3), device=state.device, dtype=state.dtype,
                                  generator=self.obs_generator) * v_std
            state[:, :3] = state[:, :3] + v_noise
        return depth, state

    def condition(self, batch, return_depth_feature=False, obs_depth=None, obs_state=None):
        """batch.state 保持物理量；支持单帧与多帧位姿记忆（训练期按配置施加 history dropout）。"""
        rel_pose = batch.get("rel_pose")
        valid_mask = batch.get("temporal_valid_mask")
        if (valid_mask is not None and self.policy.training
                and self.configuration.temporal_history_dropout > 0.0
                and valid_mask.shape[1] > 1):
            drop = (
                torch.rand((valid_mask.shape[0],), device=valid_mask.device, generator=self.student_generator)
                < self.configuration.temporal_history_dropout
            )
            valid_mask = valid_mask.clone()
            valid_mask[:, 1:] = valid_mask[:, 1:] & (~drop[:, None])
        depth_in = batch["depth"] if obs_depth is None else obs_depth
        state_in = batch["state"] if obs_state is None else obs_state
        return self.policy.extract_condition(
            depth_in, state_in,
            rel_pose=rel_pose, temporal_valid_mask=valid_mask,
            return_depth_feature=return_depth_feature,
        )

    @torch.no_grad()
    def _sample_online_random_state(self, batch):
        """与 YOPODataset._get_random_state / _get_random_goal 同分布的 GPU 向量化在线状态采样。

        每步对当前深度图重新采样 (vel_b, acc_b, goal_b)，将有效动力学训练组合从静态缓存的 36 万扩展到数千万，
        同时按 online_state_prob 保留少量缓存原状态以锚定离线流形。
        """
        state = batch["state"]
        rot_wb = batch["rotation"]
        bsz = state.shape[0]
        device, dtype = state.device, state.dtype
        gen = self.student_generator

        vel_max = float(cfg["vel_max_train"])
        acc_max = float(cfg["acc_max_train"])
        vx_mu = math.log(1.0 - float(cfg["vx_mean_unit"]))
        vx_sig = math.log(float(cfg["vx_std_unit"]))
        v_mean = torch.tensor([cfg["vx_mean_unit"], cfg["vy_mean_unit"], cfg["vz_mean_unit"]], device=device, dtype=dtype)
        v_std = torch.tensor([cfg["vx_std_unit"], cfg["vy_std_unit"], cfg["vz_std_unit"]], device=device, dtype=dtype)
        a_mean = torch.tensor([cfg["ax_mean_unit"], cfg["ay_mean_unit"], cfg["az_mean_unit"]], device=device, dtype=dtype)
        a_std = torch.tensor([cfg["ax_std_unit"], cfg["ay_std_unit"], cfg["az_std_unit"]], device=device, dtype=dtype)

        # 1. 采样 vel_b（x 轴右偏对数正态，yz 轴正态，||vel|| < 1.2 * vel_max）
        vel = torch.zeros((bsz, 3), device=device, dtype=dtype)
        need_v = torch.ones((bsz,), device=device, dtype=torch.bool)
        for _ in range(16):
            if not need_v.any():
                break
            n = int(need_v.sum().item())
            cand = vel_max * (v_mean + v_std * torch.randn((n, 3), device=device, dtype=dtype, generator=gen))
            z_ln = torch.randn((n,), device=device, dtype=dtype, generator=gen)
            vx = -vel_max * torch.exp(vx_mu + vx_sig * z_ln) + 1.2 * vel_max
            cand[:, 0] = vx
            ok = (vx >= 0.0) & (cand.norm(dim=-1) < 1.2 * vel_max)
            idx = torch.where(need_v)[0]
            if ok.any():
                vel[idx[ok]] = cand[ok]
                need_v[idx[ok]] = False
        if need_v.any():
            vel[need_v] = state[need_v, :3]

        # 2. 采样 acc_b（三轴正态，||acc|| < 1.2 * acc_max）
        acc = torch.zeros((bsz, 3), device=device, dtype=dtype)
        need_a = torch.ones((bsz,), device=device, dtype=torch.bool)
        for _ in range(16):
            if not need_a.any():
                break
            n = int(need_a.sum().item())
            cand = acc_max * (a_mean + a_std * torch.randn((n, 3), device=device, dtype=dtype, generator=gen))
            ok = cand.norm(dim=-1) < 1.2 * acc_max
            idx = torch.where(need_a)[0]
            if ok.any():
                acc[idx[ok]] = cand[ok]
                need_a[idx[ok]] = False
        if need_a.any():
            acc[need_a] = state[need_a, 3:6]

        # 3. 采样 goal_w 并经去 yaw 的 R_wB^T 旋到机体系 goal_b（与 YOPODataset 完全等价）
        pitch_rad = (math.pi / 180.0) * float(cfg["goal_pitch_std"]) * torch.randn((bsz,), device=device, dtype=dtype, generator=gen)
        yaw_rad = (math.pi / 180.0) * float(cfg["goal_yaw_std"]) * torch.randn((bsz,), device=device, dtype=dtype, generator=gen)
        cp = torch.cos(pitch_rad)
        goal_w_dir = torch.stack((torch.cos(yaw_rad) * cp, torch.sin(yaw_rad) * cp, torch.sin(pitch_rad)), dim=-1)
        u_near = torch.rand((bsz,), device=device, dtype=dtype, generator=gen)
        scale = torch.where(u_near < 0.1, u_near * 10.0, torch.ones_like(u_near))
        goal_w = float(cfg["goal_length"]) * scale.unsqueeze(-1) * goal_w_dir

        # R_WB = R_z(yaw) @ R_wB => R_wB^T = R_WB^T @ R_z(yaw)
        body_yaw = torch.atan2(rot_wb[:, 1, 0], rot_wb[:, 0, 0])
        cy, sy = torch.cos(body_yaw), torch.sin(body_yaw)
        rz = torch.zeros_like(rot_wb)
        rz[:, 0, 0] = cy
        rz[:, 0, 1] = -sy
        rz[:, 1, 0] = sy
        rz[:, 1, 1] = cy
        rz[:, 2, 2] = 1.0
        r_wb_t_rz = torch.bmm(rot_wb.transpose(1, 2), rz)
        goal_b = torch.bmm(r_wb_t_rz, goal_w.unsqueeze(-1)).squeeze(-1)

        rand_state = torch.cat((vel, acc, goal_b), dim=-1)
        prob = float(self.configuration.online_state_prob)
        if prob >= 1.0:
            return rand_state
        if prob <= 0.0:
            return state
        use_rand = torch.rand((bsz,), device=device, dtype=dtype, generator=gen) < prob
        return torch.where(use_rand.unsqueeze(-1), rand_state, state)

    def forward_and_compute_loss(self, batch, condition=None, noise=None, loss_generator=None,
                                 sde_generator=None, depth_feature=None, obs_state=None,
                                 offline_condition=None, online_batch=None):
        """按 method 路由损失；MeanFlow/SDE-MeanFlow 返回联合目标，最后的 Teacher 位置为 None。"""
        # 一个 batch 只提取一次 h；随机 t 的分布监督和 t=1 的轨迹监督复用同一张特征图。
        # 主干解冻时保留图，两个分支的梯度最后汇合后只更新一次。
        use_edge_aux = (
            getattr(self.policy, "edge_aux_decoder", None) is not None
            and self.configuration.lambda_edge_aux > 0.0
        )
        if condition is None:
            if use_edge_aux:
                condition, depth_feature = self.condition(batch, return_depth_feature=True, obs_state=obs_state)
            else:
                condition = self.condition(batch, obs_state=obs_state)
        if noise is None:
            # B=batch 观测数；15=特征网格位置数；K=k_train；9=单条噪声向量维数。
            # 例如 B=64、K=4，总共 64×15×4 条候选，每条有九维噪声。
            noise = torch.randn(len(condition), 15, self.configuration.k_train, 9,
                                device=self.device, dtype=condition.dtype,
                                generator=self.student_generator)
        # 验证/诊断显式传入 loss_generator，避免消耗正式训练的目标/时间采样 RNG。
        if self.is_sde_meanflow:
            obs_weights = None
            env_ids = None
            if self.dro_group_weights is not None and self.policy.training and "map_id" in batch:
                n_g = self.dro_group_weights.numel()
                env_ids = batch["map_id"][:, 0].long().clamp(0, n_g - 1)
                obs_weights = (self.dro_group_weights[env_ids] * float(n_g)).detach()
            loss, terms, details, prediction, costs, teacher = forward_sde_meanflow_loss(
                self.policy, self.yopo_loss, batch, condition, noise, self.configuration,
                generator=loss_generator if loss_generator is not None else self.fm_generator,
                sde_generator=sde_generator if sde_generator is not None else self.sde_generator,
                obs_state=obs_state, obs_weights=obs_weights,
                offline_condition=offline_condition, online_batch=online_batch)
            if self.dro_group_weights is not None and env_ids is not None:
                obs_loss = details.get("obs_plan_loss")
                if obs_loss is not None:
                    with torch.no_grad():
                        n_g = self.dro_group_weights.numel()
                        eta = float(self.configuration.dro_step_size)
                        for g in range(n_g):
                            mask_g = env_ids == g
                            if mask_g.any():
                                g_loss = obs_loss[mask_g].mean().clamp(0.0, 20.0)
                                self.dro_group_weights[g] = self.dro_group_weights[g] * torch.exp(eta * g_loss)
                        self.dro_group_weights /= self.dro_group_weights.sum().clamp_min(1e-8)
                        min_w = float(self.configuration.dro_min_weight)
                        if min_w > 0.0:
                            self.dro_group_weights.clamp_(min=min_w)
                            self.dro_group_weights /= self.dro_group_weights.sum()
                        for g in range(n_g):
                            terms[f"dro_weight/env{g}"] = self.dro_group_weights[g].detach()
        elif self.is_meanflow:
            loss, terms, details, prediction, costs, teacher = forward_meanflow_loss(
                self.policy, self.yopo_loss, batch, condition, noise,
                self.configuration, loss_generator if loss_generator is not None else self.fm_generator)
        else:
            loss, terms, details, prediction, costs, teacher = forward_student_loss(
                self.policy, self.yopo_loss, batch, condition, noise, self.configuration)

        if use_edge_aux and depth_feature is not None:
            current_depth = batch["depth"][:, 0] if batch["depth"].ndim == 5 else batch["depth"]
            edge_loss = self.policy.edge_aux_decoder.loss(
                depth_feature, current_depth, sobel_weight=self.configuration.edge_aux_sobel_weight)
            loss = loss + self.configuration.lambda_edge_aux * edge_loss
            terms["edge_aux"] = edge_loss.detach()
            terms["weighted/edge_aux"] = self.configuration.lambda_edge_aux * edge_loss.detach()
            if "meanflow_total" in terms:
                terms["meanflow_total"] = loss
            elif "student_total" in terms:
                terms["student_total"] = loss
        return loss, terms, details, prediction, costs, teacher

    @staticmethod
    def check_gradients(module):
        """拒绝缺失/NaN/Inf 梯度，返回裁剪前 L2 范数；此函数不执行梯度裁剪。"""
        return _checked_gradient_norms((module,))[0]

    def fm_step(self, batch, condition):
        """A 步：缓存目标加权抽样 + 线性插值 FM，仅更新 flow_head。

        全部 primitive 都无有效目标时跳过 Adam（不伪造一个零 loss 更新动量）。
        返回 FM 标量/梯度范数/九维误差；前两项在跳过时为 None。
        """
        if self.is_meanflow:
            raise RuntimeError("MeanFlow has no FM Teacher step")
        # 清除另一个 optimizer 残留的 grad，审计 None 时不会误判上一步的旧梯度。
        self.optimizer_student.zero_grad(set_to_none=True)
        self.optimizer_flow.zero_grad(set_to_none=True)
        # 此 FM 调用使用缓存目标，与下面 Student 的 K 条噪声配对蒸馏是两件事。
        # FM 不消费表征计算图；原图留给本批 Student，主干仅由 Student 优化器更新一次。
        loss, details = flow_matching_loss(self.policy.flow_head, condition.detach(), batch, self.fm_generator)
        if loss is None:
            return None, None, {}
        dimensions = {key: value.item() for key, value in
                      fm_dimension_losses(details, batch["flow_primitive_valid"]).items()}
        loss.backward()
        norm = self.check_gradients(self.policy.flow_head)
        # backward 只计算梯度；真正修改 Teacher 参数的是这一行。
        self.optimizer_flow.step()
        self.progress["fm_updates"] += 1
        self.optimizer_flow.zero_grad(set_to_none=True)
        return loss.item(), norm, dimensions

    def student_step(self, batch, condition, depth_feature=None, obs_state=None,
                     offline_condition=None, online_batch=None):
        """生成网络联合更新：MeanFlow 的唯一训练 step；旧路径中则是 Student B 步。

        MFI/轨迹更新终端分支和共享层，评分更新评分分支和共享层；主干按配置接收梯度。
        先 zero_grad，再一次 backward，检查有限性，最后一次 optimizer.step。
        """
        if self.optimizer_flow is not None:
            self.optimizer_flow.zero_grad(set_to_none=True)
        self.optimizer_student.zero_grad(set_to_none=True)
        # 下划线表示本步骤不使用的返回值；terms 用于日志，不需要再次对它们 backward。
        loss, terms, _, _, _, _ = self.forward_and_compute_loss(
            batch, condition, depth_feature=depth_feature, obs_state=obs_state,
            offline_condition=offline_condition, online_batch=online_batch)
        loss.backward()
        if not self.is_meanflow and any(p.grad is not None for p in self.policy.flow_head.parameters()):
            raise RuntimeError("Student loss leaked into Teacher")
        if any(p.grad is not None for p in self.policy.aero.parameters() if not p.requires_grad):
            raise RuntimeError("Student loss leaked into frozen AERO")
        if self.configuration.temporal_only:
            if any(p.grad is not None for p in self.policy.student_head.parameters()):
                raise RuntimeError("Temporal-only loss leaked into frozen student_head")
            gradient_modules = {"temporal_gradient_norm": self.policy.temporal_memory}
        else:
            gradient_modules = {"student_gradient_norm": self.policy.student_head}
            if getattr(self.policy, "multiscale_fusion", None) is not None:
                gradient_modules["multiscale_gradient_norm"] = self.policy.multiscale_fusion
            if getattr(self.policy, "spatial_context", None) is not None:
                gradient_modules["spatial_context_gradient_norm"] = self.policy.spatial_context
            if getattr(self.policy, "temporal_memory", None) is not None:
                gradient_modules["temporal_gradient_norm"] = self.policy.temporal_memory
            if (getattr(self.policy, "edge_aux_decoder", None) is not None
                    and self.configuration.lambda_edge_aux > 0.0):
                gradient_modules["edge_aux_gradient_norm"] = self.policy.edge_aux_decoder
            if self.configuration.backbone_mode != "frozen":
                gradient_modules["backbone_gradient_norm"] = self.policy.aero
        norms = _checked_gradient_norms(gradient_modules.values())
        # 同时更新生成网络各分支和允许微调的主干；不是每个 loss 单独 step。
        self._apply_lr_schedule(self.progress["student_updates"])
        self.optimizer_student.step()
        self.progress["student_updates"] += 1
        if self.is_meanflow:
            self.progress["meanflow_updates"] += 1
        self._update_ema()
        record = {key: value.item() for key, value in terms.items()}
        record.update(zip(gradient_modules, norms))
        self.optimizer_student.zero_grad(set_to_none=True)
        return record

    def _apply_lr_schedule(self, step):
        """按配置应用余弦退火学习率；lr_schedule=constant 时完全保持原行为。"""
        if self.configuration.lr_schedule != "cosine":
            return
        total = max(int(self.total_lr_steps), 1)
        warmup = int(self.configuration.lr_warmup_steps)
        min_ratio = float(self.configuration.lr_min_ratio)
        if warmup > 0 and step < warmup:
            scale = max(1e-3, float(step + 1) / float(warmup))
        else:
            denom = max(total - warmup, 1)
            progress = min(1.0, max(0.0, float(step - warmup) / float(denom)))
            scale = min_ratio + 0.5 * (1.0 - min_ratio) * (1.0 + math.cos(math.pi * progress))
        for group, base_lr in zip(self.optimizer_student.param_groups, self.base_student_lrs):
            group["lr"] = base_lr * scale

    @torch.no_grad()
    def _update_ema(self):
        """用预热有效衰减率更新可训练参数 EMA，不触碰任何冻结参数或 BN buffer。"""
        if self.ema_params is None:
            return
        n = int(self.progress["student_updates"])
        decay = min(float(self.configuration.ema_decay), (1.0 + n) / (10.0 + n))
        alpha = 1.0 - decay
        for name, param in self.policy.named_parameters():
            ema_tensor = self.ema_params.get(name)
            if ema_tensor is not None:
                ema_tensor.lerp_(param.detach(), alpha)

    @torch.no_grad()
    def _recalibrate_ema_bn(self):
        """在切入 EMA 权重后，用固定干净训练子集重算可训练 BN 统计量，消除 EMA 与带噪实时 BN 失配。"""
        if not self.configuration.backbone_train_bn:
            return
        data = getattr(self, "data", None)
        if data is None or "train" not in getattr(data, "fixed_datasets", {}):
            return
        bn_modules = [
            m for m in self.policy.aero.modules()
            if isinstance(m, (torch.nn.BatchNorm1d, torch.nn.BatchNorm2d, torch.nn.BatchNorm3d))
            and any(p.requires_grad for p in m.parameters())
        ]
        if not bn_modules:
            return
        old_momenta = [m.momentum for m in bn_modules]
        was_training = self.policy.training
        try:
            for m in bn_modules:
                m.reset_running_stats()
                m.momentum = None
            self.policy.train()
            for batch in data.loader(data.fixed_datasets["train"]):
                batch = batch_to_device(batch, self.device)
                self.condition(batch)
        finally:
            for m, mom in zip(bn_modules, old_momenta):
                m.momentum = mom
            self.policy.train(was_training)

    @contextmanager
    def ema_context(self, recalibrate_bn=False):
        """在验证或导出推理权重时临时切入 EMA 参数（可选重算 BN 统计量），退出时严格恢复实时训练状态。"""
        if self.ema_params is None:
            yield
            return
        saved = {}
        saved_buffers = {}
        try:
            with torch.no_grad():
                for name, param in self.policy.named_parameters():
                    if name in self.ema_params:
                        saved[name] = param.detach().clone()
                        param.copy_(self.ema_params[name])
                if recalibrate_bn and self.configuration.backbone_train_bn:
                    for name, buf in self.policy.aero.named_buffers():
                        if name.endswith(("running_mean", "running_var", "num_batches_tracked")):
                            saved_buffers[name] = buf.detach().clone()
            if recalibrate_bn and self.configuration.backbone_train_bn:
                self._recalibrate_ema_bn()
            yield
        finally:
            with torch.no_grad():
                for name, param in self.policy.named_parameters():
                    if name in saved:
                        param.copy_(saved[name])
                if saved_buffers:
                    for name, buf in self.policy.aero.named_buffers():
                        if name in saved_buffers:
                            buf.copy_(saved_buffers[name])

    def train_batch(self, batch):
        """每个 batch 的训练入口；MeanFlow 直接联合更新，旧分支才先执行 FM Teacher step。"""
        self.policy.train()
        # DataLoader 返回 CPU batch；搬到训练设备后只提取一次 condition。
        batch = batch_to_device(batch, self.device)
        obs_depth, obs_state = self._perturb_observation(batch)
        use_edge_aux = (
            getattr(self.policy, "edge_aux_decoder", None) is not None
            and self.configuration.lambda_edge_aux > 0.0
        )
        use_online_rand = (
            self.is_sde_meanflow
            and self.configuration.online_state_randomization
            and getattr(self.policy, "temporal_memory", None) is None
        )
        if use_edge_aux or use_online_rand:
            condition, depth_feature = self.condition(
                batch, return_depth_feature=True, obs_depth=obs_depth, obs_state=obs_state)
        else:
            condition, depth_feature = self.condition(
                batch, obs_depth=obs_depth, obs_state=obs_state), None
        offline_condition = None
        online_batch = None
        online_obs_state = obs_state
        if use_online_rand:
            offline_condition = condition
            online_state = self._sample_online_random_state(batch)
            online_batch = {**batch, "state": online_state}
            if self.configuration.state_vel_noise_std > 0.0:
                online_obs_state = online_state.clone()
                v_noise = float(self.configuration.state_vel_noise_std) * torch.randn(
                    online_obs_state[:, :3].shape, device=online_obs_state.device,
                    dtype=online_obs_state.dtype, generator=self.student_generator)
                online_obs_state[:, :3] = online_obs_state[:, :3] + v_noise
            else:
                online_obs_state = online_state
            condition = self.policy.condition_from_depth_feature(depth_feature, online_obs_state)
        # MeanFlow 提前返回，后面的 fm_step/Teacher 采样完全不执行。
        if self.is_meanflow:
            record = self.student_step(
                batch, condition, depth_feature=depth_feature, obs_state=online_obs_state,
                offline_condition=offline_condition, online_batch=online_batch)
            self.progress["global_step"] += 1
            return {**record, "step": self.progress["global_step"]}
        fm, fm_norm, dimensions = self.fm_step(batch, condition)
        record = self.student_step(batch, condition, depth_feature=depth_feature, obs_state=obs_state)
        # 一次 global_step 包含 FM 尝试更新和 Student 更新；FM 全无效时其更新计数可以少一些。
        self.progress["global_step"] += 1
        return {**record, **dimensions, "fm": fm, "fm_gradient_norm": fm_norm,
                "step": self.progress["global_step"]}

    def gradient_diagnostics(self):
        """在固定训练子集上比较 MFI（旧路径为蒸馏）与轨迹梯度，不执行参数更新。"""
        # 只取固定 train 子集的第一个 batch，再裁成 gradient_batch_size；这不是额外训练数据。
        batch = next(iter(self.data.loader(self.data.fixed_datasets["train"])))
        n = min(self.configuration.gradient_batch_size, len(batch["depth"]))
        batch = {key: value[:n] for key, value in batch.items()}
        batch = batch_to_device(batch, self.device)
        noise = self.data.noises["train"][:n, :, :self.configuration.k_train].to(self.device)
        # 诊断噪声已经按 k_eval 调整；若不足 k_train，使用独立固定 RNG 重建整份 noise。
        # 不消费 student_generator，因此改诊断频率不会改变后续训练的噪声序列。
        if noise.shape[2] != self.configuration.k_train:
            generator = torch.Generator(device=self.device).manual_seed(self.configuration.seed + 10)
            noise = torch.randn(n, 15, self.configuration.k_train, 9,
                                generator=generator, device=self.device)
        loss_generator = torch.Generator(device=self.device).manual_seed(self.configuration.seed + 101)
        sde_diag_gen = (torch.Generator(device=self.device).manual_seed(self.configuration.seed + 103)
                        if self.is_sde_meanflow else None)
        _, terms, _, _, _, _ = self.forward_and_compute_loss(
            batch, noise=noise, loss_generator=loss_generator, sde_generator=sde_diag_gen)
        # 只对比两种损失在生成 head 参数上的梯度，不包含主干，也不包含评分任务的梯度。
        # autograd.grad 不写 parameter.grad，cosine<0 说明该次两个方向有冲突。
        distribution_name = "meanflow" if self.is_meanflow else "distill"
        diag_params = (
            self.policy.temporal_memory.parameters()
            if self.configuration.temporal_only
            else self.policy.student_head.parameters()
        )
        metrics = gradient_pair_metrics(terms[distribution_name], terms["trajectory"], diag_params)
        if self.is_meanflow:
            metrics["meanflow_gradient_norm"] = metrics.pop("distill_gradient_norm")
        coefficient = self.configuration.lambda_mf if self.is_meanflow else self.configuration.lambda_distill
        metrics[f"weighted_{distribution_name}_gradient_norm"] = metrics[f"{distribution_name}_gradient_norm"] * coefficient
        metrics["weighted_trajectory_gradient_norm"] = metrics["trajectory_gradient_norm"] * self.configuration.trajectory_weight
        record = {"step": self.progress["global_step"], **metrics}
        self.history["gradient_conflict"].append(record)
        if self.wandb_logger is not None:
            self.wandb_logger.log_gradients(record)

    @torch.no_grad()
    def eval_one_epoch(self, split="val"):
        """固定 Phase 7.10B 集合，用固定的 k_eval 条噪声评价当前生成网络。

        此处是固定诊断集验证，并非全量 40000 条验证集或未见场景测试。
        """
        # eval 固定层行为，no_grad 关闭反向图；torch.func.jvp 的前向模式求导仍可运行，
        # 所以 MeanFlow 验证也能计算 identity loss，不需要对参数 backward。
        self.policy.eval()
        # 所有指标先收集到 CPU，再对完整诊断集计算分位数/比例，避免平均 batch 中位数。
        collected = defaultdict(list)
        loss_sum, fm_dimensions_sum = defaultdict(float), defaultdict(float)
        fm_sum, fm_count, offset = 0., 0, 0
        # 每次重置独立种子，让验证 MFI/FM 与 SDE 管采样可比较，不影响训练序列。
        generator = torch.Generator(device=self.device).manual_seed(self.configuration.seed + 100)
        sde_eval_generator = (torch.Generator(device=self.device).manual_seed(self.configuration.seed + 102)
                              if self.is_sde_meanflow else None)
        # t=1 的生成 noise 则来自磁盘固定样本；与随机时间的分布监督噪声区分。
        validation_task = None
        if self.progress_display is not None:
            validation_task = self.progress_display.start_validation(split, len(self.data.fixed_datasets[split]))
        for batch in self.data.loader(self.data.fixed_datasets[split]):
            batch = batch_to_device(batch, self.device)
            condition = self.condition(batch)
            n = len(condition)
            # offset 与诊断集顺序同步推进，让每条观测每次验证都拿到相同的 K_eval 条噪声。
            noise = self.data.noises[split][offset:offset+n].to(self.device)
            _, terms, _, prediction, costs, teacher_e = self.forward_and_compute_loss(
                batch, condition, noise, loss_generator=generator, sde_generator=sde_eval_generator)
            for key, value in terms.items():
                # 按本 batch 观测数加权，避免最后一个小 batch 与完整 batch 占同样权重。
                # 这里统计 batch 损失的观测加权均值；FM 另按有效 primitive 数加权。
                loss_sum[key] += value.item() * n
            # MeanFlow 与原 AERO 使用同一套真实成本；只有旧方法还额外评估 Teacher。
            teacher_costs = (None if self.is_meanflow else
                             canonical_true_planning_cost(self.policy, self.yopo_loss, teacher_e, batch))
            # AERO 基线按原 head 的预测评分选择；不拿真实成本最优的 AERO 当部署基线。
            if self.reference_aero is not None:
                ref_depth = batch["depth"][:, 0] if batch["depth"].ndim == 5 else batch["depth"]
                if self.reference_aero.image_backbone.cnn.conv1.in_channels == 3:
                    ref_depth = depth_to_log_metric(ref_depth)
                reference_condition = self.reference_aero.extract_condition(ref_depth, batch["state"])
            else:
                reference_condition = condition
            aero_e, aero_scores = self.policy.baseline_from_condition(reference_condition)
            aero_costs = canonical_true_planning_cost(
                self.policy, self.yopo_loss, aero_e, batch,
                vertical_goal_weight=float(getattr(self.configuration, "vertical_goal_weight", 0.0)),
                vertical_goal_deadzone_m=float(getattr(self.configuration, "vertical_goal_deadzone_m", 0.0)))
            fm, fm_details = ((None, {}) if self.is_meanflow else
                              flow_matching_loss(self.policy.flow_head, condition, batch, generator))
            valid_count = int(batch["flow_primitive_valid"].sum())
            # FM reduction 是有效 primitive 均值，因此用有效 primitive 数汇总验证 FM。
            if fm is not None:
                fm_sum += fm.item() * valid_count
                fm_count += valid_count
                for key, value in fm_dimension_losses(fm_details, batch["flow_primitive_valid"]).items():
                    fm_dimensions_sum[key] += value.item() * valid_count
            row = {"c": prediction["c"], "c_safe": prediction["c_safe"],
                   "student_e": prediction["e"], "true_total": costs["total"],
                   "aero_total": aero_costs["total"], "aero_scores": aero_scores,
                   "environment_id": batch["environment_id"], "target": batch["flow_target_params"],
                   "target_mask": batch["flow_target_valid_mask"], "target_weights": batch["flow_target_weights"]}
            if teacher_e is not None:
                row.update(teacher_e=teacher_e, teacher_total=teacher_costs["total"])
            if self.is_sde_meanflow:
                lookahead_op = self.policy.student_head.lookahead_op
                target_phys = self.policy.state_transform.pred_to_endstate_flow(
                    batch["flow_target_params"].clamp(-1.0, 1.0))
                row.update(
                    sde_u=prediction["sde_u"],
                    sde_sigma=prediction["sde_sigma"],
                    achieved_u=lookahead_op.acceleration_at(costs["physical_terminal"], batch["state"]),
                    target_u=lookahead_op.acceleration_at(target_phys, batch["state"]),
                )
            row.update({f"true_{name}": value for name, value in costs["components"].items()})
            for key, value in row.items():
                # 移到 CPU 累积完整诊断集，避免让所有评估结果长期占用 GPU 显存。
                collected[key].append(value.cpu())
            offset += n
            if validation_task is not None:
                self.progress_display.update_validation(validation_task, offset)
        result = evaluate_collected({key: torch.cat(values) for key, values in collected.items()}, self.policy.state_transform,
                                    generator_name="meanflow" if self.is_meanflow else "student")
        result["fm"] = fm_sum / fm_count if fm_count else None
        result["loss"] = {key: value / offset for key, value in loss_sum.items()}
        if self.is_meanflow:
            result.pop("fm")
            result["meanflow"] = result["loss"]["meanflow"]
        else:
            result["loss"]["fm"] = result["fm"]
        result["loss"].update({key: value / fm_count for key, value in fm_dimensions_sum.items()})
        result["observations"] = offset
        self.policy.train()
        if validation_task is not None:
            self.progress_display.finish_validation(validation_task)
        return result

    def evaluate_and_save(self):
        """比较实际选中轨迹的真实成本；启用 EMA 时对 EMA 权重评估并导出（含 BN 重校准）推理快照。"""
        is_best = False
        with self.ema_context(recalibrate_bn=True):
            record = {"step": self.progress["global_step"], "train": self.eval_one_epoch("train"),
                      "val": self.eval_one_epoch("val")}
            # best 规则：默认按选中轨迹真实 J；safety_score_guarded 额外防评分过拟合与乐观偏置反弹。
            selected_true = record["val"]["selection"]["global"]["selection"]["J_selected_true"]["mean"]
            val_score = float(record["val"].get("loss", {}).get("score", 0.0))
            val_err_mean = float(record["val"]["selection"]["global"]["regression"]["error"]["mean"])
            val_sel_safe = float(record["val"]["safety"]["global"]["selected_J_safe"]["mean"])
            if self.configuration.best_selection_metric == "safety_score_guarded":
                selected = selected_true + 0.5 * val_sel_safe + 1.0 * val_score + 0.5 * max(0.0, -val_err_mean)
            else:
                selected = selected_true
            if self.best_selected_cost is None or selected < self.best_selected_cost:
                self.best_selected_cost = selected
                is_best = True
                save_inference_checkpoint(self.run_dir / "best_inference.pt", self)
        self.history["evaluation"].append(record)
        if is_best:
            best_path = self.run_dir / "best.pt"
            self.best_checkpoint = str(best_path.resolve())
            save_checkpoint(best_path, self)
        print(f"[validation step {record['step']}] metric({self.configuration.best_selection_metric})={selected:.6f} "
              f"(J_true={selected_true:.4f}, J_safe={val_sel_safe:.4f}, val_score={val_score:.4f}, "
              f"err_mean={val_err_mean:+.4f}), best={self.best_selected_cost:.6f}", flush=True)
        if self.wandb_logger is not None:
            self.wandb_logger.log_evaluation(record, self.best_selected_cost)
        self.write_metrics()

    def write_metrics(self):
        """把标量历史拆成 JSON；W&B 关闭时仍可离线查看，文件用临时文件原子替换。"""
        atomic_json(self.run_dir / "training_log.json", self.history["training"])
        atomic_json(self.run_dir / "validation_loss_metrics.json", [
            {"step": row["step"], **{split: row[split].get("loss", {}) for split in ("train", "val")}}
            for row in self.history["evaluation"]])
        # flow_metrics 文件名沿用旧接口；MeanFlow 中内容是 meanflow 分布指标，无 Teacher。
        mappings = {"flow_metrics.json": "distribution", "planning_metrics.json": "planning",
                    "selection_metrics.json": "selection", "safety_metrics.json": "safety"}
        for filename, field in mappings.items():
            rows = [{"step": row["step"], **{split: row[split][field] for split in ("train", "val")}}
                    for row in self.history["evaluation"]]
            if field == "distribution":
                for target, source in zip(rows, self.history["evaluation"]):
                    name = "meanflow" if self.is_meanflow else "fm"
                    target[name] = {split: source[split][name] for split in ("train", "val")}
            atomic_json(self.run_dir / filename, rows)
        atomic_json(self.run_dir / "cost_metrics.json", [
            {"step": row["step"], **{split: {
                key: row[split]["selection"]["global"][key] for key in ("regression", "ranking")}
                for split in ("train", "val")}} for row in self.history["evaluation"]])
        cosine = [row["cosine"] for row in self.history["gradient_conflict"] if row["cosine"] is not None]
        atomic_json(self.run_dir / "gradient_conflict_metrics.json", {
            "scope": ("MeanFlow identity vs trajectory" if self.is_meanflow else "Student distillation vs trajectory")
                     + "; statistics across diagnostic updates",
            "history": self.history["gradient_conflict"], "cosine": summary(cosine),
            "fraction_cosine_negative": sum(value < 0 for value in cosine) / len(cosine) if cosine else None})

    def train_one_epoch(self):
        """从当前 epoch/offset 继续读取；每完整训练 20 轮保存一次 epochN.pth。"""
        epoch = self.progress["epoch"]
        epoch_started = time.monotonic()
        # 显示进度以 batch 为单位，断点 offset 以观测为单位，因此这里要除 batch_size。
        epoch_step = math.ceil(self.progress["offset"] / self.configuration.batch_size)
        if self.progress_display is not None:
            self.progress_display.start_epoch(
                epoch + 1, self.configuration.epochs,
                math.ceil(len(self.data.train_dataset) / self.configuration.batch_size), epoch_step)
        for batch in self.data.train_loader(epoch, self.progress["offset"]):
            record = self.train_batch(batch)
            # 用真实已完成 batch 大小记账；只有 train_batch 成功返回才推进数据位置。
            self.progress["offset"] += len(batch["depth"])
            # 用实际 batch 大小推进，drop_last=False 的最后一个小 batch 也不能丢。
            if self.progress["offset"] == len(self.data.train_dataset):
                self.progress["epoch"] += 1
                self.progress["offset"] = 0
            # 逐步日志保留原始标量；不要把这份完整历史误认为只保存最新一次结果。
            self.history["training"].append(record)
            step = self.progress["global_step"]
            if self.wandb_logger is not None:
                self.wandb_logger.log_training(record, len(batch["depth"]), {
                    "epoch": epoch + 1,
                    **({"meanflow_updates": self.progress["meanflow_updates"]} if self.is_meanflow else
                       {"fm_updates": self.progress["fm_updates"]}),
                    "student_updates": self.progress["student_updates"],
                    **({"lr/flow": self.optimizer_flow.param_groups[0]["lr"]} if self.optimizer_flow is not None else {}),
                    "lr/student": self.optimizer_student.param_groups[0]["lr"],
                    **({"lr/backbone": self.optimizer_student.param_groups[1]["lr"]}
                       if len(self.optimizer_student.param_groups) > 1 else {})})
            if step % self.configuration.log_interval == 0:
                extra = (f" sde_drift={record['sde_drift']:.4f} sde_diff={record['sde_diff']:.4f} "
                         f"follow_mae={record['sde_follow_mae_mps2']:.3f} sig={record['sde_sigma_mean']:.3f}"
                         if self.is_sde_meanflow else "")
                print((f"[step {step}] MeanFlow={record['meanflow']:.5f} " if self.is_meanflow else
                       f"[step {step}] FM={record['fm']} distill={record['distill']:.5f} ") +
                      f"trajectory={record['trajectory']:.5f} score={record['score']:.5f}{extra}", flush=True)
            if step % self.configuration.gradient_interval == 0:
                self.gradient_diagnostics()
            # 取模为 0 表示到达固定步数间隔；可能在一个 epoch 内验证多次。
            if step % self.configuration.eval_interval == 0:
                self.evaluate_and_save()
            # 当前此间隔仅触发日志落盘，下面 step_*.pt 保存语句已注释掉。
            if step % self.configuration.save_interval == 0:
                self.write_metrics()
                # 暂停周期 step 快照以节省磁盘；仍保留 epoch、best 和 final 快照。
                # save_checkpoint(self.run_dir / f"step_{step:07d}.pt", self)
            # 只有刚好读完当前 epoch 且轮数是 20 的倍数才保存；两个条件缺一不可。
            if self.progress["epoch"] == epoch + 1 and (epoch + 1) % 20 == 0:
                # 仅保存 epoch20/40/60...；中途截断不保存未完成轮次的快照。
                save_checkpoint(self.run_dir / f"epoch{epoch + 1}.pth", self)
                with self.ema_context(recalibrate_bn=True):
                    save_inference_checkpoint(self.run_dir / f"epoch{epoch + 1}_inference.pt", self)
            epoch_step += 1
            if self.progress_display is not None:
                self.progress_display.update_training(step, epoch_step)
            if self.configuration.max_updates and step >= self.configuration.max_updates:
                # max_updates 是全局总步数上限；resume 时不是“再训练这么多步”。
                break
        if self.progress_display is not None:
            self.progress_display.finish_epoch()
        completed = self.progress["epoch"] == epoch + 1
        print(f"Epoch {epoch + 1}/{self.configuration.epochs} "
              f"{'完成' if completed else '本次停止（未完成此轮）'} | "
              f"本次该轮用时 {time.monotonic() - epoch_started:.1f}s | "
              f"global step={self.progress['global_step']}", flush=True)

    def train(self, resume=None):
        """异常退出也关闭 W&B；训练本身与 JSON 审计逻辑由 _train_run 管理。"""
        self.wandb_logger = None
        exit_code = 1
        try:
            with AeroFlowProgress(enabled=self.configuration.progress_bar) as display:
                self.progress_display = display
                self._train_run(resume)
                exit_code = 0
        finally:
            self.progress_display = None
            if self.wandb_logger is not None:
                self.wandb_logger.finish(exit_code=exit_code)

    def _train_run(self, resume=None):
        """正式数据构建、身份校验、初始化、epoch 训练、评估与审计。"""
        # 训练报找不到 diagnostic_manifest.json 时会停在这里；还没进入 batch 更新循环。
        if resume and self.configuration.init_checkpoint:
            raise ValueError("resume and init_checkpoint cannot be used together")
        self.data = (
            AeroFlowSequenceData(self.configuration)
            if self.configuration.sequence_dataset_dir
            else AeroFlowData(self.configuration)
        )
        self.identity = self.data.identity
        if self.initialization_source:
            required_keys = (
                ("aero_checkpoint_sha256",)
                if self.configuration.sequence_dataset_dir
                else ("aero_checkpoint_sha256", "target_v2_generation_fingerprint_sha256", "target_v2_manifest_sha256")
            )
            for key in required_keys:
                if self.initialization_source["identity"].get(key) != self.identity.get(key):
                    raise ValueError(f"Initialization dataset identity mismatch: {key}")
        # 先记录缓存清单，结束时对照检查输入目录是否被训练意外修改。
        inventory_before = cache_inventory(self.configuration.path("cache_dir"))
        self.run_dir = create_run_directory(self.configuration)
        print(f"{'AERO-MeanFlow' if self.is_meanflow else 'AERO-Flow'} checkpoints and logs: {self.run_dir}", flush=True)
        source = None
        if resume:
            # 恢复时网络、Adam、专用 RNG、样本 offset 都来自 checkpoint；
            # 新 run 使用新编号与新的 W&B run，但横轴延续旧 global_step。
            # 新快照恢复数值训练状态，诊断日志从本次运行重新记录；旧含 history 文件仍兼容。
            load_checkpoint(resume, self)
            if self.best_checkpoint:
                old_best = Path(self.best_checkpoint)
                if not old_best.is_file():
                    raise FileNotFoundError(f"Resume needs the previous best checkpoint: {old_best}")
                # 兼容旧 best_step 引用，但新目录不再生成这种历史文件。
                new_best = self.run_dir / "best.pt"
                copy_checkpoint(old_best, new_best)
                # 可能恢复的是 best 之后的普通快照，必须导出旧 best 而非当前恢复模型。
                export_inference_checkpoint(new_best, self.run_dir / "best_inference.pt")
                self.best_checkpoint = str(new_best.resolve())
        # warm_start 仅旧路径可用；MeanFlow 配置校验已禁止这一 Teacher 初始化方式。
        elif self.configuration.initialization == "warm_start":
            source = load_fm_teacher(self.policy, self.configuration.path("flow_checkpoint"), self.identity)
        atomic_json(self.run_dir / "configuration.json", self.configuration.to_dict())
        atomic_json(self.run_dir / "parameters.json", {
            "method": self.configuration.method, "has_teacher": not self.is_meanflow,
            "trainable": [name for name, p in self.policy.named_parameters() if p.requires_grad],
            "frozen_aero_sha256": self.frozen_sha256, "teacher_initialization": source,
            "frozen_scope": sorted(self.policy.frozen_aero_state()),
            "backbone_mode": self.configuration.backbone_mode,
            "reference_aero_sha256": self.reference_aero_sha256,
            "initialization_source": self.initialization_source,
            "history_scope": self.history_scope, "resume_source": str(resume) if resume else None,
            "student_initialization": "resume" if resume else "checkpoint" if self.initialization_source else "random",
            "cost_semantics": "c predicts weighted total; c_safe is auxiliary, never added to c"})
        started = time.monotonic()
        status = "failed"
        # 每次新目录/续训对应新的 W&B run，横轴继续使用 checkpoint 的 global_step。
        self.wandb_logger = AeroFlowWandbLogger(
            self.configuration, self.run_dir, self.identity, resume, self.progress["global_step"])
        steps_per_epoch = math.ceil(len(self.data.train_dataset) / self.configuration.batch_size)
        total_steps = steps_per_epoch * self.configuration.epochs
        if self.configuration.max_updates:
            total_steps = min(total_steps, self.configuration.max_updates)
        self.total_lr_steps = total_steps
        if self.progress_display is not None:
            self.progress_display.prepare_training(max(total_steps, self.progress["global_step"]),
                                                    self.progress["global_step"])
        try:
            # step=0 先建立随机模型基线并保存；这段数据/地图/验证耗时不算训练条的速度。
            # 训练循环前先做一次固定验证，所以刚启动时可能很久看不到 training step 增长。
            self.evaluate_and_save()
            save_checkpoint(self.run_dir / ("resume_start.pt" if resume else "update_0.pt"), self)
            if self.progress_display is not None:
                self.progress_display.start_training()
            while self.progress["epoch"] < self.configuration.epochs:
                if self.configuration.max_updates and self.progress["global_step"] >= self.configuration.max_updates:
                    break
                self.train_one_epoch()
            if self.history["evaluation"][-1]["step"] != self.progress["global_step"]:
                # 结束步不一定整除 eval_interval，最后再验证一次才可判断最终模型。
                self.evaluate_and_save()
            # final 表示本次运行结束时的状态，不保证优于 best；max_updates 截断也会写 final。
            save_checkpoint(self.run_dir / "final.pt", self)
            with self.ema_context(recalibrate_bn=True):
                save_inference_checkpoint(self.run_dir / "final_inference.pt", self)
            status = "complete" if self.progress["epoch"] >= self.configuration.epochs else "bounded_run_complete"
        finally:
            # 无论训练是否成功都尽量落盘诊断并审计输入；失败不会保存为一个成功的 final。
            self.write_metrics()
            frozen_unchanged = state_sha256(self.policy.frozen_aero_state()) == self.frozen_sha256
            reference = self.reference_aero if self.reference_aero is not None else self.policy.aero
            reference_unchanged = state_sha256(reference.state_dict()) == self.reference_aero_sha256
            cache_unchanged = cache_inventory(self.configuration.path("cache_dir")) == inventory_before
            self.wandb_logger.update_summary({
                "status": status, "final_step": self.progress["global_step"],
                "best_selected_true_cost": self.best_selected_cost, "best_checkpoint": self.best_checkpoint,
                "frozen_aero_unchanged": frozen_unchanged, "target_v2_inventory_unchanged": cache_unchanged,
                "reference_aero_unchanged": reference_unchanged, "backbone_mode": self.configuration.backbone_mode,
                "elapsed_seconds": time.monotonic() - started})
            atomic_json(self.run_dir / "run_summary.json", {
                "status": status, "progress": self.progress, "elapsed_seconds": time.monotonic() - started,
                "run_dir": str(self.run_dir.resolve()),
                "device": str(self.device), "torch_version": str(torch.__version__),
                "cuda_device": torch.cuda.get_device_name(self.device) if self.device.type == "cuda" else None,
                "best_selected_true_cost": self.best_selected_cost, "best_checkpoint": self.best_checkpoint,
                "method": self.configuration.method,
                "best_rule": "minimum fixed-validation mean generated candidate selected true cost",
                "safety_distribution_gates": "reported, no uncalibrated hard thresholds applied",
                "validation_scope": "fixed Phase 7.10B: train 400 / val 200; not unseen-scene test",
                "frozen_aero_unchanged": frozen_unchanged, "target_v2_inventory_unchanged": cache_unchanged,
                "frozen_aero_scope": "untrained parameters and all buffers",
                "reference_aero_unchanged": reference_unchanged, "backbone_mode": self.configuration.backbone_mode,
                "initialization_source": self.initialization_source,
                "history_scope": self.history_scope,
                "identity": self.identity, "resume_source": str(resume) if resume else None})
            if not frozen_unchanged or not reference_unchanged or not cache_unchanged:
                raise RuntimeError("Frozen AERO / Target V2 integrity audit failed")
