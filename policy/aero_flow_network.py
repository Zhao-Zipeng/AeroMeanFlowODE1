"""AERO 表征 + 可切换生成策略：distill 双 head 或 meanflow 单 head。

method=meanflow 时不创建 flow_head；student_head 名称仅为兼容现有 e/c 推理接口，
实际模块为 AeroMeanFlowHead，直接通过 MeanFlow identity 和轨迹/评分损失训练。

约定 B=观测数，P=15=3*5，K=每个 primitive 的噪声样本数，D=9。
MeanFlow 只有一个新 head；旧 distill 分支的两个 head 参数独立。
在线调用 inference；MeanFlow 训练直接复用 condition 调用 head.terminal 和 head.forward。
"""

import torch
from torch import nn
from torch.nn import functional as F

from config.config import cfg
from policy.flow_checkpoint import load_aero_checkpoint
from policy.models.aero_flow_head import AeroFlowStudentHead
from policy.models.depth_representation import (
    EdgeAwareAuxDecoder,
    MultiScaleDepthFusion,
    SpatialContextEncoder,
    depth_to_log_metric,
    upgrade_conv1_to_3ch,
)
from policy.models.flow_head import PrimitiveFlowGenerator
from policy.models.meanflow_head import AeroMeanFlowHead
from policy.models.sde_meanflow_head import AeroSDEMeanFlowHead
from policy.models.temporal_memory import PoseAwareTemporalMemory


def extract_representation_kwargs(configuration):
    """从配置对象或字典中提取 AeroDualFlow 表征层参数（兼容旧单帧线性深度配置）。"""
    getter = configuration.get if isinstance(configuration, dict) else lambda k, d=None: getattr(configuration, k, d)
    return {
        "depth_input_mode": str(getter("depth_input_mode", "linear")),
        "temporal_frames": int(getter("temporal_frames", 1)),
        "temporal_num_heads": int(getter("temporal_num_heads", 4)),
        "temporal_attention_mode": str(getter("temporal_attention_mode", "pixel")),
        "lambda_edge_aux": float(getter("lambda_edge_aux", 0.0)),
        "use_multiscale_depth": bool(getter("use_multiscale_depth", False)),
        "use_spatial_context": bool(getter("use_spatial_context", False)),
        "backbone_train_bn": bool(getter("backbone_train_bn", False)),
    }


def extract_sde_kwargs(configuration):
    """从配置对象或字典中提取构建 AeroSDEMeanFlowHead 所需的架构参数。"""
    getter = configuration.get if isinstance(configuration, dict) else lambda k, d=None: getattr(configuration, k, d)
    return {
        "sde_hidden_dim": int(getter("sde_hidden_dim", 128)),
        "sde_lookahead_dt": float(getter("sde_lookahead_dt", 0.10)),
        "sde_rho": float(getter("sde_rho", 1.0)),
        "sde_sigma_init": float(getter("sde_sigma_init", 1.0)),
        "sde_gain_min": float(getter("sde_gain_min", 0.1)),
        "sde_gain_max": float(getter("sde_gain_max", 3.0)),
        "sde_diffusion_mode": str(getter("sde_diffusion_mode", "learned")),
        "sde_terminal_mode": str(getter("sde_terminal_mode", "jvp")),
        "decoupled_critic": bool(getter("decoupled_critic", False)),
        "critic_dropout": float(getter("critic_dropout", 0.0)),
        "output_bound_mode": str(getter("output_bound_mode", "none")),
        "output_bound_margin": float(getter("output_bound_margin", 0.80)),
    }


class AeroFlowNetwork(nn.Module):
    """完整策略容器；distill 部署不执行 Teacher，meanflow 则根本不包含 Teacher。"""
    def __init__(self, aero, student_hidden_dim=256, method="distill", meanflow_time_embed_dim=64,
                 sde_kwargs=None, depth_input_mode="linear", temporal_frames=1,
                 temporal_num_heads=4, temporal_attention_mode="pixel", lambda_edge_aux=0.0,
                 use_multiscale_depth=False, use_spatial_context=False, backbone_train_bn=False):
        super().__init__()
        if getattr(aero, "use_flow_matching", False):
            raise ValueError("aero must be the deterministic baseline, without old Flow/Cost heads")
        if depth_input_mode not in ("linear", "log_metric"):
            raise ValueError("depth_input_mode must be linear or log_metric")
        if temporal_frames < 1:
            raise ValueError("temporal_frames must be >= 1")
        # 默认冻结以兼容历史权重；trainer 按实验配置选择可训练的表征层。
        self.aero = aero.requires_grad_(False).eval()
        self.backbone_mode = "frozen"
        self.backbone_train_bn = bool(backbone_train_bn)
        self.depth_input_mode = depth_input_mode
        self.temporal_frames = int(temporal_frames)
        self.temporal_num_heads = int(temporal_num_heads)
        self.use_multiscale_depth = bool(use_multiscale_depth)
        self.use_spatial_context = bool(use_spatial_context)
        self.base_aero_sha256 = None
        if self.depth_input_mode == "log_metric":
            if self.aero.image_backbone.cnn.conv1.in_channels == 1:
                from policy.aero_flow_checkpoint import state_sha256
                self.base_aero_sha256 = state_sha256(self.aero.state_dict())
            self.aero.image_backbone.cnn.conv1 = upgrade_conv1_to_3ch(self.aero.image_backbone.cnn.conv1)
        depth_channels = self.aero.image_backbone.cnn.output_layer.out_channels
        self.multiscale_fusion = (
            MultiScaleDepthFusion(layer2_channels=128, layer3_channels=256, out_channels=depth_channels)
            if self.use_multiscale_depth else None
        )
        self.temporal_memory = (
            PoseAwareTemporalMemory(depth_channels, self.temporal_num_heads,
                                    attention_mode=temporal_attention_mode)
            if self.temporal_frames > 1 else None
        )
        self.edge_aux_decoder = (
            EdgeAwareAuxDecoder(depth_channels) if float(lambda_edge_aux) > 0.0 else None
        )
        # condition = state(9) + image backbone 输出；可选经 SpatialContextEncoder 做跨格交互。
        condition_dim = depth_channels + 9
        self.spatial_context = (
            SpatialContextEncoder(channels=condition_dim) if self.use_spatial_context else None
        )
        if method not in ("distill", "meanflow", "sde_meanflow"):
            raise ValueError("Unknown generation method")
        self.method = method
        # 提前 return 意味着后面的 FM Teacher 根本不会构建，而非构建后冻结。
        if method == "meanflow":
            self.student_head = AeroMeanFlowHead(condition_dim, student_hidden_dim, meanflow_time_embed_dim)
            return
        if method == "sde_meanflow":
            self.student_head = AeroSDEMeanFlowHead(
                condition_dim, student_hidden_dim, meanflow_time_embed_dim, **(sde_kwargs or {}))
            return
        self.flow_head = PrimitiveFlowGenerator(
            condition_dim, int(cfg["flow"]["hidden_dim"]),
            int(cfg["flow"]["time_embed_dim"]), int(cfg["flow"]["primitive_embed_dim"]))
        # Teacher 与 Student 仅使用相同的 primitive 几何数值，两个 head 的可训练权重相互独立。
        self.student_head = AeroFlowStudentHead(
            condition_dim, self.flow_head.primitive_geometry, student_hidden_dim)

    @classmethod
    def from_aero_checkpoint(cls, path, device="cpu", student_hidden_dim=256,
                             method="distill", meanflow_time_embed_dim=64, sde_kwargs=None,
                             depth_input_mode="linear", temporal_frames=1,
                             temporal_num_heads=4, temporal_attention_mode="pixel",
                             lambda_edge_aux=0.0, use_multiscale_depth=False,
                             use_spatial_context=False, backbone_train_bn=False):
        """新训练：严格加载原 AERO，再按 method 构建新 head；MeanFlow e 末层零初始化。"""
        aero = load_aero_checkpoint(path, torch.device(device), use_flow_matching=False)
        return cls(
            aero, student_hidden_dim, method, meanflow_time_embed_dim, sde_kwargs=sde_kwargs,
            depth_input_mode=depth_input_mode, temporal_frames=temporal_frames,
            temporal_num_heads=temporal_num_heads,
            temporal_attention_mode=temporal_attention_mode,
            lambda_edge_aux=lambda_edge_aux,
            use_multiscale_depth=use_multiscale_depth,
            use_spatial_context=use_spatial_context,
            backbone_train_bn=backbone_train_bn,
        ).to(device)

    @classmethod
    def from_checkpoint(cls, path, device="cpu"):
        """加载精简推理权重或旧完整快照，无需原 AERO/Phase checkpoint 或数据集。"""
        import json
        from policy.aero_flow_checkpoint import ALL_FORMATS, artifact_method, safe_load
        from policy.yopo_network_moe import YopoNetworkMoEV2
        artifact = safe_load(path)
        if artifact.get("format") not in ALL_FORMATS:
            raise ValueError("Expected an AERO-Flow e/c Student checkpoint")
        # 权重一致还不够：角度、距离、轨迹时长等解码尺度也必须与训练时一致。
        if artifact["runtime_configuration"] != json.loads(json.dumps(cfg._data)):
            raise ValueError("Inference requires the checkpoint's original traj_opt configuration")
        state = artifact["policy"]
        # 从保存的张量形状恢复原 MoE 架构，不依赖可能已改变的原入口默认参数。
        experts, fusion_hidden = state["aero.fusion_moe.router.router.1.weight"].shape[:2]
        hidden = state["aero.image_backbone.cnn.output_layer.weight"].shape[0]
        aero = YopoNetworkMoEV2(hidden_state=hidden, num_experts=experts,
                               fusion_hidden_dim=fusion_hidden, use_flow_matching=False)
        # 从文件格式还原方法，再还原 head 宽度/时间维度，避免把旧 Student 当作 MeanFlow 加载。
        method = artifact_method(artifact)
        sde_kwargs = extract_sde_kwargs(artifact["configuration"]) if method == "sde_meanflow" else None
        rep_kwargs = extract_representation_kwargs(artifact["configuration"])
        if ("temporal_attention_mode" not in artifact["configuration"]
                and "temporal_memory.spatial_pos_embed" in state):
            rep_kwargs["temporal_attention_mode"] = "spatiotemporal"
        # 推理权重不携带 edge_aux_decoder；仅在加载含辅助头的训练完整快照时重建以保持 strict=True。
        has_edge_aux = any(k.startswith("edge_aux_decoder.") for k in state)
        rep_kwargs["lambda_edge_aux"] = 1.0 if has_edge_aux else 0.0
        policy = cls(aero, artifact["configuration"]["student_hidden_dim"],
                     method, artifact["configuration"].get("meanflow_time_embed_dim", 64),
                     sde_kwargs=sde_kwargs, **rep_kwargs)
        policy.configure_backbone(artifact["configuration"].get("backbone_mode", "frozen"))
        # strict=True 要求所有键和形状匹配，不允许漏加载某个分支后悄悄使用随机参数。
        policy.load_state_dict(state, strict=True)
        return policy.to(device).requires_grad_(False).eval()

    @property
    def state_transform(self):
        """统一使用原 AERO 的 lattice 解码，避免 Teacher/Student 各维护一套坐标。"""
        return self.aero.state_transform

    def configure_backbone(self, mode="frozen"):
        """选择生成损失可更新的表征层；旧 yopo_head 始终作为冻结参考输出头。"""
        if mode not in ("frozen", "partial", "full"):
            raise ValueError("backbone_mode must be frozen, partial or full")
        self.aero.requires_grad_(False)
        if mode == "partial":
            self.aero.image_backbone.cnn.layer4.requires_grad_(True)
            self.aero.image_backbone.cnn.output_layer.requires_grad_(True)
            self.aero.fusion_moe.requires_grad_(True)
        elif mode == "full":
            self.aero.image_backbone.requires_grad_(True)
            self.aero.fusion_moe.requires_grad_(True)
        self.backbone_mode = mode
        self._apply_aero_train_mode(self.training)
        return self

    def _apply_aero_train_mode(self, mode=True):
        """控制 AERO 子模块 BN/Dropout 模式；backbone_train_bn=True 时允许可训练视觉层更新 BN 统计量。"""
        self.aero.eval()
        if mode and self.backbone_train_bn:
            if self.backbone_mode == "full":
                self.aero.image_backbone.train(True)
            elif self.backbone_mode == "partial":
                self.aero.image_backbone.cnn.layer4.train(True)

    def frozen_aero_state(self, state=None):
        """未训练的参数及冻结层的 buffers；当 backbone_train_bn=True 时排除可训练 BN 的运行统计。"""
        trainable = {name for name, parameter in self.aero.named_parameters() if parameter.requires_grad}
        trainable_prefixes = set()
        if self.backbone_train_bn:
            for name in trainable:
                prefix = name.rsplit(".", 1)[0] if "." in name else ""
                if prefix:
                    trainable_prefixes.add(prefix)
        state = self.aero.state_dict() if state is None else state
        frozen = {}
        for name, value in state.items():
            if name in trainable:
                continue
            prefix = name.rsplit(".", 1)[0] if "." in name else ""
            if prefix and prefix in trainable_prefixes:
                continue
            frozen[name] = value
        return frozen

    def train(self, mode=True):
        """默认固定 BN/Dropout；backbone_train_bn=True 且训练期允许可训练视觉层自适应新深度分布。"""
        super().train(mode)
        self._apply_aero_train_mode(mode)
        return self

    def encode_single_frame(self, depth):
        """单帧深度编码 [B,1,96,160] -> [B,C,3,5]，支持 Log-Metric 变换与多尺度细杆特征回流。"""
        x = depth_to_log_metric(depth) if self.depth_input_mode == "log_metric" else depth
        if self.multiscale_fusion is None:
            return self.aero.image_backbone(x)
        cnn = self.aero.image_backbone.cnn
        h = cnn.relu(cnn.bn1(cnn.conv1(x)))
        h = cnn.layer1(h)
        f2 = cnn.layer2(h)
        f3 = cnn.layer3(f2)
        f4 = cnn.layer4(f3)
        base = cnn.output_layer(f4)
        return base + self.multiscale_fusion(f2, f3)

    def condition_from_depth_feature(self, depth_feature, state):
        """将视觉特征 [B,C,3,5] 与物理状态 [B,9] 经 MoE 与可选空间自注意力融合为条件特征 [B,C+9,3,5]。"""
        obs = state
        if obs.ndim == 2:
            obs = self.state_transform.prepare_input(self.state_transform.normalize_obs(obs.clone()))
        obs_feature = self.aero.state_backbone(obs)
        if obs_feature.dim() == 2:
            h, w = depth_feature.shape[2], depth_feature.shape[3]
            obs_feature = obs_feature.unsqueeze(-1).unsqueeze(-1).expand(-1, -1, h, w)
        fused = self.aero.fusion_moe(torch.cat((obs_feature, depth_feature), dim=1))
        if self.spatial_context is not None:
            fused = self.spatial_context(fused)
        return fused

    def extract_condition(self, depth, state, rel_pose=None, temporal_valid_mask=None,
                          return_depth_feature=False):
        """提取融合条件特征 [B,C+9,3,5]；支持单帧 [B,1,96,160] 与多帧 [B,T,1,96,160]。"""
        if self.temporal_memory is not None and depth.ndim == 5:
            bsz, steps, ch, h, w = depth.shape
            frame_feats = self.encode_single_frame(depth.reshape(bsz * steps, ch, h, w))
            frame_feats = frame_feats.reshape(bsz, steps, *frame_feats.shape[1:])
            current_feat = frame_feats[:, 0]
            if rel_pose is None:
                raise ValueError("Multi-frame temporal_memory requires rel_pose [B, T, 10]")
            depth_feature = self.temporal_memory(frame_feats, rel_pose, temporal_valid_mask)
        else:
            if self.temporal_memory is not None:
                raise ValueError("Multi-frame policy requires 5D depth [B, T, 1, H, W]")
            depth_feature = self.encode_single_frame(depth)
            current_feat = depth_feature
        condition = self.condition_from_depth_feature(depth_feature, state)
        return (condition, current_feat) if return_depth_feature else condition

    @torch.no_grad()
    def teacher_terminal(self, condition, noise, num_steps=4):
        """Teacher 采样只提供蒸馏目标，不建立多步 Euler 的反向图。"""
        # noise 的第 2 维就是 K；同一份 noise 还会交给 Student，保证一一配对蒸馏。
        # no_grad/detach 使 Teacher 输出成为固定标签，Student backward 不穿过 Euler 积分。
        if self.method != "distill":
            raise RuntimeError("MeanFlow has no Teacher")
        return self.flow_head.sample(condition, noise.shape[2], num_steps, noise).detach()

    @torch.no_grad()
    def baseline_from_condition(self, condition):
        """原确定性 AERO：每个 primitive 只有一个终端，用自己的 c 选基线轨迹。"""
        output = self.aero.yopo_head(condition)
        # 原 head 的前 9 个通道是终端参数，第 10 个通道是成本。
        # reshape 后补出 K=1 维，便于与 Student 共用候选代价评估函数。
        e = output[:, :9].tanh().flatten(2).transpose(1, 2).unsqueeze(2)
        c = F.softplus(output[:, 9]).flatten(1)
        return e, c

    def forward(self, depth, state, num_samples=8, noise=None, sde_noise=None, deterministic_sde=False,
                rel_pose=None, temporal_valid_mask=None):
        """返回全部生成候选，不做轨迹解码；显式 noise 时以它的 K 为准。

        返回 e [B,15,K,9]、c/c_safe [B,15,K]。不传 noise 则每次重新抽样；
        对比两次输出时应传相同 noise，不能把随机采样差异误判成网络不确定性。
        """
        # 这里的特征网格有 15 个位置，每个位置有 C 个通道；不是输入只有 15 维。
        condition = self.extract_condition(depth, state, rel_pose=rel_pose,
                                           temporal_valid_mask=temporal_valid_mask)
        return self.forward_from_condition(condition, state, num_samples=num_samples,
                                           noise=noise, sde_noise=sde_noise,
                                           deterministic_sde=deterministic_sde)

    def forward_from_condition(self, condition, state, num_samples=8, noise=None,
                               sde_noise=None, deterministic_sde=False):
        """从已提取的融合条件特征 [B,C+9,3,5] 直接前向生成候选（供在线 FIFO 缓存复用）。"""
        if noise is None:
            if not isinstance(num_samples, int) or isinstance(num_samples, bool) or num_samples < 1:
                raise ValueError("num_samples must be a positive integer")
            noise = torch.randn(len(condition), 15, num_samples, 9, device=condition.device,
                                dtype=condition.dtype)
        if self.method == "sde_meanflow":
            return self.student_head(
                condition, noise, a0=state[:, 3:6], v0=state[:, :3], sde_noise=sde_noise,
                deterministic_sde=deterministic_sde)
        return self.student_head(condition, noise)

    @torch.no_grad()
    def inference(self, depth, state, num_samples=8, noise=None, sde_noise=None, deterministic_sde=False,
                  rel_pose=None, temporal_valid_mask=None, safety_cost_weight=0.0,
                  vertical_penalty_weight=0.0, world_pos=None, rotation_wc=None, goal_z=None):
        """在线路径不调用 Teacher、ESDF、EdgeAwareAuxDecoder 或 YOPOLoss；支持可选保守安全/高度偏置选优。"""
        prediction = self(depth, state, num_samples, noise,
                          sde_noise=sde_noise, deterministic_sde=deterministic_sde,
                          rel_pose=rel_pose, temporal_valid_mask=temporal_valid_mask)
        return self.select_from_prediction(
            prediction,
            safety_cost_weight=safety_cost_weight,
            vertical_penalty_weight=vertical_penalty_weight,
            world_pos=world_pos,
            rotation_wc=rotation_wc,
            goal_z=goal_z,
        )

    @torch.no_grad()
    def select_from_prediction(self, prediction, safety_cost_weight=0.0,
                               vertical_penalty_weight=0.0, world_pos=None,
                               rotation_wc=None, goal_z=None):
        """从候选输出字典中选择最小成本全局最优轨迹终端（默认两项权重为 0，与原 argmin c 完全一致）。"""
        e, c = prediction["e"], prediction["c"]
        physical = self.state_transform.pred_to_endstate_flow(e.clamp(-1, 1))
        score = c
        if float(safety_cost_weight) != 0.0:
            score = score + float(safety_cost_weight) * prediction["c_safe"]
        if float(vertical_penalty_weight) != 0.0:
            if world_pos is not None and rotation_wc is not None and goal_z is not None:
                rot = torch.as_tensor(rotation_wc, device=e.device, dtype=e.dtype)
                term_z_world = float(world_pos[2]) + (physical[..., :3] * rot[2]).sum(dim=-1)
                z_dev = (term_z_world - float(goal_z)).abs()
            else:
                z_dev = physical[..., 2].abs()
            score = score + float(vertical_penalty_weight) * z_dev
        index = score.flatten(1).argmin(-1)
        batch_index = torch.arange(len(e), device=e.device)
        return {**prediction, "selected_index": index,
                "primitive_index": index // e.shape[2], "sample_index": index % e.shape[2],
                "selected_e": e.flatten(1, 2)[batch_index, index].clamp(-1, 1),
                "selected_terminal": physical.flatten(1, 2)[batch_index, index],
                "selected_cost": c.flatten(1)[batch_index, index],
                "selection_score": score.flatten(1)[batch_index, index]}
