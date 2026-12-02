"""
YOPO Network with MoE - 渐进式融入示例
展示如何在现有架构中融入MoE
"""
import torch
from torch import nn
from policy.models.backbone import YopoBackbone
from policy.models.head import YopoHead
from policy.models.moe_head import YopoMoEHead, YopoMoEFusionBlock
from policy.models.flow_head import PrimitiveFlowGenerator
from policy.models.candidate_cost_head import CandidateCostHead
from policy.state_transform import *


def _ensure_spatial_obs(obs_feature: torch.Tensor, depth_feature: torch.Tensor) -> torch.Tensor:
    """
    Ensure obs feature has spatial dimensions aligned with depth feature.
    """
    if obs_feature.dim() == 2:
        H, W = depth_feature.shape[2], depth_feature.shape[3]
        obs_feature = obs_feature.unsqueeze(-1).unsqueeze(-1).expand(-1, -1, H, W)
    return obs_feature


class YopoNetworkMoE(nn.Module):
    """
    策略一：在Head部分使用MoE
    保持backbone不变，只替换head
    """
    def __init__(
            self,
            observation_dim=9,
            output_dim=10,
            hidden_state=64,
            num_experts=4,
            k_experts=2,
            use_moe=True,
    ):
        super(YopoNetworkMoE, self).__init__()
        self.state_transform = StateTransform()
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        
        self.image_backbone = YopoBackbone(hidden_state)
        self.state_backbone = nn.Sequential()
        
        # 使用MoE Head或普通Head
        if use_moe:
            self.yopo_head = YopoMoEHead(
                input_dim=hidden_state + observation_dim,
                output_dim=output_dim,
                num_experts=num_experts,
                k=k_experts,
            )
        else:
            # 回退到原始Head
            from policy.models.head import YopoHead
            self.yopo_head = YopoHead(hidden_state + observation_dim, output_dim)

    def forward(self, depth: torch.Tensor, obs: torch.Tensor, return_gates=False) -> torch.Tensor:
        """
            forward propagation of neural network
        """
        depth_feature = self.image_backbone(depth)
        obs_feature = self.state_backbone(obs)
        obs_feature = _ensure_spatial_obs(obs_feature, depth_feature)
        input_tensor = torch.cat((obs_feature, depth_feature), 1)
        
        if return_gates and hasattr(self.yopo_head, 'forward') and 'return_gates' in self.yopo_head.forward.__code__.co_varnames:
            output, gates = self.yopo_head(input_tensor, return_gates=True)
        else:
            output = self.yopo_head(input_tensor)
            gates = None
        
        endstate = torch.tanh(output[:, :9])  # [batch, 9, vertical_num, horizon_num]
        score = torch.nn.functional.softplus(output[:, 9])  # [batch, vertical_num, horizon_num]
        
        if return_gates:
            return endstate, score, gates
        return endstate, score

    def inference(self, depth: torch.Tensor, obs: torch.Tensor) -> torch.Tensor:
        """
            For network training:
            (1) normalize the input state and transform to primitive frame
            (2) forward propagation
            (3) convert the prediction to endstate in body frame.
            obs: current state in the body frame.
            return: end state in the body frame
        """
        obs = self.state_transform.normalize_obs(obs)
        obs = self.state_transform.prepare_input(obs)
        endstate_pred, score_pred = self.forward(depth, obs)
        endstate = self.state_transform.pred_to_endstate(endstate_pred)
        return endstate, score_pred


class YopoNetworkMoEV2(nn.Module):
    """
    策略三：混合架构 - 在特征融合阶段使用MoE
    不同专家处理不同的depth-obs特征组合
    """
    def __init__(
            self,
            observation_dim=9,
            output_dim=10,
            hidden_state=64,
            num_experts=4,
            k_experts=2,
            fusion_hidden_dim=256,
            use_flow_matching=None,
            flow_config=None,
    ):
        super(YopoNetworkMoEV2, self).__init__()
        self.state_transform = StateTransform()
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        
        self.image_backbone = YopoBackbone(hidden_state)
        self.state_backbone = nn.Sequential()
        
        # MoE融合块 + 原始Head
        self.fusion_moe = YopoMoEFusionBlock(
            input_dim=hidden_state + observation_dim,
            hidden_dim=fusion_hidden_dim,
            num_experts=num_experts,
            k=k_experts,
        )
        self.yopo_head = YopoHead(hidden_state + observation_dim, output_dim)

        self.use_flow_matching = cfg["use_flow_matching"] if use_flow_matching is None else use_flow_matching
        self.flow_config = dict(cfg["flow"])
        if flow_config is not None:
            self.flow_config.update(flow_config)
        if self.use_flow_matching:
            condition_dim = hidden_state + observation_dim
            self.flow_head = PrimitiveFlowGenerator(
                condition_dim, self.flow_config["hidden_dim"],
                self.flow_config["time_embed_dim"], self.flow_config["primitive_embed_dim"])
            self.candidate_cost_head = CandidateCostHead(
                condition_dim, self.flow_config["hidden_dim"], self.flow_config["unsafe_penalty"])

    # AERO-Flow 复用的冻结特征入口：深度 backbone + 状态 backbone + MoE 融合。
    # 这里返回 [B,73,3,5] 的 condition，原 AERO head 或新 Teacher/Student 再消费它。
    def extract_condition(self, depth, obs, return_gates=False):
        """MeanFlow 复用的 AERO 表征入口：接受物理状态 [B,9] 或已准备的 [B,9,3,5]。

        只返回融合条件 h，不调用旧 yopo_head 或 Flow head；是否冻结由外层 policy 决定。
        MeanFlow 两种时间分支共享一次提取的 h，避免重复运行图像主干。
        """
        depth_feature = self.image_backbone(depth)  # [B, hidden_state, H, W]
        if obs.ndim == 2:
            # 两步分别负责数值归一化与 body->primitive 旋转；clone 防止覆盖 batch 中的物理状态。
            obs = self.state_transform.prepare_input(self.state_transform.normalize_obs(obs.clone()))
        if obs.ndim != 4 or obs.shape[1:] != (9, 3, 5):
            raise ValueError("obs must be physical [B,9] or prepared [B,9,3,5]")
        obs_feature = self.state_backbone(obs)  # [B, observation_dim, H, W] or [B, observation_dim]
        obs_feature = _ensure_spatial_obs(obs_feature, depth_feature)
        # 通道拼接：九维状态特征 + 64 维图像特征；空间仍是 3×5，共 15 个位置。
        fused_input = torch.cat((obs_feature, depth_feature), 1)
        
        if return_gates:
            fused_feature, gates = self.fusion_moe(fused_input, return_gates=True)
        else:
            fused_feature = self.fusion_moe(fused_input)
            gates = None
        
        if fused_feature.shape[-2:] != (3, 5):
            raise ValueError("AERO condition must use the 3x5 primitive grid")
        return (fused_feature, gates) if return_gates else fused_feature

    # 原 AERO 前向接口，通常由调用方先准备好归一化/primitive 状态；与 extract_condition 的物理输入接口区分。
    def forward_baseline(self, depth, obs, return_gates=False):
        # Preserve the legacy forward contract for unspatialized feature inputs.
        if obs.ndim == 2:
            obs = obs[:, :, None, None].expand(-1, -1, 3, 5)
        fused_feature, gates = self.extract_condition(depth, obs, return_gates=True)
        output = self.yopo_head(fused_feature)
        
        endstate = torch.tanh(output[:, :9])  # [batch, 9, vertical_num, horizon_num]
        score = torch.nn.functional.softplus(output[:, 9])  # [batch, vertical_num, horizon_num]
        
        if return_gates:
            return endstate, score, gates
        return endstate, score

    def forward_flow(self, depth, obs, num_samples=None, num_steps=None, noise=None,
                     return_gates=False):
        """Phase 4 candidate forward only; no winner selection or controller integration."""
        if not self.use_flow_matching:
            raise RuntimeError("Construct YopoNetworkMoEV2 with use_flow_matching=True")
        condition, gates = self.extract_condition(depth, obs, return_gates=True)
        if num_samples is None:
            key = "num_samples_train" if self.training else "num_samples_test"
            num_samples = self.flow_config[key]
        if num_steps is None:
            num_steps = self.flow_config["num_steps"]
        raw_params = self.flow_head.sample(condition, num_samples, num_steps, noise)
        flow_params = raw_params.clamp(-1, 1)
        endstates = self.state_transform.pred_to_endstate_flow(flow_params)
        costs = self.candidate_cost_head(condition.flatten(2).transpose(1, 2), flow_params)
        result = {"condition": condition, "flow_params": flow_params,
                  "endstates": endstates, **costs}
        if return_gates:
            result["gates"] = gates
        return result

    def forward(self, depth, obs, return_gates=False):
        if self.use_flow_matching:
            return self.forward_flow(depth, obs, return_gates=return_gates)
        return self.forward_baseline(depth, obs, return_gates)

    def inference(self, depth: torch.Tensor, obs: torch.Tensor) -> torch.Tensor:
        """
            For network training:
            (1) normalize the input state and transform to primitive frame
            (2) forward propagation
            (3) convert the prediction to endstate in body frame.
            obs: current state in the body frame.
            return: end state in the body frame
        """
        if self.use_flow_matching:
            raise RuntimeError("Flow inference/selection is Phase 11; use forward_flow for candidate checks")
        obs = self.state_transform.normalize_obs(obs)
        obs = self.state_transform.prepare_input(obs)
        endstate_pred, score_pred = self.forward(depth, obs)
        endstate = self.state_transform.pred_to_endstate(endstate_pred)
        return endstate, score_pred
