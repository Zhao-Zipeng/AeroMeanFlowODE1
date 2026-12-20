"""AeroDualFlow 表征层升级 A：3 通道对数度量深度编码与训练期 Edge-Aware 轮廓辅助重建。

核心契约：
- depth_to_log_metric: [..., 1, H, W] -> [..., 3, H, W]（近场相对对数 + 10m 中距度量 + 20m 远距度量）。
- upgrade_conv1_to_3ch: 将 1 通道 conv1 平滑扩展为 3 通道，权重按 w/3 复制，第 0 步分布不突变。
- EdgeAwareAuxDecoder: 仅训练期使用，推理路径绝不调用，export_inference_checkpoint 自动剥离，零推理开销。
"""
from __future__ import annotations

import math
import torch
from torch import nn
from torch.nn import functional as F


def depth_to_log_metric(depth: torch.Tensor, max_depth_m: float = 20.0) -> torch.Tensor:
    """将归一化深度 [..., 1, H, W]（对应 [0, max_depth_m] m）在线转换为 3 通道对数度量深度。"""
    d = depth.clamp(0.0, 1.0) * float(max_depth_m)
    log_d = torch.log1p(d)
    # C1: 帧内相对对数深度，放大近场壁面/树干局部对比度
    d_min = log_d.amin(dim=(-2, -1), keepdim=True)
    d_max = log_d.amax(dim=(-2, -1), keepdim=True)
    c1 = (log_d - d_min) / (d_max - d_min).clamp_min(1e-4)
    # C2: 0~10 m 核心避障区度量对数深度
    c2 = log_d / math.log1p(10.0)
    # C3: 0~max_depth_m 全量程拓扑度量对数深度
    c3 = log_d / math.log1p(float(max_depth_m))
    return torch.cat((c1, c2, c3), dim=-3)


def upgrade_conv1_to_3ch(conv1: nn.Conv2d) -> nn.Conv2d:
    """将 1 通道首层卷积升级为 3 通道，并按 w/3 初始化以保持预训练分布连续。"""
    if conv1.in_channels == 3:
        return conv1
    if conv1.in_channels != 1:
        raise ValueError(f"Expected 1-channel or 3-channel conv1, got {conv1.in_channels}")
    new_conv = nn.Conv2d(
        3, conv1.out_channels,
        kernel_size=conv1.kernel_size,
        stride=conv1.stride,
        padding=conv1.padding,
        dilation=conv1.dilation,
        groups=conv1.groups,
        bias=conv1.bias is not None,
    ).to(device=conv1.weight.device, dtype=conv1.weight.dtype)
    with torch.no_grad():
        new_conv.weight.copy_(conv1.weight.repeat(1, 3, 1, 1) / 3.0)
        if conv1.bias is not None:
            new_conv.bias.copy_(conv1.bias)
    return new_conv


class EdgeAwareAuxDecoder(nn.Module):
    """训练期专属轻量深度轮廓辅助重建头（[B, C, 3, 5] -> [B, 1, 96, 160]），部署时剔除。"""

    def __init__(self, in_channels: int = 64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),  # 6x10
            nn.Conv2d(in_channels, 64, kernel_size=3, padding=1),
            nn.SiLU(),
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),  # 12x20
            nn.Conv2d(64, 32, kernel_size=3, padding=1),
            nn.SiLU(),
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),  # 24x40
            nn.Conv2d(32, 16, kernel_size=3, padding=1),
            nn.SiLU(),
            nn.Upsample(scale_factor=4, mode="bilinear", align_corners=False),  # 96x160
            nn.Conv2d(16, 1, kernel_size=3, padding=1),
            nn.Sigmoid(),
        )
        sobel_x = torch.tensor(
            [[[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]]], dtype=torch.float32
        ).unsqueeze(0)
        sobel_y = torch.tensor(
            [[[-1.0, -2.0, -1.0], [0.0, 0.0, 0.0], [1.0, 2.0, 1.0]]], dtype=torch.float32
        ).unsqueeze(0)
        self.register_buffer("sobel_x", sobel_x)
        self.register_buffer("sobel_y", sobel_y)

    def forward(self, depth_feature: torch.Tensor) -> torch.Tensor:
        return self.net(depth_feature)

    def loss(self, depth_feature: torch.Tensor, target_depth: torch.Tensor,
             sobel_weight: float = 1.0) -> torch.Tensor:
        pred = self.forward(depth_feature)
        target = target_depth.clamp(0.0, 1.0)
        if pred.shape[-2:] != target.shape[-2:]:
            pred = F.interpolate(pred, size=target.shape[-2:], mode="bilinear", align_corners=False)
        mse = F.mse_loss(pred, target)
        if sobel_weight <= 0.0:
            return mse
        sx = self.sobel_x.to(dtype=pred.dtype)
        sy = self.sobel_y.to(dtype=pred.dtype)
        gx_pred = F.conv2d(pred, sx, padding=1)
        gx_true = F.conv2d(target, sx, padding=1)
        gy_pred = F.conv2d(pred, sy, padding=1)
        gy_true = F.conv2d(target, sy, padding=1)
        edge_l1 = (gx_pred - gx_true).abs().mean() + (gy_pred - gy_true).abs().mean()
        return mse + float(sobel_weight) * edge_l1


class MultiScaleDepthFusion(nn.Module):
    """多尺度近障/细杆特征回流模块：把 ResNet layer2 (12x20) 与 layer3 (6x10) 注入 3x5 特征。

    同时取 AdaptiveMaxPool2d 与 AdaptiveAvgPool2d，保留细斜杆/悬空障碍最强响应，
    末层零初始化确保加载预训练主干后第 0 步分布严格连续。
    """

    def __init__(
        self,
        layer2_channels: int = 128,
        layer3_channels: int = 256,
        out_channels: int = 64,
        grid_size: tuple[int, int] = (3, 5),
    ):
        super().__init__()
        self.grid_size = tuple(int(v) for v in grid_size)
        in_channels = 2 * (int(layer2_channels) + int(layer3_channels))
        groups = 8 if in_channels % 8 == 0 else 1
        self.proj = nn.Sequential(
            nn.GroupNorm(groups, in_channels),
            nn.Conv2d(in_channels, int(out_channels), kernel_size=1),
            nn.SiLU(),
        )
        self.out_conv = nn.Conv2d(int(out_channels), int(out_channels), kernel_size=1)
        nn.init.zeros_(self.out_conv.weight)
        nn.init.zeros_(self.out_conv.bias)

    def forward(self, feat_l2: torch.Tensor, feat_l3: torch.Tensor) -> torch.Tensor:
        p2_max = F.adaptive_max_pool2d(feat_l2, self.grid_size)
        p2_avg = F.adaptive_avg_pool2d(feat_l2, self.grid_size)
        p3_max = F.adaptive_max_pool2d(feat_l3, self.grid_size)
        p3_avg = F.adaptive_avg_pool2d(feat_l3, self.grid_size)
        fused = torch.cat((p2_max, p2_avg, p3_max, p3_avg), dim=1)
        return self.out_conv(self.proj(fused))


class SpatialContextEncoder(nn.Module):
    """15-Primitive 跨空间上下文自注意力（[B, C, 3, 5] -> [B, C, 3, 5]）。

    内部升维至 d_model=128（避免 C=73 等非整除通道限制）执行 Pre-LN 4-Head Self-Attention + FFN，
    让 15 个方向共享全局障碍分布与跨格斜杆几何；末层零初始化保证热启第 0 步恒等。
    """

    def __init__(
        self,
        channels: int = 73,
        grid_size: tuple[int, int] = (3, 5),
        d_model: int = 128,
        num_heads: int = 4,
    ):
        super().__init__()
        self.channels = int(channels)
        self.grid_size = tuple(int(v) for v in grid_size)
        self.d_model = int(d_model)
        self.in_proj = nn.Linear(self.channels, self.d_model)
        self.pos_embed = nn.Parameter(
            torch.randn(1, self.grid_size[0] * self.grid_size[1], self.d_model) * 0.02
        )
        self.norm1 = nn.LayerNorm(self.d_model)
        self.attn = nn.MultiheadAttention(self.d_model, int(num_heads), batch_first=True)
        self.norm2 = nn.LayerNorm(self.d_model)
        self.ffn = nn.Sequential(
            nn.Linear(self.d_model, self.d_model * 2),
            nn.SiLU(),
            nn.Linear(self.d_model * 2, self.d_model),
        )
        self.out_proj = nn.Linear(self.d_model, self.channels)
        nn.init.zeros_(self.out_proj.weight)
        nn.init.zeros_(self.out_proj.bias)

    def forward(self, condition: torch.Tensor) -> torch.Tensor:
        bsz, ch, height, width = condition.shape
        tokens = condition.flatten(2).transpose(1, 2)  # [B, H*W, C]
        x = self.in_proj(tokens)
        if tokens.shape[1] == self.pos_embed.shape[1]:
            x = x + self.pos_embed
        else:
            pos = self.pos_embed.transpose(1, 2).reshape(1, self.d_model, *self.grid_size)
            pos = F.interpolate(pos, size=(height, width), mode="bilinear", align_corners=False)
            x = x + pos.flatten(2).transpose(1, 2)
        h = self.norm1(x)
        attn_out, _ = self.attn(h, h, h, need_weights=False)
        x = x + attn_out
        x = x + self.ffn(self.norm2(x))
        delta = self.out_proj(x).transpose(1, 2).reshape(bsz, ch, height, width)
        return condition + delta
