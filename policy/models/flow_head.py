"""Primitive-conditioned vector field and differentiable Euler sampling.

AERO-Flow 阅读说明：此模块作为 Teacher，forward 预测的是终端参数空间的 dx/dt，
不是无人机物理速度。网络本身可微；新流程的 teacher_terminal 在外层 no_grad 下采样。
旧 Phase 实验也复用本模块，因此不要在 sample 内统一加 no_grad 或改动参数化。
"""

import math

import torch
from torch import nn

from policy.primitive import LatticePrimitive


class SinusoidalTimeEmbedding(nn.Module):
    """将标量流时间 t（0 到 1）编码为 sin/cos 特征；t 不是物理轨迹执行时间。"""
    def __init__(self, dim):
        super().__init__()
        if dim < 2 or dim % 2:
            raise ValueError("time_embed_dim must be even and >= 2")
        # 从高到低的一组频率，让网络在不同尺度上区分 t；频率表不是可训练参数。
        frequencies = torch.exp(-math.log(10000) * torch.arange(dim // 2) / max(dim // 2 - 1, 1))
        self.register_buffer("frequencies", frequencies)

    def forward(self, t):
        angles = t * self.frequencies
        return torch.cat((angles.sin(), angles.cos()), dim=-1)


class PrimitiveFlowGenerator(nn.Module):
    """输入 x_t [B,15,K,9]、t 和 condition；输出同形状的 9D 速度场。"""
    def __init__(self, condition_dim, hidden_dim=256, time_embed_dim=64,
                 primitive_embed_dim=32):
        super().__init__()
        lattice = LatticePrimitive.get_instance()
        self.grid_shape = (lattice.vertical_num, lattice.horizon_num)
        self.num_primitives = lattice.traj_num
        if self.grid_shape != (3, 5) or self.num_primitives != 15:
            raise ValueError("Flow requires the existing 3x5, single-radius primitive grid")
        self.condition_dim = condition_dim
        yaw, pitch = lattice.getAngleLattice()
        # Image row-major order corresponds to reversed lattice IDs.
        # 旧 lattice ID 与图像网格展开顺序相反；翻转是为了保证方向与特征位置一一对应。
        yaw, pitch = yaw.flip(0).cpu(), pitch.flip(0).cpu()
        self.register_buffer("primitive_geometry", torch.stack(
            (yaw.sin(), yaw.cos(), pitch.sin(), pitch.cos()), dim=-1))
        self.primitive_embedding = nn.Sequential(
            nn.Linear(4, primitive_embed_dim), nn.SiLU(),
            nn.Linear(primitive_embed_dim, primitive_embed_dim))
        self.time_embedding = nn.Sequential(
            SinusoidalTimeEmbedding(time_embed_dim),
            nn.Linear(time_embed_dim, time_embed_dim), nn.SiLU(),
            nn.Linear(time_embed_dim, time_embed_dim))
        # Teacher 的输入比 Student 多了 x_t 和流时间编码，输出仍是九维参数空间速度。
        self.vector_field = nn.Sequential(
            nn.Linear(9 + condition_dim + time_embed_dim + primitive_embed_dim, hidden_dim),
            nn.SiLU(), nn.Linear(hidden_dim, hidden_dim), nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim), nn.SiLU(), nn.Linear(hidden_dim, 9))

    def _condition_tokens(self, condition):
        """保持图像行优先 primitive 顺序：[B,C,3,5] -> [B,15,C]。"""
        if condition.ndim != 4 or condition.shape[1:] != (self.condition_dim, *self.grid_shape):
            raise ValueError("condition must have shape [B,C,3,5]")
        return condition.flatten(2).transpose(1, 2)

    def forward(self, x_t, t, condition):
        """t 可为 Euler 标量或 FM 的 [B,15,K,1]，广播后每条候选独立预测速度。"""
        tokens = self._condition_tokens(condition)
        if (x_t.ndim != 4 or x_t.shape[:2] != tokens.shape[:2]
                or x_t.shape[-1] != 9 or x_t.shape[2] < 1):
            raise ValueError("x_t must have shape [B,15,K,9], K >= 1")
        shape = x_t.shape[:-1]
        t = torch.as_tensor(t, device=x_t.device, dtype=x_t.dtype)
        # 将标量 t 或逐候选 t 统一为 [B,15,K,1]，后续时间编码不需要分两条实现。
        t = torch.broadcast_to(t, (*shape, 1))
        cond = tokens.unsqueeze(2).expand(*shape, self.condition_dim)
        geometry = self.primitive_embedding(self.primitive_geometry)
        geometry = geometry[None, :, None, :].expand(*shape, -1)
        # 拼接当前参数 x_t、环境条件、时间特征、primitive 方向特征，最后一维进入共享 MLP。
        inputs = torch.cat((x_t, cond, self.time_embedding(t), geometry), dim=-1)
        # 先把 B×15×K 合并成候选 batch；计算后恢复原布局，使输出与输入逐候选对应。
        return self.vector_field(inputs.reshape(-1, inputs.shape[-1])).reshape(*shape, 9)

    def sample(self, condition, num_samples, num_steps, noise=None):
        """Return unprojected parameters; clamp only at the physical conversion boundary."""
        self._condition_tokens(condition)
        for name, value in (("num_samples", num_samples), ("num_steps", num_steps)):
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        shape = (condition.shape[0], self.num_primitives, num_samples, 9)
        if noise is None:
            x = torch.randn(shape, device=condition.device, dtype=condition.dtype)
        else:
            if noise.shape != shape or noise.device != condition.device or noise.dtype != condition.dtype:
                raise ValueError("noise must match [B,15,K,9] and condition device/dtype")
            # 显式 noise 不在这里重新抽样；后续 x=x+... 创建新张量，不原地修改传入噪声。
            x = noise
        if not torch.isfinite(x).all():
            raise FloatingPointError("Non-finite Flow noise")
        # num_steps 控制积分精度和 Teacher 计算次数；num_samples 控制并行候选数量，两者独立。
        for step in range(num_steps):
            # 显式 Euler：dt=1/num_steps；最后一步在 t=(num_steps-1)/num_steps 求速度。
            # 每步不 clamp；仅最终物理解码有边界投影，raw 输出供蒸馏和越界诊断。
            x = x + self(x, step / num_steps, condition) / num_steps
        if not torch.isfinite(x).all():
            raise FloatingPointError("Non-finite Flow samples")
        return x
