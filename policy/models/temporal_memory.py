"""AeroDualFlow 表征层升级 B：高速位姿感知多帧时空记忆与在线 FIFO 单帧特征缓存。

核心契约：
- compute_relative_pose_encoding: 在当前规划系下编码相对平移(3) + 6D相对旋转(6) + 归一化时间步(1) -> [B, T, 10]。
- PoseAwareTemporalMemory: 每个空间基元(3x5=15)独立执行单层 MultiheadAttention + 零初始化残差门控，
  保证加载单帧权重后的第 0 步输出严格等于单帧特征（误差 < 1e-6），且屏蔽帧梯度恒为 0。
- TemporalFeatureCache: 在线部署每帧仅运行 1 次 image_backbone，维护容量 T 的 FIFO 队列，
  其输出与离线批量 T 帧前向数学等价（误差 < 1e-5）。
"""
from __future__ import annotations

from collections import deque
import torch
from torch import nn


def compute_relative_pose_encoding(
    positions: torch.Tensor,
    rotations: torch.Tensor,
    pos_scale: float = 10.0,
    dt_sec: torch.Tensor | None = None,
    max_dt_sec: float = 0.30,
) -> torch.Tensor:
    """将世界系位置 [B,T,3] 与规划系旋转 R_wc [B,T,3,3]（索引 0 为当前帧）编码为 [B,T,10]。

    输出维度：[delta_p_body (3), delta_R_6d (6), delta_t_norm (1)]。
    当传入真实物理时间差 dt_sec [B,T]（秒）时，使用连续物理归一化 dt_sec / max_dt_sec，
    消除在线 30 Hz→10 Hz 关键帧切换时的离散时间跳变；离线 10 Hz (0,0.1,0.2,0.3)/0.3 与原等间距完全一致。
    """
    bsz, steps, _ = positions.shape
    p0 = positions[:, 0:1, :]       # [B, 1, 3]
    r0 = rotations[:, 0:1, :, :]    # [B, 1, 3, 3]
    # 行向量 (p_tau - p_0) @ R_0 等价于 R_0^T (p_tau - p_0)，表示历史帧在当前规划系下的相对位移
    dp = torch.matmul((positions - p0).unsqueeze(-2), r0).squeeze(-2) / float(pos_scale)
    # 相对旋转 dR = R_0^T @ R_tau，取前两列展平为连续 6D 旋转表示
    dr = torch.matmul(r0.transpose(-1, -2), rotations)
    dr_6d = dr[..., :, :2].reshape(bsz, steps, 6)
    if dt_sec is not None:
        dt = (dt_sec.to(device=positions.device, dtype=positions.dtype) / float(max_dt_sec)).clamp(0.0, 2.0).unsqueeze(-1)
    else:
        dt = (
            torch.arange(steps, device=positions.device, dtype=positions.dtype)
            / float(max(steps - 1, 1))
        )[None, :, None].expand(bsz, steps, 1)
    return torch.cat((dp, dr_6d, dt), dim=-1)


class PoseAwareTemporalMemory(nn.Module):
    """位姿感知时空聚合模块（[B, T, C, 3, 5] + rel_pose [B, T, 10] -> [B, C, 3, 5]）。

    支持两种注意力拓扑：
    - pixel（旧版兼容）：每个空间格子独立沿时间维 T 做 1D Cross-Attention；
    - spatiotemporal（Multi-Frame 2.0）：加可学习 2D 空间位置编码，让当前帧 15 个空间 Query
      attend 全部 T×15 (60) 个时空 Token，真正支持大机动/偏航/俯仰下的跨视野障碍追踪。
    """

    def __init__(self, channels: int = 64, num_heads: int = 4, attention_mode: str = "pixel"):
        super().__init__()
        if channels % num_heads != 0:
            raise ValueError(f"channels ({channels}) must be divisible by num_heads ({num_heads})")
        if attention_mode not in ("pixel", "spatiotemporal"):
            raise ValueError("attention_mode must be pixel or spatiotemporal")
        self.channels = int(channels)
        self.num_heads = int(num_heads)
        self.attention_mode = attention_mode
        self.pose_mlp = nn.Sequential(
            nn.Linear(10, self.channels),
            nn.SiLU(),
            nn.Linear(self.channels, self.channels),
        )
        if self.attention_mode == "spatiotemporal":
            self.spatial_pos_embed = nn.Parameter(torch.randn(1, 1, self.channels, 3, 5) * 0.02)
        else:
            self.spatial_pos_embed = None
        self.attn = nn.MultiheadAttention(
            embed_dim=self.channels, num_heads=self.num_heads, batch_first=True)
        self.out_proj = nn.Linear(self.channels, self.channels)
        # 零初始化残差门控：确保单帧权重热启第 0 步输出严格等于当前单帧特征
        nn.init.zeros_(self.out_proj.weight)
        nn.init.zeros_(self.out_proj.bias)

    def forward(
        self,
        frame_feats: torch.Tensor,
        rel_pose: torch.Tensor,
        valid_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """frame_feats: [B, T, C, H, W]; rel_pose: [B, T, 10]; valid_mask: [B, T] bool."""
        bsz, steps, channels, height, width = frame_feats.shape
        spatial = height * width
        pose_emb = self.pose_mlp(rel_pose)  # [B, T, C]

        if self.attention_mode == "spatiotemporal":
            pos_2d = self.spatial_pos_embed
            if pos_2d.shape[-2:] != (height, width):
                pos_2d = torch.nn.functional.interpolate(
                    pos_2d.squeeze(0), size=(height, width), mode="bilinear", align_corners=False
                ).unsqueeze(0)
            q_feat = frame_feats[:, 0] + pos_2d[:, 0]  # [B, C, H, W]
            kv_feat = frame_feats + pos_2d + pose_emb[:, :, :, None, None]  # [B, T, C, H, W]
            # 全时空 Cross-Attention: Query [B, H*W, C] attend Key/Value [B, T*H*W, C]
            q_flat = q_feat.permute(0, 2, 3, 1).reshape(bsz, spatial, channels)
            kv_flat = kv_feat.permute(0, 1, 3, 4, 2).reshape(bsz, steps * spatial, channels)
            key_padding_mask = None
            if valid_mask is not None:
                key_padding_mask = (~valid_mask)[:, :, None].expand(bsz, steps, spatial).reshape(bsz, steps * spatial)
            attn_out, _ = self.attn(
                q_flat, kv_flat, kv_flat,
                key_padding_mask=key_padding_mask,
                need_weights=False,
            )
            delta = self.out_proj(attn_out).reshape(bsz, height, width, channels).permute(0, 3, 1, 2)
            return frame_feats[:, 0] + delta

        kv = frame_feats + pose_emb[:, :, :, None, None]
        # 每个空间基元独立沿时间维 T 做 Cross-Attention（query = 当前帧索引 0）
        kv_flat = kv.permute(0, 3, 4, 1, 2).reshape(bsz * spatial, steps, channels)
        q_flat = frame_feats[:, 0].permute(0, 2, 3, 1).reshape(bsz * spatial, 1, channels)

        key_padding_mask = None
        if valid_mask is not None:
            key_padding_mask = (~valid_mask)[:, None, :].expand(bsz, spatial, steps).reshape(bsz * spatial, steps)

        attn_out, _ = self.attn(
            q_flat, kv_flat, kv_flat,
            key_padding_mask=key_padding_mask,
            need_weights=False,
        )
        delta = self.out_proj(attn_out).reshape(bsz, height, width, channels).permute(0, 3, 1, 2)
        return frame_feats[:, 0] + delta


class TemporalFeatureCache:
    """在线推理侧容量为 T 的单帧特征队列（支持 30 Hz 在线流向 10 Hz 关键帧对齐，每步仅编码当前帧 1 次）。"""

    def __init__(self, capacity: int, pos_scale: float = 10.0, min_keyframe_dt: float = 0.0):
        if capacity < 1:
            raise ValueError("TemporalFeatureCache capacity must be >= 1")
        if min_keyframe_dt < 0.0:
            raise ValueError("min_keyframe_dt must be >= 0.0")
        self.capacity = int(capacity)
        self.pos_scale = float(pos_scale)
        self.min_keyframe_dt = float(min_keyframe_dt)
        self._items: deque[tuple[torch.Tensor, torch.Tensor, torch.Tensor, float | None]] = deque(maxlen=self.capacity)

    def reset(self) -> None:
        self._items.clear()

    def __len__(self) -> int:
        return len(self._items)

    def snapshot(self) -> list[tuple[torch.Tensor, torch.Tensor, torch.Tensor, float | None]]:
        return [(f.clone(), p.clone(), r.clone(), ts) for f, p, r, ts in self._items]

    def restore(self, items: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor, float | None]]) -> None:
        self._items = deque(items, maxlen=self.capacity)

    def push_and_assemble(
        self,
        feat: torch.Tensor,
        world_pos: torch.Tensor,
        world_rot: torch.Tensor,
        timestamp: float | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """压入最新单帧特征 [1, C, 3, 5] 与世界系位姿，返回 (frame_feats, rel_pose, valid_mask)。

        当启用 min_keyframe_dt > 0 且传入 timestamp（秒）时：
        - 槽位 0 始终为当前最新帧（零延迟）；
        - 槽位 1..T-1 从已提交的关键帧队列中按 >= 0.5*min_keyframe_dt 间隔选取，使 30 Hz 传感器流
          在 4 帧窗口上始终对齐 10 Hz 训练集的 ~0.10/0.20/0.30 s 时空基线。
        """
        device, dtype = feat.device, feat.dtype
        _, channels, height, width = feat.shape
        ts_val = float(timestamp) if timestamp is not None else None

        dt_sec_tensor = None
        if self.min_keyframe_dt > 0.0 and ts_val is not None:
            # 时钟回退时清空历史队列，防止出现负时间差。
            if self._items and self._items[0][3] is not None and ts_val < self._items[0][3]:
                self._items.clear()
            selected: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = [
                (feat.detach(), world_pos.detach(), world_rot.detach())
            ]
            selected_dts: list[float] = [0.0]
            min_gap = 0.5 * self.min_keyframe_dt
            for f_i, p_i, r_i, kf_ts in self._items:
                if len(selected) >= self.capacity:
                    break
                if kf_ts is None or (ts_val - kf_ts) >= min_gap:
                    selected.append((f_i, p_i, r_i))
                    selected_dts.append(0.0 if kf_ts is None else max(0.0, ts_val - kf_ts))
            if not self._items or self._items[0][3] is None or (ts_val - self._items[0][3]) >= self.min_keyframe_dt:
                self._items.appendleft((feat.detach(), world_pos.detach(), world_rot.detach(), ts_val))
            dt_sec_tensor = torch.zeros((1, self.capacity), device=device, dtype=dtype)
            for idx, d_i in enumerate(selected_dts):
                dt_sec_tensor[0, idx] = d_i
        else:
            self._items.appendleft((feat.detach(), world_pos.detach(), world_rot.detach(), ts_val))
            selected = [(f_i, p_i, r_i) for f_i, p_i, r_i, _ in self._items]

        frame_feats = torch.zeros((1, self.capacity, channels, height, width), device=device, dtype=dtype)
        positions = torch.zeros((1, self.capacity, 3), device=device, dtype=dtype)
        rotations = torch.eye(3, device=device, dtype=dtype).view(1, 1, 3, 3).repeat(1, self.capacity, 1, 1)
        valid_mask = torch.zeros((1, self.capacity), device=device, dtype=torch.bool)

        for idx, (f_i, p_i, r_i) in enumerate(selected):
            frame_feats[0, idx] = f_i[0]
            positions[0, idx] = p_i
            rotations[0, idx] = r_i
            valid_mask[0, idx] = True

        max_dt_sec = float(max(self.capacity - 1, 1)) * 0.10
        rel_pose = compute_relative_pose_encoding(
            positions, rotations, pos_scale=self.pos_scale,
            dt_sec=dt_sec_tensor, max_dt_sec=max_dt_sec,
        )
        return frame_feats, rel_pose, valid_mask
