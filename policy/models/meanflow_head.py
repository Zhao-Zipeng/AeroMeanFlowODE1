"""MeanFlowQL fixed-b=0 参数化 g(z_t,t|h)：共享特征输出终端及其评分。

阅读顺序：__init__ 定义结构 -> _hidden 拼接输入 -> terminal/forward 两种调用。
terminal 仅计算 g，用于随机时间上的 identity/JVP；forward 用于 t=1 的 e/c 生成。
两种调用共享同一套参数，不是 Teacher/Student 两个网络。
g=z_t-u，其中 u 是区间 [0,t] 的平均速度；中间时刻的 g 不直接表示干净终端。
部署时 z=高斯噪声、t=1，g 本身就是终端，不用再做 noise-g 或速度场积分。
张量约定：B 观测数，P=15 方向数，K 每个方向噪声数，D=9 终端参数维数。
"""

import torch
from torch import nn
from torch.nn import functional as F

from policy.models.flow_head import SinusoidalTimeEmbedding
from policy.primitive import LatticePrimitive


class AeroMeanFlowHead(nn.Module):
    """各方向/候选共享 MLP；方向差别由条件特征和显式几何编码表达。"""
    def __init__(self, condition_dim, hidden_dim=256, time_embed_dim=64):
        """condition_dim 通常为 73；两个宽度由 student_hidden_dim/time_embed_dim 控制。"""
        super().__init__()
        lattice = LatticePrimitive.get_instance()
        if (lattice.vertical_num, lattice.horizon_num, lattice.traj_num) != (3, 5, 15):
            raise ValueError("MeanFlow requires the existing 3x5 primitive grid")
        # 原 lattice 编号和图像网格展平顺序相反，翻转后与 h 的 3×5 位置一一对应。
        yaw, pitch = (x.flip(0).cpu() for x in lattice.getAngleLattice())
        # sin/cos 编码消除角度周期跳变；buffer 随设备迁移和保存，但不参与优化。
        self.register_buffer("primitive_geometry", torch.stack(
            (yaw.sin(), yaw.cos(), pitch.sin(), pitch.cos()), -1))
        self.condition_dim = condition_dim
        # t 是生成过程的流时间，正弦编码后再由可训练 MLP 映射；不是物理轨迹时长。
        self.time_embedding = nn.Sequential(
            SinusoidalTimeEmbedding(time_embed_dim),
            nn.Linear(time_embed_dim, time_embed_dim), nn.SiLU(),
            nn.Linear(time_embed_dim, time_embed_dim))
        # 输入宽度 C+9+4+T；Linear 只作用于末维，所以 K 可变化，无需重建网络。
        # 三项损失均可更新 shared_trunk；e 和评分分支最后一层参数各自独立。
        self.shared_trunk = nn.Sequential(
            nn.Linear(condition_dim + 9 + 4 + time_embed_dim, hidden_dim), nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim), nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim), nn.SiLU())
        self.e_branch = nn.Linear(hidden_dim, 9)
        self.c_branch = nn.Linear(hidden_dim, 1)
        self.safe_branch = nn.Linear(hidden_dim, 1)
        # 参考实现采用末层零初始化。初始 raw e 全为零，多样性在训练中形成；
        # 第一次更新时 e 路径对前面共享层的梯度为零，但评分路径仍可更新共享层。
        nn.init.zeros_(self.e_branch.weight)
        nn.init.zeros_(self.e_branch.bias)

    def _hidden(self, condition, z, t):
        """把 h[B,C,3,5]、z[B,15,K,9] 和时间拼成候选级特征，返回 [B,15,K,H]。"""
        if condition.ndim != 4 or condition.shape[1:] != (self.condition_dim, 3, 5):
            raise ValueError("condition must be [B,C,3,5]")
        if (z.ndim != 4 or z.shape[:2] != (len(condition), 15) or z.shape[2] < 1
                or z.shape[-1] != 9 or z.device != condition.device or z.dtype != condition.dtype):
            raise ValueError("z must match [B,15,K,9] and condition device/dtype")
        shape = z.shape[:-1]
        # 同时接受标量 t=1 和逐候选 [B,15,K,1]；广播时间，不复制网络参数。
        t = torch.as_tensor(t, device=z.device, dtype=z.dtype)
        t = torch.broadcast_to(t, (*shape, 1))
        # h 展平空间维，变为 [B,15,C]，再沿 K 广播；同方向不同噪声共享条件。
        tokens = condition.flatten(2).transpose(1, 2).unsqueeze(2).expand(*shape, -1)
        geometry = self.primitive_geometry[None, :, None].expand(*shape, -1)
        return self.shared_trunk(torch.cat((tokens, z, geometry, self.time_embedding(t)), -1))

    def terminal(self, condition, z, t):
        """仅返回可微 g[B,15,K,9]；评分分支不参与 JVP，避免不必要的导数计算。"""
        return self.e_branch(self._hidden(condition, z, t))

    def forward(self, condition, noise, t=1.0):
        """训练轨迹分支和在线推理均使用默认 t=1，一次返回同一候选的 e/c/c_safe。"""
        hidden = self._hidden(condition, noise, t)
        # e 不加 tanh，物理解码时统一 clamp；c/c_safe 是非负成本，不是概率。
        # c 已学习含安全项的总成本，推理不能再加一次 c_safe。
        result = {"e": self.e_branch(hidden),
                  "c": F.softplus(self.c_branch(hidden).squeeze(-1)),
                  "c_safe": F.softplus(self.safe_branch(hidden).squeeze(-1))}
        if not all(torch.isfinite(value).all() for value in result.values()):
            raise FloatingPointError("Non-finite MeanFlow output")
        return result
