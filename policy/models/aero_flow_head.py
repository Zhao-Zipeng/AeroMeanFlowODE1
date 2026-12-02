"""AERO 风格的随机单步 head：共享特征同时预测终端 e 和对应成本 c。"""

import torch
from torch import nn
from torch.nn import functional as F


class AeroFlowStudentHead(nn.Module):
    """每个 (primitive condition, noise) 对应一组 e/c，而非每个 primitive 一个 c。

    shared_trunk 同时接受蒸馏、轨迹和评分梯度，与原 AERO 的共享 head 思路一致。
    e_branch 不使用 tanh：在 raw normalized 9D 上蒸馏，在物理解码处统一 clamp。
    这样 Teacher/Student 的 raw 表示一致，越界维度仍能获得蒸馏梯度。
    c_safe 是辅助预测；c 已经代表总成本，推理时不再叠加 c_safe。
    """

    def __init__(self, condition_dim, primitive_geometry, hidden_dim=256):
        """geometry 为图像网格顺序的 sin/cos(yaw,pitch)，仅编码方向，不是标签。"""
        super().__init__()
        if primitive_geometry.shape != (15, 4):
            raise ValueError("primitive_geometry must be [15,4] in image-grid order")
        self.condition_dim = condition_dim
        # buffer 会随模型迁移到 GPU、写入 checkpoint，但不被 Adam 当成参数更新。
        self.register_buffer("primitive_geometry", primitive_geometry.detach().clone())
        # clone 后仅保留相同几何值；这里没有共享 Teacher 的参数或 embedding 网络。
        # 当前 C=73 时，输入宽度是 73+9+4=86；K 改变的是候选条数，不是 MLP 输入宽度。
        # 这也是同一套 Student 参数能接收 K=1、2、4、8、16 的原因。
        self.shared_trunk = nn.Sequential(
            nn.Linear(condition_dim + 9 + 4, hidden_dim), nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim), nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim), nn.SiLU(),
        )
        # 三个分支共用 hidden；因此评分损失也能通过 shared_trunk 影响终端表示。
        self.e_branch = nn.Linear(hidden_dim, 9)
        self.c_branch = nn.Linear(hidden_dim, 1)
        self.safe_branch = nn.Linear(hidden_dim, 1)

    def forward(self, condition, noise):
        """把每个 (观测, primitive, noise) 视为一条独立候选，末维 MLP 共享权重。"""
        if condition.ndim != 4 or condition.shape[1:] != (self.condition_dim, 3, 5):
            raise ValueError("condition must be [B,C,3,5]")
        if (noise.ndim != 4 or noise.shape[:2] != (len(condition), 15)
                or noise.shape[2] < 1 or noise.shape[-1] != 9
                or noise.device != condition.device or noise.dtype != condition.dtype):
            raise ValueError("noise must match [B,15,K,9] and condition device/dtype")
        if not torch.isfinite(noise).all() or not torch.isfinite(condition).all():
            raise FloatingPointError("Non-finite Student input")
        # flatten(2) 合并 3×5 空间维，transpose 把通道移到最后，方便逐候选做 Linear。
        # 例：B=2、K=4 时，本行得到 [2,15,73]，下一行广播成 [2,15,4,73]。
        tokens = condition.flatten(2).transpose(1, 2)
        # [B,C,3,5] -> [B,15,C] -> [B,15,K,C]；expand 只广播，不复制 K 份存储。
        tokens = tokens.unsqueeze(2).expand(-1, -1, noise.shape[2], -1)
        # 两个 None 分别插入 batch 和 noise 维；同一 primitive 的方向编码不随噪声变化。
        geometry = self.primitive_geometry[None, :, None].expand(len(noise), -1, noise.shape[2], -1)
        # cat 在最后一维拼接；Linear 自动作用在最后一维，不需要显式循环 15×K 次。
        hidden = self.shared_trunk(torch.cat((tokens, noise, geometry), dim=-1))
        # e 前三维是角度偏移/半径参数，后六维为 primitive 坐标系归一化 v/a。
        # 评分从共享 hidden 直接产生；不是先 detach(e) 再输入另一个独立评分器。
        e = self.e_branch(hidden)
        # softplus 将评分变为正数；它表示成本而非概率，不要求所有候选评分相加为 1。
        # squeeze(-1) 只去掉分支输出的单通道维，不会误删 B=1 或 K=1 的维度。
        c = F.softplus(self.c_branch(hidden).squeeze(-1))
        c_safe = F.softplus(self.safe_branch(hidden).squeeze(-1))
        if not all(torch.isfinite(value).all() for value in (e, c, c_safe)):
            raise FloatingPointError("Non-finite Student output")
        return {"e": e, "c": c, "c_safe": c_safe}
