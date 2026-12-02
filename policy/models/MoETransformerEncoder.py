import torch
import torch.nn as nn
import torch.nn.functional as F

from YOPO.policy.models.backbone import YopoBackbone



class YopoMoETransformerPolicy(nn.Module):
    """
    一个示意性的 Transformer+MoE 版本 YOPO：
      - CNN/Backbone 提取 depth 特征 → [B, C, H, W]
      - 展平为 token 序列 + 拼接 obs 信息
      - MoE Transformer 编码
      - Linear 输出每个 token 的 10 维参数 → reshape 成 [B, 10, H, W]
    """
    def __init__(
        self,
        obs_dim=9,
        depth_in_ch=1,
        embed_dim=64,      # depth 特征的通道数 = Transformer d_model
        nhead=4,
        d_ff=128,
        num_layers=4,
        num_experts=4,
        k_experts=2,
        output_dim=10,     # x_pva, y_pva, z_pva, score
    ):
        super().__init__()

        # 1) depth encoder，可以用你的 YopoBackbone 替换
        self.depth_encoder = YopoBackbone(
            in_ch=depth_in_ch, embed_dim=embed_dim
        )

        # 2) obs encoder：把 [B, obs_dim] 映射到和 embed_dim 相同的维度
        self.obs_encoder = nn.Linear(obs_dim, embed_dim)

        # 3) MoE Transformer 层（token 级）
        self.transformer = MoETransformerEncoder(
            d_model=embed_dim + embed_dim,  # depth_embed + obs_embed 拼一起
            nhead=nhead,
            d_ff=d_ff,
            num_layers=num_layers,
            num_experts=num_experts,
            k=k_experts,
            dropout=0.1,
        )

        # 4) 最终 policy head：对每个 token 做线性变换得到 10 维输出
        self.token_head = nn.Linear(embed_dim + embed_dim, output_dim)

    def forward(self, depth, obs):
        """
        depth: [B, 1, H, W]
        obs:   [B, obs_dim] (v_xyz, a_xyz, goal_xyz 等)
        return:
          endstate: [B, 9, H, W]
          score:    [B, H, W]
        """
        B, _, H, W = depth.shape

        # ---- 1) Depth 特征 ----
        feat = self.depth_encoder(depth)   # [B, C, H, W], C=embed_dim

        # 展平空间维：token 序列
        feat_flat = feat.view(B, -1, H * W)           # [B, C, HW]
        feat_flat = feat_flat.permute(0, 2, 1)        # [B, HW, C]

        # ---- 2) Obs 编码 & 拼接到每个 token ----
        obs_embed = self.obs_encoder(obs)             # [B, C]
        # 扩展到每个 token： [B, HW, C]
        obs_expand = obs_embed.unsqueeze(1).repeat(1, H * W, 1)

        tokens = torch.cat([feat_flat, obs_expand], dim=-1)  # [B, HW, C+C] = [B, L, D]

        # ---- 3) MoE Transformer ----
        tokens_out, gates_list = self.transformer(tokens)    # tokens_out: [B, L, D]

        # ---- 4) Policy 输出 ----
        logits = self.token_head(tokens_out)          # [B, L, 10]

        # reshape 回 [B, 10, H, W]
        logits = logits.permute(0, 2, 1).contiguous() # [B, 10, HW]
        logits = logits.view(B, 10, H, W)

        # 和你原来一样拆成 endstate + score
        endstate = torch.tanh(logits[:, :9, :, :])         # [B, 9, H, W]
        score    = F.softplus(logits[:, 9, :, :])          # [B, H, W]

        return endstate, score, gates_list


class MoETransformerEncoder(nn.Module):
    def __init__(self, d_model, nhead, d_ff,
                 num_layers=4, num_experts=4, k=2, dropout=0.1):
        super().__init__()
        self.layers = nn.ModuleList([
            TransformerBlockWithMoE(
                d_model=d_model,
                nhead=nhead,
                d_ff=d_ff,
                dropout=dropout,
                num_experts=num_experts,
                k=k,
            )
            for _ in range(num_layers)
        ])

    def forward(self, x):
        """
        x: [B, L, D]
        """
        gates_list = []
        for layer in self.layers:
            x, gates = layer(x, return_gates=True)
            gates_list.append(gates)  # 每层的 gate，可用于可视化/正则
        return x, gates_list

class TransformerBlockWithMoE(nn.Module):
    def __init__(self, d_model, nhead, d_ff, dropout=0.1,
                 num_experts=4, k=2):
        super().__init__()

        self.self_attn = nn.MultiheadAttention(
            embed_dim=d_model, num_heads=nhead, batch_first=True
        )

        # 用 MoE-FFN 替代普通 FFN
        self.moe_ffn = MoEFFN(
            d_model=d_model,
            d_ff=d_ff,
            num_experts=num_experts,
            k=k,
            dropout=dropout,
        )

        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)

        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)

    def forward(self, x, attn_mask=None, key_padding_mask=None, return_gates=False):
        """
        x: [B, L, D]
        """
        # 1) Self-Attention + 残差
        attn_out, _ = self.self_attn(
            x, x, x,
            attn_mask=attn_mask,
            key_padding_mask=key_padding_mask,
        )
        x = x + self.dropout1(attn_out)
        x = self.norm1(x)

        # 2) MoE-FFN + 残差
        moe_out, gates = self.moe_ffn(x)  # [B, L, D], [B, L, E]
        x = x + self.dropout2(moe_out)
        x = self.norm2(x)

        if return_gates:
            return x, gates
        else:
            return x




class MoEFFN(nn.Module):
    """
    简易版 MoE-FFN：
      - num_experts 个 ExpertFFN
      - Router 对每个 token 给出专家权重 (Top-k)
      - 为了代码简单，所有专家都前向一遍，再加权求和（dense 实现）

    输入:  x: [B, L, D]
    输出:  y: [B, L, D], gates: [B, L, num_experts]
    """
    def __init__(self, d_model, d_ff, num_experts=4, k=2, dropout=0.1):
        super().__init__()
        assert k <= num_experts
        self.num_experts = num_experts
        self.k = k

        self.experts = nn.ModuleList([
            ExpertFFN(d_model, d_ff, dropout=dropout)
            for _ in range(num_experts)
        ])

        # Router：输入是 token 的特征向量 [D]，输出 num_experts 维的 logit
        self.router = nn.Linear(d_model, num_experts)

    def forward(self, x):
        """
        x: [B, L, D]
        """
        B, L, D = x.shape

        # 1) Router：对每个 token 计算 gate logits
        logits = self.router(x)  # [B, L, num_experts]

        # 2) Top-k 选择
        topk_vals, topk_idx = torch.topk(logits, self.k, dim=-1)   # [B, L, k]
        gates_topk = F.softmax(topk_vals, dim=-1)                  # [B, L, k]

        # 3) 所有专家前向（简单实现）
        #    all_outputs[b, l, e, d] = expert_e(x[b, l, :])[d]
        expert_out_list = []
        for expert in self.experts:
            y_e = expert(x)              # [B, L, D]
            expert_out_list.append(y_e)
        all_outputs = torch.stack(expert_out_list, dim=2)  # [B, L, E, D]

        # 4) 构造完整 gate 矩阵 [B, L, E]
        gates_full = torch.zeros_like(logits)  # [B, L, E]
        gates_full.scatter_(-1, topk_idx, gates_topk)  # 在 top-k 位置填权重

        # 5) 加权求和
        gates_view = gates_full.unsqueeze(-1)          # [B, L, E, 1]
        y = torch.sum(all_outputs * gates_view, dim=2) # [B, L, D]

        return y, gates_full
    

class ExpertFFN(nn.Module):
    """单个专家，可以和上面的 FeedForward 结构一致。"""
    def __init__(self, d_model, d_ff, dropout=0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.ReLU(inplace=True),
            nn.Linear(d_ff, d_model),
            nn.Dropout(dropout),
        )

    def forward(self, x):
        # x: [B, L, D]
        return self.net(x)