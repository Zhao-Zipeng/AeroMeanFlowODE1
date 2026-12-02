"""
MoE版本的YopoHead - 策略一：渐进式融入
在Head部分使用MoE替代部分全连接层
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class MoEConvExpert(nn.Module):
    """单个专家：Conv2d FFN"""
    def __init__(self, input_dim, hidden_dim, output_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(input_dim, hidden_dim, kernel_size=1, stride=1),
            nn.ReLU(),
            nn.Conv2d(hidden_dim, output_dim, kernel_size=1, stride=1),
        )
    
    def forward(self, x):
        return self.net(x)


class MoEConvRouter(nn.Module):
    """Router：基于输入特征选择专家"""
    def __init__(self, input_dim, num_experts):
        super().__init__()
        # 使用全局平均池化 + 全连接作为router
        self.router = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(input_dim, num_experts, kernel_size=1),
        )
    
    def forward(self, x):
        # x: [B, C, H, W]
        logits = self.router(x)  # [B, num_experts, 1, 1]
        logits = logits.squeeze(-1).squeeze(-1)  # [B, num_experts]
        return logits


class YopoMoEHead(nn.Module):
    """
    MoE版本的Head
    使用多个专家处理不同的特征模式
    """
    def __init__(self, input_dim, output_dim, num_experts=4, k=2, hidden_dim=256):
        super().__init__()
        assert k <= num_experts
        self.num_experts = num_experts
        self.k = k
        
        # 第一层：统一特征提取
        self.input_proj = nn.Conv2d(input_dim, hidden_dim, kernel_size=1, stride=1)
        
        # MoE层：多个专家
        self.experts = nn.ModuleList([
            MoEConvExpert(hidden_dim, hidden_dim, hidden_dim)
            for _ in range(num_experts)
        ])
        
        # Router
        self.router = MoEConvRouter(hidden_dim, num_experts)
        
        # 输出层
        self.output_proj = nn.Conv2d(hidden_dim, output_dim, kernel_size=1, stride=1)
        
    def forward(self, x, return_gates=False):
        """
        x: [B, input_dim, H, W]
        return: [B, output_dim, H, W] 或 (output, gates)
        """
        # 1) 输入投影
        x = self.input_proj(x)  # [B, hidden_dim, H, W]
        B, C, H, W = x.shape
        
        # 2) Router计算gate logits
        router_logits = self.router(x)  # [B, num_experts]
        
        # 3) Top-k选择
        topk_vals, topk_idx = torch.topk(router_logits, self.k, dim=-1)  # [B, k]
        gates_topk = F.softmax(topk_vals, dim=-1)  # [B, k]
        
        # 4) 所有专家前向
        expert_outputs = []
        for expert in self.experts:
            out = expert(x)  # [B, hidden_dim, H, W]
            expert_outputs.append(out)
        expert_outputs = torch.stack(expert_outputs, dim=1)  # [B, num_experts, hidden_dim, H, W]
        
        # 5) 构造完整gate矩阵并加权求和
        gates_full = torch.zeros(B, self.num_experts, device=x.device, dtype=x.dtype)
        gates_full.scatter_(1, topk_idx, gates_topk)  # [B, num_experts]
        
        # 扩展gate到空间维度
        gates_expanded = gates_full.view(B, self.num_experts, 1, 1, 1)  # [B, num_experts, 1, 1, 1]
        moe_output = torch.sum(expert_outputs * gates_expanded, dim=1)  # [B, hidden_dim, H, W]
        
        # 6) 输出投影
        output = self.output_proj(moe_output)  # [B, output_dim, H, W]
        
        if return_gates:
            return output, gates_full
        return output


class YopoMoEFusionBlock(nn.Module):
    """
    策略三：混合架构 - 在Backbone与Head之间插入MoE
    该模块保持输入输出通道一致，仅负责多模态融合
    """
    def __init__(self, input_dim, hidden_dim=256, num_experts=4, k=2):
        super().__init__()
        assert k <= num_experts
        self.num_experts = num_experts
        self.k = k
        
        self.input_proj = nn.Conv2d(input_dim, hidden_dim, kernel_size=1)
        self.experts = nn.ModuleList([
            nn.Sequential(
                nn.Conv2d(hidden_dim, hidden_dim, kernel_size=1),
                nn.ReLU(),
                nn.Conv2d(hidden_dim, hidden_dim, kernel_size=1),
            )
            for _ in range(num_experts)
        ])
        self.router = MoEConvRouter(hidden_dim, num_experts)
        self.output_proj = nn.Conv2d(hidden_dim, input_dim, kernel_size=1)
    
    def forward(self, x, return_gates=False):
        """
        x: [B, input_dim, H, W]
        """
        x_proj = self.input_proj(x)
        B, _, H, W = x_proj.shape
        
        router_logits = self.router(x_proj)  # [B, num_experts]
        topk_vals, topk_idx = torch.topk(router_logits, self.k, dim=-1)
        gates_topk = F.softmax(topk_vals, dim=-1)
        
        expert_outputs = torch.stack([expert(x_proj) for expert in self.experts], dim=1)  # [B, num_experts, hidden_dim, H, W]
        
        gates_full = torch.zeros(B, self.num_experts, device=x_proj.device, dtype=x_proj.dtype)
        gates_full.scatter_(1, topk_idx, gates_topk)
        gates_expanded = gates_full.view(B, self.num_experts, 1, 1, 1)
        moe_output = torch.sum(expert_outputs * gates_expanded, dim=1)
        
        fused = self.output_proj(moe_output)  # [B, input_dim, H, W]
        
        if return_gates:
            return fused, gates_full
        return fused

