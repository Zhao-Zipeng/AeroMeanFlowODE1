# MoE架构融入指南

## 概述

本文档提供了将Mixture of Experts (MoE)架构融入YOPO网络的几种策略和建议。

## 当前架构分析

### 现有架构
- **Backbone**: ResNet18提取depth图像特征 `[B, 64, H, W]`
- **Head**: 3层Conv2d处理特征+obs，输出10维 `[B, 10, H, W]`
- **特点**: 简单高效，计算量小

### 已有MoE实现
- `MoETransformerEncoder.py`: 完整的Transformer+MoE实现
- 使用token序列方式，适合空间注意力建模

## 融入策略

### 策略一：渐进式融入（推荐⭐⭐⭐⭐⭐）

**位置**: 在Head部分使用MoE替代部分全连接层

**优点**:
- ✅ 改动最小，风险低
- ✅ 可以复用现有训练流程
- ✅ 便于A/B测试对比效果
- ✅ 计算量增加可控

**实现**:
```python
from policy.yopo_network_moe import YopoNetworkMoE

# 使用MoE版本
model = YopoNetworkMoE(
    observation_dim=9,
    output_dim=10,
    hidden_state=64,
    num_experts=4,      # 专家数量
    k_experts=2,        # Top-k激活
    use_moe=True,
)
```

**超参数建议**:
- `num_experts=4`: 4个专家，适合初期实验
- `k_experts=2`: Top-2激活，平衡性能和计算量
- 可以逐步增加到8个专家，k=2或3

**训练建议**:
1. 从预训练模型开始（如果有）
2. 使用较小的学习率（原学习率的0.5-0.8倍）
3. 添加load balancing loss（见下方）

---

### 策略二：完全替换为Transformer+MoE

**位置**: 使用`YopoMoETransformerPolicy`完全替换现有架构

**优点**:
- ✅ 利用空间注意力机制
- ✅ 不同专家可以关注不同空间区域
- ✅ 更强的表达能力

**缺点**:
- ⚠️ 计算量显著增加
- ⚠️ 需要重新训练
- ⚠️ 可能需要调整超参数

**实现**:
```python
from policy.models.MoETransformerEncoder import YopoMoETransformerPolicy

model = YopoMoETransformerPolicy(
    obs_dim=9,
    depth_in_ch=1,
    embed_dim=64,
    nhead=4,
    d_ff=128,
    num_layers=4,
    num_experts=4,
    k_experts=2,
    output_dim=10,
)
```

**注意**: 需要修改训练代码，因为返回格式包含`gates_list`

---

### 策略三：混合架构

**位置**: 在Backbone和Head之间，使用MoE处理多模态融合

**优点**:
- ✅ 不同专家学习不同的depth-obs特征组合
- ✅ 保持backbone和最终输出的兼容性
- ✅ 可以针对不同场景设计专家

**实现**:
```python
from policy.yopo_network_moe import YopoNetworkMoEV2

model = YopoNetworkMoEV2(
    observation_dim=9,
    output_dim=10,
    hidden_state=64,
    num_experts=4,
    k_experts=2,
    fusion_hidden_dim=256,  # 可调：MoE内部通道
)

# 推理时可观察 gate
endstate, score, gates = model(depth, obs, return_gates=True)
```

- `YopoMoEFusionBlock`: 以 `[B, hidden_state+obs_dim, H, W]` 为输入，MoE Router 依据多模态特征选择专家，输出与输入通道一致的融合特征。
- 融合后的特征再送入原始 `YopoHead`，保持输出逻辑与原模型一致。
- 如果 `obs` 仍为 `[B, obs_dim]`，网络会自动广播到与 `depth` 相同的空间尺寸。

---

### 策略四：专家分工设计

**设计思路**: 让不同专家专门处理不同场景

**可能的专家分工**:
1. **障碍物密集场景专家**: 处理复杂障碍物环境
2. **开阔场景专家**: 处理开阔空间导航
3. **高速场景专家**: 处理高速飞行
4. **低速精细控制专家**: 处理低速精细操作

**实现方式**:
- 在Router中加入场景特征（如速度、障碍物密度）
- 或者使用条件MoE，根据场景标签选择专家

---

## 训练建议

### 1. Load Balancing Loss

MoE需要确保所有专家都被使用，避免专家退化：

```python
def load_balancing_loss(gates, num_experts):
    """
    gates: [B, num_experts] - 每个样本的专家权重
    """
    # 计算每个专家的平均使用率
    expert_usage = gates.mean(dim=0)  # [num_experts]
    # 计算方差，鼓励均匀使用
    load_balance_loss = expert_usage.var()
    return load_balance_loss
```

### 2. 专家利用率监控

在训练过程中监控：
- 每个专家的平均激活率
- 专家激活的分布（是否均匀）
- Top-k选择的稳定性

### 3. 超参数调整

**学习率**:
- MoE层可能需要更小的学习率
- 建议使用分层学习率：Router < Experts < 其他层

**Batch Size**:
- MoE需要足够的batch size来稳定训练
- 建议batch size >= 32

**专家数量**:
- 从4个开始，逐步增加到8或16
- 观察性能提升和计算成本

---

## 实验建议

### 阶段一：验证可行性（策略一）
1. 使用`YopoNetworkMoE`替换原网络
2. 在小数据集上快速验证
3. 对比MoE vs 原始Head的性能

### 阶段二：优化超参数
1. 调整专家数量（4, 8, 16）
2. 调整Top-k值（1, 2, 3）
3. 优化学习率和load balancing权重

### 阶段三：深入优化（可选）
1. 尝试策略三（混合架构）
2. 实现专家分工设计
3. 考虑使用策略二（Transformer+MoE）

---

## 代码修改清单

### 最小改动（策略一）
1. ✅ 创建`moe_head.py`（已完成）
2. ✅ 创建`yopo_network_moe.py`（已完成）
3. ⬜ 修改`yopo_trainer.py`中的网络初始化
4. ⬜ 添加load balancing loss
5. ⬜ 添加专家利用率监控

### 完整替换（策略二）
1. ⬜ 修改`yopo_trainer.py`适配新的返回格式
2. ⬜ 调整超参数配置
3. ⬜ 修改测试代码

---

## 预期效果

### 性能提升
- **表达能力**: MoE可以学习更复杂的特征映射
- **泛化能力**: 不同专家可能在不同场景下表现更好
- **鲁棒性**: 专家多样性可能提高鲁棒性

### 计算成本
- **策略一**: 增加约20-30%计算量
- **策略二**: 增加约2-3倍计算量
- **策略三**: 增加约30-40%计算量

### 内存占用
- 专家数量 × 单专家参数量
- 4个专家约增加3倍Head部分的参数量

---

## 常见问题

### Q: 如何选择专家数量？
A: 从4个开始，如果性能提升明显，可以增加到8或16。注意计算成本和收益的平衡。

### Q: Top-k如何选择？
A: k=2是常用的选择。k=1可能专家利用不均，k=3或更大计算量增加明显。

### Q: 如何避免专家退化？
A: 使用load balancing loss，监控专家利用率，必要时调整loss权重。

### Q: 可以从预训练模型开始吗？
A: 可以，但需要重新初始化MoE部分（Router和Experts），其他部分可以加载预训练权重。

---

## 参考资料

- [Switch Transformers论文](https://arxiv.org/abs/2101.03961)
- [GShard论文](https://arxiv.org/abs/2006.16668)
- [MoE最佳实践](https://github.com/mistralai/mistral-src)

