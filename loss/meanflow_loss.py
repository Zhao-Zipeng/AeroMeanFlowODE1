"""MeanFlow 条件轨迹学习：分布监督 + 部署端点的真实轨迹/评分优化。

入口 forward_meanflow_loss 复用同一个 head 完成两次用途不同的计算：
随机 t 的 terminal/JVP 学习分布；t=1 的 forward 生成候选并计算轨迹与评分。
z_t=(1-t)*a+t*epsilon，v=epsilon-a，g_target=clip(sg[z_t+(t-1)*v-t*D_t g],-5,5)。
采用 fixed-b=0 的 g=z_t-u 参数化；仅在部署端点 t=1 时 g 表示生成的终端。
没有 Q-learning、独立 Teacher、越界惩罚或目标侧 JVP 反传。
"""

import torch

from loss.aero_flow_loss import DIMENSIONS, student_objective
from policy.flow_planning import canonical_true_planning_cost
from policy.flow_trainer import sample_flow_targets


def meanflow_identity_loss(head, condition, target, noise, t, valid, configuration):
    """给定抽样结果计算 identity，便于独立核对公式和 JVP 的方向。

    target/noise: [B,15,1,9]；t: [B,15,1,1]；valid: [B,15]。
    返回可反传 loss、日志 terms、已 detach 的诊断 details；不执行 optimizer.step。
    """
    if not valid.any():
        raise ValueError("MeanFlow requires at least one valid target primitive")
    if not all(torch.isfinite(x).all() for x in (condition, target, noise, t)):
        raise FloatingPointError("Non-finite MeanFlow input")
    # 时间方向与旧 FM 相反：t=0 是目标 a，t=1 是噪声 epsilon。
    z = (1 - t) * target + t * noise
    velocity = noise - target
    # JVP 同时得到 g 及 D_t g = (∂g/∂z)*v + ∂g/∂t，不显式构造整个 Jacobian。
    # condition 作为闭包变量在流时间求导时固定；若主干解冻，预测侧仍能向 h 反传。
    prediction, derivative = torch.func.jvp(
        lambda x, time: head.terminal(condition, x, time),
        (z, t), (velocity, torch.ones_like(t)))
    # fixed-b=0：g=z-u，MeanFlow identity 为 u=v-t*D_t u。
    # D_t u=v-D_t g，代入得到 g_target=z+(t-1)*v-t*D_t g。
    # 注意 a=z-t*v；z+(t-1)*v=a+(2*t-1)*v，不能把该项替换为 a。
    # 完整目标先 detach，再按参考实现限幅到 [-5,5]，减弱极端 JVP 目标的影响。
    # 仅限幅监督目标，不截断 prediction；这不是轨迹越界损失或参数梯度裁剪。
    regression_target = (z + (t - 1) * velocity - t * derivative).detach()
    regression_target = regression_target.clamp(-5.0, 5.0)
    # 先平均九维误差，再按有效 primitive 平均；无效 primitive 占位值不参与归约。
    mse = (prediction - regression_target).square().mean(-1)
    # 自适应权重只改变当前误差的梯度尺度，detach 后不对权重求导；power=0 即普通 MSE。
    weight = (mse.detach() + configuration.meanflow_epsilon).pow(-configuration.meanflow_adaptive_power)
    loss = (weight * mse)[valid].mean()
    if not torch.isfinite(loss):
        raise FloatingPointError("Non-finite MeanFlow objective")
    # raw MSE 指对限幅后目标的未加权误差；JVP 日志保留原始导数大小。
    # 这些诊断分项不要重新相加到总 loss。
    dimensions = (prediction.detach() - regression_target).square()[valid].mean(dim=(0, 1))
    terms = {"meanflow": loss, "meanflow_raw_mse": mse.detach()[valid].mean(),
             "meanflow_jvp_rms": derivative.detach()[valid].square().mean().sqrt()}
    terms.update({f"meanflow_dimension/{name}": value for name, value in zip(DIMENSIONS, dimensions)})
    return loss, terms, {"meanflow_target": regression_target, "meanflow_time": t.detach()}


def forward_meanflow_loss(policy, objective, batch, condition, noise, configuration, generator=None):
    """总入口：返回 (loss, terms, details, prediction, costs, None)。

    最后 None 对齐旧 trainer 的 Teacher 返回位置，不表示存在一个空 Teacher 网络。
    noise 是外部抽好的部署端点噪声 [B,15,K,9]；generator 专用于分布监督抽样。
    """
    valid = batch["flow_primitive_valid"]
    # 每个方向按缓存权重抽一个 a，不对多个目标先求均值；K_train 不决定此处抽样数。
    target = sample_flow_targets(batch["flow_target_params"], batch["flow_target_weights"],
                                 batch["flow_target_valid_mask"], valid, generator)
    # 与后面的端点 noise 独立：一个用于 identity，一个用于实际候选轨迹优化。
    epsilon = torch.randn(target.shape, device=target.device, dtype=target.dtype, generator=generator)
    shape = (*target.shape[:-1], 1)
    # steps 只控制训练时间抽样网格；无论此值多大，部署始终一次前向。
    steps = configuration.meanflow_time_steps
    if steps:
        t = torch.randint(1, steps + 1, shape, device=target.device, generator=generator).to(target.dtype) / steps
    else:
        t = torch.rand(shape, device=target.device, dtype=target.dtype, generator=generator)
    mf, mf_terms, mf_details = meanflow_identity_loss(
        policy.student_head, condition, target, epsilon, t, valid, configuration)
    # 只有 t=1 输出作为物理候选；随机中间 t 的 g 不送入 YOPOLoss。
    prediction = policy.student_head(condition, noise, t=1.0)
    costs = canonical_true_planning_cost(policy, objective, prediction["e"], batch)
    # teacher_e=None 复用旧路径的轨迹/评分公式，同时关闭蒸馏。
    # costs 中 J 保留梯度用于轨迹项；评分标签的 detach 在 student_objective 内完成。
    planning_score, terms, details = student_objective(prediction, None, costs, configuration)
    loss = configuration.lambda_mf * mf + planning_score
    if not torch.isfinite(loss):
        raise FloatingPointError("Non-finite MeanFlow joint objective")
    # 只保留 MeanFlow 总损失名称；weighted/* 是可视化贡献，不额外参与 backward。
    del terms["student_total"]
    terms.update(mf_terms)
    terms.update(meanflow_total=loss)
    terms["weighted/meanflow"] = configuration.lambda_mf * mf.detach()
    details.update(mf_details)
    return loss, terms, details, prediction, costs, None
