"""共用物理轨迹成本与 SoftMin / 调和排序损失；保留旧 Phase 8 积分采样工具。

MeanFlow 调用 canonical_true_planning_cost 及所选轨迹归约；
不会调用这里的 Euler 采样函数或 flow_plan_objective。
"""

import torch
from torch.nn import functional as F

from policy.state_transform import state_body2world


def sample_flow_candidates_differentiable(head, condition, num_samples=4, num_steps=4,
                                          noise=None, generator=None):
    """Explicit Euler integration with an intact graph from samples to Flow parameters."""
    if num_samples < 1 or num_steps < 1:
        raise ValueError('num_samples and num_steps must be positive')
    shape = (condition.shape[0], 15, num_samples, 9)
    if noise is None:
        samples = torch.randn(shape, device=condition.device, dtype=condition.dtype,
                              generator=generator)
    else:
        if noise.shape != shape or noise.device != condition.device or noise.dtype != condition.dtype:
            raise ValueError('Planning noise must match [B,15,K,9] and condition device/dtype')
        samples = noise
    if not torch.isfinite(samples).all():
        raise FloatingPointError('Non-finite planning noise')
    for step in range(num_steps):
        samples = samples + head(samples, step / num_steps, condition) / num_steps
    if not torch.isfinite(samples).all():
        raise FloatingPointError('Non-finite differentiable Flow candidates')
    return samples


def _as_vector(value, count, name):
    value = value.reshape(-1)
    if value.numel() == 1 and count != 1:
        value = value.expand(count)
    if value.numel() != count:
        raise ValueError(f'{name} cost must contain {count} values')
    return value


def canonical_true_planning_cost(model, objective, normalized_candidates, batch,
                                 vertical_goal_weight=0.0, vertical_goal_deadzone_m=0.0,
                                 safety_cost_scale=1.0):
    """Reuse StateTransform and YOPOLoss with the stable seed-major 15-primitive layout.

    MeanFlow 的轨迹/评分标签、原 AERO 基线以及旧 Teacher/Student 评估共用此函数：
    raw e [B,15,K,9] -> clamp -> body terminal -> world terminal -> Poly5/YOPOLoss。
    当 vertical_goal_weight > 0 时，对终点世界系高度偏离 goal_z 施加常驻 Smooth-L1 惩罚，
    堵死远端 GuidanceLoss (perp_weight=0) 的爬天逃逸漏洞，同时保持默认 0.0 100% 兼容历史实验。
    """
    if (normalized_candidates.ndim != 4 or normalized_candidates.shape[1] != 15
            or normalized_candidates.shape[-1] != 9):
        raise ValueError('Planning candidates must have shape [B,15,K,9]')
    batch_size, _, candidates, _ = normalized_candidates.shape
    required = ('position', 'rotation', 'state', 'map_id')
    if any(key not in batch for key in required):
        raise KeyError(f'Planning batch requires {required}')
    position = batch['position']
    rotation = batch['rotation']
    state = batch['state']
    map_id = batch['map_id']
    if (position.shape != (batch_size, 3) or rotation.shape != (batch_size, 3, 3)
            or state.shape != (batch_size, 9) or map_id.shape != (batch_size, 3)):
        raise ValueError('Invalid planning observation shapes')

    # This is the existing formal inference boundary; no tanh/atanh is introduced.
    # clamp 外侧对应坐标的梯度为零；MeanFlow 还依赖分布学习信号，不能认为轨迹项
    # 必然拉回所有越界值。本函数不添加边界 loss，raw OOR 只用于诊断。
    projected = normalized_candidates.clamp(-1, 1)
    local = model.state_transform.pred_to_endstate_flow(projected).permute(0, 2, 1, 3)
    # [B,15,K,9] -> [B,K,15,9]，让每组连续 15 条轨迹属于同一观测/同一 noise slot。
    # SafetyLoss 以连续 15 条分组查地图，不能直接把原 [B,15,K,9] reshape 展平。
    flat_count = batch_size * candidates * 15
    local = local.reshape(flat_count, 9)
    rotation_all = rotation[:, None, None].expand(-1, candidates, 15, -1, -1).reshape(
        flat_count, 3, 3)
    position_all = position[:, None, None].expand(-1, candidates, 15, -1).reshape(flat_count, 3)
    terminal_position, terminal_velocity, terminal_acceleration = state_body2world(
        position_all, rotation_all, local[:, :3], local[:, 3:6], local[:, 6:9])
    # 每条终端排列为三行 [pT;vT;aT]、三列 [x,y,z]，是 Poly5 的边界条件。
    terminal = torch.stack((terminal_position, terminal_velocity, terminal_acceleration), dim=1)

    # state 的布局是 [v,a,相对目标]；goal 是相对位移，需要加当前位置转回世界坐标。
    goal, velocity, acceleration = state_body2world(
        position, rotation, state[:, 6:9], state[:, :3], state[:, 3:6])
    initial = torch.stack((position, velocity, acceleration), dim=1)
    initial = initial[:, None, None].expand(-1, candidates, 15, -1, -1).reshape(
        flat_count, 3, 3)
    goal = goal[:, None, None].expand(-1, candidates, 15, -1).reshape(flat_count, 3)
    # SafetyLoss groups every contiguous set of 15 primitives into one map query.
    # 每个观测复制 K 个地图组，每组内部含 15 个 primitive；组数是 B*K 而非 B*15*K。
    map_groups = map_id[:, None].expand(-1, candidates, -1).reshape(batch_size * candidates, 3)
    # YOPOLoss 计算平滑、避障、目标引导三部分；这里返回的分量已经含原损失权重。
    smooth, safe, guidance = objective(initial, terminal, goal, map_groups)
    guidance = _as_vector(guidance, flat_count, 'goal')
    if float(vertical_goal_weight) > 0.0:
        z_diff = (terminal_position[:, 2] - goal[:, 2]).abs()
        deadzone = float(vertical_goal_deadzone_m)
        if deadzone > 0.0:
            z_diff = F.relu(z_diff - deadzone)
        z_pen = float(vertical_goal_weight) * F.smooth_l1_loss(
            z_diff, torch.zeros_like(z_diff), beta=0.5, reduction='none')
        guidance = guidance + z_pen
    safe_vec = _as_vector(safe, flat_count, 'safe')
    if float(safety_cost_scale) != 1.0:
        safe_vec = safe_vec * float(safety_cost_scale)
    components = {
        'safe': safe_vec,
        'smooth': _as_vector(smooth, flat_count, 'smooth'),
        'goal': guidance,
    }
    # 将成本从计算时的 [B,K,15] 转回网络使用的 [B,15,K]，否则 c 的标签会错位。
    components = {name: value.reshape(batch_size, candidates, 15).transpose(1, 2)
                  for name, value in components.items()}
    total = components['safe'] + components['smooth'] + components['goal']
    finite = torch.isfinite(projected).all(-1)
    finite &= torch.isfinite(total)
    for value in components.values():
        finite &= torch.isfinite(value)
    nonfinite_count = int((~finite).sum().item())
    if nonfinite_count:
        raise FloatingPointError(f'Non-finite true planning cost for {nonfinite_count} candidates')
    return {
        'raw_candidates': normalized_candidates,
        'projected_candidates': projected,
        'physical_terminal': local.reshape(batch_size, candidates, 15, 9).transpose(1, 2),
        'components': components,
        'total': total,
        'valid_candidates': finite,
        'nonfinite_count': nonfinite_count,
    }


def detached_softmin_planning_loss(plan_cost, valid_candidates, primitive_valid=None,
                                   tau_plan=0.2, obs_weights=None):
    """Per-primitive SoftMin: detach weights, never the true planning costs.

    每个 primitive 在 K 维取 softmax(-J/tau)，然后加权成本、平均所有有效 primitive。
    这里不是 -tau*logsumexp(-J/tau) 本身；权重 stopgrad 后有 dL/dJ=w/有效组数。
    不使用预测 c 计算权重，防止评分误差直接支配真实规划更新。
    """
    if plan_cost.ndim != 3 or valid_candidates.shape != plan_cost.shape:
        raise ValueError('Planning cost and validity must have shape [B,15,K]')
    if tau_plan <= 0:
        raise ValueError('tau_plan must be positive')
    if not torch.isfinite(plan_cost).all():
        raise FloatingPointError('Non-finite planning cost')
    if primitive_valid is None:
        primitive_valid = valid_candidates.any(-1)
    if primitive_valid.shape != plan_cost.shape[:2]:
        raise ValueError('Primitive validity shape mismatch')
    if (primitive_valid & ~valid_candidates.any(-1)).any():
        raise ValueError('A valid primitive has no valid planning candidate')
    # 成本越小，负成本越大，softmax 权重越高；tau 越小，越偏向每组的最低成本候选。
    logits = (-plan_cost / tau_plan).masked_fill(~valid_candidates, float('-inf'))
    # detach 的是“如何分配注意力”的权重，不是被加权的 J；后续仍能向终端参数回传。
    weights = torch.softmax(logits, dim=-1).masked_fill(~valid_candidates, 0).detach()
    # K=1 时权重为 1，退化为直接优化该 primitive 唯一候选的真实成本。
    primitive_loss = (weights * plan_cost).sum(-1)
    if not primitive_valid.any():
        raise ValueError('No valid primitive groups for planning loss')
    if obs_weights is None:
        loss = primitive_loss[primitive_valid].mean()
    else:
        w_obs = obs_weights.to(primitive_loss.dtype)[:, None].expand_as(primitive_loss)
        w_valid = w_obs.masked_fill(~primitive_valid, 0.0)
        loss = (primitive_loss * w_valid).sum() / w_valid.sum().clamp_min(1e-8)
    if not torch.isfinite(loss):
        raise FloatingPointError('Non-finite detached SoftMin planning loss')
    return loss, {
        'plan_weights': weights,
        'primitive_plan_loss': primitive_loss,
        'primitive_valid': primitive_valid,
        'valid_primitive_ratio': primitive_valid.float().mean().item(),
        'valid_candidate_ratio': valid_candidates.float().mean().item(),
    }


def detached_harmonic_planning_loss(plan_cost, valid_candidates, primitive_valid=None, obs_weights=None):
    """Per-primitive harmonic Best-of-k cost, with symmetric exact-tie gradients.

    对 K 个独立候选的所有 m 元子集平均最小成本，再对 m=1..K 按 1/m 组合，
    恰好得到 sum_i J_(i)/(i*H_K)，其中成本升序，第 1 名最好。
    这是可微成本的路径导数目标，不是把 TailRL 的 score-function advantage 乘到 J。
    权重按真实 J 的排名计算并 detach；J 本身保留到生成器的梯度。
    平局取该名次段权重均值（全平局为均匀权重），不以样本索引打破对称性。
    有效 mask 仅表示数值有效；不代表物理安全。非有限成本一律拒绝。
    """
    if plan_cost.ndim != 3 or valid_candidates.shape != plan_cost.shape or plan_cost.shape[-1] < 1:
        raise ValueError('Planning cost and validity must have shape [B,15,K] with K >= 1')
    if valid_candidates.dtype != torch.bool:
        raise ValueError('Candidate validity must be boolean')
    if not torch.isfinite(plan_cost).all():
        raise FloatingPointError('Non-finite planning cost')
    if primitive_valid is None:
        primitive_valid = valid_candidates.any(-1)
    if primitive_valid.shape != plan_cost.shape[:2] or primitive_valid.dtype != torch.bool:
        raise ValueError('Primitive validity must be boolean with shape [B,15]')
    if (primitive_valid & ~valid_candidates.any(-1)).any():
        raise ValueError('A valid primitive has no valid planning candidate')
    if not primitive_valid.any():
        raise ValueError('No valid primitive groups for planning loss')

    with torch.no_grad():
        sorted_cost, order = plan_cost.masked_fill(~valid_candidates, float('inf')).sort(dim=-1)
        sorted_valid = valid_candidates.gather(-1, order)
        indices = torch.arange(plan_cost.shape[-1], device=plan_cost.device).expand_as(order)
        rank_weights = (indices.to(plan_cost.dtype) + 1).reciprocal() * sorted_valid
        rank_weights = rank_weights / rank_weights.sum(-1, keepdim=True).clamp_min(1)

        # 排序后平局连续。前缀和求每段质量，避免 K² 比较和 scatter_add 原子归约。
        boundary = sorted_cost[..., 1:] != sorted_cost[..., :-1]
        edge = torch.ones_like(sorted_valid[..., :1])
        starts = torch.where(torch.cat((edge, boundary), -1), indices, 0).cummax(-1).values
        ends = torch.where(torch.cat((boundary, edge), -1), indices, plan_cost.shape[-1] - 1)
        ends = ends.flip(-1).cummin(-1).values.flip(-1)
        prefix = torch.cat((torch.zeros_like(rank_weights[..., :1]), rank_weights.cumsum(-1)), -1)
        tied_weights = (prefix.gather(-1, ends + 1) - prefix.gather(-1, starts)) / (ends - starts + 1)
        weights = torch.zeros_like(plan_cost).scatter(-1, order, tied_weights)
        weights.masked_fill_(~valid_candidates, 0)

    primitive_loss = (weights * plan_cost).sum(-1)
    if obs_weights is None:
        loss = primitive_loss[primitive_valid].mean()
    else:
        w_obs = obs_weights.to(primitive_loss.dtype)[:, None].expand_as(primitive_loss)
        w_valid = w_obs.masked_fill(~primitive_valid, 0.0)
        loss = (primitive_loss * w_valid).sum() / w_valid.sum().clamp_min(1e-8)
    if not torch.isfinite(loss):
        raise FloatingPointError('Non-finite harmonic planning loss')
    return loss, {
        'plan_weights': weights,
        'primitive_plan_loss': primitive_loss,
        'primitive_valid': primitive_valid,
        'valid_primitive_ratio': primitive_valid.float().mean().item(),
        'valid_candidate_ratio': valid_candidates.float().mean().item(),
    }


def flow_plan_objective(flow_head, condition, target_batch, planning_batch, model,
                        planning_objective, lambda_plan=0.01, tau_plan=0.2,
                        k_plan=4, num_steps=4, fm_generator=None, plan_generator=None,
                        plan_noise=None):
    """Combine unchanged Phase 7 Flow Matching with weak true-cost refinement."""
    from policy.flow_trainer import flow_matching_loss

    if lambda_plan < 0:
        raise ValueError('lambda_plan must be non-negative')
    fm_loss, fm_details = flow_matching_loss(flow_head, condition, target_batch, fm_generator)
    if fm_loss is None:
        raise ValueError('No valid Flow Matching primitives')
    if lambda_plan == 0:
        return fm_loss, {'L_FM': fm_loss, 'L_plan': None, 'fm': fm_details,
                         'planning': None}
    candidates = sample_flow_candidates_differentiable(
        flow_head, condition, k_plan, num_steps, plan_noise, plan_generator)
    costs = canonical_true_planning_cost(model, planning_objective, candidates, planning_batch)
    plan_loss, plan_details = detached_softmin_planning_loss(
        costs['total'], costs['valid_candidates'], target_batch['flow_primitive_valid'], tau_plan)
    total = fm_loss + lambda_plan * plan_loss
    if not torch.isfinite(total):
        raise FloatingPointError('Non-finite Phase 8 total loss')
    return total, {'L_FM': fm_loss, 'L_plan': plan_loss, 'fm': fm_details,
                   'planning': costs | plan_details}
