"""Action-Local SDE 引导的条件 MeanFlow / 0-JVP 联合损失。

整合 SDE_Policy (ICML 2026) 的三大机制与 AeroMeanFlow 的可微轨迹/评分优化：
1. L_drift（Eq. 7）：离线 Target V2 权重 Huber + 在线正优势（quantile-gated 真实代价）Huber，
   仅更新漂移头 mu，对扩散尺度 G_psi 梯度恒为零。
2. L_diff（Prop. 4.3）：带熵障 (1 - beta) * log(sigma) 的扩散校准损失，作用在截断残差
   r = u - sg(mu) 及非饱和内部坐标上，防止 beta=0 方差坍缩并在分叉口自适应放大覆盖宽度。
3. L_dist：支持条件 MeanFlow Identity + JVP（sde_terminal_mode="jvp"）与 Action-Local
   0-JVP Huber 端点回归（sde_terminal_mode="zero_jvp"，Prop. 4.2）两种对照路径。
4. L_follow：约束解码 Poly5 在前视 delta 处的实际加速度跟随采样提议 sg(u)。
5. L_trajectory + L_score_system：复用现有 Harmonic/SoftMin 轨迹规划与 listwise 成本排序损失。
"""

import math
import torch
from torch.nn import functional as F

from loss.aero_flow_loss import DIMENSIONS, student_objective
from policy.flow_planning import canonical_true_planning_cost


def sample_paired_flow_targets(params, u_targets, weights, valid_mask, primitive_valid, generator=None):
    """按缓存权重抽取同一目标索引 r，返回严格配对的 (target_e [B,15,1,9], target_u [B,15,1,3])。"""
    # 空方向也占一行以保持固定形状；其抽样结果在返回前清零。
    eligible = weights.masked_fill(~valid_mask, 0).masked_fill(~primitive_valid[..., None], 1)
    indices = torch.multinomial(eligible.flatten(0, 1), 1, generator=generator)
    indices = indices.reshape(*primitive_valid.shape, 1, 1)
    selected_e = params.gather(2, indices.expand(-1, -1, -1, params.size(-1)))
    selected_u = u_targets.gather(2, indices.expand(-1, -1, -1, u_targets.size(-1)))
    empty = ~primitive_valid[..., None, None]
    return selected_e.masked_fill(empty, 0), selected_u.masked_fill(empty, 0)


@torch.no_grad()
def extract_target_lookahead_actions(policy, batch):
    """从 Target V2 缓存终端解析提取 100ms 前视参考加速度 u* [B,15,R,3]（已 detach）。"""
    target_params = batch["flow_target_params"].clamp(-1.0, 1.0)
    physical = policy.state_transform.pred_to_endstate_flow(target_params)
    return policy.student_head.lookahead_op.acceleration_at(physical, batch["state"]).detach()


@torch.no_grad()
def cost_advantage_weights(plan_cost, valid_candidates, quantile=0.5, w_max=5.0):
    """按 SDE_Policy Eq. (7) 构造正优势 quantile-gated 权重 w_{j,k} [B,15,K]。

    在每个 primitive 的 K 个候选内部标准化负代价 A = -(J - mean) / std，
    仅对低于（优于）分位数阈值的正优势候选赋予正权重，避免碰撞高代价样本拉偏漂移或扩大扩散。
    若同组内所有候选代价相同（如 sigma=0），返回全零权重而不产生 NaN。
    """
    if plan_cost.ndim != 3 or valid_candidates.shape != plan_cost.shape:
        raise ValueError("plan_cost and valid_candidates must be [B,15,K]")
    if plan_cost.shape[-1] < 2:
        return torch.zeros_like(plan_cost)
    mask = valid_candidates.to(plan_cost.dtype)
    count = mask.sum(-1, keepdim=True).clamp_min(1.0)
    mean = (plan_cost * mask).sum(-1, keepdim=True) / count
    var = (((plan_cost - mean) * mask).square()).sum(-1, keepdim=True) / count
    std = var.sqrt()
    has_spread = (std > 1e-5) & (count >= 2.0)
    adv = torch.where(has_spread, -(plan_cost - mean) / std.clamp_min(1e-5), torch.zeros_like(plan_cost))
    adv = adv.masked_fill(~valid_candidates, 0.0)
    cq = torch.quantile(adv, quantile, dim=-1, keepdim=True)
    weights = (adv - cq).clamp(min=0.0, max=w_max) * mask
    weights = torch.where(has_spread, weights, torch.zeros_like(weights))
    return weights


def _masked_mean(values, mask):
    return values.masked_fill(~mask, 0).sum() / mask.sum().clamp_min(1)


def _cost_weighted_mean(values, weights):
    weight_sum = weights.sum()
    weighted_sum = (weights * values).sum()
    # 沿用原正权重归一化与阈值，空集合贡献为零。
    denominator = weight_sum.clamp_min(1e-8) + 1e-8
    return torch.where(weight_sum > 1e-8, weighted_sum / denominator, 0.0)


def sde_tube_losses(prediction, u_targets, target_weights, target_mask, primitive_valid,
                    costs, configuration, anchor_delta=None, anchor_perturbed=None,
                    offline_sde_out=None):
    """计算 Action-Local SDE 管的漂移损失 L_drift 与熵障扩散损失 L_diff。

    梯度隔离契约（SDE_Policy Prop. 4.3）：
    - L_drift 仅依赖 prediction["sde_mu"]，对 scale_net 参数梯度恒为 0；
    - L_diff 仅依赖 prediction["sde_sigma"] 与截断残差 sg(u - mu)，对 drift_net 参数梯度恒为 0。
    收缩锚点扰动契约（ODE Policy Eq. 7 × SDE_Policy Prop. 4.1）：
    - 当传入 anchor_delta [B,3] 且 sde_anchor_decay > 0 时，离线漂移目标按 u* + decay * delta 柔和收缩；
    - 当传入 anchor_perturbed [B] bool 时，离线熵障 diff_off 仅在未扰动干净样本上计算，避免注入噪声污染 sigma。
    """
    mu = prediction["sde_mu"]            # [B,15,3]
    sigma = prediction["sde_sigma"]      # [B,15,3]
    mu_off = offline_sde_out["mu"] if offline_sde_out is not None else mu
    sigma_off = offline_sde_out["sigma"] if offline_sde_out is not None else sigma
    u_sampled = prediction["sde_u"]      # [B,15,K,3] (detached)
    interior = prediction["sde_interior"]  # [B,15,K,3]
    acc_scale = float(configuration.sde_acc_scale) if hasattr(configuration, "sde_acc_scale") else 6.0
    beta = float(configuration.sde_beta)
    decay = float(getattr(configuration, "sde_anchor_decay", 0.0))
    zero = mu.new_zeros(())

    # 1. 离线 Target V2 加权 Huber 漂移损失（含可选几何衰减收缩目标；当在线状态随机化时使用离线条件对应的 mu_off）
    w_off = (target_weights.to(mu_off.dtype) * target_mask.to(mu_off.dtype)).detach()
    if anchor_delta is not None and decay > 0.0 and offline_sde_out is None:
        u_drift_targets = u_targets + decay * anchor_delta[:, None, None, :].to(u_targets.dtype)
    else:
        u_drift_targets = u_targets
    huber_off = F.smooth_l1_loss(
        mu_off.unsqueeze(2).expand_as(u_drift_targets) / acc_scale,
        u_drift_targets / acc_scale,
        beta=0.5, reduction="none").mean(-1)  # [B,15,R]
    drift_off = _masked_mean((w_off * huber_off).sum(-1), primitive_valid)

    # 2. 在线真实代价正优势加权 Huber 漂移损失（SDE_Policy Eq. 7）
    w_cost = cost_advantage_weights(
        costs["total"].detach(), costs["valid_candidates"],
        quantile=configuration.sde_cost_quantile)
    huber_cost = F.smooth_l1_loss(
        mu.unsqueeze(2).expand_as(u_sampled) / acc_scale,
        u_sampled / acc_scale,
        beta=0.5, reduction="none").mean(-1)  # [B,15,K]
    drift_cost = _cost_weighted_mean(huber_cost, w_cost)

    drift_loss = drift_off + configuration.sde_cost_drift_weight * drift_cost

    # 3. 熵障扩散校准损失 L_diff（SDE_Policy Prop. 4.3）
    if configuration.sde_diffusion_mode == "learned":
        mu_det = mu.detach()
        sig_exp = sigma.clamp_min(1e-4).unsqueeze(2)  # [B,15,1,3]
        entropy = (1.0 - beta) * sig_exp.log()
        mu_off_det = mu_off.detach()
        sig_off_exp = sigma_off.clamp_min(1e-4).unsqueeze(2)
        entropy_off = (1.0 - beta) * sig_off_exp.log()
        # 3a. 离线多目标组熵障项：稳定初始尺度并贴合多峰教师早段分散度
        # 若批次存在人工锚点扰动，仅在未扰动干净样本上校准离线尺度，防止把注入噪声误计为环境不确定性。
        multi = (w_off > 0).sum(-1) > 1  # [B,15]
        if anchor_perturbed is not None and offline_sde_out is None:
            multi = multi & (~anchor_perturbed[:, None])
        resid_off = u_targets - mu_off_det.unsqueeze(2)  # [B,15,R,3]
        barrier_off = 0.5 * (resid_off / sig_off_exp).square() + entropy_off
        diff_off = _masked_mean((w_off * barrier_off.mean(-1)).sum(-1), multi)

        # 3b. 在线代价正优势残差熵障项（仅在非饱和内部坐标 interior 上计算）
        w_int = w_cost.unsqueeze(-1) * interior.to(mu.dtype)  # [B,15,K,3]
        resid_cost = u_sampled - mu_det.unsqueeze(2)  # [B,15,K,3]
        barrier_cost = 0.5 * (resid_cost / sig_exp).square() + entropy
        diff_cost = _cost_weighted_mean(barrier_cost, w_int)

        cost_mix = float(configuration.sde_cost_diff_weight)
        diff_loss = (1.0 - cost_mix) * diff_off + cost_mix * diff_cost
    else:
        diff_off = zero
        diff_cost = zero
        diff_loss = zero

    terms = {
        "sde_drift": drift_loss,
        "sde_drift_off": drift_off.detach(),
        "sde_drift_cost": drift_cost.detach(),
        "sde_diff": diff_loss,
        "sde_diff_off": diff_off.detach(),
        "sde_diff_cost": diff_cost.detach(),
        "sde_sigma_mean": sigma.detach().mean(),
        "sde_sigma_p90": sigma.detach().quantile(0.9),
        "sde_interior_ratio": interior.float().mean(),
    }
    return drift_loss, diff_loss, terms


def _endpoint_mean(values, valid, sample_count):
    """在 B、方向与采样维归约，保留每个端点分量的均值。"""
    return values.masked_fill(~valid[..., None, None], 0).sum(dim=(0, 1, 2)) / sample_count


def conditional_meanflow_identity_loss(head, condition, target_e, target_u, noise, t, valid, configuration):
    """条件 MeanFlow Identity + JVP 分布监督（固定 condition 与 target_u 对 (z, t) 求导）。"""
    z = (1.0 - t) * target_e + t * noise
    velocity = noise - target_e
    u_fixed = target_u.detach()
    prediction, derivative = torch.func.jvp(
        lambda x, time: head.terminal(condition, x, time, u_fixed),
        (z, t), (velocity, torch.ones_like(t)))
    regression_target = (z + (t - 1.0) * velocity - t * derivative).detach().clamp(-5.0, 5.0)
    squared_error = (prediction - regression_target).square()
    mse = squared_error.mean(-1, keepdim=True)
    weight = (mse.detach() + configuration.meanflow_epsilon).pow(-configuration.meanflow_adaptive_power)
    sample_count = (valid.sum() * target_e.size(2)).clamp_min(1)
    loss = _endpoint_mean(weight * mse, valid, sample_count).squeeze(-1)
    dimensions = _endpoint_mean(squared_error.detach(), valid, sample_count)
    derivative_mse = _endpoint_mean(derivative.detach().square(), valid, sample_count)
    terms = {
        "meanflow": loss,
        "meanflow_raw_mse": dimensions.mean(),
        "meanflow_jvp_rms": derivative_mse.mean().sqrt(),
    }
    terms.update({f"meanflow_dimension/{name}": value for name, value in zip(DIMENSIONS, dimensions)})
    return loss, terms, {"meanflow_target": regression_target, "meanflow_time": t.detach()}


def zero_jvp_endpoint_loss(head, condition, target_e, target_u, valid, configuration):
    """Action-Local 0-JVP Huber 端点回归（SDE_Policy Prop. 4.2）：无 JVP、无中间时刻插值。"""
    zero_z = torch.zeros_like(target_e)
    prediction = head.terminal(condition, zero_z, 1.0, target_u.detach())
    huber = F.smooth_l1_loss(prediction, target_e, beta=0.5, reduction="none")
    sample_count = (valid.sum() * target_e.size(2)).clamp_min(1)
    loss = _endpoint_mean(huber, valid, sample_count).mean()
    dimensions = _endpoint_mean((prediction.detach() - target_e).square(), valid, sample_count)
    terms = {
        "meanflow": loss,
        "meanflow_raw_mse": dimensions.mean(),
        "meanflow_jvp_rms": loss.new_zeros(()),
    }
    terms.update({f"meanflow_dimension/{name}": value for name, value in zip(DIMENSIONS, dimensions)})
    return loss, terms, {"meanflow_target": target_e.detach(), "meanflow_time": target_e.new_ones((*target_e.shape[:-1], 1))}


def dispersive_loss(hidden, tau=0.5):
    """InfoNCE-L2 Dispersive Loss (Wang & He, 2025): 仅在 batch 观测维 B 上推开中间隐表征。

    对 [B, 15, K, H] 先沿 K 取均值得到观测级隐特征 [B, 15*H]，避免强行推开同观测下的 K 条候选；
    使用 ||a-b||^2 = ||a||^2 + ||b||^2 - 2 a·b 与 logsumexp，保证对角线反向零梯度无 NaN。
    """
    if hidden.ndim == 4:
        z = hidden.mean(dim=2).reshape(hidden.shape[0], -1)
    else:
        z = hidden.reshape(hidden.shape[0], -1)
    bsz = z.shape[0]
    if bsz < 2:
        return z.new_zeros(())
    sq_norm = z.pow(2).sum(dim=-1, keepdim=True)
    dist_sq = (sq_norm + sq_norm.transpose(0, 1) - 2.0 * (z @ z.transpose(0, 1))).clamp_min(0.0) / float(z.shape[-1])
    logits = (-dist_sq / float(tau)).reshape(-1)
    return torch.logsumexp(logits, dim=0) - math.log(logits.numel())


def action_follow_loss(policy, costs, u_sampled, batch):
    """约束生成终端解码出的 Poly5 在前视 delta 处的加速度跟随 SDE 提议 sg(u)。"""
    achieved = policy.student_head.lookahead_op.acceleration_at(
        costs["physical_terminal"], batch["state"])
    acc_scale = policy.student_head.acc_scale
    target_u = u_sampled.detach()
    valid = costs["valid_candidates"]
    huber = F.smooth_l1_loss(achieved / acc_scale, target_u / acc_scale, beta=0.5, reduction="none").mean(-1)
    loss = _masked_mean(huber, valid)
    mae = _masked_mean((achieved.detach() - target_u).norm(dim=-1), valid)
    return loss, mae


def forward_sde_meanflow_loss(policy, objective, batch, condition, noise, configuration,
                              generator=None, sde_noise=None, sde_generator=None,
                              obs_state=None, obs_weights=None,
                              offline_condition=None, online_batch=None):
    """Action-Local SDE 引导生成总损失入口；返回签名与 forward_meanflow_loss 完全一致。

    当传入 offline_condition / online_batch（online_state_randomization=True）时：
    - 离线缓存监督项（L_mf / L_drift_off / L_diff_off）使用缓存对应的 (batch, offline_condition)；
    - 在线物理 ESDF 轨迹与 Critic 监督项使用新鲜随机采样的 (online_batch, condition)。
    """
    cond_off = condition if offline_condition is None else offline_condition
    batch_on = batch if online_batch is None else online_batch
    valid = batch["flow_primitive_valid"]
    u_targets = extract_target_lookahead_actions(policy, batch)
    target_e, target_u = sample_paired_flow_targets(
        batch["flow_target_params"], u_targets,
        batch["flow_target_weights"], batch["flow_target_valid_mask"], valid, generator)

    if configuration.sde_terminal_mode == "jvp":
        epsilon = torch.randn(target_e.shape, device=target_e.device,
                              dtype=target_e.dtype, generator=generator)
        shape = (*target_e.shape[:-1], 1)
        steps = configuration.meanflow_time_steps
        if steps:
            t = torch.randint(1, steps + 1, shape, device=target_e.device,
                              generator=generator).to(target_e.dtype) / steps
        else:
            t = torch.rand(shape, device=target_e.device, dtype=target_e.dtype, generator=generator)
        mf, mf_terms, mf_details = conditional_meanflow_identity_loss(
            policy.student_head, cond_off, target_e, target_u, epsilon, t, valid, configuration)
    else:
        mf, mf_terms, mf_details = zero_jvp_endpoint_loss(
            policy.student_head, cond_off, target_e, target_u, valid, configuration)

    # 可选锚点收缩扰动（统一 ODE Policy Eq. 7 与 SDE_Policy Prop. 4.1）：
    # 仅以概率 p 扰动输入 SDE 头的 a0，物理代价仍按真实 state 评估；未扰动样本保持干净流形并校准 L_diff_off。
    a0 = batch_on["state"][:, 3:6]
    anchor_delta = None
    anchor_perturbed = None
    if (configuration.sde_anchor_noise_std > 0.0
            and configuration.sde_anchor_noise_prob > 0.0
            and policy.training):
        raw_delta = configuration.sde_anchor_noise_std * torch.randn(
            a0.shape, device=a0.device, dtype=a0.dtype, generator=sde_generator)
        if configuration.sde_anchor_noise_prob >= 1.0:
            anchor_perturbed = torch.ones((a0.shape[0],), device=a0.device, dtype=torch.bool)
            anchor_delta = raw_delta
        else:
            anchor_perturbed = (
                torch.rand((a0.shape[0],), device=a0.device, dtype=a0.dtype, generator=sde_generator)
                < configuration.sde_anchor_noise_prob
            )
            anchor_delta = raw_delta * anchor_perturbed.to(a0.dtype).unsqueeze(-1)
        a0_in = a0 + anchor_delta
    else:
        a0_in = a0

    v0_in = batch_on["state"][:, :3] if obs_state is None else obs_state[:, :3]
    prediction = policy.student_head(
        condition, noise, a0=a0_in, v0=v0_in, t=1.0,
        sde_noise=sde_noise, sde_generator=sde_generator)
    vertical_goal_weight = float(getattr(configuration, "vertical_goal_weight", 0.0))
    vertical_goal_deadzone_m = float(getattr(configuration, "vertical_goal_deadzone_m", 0.0))
    safety_cost_scale = float(getattr(configuration, "safety_cost_scale", 1.0))
    costs = canonical_true_planning_cost(
        policy, objective, prediction["e"], batch_on,
        vertical_goal_weight=vertical_goal_weight,
        vertical_goal_deadzone_m=vertical_goal_deadzone_m,
        safety_cost_scale=safety_cost_scale)
    planning_score, terms, details = student_objective(
        prediction, None, costs, configuration, obs_weights=obs_weights)

    offline_sde_out = None
    if offline_condition is not None:
        offline_sde_out = policy.student_head.sample_tube(
            cond_off, batch["state"][:, 3:6], num_samples=1, deterministic=True)
    drift_loss, diff_loss, sde_terms = sde_tube_losses(
        prediction, u_targets, batch["flow_target_weights"],
        batch["flow_target_valid_mask"], valid, costs, configuration,
        anchor_delta=anchor_delta, anchor_perturbed=anchor_perturbed,
        offline_sde_out=offline_sde_out)
    follow_loss, follow_mae = action_follow_loss(policy, costs, prediction["sde_u"], batch_on)

    loss = (configuration.lambda_mf * mf
            + planning_score
            + configuration.lambda_sde_drift * drift_loss
            + configuration.lambda_sde_diff * diff_loss
            + configuration.lambda_sde_follow * follow_loss)
    lambda_disp = float(getattr(configuration, "lambda_disp", 0.0))
    disp_loss = None
    if lambda_disp > 0.0 and "hidden" in prediction:
        disp_loss = dispersive_loss(prediction["hidden"], tau=float(getattr(configuration, "disp_tau", 0.5)))
        loss = loss + lambda_disp * disp_loss
    lambda_oor = float(getattr(configuration, "lambda_oor", 0.0))
    oor_loss = None
    if lambda_oor > 0.0:
        margin = float(getattr(configuration, "oor_margin", 0.95))
        e_oor = prediction.get("e_raw", prediction["e"])
        oor_loss = F.relu(e_oor.abs() - margin).square().mean()
        loss = loss + lambda_oor * oor_loss
    # 正常训练只读取一次判定结果；在失败时区分空标签批次与数值异常。
    has_targets = valid.any()
    if not (torch.isfinite(loss) & has_targets):
        if not has_targets:
            raise ValueError("SDE-MeanFlow requires at least one valid target primitive")
        raise FloatingPointError("Non-finite SDE-MeanFlow joint objective")

    del terms["student_total"]
    terms.update(mf_terms)
    terms.update(sde_terms)
    terms["sde_follow"] = follow_loss
    terms["sde_follow_mae_mps2"] = follow_mae
    if disp_loss is not None:
        terms["dispersive"] = disp_loss.detach()
        terms["weighted/dispersive"] = lambda_disp * disp_loss.detach()
    if oor_loss is not None:
        terms["oor_penalty"] = oor_loss.detach()
        terms["weighted/oor_penalty"] = lambda_oor * oor_loss.detach()
    terms["meanflow_total"] = loss
    terms["weighted/meanflow"] = configuration.lambda_mf * mf.detach()
    terms["weighted/sde_drift"] = configuration.lambda_sde_drift * drift_loss.detach()
    terms["weighted/sde_diff"] = configuration.lambda_sde_diff * diff_loss.detach()
    terms["weighted/sde_follow"] = configuration.lambda_sde_follow * follow_loss.detach()
    details.update(mf_details)
    return loss, terms, details, prediction, costs, None
