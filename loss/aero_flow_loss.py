"""共用轨迹/评分损失：MeanFlow 传 teacher_e=None，旧 distill 才计算蒸馏。

复用已有 FM 与坐标/轨迹成本函数，支持 SoftMin / 调和排序轨迹归约。
score label 必须 detach，但生成 head 的共享层必须保留 score 梯度。
MeanFlow 的分布项在 meanflow_loss.py 添加；此处返回的中间 total 只含轨迹与评分。

阅读 student_objective 时区分：
1. prediction["e"]：raw normalized [B,15,K,9]，蒸馏在此空间完成。
2. costs["total"]：解码后真实、已加权的轨迹成本 [B,15,K]，规划保留梯度。
3. score_label：同一个真实成本的 detached 副本，只监督 c，不反向改变标签。
terms 同时包含原始损失与诊断分解，不能把 terms 中所有值再相加作为总 loss。
"""

import torch
from torch.nn import functional as F

from policy.candidate_cost_training import listwise_ranking_cross_entropy
from policy.flow_planning import (canonical_true_planning_cost, detached_softmin_planning_loss,
                                  detached_harmonic_planning_loss)
from policy.flow_trainer import flow_matching_loss


DIMENSIONS = ("delta_yaw", "delta_pitch", "radius", "vx", "vy", "vz", "ax", "ay", "az")


def fm_dimension_losses(details, valid):
    """FM 的 9D MSE 分解；九项的平均值等于原始 L_FM。仅作日志，不改训练图。"""
    error = (details["v_pred"].detach() - (details["x1"] - details["x0"])).square()
    # valid [B,15]；索引后是 [有效 primitive 数,1,9]，留下 9 个维度分别记录。
    values = error[valid].mean(dim=(0, 1))
    return {f"fm_dimension/{name}": value for name, value in zip(DIMENSIONS, values)}


def student_objective(prediction, teacher_e, costs, configuration, obs_weights=None):
    """共享轨迹/评分定义；teacher_e=None 时仅返回轨迹和评分目标，供 MeanFlow 复用。

    提供 teacher_e 时保留原 raw normalized 9D 蒸馏；回归 reduction 均为 mean。
    """
    if teacher_e is not None and teacher_e.requires_grad:
        raise ValueError("Teacher terminal must be detached")
    if teacher_e is not None and teacher_e.shape != prediction["e"].shape:
        raise ValueError("Teacher/Student terminal shapes differ")
    if teacher_e is not None and not torch.isfinite(teacher_e).all():
        raise FloatingPointError("Non-finite Teacher target")
    valid = costs["valid_candidates"]
    # 此 valid 只表示数值有限，不代表轨迹无碰撞，也不同于缓存 target 的有效 mask。
    if not valid.any():
        raise ValueError("No valid Student candidates")
    if any(prediction[key].shape != valid.shape for key in ("c", "c_safe")):
        raise ValueError("Student scores must be [B,15,K]")
    # 布尔索引后 [B,15,K,9] 变成 [有效候选数,9]，MSE 平均候选和九个参数维。
    # 蒸馏只要求同噪声下 Student 接近 Teacher，不直接表示避障是否成功。
    # None 分支的零标量仅为复用字典结构；不会纳入 MeanFlow 总目标，日志中也删除蒸馏项。
    distill = (F.mse_loss(prediction["e"][valid], teacher_e[valid])
               if teacher_e is not None else prediction["e"].new_zeros(()))
    # 轨迹项保留 J -> e -> 生成 head 的梯度，直接优化生成的 t=1 候选。
    if configuration.trajectory_weighting == "harmonic":
        trajectory, plan_details = detached_harmonic_planning_loss(
            costs["total"], valid, obs_weights=obs_weights)
    else:
        trajectory, plan_details = detached_softmin_planning_loss(
            costs["total"], valid, tau_plan=configuration.tau_plan, obs_weights=obs_weights)
    # 两种轨迹权重均只在每个 primitive 的 K 维归一化；ranking 在全部 15*K 上归一化。
    # label 的 detach 只切断标签端。c -> shared_trunk 的梯度保持开启。
    total_label = costs["total"].detach()
    safety_label = costs["components"]["safe"].detach()
    # safe 已乘原 YOPOLoss 的 wc 与速度换算系数，不能在这里再乘一次 wc。
    # 回归 c 与真实 J：小误差近似二次损失，大误差近似线性，降低极端成本的影响。
    # 当 score_underestimate_weight > 1.0 时，对 pred < target（低估碰撞/轨迹风险）加重惩罚，原生抑制 120 候选乐观偏置。
    under_w = float(getattr(configuration, "score_underestimate_weight", 1.0))
    c_pred, c_true = prediction["c"][valid], total_label[valid]
    cs_pred, cs_true = prediction["c_safe"][valid], safety_label[valid]
    score_elem = F.smooth_l1_loss(c_pred, c_true, reduction="none")
    safety_elem = F.smooth_l1_loss(cs_pred, cs_true, reduction="none")
    if under_w != 1.0:
        score_elem = score_elem * torch.where(c_pred < c_true, c_pred.new_tensor(under_w), c_pred.new_tensor(1.0))
        safety_elem = safety_elem * torch.where(cs_pred < cs_true, cs_pred.new_tensor(under_w), cs_pred.new_tensor(1.0))
    if obs_weights is not None:
        w_cand = obs_weights.to(c_pred.dtype)[:, None, None].expand_as(prediction["c"])[valid]
        w_sum = w_cand.sum().clamp_min(1e-8)
        score = (score_elem * w_cand).sum() / w_sum
        safety = (safety_elem * w_cand).sum() / w_sum
    else:
        score = score_elem.mean()
        safety = safety_elem.mean()
    # 排序监督关注候选之间谁更好；回归关注成本数值，两者共同训练 c。
    ranking, rank_details = listwise_ranking_cross_entropy(
        prediction["c"], total_label, valid, configuration.tau_rank)
    safe_ranking, _ = listwise_ranking_cross_entropy(
        prediction["c_safe"], safety_label, valid, configuration.tau_safe)
    # 这一层是评分系统内部合成，下一层才乘整个系统的 score_weight。
    score_system = (score + configuration.lambda_rank * ranking
                    + configuration.lambda_safe * safety
                    + configuration.lambda_safe_rank * safe_ranking)
    # teacher_e=None 时这里只合成轨迹+评分；外层 MeanFlow 再加 lambda_mf*MFI。
    # 旧蒸馏路径中这个 total 已是最终目标；terms 不能全部求和当作训练 loss。
    if teacher_e is None:
        total = configuration.trajectory_weight * trajectory + configuration.score_weight * score_system
    else:
        total = (configuration.lambda_distill * distill
                 + configuration.trajectory_weight * trajectory
                 + configuration.score_weight * score_system)
    if not torch.isfinite(total):
        raise FloatingPointError("Non-finite Student objective")
    terms = {"distill": distill, "trajectory": trajectory, "score": score,
             "ranking": ranking, "safety": safety, "safety_ranking": safe_ranking,
             "score_system": score_system, "student_total": total}
    # 日志同时展示原始量和最终总 loss 中的加权贡献，不改变 backward 的目标。
    terms.update({"weighted/distill": configuration.lambda_distill * distill.detach(),
                  "weighted/trajectory": configuration.trajectory_weight * trajectory.detach(),
                  "weighted/score_system": configuration.score_weight * score_system.detach(),
                  "weighted/score": configuration.score_weight * score.detach(),
                  "weighted/ranking": configuration.score_weight * configuration.lambda_rank * ranking.detach(),
                  "weighted/safety": configuration.score_weight * configuration.lambda_safe * safety.detach(),
                  "weighted/safety_ranking": configuration.score_weight * configuration.lambda_safe_rank * safe_ranking.detach()})
    # weights 已停止求导；下面分解仅写日志，不创建另一套用于优化的总损失。
    weights = plan_details["plan_weights"]
    primitive_valid = plan_details["primitive_valid"]
    group_weights = weights[primitive_valid]
    terms["planning/top1_weight"] = group_weights.amax(-1).mean()
    terms["planning/top3_weight"] = group_weights.topk(min(3, weights.shape[-1]), dim=-1).values.sum(-1).mean()
    terms["planning/effective_candidates"] = group_weights.square().sum(-1).reciprocal().mean()
    for name, value in costs["components"].items():
        # 复用 total 的同一组规划权重：三个子项之和才等于 L_trajectory。
        component = (weights * value.detach()).sum(-1)[primitive_valid].mean()
        terms[f"trajectory_component/{name}"] = component
        terms[f"weighted/trajectory_component/{name}"] = configuration.trajectory_weight * component
        # 所有候选的均值用于观察标签分布，与加权轨迹 loss 分开命名。
        terms[f"candidate_cost/{name}"] = value.detach()[valid].mean()
    terms["candidate_cost/total"] = total_label[valid].mean()
    if teacher_e is not None:
        dimension_mse = (prediction["e"].detach()[valid] - teacher_e[valid]).square().mean(0)
        terms.update({f"distill_dimension/{name}": value for name, value in zip(DIMENSIONS, dimension_mse)})
    else:
        # Direct MeanFlow training shares precisely the same planning/score definition.
        del terms["distill"], terms["weighted/distill"]
    obs_prim = plan_details["primitive_plan_loss"].detach()
    obs_valid_mask = plan_details["primitive_valid"]
    obs_plan_loss = (obs_prim.masked_fill(~obs_valid_mask, 0.0).sum(-1)
                     / obs_valid_mask.sum(-1).clamp_min(1))
    details = {"plan_weights": plan_details["plan_weights"],
               "obs_plan_loss": obs_plan_loss,
               "score_label": total_label, "safety_label": safety_label,
               "ranking_target": rank_details["true_ranking_target"]}
    return total, terms, details


def forward_student_loss(policy, objective, batch, condition, noise, configuration):
    """Teacher 必须使用 FM step 之后的参数，且与 Student 使用同一份 noise。

    返回顺序：总 loss、分项 terms、detach 边界 details、Student 输出、真实成本、Teacher e。
    调试断点建议放在 costs 之后：核对 e/c 形状、cost 分量、requires_grad 和越界比例。
    canonical_true_planning_cost 内部执行 clamp -> 原 StateTransform -> world -> YOPOLoss。
    原 ESDF 对有效地图域外采样点的惩罚为零，本函数不改变该已有成本定义。
    """
    # 先用更新后的 Teacher 在同一 condition/noise 下生成标签；不从缓存目标直接蒸馏 Student。
    teacher_e = policy.teacher_terminal(condition, noise, configuration.euler_steps)
    prediction = policy.student_head(condition, noise)
    # 真实成本同时有两种用途：保留梯度的规划目标，以及 detach 后的评分监督标签。
    costs = canonical_true_planning_cost(policy, objective, prediction["e"], batch)
    loss, terms, details = student_objective(prediction, teacher_e, costs, configuration)
    return loss, terms, details, prediction, costs, teacher_e


def gradient_pair_metrics(loss_a, loss_b, parameters):
    """同一参数点比较两项梯度；MeanFlow 传 MFI/轨迹，旧方法传蒸馏/轨迹。

    autograd.grad 不写入 parameter.grad；返回旧 distill 键名由 MeanFlow trainer 重命名。

    未使用的评分分支补零以对齐参数向量；cosine < 0 表示两个方向存在冲突。
    任一梯度为零时 cosine 未定义，返回 None，不用 0 伪装成正交。
    """
    parameters = list(parameters)
    # retain_graph=True 让同一前向图能连续求两组梯度；allow_unused 允许某些分支不参与某个损失。
    gradients = [torch.autograd.grad(loss, parameters, retain_graph=True, allow_unused=True)
                 for loss in (loss_a, loss_b)]
    # 按固定参数顺序展开后拼接，才能比较两个“整个网络更新方向”的夹角。
    vectors = [torch.cat([(torch.zeros_like(p) if g is None else g).detach().flatten()
                          for p, g in zip(parameters, values)]) for values in gradients]
    # 仅诊断归约用 float64，避免有限的大梯度在 float32 平方/点积时溢出。
    # 这不改变训练 precision、参数或用于 optimizer.step 的梯度。
    a, b = (vector.double() for vector in vectors)
    norm_a, norm_b = a.norm(), b.norm()
    denominator = norm_a * norm_b
    cosine = (torch.dot(a, b) / denominator).clamp(-1, 1).item() if denominator > 1e-12 else None
    return {"cosine": cosine, "distill_gradient_norm": norm_a.item(),
            "trajectory_gradient_norm": norm_b.item()}
