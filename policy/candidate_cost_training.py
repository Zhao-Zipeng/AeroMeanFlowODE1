"""旧 Phase 9 的独立评分训练工具，并提供 MeanFlow 共用的 listwise 排序损失。

MeanFlow 只调用 listwise_ranking_cross_entropy，不调用冻结候选生成/独立 CostHead 流程。
评分标签由当前 MeanFlow 候选的真实成本产生，所以候选池会随训练变化。
"""

import torch
from torch.nn import functional as F

from policy.flow_planning import canonical_true_planning_cost


def freeze_for_candidate_cost_training(model):
    """Freeze the complete policy except CandidateCostHead parameters and buffers."""
    model.requires_grad_(False)
    model.candidate_cost_head.requires_grad_(True)
    model.eval()
    model.candidate_cost_head.train()
    frozen = [name for name, parameter in model.named_parameters()
              if not parameter.requires_grad]
    trainable = [name for name, parameter in model.named_parameters()
                 if parameter.requires_grad]
    if not trainable or any(not name.startswith('candidate_cost_head.') for name in trainable):
        raise RuntimeError('Phase 9 permits only candidate_cost_head.* trainable parameters')
    report = {
        'frozen_parameters': frozen,
        'trainable_parameters': trainable,
        'total_parameter_count': sum(parameter.numel() for parameter in model.parameters()),
        'trainable_parameter_count': sum(
            parameter.numel() for parameter in model.parameters() if parameter.requires_grad),
    }
    print('Frozen modules: image_backbone, state_backbone, fusion_moe, yopo_head, flow_head')
    print('Trainable module: candidate_cost_head')
    print('Trainable parameters:', trainable)
    print('Total parameter count:', report['total_parameter_count'])
    print('Trainable parameter count:', report['trainable_parameter_count'])
    return report


@torch.no_grad()
def frozen_candidate_supervision(model, planning_objective, batch, num_samples=4,
                                 num_steps=4, noise=None, generator=None):
    """Generate detached Flow samples, condition tokens, and privileged true labels."""
    if num_samples < 1 or num_steps < 1:
        raise ValueError('Candidate count and Euler steps must be positive')
    if noise is not None and generator is not None:
        raise ValueError('Provide either fixed candidate noise or a generator, not both')
    condition = model.extract_condition(batch['depth'], batch['state']).detach()
    if noise is None:
        shape = (condition.shape[0], 15, num_samples, 9)
        noise = torch.randn(shape, device=condition.device, dtype=condition.dtype,
                            generator=generator)
    raw = model.flow_head.sample(condition, num_samples, num_steps, noise)
    planning_batch = {key: batch[key] for key in ('position', 'rotation', 'state', 'map_id')}
    labels = canonical_true_planning_cost(
        model, planning_objective, raw, planning_batch)
    result = {
        'condition': condition,
        'condition_tokens': condition.flatten(2).transpose(1, 2).detach(),
        'raw_candidates': raw.detach(),
        'candidates': labels['projected_candidates'].detach(),
        'true_total': labels['total'].detach(),
        'true_components': {
            name: value.detach() for name, value in labels['components'].items()
        },
        'valid_candidates': labels['valid_candidates'].detach(),
        'nonfinite_count': labels['nonfinite_count'],
    }
    if any(value.requires_grad for value in (
            result['condition'], result['condition_tokens'], result['raw_candidates'],
            result['candidates'], result['true_total'])):
        raise RuntimeError('Frozen Phase 9 supervision unexpectedly retains autograd state')
    return result


def listwise_ranking_cross_entropy(predicted_cost, true_cost, valid_candidates,
                                   tau_rank=0.2):
    """每个观测内全部 15*K 候选的排序交叉熵；成本越小，对应目标概率越大。

    输入均为 [B,15,K]；总成本 c/J 和安全成本 c_safe/J_safe 分别调用一次。
    tau_rank 控制分布尖锐程度，lambda_rank 等系数由外层评分系统合成时施加。
    """
    if predicted_cost.shape != true_cost.shape or valid_candidates.shape != true_cost.shape:
        raise ValueError('Predicted cost, true cost, and validity must have identical [B,15,K] shape')
    if predicted_cost.ndim != 3 or predicted_cost.shape[1] != 15 or tau_rank <= 0:
        raise ValueError('Ranking expects [B,15,K] costs and positive tau_rank')
    if not torch.isfinite(predicted_cost).all() or not torch.isfinite(true_cost).all():
        raise FloatingPointError('Non-finite values in listwise ranking')
    # 合并 primitive 与噪声维，排序范围与推理 global argmin 的候选范围一致。
    # 这与 trajectory 内仅在每个方向的 K 个候选之间加权不同。
    predicted = predicted_cost.flatten(1)
    target = true_cost.flatten(1)
    valid = valid_candidates.flatten(1)
    valid_observation = valid.sum(-1) >= 2
    if not valid_observation.any():
        raise ValueError('No observation has at least two valid candidates for ranking')
    rank_predicted = predicted[valid_observation]
    rank_target = target[valid_observation]
    rank_valid = valid[valid_observation]
    true_logits = (-rank_target / tau_rank).masked_fill(~rank_valid, float('-inf'))
    predicted_logits = (-rank_predicted / tau_rank).masked_fill(
        ~rank_valid, float('-inf'))
    # 标签概率 detach，梯度只经 predicted_logits 回到评分分支/共享层。
    rank_target_probability = torch.softmax(true_logits, dim=-1).masked_fill(
        ~rank_valid, 0).detach()
    log_probability = torch.log_softmax(predicted_logits, dim=-1)
    # 排除无效项，避免概率为零乘 -inf 产生 NaN；有效 mask 不代表无碰撞。
    safe_log_probability = torch.where(
        rank_valid, log_probability, torch.zeros_like(log_probability))
    loss = -(rank_target_probability * safe_log_probability).sum(-1).mean()
    if not torch.isfinite(loss):
        raise FloatingPointError('Non-finite listwise ranking loss')
    target_probability = torch.zeros_like(target)
    target_probability[valid_observation] = rank_target_probability
    return loss, {
        'true_ranking_target': target_probability.detach(),
        'valid_observation': valid_observation,
        'valid_observation_ratio': valid_observation.float().mean().item(),
        'ranking_scope': int(predicted.shape[1]),
    }


def candidate_cost_objective(cost_head, supervision, lambda_rank=0.1, tau_rank=0.2):
    """SmoothL1 total-cost regression plus global listwise ranking supervision."""
    if lambda_rank < 0:
        raise ValueError('lambda_rank must be non-negative')
    for key in ('condition_tokens', 'candidates', 'true_total', 'valid_candidates'):
        if key not in supervision:
            raise KeyError(f'Missing CandidateCostHead supervision field: {key}')
    if any(supervision[key].requires_grad
           for key in ('condition_tokens', 'candidates', 'true_total')):
        raise ValueError('Condition, candidate, and true-cost labels must be detached')
    prediction = cost_head(supervision['condition_tokens'], supervision['candidates'])
    if any(not torch.isfinite(value).all() for value in prediction.values()):
        raise FloatingPointError('CandidateCostHead produced a non-finite output')
    valid = supervision['valid_candidates']
    if not valid.any():
        raise ValueError('No valid candidates for cost regression')
    regression = F.smooth_l1_loss(
        prediction['total_pred_cost'][valid], supervision['true_total'][valid])
    ranking, ranking_details = listwise_ranking_cross_entropy(
        prediction['total_pred_cost'], supervision['true_total'], valid, tau_rank)
    total = regression + lambda_rank * ranking
    if not torch.isfinite(total):
        raise FloatingPointError('Non-finite CandidateCostHead objective')
    return total, {
        'L_cost': regression,
        'L_rank': ranking,
        'prediction': prediction,
        'ranking': ranking_details,
        'valid_candidate_ratio': valid.float().mean().item(),
        'valid_observation_ratio': ranking_details['valid_observation_ratio'],
        'nan_inf_count': int(supervision.get('nonfinite_count', 0)),
    }


def candidate_safety_score(cost_head, prediction):
    """Return the part of the deployed score attributable to safety.

    CandidateCostHead's fourth output is already part of total_pred_cost.  Treating
    it as part of the safety score gives it an explicit target without inventing a
    binary collision threshold that the offline SafetyLoss does not define.
    """
    required = ('cost_components', 'feasible_logits', 'total_pred_cost')
    if any(key not in prediction for key in required):
        raise KeyError(f'CandidateCostHead prediction requires {required}')
    components = prediction['cost_components']
    logits = prediction['feasible_logits']
    if components.shape[:-1] != logits.shape or components.shape[-1] != 3:
        raise ValueError('CandidateCostHead component/logit shapes do not align')
    score = components[..., 0] + cost_head.unsafe_penalty * (1 - logits.sigmoid())
    reconstructed = score + components[..., 1] + components[..., 2]
    if not torch.allclose(reconstructed, prediction['total_pred_cost'], atol=1e-6,
                          rtol=1e-6):
        raise RuntimeError('Candidate safety score does not reconstruct deployed total cost')
    return score


def safety_aware_candidate_cost_objective(
        cost_head, supervision, lambda_rank=0.1, tau_rank=0.2,
        lambda_components=0.5, lambda_safety_rank=0.2,
        tau_safety_rank=0.2):
    """Phase 11 objective with explicit component and safety-order supervision.

    Flow candidates, condition tokens, and all true costs remain detached.  The
    deployed total score is unchanged; only CandidateCostHead is optimized.
    """
    if min(lambda_rank, lambda_components, lambda_safety_rank) < 0:
        raise ValueError('Safety-aware objective weights must be non-negative')
    required = ('condition_tokens', 'candidates', 'true_total',
                'true_components', 'valid_candidates')
    if any(key not in supervision for key in required):
        raise KeyError(f'Safety-aware supervision requires {required}')
    components = supervision['true_components']
    if set(components) != {'safe', 'smooth', 'goal'}:
        raise KeyError('True components must contain safe, smooth, and goal')
    detached = ('condition_tokens', 'candidates', 'true_total')
    if any(supervision[key].requires_grad for key in detached) or any(
            value.requires_grad for value in components.values()):
        raise ValueError('Safety-aware labels and CandidateCostHead inputs must be detached')

    prediction = cost_head(supervision['condition_tokens'], supervision['candidates'])
    if any(not value.isfinite().all() for value in prediction.values()):
        raise FloatingPointError('CandidateCostHead produced a non-finite output')
    valid = supervision['valid_candidates'].bool()
    if valid.shape != supervision['true_total'].shape or not valid.any():
        raise ValueError('Safety-aware objective requires valid [B,15,K] candidates')

    true_components = torch.stack(
        (components['safe'], components['smooth'], components['goal']), dim=-1)
    if true_components.shape != prediction['cost_components'].shape:
        raise ValueError('True and predicted cost-component shapes do not align')

    total_regression = F.smooth_l1_loss(
        prediction['total_pred_cost'][valid], supervision['true_total'][valid])
    component_regression = F.smooth_l1_loss(
        prediction['cost_components'][valid], true_components[valid])
    total_ranking, total_ranking_details = listwise_ranking_cross_entropy(
        prediction['total_pred_cost'], supervision['true_total'], valid, tau_rank)
    predicted_safety = candidate_safety_score(cost_head, prediction)
    safety_ranking, safety_ranking_details = listwise_ranking_cross_entropy(
        predicted_safety, components['safe'], valid, tau_safety_rank)

    total = (total_regression + lambda_rank * total_ranking
             + lambda_components * component_regression
             + lambda_safety_rank * safety_ranking)
    if not total.isfinite():
        raise FloatingPointError('Non-finite safety-aware CandidateCostHead objective')
    return total, {
        'L_cost': total_regression,
        'L_rank': total_ranking,
        'L_components': component_regression,
        'L_safety_rank': safety_ranking,
        'prediction': prediction,
        'predicted_safety_score': predicted_safety,
        'ranking': total_ranking_details,
        'safety_ranking': safety_ranking_details,
        'valid_candidate_ratio': valid.float().mean().item(),
        'valid_observation_ratio': total_ranking_details['valid_observation_ratio'],
        'nan_inf_count': int(supervision.get('nonfinite_count', 0)),
    }
