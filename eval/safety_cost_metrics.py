"""Safety-specific regression, ranking, and deployed-selection diagnostics."""

import torch
from torch.nn import functional as F

from policy.candidate_cost_training import candidate_safety_score


def _summary(values):
    values = values.detach().double().reshape(-1)
    if not values.numel():
        return {'count': 0, 'mean': None, 'median': None, 'p90': None,
                'min': None, 'max': None}
    return {
        'count': values.numel(),
        'mean': values.mean().item(),
        'median': values.quantile(.5).item(),
        'p90': values.quantile(.9).item(),
        'min': values.min().item(),
        'max': values.max().item(),
    }


def _gather(values, indices):
    return values.gather(1, indices[:, None]).squeeze(1)


def _pairwise_accuracy(predicted, target, valid):
    values = []
    for row in range(predicted.shape[0]):
        indices = torch.where(valid[row])[0]
        if indices.numel() < 2:
            continue
        pred = predicted[row, indices]
        true = target[row, indices]
        pairs = torch.triu_indices(indices.numel(), indices.numel(), 1,
                                   device=pred.device)
        true_delta = true[pairs[0]] - true[pairs[1]]
        comparable = true_delta != 0
        if comparable.any():
            pred_delta = pred[pairs[0]] - pred[pairs[1]]
            values.append((pred_delta[comparable] * true_delta[comparable] > 0)
                          .double().mean())
    return _summary(torch.stack(values) if values else torch.empty(0))


def summarize_safety_predictions(cost_head, prediction, true_costs,
                                 valid_candidates, environment_id):
    """Measure explicit safety prediction and safety of deployed total argmin."""
    predicted_safety = candidate_safety_score(cost_head, prediction).detach()
    predicted_total = prediction['total_pred_cost'].detach()
    true_safety = true_costs['components']['safe'].detach()
    if (predicted_safety.shape != true_safety.shape
            or predicted_total.shape != true_safety.shape
            or valid_candidates.shape != true_safety.shape):
        raise ValueError('Safety diagnostics require aligned [B,15,K] tensors')
    if environment_id.shape != (true_safety.shape[0],):
        raise ValueError('Environment IDs must align with observations')
    if any(not value.isfinite().all() for value in (
            predicted_safety, predicted_total, true_safety)):
        raise FloatingPointError('Non-finite safety diagnostic input')

    def subset(select):
        pred_s = predicted_safety[select].flatten(1)
        pred_t = predicted_total[select].flatten(1)
        true_s = true_safety[select].flatten(1)
        valid = valid_candidates[select].flatten(1).bool()
        if not pred_s.shape[0] or not valid.any(-1).all():
            raise ValueError('Every safety diagnostic observation needs a valid candidate')
        selected = pred_t.masked_fill(~valid, float('inf')).argmin(-1)
        safety_head_selected = pred_s.masked_fill(~valid, float('inf')).argmin(-1)
        oracle = true_s.masked_fill(~valid, float('inf')).argmin(-1)
        deployed_safety = _gather(true_s, selected)
        best_safety = _gather(true_s, oracle)
        safety_head_true = _gather(true_s, safety_head_selected)
        error = pred_s[valid] - true_s[valid]
        return {
            'regression': {
                'MAE': error.abs().mean().item(),
                'RMSE': error.square().mean().sqrt().item(),
                'SmoothL1': F.smooth_l1_loss(pred_s[valid], true_s[valid]).item(),
                'error': _summary(error),
            },
            'ranking': {
                'pairwise_accuracy': _pairwise_accuracy(pred_s, true_s, valid),
                'top1_accuracy': (safety_head_selected == oracle).double().mean().item(),
            },
            'deployed_selection': {
                'selected_true_safety': _summary(deployed_safety),
                'safety_oracle': _summary(best_safety),
                'safety_regret': _summary(deployed_safety - best_safety),
            },
            'safety_head_selection': {
                'selected_true_safety': _summary(safety_head_true),
                'safety_oracle': _summary(best_safety),
                'safety_regret': _summary(safety_head_true - best_safety),
            },
        }

    all_rows = torch.ones_like(environment_id, dtype=torch.bool)
    result = {'global': subset(all_rows), 'by_environment': {}}
    for environment in sorted(environment_id.unique().tolist()):
        result['by_environment'][str(environment)] = subset(environment_id == environment)
    return result
