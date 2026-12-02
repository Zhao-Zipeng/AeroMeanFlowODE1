"""Regression, ranking, selection, and boundary diagnostics for Phase 9."""

import math

import torch
from torch.nn import functional as F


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


def _average_ranks(values):
    order = torch.argsort(values, stable=True)
    sorted_values = values[order]
    ranks = torch.empty_like(values, dtype=torch.double)
    start = 0
    while start < values.numel():
        end = start + 1
        while end < values.numel() and sorted_values[end] == sorted_values[start]:
            end += 1
        ranks[order[start:end]] = (start + end - 1) / 2
        start = end
    return ranks


def _spearman(predicted, target):
    if predicted.numel() < 2:
        return None
    x = _average_ranks(predicted).double()
    y = _average_ranks(target).double()
    x = x - x.mean()
    y = y - y.mean()
    denominator = x.square().sum().sqrt() * y.square().sum().sqrt()
    if denominator <= 1e-12:
        return None
    return (x * y).sum().div(denominator).item()


def _ranking_per_observation(predicted, target, valid):
    pairwise, spearman, top1, top5 = [], [], [], []
    for row in range(predicted.shape[0]):
        indices = torch.where(valid[row])[0]
        if indices.numel() < 2:
            continue
        pred = predicted[row, indices]
        true = target[row, indices]
        true_order = torch.argsort(true, stable=True)
        selected_local = torch.argmin(pred)
        oracle_local = true_order[0]
        top1.append((selected_local == oracle_local).double())
        top_count = max(1, math.ceil(.05 * indices.numel()))
        top5.append((true_order[:top_count] == selected_local).any().double())
        rho = _spearman(pred, true)
        if rho is not None:
            spearman.append(rho)
        pairs = torch.triu_indices(indices.numel(), indices.numel(), offset=1,
                                   device=pred.device)
        true_delta = true[pairs[0]] - true[pairs[1]]
        pred_delta = pred[pairs[0]] - pred[pairs[1]]
        comparable = true_delta != 0
        if comparable.any():
            pairwise.append((true_delta[comparable] * pred_delta[comparable] > 0)
                            .double().mean().item())
    return {
        'pairwise_ranking_accuracy': _summary(torch.as_tensor(pairwise)),
        'spearman': _summary(torch.as_tensor(spearman)),
        'top1_accuracy': torch.stack(top1).mean().item() if top1 else None,
        'predicted_top1_in_true_top5_percent': torch.stack(top5).mean().item() if top5 else None,
        'rankable_observations': len(top1),
    }


def _gather(flat, indices):
    return flat.gather(1, indices[:, None]).squeeze(1)


def _gather_vectors(flat, indices):
    return flat.gather(1, indices[:, None, None].expand(-1, 1, flat.shape[-1])).squeeze(1)


def _summarize_subset(predicted, true_total, true_components, valid, aero_total,
                      raw_candidates, observation_select):
    predicted = predicted[observation_select]
    true_total = true_total[observation_select]
    valid = valid[observation_select]
    aero_total = aero_total[observation_select]
    raw_candidates = raw_candidates[observation_select]
    components = {name: value[observation_select]
                  for name, value in true_components.items()}
    if not predicted.shape[0]:
        raise ValueError('No observations selected for CandidateCostHead metrics')
    valid_observation = valid.any(-1)
    valid_observation_ratio = valid_observation.double().mean().item()
    rankable = valid.sum(-1) >= 2
    if not valid_observation.all():
        predicted = predicted[valid_observation]
        true_total = true_total[valid_observation]
        valid = valid[valid_observation]
        aero_total = aero_total[valid_observation]
        raw_candidates = raw_candidates[valid_observation]
        components = {name: value[valid_observation] for name, value in components.items()}
        rankable = rankable[valid_observation]
    if not predicted.shape[0]:
        raise ValueError('No observation has a valid candidate')

    masked_true = true_total.masked_fill(~valid, float('inf'))
    masked_prediction = predicted.masked_fill(~valid, float('inf'))
    oracle_index = masked_true.argmin(-1)
    selected_index = masked_prediction.argmin(-1)
    oracle = _gather(true_total, oracle_index)
    selected = _gather(true_total, selected_index)
    regret = selected - oracle
    normalized_regret = regret / oracle.abs().clamp_min(1e-6)
    gain = aero_total - selected
    oracle_gap = aero_total - oracle
    recovery_valid = oracle_gap > 1e-6
    recovery = gain[recovery_valid] / oracle_gap[recovery_valid]

    selected_components = {name: _gather(value, selected_index)
                           for name, value in components.items()}
    oracle_components = {name: _gather(value, oracle_index)
                         for name, value in components.items()}
    selected_raw = _gather_vectors(raw_candidates, selected_index)
    raw_oor = raw_candidates.abs() > 1
    selected_oor = selected_raw.abs() > 1

    regression_mask = valid
    error = predicted[regression_mask] - true_total[regression_mask]
    component_result = {}
    for name in sorted(components):
        component_result[name] = {
            'selected_true': _summary(selected_components[name]),
            'oracle_true': _summary(oracle_components[name]),
            'selected_minus_oracle': _summary(
                selected_components[name] - oracle_components[name]),
        }
    return {
        'observations': int(predicted.shape[0]),
        'candidates_per_observation': int(predicted.shape[1]),
        'valid_candidate_ratio': valid.double().mean().item(),
        'valid_observation_ratio': valid_observation_ratio,
        'rankable_observation_ratio': rankable.double().mean().item(),
        'regression': {
            'MAE': error.abs().double().mean().item(),
            'RMSE': error.double().square().mean().sqrt().item(),
            'SmoothL1': F.smooth_l1_loss(
                predicted[regression_mask], true_total[regression_mask]).item(),
            'error': _summary(error),
        },
        'ranking': _ranking_per_observation(predicted, true_total, valid),
        'selection': {
            'J_oracle': _summary(oracle),
            'J_selected_true': _summary(selected),
            'selection_regret': _summary(regret),
            'normalized_regret': _summary(normalized_regret),
            'J_AERO_selected_true': _summary(aero_total),
            'selected_minus_AERO': _summary(selected - aero_total),
            'gain_vs_AERO': _summary(gain),
            'fraction_selected_better_than_AERO': (selected < aero_total).double().mean().item(),
            'fraction_selected_less_equal_AERO': (selected <= aero_total).double().mean().item(),
            'oracle_gap_recovery': _summary(recovery),
            'oracle_gap_recovery_valid_ratio': recovery_valid.double().mean().item(),
        },
        'components': component_result,
        'boundary': {
            'flow_raw_element_out_of_range_ratio': raw_oor.double().mean().item(),
            'flow_raw_candidate_any_out_of_range_ratio': raw_oor.any(-1).double().mean().item(),
            'selected_raw_element_out_of_range_ratio': selected_oor.double().mean().item(),
            'selected_raw_candidate_any_out_of_range_ratio': selected_oor.any(-1).double().mean().item(),
            'selected_per_dimension_out_of_range_ratio': selected_oor.double().mean(0).tolist(),
        },
    }


def summarize_candidate_cost_predictions(prediction, true_costs, aero_costs, aero_scores,
                                         valid_candidates, environment_id, raw_candidates):
    """Evaluate global 15*K selection using the selected candidate's true cost."""
    predicted = prediction['total_pred_cost']
    true_total = true_costs['total']
    if predicted.shape != true_total.shape or predicted.ndim != 3 or predicted.shape[1] != 15:
        raise ValueError('Candidate predictions and labels must have shape [B,15,K]')
    if valid_candidates.shape != true_total.shape or raw_candidates.shape != (*true_total.shape, 9):
        raise ValueError('Candidate validity/raw shape mismatch')
    if aero_costs['total'].shape != (predicted.shape[0], 15, 1):
        raise ValueError('AERO costs must have shape [B,15,1]')
    if aero_scores.shape != (predicted.shape[0], 15):
        raise ValueError('AERO scores must have shape [B,15]')
    if environment_id.shape != (predicted.shape[0],):
        raise ValueError('Environment IDs must align with observations')
    tensors = [predicted, true_total, aero_costs['total'], aero_scores, raw_candidates]
    tensors.extend(true_costs['components'].values())
    if any(not torch.isfinite(value).all() for value in tensors):
        raise FloatingPointError('Non-finite CandidateCostHead diagnostic input')

    batch = predicted.shape[0]
    flat_prediction = predicted.flatten(1)
    flat_true = true_total.flatten(1)
    flat_valid = valid_candidates.flatten(1)
    flat_raw = raw_candidates.flatten(1, 2)
    flat_components = {name: value.flatten(1)
                       for name, value in true_costs['components'].items()}
    aero_index = aero_scores.argmin(-1)
    aero_total = aero_costs['total'][..., 0].gather(1, aero_index[:, None]).squeeze(1)
    all_observations = torch.ones(batch, dtype=torch.bool, device=predicted.device)
    result = {
        'global': _summarize_subset(
            flat_prediction, flat_true, flat_components, flat_valid, aero_total,
            flat_raw, all_observations),
        'by_environment': {},
        'nan_inf_count': 0,
    }
    for environment in sorted(environment_id.unique().tolist()):
        select = environment_id == environment
        result['by_environment'][str(environment)] = _summarize_subset(
            flat_prediction, flat_true, flat_components, flat_valid, aero_total,
            flat_raw, select)
    return result
