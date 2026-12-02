"""Evaluation-only set and boundary diagnostics; never used as training losses."""

import torch


DIMENSIONS = ('delta_yaw', 'delta_pitch', 'radius', 'vx', 'vy', 'vz', 'ax', 'ay', 'az')


def _finite(values):
    if not torch.isfinite(values).all():
        raise ValueError('Non-finite diagnostic input')


def dimension_statistics(values, mask):
    """Pool selected points, exclude padding; population std (unbiased=False)."""
    if values.shape[:-1] != mask.shape or values.shape[-1] != 9 or mask.dtype != torch.bool:
        raise ValueError('Expected [...,N,9] values and aligned boolean mask')
    selected = values[mask].double()
    if not len(selected):
        raise ValueError('No valid points for boundary statistics')
    _finite(selected)

    def summarize(x, dim):
        return {'min': x.amin(dim).tolist(), 'max': x.amax(dim).tolist(),
                'mean': x.mean(dim).tolist(), 'std': x.std(dim, unbiased=False).tolist(),
                'boundary_ratio': (x.abs() >= .999).double().mean(dim).tolist(),
                'out_of_range_ratio': ((x < -1) | (x > 1)).double().mean(dim).tolist()}

    return {'dimensions': list(DIMENSIONS), 'count': len(selected),
            'per_dimension': summarize(selected, 0), 'overall': summarize(selected.flatten(), 0)}


def _validated_target_weights(target_mask, target_weights):
    if target_weights is None:
        return target_mask.to(torch.float64) / target_mask.sum(-1, keepdim=True).clamp_min(1)
    if target_weights.shape != target_mask.shape:
        raise ValueError('Target weight shape mismatch')
    if (not torch.isfinite(target_weights).all() or (target_weights < 0).any()
            or (target_weights[~target_mask] != 0).any()):
        raise ValueError('Invalid target weights or nonzero padding weight')
    valid = target_mask.any(-1)
    expected = valid.to(target_weights.dtype)
    if not torch.allclose(target_weights.sum(-1), expected, atol=1e-6, rtol=0):
        raise ValueError('Target weights must sum to one for valid groups')
    return target_weights.double()


def nearest_set_distances(flow, target, target_mask, target_weights=None):
    """Equal mean over eligible observation/primitive groups, not across primitives.

    Empty target groups are excluded. Per-group placeholders are zero and have
    group_valid=False; an entirely empty target set is an explicit error.
    """
    if (flow.ndim != target.ndim or flow.shape[:-2] != target.shape[:-2]
            or flow.shape[-1] != target.shape[-1] or target.shape[:-1] != target_mask.shape
            or target_mask.dtype != torch.bool or flow.shape[-2] < 1):
        raise ValueError('Incompatible Flow/target set shapes')
    valid = target_mask.any(-1)
    if not valid.any():
        raise ValueError('No valid target groups for nearest-set distance')
    _finite(flow[valid])
    _finite(target[target_mask])
    weights = _validated_target_weights(target_mask, target_weights)
    clean = torch.where(target_mask[..., None], target, torch.zeros_like(target))
    distances = torch.cdist(flow.double(), clean.double())
    ft = distances.masked_fill(~target_mask[..., None, :], float('inf')).amin(-1).mean(-1)
    ft = torch.where(valid, ft, torch.zeros_like(ft))
    nearest_flow = distances.amin(-2).masked_fill(~target_mask, 0)
    tf = nearest_flow.sum(-1) / target_mask.sum(-1).clamp_min(1)
    tf_weighted = (nearest_flow * weights).sum(-1)
    symmetric = .5 * (ft + tf)
    symmetric_weighted = .5 * (ft + tf_weighted)
    return {'D_FT': ft[valid].mean().item(), 'D_TF': tf[valid].mean().item(),
            'D_TF_weighted': tf_weighted[valid].mean().item(),
            'D_sym': symmetric[valid].mean().item(),
            'D_sym_weighted': symmetric_weighted[valid].mean().item(),
            'group_valid': valid, 'per_group_FT': ft, 'per_group_TF': tf,
            'per_group_TF_weighted': tf_weighted, 'per_group_sym': symmetric,
            'per_group_sym_weighted': symmetric_weighted}


def per_group_diversity(values, mask):
    if values.shape[:-1] != mask.shape or mask.dtype != torch.bool:
        raise ValueError('Diversity mask mismatch')
    _finite(values[mask])
    clean = torch.where(mask[..., None], values, torch.zeros_like(values))
    distances = torch.cdist(clean.double(), clean.double())
    pairs = mask[..., :, None] & mask[..., None, :]
    pairs &= ~torch.eye(values.shape[-2], dtype=torch.bool, device=values.device)
    count = pairs.sum(dim=(-1, -2))
    mean = distances.masked_fill(~pairs, 0).sum(dim=(-1, -2)) / count.clamp_min(1)
    return mean, count > 0


def per_group_weighted_diversity(values, mask, weights):
    """Ordered-pair weighted diversity: sum_{i != j} w_i w_j ||x_i-x_j||."""
    if values.shape[:-1] != mask.shape or weights.shape != mask.shape:
        raise ValueError('Weighted diversity shape mismatch')
    weights = _validated_target_weights(mask, weights)
    _finite(values[mask])
    clean = torch.where(mask[..., None], values, torch.zeros_like(values))
    distances = torch.cdist(clean.double(), clean.double())
    pairs = mask[..., :, None] & mask[..., None, :]
    pairs &= ~torch.eye(values.shape[-2], dtype=torch.bool, device=values.device)
    pair_weights = weights[..., :, None] * weights[..., None, :]
    result = (distances * pair_weights).masked_fill(~pairs, 0).sum(dim=(-1, -2))
    return result, mask.sum(-1) >= 2


def _mean_on(values, mask):
    return values[mask].mean().item() if mask.any() else 0.


def distribution_metrics(raw, targets, mask, transform, target_weights=None):
    """Compare projected Flow samples to selected targets in 9D and body XYZ."""
    primitive_valid = mask.any(-1)
    flow_mask = primitive_valid[..., None].expand(raw.shape[:-1])
    post = raw.clamp(-1, 1)
    target_stats = dimension_statistics(targets, mask)
    raw_stats = dimension_statistics(raw, flow_mask)
    post_stats = dimension_statistics(post, flow_mask)
    weights = _validated_target_weights(mask, target_weights)
    norm = nearest_set_distances(post, targets, mask, weights)
    # Padding is not a target and must not enter physical distance statistics.
    clean_target = torch.where(mask[..., None], targets, torch.zeros_like(targets))
    tp = transform.pred_to_endstate_flow(clean_target)[..., :3]
    fp = transform.pred_to_endstate_flow(post)[..., :3]
    position = nearest_set_distances(fp, tp, mask, weights)
    target_div, pair_valid = per_group_diversity(tp, mask)
    target_weighted_div, _ = per_group_weighted_diversity(tp, mask, weights)
    flow_div, _ = per_group_diversity(fp, flow_mask)
    all_valid = primitive_valid
    td = _mean_on(target_div, pair_valid)
    fd = _mean_on(flow_div, pair_valid)
    weighted_all = _mean_on(target_weighted_div, all_valid)
    weighted_pairs = _mean_on(target_weighted_div, pair_valid)
    flow_all = _mean_on(flow_div, all_valid)
    summary = {f'{name}_norm': norm[name]
               for name in ('D_FT', 'D_TF', 'D_TF_weighted', 'D_sym', 'D_sym_weighted')}
    summary.update({f'{name}_position': position[name]
                    for name in ('D_FT', 'D_TF', 'D_TF_weighted', 'D_sym', 'D_sym_weighted')})
    summary.update(target_diversity=td, flow_diversity=fd, diversity_ratio=fd/(td+1e-8),
                   teacher_weighted_diversity_all=weighted_all,
                   teacher_unweighted_diversity_all=_mean_on(target_div, all_valid),
                   flow_diversity_all=flow_all,
                   flow_to_weighted_teacher_ratio_all=flow_all/(weighted_all+1e-8),
                   teacher_weighted_diversity_R_ge_2=weighted_pairs,
                   teacher_unweighted_diversity_R_ge_2=td,
                   flow_diversity_R_ge_2=fd,
                   flow_to_weighted_teacher_ratio_R_ge_2=fd/(weighted_pairs+1e-8),
                   groups_with_target_pairs=int(pair_valid.sum()), valid_groups=int(primitive_valid.sum()),
                   target_boundary_ratio=target_stats['overall']['boundary_ratio'],
                   raw_out_of_range_ratio=raw_stats['overall']['out_of_range_ratio'],
                   clamp_ratio=raw_stats['overall']['out_of_range_ratio'],
                   post_boundary_ratio=post_stats['overall']['boundary_ratio'],
                   per_dim_out_of_range_ratio=raw_stats['per_dimension']['out_of_range_ratio'])
    per_group = {'valid': primitive_valid.tolist(), 'target_diversity': target_div.tolist(),
                 'target_weighted_diversity': target_weighted_div.tolist(),
                 'flow_diversity': flow_div.tolist(), 'R_ge_2': pair_valid.tolist()}
    for space, result in (('norm', norm), ('position', position)):
        for direction in ('FT', 'TF', 'TF_weighted', 'sym', 'sym_weighted'):
            per_group[f'D_{direction}_{space}'] = result[f'per_group_{direction}'].tolist()
    return {'summary': summary, 'target': target_stats, 'raw': raw_stats, 'post': post_stats,
            'per_group': per_group}


def compare_aero_target_costs(aero_cost, target_cost, mask):
    if target_cost.shape[:-1] != aero_cost.shape or target_cost.shape != mask.shape:
        raise ValueError('AERO/target cost shape mismatch')
    valid = mask.any(-1) & torch.isfinite(aero_cost)
    if not valid.any():
        raise ValueError('No evaluable AERO/target cost groups')
    _finite(target_cost[mask])
    rows = []
    for index in torch.nonzero(valid, as_tuple=False):
        key = tuple(index.tolist())
        values = target_cost[key][mask[key]].double()
        baseline = aero_cost[key].item()
        rows.append([baseline, values.min().item(), values.mean().item(),
                     values.quantile(.5).item(), values.max().item()])
    values = torch.tensor(rows, dtype=torch.float64)
    gain = values[:, 0] - values[:, 1]
    names = ('J_AERO', 'J_target_best', 'J_target_mean', 'J_target_median', 'J_target_worst')
    summary = {name: {'mean': col.mean().item(), 'median': col.quantile(.5).item(),
                      'min': col.min().item(), 'max': col.max().item()}
               for name, col in zip(names, values.T)}
    summary.update(mean_gain=gain.mean().item(), median_gain=gain.quantile(.5).item(),
                   percentage_best_target_better_than_AERO=100*(gain > 0).double().mean().item(),
                   percentage_worst_target_worse_than_AERO=100*(values[:, 4] > values[:, 0]).double().mean().item(),
                   valid_groups=len(rows), excluded_groups=int(valid.numel()-valid.sum()))
    return {'summary': summary, 'group_indices': torch.nonzero(valid).tolist(),
            'columns': list(names), 'per_group': rows}


@torch.no_grad()
def euler_diagnostic_sweep(model, condition, targets, mask, noise, steps=(4, 8, 16)):
    """All steps share the exact condition, checkpoint and unscaled Gaussian noise."""
    results = {}
    for count in steps:
        raw = model.flow_head.sample(condition, noise.shape[2], count, noise=noise)
        results[str(count)] = distribution_metrics(raw, targets, mask, model.state_transform)
    return results
