"""Offline true-cost metrics for frozen Phase 10 online policy decisions."""

import torch

from policy.generate_then_select import POLICY_A, POLICY_B, POLICY_C, POLICY_NAMES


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


def _gather_scalar(values, indices):
    return values.gather(1, indices.clamp_min(0)[:, None]).squeeze(1)


def _gather_vector(values, indices):
    return values.gather(
        1, indices.clamp_min(0)[:, None, None].expand(-1, 1, values.shape[-1])).squeeze(1)


def _selected_value(flow_values, aero_values, decision):
    flow = _gather_scalar(flow_values, decision['flow_index'])
    aero = _gather_scalar(aero_values, decision['aero_index'])
    return torch.where(decision['uses_aero_fallback'], aero, flow)


def _subset_decision(decision, select):
    return {key: value[select] for key, value in decision.items()}


def _summarize_policy(decision, flow_total, flow_components, aero_total,
                      aero_components, offline_valid, raw_candidates):
    available = decision['selection_available']
    if not available.any():
        raise ValueError('Policy has no selected observations to summarize')
    masked_true = flow_total.masked_fill(~offline_valid, float('inf'))
    if not offline_valid.any(-1).all():
        raise ValueError('Every observation requires an offline-valid Flow oracle candidate')
    oracle_index = masked_true.argmin(-1)
    oracle = _gather_scalar(flow_total, oracle_index)
    selected = _selected_value(flow_total, aero_total, decision)
    selected_components = {
        name: _selected_value(flow_components[name], aero_components[name], decision)
        for name in sorted(flow_components)
    }
    oracle_components = {
        name: _gather_scalar(flow_components[name], oracle_index)
        for name in sorted(flow_components)
    }

    selected = selected[available]
    oracle = oracle[available]
    selected_components = {name: value[available]
                           for name, value in selected_components.items()}
    oracle_components = {name: value[available]
                         for name, value in oracle_components.items()}
    selected_aero = _gather_scalar(aero_total, decision['aero_index'])[available]
    regret = selected - oracle
    normalized_regret = regret / oracle.abs().clamp_min(1e-6)
    gain = selected_aero - selected
    oracle_gap = selected_aero - oracle
    recovery_valid = oracle_gap > 1e-6
    recovery = gain[recovery_valid] / oracle_gap[recovery_valid]

    flat_raw = raw_candidates.flatten(1, 2)
    flow_raw = _gather_vector(flat_raw, decision['flow_index'])
    aero_raw = torch.zeros_like(flow_raw)
    selected_raw = torch.where(
        decision['uses_aero_fallback'][:, None], aero_raw, flow_raw)[available]
    pool_element_oor = raw_candidates.abs() > 1
    rejected_for_oor = pool_element_oor.any(-1) & ~decision['eligible_candidates']
    selected_element_oor = selected_raw.abs() > 1
    if decision['uses_aero_fallback'].any():
        fallback = decision['uses_aero_fallback']
        fallback_aero = _gather_scalar(aero_total, decision['aero_index'])[fallback]
        fallback_oracle = _gather_scalar(flow_total, oracle_index)[fallback]
        fallback_potential = fallback_aero - fallback_oracle
    else:
        fallback_aero = flow_total.new_empty(0)
        fallback_potential = flow_total.new_empty(0)

    component_result = {}
    for name in sorted(selected_components):
        component_result[name] = {
            'selected_true': _summary(selected_components[name]),
            'oracle_true': _summary(oracle_components[name]),
            'selected_minus_oracle': _summary(
                selected_components[name] - oracle_components[name]),
        }
    result = {
        'observations': int(available.numel()),
        'selected_observations': int(available.sum()),
        'selection_coverage': available.double().mean().item(),
        'selection': {
            'J_selected_true': _summary(selected),
            'J_oracle': _summary(oracle),
            'J_AERO_selected_true': _summary(selected_aero),
            'selection_regret': _summary(regret),
            'normalized_regret': _summary(normalized_regret),
            'gain_vs_AERO': _summary(gain),
            'fraction_selected_better_than_AERO': (selected < selected_aero).double().mean().item(),
            'oracle_gap_recovery': _summary(recovery),
            'oracle_gap_recovery_valid_ratio': recovery_valid.double().mean().item(),
        },
        'components': component_result,
        'boundary': {
            'pool_raw_element_out_of_range_ratio': pool_element_oor.double().mean().item(),
            'pool_raw_candidate_any_out_of_range_ratio': pool_element_oor.any(-1).double().mean().item(),
            'selected_raw_element_out_of_range_ratio': selected_element_oor.double().mean().item(),
            'selected_raw_candidate_any_out_of_range_ratio': selected_element_oor.any(-1).double().mean().item(),
            'selected_per_dimension_out_of_range_ratio': selected_element_oor.double().mean(0).tolist(),
            'candidate_rejection_ratio': rejected_for_oor.double().mean().item(),
        },
        'fallback': {
            'fraction_using_flow': decision['uses_flow'].double().mean().item(),
            'fraction_using_aero_fallback': decision['uses_aero_fallback'].double().mean().item(),
            'fraction_without_selection': (~available).double().mean().item(),
            'fallback_AERO_true_cost': _summary(fallback_aero),
            'fallback_flow_oracle_potential': _summary(fallback_potential),
        },
    }
    return result


def summarize_integration_policies(decisions, true_costs, aero_costs, aero_scores,
                                   offline_valid_candidates, environment_id,
                                   raw_candidates):
    """Evaluate decisions made before privileged true costs were constructed."""
    flow_total = true_costs['total'].flatten(1)
    flow_components = {name: value.flatten(1)
                       for name, value in true_costs['components'].items()}
    aero_total = aero_costs['total'][..., 0]
    aero_components = {name: value[..., 0]
                       for name, value in aero_costs['components'].items()}
    offline_valid = offline_valid_candidates.flatten(1)
    if raw_candidates.shape[:-1] != true_costs['total'].shape:
        raise ValueError('Raw candidates and true costs must align')
    if aero_scores.shape != aero_total.shape or environment_id.shape != (flow_total.shape[0],):
        raise ValueError('AERO score or environment shape mismatch')
    tensors = [flow_total, aero_total, aero_scores, raw_candidates]
    tensors.extend(flow_components.values())
    tensors.extend(aero_components.values())
    if any(not torch.isfinite(value).all() for value in tensors):
        raise FloatingPointError('Non-finite Phase 10 offline evaluation input')
    if set(decisions) != set(POLICY_NAMES):
        raise ValueError('Phase 10 requires exactly Policy A, B, and C decisions')

    result = {'global': {}, 'by_environment': {}, 'nan_inf_count': 0}
    for name in POLICY_NAMES:
        result['global'][name] = _summarize_policy(
            decisions[name], flow_total, flow_components, aero_total,
            aero_components, offline_valid, raw_candidates)
    for environment in sorted(environment_id.unique().tolist()):
        select = environment_id == environment
        result['by_environment'][str(environment)] = {}
        for name in POLICY_NAMES:
            result['by_environment'][str(environment)][name] = _summarize_policy(
                _subset_decision(decisions[name], select), flow_total[select],
                {key: value[select] for key, value in flow_components.items()},
                aero_total[select], {key: value[select] for key, value in aero_components.items()},
                offline_valid[select], raw_candidates[select])

    for name in (POLICY_B, POLICY_C):
        selected_oor = result['global'][name]['boundary'][
            'selected_raw_candidate_any_out_of_range_ratio']
        if selected_oor != 0:
            raise RuntimeError(f'{name} selected a raw OOR candidate')
    if result['global'][POLICY_C]['selection_coverage'] != 1:
        raise RuntimeError('Policy C must cover every observation through AERO fallback')
    return result
