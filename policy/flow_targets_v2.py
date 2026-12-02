"""Quality-constrained Flow target V2 selection and cache validation."""

from pathlib import Path

import numpy as np
import torch


VERSION = 'v2'
SOURCE_NAMES = ('aero_centered', 'anchor_centered', 'sobol', 'aero_fallback')


def quality_threshold(j_aero, numerical_tolerance=1e-6):
    """Return the gate threshold in exactly the reference cost dtype."""
    if torch.is_tensor(j_aero):
        epsilon = torch.as_tensor(
            numerical_tolerance, dtype=j_aero.dtype, device=j_aero.device)
        return j_aero + epsilon
    j_aero = np.asarray(j_aero)
    if not np.issubdtype(j_aero.dtype, np.floating):
        raise TypeError('Quality reference must use a floating-point dtype')
    epsilon = np.asarray(numerical_tolerance, dtype=j_aero.dtype)
    return j_aero + epsilon


def is_quality_qualified(target_cost, j_aero, numerical_tolerance=1e-6):
    """Canonical Target V2 gate predicate shared by generation and audit."""
    return target_cost <= quality_threshold(j_aero, numerical_tolerance)


def _minmax(values):
    span = values.max() - values.min()
    return (values - values.min()) / span.clamp_min(1e-8)


def select_quality_targets(params, costs, descriptors, valid, sources, aero_params,
                           aero_costs, aero_descriptor, settings, numerical_tolerance=1e-6):
    """Apply the AERO-relative quality gate before diversity selection and weighting."""
    r_max = int(settings['target_num_max'])
    preselect = int(settings['preselect_num'])
    temperature = float(settings['target_temperature'])
    uniform_mix = float(settings['uniform_mix'])
    alpha = float(settings['diversity_alpha'])
    if r_max < 1 or preselect < 1 or temperature <= 0 or numerical_tolerance < 0:
        raise ValueError('Invalid Target V2 selection settings')
    if not 0 <= uniform_mix <= 1:
        raise ValueError('uniform_mix must be in [0,1]')
    if params.shape[:2] != costs.shape[:2] or costs.shape[-1] != 3:
        raise ValueError('Proposal parameter/cost shape mismatch')
    if params.shape != descriptors.shape or params.shape[-1] != 9:
        raise ValueError('Target V2 expects [15,M,9] parameters and descriptors')
    if aero_params.shape != (15, 9) or aero_costs.shape != (15, 3):
        raise ValueError('AERO reference must have shapes [15,9] and [15,3]')
    if aero_descriptor.shape != (15, 9):
        raise ValueError('AERO descriptor must have shape [15,9]')

    device = params.device
    float_fields = {
        'target_params': (15, r_max, 9),
        'target_costs': (15, r_max, 3),
        'target_total_cost': (15, r_max),
        'target_weights': (15, r_max),
        'target_descriptor': (15, r_max, 9),
        'target_gain': (15, r_max),
    }
    result = {key: torch.zeros(shape, dtype=torch.float32, device=device)
              for key, shape in float_fields.items()}
    result['valid_mask'] = torch.zeros(15, r_max, dtype=torch.bool, device=device)
    result['target_source'] = torch.full((15, r_max), -1, dtype=torch.int64, device=device)
    result['fallback_mask'] = torch.zeros(15, dtype=torch.bool, device=device)
    total = costs.sum(-1)
    aero_total = aero_costs.sum(-1)
    finite = (valid & torch.isfinite(params).all(-1) & torch.isfinite(costs).all(-1)
              & torch.isfinite(descriptors).all(-1) & torch.isfinite(total))
    qualified = finite & is_quality_qualified(
        total, aero_total[:, None], numerical_tolerance)
    result['quality_qualified_count'] = qualified.sum(-1).to(torch.int64)
    result['J_AERO'] = aero_total.float()
    best_total = torch.where(finite, total, torch.full_like(total, float('inf')))
    result['best_proposal_cost'] = best_total.min(-1).values.float()
    best_index = best_total.argmin(-1)
    result['best_proposal_source'] = sources.gather(1, best_index[:, None]).squeeze(1).long()

    for primitive in range(15):
        pool = torch.where(qualified[primitive])[0]
        if pool.numel() == 0:
            result['target_params'][primitive, 0] = aero_params[primitive]
            result['target_costs'][primitive, 0] = aero_costs[primitive]
            result['target_total_cost'][primitive, 0] = aero_total[primitive]
            result['target_descriptor'][primitive, 0] = aero_descriptor[primitive]
            result['target_source'][primitive, 0] = 3
            result['valid_mask'][primitive, 0] = True
            result['target_weights'][primitive, 0] = 1.0
            result['fallback_mask'][primitive] = True
            continue

        pool = pool[torch.argsort(total[primitive, pool], stable=True)][:preselect]
        chosen = []
        while pool.numel() and len(chosen) < r_max:
            if not chosen:
                index = pool[0]
            else:
                distance = torch.cdist(descriptors[primitive, pool],
                                       descriptors[primitive, torch.stack(chosen)]).amin(-1)
                score = _minmax(distance) - alpha * _minmax(total[primitive, pool])
                index = pool[score.argmax()]
            chosen.append(index)
            duplicate = (params[primitive, pool] == params[primitive, index]).all(-1)
            pool = pool[~duplicate]

        indices = torch.stack(chosen)
        count = len(chosen)
        for key, values in (('target_params', params), ('target_costs', costs),
                            ('target_total_cost', total), ('target_descriptor', descriptors)):
            result[key][primitive, :count] = values[primitive, indices]
        result['valid_mask'][primitive, :count] = True
        result['target_source'][primitive, :count] = sources[primitive, indices]
        selected_cost = total[primitive, indices]
        cost_weight = torch.softmax(-(selected_cost - selected_cost.min()) / temperature, dim=0)
        result['target_weights'][primitive, :count] = (
            (1.0 - uniform_mix) * cost_weight + uniform_mix / count)
        result['target_gain'][primitive, :count] = aero_total[primitive] - selected_cost

    result['primitive_valid'] = result['valid_mask'].any(-1)
    result['num_valid_targets'] = result['valid_mask'].sum(-1).to(torch.int64)
    arrays = {key: value.detach().cpu().numpy() for key, value in result.items()}
    validate_target_cache_v2(arrays, r_max, numerical_tolerance)
    return arrays


def validate_target_cache_v2(data, target_num, numerical_tolerance=1e-6):
    shapes = {
        'target_params': (15, target_num, 9), 'target_costs': (15, target_num, 3),
        'target_total_cost': (15, target_num), 'target_weights': (15, target_num),
        'valid_mask': (15, target_num), 'primitive_valid': (15,),
        'num_valid_targets': (15,), 'target_source': (15, target_num),
        'target_descriptor': (15, target_num, 9), 'J_AERO': (15,),
        'target_gain': (15, target_num), 'fallback_mask': (15,),
        'quality_qualified_count': (15,), 'best_proposal_cost': (15,),
        'best_proposal_source': (15,),
    }
    for key, shape in shapes.items():
        if key not in data or data[key].shape != shape:
            raise ValueError(f'Invalid Target V2 shape for {key}; expected {shape}')
        if not np.isfinite(data[key]).all():
            raise ValueError(f'Non-finite Target V2 field: {key}')
    mask = data['valid_mask']
    weights = data['target_weights']
    if mask.dtype != np.bool_ or data['primitive_valid'].dtype != np.bool_:
        raise ValueError('Target V2 masks must be bool')
    if not np.array_equal(mask.sum(-1), data['num_valid_targets']):
        raise ValueError('Target V2 valid counts disagree with mask')
    if not np.array_equal(mask.any(-1), data['primitive_valid']) or not data['primitive_valid'].all():
        raise ValueError('Target V2 must contain a proposal or fallback for every primitive')
    if np.any(data['num_valid_targets'] < 1) or np.any(data['num_valid_targets'] > target_num):
        raise ValueError('Target V2 valid count outside [1,R_max]')
    if np.any(weights[~mask] != 0) or np.any(weights < 0):
        raise ValueError('Invalid Target V2 padding or negative weights')
    if not np.allclose(weights.sum(-1), 1.0, atol=1e-6):
        raise ValueError('Target V2 weights must sum to one')
    if np.any(data['target_source'][~mask] != -1):
        raise ValueError('Target V2 padding source must be -1')
    if np.any(~np.isin(data['target_source'][mask], [0, 1, 2, 3])):
        raise ValueError('Invalid Target V2 source')
    if np.any(np.abs(data['target_params'][mask]) > 1):
        raise ValueError('Target V2 normalized parameters outside [-1,1]')
    qualified = is_quality_qualified(
        data['target_total_cost'], data['J_AERO'][:, None], numerical_tolerance)
    if np.any(~qualified[mask]):
        raise ValueError('Target V2 quality gate violation')
    expected_gain = data['J_AERO'][:, None] - data['target_total_cost']
    if not np.allclose(data['target_gain'][mask], expected_gain[mask], atol=2e-6):
        raise ValueError('Target V2 gain does not match cached costs')
    fallback = data['fallback_mask']
    if not np.array_equal(fallback, data['quality_qualified_count'] == 0):
        raise ValueError('Target V2 fallback must exactly match an empty qualified pool')
    if np.any(data['num_valid_targets'][fallback] != 1):
        raise ValueError('AERO fallback must be a singleton target')
    if np.any(data['target_source'][fallback, 0] != 3) or np.any(weights[fallback, 0] != 1):
        raise ValueError('Invalid AERO fallback source or weight')
    if np.any(data['target_source'][~fallback] == 3):
        raise ValueError('AERO fallback source used for a qualified primitive')
    if np.any(~np.isin(data['best_proposal_source'], [0, 1, 2])):
        raise ValueError('Invalid best proposal source')


def load_target_cache_v2(path, target_num, numerical_tolerance=1e-6):
    with np.load(Path(path), allow_pickle=False) as archive:
        data = dict(archive)
    validate_target_cache_v2(data, target_num, numerical_tolerance)
    return data
