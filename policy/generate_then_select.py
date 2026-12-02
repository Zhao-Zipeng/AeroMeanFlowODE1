"""Frozen online generate-then-select policies for Phase 10."""

import torch
from torch.nn import functional as F


POLICY_A = 'cost_head_only'
POLICY_B = 'cost_head_oor_reject'
POLICY_C = 'cost_head_oor_reject_aero_fallback'
POLICY_NAMES = (POLICY_A, POLICY_B, POLICY_C)


def freeze_for_generate_then_select(model):
    """Put every network component in frozen inference mode."""
    model.requires_grad_(False)
    model.eval()
    trainable = [name for name, parameter in model.named_parameters()
                 if parameter.requires_grad]
    if trainable:
        raise RuntimeError(f'Phase 10 requires every parameter frozen: {trainable}')
    return {
        'total_parameter_count': sum(parameter.numel() for parameter in model.parameters()),
        'trainable_parameter_count': 0,
        'trainable_parameters': trainable,
        'all_parameters_frozen': True,
    }


def raw_oor_mask(raw_candidates):
    """Detect raw normalized candidates outside the canonical [-1, 1] box."""
    if raw_candidates.ndim != 4 or raw_candidates.shape[1] != 15 \
            or raw_candidates.shape[-1] != 9:
        raise ValueError('Raw candidates must have shape [B,15,K,9]')
    if not torch.isfinite(raw_candidates).all():
        raise FloatingPointError('Flow produced non-finite raw candidates')
    return (raw_candidates < -1) | (raw_candidates > 1)


def _masked_argmin(predicted, eligible):
    flat_predicted = predicted.flatten(1)
    flat_eligible = eligible.flatten(1)
    available = flat_eligible.any(-1)
    indices = flat_predicted.masked_fill(~flat_eligible, float('inf')).argmin(-1)
    indices = torch.where(available, indices, torch.full_like(indices, -1))
    return indices, available


def select_candidate_policies(predicted_cost, raw_candidates, aero_scores,
                              online_valid=None):
    """Select all three policies using online-visible tensors only."""
    expected = raw_candidates.shape[:-1]
    if predicted_cost.shape != expected or predicted_cost.ndim != 3:
        raise ValueError('Predicted cost must align with raw [B,15,K,9] candidates')
    if aero_scores.shape != (predicted_cost.shape[0], 15):
        raise ValueError('AERO scores must have shape [B,15]')
    raw_oor = raw_oor_mask(raw_candidates).any(-1)
    if not torch.isfinite(predicted_cost).all() or not torch.isfinite(aero_scores).all():
        raise FloatingPointError('Non-finite online selection score')
    finite = torch.isfinite(raw_candidates).all(-1) & torch.isfinite(predicted_cost)
    if online_valid is None:
        online_valid = finite
    elif online_valid.shape != predicted_cost.shape:
        raise ValueError('Online validity must have shape [B,15,K]')
    else:
        online_valid = online_valid.bool() & finite

    index_a, available_a = _masked_argmin(predicted_cost, online_valid)
    if not available_a.all():
        raise RuntimeError('Policy A has an observation without a finite online candidate')
    in_range = online_valid & ~raw_oor
    index_in_range, available_in_range = _masked_argmin(predicted_cost, in_range)
    aero_index = aero_scores.argmin(-1)
    zeros = torch.zeros_like(available_a)
    decisions = {
        POLICY_A: {
            'flow_index': index_a,
            'aero_index': aero_index,
            'uses_flow': available_a,
            'uses_aero_fallback': zeros,
            'selection_available': available_a,
            'eligible_candidates': online_valid,
        },
        POLICY_B: {
            'flow_index': index_in_range,
            'aero_index': aero_index,
            'uses_flow': available_in_range,
            'uses_aero_fallback': zeros,
            'selection_available': available_in_range,
            'eligible_candidates': in_range,
        },
        POLICY_C: {
            'flow_index': index_in_range,
            'aero_index': aero_index,
            'uses_flow': available_in_range,
            'uses_aero_fallback': ~available_in_range,
            'selection_available': torch.ones_like(available_in_range),
            'eligible_candidates': in_range,
        },
    }
    return decisions


def _gather_flow_candidate(candidates, indices):
    flat = candidates.flatten(1, 2)
    safe_indices = indices.clamp_min(0)
    return flat.gather(
        1, safe_indices[:, None, None].expand(-1, 1, flat.shape[-1])).squeeze(1)


def selected_normalized_candidate(projected_candidates, aero_candidates, decision):
    """Return the deployable normalized candidate selected by one policy."""
    if (projected_candidates.ndim != 4 or projected_candidates.shape[1] != 15
            or projected_candidates.shape[2] < 1 or projected_candidates.shape[3] != 9):
        raise ValueError('Projected candidates must have shape [B,15,K,9]')
    if aero_candidates.shape != (projected_candidates.shape[0], 15, 1, 9):
        raise ValueError('AERO candidates must have shape [B,15,1,9]')
    flow = _gather_flow_candidate(projected_candidates, decision['flow_index'])
    aero = aero_candidates[:, :, 0].gather(
        1, decision['aero_index'][:, None, None].expand(-1, 1, 9)).squeeze(1)
    selected = torch.where(decision['uses_aero_fallback'][:, None], aero, flow)
    unavailable = ~decision['selection_available']
    if unavailable.any():
        selected = selected.masked_fill(unavailable[:, None], float('nan'))
    return selected


def selected_body_endstate(flow_endstates, aero_endstates, decision):
    """Gather a selected body-frame [pT,vT,aT] without changing the decision."""
    if (flow_endstates.ndim != 4 or flow_endstates.shape[1] != 15
            or flow_endstates.shape[2] < 1 or flow_endstates.shape[3] != 9):
        raise ValueError('Flow endstates must have shape [B,15,K,9]')
    if aero_endstates.shape != (flow_endstates.shape[0], 15, 1, 9):
        raise ValueError('AERO endstates must have shape [B,15,1,9]')
    flow = _gather_flow_candidate(flow_endstates, decision['flow_index'])
    aero = aero_endstates[:, :, 0].gather(
        1, decision['aero_index'][:, None, None].expand(-1, 1, 9)).squeeze(1)
    selected = torch.where(decision['uses_aero_fallback'][:, None], aero, flow)
    unavailable = ~decision['selection_available']
    if unavailable.any():
        selected = selected.masked_fill(unavailable[:, None], float('nan'))
    return selected


@torch.no_grad()
def sample_and_score_candidates(model, condition, aero_scores, noise=None,
                                num_samples=8, num_steps=4):
    """Run the frozen Flow and CostHead without any privileged planning input."""
    if num_samples != 8 or num_steps != 4:
        raise ValueError('Phase 10 locks K_eval=8 and Euler steps=4')
    raw = model.flow_head.sample(condition, num_samples, num_steps, noise)
    projected = raw.clamp(-1, 1)
    tokens = condition.flatten(2).transpose(1, 2)
    prediction = model.candidate_cost_head(tokens, projected)
    if prediction['total_pred_cost'].shape != (condition.shape[0], 15, num_samples):
        raise RuntimeError('CandidateCostHead returned an unexpected ranking shape')
    decisions = select_candidate_policies(
        prediction['total_pred_cost'], raw, aero_scores)
    return {
        'raw_candidates': raw,
        'projected_candidates': projected,
        'prediction': prediction,
        'decisions': decisions,
    }


@torch.no_grad()
def generate_then_select(model, depth, state, noise=None, num_samples=8, num_steps=4):
    """Complete online path: representation, Flow, CostHead, and Policy A/B/C."""
    condition = model.extract_condition(depth, state)
    baseline = model.yopo_head(condition)
    aero_candidates = torch.tanh(baseline[:, :9]).permute(0, 2, 3, 1).reshape(
        -1, 15, 1, 9)
    aero_scores = F.softplus(baseline[:, 9]).reshape(-1, 15)
    result = sample_and_score_candidates(
        model, condition, aero_scores, noise, num_samples, num_steps)
    flow_endstates = model.state_transform.pred_to_endstate_flow(
        result['projected_candidates'])
    aero_endstates = model.state_transform.pred_to_endstate_flow(aero_candidates)
    result.update({
        'condition': condition,
        'aero_candidates': aero_candidates,
        'aero_scores': aero_scores,
        'flow_endstates': flow_endstates,
        'aero_endstates': aero_endstates,
        'selected_candidates': {
            name: selected_normalized_candidate(
                result['projected_candidates'], aero_candidates, decision)
            for name, decision in result['decisions'].items()
        },
        'selected_endstates': {
            name: selected_body_endstate(
                flow_endstates, aero_endstates, decision)
            for name, decision in result['decisions'].items()
        },
    })
    return result
