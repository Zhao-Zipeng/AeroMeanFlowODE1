"""Deployable frozen AERO Flow generate-then-select planner."""

from pathlib import Path

import torch

from policy.flow_v2_dataset import file_sha256
from policy.generate_then_select import (
    POLICY_A,
    POLICY_NAMES,
    freeze_for_generate_then_select,
    generate_then_select,
)
from train_flow_v2 import module_state, tensor_state_sha256
from train_flow_v2_plan import safe_torch_load


SUPPORTED_COST_PHASES = {
    '9-candidate-cost-learning',
    '11-safety-aware-candidate-cost',
}


def load_deployment_heads(model, flow_checkpoint, cost_checkpoint):
    """Load compatible frozen Flow and CostHead states with provenance checks."""
    flow_path = Path(flow_checkpoint)
    cost_path = Path(cost_checkpoint)
    flow = safe_torch_load(flow_path)
    cost = safe_torch_load(cost_path)
    if flow.get('phase') != '8-weak-planning-refinement':
        raise ValueError('Online Flow requires the formal Phase 8 checkpoint')
    if cost.get('phase') not in SUPPORTED_COST_PHASES:
        raise ValueError('Online CostHead requires a formal Phase 9 or Phase 11 checkpoint')
    if 'flow_head' not in flow or 'candidate_cost_head' not in cost:
        raise KeyError('Deployment checkpoint is missing its trainable module state')
    model.flow_head.load_state_dict(flow['flow_head'], strict=True)
    model.candidate_cost_head.load_state_dict(cost['candidate_cost_head'], strict=True)
    flow_state_sha = tensor_state_sha256(module_state(model, 'flow_head.', True))
    expected_flow_sha = cost.get('identity', {}).get('source_flow_state_sha256')
    if expected_flow_sha is not None and expected_flow_sha != flow_state_sha:
        raise ValueError('CostHead was trained against a different Flow state')
    expected_flow_file = cost.get('identity', {}).get('source_flow_checkpoint_sha256')
    if expected_flow_file is not None and expected_flow_file != file_sha256(flow_path):
        raise ValueError('CostHead was trained against a different Flow checkpoint file')
    freeze = freeze_for_generate_then_select(model)
    return {
        'flow_phase': flow['phase'],
        'flow_update': flow.get('progress', {}).get('update'),
        'flow_checkpoint': str(flow_path.resolve()),
        'flow_checkpoint_sha256': file_sha256(flow_path),
        'flow_state_sha256': flow_state_sha,
        'cost_phase': cost['phase'],
        'cost_update': cost.get('progress', {}).get('update'),
        'cost_checkpoint': str(cost_path.resolve()),
        'cost_checkpoint_sha256': file_sha256(cost_path),
        'cost_head_state_sha256': tensor_state_sha256(
            model.candidate_cost_head.state_dict()),
        'freeze': freeze,
    }


def _gather_score(values, indices):
    flat = values.flatten(1)
    safe_indices = indices.clamp_min(0)
    return flat.gather(1, safe_indices[:, None]).squeeze(1)


class FrozenFlowOnlinePlanner:
    """Stateful noise generator around the no-ESDF online policy."""

    def __init__(self, model, policy=POLICY_A, seed=0):
        if policy not in POLICY_NAMES:
            raise ValueError(f'Unknown online selection policy: {policy}')
        self.model = model
        self.policy = policy
        self.seed = int(seed)
        self.device = next(model.parameters()).device
        self.generator = torch.Generator(device=self.device).manual_seed(self.seed)
        freeze_for_generate_then_select(self.model)

    @torch.no_grad()
    def plan(self, depth, state, noise=None):
        if depth.ndim != 4 or depth.shape[1] != 1:
            raise ValueError('Depth must have shape [B,1,H,W]')
        if state.ndim not in (2, 4) or state.shape[0] != depth.shape[0]:
            raise ValueError('State must be physical [B,9] or prepared [B,9,3,5]')
        if noise is None:
            noise = torch.randn(
                depth.shape[0], 15, 8, 9, device=depth.device,
                dtype=depth.dtype, generator=self.generator)
        result = generate_then_select(self.model, depth, state, noise, 8, 4)
        decision = result['decisions'][self.policy]
        flow_score = _gather_score(
            result['prediction']['total_pred_cost'], decision['flow_index'])
        aero_score = result['aero_scores'].gather(
            1, decision['aero_index'][:, None]).squeeze(1)
        selected_score = torch.where(
            decision['uses_aero_fallback'], aero_score, flow_score)
        return {
            'selected_endstate': result['selected_endstates'][self.policy],
            'selected_candidate': result['selected_candidates'][self.policy],
            'selected_score': selected_score,
            'flow_index': decision['flow_index'],
            'aero_index': decision['aero_index'],
            'uses_flow': decision['uses_flow'],
            'uses_aero_fallback': decision['uses_aero_fallback'],
            'selection_available': decision['selection_available'],
            'raw_candidate_any_oor': (result['raw_candidates'].abs() > 1).any(-1),
            'prediction': result['prediction'],
        }
