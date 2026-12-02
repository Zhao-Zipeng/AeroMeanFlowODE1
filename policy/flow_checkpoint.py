"""Explicit initialization of the existing MoEV2 from a baseline checkpoint."""

from pathlib import Path

import torch

from policy.yopo_network_moe import YopoNetworkMoEV2


def load_aero_checkpoint(checkpoint, device, use_flow_matching):
    path = Path(checkpoint)
    if not path.is_file():
        raise FileNotFoundError(f'A pretrained AERO checkpoint is required: {path}')
    state = torch.load(path, map_location='cpu', weights_only=True)
    key = 'fusion_moe.router.router.1.weight'
    if key not in state:
        raise ValueError('Expected a baseline YopoNetworkMoEV2 state dict')
    experts, fusion_hidden = state[key].shape[:2]
    hidden = state['image_backbone.cnn.output_layer.weight'].shape[0]
    model = YopoNetworkMoEV2(hidden_state=hidden, num_experts=experts,
                             fusion_hidden_dim=fusion_hidden, use_flow_matching=use_flow_matching)
    expected = model.state_dict()
    baseline_keys = {k for k in expected if not k.startswith(('flow_head.', 'candidate_cost_head.'))}
    if set(state) != baseline_keys:
        raise ValueError(f'Baseline checkpoint keys mismatch: missing={sorted(baseline_keys-set(state))}, '
                         f'unexpected={sorted(set(state)-baseline_keys)}')
    incompatible = model.load_state_dict(state, strict=not use_flow_matching)
    print(f'Loaded pretrained AERO modules: image_backbone, state_backbone, fusion_moe, yopo_head ({path})')
    print(f'Missing Flow modules (random initialization): {incompatible.missing_keys}')
    return model.to(device)
