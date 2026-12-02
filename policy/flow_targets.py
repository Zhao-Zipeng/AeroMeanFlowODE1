"""Flow target selection and strict cache contracts (no sensor data duplication)."""

import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from ruamel.yaml import YAML

from config.config import cfg


PARAMETERIZATION = 'aero-grid-reversed-lattice-normalized-pva-v1'
CONFIG_KEYS = (
    'vel_max_train', 'acc_max_train', 'sgm_time', 'radio_range', 'radio_num',
    'horizon_num', 'vertical_num', 'horizon_camera_fov', 'vertical_camera_fov',
    'horizon_anchor_fov', 'vertical_anchor_fov', 'ws', 'wc', 'wg', 'd0', 'r',
    'map_expand_min', 'map_expand_max', 'image_height', 'image_width', 'goal_length',
    'vx_mean_unit', 'vy_mean_unit', 'vz_mean_unit', 'vx_std_unit', 'vy_std_unit',
    'vz_std_unit', 'ax_mean_unit', 'ay_mean_unit', 'az_mean_unit', 'ax_std_unit',
    'ay_std_unit', 'az_std_unit', 'goal_pitch_std', 'goal_yaw_std')


def configuration_snapshot():
    return json.loads(json.dumps({k: cfg[k] for k in CONFIG_KEYS}))


def observation_fingerprint(sample):
    digest = hashlib.sha256()
    for value in sample:
        arr = np.ascontiguousarray(value)
        digest.update(str((arr.shape, arr.dtype.str)).encode())
        digest.update(arr.tobytes())
    return digest.hexdigest()


def read_metadata(root):
    path = Path(root) / 'metadata.yaml'
    if not path.is_file():
        raise FileNotFoundError(f'Missing Flow cache metadata: {path}')
    with path.open() as stream:
        return YAML(typ='safe').load(stream)


def validate_metadata(metadata):
    if metadata.get('parameterization') != PARAMETERIZATION:
        raise ValueError('Incompatible Flow cache parameterization')
    if metadata.get('configuration') != configuration_snapshot():
        raise ValueError('Flow cache trajectory/observation configuration mismatch; rebuild cache')
    if metadata.get('flow_target') != dict(cfg['flow_target']):
        raise ValueError('Flow target configuration mismatch; rebuild cache or restore configuration')


def validate_target_cache(data, target_num):
    shapes = {'target_params': (15, target_num, 9), 'target_costs': (15, target_num, 3),
              'target_total_cost': (15, target_num), 'target_weights': (15, target_num),
              'valid_mask': (15, target_num), 'primitive_valid': (15,),
              'num_valid_targets': (15,), 'target_source': (15, target_num),
              'target_descriptor': (15, target_num, 9)}
    for key, shape in shapes.items():
        if key not in data or data[key].shape != shape:
            raise ValueError(f'Invalid Flow cache shape for {key}; expected {shape}')
        if not np.isfinite(data[key]).all():
            raise ValueError(f'Non-finite Flow cache field: {key}')
    mask, weights = data['valid_mask'], data['target_weights']
    if mask.dtype != np.bool_ or data['primitive_valid'].dtype != np.bool_:
        raise ValueError('Flow cache masks must be bool')
    for key in ('target_params', 'target_costs', 'target_total_cost', 'target_weights', 'target_descriptor'):
        if data[key].dtype != np.float32:
            raise ValueError(f'{key} must be float32')
    if not np.array_equal(mask.sum(-1), data['num_valid_targets']):
        raise ValueError('Flow valid target counts disagree with mask')
    if not np.array_equal(mask.any(-1), data['primitive_valid']):
        raise ValueError('Flow primitive validity disagrees with target mask')
    if np.any(weights[~mask] != 0) or np.any(weights < 0):
        raise ValueError('Invalid padding or negative weights')
    if not np.allclose(weights.sum(-1), mask.any(-1).astype(float), atol=1e-6):
        raise ValueError('Flow target weights must sum to one on valid primitives')
    if np.any(np.abs(data['target_params']) > 1):
        raise ValueError('Flow target parameters outside [-1,1]')
    if np.any(~np.isin(data['target_source'][mask], [0, 1, 2])) or np.any(data['target_source'][~mask] != -1):
        raise ValueError('Invalid Flow target source IDs')


def load_target_cache(path, sample_id, fingerprint, target_num):
    if not Path(path).is_file():
        raise FileNotFoundError(f'Missing Flow target cache: {path}')
    with np.load(path, allow_pickle=False) as archive:
        data = dict(archive)
    if str(data.get('sample_id', '')) != sample_id:
        raise ValueError(f'Flow cache sample ID mismatch: {path}')
    if str(data.get('observation_fingerprint', '')) != fingerprint:
        raise ValueError(f'Flow cache observation fingerprint mismatch: {path}')
    validate_target_cache(data, target_num)
    return data


def generate_seeds(baseline, lattice, settings, seed):
    """Return grid-ordered [15,M,9] seeds and [15,M] source IDs."""
    m = settings['seed_num']
    ratios = [settings['seed_ratio'][name] for name in ('aero', 'anchor', 'sobol')]
    if m < 1 or min(ratios) < 0 or abs(sum(ratios) - 1) > 1e-6:
        raise ValueError('Invalid seed_num or seed ratios')
    counts = [round(m * ratio) for ratio in ratios]
    if sum(counts) != m:
        raise ValueError('seed_num * seed ratios must yield integer counts summing to seed_num')
    rng = torch.Generator(device=baseline.device).manual_seed(seed)
    center = torch.zeros_like(baseline)
    # Lattice stores position anchors only; v/a center is rest in primitive frame.
    radius = lattice.getStateLattice().to(baseline).flip(0).norm(dim=-1)
    center[:, 2] = radius / lattice.radio_range - 1
    parts = []
    for name, mean, count in zip(('aero', 'anchor'), (baseline, center), counts[:2]):
        scale = settings[f'{name}_noise_scale']
        scales = baseline.new_tensor([scale['angle']] * 2 + [scale['radius']] +
                                     [scale['velocity']] * 3 + [scale['acceleration']] * 3)
        noise = torch.randn(15, count, 9, generator=rng, device=baseline.device)
        parts.append((mean[:, None] + noise * scales).clamp(-1, 1))
    sobol = torch.quasirandom.SobolEngine(9, scramble=True, seed=seed)
    parts.append((2 * sobol.draw(15 * counts[2]).to(baseline) - 1).reshape(15, counts[2], 9))
    sources = torch.repeat_interleave(torch.arange(3, device=baseline.device),
                                     torch.tensor(counts, device=baseline.device)).expand(15, -1)
    return torch.cat(parts, dim=1), sources


def _minmax(values):
    span = values.max() - values.min()
    return (values - values.min()) / span.clamp_min(1e-8)


def select_targets(params, costs, descriptors, valid, sources, settings):
    """Select unique low-cost diverse targets; missing entries remain padding."""
    r = settings['target_num_max']
    if min(r, settings['preselect_num']) < 1 or settings['target_temperature'] <= 0:
        raise ValueError('Target counts and temperature must be positive')
    if not 0 <= settings['uniform_mix'] <= 1:
        raise ValueError('uniform_mix must be in [0,1]')
    device = params.device
    result = {key: torch.zeros(shape, device=device) for key, shape in {
        'target_params': (15, r, 9), 'target_costs': (15, r, 3),
        'target_total_cost': (15, r), 'target_weights': (15, r),
        'target_descriptor': (15, r, 9)}.items()}
    result['valid_mask'] = torch.zeros(15, r, dtype=torch.bool, device=device)
    result['target_source'] = torch.full((15, r), -1, dtype=torch.int64, device=device)
    total = costs.sum(-1)
    valid = (valid & torch.isfinite(params).all(-1) & torch.isfinite(costs).all(-1)
             & torch.isfinite(descriptors).all(-1) & torch.isfinite(total))
    for primitive in range(15):
        pool = torch.where(valid[primitive])[0]
        pool = pool[torch.argsort(total[primitive, pool], stable=True)][:settings['preselect_num']]
        chosen = []
        while pool.numel() and len(chosen) < r:
            if not chosen:
                index = pool[0]
            else:
                distances = torch.cdist(descriptors[primitive, pool],
                                        descriptors[primitive, torch.stack(chosen)]).amin(-1)
                score = _minmax(distances) - settings['diversity_alpha'] * _minmax(total[primitive, pool])
                index = pool[score.argmax()]
            chosen.append(index)
            # Do not fill slots by choosing duplicate parameter vectors.
            duplicate = (params[primitive, pool] == params[primitive, index]).all(-1)
            pool = pool[~duplicate]
        if not chosen:
            continue
        indices = torch.stack(chosen)
        n = len(chosen)
        for key, values in (('target_params', params), ('target_costs', costs),
                            ('target_total_cost', total), ('target_descriptor', descriptors)):
            result[key][primitive, :n] = values[primitive, indices]
        result['valid_mask'][primitive, :n] = True
        result['target_source'][primitive, :n] = sources[primitive, indices]
        selected_cost = total[primitive, indices]
        weights = torch.softmax(-(selected_cost - selected_cost.min()) / settings['target_temperature'], dim=0)
        mix = settings['uniform_mix']
        result['target_weights'][primitive, :n] = (1 - mix) * weights + mix / n
    result['primitive_valid'] = result['valid_mask'].any(-1)
    result['num_valid_targets'] = result['valid_mask'].sum(-1)
    arrays = {key: value.detach().cpu().numpy() for key, value in result.items()}
    validate_target_cache(arrays, r)
    return arrays


def masked_diversity(values, mask):
    """Mean pair distance within a primitive; no cross-primitive distances."""
    distances = torch.cdist(values.float(), values.float())
    pairs = mask[..., :, None] & mask[..., None, :]
    pairs &= ~torch.eye(values.shape[-2], dtype=torch.bool, device=values.device)
    return distances[pairs].mean().item() if pairs.any() else 0.0
