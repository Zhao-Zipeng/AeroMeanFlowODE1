"""Read-only audit of cached target costs under the original ESDF batching contexts."""

import argparse
from contextlib import contextmanager
from pathlib import Path
import sys
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import torch

from config.config import cfg
from data_process.build_flow_targets import AeroCandidateEvaluator
from eval.flow_distribution_diagnostics import (file_hash, load_aero_checkpoint, load_fixed_sets,
                                               protected_hashes, write_json)
from loss.loss_function import YOPOLoss
from policy.flow_targets import generate_seeds, read_metadata, select_targets


def match_seed_indices(seeds, targets, valid):
    """Exact match, not nearest approximation: every cached target came from one seed."""
    match = (targets[:, :, None] == seeds[:, None]).all(-1)
    if not match.any(-1)[valid].all():
        raise ValueError('Cached targets do not match regenerated seeds exactly')
    return match.long().argmax(-1)


@contextmanager
def trace_original_safety(safety):
    """Observe original function inputs/results without replacing its mathematics."""
    records = []
    pending = {}
    crop = safety.get_batch_sdf
    penalty = safety.cost_function
    query = safety.get_distance_cost

    def observed_crop(points, map_id):
        result = crop(points, map_id)
        _, origin, shape = result
        grid = 2 * ((points - origin[:, None]) / safety.voxel_size) / (shape - 1)[:, None] - 1
        pending.update(points=points.detach().cpu(),
                       query_valid=((grid < .99).all(-1) & (grid > -.99).all(-1)).cpu(),
                       origin=origin.detach().cpu(), shape=shape.detach().cpu())
        return result

    def observed_penalty(distance):
        result = penalty(distance)
        pending['unmasked_cost'] = result.detach().cpu()
        return result

    def observed_query(points, map_id):
        result = query(points, map_id)
        pending['masked_cost'] = result.detach().cpu()
        records.append(dict(pending))
        pending.clear()
        return result

    with patch.object(safety, 'get_batch_sdf', observed_crop), \
            patch.object(safety, 'cost_function', observed_penalty), \
            patch.object(safety, 'get_distance_cost', observed_query):
        yield records


def trace_arrays(records, eval_points):
    arrays = {}
    for key in ('points', 'query_valid', 'unmasked_cost', 'masked_cost'):
        value = torch.cat([record[key] for record in records])
        shape = (-1, 15, eval_points, 3) if key == 'points' else (-1, 15, eval_points)
        arrays[key] = value.reshape(shape).transpose(0, 1).contiguous()
    arrays['origins'] = torch.cat([r['origin'] for r in records])
    arrays['shapes'] = torch.cat([r['shape'] for r in records])
    return arrays


def decompose_safety_change(old, new, weight_dt):
    """Separate mask changes from interpolation changes using observed penalties."""
    old_mask, new_mask = old['query_valid'], new['query_valid']
    mask_delta = ((new_mask.float() - old_mask.float()) * old['unmasked_cost']).sum(-1) * weight_dt
    interpolation_delta = (new_mask * (new['unmasked_cost'] - old['unmasked_cost'])).sum(-1) * weight_dt
    actual_delta = (new['masked_cost'] - old['masked_cost']).sum(-1) * weight_dt
    return dict(mask_delta=mask_delta, interpolation_delta=interpolation_delta,
                actual_delta=actual_delta, changed_query_points=(old_mask != new_mask).sum(-1),
                decomposition_residual=actual_delta - mask_delta - interpolation_delta)


@torch.no_grad()
def audit_context(model, datasets, cache_dir):
    keys = {(e, s) for dataset in datasets.values() for e, s, _ in dataset.index}
    objective = YOPOLoss(map_keys=keys)
    original = AeroCandidateEvaluator(objective, cfg['flow_target']['evaluation_chunk_size'])
    selected_evaluator = AeroCandidateEvaluator(objective, 1)
    device = objective.device
    model_device = next(model.parameters()).device
    settings = cfg['flow_target']
    reports = []
    for split, dataset in datasets.items():
        for i in range(len(dataset)):
            sid = dataset.sample_id(i)
            sample = dataset.get_observation(i)
            obs = torch.as_tensor(sample[3], device=model_device)[None]
            prepared = model.state_transform.prepare_input(model.state_transform.normalize_obs(obs.clone()))
            prediction, _ = model.forward_baseline(torch.as_tensor(sample[0], device=model_device)[None], prepared)
            baseline = prediction[0].flatten(1).transpose(0, 1).to(device)
            seed = (int(sid[:8], 16) + settings['generation_seed']) % (2**31)
            seeds, sources = generate_seeds(baseline, model.state_transform.lattice_primitive, settings, seed)
            with np.load(Path(cache_dir) / split / f'{sid}.npz', allow_pickle=False) as archive:
                cached = dict(archive)
            targets = torch.as_tensor(cached['target_params'], device=device)
            valid = torch.as_tensor(cached['valid_mask'])
            seed_ids = match_seed_indices(seeds, targets, valid.to(device)).cpu()
            with trace_original_safety(objective.safety_loss) as old_trace:
                costs, descriptors, candidate_valid, _ = original(seeds, sample)
            regenerated = select_targets(seeds, costs, descriptors, candidate_valid, sources, settings)
            with trace_original_safety(objective.safety_loss) as new_trace:
                new_costs, _, _, _ = selected_evaluator(targets, sample)
            old_arrays = trace_arrays(old_trace, objective.safety_loss.eval_points)
            new_arrays = trace_arrays(new_trace, objective.safety_loss.eval_points)
            primitive = torch.arange(15)[:, None]
            matched = {key: old_arrays[key][primitive, seed_ids] for key in
                       ('points', 'query_valid', 'unmasked_cost', 'masked_cost')}
            weight_dt = objective.safety_weight * objective.sgm_time / objective.safety_loss.eval_points
            change = decompose_safety_change(matched, new_arrays, weight_dt)
            recovered_costs = costs.cpu()[primitive, seed_ids]
            cached_costs = torch.from_numpy(cached['target_costs'])
            actual_cost_delta = new_costs.cpu()[..., 0] - recovered_costs[..., 0]
            worst = torch.where(valid, change['actual_delta'].abs(), -1).flatten().argmax().item()
            p, slot = divmod(worst, valid.shape[1])
            row = {'split': split, 'sample_id': sid,
                   'selected_parameters_reproduced_exactly': np.array_equal(regenerated['target_params'], cached['target_params']),
                   'selected_sources_reproduced_exactly': np.array_equal(regenerated['target_source'], cached['target_source']),
                   'cache_cost_replay_max_abs_error': (recovered_costs[valid]-cached_costs[valid]).abs().max().item(),
                   'cache_weights_replay_max_abs_error': float(np.abs(regenerated['target_weights']-cached['target_weights']).max()),
                   'trajectory_point_max_abs_error': (matched['points'][valid]-new_arrays['points'][valid]).abs().max().item(),
                   'changed_query_mask_points': int(change['changed_query_points'][valid].sum()),
                   'total_query_points': int(valid.sum())*objective.safety_loss.eval_points,
                   'max_safety_cost_change': actual_cost_delta[valid].abs().max().item(),
                   'max_mask_contribution': change['mask_delta'][valid].abs().max().item(),
                   'max_interpolation_contribution': change['interpolation_delta'][valid].abs().max().item(),
                   'max_decomposition_residual': change['decomposition_residual'][valid].abs().max().item(),
                   'max_objective_trace_residual': (actual_cost_delta-change['actual_delta'])[valid].abs().max().item(),
                   'worst_candidate': {'primitive': p, 'target_slot': slot, 'original_seed': int(seed_ids[p, slot]),
                       'mask_delta': change['mask_delta'][p, slot].item(),
                       'interpolation_delta': change['interpolation_delta'][p, slot].item(),
                       'old_query_valid': matched['query_valid'][p, slot].tolist(),
                       'new_query_valid': new_arrays['query_valid'][p, slot].tolist(),
                       'old_crop_shape': old_arrays['shapes'][seed_ids[p, slot]].tolist(),
                       'new_crop_shape': new_arrays['shapes'][slot].tolist()}}
            reports.append(row)
            print(row, flush=True)
    return {'method': 'Original seed/selection replay; original SafetyLoss traced without changing results',
            'valid_definition': 'Numerically valid selected targets, not a binary safety label',
            'observations': reports}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--aero_checkpoint', type=Path, required=True)
    parser.add_argument('--cache_dir', type=Path, default=ROOT/'flow_targets')
    parser.add_argument('--output_dir', type=Path, default=ROOT/'outputs/flow_phase7_5_safety_audit')
    args = parser.parse_args()
    torch.set_num_threads(2)
    metadata = read_metadata(args.cache_dir)
    if file_hash(args.aero_checkpoint) != metadata['checkpoint_sha256']:
        raise ValueError('AERO checkpoint must match target cache')
    before = protected_hashes(args.cache_dir)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = load_aero_checkpoint(args.aero_checkpoint, device, False).eval()
    datasets, _, _ = load_fixed_sets(model, args.cache_dir, metadata, device)
    args.output_dir.mkdir(parents=True, exist_ok=False)
    result = audit_context(model, datasets, args.cache_dir)
    write_json(args.output_dir/'safety_context_audit.json', result)
    if protected_hashes(args.cache_dir) != before:
        raise AssertionError('Protected inputs changed')
    write_json(args.output_dir/'unchanged_inputs.json', {'unchanged': True, 'sha256': before})


if __name__ == '__main__':
    main()
