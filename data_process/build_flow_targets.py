"""Build a small offline target cache using the original AERO trajectory objective."""

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import torch
from torch.nn import functional as F
from ruamel.yaml import YAML

from config.config import cfg
from loss.loss_function import YOPOLoss
from policy.flow_checkpoint import load_aero_checkpoint
from policy.flow_targets import (PARAMETERIZATION, configuration_snapshot, generate_seeds,
                                 masked_diversity, observation_fingerprint, read_metadata,
                                 select_targets, validate_metadata)
from policy.state_transform import StateTransform, state_body2world
from policy.yopo_dataset import YOPODataset


class AeroCandidateEvaluator:
    """Adapt candidate axes to the existing 15-trajectory batching convention."""

    def __init__(self, objective, chunk_size, vertical_goal_weight=0.0):
        self.objective = objective
        self.transform = StateTransform()
        if chunk_size < 1:
            raise ValueError('evaluation_chunk_size must be positive')
        self.chunk_size = chunk_size
        self.vertical_goal_weight = float(vertical_goal_weight)

    @torch.no_grad()
    def __call__(self, params, sample):
        _, pos, rot, obs, map_id = [torch.as_tensor(x, device=params.device) for x in sample]
        valid = torch.isfinite(params).all(-1)
        clean = torch.where(valid[..., None], params, torch.zeros_like(params))
        ends = self.transform.pred_to_endstate_flow(clean[None])[0]
        goal, velocity, acceleration = state_body2world(pos, rot, obs[6:9], obs[:3], obs[3:6])
        start = torch.stack((pos, velocity, acceleration))
        costs, descriptors = [], []
        safety = self.objective.safety_loss
        for offset in range(0, params.shape[1], self.chunk_size):
            # Seed-major [K,15,9] ensures each original group has exactly 15 primitives.
            part = ends[:, offset:offset+self.chunk_size].transpose(0, 1)
            k = part.shape[0]
            flat = part.reshape(-1, 9)
            p, v, a = state_body2world(pos, rot, flat[:, :3], flat[:, 3:6], flat[:, 6:9])
            terminal = torch.stack((p, v, a), dim=1)
            initial = start.expand(k * 15, -1, -1)
            goal_exp = goal.expand(k * 15, -1)
            smooth, safe, goal_cost = self.objective(initial, terminal, goal_exp,
                                                     map_id.expand(k, -1))
            if self.vertical_goal_weight > 0.0:
                goal_cost = goal_cost + self.vertical_goal_weight * F.smooth_l1_loss(
                    p[:, 2], goal_exp[:, 2], beta=0.5, reduction='none')
            components = torch.stack([x.expand(k * 15) for x in (safe, smooth, goal_cost)], dim=-1)
            coefficients = safety.get_coefficient_from_derivative(
                terminal.transpose(1, 2), initial.transpose(1, 2), self.objective._L)
            times = params.new_full((k * 15, 1, 1), self.objective.sgm_time / 2)
            midpoint = safety.get_position_from_coeff(coefficients, times)[:, 0]
            descriptor = torch.cat((midpoint - pos, p - pos, v), dim=-1)
            # Non-finite polynomial generation/descriptor is invalid, regardless of cost.
            finite = torch.isfinite(coefficients).all(-1) & torch.isfinite(descriptor).all(-1)
            components[~finite] = float('nan')
            costs.append(components.reshape(k, 15, 3).transpose(0, 1))
            descriptors.append(descriptor.reshape(k, 15, 9).transpose(0, 1))
        costs = torch.cat(costs, dim=1)
        descriptors = torch.cat(descriptors, dim=1)
        valid &= torch.isfinite(costs).all(-1) & torch.isfinite(descriptors).all(-1)
        return costs, descriptors, valid, ends


def target_statistics(records, valid_candidates):
    counts = np.stack([x['num_valid_targets'] for x in records])
    masks = np.stack([x['valid_mask'] for x in records])
    costs = np.stack([x['target_costs'] for x in records])[masks]
    totals = np.stack([x['target_total_cost'] for x in records])[masks]
    sources = np.stack([x['target_source'] for x in records])[masks]
    descriptor = torch.from_numpy(np.stack([x['target_descriptor'] for x in records]))
    result = dict(samples=len(records), mean_valid_primitives_per_observation=float((counts > 0).sum(-1).mean()),
                  mean_valid_targets_per_primitive=float(counts.mean()),
                  valid_target_count_histogram={str(n): int((counts == n).sum()) for n in range(masks.shape[-1]+1)},
                  primitive_groups={'0': int((counts == 0).sum()), '1': int((counts == 1).sum()),
                                    '2-4': int(((counts >= 2) & (counts <= 4)).sum()),
                                    '5-8': int(((counts >= 5) & (counts <= 8)).sum())},
                  candidate_valid_ratio=float(np.concatenate(valid_candidates).mean()),
                  target_descriptor_diversity=masked_diversity(descriptor, torch.from_numpy(masks)),
                  selected_source_ratio={name: float((sources == i).mean()) if len(sources) else 0.
                                         for i, name in enumerate(('aero', 'anchor', 'sobol'))})
    for name, values in zip(('safe', 'smooth', 'goal', 'total'), (*costs.T, totals)):
        result[f'target_J_{name}'] = {'mean': float(values.mean()) if len(values) else None,
                                     'min': float(values.min()) if len(values) else None}
    return result


def visualize_targets(path, seed_positions, sources, selected, transform):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    positions = seed_positions[..., :3].cpu().numpy()
    sources = sources.cpu().numpy()
    target = torch.from_numpy(selected['target_params']).to(seed_positions)
    targets = transform.pred_to_endstate_flow(target[None])[0, ..., :3].cpu().numpy()
    anchors = transform.lattice_primitive.getStateLattice().cpu().flip(0).numpy()
    fig = plt.figure(figsize=(10, 8))
    ax = fig.add_subplot(111, projection='3d')
    for source, marker, color, label in ((0, '.', '#2878b5', 'AERO seeds'),
                                         (1, '+', '#2b9953', 'Anchor seeds'),
                                         (2, 'x', '#bb6633', 'Sobol seeds')):
        p = positions[sources == source]
        ax.scatter(*p.T, marker=marker, color=color, s=12, alpha=.35, label=label)
    ax.scatter(*anchors.T, marker='^', color='black', s=55, label='Primitive anchors')
    ax.scatter(*targets[selected['valid_mask']].T, facecolors='none', edgecolors='#c62742',
               s=60, label='Selected targets')
    ax.set(xlabel='Body x (m)', ylabel='Body y (m)', zlabel='Body z (m)', title=path.stem)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--split', choices=('train', 'val'), default='train')
    parser.add_argument('--max_samples', type=int, default=10)
    parser.add_argument('--output_dir', type=Path, default=ROOT / 'flow_targets')
    parser.add_argument('--aero_checkpoint', type=Path, required=True)
    parser.add_argument('--visualize_sample', help='Stable sample ID or zero-based subset index')
    args = parser.parse_args()
    if args.max_samples < 1:
        parser.error('--max_samples must be positive (no implicit full-dataset generation)')
    torch.set_num_threads(2)
    settings = dict(cfg['flow_target'])
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    dataset = YOPODataset(mode='valid' if args.split == 'val' else 'train',
                          max_samples_train=args.max_samples, max_samples_valid=args.max_samples,
                          sample_seed=settings['observation_seed'], use_flow_matching=False,
                          deterministic_observations=True)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = load_aero_checkpoint(args.aero_checkpoint, device, False).eval()
    checkpoint_hash = hashlib.sha256(args.aero_checkpoint.read_bytes()).hexdigest()
    metadata = dict(parameterization=PARAMETERIZATION, normalized_range=[-1., 1.],
                    radius_definition='physical_radius=(radius_norm+1)*radio_range',
                    configuration=configuration_snapshot(), flow_target=settings,
                    aero_checkpoint=str(args.aero_checkpoint.resolve()), checkpoint_sha256=checkpoint_hash,
                    git_commit=subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip(),
                    dataset_root=str((ROOT / cfg['dataset_path']).resolve()),
                    cost_components=['weighted_safe', 'weighted_smooth', 'weighted_goal'],
                    feasibility='finite polynomial and costs; continuous safety, no offline binary API',
                    splits={})
    if (output / 'metadata.yaml').exists():
        previous = read_metadata(output)
        validate_metadata(previous)
        for key in ('checkpoint_sha256', 'dataset_root'):
            if previous[key] != metadata[key]:
                raise ValueError(f'Cache metadata mismatch: {key}; use a different output directory')
        metadata = previous
    ids = [dataset.sample_id(i) for i in range(len(dataset))]
    if args.split in metadata['splits'] and metadata['splits'][args.split] != ids:
        raise ValueError('Existing split has a different sample manifest; use a different output directory')
    keys = {(e, s) for e, s, _ in dataset.index}
    objective = YOPOLoss(map_keys=keys)
    evaluator = AeroCandidateEvaluator(objective, settings['evaluation_chunk_size'])
    metadata['effective_cost_weights'] = {'safe': objective.safety_weight,
                                          'smooth': objective.smoothness_weight, 'goal': objective.goal_weight}
    split_dir = output / args.split
    split_dir.mkdir(exist_ok=True)
    records, valid_candidates = [], []
    visualized = False
    with torch.no_grad():
        for i in range(len(dataset)):
            sample = dataset[i]
            sid = dataset.sample_id(i)
            depth = torch.as_tensor(sample[0], device=device)[None]
            obs = torch.as_tensor(sample[3], device=device)[None]
            prepared = model.state_transform.prepare_input(model.state_transform.normalize_obs(obs.clone()))
            prediction, _ = model.forward_baseline(depth, prepared)
            baseline = prediction[0].flatten(1).transpose(0, 1)
            seed = (int(sid[:8], 16) + settings['generation_seed']) % (2**31)
            params, sources = generate_seeds(baseline, model.state_transform.lattice_primitive, settings, seed)
            costs, descriptors, valid, physical = evaluator(params, sample)
            selected = select_targets(params, costs, descriptors, valid, sources, settings)
            selected['sample_id'] = np.array(sid)
            selected['observation_fingerprint'] = np.array(observation_fingerprint(sample))
            path = split_dir / f'{sid}.npz'
            with path.with_suffix('.npz.tmp').open('wb') as stream:
                np.savez_compressed(stream, **selected)
            path.with_suffix('.npz.tmp').replace(path)
            records.append(selected)
            valid_candidates.append(valid.cpu().numpy().ravel())
            if args.visualize_sample in (sid, str(i)):
                visualize_targets(output / f'{args.split}_{sid}.png', physical, sources, selected, model.state_transform)
                visualized = True
            print(f'[{i+1}/{len(dataset)}] {sid}: valid_targets={selected["num_valid_targets"].tolist()}', flush=True)
    metadata['splits'][args.split] = ids
    with (output / 'metadata.yaml').open('w') as stream:
        YAML().dump(json.loads(json.dumps(metadata)), stream)
    stats = target_statistics(records, valid_candidates)
    with (output / f'{args.split}_statistics.json').open('w') as stream:
        json.dump(stats, stream, indent=2, allow_nan=False)
    print(json.dumps(stats, indent=2))
    if args.visualize_sample is not None and not visualized:
        raise ValueError(f'Visualization sample not found in selected split: {args.visualize_sample}')


if __name__ == '__main__':
    main()
