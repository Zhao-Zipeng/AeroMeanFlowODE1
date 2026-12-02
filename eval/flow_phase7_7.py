"""Phase 7.7 candidate-independent cost verification and proposal coverage audit."""

import argparse
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import torch

from config.config import cfg
from data_process.build_flow_targets import AeroCandidateEvaluator
from loss.loss_function import YOPOLoss
from policy.flow_checkpoint import load_aero_checkpoint
from policy.flow_targets import generate_seeds, read_metadata
from policy.yopo_dataset import YOPODataset


SOURCE_NAMES = ('aero_centered', 'anchor_centered', 'sobol')


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')


def file_hash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def cache_hashes(cache_dir):
    paths = sorted(Path(cache_dir).rglob('*.npz')) + [Path(cache_dir) / 'metadata.yaml']
    return {str(path.resolve()): file_hash(path) for path in paths}


def source_counts(total, ratios):
    """Largest-remainder allocation with deterministic source-order tie breaking."""
    desired = np.asarray(ratios, dtype=np.float64) * total
    counts = np.floor(desired).astype(int)
    remainder = total - int(counts.sum())
    order = sorted(range(len(counts)), key=lambda i: (-(desired[i] - counts[i]), i))
    for index in order[:remainder]:
        counts[index] += 1
    return counts.tolist()


def nested_proposal_sets(baseline, lattice, settings, sizes, seed):
    """Generate the largest pool once and retain source-local prefixes for smaller M."""
    ratios = [settings['seed_ratio'][name] for name in ('aero', 'anchor', 'sobol')]
    maximum = max(sizes)
    maximum_counts = source_counts(maximum, ratios)
    maximum_settings = dict(settings)
    maximum_settings['seed_num'] = maximum
    maximum_settings['seed_ratio'] = {
        name: count / maximum for name, count in zip(('aero', 'anchor', 'sobol'), maximum_counts)}
    params, sources = generate_seeds(baseline, lattice, maximum_settings, seed)
    result = {}
    for size in sizes:
        counts = source_counts(size, ratios)
        indices = torch.cat([
            torch.where(sources[0] == source)[0][:count]
            for source, count in enumerate(counts)
        ])
        result[size] = (params.index_select(1, indices), sources.index_select(1, indices), counts)
    return result


def _restore_per_primitive_order(values, permutations):
    restored = torch.empty_like(values)
    for primitive in range(values.shape[0]):
        restored[primitive, permutations[primitive]] = values[primitive]
    return restored


@torch.no_grad()
def verify_cost_invariance(objective, params, sample, seed, chunk_sizes=(1, 4, 15, 64)):
    reference, _, reference_valid, _ = AeroCandidateEvaluator(objective, 1)(params, sample)
    generator = torch.Generator(device=params.device).manual_seed(seed)
    permutations = torch.stack([torch.randperm(params.shape[1], generator=generator,
                                                device=params.device) for _ in range(15)])
    permuted = torch.stack([params[p, permutations[p]] for p in range(15)])
    variants = []
    component_max = torch.zeros(3, dtype=torch.float64)
    total_max = 0.0
    for chunk_size in chunk_sizes:
        for ordering, candidate in (('original', params), ('random_per_primitive', permuted)):
            costs, _, valid, _ = AeroCandidateEvaluator(objective, chunk_size)(candidate, sample)
            if ordering != 'original':
                costs = _restore_per_primitive_order(costs, permutations)
                valid = _restore_per_primitive_order(valid, permutations)
            if not torch.equal(valid, reference_valid):
                raise AssertionError('Candidate validity changed with grouping/order')
            delta = (costs - reference).abs().double()
            valid_delta = delta[reference_valid]
            maxima = valid_delta.amax(0) if valid_delta.numel() else torch.zeros(3)
            total_delta = ((costs.sum(-1) - reference.sum(-1)).abs()[reference_valid].max().item()
                           if valid_delta.numel() else 0.0)
            component_max = torch.maximum(component_max, maxima.cpu())
            total_max = max(total_max, total_delta)
            variants.append({
                'chunk_size': chunk_size,
                'ordering': ordering,
                'max_delta_J_safe': maxima[0].item(),
                'max_delta_J_smooth': maxima[1].item(),
                'max_delta_J_goal': maxima[2].item(),
                'max_delta_J_total': total_delta,
            })
    return {
        'variants': variants,
        'max_delta_J_safe': component_max[0].item(),
        'max_delta_J_smooth': component_max[1].item(),
        'max_delta_J_goal': component_max[2].item(),
        'max_delta_J_total': total_max,
    }


def gain_distribution(values):
    values = np.asarray(values, dtype=np.float64)
    bins = np.array([-np.inf, -0.5, -0.1, -0.01, 0.0, 0.01, 0.1, 0.5, np.inf])
    counts, _ = np.histogram(values, bins=bins)
    labels = ('<-0.5', '[-0.5,-0.1)', '[-0.1,-0.01)', '[-0.01,0)',
              '[0,0.01)', '[0.01,0.1)', '[0.1,0.5)', '>=0.5')
    return {
        'min': float(values.min()),
        'p05': float(np.quantile(values, 0.05)),
        'p25': float(np.quantile(values, 0.25)),
        'median': float(np.median(values)),
        'p75': float(np.quantile(values, 0.75)),
        'p95': float(np.quantile(values, 0.95)),
        'max': float(values.max()),
        'histogram': {label: {'count': int(count), 'percentage': 100.0 * int(count) / len(values)}
                      for label, count in zip(labels, counts)},
    }


def summarize_coverage(rows, size):
    selected = [row for row in rows if row['M'] == size]
    aero = np.array([row['J_AERO'] for row in selected])
    best = np.array([row['J_best'] for row in selected])
    gain = aero - best
    sources = np.array([row['best_source_id'] for row in selected])
    return {
        'M': size,
        'groups': len(selected),
        'mean_J_AERO': float(aero.mean()),
        'mean_J_best': float(best.mean()),
        'mean_gain': float(gain.mean()),
        'median_gain': float(np.median(gain)),
        'percentage_J_best_better_than_AERO': 100.0 * float(np.mean(best < aero)),
        'percentage_J_best_no_worse_than_AERO': 100.0 * float(np.mean(best <= aero)),
        'gain_distribution': gain_distribution(gain),
        'best_candidate_source_ratio': {
            name: float(np.mean(sources == source)) for source, name in enumerate(SOURCE_NAMES)},
        'best_candidate_source_count': {
            name: int(np.sum(sources == source)) for source, name in enumerate(SOURCE_NAMES)},
    }


@torch.no_grad()
def run_audit(model, datasets, cache_dir, sizes=(64, 128, 256)):
    keys = {(environment, scene) for dataset in datasets.values()
            for environment, scene, _ in dataset.index}
    objective = YOPOLoss(map_keys=keys)
    objective.eval()
    device = objective.device
    model_device = next(model.parameters()).device
    settings = dict(cfg['flow_target'])
    rows = {'train': [], 'val': []}
    invariance_observations = []
    for split, dataset in datasets.items():
        for observation in range(len(dataset)):
            sample_id = dataset.sample_id(observation)
            sample = dataset.get_observation(observation)
            depth = torch.as_tensor(sample[0], device=model_device)[None]
            state = torch.as_tensor(sample[3], device=model_device)[None]
            prepared = model.state_transform.prepare_input(model.state_transform.normalize_obs(state.clone()))
            prediction, _ = model.forward_baseline(depth, prepared)
            baseline = prediction[0].flatten(1).transpose(0, 1).to(device)
            seed = (int(sample_id[:8], 16) + settings['generation_seed']) % (2**31)
            proposals = nested_proposal_sets(baseline, model.state_transform.lattice_primitive,
                                             settings, sizes, seed)
            params_max, sources_max, _ = proposals[max(sizes)]
            proposal_costs, _, proposal_valid, _ = AeroCandidateEvaluator(objective, 64)(params_max, sample)
            total_cost = proposal_costs.sum(-1)
            total_cost = torch.where(proposal_valid, total_cost,
                                     torch.full_like(total_cost, float('inf')))
            aero_components, _, aero_valid, _ = AeroCandidateEvaluator(objective, 1)(
                baseline[:, None], sample)
            if not aero_valid.all():
                raise ValueError(f'Invalid deterministic AERO candidate: {sample_id}')
            aero_cost = aero_components[:, 0].sum(-1)
            invariance = verify_cost_invariance(objective, proposals[min(sizes)][0], sample,
                                                seed + 77)
            invariance_observations.append({'split': split, 'sample_id': sample_id, **invariance})
            for size in sizes:
                params, sources, counts = proposals[size]
                # Prefix construction keeps these indices identical to the corresponding
                # columns in the already evaluated maximum proposal set.
                source_indices = torch.cat([
                    torch.where(sources_max[0] == source)[0][:count]
                    for source, count in enumerate(counts)
                ])
                selected_cost = total_cost.index_select(1, source_indices)
                selected_source = sources.index_select(1, torch.arange(size, device=device))
                best_cost, best_index = selected_cost.min(-1)
                best_source = selected_source.gather(1, best_index[:, None]).squeeze(1)
                for primitive in range(15):
                    rows[split].append({
                        'sample_id': sample_id,
                        'observation_index': observation,
                        'primitive_index': primitive,
                        'M': size,
                        'source_counts': dict(zip(SOURCE_NAMES, counts)),
                        'J_AERO': aero_cost[primitive].item(),
                        'J_best': best_cost[primitive].item(),
                        'gain': (aero_cost[primitive] - best_cost[primitive]).item(),
                        'best_source_id': int(best_source[primitive]),
                        'best_source': SOURCE_NAMES[int(best_source[primitive])],
                    })
            print(f'[{split} {observation + 1}/{len(dataset)}] {sample_id}', flush=True)

    invariance_summary = {
        key: max(row[key] for row in invariance_observations)
        for key in ('max_delta_J_safe', 'max_delta_J_smooth', 'max_delta_J_goal',
                    'max_delta_J_total')}
    invariance_summary.update(observations=len(invariance_observations),
                              candidate_count=min(sizes),
                              chunk_sizes=[1, 4, 15, 64],
                              orderings=['original', 'random_per_primitive'])
    return {
        'cost_invariance': {'summary': invariance_summary,
                            'per_observation': invariance_observations},
        'coverage': {split: {'summary': {str(size): summarize_coverage(split_rows, size)
                                        for size in sizes},
                            'per_group': split_rows}
                     for split, split_rows in rows.items()},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--aero_checkpoint', type=Path,
                        default=ROOT / 'saved/YopoDROMoE_27/epoch150.pth')
    parser.add_argument('--cache_dir', type=Path, default=ROOT / 'flow_targets')
    parser.add_argument('--output_dir', type=Path, default=ROOT / 'outputs/flow_phase7_7')
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.manual_seed(77)
    metadata = read_metadata(args.cache_dir)
    if file_hash(args.aero_checkpoint) != metadata['checkpoint_sha256']:
        raise ValueError('AERO checkpoint must match the fixed observation/cache manifest')
    before = cache_hashes(args.cache_dir)
    datasets = {}
    for split, mode in (('train', 'train'), ('val', 'valid')):
        ids = metadata['splits'][split]
        dataset = YOPODataset(mode, max_samples_train=len(ids), max_samples_valid=len(ids),
                              sample_seed=metadata['flow_target']['observation_seed'],
                              use_flow_matching=False, deterministic_observations=True)
        if [dataset.sample_id(i) for i in range(len(dataset))] != ids:
            raise ValueError(f'{split} observation manifest mismatch')
        datasets[split] = dataset
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = load_aero_checkpoint(args.aero_checkpoint, device, False).eval()
    result = run_audit(model, datasets, args.cache_dir)
    result['experiment'] = {
        'device': str(device),
        'aero_checkpoint': str(args.aero_checkpoint.resolve()),
        'aero_checkpoint_sha256': file_hash(args.aero_checkpoint),
        'sample_ids': metadata['splits'],
        'proposal_sizes': [64, 128, 256],
        'proposal_source_ratio': {'aero_centered': 0.25, 'anchor_centered': 0.25,
                                  'sobol': 0.50},
        'nested_proposals': True,
        'cost_query_domain': 'fixed full ESDF per environment/scene',
    }
    after = cache_hashes(args.cache_dir)
    if before != after:
        raise AssertionError('Formal target cache changed during Phase 7.7 audit')
    result['formal_target_cache_unchanged'] = True
    result['formal_target_cache_sha256'] = before
    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_json(args.output_dir / 'phase7_7_audit.json', result)
    print(json.dumps({'cost_invariance': result['cost_invariance']['summary'],
                      'coverage': {split: value['summary']
                                   for split, value in result['coverage'].items()}},
                     indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
