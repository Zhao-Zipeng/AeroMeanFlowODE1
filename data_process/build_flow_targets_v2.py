"""Build and audit the Phase 7.8 quality-constrained Target V2 debug cache."""

import argparse
import json
import resource
import subprocess
import sys
import time
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import torch
from ruamel.yaml import YAML

from config.config import cfg
from data_process.build_flow_targets import AeroCandidateEvaluator
from eval.flow_phase7_7 import (SOURCE_NAMES as PROPOSAL_SOURCE_NAMES, cache_hashes, file_hash,
                               gain_distribution, nested_proposal_sets)
from loss.loss_function import YOPOLoss
from policy.flow_checkpoint import load_aero_checkpoint
from policy.flow_targets import configuration_snapshot, observation_fingerprint, read_metadata
from policy.flow_targets_v2 import (SOURCE_NAMES, VERSION, is_quality_qualified,
                                    load_target_cache_v2, select_quality_targets)
from policy.yopo_dataset import YOPODataset


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')


def synchronize(device):
    if device.type == 'cuda':
        torch.cuda.synchronize(device)


def rss_mb():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0


@torch.no_grad()
def prepare_cases(model, datasets, sizes):
    cases = []
    model_device = next(model.parameters()).device
    settings = dict(cfg['flow_target'])
    for split, dataset in datasets.items():
        for observation in range(len(dataset)):
            sample = dataset.get_observation(observation)
            sample_id = dataset.sample_id(observation)
            depth = torch.as_tensor(sample[0], device=model_device)[None]
            state = torch.as_tensor(sample[3], device=model_device)[None]
            prepared = model.state_transform.prepare_input(model.state_transform.normalize_obs(state.clone()))
            prediction, _ = model.forward_baseline(depth, prepared)
            baseline = prediction[0].flatten(1).transpose(0, 1)
            seed = (int(sample_id[:8], 16) + settings['generation_seed']) % (2**31)
            proposals = nested_proposal_sets(baseline, model.state_transform.lattice_primitive,
                                             settings, sizes, seed)
            cases.append({'split': split, 'observation_index': observation, 'sample_id': sample_id,
                          'sample': sample, 'baseline': baseline, 'proposals': proposals})
    return cases


@torch.no_grad()
def benchmark_safety_cost(objective, cases, sizes, chunk_size=64):
    safety = objective.safety_loss
    fixed_query = safety.get_distance_cost

    def legacy_query(points, map_id):
        maps, origin, shape = safety.get_batch_sdf(points, map_id)
        return safety._query_sdf(points, maps, origin, shape)

    device = objective.device
    paths = {}
    outputs = {}
    for name, query in (('fixed_full_scene', fixed_query), ('legacy_candidate_crop', legacy_query)):
        path_result = {}
        outputs[name] = {}
        context = patch.object(safety, 'get_distance_cost', query)
        with context:
            for size in sizes:
                synchronize(device)
                if device.type == 'cuda':
                    torch.cuda.reset_peak_memory_stats(device)
                memory_before = rss_mb()
                start = time.perf_counter()
                evaluated = []
                for case in cases:
                    params = case['proposals'][size][0].to(device)
                    costs, _, valid, _ = AeroCandidateEvaluator(objective, chunk_size)(params, case['sample'])
                    if not valid.all():
                        raise ValueError(f'Non-finite benchmark proposal: {case["sample_id"]}, M={size}')
                    evaluated.append(costs.cpu())
                synchronize(device)
                elapsed = time.perf_counter() - start
                candidate_count = len(cases) * 15 * size
                outputs[name][size] = evaluated
                path_result[str(size)] = {
                    'observations': len(cases),
                    'trajectory_candidates': candidate_count,
                    'wall_time_seconds': elapsed,
                    'candidates_per_second': candidate_count / elapsed,
                    'CPU_peak_RSS_before_MB': memory_before,
                    'CPU_peak_RSS_after_MB': rss_mb(),
                    'peak_CUDA_memory_MB': (torch.cuda.max_memory_allocated(device) / 1024**2
                                            if device.type == 'cuda' else None),
                    'checksum_total_cost': float(sum(x.sum() for x in evaluated)),
                }
        paths[name] = path_result
    comparison = {}
    for size in sizes:
        fixed = torch.cat([x.flatten(0, 1) for x in outputs['fixed_full_scene'][size]])
        legacy = torch.cat([x.flatten(0, 1) for x in outputs['legacy_candidate_crop'][size]])
        delta = (fixed - legacy).abs()
        comparison[str(size)] = {
            'max_absolute_component_cost_difference': delta.max().item(),
            'mean_absolute_component_cost_difference': delta.mean().item(),
            'fixed_over_legacy_wall_time_ratio': (
                paths['fixed_full_scene'][str(size)]['wall_time_seconds']
                / paths['legacy_candidate_crop'][str(size)]['wall_time_seconds']),
        }
    return {'device': str(device), 'map_build_time_excluded': True, 'chunk_size': chunk_size,
            'paths': paths, 'old_new_comparison': comparison}


def pair_diversities(descriptor, mask, weights):
    positions = descriptor[mask, 3:6].astype(np.float64)
    probabilities = weights[mask].astype(np.float64)
    if len(positions) < 2:
        return 0.0, 0.0
    distance = np.linalg.norm(positions[:, None] - positions[None, :], axis=-1)
    off_diagonal = ~np.eye(len(positions), dtype=bool)
    weighted = float(np.sum(probabilities[:, None] * probabilities[None, :] * distance))
    return weighted, float(distance[off_diagonal].mean())


def cache_group_rows(data, costs=None, descriptors=None, tolerance=1e-6):
    costs = data['target_total_cost'] if costs is None else costs
    descriptors = data['target_descriptor'] if descriptors is None else descriptors
    rows = []
    for primitive in range(15):
        mask = data['valid_mask'][primitive]
        weights_raw = data['target_weights'][primitive]
        values_raw = costs[primitive]
        aero_raw = data['J_AERO'][primitive]
        weights = weights_raw.astype(np.float64)
        values = values_raw.astype(np.float64)
        aero = float(aero_raw)
        qualified = is_quality_qualified(values_raw, aero_raw, tolerance)
        weighted_diversity, unweighted_diversity = pair_diversities(
            descriptors[primitive], mask, weights)
        expected = float(np.sum(
            weights_raw[mask] * values_raw[mask], dtype=values_raw.dtype))
        gate_violation = float(weights[(~qualified) & mask].sum())
        rows.append({
            'primitive_index': primitive,
            'J_AERO': aero,
            'J_best': float(values[mask].min()),
            'J_expected': expected,
            'expected_gain': aero - expected,
            'best_target_gain': aero - float(values[mask].min()),
            'P_worse': float(weights[(values > aero) & mask].sum()),
            'P_better': float(weights[(values < aero) & mask].sum()),
            'P_gate_violation': gate_violation,
            'P_beyond_tolerance': gate_violation,
            'N_eff': float(1.0 / np.dot(weights[mask], weights[mask])),
            'weight_entropy_nats': float(-np.sum(weights[mask] * np.log(weights[mask]))),
            'max_target_weight': float(weights[mask].max()),
            'weighted_diversity_m': weighted_diversity,
            'unweighted_diversity_m': unweighted_diversity,
            'target_count': int(mask.sum()),
        })
    return rows


def summarize_rows(rows, tolerance=1e-6):
    def values(key):
        return np.asarray([row[key] for row in rows], dtype=np.float64)
    gain = values('expected_gain')
    counts = values('target_count')
    multimodal = counts >= 2
    return {
        'groups': len(rows),
        'mean_J_AERO': float(values('J_AERO').mean()),
        'mean_J_best': float(values('J_best').mean()),
        'mean_J_expected': float(values('J_expected').mean()),
        'mean_expected_gain': float(gain.mean()),
        'median_expected_gain': float(np.median(gain)),
        'percentage_J_expected_no_worse_than_AERO': 100.0 * float(np.mean(gain >= 0)),
        'percentage_J_expected_within_tolerance': 100.0 * float(np.mean(gain >= -tolerance)),
        'mean_P_worse': float(values('P_worse').mean()),
        'max_P_worse': float(values('P_worse').max()),
        'mean_P_better': float(values('P_better').mean()),
        'mean_P_gate_violation': float(values('P_gate_violation').mean()),
        'max_P_gate_violation': float(values('P_gate_violation').max()),
        'max_P_beyond_tolerance': float(values('P_beyond_tolerance').max()),
        'mean_N_eff': float(values('N_eff').mean()),
        'median_N_eff': float(np.median(values('N_eff'))),
        'mean_weight_entropy_nats': float(values('weight_entropy_nats').mean()),
        'mean_max_target_weight': float(values('max_target_weight').mean()),
        'mean_weighted_diversity_all_groups_m': float(values('weighted_diversity_m').mean()),
        'mean_unweighted_diversity_all_groups_m': float(values('unweighted_diversity_m').mean()),
        'mean_weighted_diversity_multimodal_groups_m': (
            float(values('weighted_diversity_m')[multimodal].mean()) if multimodal.any() else 0.0),
        'mean_unweighted_diversity_multimodal_groups_m': (
            float(values('unweighted_diversity_m')[multimodal].mean()) if multimodal.any() else 0.0),
        'mean_target_count': float(counts.mean()),
        'median_target_count': float(np.median(counts)),
        'percentage_target_count_at_least_2': 100.0 * float(multimodal.mean()),
        'target_count_distribution': {
            'R=1': int(np.sum(counts == 1)),
            'R=2': int(np.sum(counts == 2)),
            'R=3-4': int(np.sum((counts >= 3) & (counts <= 4))),
            'R=5-8': int(np.sum((counts >= 5) & (counts <= 8))),
        },
        'mean_best_target_gain': float(values('best_target_gain').mean()),
        'median_best_target_gain': float(np.median(values('best_target_gain'))),
        'expected_gain_distribution': gain_distribution(gain),
    }


def source_statistics(records):
    count = np.zeros(4, dtype=np.int64)
    mass = np.zeros(4, dtype=np.float64)
    best_count = np.zeros(3, dtype=np.int64)
    groups = 0
    for data in records:
        mask = data['valid_mask']
        source = data['target_source']
        weights = data['target_weights']
        for source_id in range(4):
            count[source_id] += int(np.sum((source == source_id) & mask))
            mass[source_id] += float(weights[(source == source_id) & mask].sum())
        for source_id in range(3):
            best_count[source_id] += int(np.sum(data['best_proposal_source'] == source_id))
        groups += 15
    total_count = int(count.sum())
    return {
        'selected_target_count': {name: int(count[i]) for i, name in enumerate(SOURCE_NAMES)},
        'selected_target_count_ratio': {name: float(count[i] / total_count)
                                        for i, name in enumerate(SOURCE_NAMES)},
        'weighted_probability_mass_ratio': {name: float(mass[i] / groups)
                                            for i, name in enumerate(SOURCE_NAMES)},
        'best_proposal_source_count': {name: int(best_count[i])
                                       for i, name in enumerate(PROPOSAL_SOURCE_NAMES)},
        'best_proposal_source_ratio': {name: float(best_count[i] / groups)
                                       for i, name in enumerate(PROPOSAL_SOURCE_NAMES)},
    }


def qualified_count_statistics(values):
    values = np.asarray(values, dtype=np.int64)
    return {
        'min': int(values.min()), 'p25': float(np.quantile(values, 0.25)),
        'median': float(np.median(values)), 'p75': float(np.quantile(values, 0.75)),
        'p95': float(np.quantile(values, 0.95)), 'max': int(values.max()),
        'histogram': {
            'Q=0': int(np.sum(values == 0)), 'Q=1': int(np.sum(values == 1)),
            'Q=2': int(np.sum(values == 2)),
            'Q=3-4': int(np.sum((values >= 3) & (values <= 4))),
            'Q=5-8': int(np.sum((values >= 5) & (values <= 8))),
            'Q>=9': int(np.sum(values >= 9)),
        },
    }


@torch.no_grad()
def generate_and_audit(objective, cases, v1_dir, v2_dir, tolerance):
    settings = dict(cfg['flow_target'])
    settings['seed_num'] = 256
    evaluator = AeroCandidateEvaluator(objective, 64)
    v2_records = {'train': [], 'val': []}
    v1_rows = {'train': [], 'val': []}
    v2_rows = {'train': [], 'val': []}
    device = objective.device
    for index, case in enumerate(cases):
        split = case['split']
        params, sources, _ = case['proposals'][256]
        params = params.to(device)
        sources = sources.to(device)
        proposal_costs, proposal_descriptors, proposal_valid, _ = evaluator(params, case['sample'])
        baseline = case['baseline'].to(device)
        aero_costs, aero_descriptors, aero_valid, _ = AeroCandidateEvaluator(objective, 1)(
            baseline[:, None], case['sample'])
        if not aero_valid.all():
            raise ValueError(f'Invalid AERO reference: {case["sample_id"]}')
        selected = select_quality_targets(
            params, proposal_costs, proposal_descriptors, proposal_valid, sources, baseline,
            aero_costs[:, 0], aero_descriptors[:, 0], settings, tolerance)
        selected['sample_id'] = np.array(case['sample_id'])
        selected['observation_fingerprint'] = np.array(observation_fingerprint(case['sample']))
        split_dir = Path(v2_dir) / split
        split_dir.mkdir(parents=True, exist_ok=True)
        path = split_dir / f'{case["sample_id"]}.npz'
        with path.with_suffix('.npz.tmp').open('wb') as stream:
            np.savez_compressed(stream, **selected)
        path.with_suffix('.npz.tmp').replace(path)
        loaded = load_target_cache_v2(path, settings['target_num_max'], tolerance)
        v2_records[split].append(loaded)
        v2_group = cache_group_rows(loaded, tolerance=tolerance)
        for row in v2_group:
            row.update(sample_id=case['sample_id'], observation_index=case['observation_index'])
        v2_rows[split].extend(v2_group)

        with np.load(Path(v1_dir) / split / f'{case["sample_id"]}.npz', allow_pickle=False) as archive:
            v1 = dict(archive)
        v1_params = torch.as_tensor(v1['target_params'], device=device)
        v1_costs, v1_descriptors, v1_valid, _ = evaluator(v1_params, case['sample'])
        v1_mask = torch.as_tensor(v1['valid_mask'], device=device)
        if not v1_valid[v1_mask].all():
            raise ValueError(f'Invalid V1 target under stable cost: {case["sample_id"]}')
        v1['J_AERO'] = loaded['J_AERO']
        stable_costs = v1_costs.sum(-1).cpu().numpy()
        stable_descriptors = v1_descriptors.cpu().numpy()
        old_rows = cache_group_rows(v1, stable_costs, stable_descriptors, tolerance)
        for row in old_rows:
            row.update(sample_id=case['sample_id'], observation_index=case['observation_index'])
        v1_rows[split].extend(old_rows)
        print(f'[V2 {index + 1}/{len(cases)}] {split}/{case["sample_id"]}', flush=True)

    audit = {}
    for split in ('train', 'val'):
        v1_summary = summarize_rows(v1_rows[split], tolerance)
        v2_summary = summarize_rows(v2_rows[split], tolerance)
        qualified = np.concatenate([record['quality_qualified_count'] for record in v2_records[split]])
        fallback = np.concatenate([record['fallback_mask'] for record in v2_records[split]])
        v2_summary.update(
            fallback_AERO_percentage=100.0 * float(fallback.mean()),
            percentage_with_at_least_2_quality_qualified_proposals=100.0 * float(np.mean(qualified >= 2)),
            mean_quality_qualified_proposals=float(qualified.mean()),
            median_quality_qualified_proposals=float(np.median(qualified)),
            quality_qualified_count_distribution=qualified_count_statistics(qualified),
            source_statistics=source_statistics(v2_records[split]),
        )
        audit[split] = {'V1_stable_cost': v1_summary, 'V2': v2_summary,
                        'V1_per_group': v1_rows[split], 'V2_per_group': v2_rows[split]}
    return audit


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--aero_checkpoint', type=Path,
                        default=ROOT / 'saved/YopoDROMoE_27/epoch150.pth')
    parser.add_argument('--v1_dir', type=Path, default=ROOT / 'flow_targets')
    parser.add_argument('--v2_dir', type=Path, default=ROOT / 'flow_targets_v2')
    parser.add_argument('--output_dir', type=Path, default=ROOT / 'outputs/flow_phase7_8')
    parser.add_argument('--numerical_tolerance', type=float, default=1e-6)
    args = parser.parse_args()
    if args.numerical_tolerance < 0:
        parser.error('numerical_tolerance must be nonnegative')
    torch.set_num_threads(2)
    torch.manual_seed(78)
    v1_metadata = read_metadata(args.v1_dir)
    if file_hash(args.aero_checkpoint) != v1_metadata['checkpoint_sha256']:
        raise ValueError('AERO checkpoint must match V1 observation manifest')
    v1_before = cache_hashes(args.v1_dir)
    datasets = {}
    for split, mode in (('train', 'train'), ('val', 'valid')):
        ids = v1_metadata['splits'][split]
        dataset = YOPODataset(mode, max_samples_train=len(ids), max_samples_valid=len(ids),
                              sample_seed=v1_metadata['flow_target']['observation_seed'],
                              use_flow_matching=False, deterministic_observations=True)
        if [dataset.sample_id(i) for i in range(len(dataset))] != ids:
            raise ValueError(f'{split} observation manifest mismatch')
        datasets[split] = dataset
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = load_aero_checkpoint(args.aero_checkpoint, device, False).eval()
    keys = {(environment, scene) for dataset in datasets.values()
            for environment, scene, _ in dataset.index}
    objective = YOPOLoss(map_keys=keys).eval()
    sizes = (64, 128, 256)
    cases = prepare_cases(model, datasets, sizes)

    # Benchmark must complete before any Target V2 cache directory is created.
    benchmark = benchmark_safety_cost(objective, cases, sizes)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_json(args.output_dir / 'safety_cost_benchmark.json', benchmark)
    print('SafetyCost benchmark complete; starting Target V2 generation.', flush=True)

    args.v2_dir.mkdir(parents=True, exist_ok=True)
    metadata = {
        'version': VERSION,
        'parameterization': v1_metadata['parameterization'],
        'normalized_range': [-1.0, 1.0],
        'proposal': {'M': 256, 'source_ratio': {'aero': 0.25, 'anchor': 0.25, 'sobol': 0.50},
                     'source_counts': {'aero': 64, 'anchor': 64, 'sobol': 128}},
        'quality_gate': {'definition': 'J_proposal <= J_AERO + numerical_tolerance',
                         'numerical_tolerance': args.numerical_tolerance,
                         'fallback': 'singleton deterministic AERO'},
        'selection': {'R_max': int(cfg['flow_target']['target_num_max']),
                      'preselect_num': int(cfg['flow_target']['preselect_num']),
                      'diversity_descriptor': '[p(T/2), p(T), v(T)]',
                      'diversity_alpha': float(cfg['flow_target']['diversity_alpha']),
                      'target_temperature': float(cfg['flow_target']['target_temperature']),
                      'uniform_mix': float(cfg['flow_target']['uniform_mix'])},
        'aero_checkpoint': str(args.aero_checkpoint.resolve()),
        'checkpoint_sha256': file_hash(args.aero_checkpoint),
        'cost_configuration': {'effective_weights': v1_metadata['effective_cost_weights'],
                               'configuration': configuration_snapshot()},
        'SafetyCost': {'version': 'candidate-independent-full-scene-v1',
                       'query_domain': 'fixed full ESDF for each environment/scene',
                       'safety_loss_sha256': file_hash(ROOT / 'loss/safety_loss.py')},
        'generation_seed': int(cfg['flow_target']['generation_seed']),
        'observation_seed': int(cfg['flow_target']['observation_seed']),
        'git_state': {'commit': subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT,
                                                       text=True).strip(),
                      'working_tree_dirty': bool(subprocess.check_output(
                          ['git', 'status', '--porcelain'], cwd=ROOT, text=True).strip())},
        'splits': v1_metadata['splits'],
        'v1_cache_sha256': v1_before,
    }
    with (args.v2_dir / 'metadata.yaml').open('w') as stream:
        YAML().dump(json.loads(json.dumps(metadata)), stream)
    audit = generate_and_audit(objective, cases, args.v1_dir, args.v2_dir,
                               args.numerical_tolerance)
    if cache_hashes(args.v1_dir) != v1_before:
        raise AssertionError('V1 target cache changed during Target V2 generation')
    result = {'benchmark': benchmark, 'teacher_audit': audit,
              'V1_cache_unchanged': True, 'V1_cache_sha256': v1_before,
              'V2_metadata': metadata}
    write_json(args.output_dir / 'phase7_8_audit.json', result)
    print(json.dumps({split: {'V1': audit[split]['V1_stable_cost'],
                             'V2': audit[split]['V2']}
                      for split in ('train', 'val')}, indent=2, allow_nan=False), flush=True)


if __name__ == '__main__':
    main()
