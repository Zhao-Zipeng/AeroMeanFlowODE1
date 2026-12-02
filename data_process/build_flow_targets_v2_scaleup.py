"""Phase 7.9 stratified Target V2 scale-up cache generation and audit."""

import argparse
import json
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import torch
from ruamel.yaml import YAML

from config.config import cfg
from data_process.build_flow_targets import AeroCandidateEvaluator
from data_process.build_flow_targets_v2 import (cache_group_rows, file_hash,
                                                qualified_count_statistics, source_statistics,
                                                summarize_rows, write_json)
from eval.flow_phase7_7 import cache_hashes
from loss.loss_function import YOPOLoss
from policy.flow_checkpoint import load_aero_checkpoint
from policy.flow_targets import configuration_snapshot, generate_seeds, observation_fingerprint
from policy.flow_targets_v2 import VERSION, load_target_cache_v2, select_quality_targets
from policy.yopo_dataset import YOPODataset


EXPECTED_V2 = {
    'proposal': {
        'M': 256,
        'source_ratio': {'aero': 0.25, 'anchor': 0.25, 'sobol': 0.50},
        'source_counts': {'aero': 64, 'anchor': 64, 'sobol': 128},
    },
    'quality_gate': {
        'definition': 'J_proposal <= J_AERO + numerical_tolerance',
        'numerical_tolerance': 1e-6,
        'fallback': 'singleton deterministic AERO',
    },
    'selection': {
        'R_max': 8,
        'preselect_num': 20,
        'diversity_descriptor': '[p(T/2), p(T), v(T)]',
        'diversity_alpha': 0.2,
        'target_temperature': 0.5,
        'uniform_mix': 0.2,
    },
}


def validate_accepted_v2_configuration(metadata):
    """Refuse scale-up if any accepted Phase 7.8 teacher setting drifted."""
    if metadata.get('version') != VERSION:
        raise ValueError('Phase 7.9 requires Target V2 metadata')
    for section, expected in EXPECTED_V2.items():
        if metadata.get(section) != expected:
            raise ValueError(f'Phase 7.8 Target V2 {section} configuration changed')
    expected_hash = metadata.get('SafetyCost', {}).get('safety_loss_sha256')
    if expected_hash != file_hash(ROOT / 'loss/safety_loss.py'):
        raise ValueError('Candidate-independent SafetyCost implementation changed')
    settings = cfg['flow_target']
    runtime = {
        'R_max': int(settings['target_num_max']),
        'preselect_num': int(settings['preselect_num']),
        'diversity_alpha': float(settings['diversity_alpha']),
        'target_temperature': float(settings['target_temperature']),
        'uniform_mix': float(settings['uniform_mix']),
    }
    expected_runtime = {key: EXPECTED_V2['selection'][key] for key in runtime}
    if runtime != expected_runtime or dict(settings['seed_ratio']) != EXPECTED_V2['proposal']['source_ratio']:
        raise ValueError('Runtime Target V2 configuration does not match accepted Phase 7.8 metadata')


def stratified_sample_entries(entries, target, seed):
    """Round-robin sample real env/scene strata with fixed RNG and no replacement."""
    if target < 1 or target > len(entries):
        raise ValueError('Stratified sample target must be in [1, dataset size]')
    buckets = defaultdict(list)
    for entry in entries:
        buckets[tuple(entry[:2])].append(tuple(entry))
    rng = np.random.RandomState(seed)
    keys = sorted(buckets)
    key_order = [keys[i] for i in rng.permutation(len(keys))]
    shuffled = {}
    for key in keys:
        order = rng.permutation(len(buckets[key]))
        shuffled[key] = [buckets[key][i] for i in order]
    offsets = {key: 0 for key in keys}
    selected = []
    while len(selected) < target:
        progress = False
        for key in key_order:
            if len(selected) == target:
                break
            offset = offsets[key]
            if offset < len(shuffled[key]):
                selected.append(shuffled[key][offset])
                offsets[key] += 1
                progress = True
        if not progress:
            raise RuntimeError('Insufficient samples during stratified allocation')
    return sorted(selected)


def make_manifest(dataset, split, target, seed):
    original_entries = list(dataset.index)
    selected = stratified_sample_entries(original_entries, target, seed)
    dataset.index = selected
    dataset._recompute_per_env_counts()
    samples = []
    for index, (environment, scene, local) in enumerate(selected):
        samples.append({
            'index': index,
            'sample_id': dataset.sample_id(index),
            'environment_id': environment,
            'environment_name': dataset.id_to_env.get(environment, str(environment)),
            'scene_id': scene,
            'local_split_index': local,
            'relative_image': dataset.sample_names[(environment, scene, local)],
        })
    strata = defaultdict(int)
    for row in samples:
        strata[f'env={row["environment_id"]}/scene={row["scene_id"]}'] += 1
    return {'split': split, 'seed': seed, 'requested': target,
            'available_split_observations': len(original_entries),
            'selected_observations': len(samples), 'strata_counts': dict(sorted(strata.items())),
            'samples': samples}


def metadata_for_scaleup(args, debug_metadata, manifests, protected_hashes):
    return {
        'version': VERSION,
        'validation_phase': '7.9-scaleup',
        'parameterization': debug_metadata['parameterization'],
        'normalized_range': [-1.0, 1.0],
        'proposal': debug_metadata['proposal'],
        'quality_gate': debug_metadata['quality_gate'],
        'selection': debug_metadata['selection'],
        'aero_checkpoint': str(args.aero_checkpoint.resolve()),
        'checkpoint_sha256': file_hash(args.aero_checkpoint),
        'cost_configuration': {'effective_weights': debug_metadata['cost_configuration']['effective_weights'],
                               'configuration': configuration_snapshot()},
        'SafetyCost': debug_metadata['SafetyCost'],
        'generation_seed': int(cfg['flow_target']['generation_seed']),
        'observation_seed': int(cfg['flow_target']['observation_seed']),
        'stratified_sample_seed': args.sample_seed,
        'split_sizes': {'train': args.train_samples, 'val': args.val_samples},
        'manifests': {split: [row['sample_id'] for row in manifest['samples']]
                      for split, manifest in manifests.items()},
        'protected_input_hashes': protected_hashes,
        'git_state': {'commit': subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT,
                                                       text=True).strip(),
                      'working_tree_dirty': bool(subprocess.check_output(
                          ['git', 'status', '--porcelain'], cwd=ROOT, text=True).strip())},
    }


def aggregate_records(records, rows, tolerance):
    summary = summarize_rows(rows, tolerance)
    qualified = np.concatenate([record['data']['quality_qualified_count'] for record in records])
    fallback = np.concatenate([record['data']['fallback_mask'] for record in records])
    summary.update(
        fallback_AERO_percentage=100.0 * float(fallback.mean()),
        percentage_with_at_least_2_quality_qualified_proposals=100.0 * float(np.mean(qualified >= 2)),
        mean_quality_qualified_proposals=float(qualified.mean()),
        median_quality_qualified_proposals=float(np.median(qualified)),
        quality_qualified_count_distribution=qualified_count_statistics(qualified),
        source_statistics=source_statistics([record['data'] for record in records]),
    )
    return summary


def comparison_with_debug(scaleup_splits, debug_audit):
    result = {}
    metrics = (
        'mean_expected_gain', 'median_expected_gain', 'mean_P_worse', 'mean_N_eff',
        'percentage_target_count_at_least_2', 'fallback_AERO_percentage',
        'mean_weighted_diversity_all_groups_m',
    )
    for split in ('train', 'val'):
        debug = debug_audit['teacher_audit'][split]['V2']
        scaleup = scaleup_splits[split]['overall']
        result[split] = {
            key: {
                'phase7_8_debug': float(debug[key]),
                'phase7_9_scaleup': float(scaleup[key]),
                'scaleup_minus_debug': float(scaleup[key] - debug[key]),
            }
            for key in metrics
        }
    return result


def acceptance_summary(splits, tolerance):
    per_split = {}
    all_logical = True
    all_environment_gain = True
    for split, audit in splits.items():
        overall = audit['overall']
        environments = audit['by_environment']
        logical = overall['max_P_gate_violation'] == 0.0
        environment_gain = {
            key: value['mean_expected_gain'] >= -tolerance
            for key, value in environments.items()
        }
        per_split[split] = {
            'P_worse_zero_diagnostic': overall['max_P_worse'] == 0.0,
            'all_groups_expected_cost_within_AERO_tolerance': (
                overall['percentage_J_expected_within_tolerance'] == 100.0),
            'P_gate_violation_zero': overall['max_P_gate_violation'] == 0.0,
            'all_environment_mean_gains_nonnegative_within_tolerance': all(environment_gain.values()),
            'environment_mean_gain_checks': environment_gain,
        }
        all_logical &= logical
        all_environment_gain &= all(environment_gain.values())
    return {
        'numerical_tolerance': tolerance,
        'hard_logical_conditions_passed': all_logical,
        'all_environment_mean_gains_nonnegative_within_tolerance': all_environment_gain,
        'per_split': per_split,
    }


def breakdown(records, rows, key, tolerance):
    values = sorted({record[key] for record in records})
    result = {}
    for value in values:
        selected_records = [record for record in records if record[key] == value]
        selected_ids = {record['sample_id'] for record in selected_records}
        selected_rows = [row for row in rows if row['sample_id'] in selected_ids]
        result[str(value)] = aggregate_records(selected_records, selected_rows, tolerance)
        result[str(value)]['observations'] = len(selected_records)
    return result


@torch.no_grad()
def generate_split(model, objective, dataset, manifest, output_dir, tolerance, batch_size):
    settings = dict(cfg['flow_target'])
    settings['seed_num'] = 256
    settings['seed_ratio'] = {'aero': 0.25, 'anchor': 0.25, 'sobol': 0.50}
    evaluator = AeroCandidateEvaluator(objective, 64)
    aero_evaluator = AeroCandidateEvaluator(objective, 1)
    model_device = next(model.parameters()).device
    objective_device = objective.device
    records, rows = [], []
    model_seconds = cost_seconds = write_seconds = 0.0
    split_dir = Path(output_dir) / manifest['split']
    split_dir.mkdir(parents=True, exist_ok=True)
    total_start = time.perf_counter()
    for batch_start in range(0, len(dataset), batch_size):
        indices = list(range(batch_start, min(batch_start + batch_size, len(dataset))))
        samples = [dataset.get_observation(i) for i in indices]
        depth = torch.stack([torch.as_tensor(sample[0]) for sample in samples]).to(model_device)
        state = torch.stack([torch.as_tensor(sample[3]) for sample in samples]).to(model_device)
        start = time.perf_counter()
        prepared = model.state_transform.prepare_input(model.state_transform.normalize_obs(state.clone()))
        prediction, _ = model.forward_baseline(depth, prepared)
        baselines = prediction.flatten(2).transpose(1, 2)
        model_seconds += time.perf_counter() - start
        for local, (dataset_index, sample) in enumerate(zip(indices, samples)):
            manifest_row = manifest['samples'][dataset_index]
            sample_id = manifest_row['sample_id']
            baseline = baselines[local].to(objective_device)
            proposal_seed = (int(sample_id[:8], 16) + settings['generation_seed']) % (2**31)
            params, sources = generate_seeds(baseline, model.state_transform.lattice_primitive,
                                             settings, proposal_seed)
            start = time.perf_counter()
            proposal_costs, descriptors, valid, _ = evaluator(params, sample)
            aero_costs, aero_descriptors, aero_valid, _ = aero_evaluator(baseline[:, None], sample)
            cost_seconds += time.perf_counter() - start
            if not aero_valid.all():
                raise ValueError(f'Invalid AERO reference: {sample_id}')
            selected = select_quality_targets(
                params, proposal_costs, descriptors, valid, sources, baseline, aero_costs[:, 0],
                aero_descriptors[:, 0], settings, tolerance)
            selected.update(
                sample_id=np.array(sample_id),
                observation_fingerprint=np.array(observation_fingerprint(sample)),
                environment_id=np.array(manifest_row['environment_id'], dtype=np.int64),
                scene_id=np.array(manifest_row['scene_id'], dtype=np.int64),
            )
            start = time.perf_counter()
            path = split_dir / f'{sample_id}.npz'
            with path.with_suffix('.npz.tmp').open('wb') as stream:
                np.savez_compressed(stream, **selected)
            path.with_suffix('.npz.tmp').replace(path)
            loaded = load_target_cache_v2(path, settings['target_num_max'], tolerance)
            write_seconds += time.perf_counter() - start
            record = {'sample_id': sample_id,
                      'environment_id': manifest_row['environment_id'],
                      'scene_id': manifest_row['scene_id'],
                      'environment_scene': (f'env={manifest_row["environment_id"]}/'
                                            f'scene={manifest_row["scene_id"]}'),
                      'data': loaded}
            records.append(record)
            group_rows = cache_group_rows(loaded, tolerance=tolerance)
            for row in group_rows:
                row.update(sample_id=sample_id, observation_index=dataset_index,
                           environment_id=record['environment_id'], scene_id=record['scene_id'],
                           environment_scene=record['environment_scene'])
            rows.extend(group_rows)
        completed = min(batch_start + batch_size, len(dataset))
        if completed % 25 == 0 or completed == len(dataset):
            print(f'[{manifest["split"]}] {completed}/{len(dataset)} observations', flush=True)
    total_seconds = time.perf_counter() - total_start
    observations = len(dataset)
    candidates = observations * 15 * 256
    performance = {
        'observations': observations, 'trajectory_proposals': candidates,
        'total_wall_time_seconds': total_seconds,
        'observations_per_second': observations / total_seconds,
        'trajectory_proposals_per_second_total': candidates / total_seconds,
        'model_forward_seconds': model_seconds,
        'trajectory_cost_evaluation_seconds': cost_seconds,
        'cache_write_and_validation_seconds': write_seconds,
        'trajectory_proposals_per_second_cost_only': candidates / cost_seconds,
        'cache_bytes': sum(path.stat().st_size for path in split_dir.glob('*.npz')),
    }
    return records, rows, performance


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--aero_checkpoint', type=Path,
                        default=ROOT / 'saved/YopoDROMoE_27/epoch150.pth')
    parser.add_argument('--debug_v2_dir', type=Path, default=ROOT / 'flow_targets_v2')
    parser.add_argument('--scaleup_dir', type=Path, default=ROOT / 'flow_targets_v2_scaleup')
    parser.add_argument('--output_dir', type=Path, default=ROOT / 'outputs/flow_phase7_9')
    parser.add_argument('--debug_audit', type=Path,
                        default=ROOT / 'outputs/flow_phase7_8/phase7_8_audit.json')
    parser.add_argument('--train_samples', type=int, default=1000)
    parser.add_argument('--val_samples', type=int, default=200)
    parser.add_argument('--sample_seed', type=int, default=79)
    parser.add_argument('--model_batch_size', type=int, default=32)
    args = parser.parse_args()
    if min(args.train_samples, args.val_samples, args.model_batch_size) < 1:
        parser.error('sample counts and model_batch_size must be positive')
    torch.set_num_threads(2)
    torch.manual_seed(args.sample_seed)
    with (args.debug_v2_dir / 'metadata.yaml').open() as stream:
        debug_metadata = YAML(typ='safe').load(stream)
    validate_accepted_v2_configuration(debug_metadata)
    if file_hash(args.aero_checkpoint) != debug_metadata['checkpoint_sha256']:
        raise ValueError('AERO checkpoint does not match Target V2')

    protected_before = {'V1': cache_hashes(ROOT / 'flow_targets'),
                        'V2_debug': cache_hashes(args.debug_v2_dir)}
    datasets, manifests = {}, {}
    for split, mode, count, seed_offset in (
            ('train', 'train', args.train_samples, 0), ('val', 'valid', args.val_samples, 1)):
        dataset = YOPODataset(mode, sample_seed=args.sample_seed, use_flow_matching=False,
                              deterministic_observations=True)
        manifests[split] = make_manifest(dataset, split, count, args.sample_seed + seed_offset)
        datasets[split] = dataset
    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_json(args.output_dir / 'sample_manifest.json', manifests)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = load_aero_checkpoint(args.aero_checkpoint, device, False).eval()
    map_keys = {(environment, scene) for dataset in datasets.values()
                for environment, scene, _ in dataset.index}
    objective = YOPOLoss(map_keys=map_keys).eval()
    tolerance = float(debug_metadata['quality_gate']['numerical_tolerance'])
    args.scaleup_dir.mkdir(parents=True, exist_ok=True)
    for split, manifest in manifests.items():
        split_dir = args.scaleup_dir / split
        expected = {f'{row["sample_id"]}.npz' for row in manifest['samples']}
        existing = {path.name for path in split_dir.glob('*.npz')} if split_dir.is_dir() else set()
        unexpected = existing - expected
        if unexpected:
            raise ValueError(f'Unexpected existing {split} scale-up cache files: {sorted(unexpected)[:3]}')
    metadata = metadata_for_scaleup(args, debug_metadata, manifests, protected_before)
    with (args.scaleup_dir / 'metadata.yaml').open('w') as stream:
        YAML().dump(json.loads(json.dumps(metadata)), stream)

    result = {'experiment': {'device': str(device), 'model_batch_size': args.model_batch_size,
                             'stratified_sample_seed': args.sample_seed,
                             'cache_dir': str(args.scaleup_dir.resolve())},
              'manifest_summary': {split: {key: value for key, value in manifest.items()
                                           if key != 'samples'}
                                   for split, manifest in manifests.items()},
              'splits': {}}
    for split in ('train', 'val'):
        records, rows, performance = generate_split(
            model, objective, datasets[split], manifests[split], args.scaleup_dir, tolerance,
            args.model_batch_size)
        result['splits'][split] = {
            'overall': aggregate_records(records, rows, tolerance),
            'by_environment': breakdown(records, rows, 'environment_id', tolerance),
            'by_environment_scene': breakdown(records, rows, 'environment_scene', tolerance),
            'performance': performance,
            'per_group': rows,
        }
        write_json(args.output_dir / f'{split}_audit.json', result['splits'][split])

    protected_after = {'V1': cache_hashes(ROOT / 'flow_targets'),
                       'V2_debug': cache_hashes(args.debug_v2_dir)}
    if protected_after != protected_before:
        raise AssertionError('V1 or V2 debug cache changed during scale-up validation')
    result['protected_caches_unchanged'] = True
    result['protected_cache_sha256'] = protected_before
    with args.debug_audit.open() as stream:
        debug_audit = json.load(stream)
    result['phase7_8_debug_comparison'] = comparison_with_debug(result['splits'], debug_audit)
    result['acceptance'] = acceptance_summary(result['splits'], tolerance)
    write_json(args.output_dir / 'phase7_9_audit.json', result)
    print(json.dumps({split: {'overall': value['overall'], 'performance': value['performance']}
                      for split, value in result['splits'].items()}, indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
