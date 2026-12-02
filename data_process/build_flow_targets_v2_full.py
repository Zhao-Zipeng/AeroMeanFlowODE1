"""Build, resume, validate, and audit the full Phase 7.10A Target V2 cache."""

import argparse
import hashlib
import json
import resource
import subprocess
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import torch
from ruamel.yaml import YAML

from config.config import cfg
from data_process.build_flow_targets import AeroCandidateEvaluator
from data_process.build_flow_targets_v2 import file_hash, qualified_count_statistics
from data_process.build_flow_targets_v2_scaleup import EXPECTED_V2, validate_accepted_v2_configuration
from eval.flow_phase7_7 import SOURCE_NAMES as PROPOSAL_SOURCE_NAMES, cache_hashes, gain_distribution
from loss.loss_function import YOPOLoss
from policy.flow_checkpoint import load_aero_checkpoint
from policy.flow_targets import configuration_snapshot, generate_seeds, observation_fingerprint
from policy.flow_targets_v2 import (SOURCE_NAMES, VERSION, is_quality_qualified,
                                    load_target_cache_v2, quality_threshold,
                                    select_quality_targets)
from policy.yopo_dataset import YOPODataset


SUM_KEYS = (
    'J_AERO', 'J_best', 'J_expected', 'expected_gain', 'P_strict_worse',
    'P_within_tolerance_worse', 'P_gate_violation', 'P_beyond_tolerance',
    'P_better', 'N_eff',
    'weight_entropy_nats', 'max_target_weight', 'weighted_diversity_m',
    'unweighted_diversity_m', 'target_count', 'best_target_gain',
)
AUDIT_POLICY = {
    'version': 'phase7.10A-R2-canonical-float32-gate-v1',
    'epsilon': 1e-6,
    'canonical_predicate': (
        'J_target <= J_AERO + tensor(epsilon, dtype=J_AERO.dtype)'),
    'P_strict_worse': 'sum weights where J_target > J_AERO',
    'P_within_tolerance_worse': (
        'sum weights where J_target > J_AERO and canonical predicate is true'),
    'P_gate_violation': 'sum weights where canonical predicate is false',
    'hard_acceptance': 'P_gate_violation=0 and all selected targets pass canonical predicate',
}
TARGET_V2_GENERATION_SEMANTICS = 'target-v2-canonical-float32-quality-gate-v1'
LEGACY_SELECTOR_SHA256 = '462048b85b839af5b16fd1322eda5444e6af64ff335e39eca8187ff6bce88a03'


class HardAcceptanceError(RuntimeError):
    def __init__(self, details):
        self.details = details
        super().__init__(json.dumps(details, allow_nan=False))


def atomic_write_json(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    temporary.replace(path)


def atomic_write_yaml(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + '.tmp')
    with temporary.open('w') as stream:
        YAML().dump(json.loads(json.dumps(value)), stream)
    temporary.replace(path)


def synchronize(device):
    if device.type == 'cuda':
        torch.cuda.synchronize(device)


def rss_mb():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0


def protected_cache_fingerprint(path):
    path = Path(path)
    hashes = cache_hashes(path)
    relative = sorted((str(Path(name).relative_to(path.resolve())), digest)
                      for name, digest in hashes.items())
    encoded = json.dumps(relative, separators=(',', ':')).encode()
    return {
        'directory': str(path.resolve()),
        'file_count': len(hashes),
        'combined_sha256': hashlib.sha256(encoded).hexdigest(),
    }


def protected_fingerprints(args):
    return {
        'V1': protected_cache_fingerprint(args.v1_dir),
        'V2_debug': protected_cache_fingerprint(args.debug_v2_dir),
        'V2_scaleup': protected_cache_fingerprint(args.scaleup_v2_dir),
    }


def target_v2_generation_semantics(metadata):
    semantics = metadata.get('target_v2_generation_semantics')
    if semantics is not None:
        if semantics != TARGET_V2_GENERATION_SEMANTICS:
            raise ValueError(f'Unknown Target V2 generation semantics: {semantics}')
        return semantics
    selector_hash = metadata['source_hashes']['target_v2_selector']
    if selector_hash != LEGACY_SELECTOR_SHA256:
        raise ValueError('Legacy Target V2 selector hash is not approved for semantic migration')
    return TARGET_V2_GENERATION_SEMANTICS


def legacy_generation_identity(metadata):
    source_hashes = metadata['source_hashes']
    return {
        'version': metadata['version'],
        'parameterization': metadata['parameterization'],
        'normalized_range': metadata['normalized_range'],
        'proposal': metadata['proposal'],
        'quality_gate': metadata['quality_gate'],
        'selection': metadata['selection'],
        'checkpoint_sha256': metadata['checkpoint_sha256'],
        'cost_configuration': metadata['cost_configuration'],
        'SafetyCost': metadata['SafetyCost'],
        'generation_seed': metadata['generation_seed'],
        'observation_seed': metadata['observation_seed'],
        'split_sizes': metadata['split_sizes'],
        'manifest_sha256': metadata['manifest_sha256'],
        'source_hashes': {
            key: source_hashes[key]
            for key in ('target_v2_selector', 'proposal_generation', 'target_configuration')
        },
    }


def generation_identity(metadata):
    identity = legacy_generation_identity(metadata)
    identity['target_v2_generation_semantics'] = target_v2_generation_semantics(metadata)
    del identity['source_hashes']['target_v2_selector']
    return identity


def identity_sha256(identity):
    encoded = json.dumps(identity, sort_keys=True, separators=(',', ':')).encode()
    return hashlib.sha256(encoded).hexdigest()


def build_full_manifest(datasets):
    manifest = {
        'version': 'phase7.10A-full-dataset-v1',
        'dataset_split_definition': 'existing YOPODataset train_test_split(random_state=0)',
        'splits': {},
    }
    for split, dataset in datasets.items():
        samples = []
        environment_counts = Counter()
        scene_counts = Counter()
        ids = set()
        for index, (environment, scene, local) in enumerate(dataset.index):
            sample_id = dataset.sample_id(index)
            if sample_id in ids:
                raise ValueError(f'Duplicate sample ID in {split} manifest: {sample_id}')
            ids.add(sample_id)
            environment_counts[environment] += 1
            scene_counts[(environment, scene)] += 1
            samples.append({
                'index': index,
                'sample_id': sample_id,
                'environment_id': environment,
                'environment_name': dataset.id_to_env.get(environment, str(environment)),
                'scene_id': scene,
                'local_split_index': local,
                'relative_image': dataset.sample_names[(environment, scene, local)],
            })
        manifest['splits'][split] = {
            'observations': len(samples),
            'environment_counts': {str(key): value
                                   for key, value in sorted(environment_counts.items())},
            'environment_scene_counts': {
                f'env={environment}/scene={scene}': value
                for (environment, scene), value in sorted(scene_counts.items())
            },
            'samples': samples,
        }
    train_ids = {row['sample_id'] for row in manifest['splits']['train']['samples']}
    val_ids = {row['sample_id'] for row in manifest['splits']['val']['samples']}
    overlap = train_ids & val_ids
    if overlap:
        raise ValueError(f'Train/val sample ID overlap: {next(iter(overlap))}')
    return manifest


def ensure_manifest(cache_dir, manifest, resume):
    path = Path(cache_dir) / 'manifest.json'
    if resume:
        if not path.is_file():
            raise FileNotFoundError('Cannot resume without flow_targets_v2_full/manifest.json')
        with path.open() as stream:
            existing = json.load(stream)
        if existing != manifest:
            raise ValueError('Existing full Target V2 manifest does not match the real dataset split')
    else:
        atomic_write_json(path, manifest)
    return file_hash(path)


def full_metadata(args, debug_metadata, manifest_sha256, protected):
    metadata = {
        'version': VERSION,
        'generation_phase': '7.10A-full-dataset',
        'parameterization': debug_metadata['parameterization'],
        'normalized_range': [-1.0, 1.0],
        'proposal': debug_metadata['proposal'],
        'quality_gate': debug_metadata['quality_gate'],
        'selection': debug_metadata['selection'],
        'aero_checkpoint': str(args.aero_checkpoint.resolve()),
        'checkpoint_sha256': file_hash(args.aero_checkpoint),
        'cost_configuration': {
            'effective_weights': debug_metadata['cost_configuration']['effective_weights'],
            'configuration': configuration_snapshot(),
        },
        'SafetyCost': debug_metadata['SafetyCost'],
        'generation_seed': int(cfg['flow_target']['generation_seed']),
        'observation_seed': int(cfg['flow_target']['observation_seed']),
        'target_v2_generation_semantics': TARGET_V2_GENERATION_SEMANTICS,
        'split_sizes': {'train': 360000, 'val': 40000},
        'manifest_file': 'manifest.json',
        'manifest_sha256': manifest_sha256,
        'source_hashes': {
            'target_v2_selector': file_hash(ROOT / 'policy/flow_targets_v2.py'),
            'proposal_generation': file_hash(ROOT / 'policy/flow_targets.py'),
            'target_configuration': file_hash(ROOT / 'config/traj_opt.yaml'),
        },
        'audit_policy': AUDIT_POLICY,
        'tooling_hashes': {'full_cache_builder': file_hash(Path(__file__))},
        'protected_input_caches': protected,
        'git_state_at_initialization': {
            'commit': subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT,
                                              text=True).strip(),
            'working_tree_dirty': bool(subprocess.check_output(
            ['git', 'status', '--porcelain'], cwd=ROOT, text=True).strip()),
        },
    }
    metadata['generation_fingerprint_sha256'] = identity_sha256(generation_identity(metadata))
    return metadata


def ensure_metadata(cache_dir, metadata, resume):
    path = Path(cache_dir) / 'metadata.yaml'
    if resume:
        if not path.is_file():
            raise FileNotFoundError('Cannot resume without flow_targets_v2_full/metadata.yaml')
        with path.open() as stream:
            existing = YAML(typ='safe').load(stream)
        old_identity = generation_identity(existing)
        new_identity = generation_identity(metadata)
        if old_identity != new_identity:
            raise ValueError('Existing full Target V2 generation fingerprint is incompatible')
        old_fingerprint = existing.get('generation_fingerprint_sha256',
                                       identity_sha256(old_identity))
        valid_old_fingerprints = {
            identity_sha256(old_identity),
            identity_sha256(legacy_generation_identity(existing)),
        }
        if old_fingerprint not in valid_old_fingerprints:
            raise ValueError('Existing full Target V2 generation fingerprint hash is invalid')
        metadata['git_state_at_initialization'] = existing['git_state_at_initialization']
    atomic_write_yaml(path, metadata)


def scalar(data, key):
    return np.asarray(data[key]).item()


def worse_probability_vectors(data, tolerance):
    mask = data['valid_mask']
    weights = data['target_weights'].astype(np.float64)
    costs_raw = data['target_total_cost']
    aero_raw = data['J_AERO'][:, None]
    threshold_raw = quality_threshold(aero_raw, tolerance)
    qualified = is_quality_qualified(costs_raw, aero_raw, tolerance)
    strict_mask = mask & (costs_raw > aero_raw)
    violation_mask = mask & ~qualified
    within_mask = strict_mask & qualified
    strict = np.sum(weights * strict_mask, axis=-1)
    within = np.sum(weights * within_mask, axis=-1)
    violation = np.sum(weights * violation_mask, axis=-1)
    partition_error = np.abs(strict - within - violation)
    if not np.allclose(strict, within + violation, atol=1e-12, rtol=0):
        raise AssertionError('P_strict_worse != P_within_tolerance_worse + P_gate_violation')
    costs64 = costs_raw.astype(np.float64)
    aero64 = aero_raw.astype(np.float64)
    threshold64 = threshold_raw.astype(np.float64)
    return {
        'P_strict_worse': strict,
        'P_within_tolerance_worse': within,
        'P_gate_violation': violation,
        'P_beyond_tolerance': violation,
        'probability_partition_error': partition_error,
        'canonical_qualified': qualified,
        'quality_threshold': threshold_raw,
        'delta_stored_64': np.where(mask, costs64 - aero64, np.nan),
        'gate_margin_64': np.where(mask, threshold64 - costs64, np.nan),
    }


def enforce_cache_identity_and_hard_conditions(data, manifest_row, fingerprint, tolerance):
    sample_id = manifest_row['sample_id']
    required_identity = ('sample_id', 'observation_fingerprint', 'environment_id', 'scene_id')
    missing = [key for key in required_identity if key not in data]
    if missing:
        raise ValueError(f'{sample_id}: missing cache identity fields {missing}')
    if str(scalar(data, 'sample_id')) != sample_id:
        raise ValueError(f'{sample_id}: cached sample ID mismatch')
    if fingerprint is not None and str(scalar(data, 'observation_fingerprint')) != fingerprint:
        raise ValueError(f'{sample_id}: cached observation fingerprint mismatch')
    if int(scalar(data, 'environment_id')) != manifest_row['environment_id']:
        raise ValueError(f'{sample_id}: cached environment ID mismatch')
    if int(scalar(data, 'scene_id')) != manifest_row['scene_id']:
        raise ValueError(f'{sample_id}: cached scene ID mismatch')
    weights = data['target_weights'].astype(np.float64)
    costs = data['target_total_cost']
    aero = data['J_AERO']
    worse = worse_probability_vectors(data, tolerance)
    violation_mask = data['valid_mask'] & ~worse['canonical_qualified']
    if np.any(violation_mask):
        primitive, slot = (int(value) for value in np.argwhere(violation_mask)[0])
        raise HardAcceptanceError({
            'reason': 'canonical_gate_violation', 'sample_id': sample_id,
            'environment_id': manifest_row['environment_id'],
            'scene_id': manifest_row['scene_id'], 'primitive_index': primitive,
            'target_slot': slot, 'J_AERO': float(aero[primitive]),
            'J_target': float(costs[primitive, slot]),
            'epsilon_float': float(np.asarray(tolerance, dtype=aero.dtype)),
            'quality_threshold': float(worse['quality_threshold'][primitive, 0]),
            'delta_stored_64': float(worse['delta_stored_64'][primitive, slot]),
            'gate_margin_64': float(worse['gate_margin_64'][primitive, slot]),
            'weight': float(weights[primitive, slot]),
            'P_gate_violation': float(worse['P_gate_violation'][primitive]),
        })
    fallback = data['fallback_mask']
    if np.any(costs[fallback, 0] != aero[fallback]):
        primitive = int(np.flatnonzero(fallback & (costs[:, 0] != aero))[0])
        raise HardAcceptanceError({
            'reason': 'fallback_cost_differs_from_AERO', 'sample_id': sample_id,
            'environment_id': manifest_row['environment_id'],
            'scene_id': manifest_row['scene_id'], 'primitive_index': primitive,
            'target_slot': 0, 'J_AERO': float(aero[primitive]),
            'J_target': float(costs[primitive, 0]),
            'delta': float(costs[primitive, 0] - aero[primitive]),
            'weight': float(weights[primitive, 0]),
        })


def load_and_validate_cache(path, manifest_row, fingerprint, tolerance):
    try:
        data = load_target_cache_v2(path, EXPECTED_V2['selection']['R_max'], tolerance)
        enforce_cache_identity_and_hard_conditions(data, manifest_row, fingerprint, tolerance)
        return data
    except HardAcceptanceError:
        raise
    except Exception as error:
        raise type(error)(f'Incompatible cache {path}: {error}') from error


def write_cache_atomic(path, selected):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + '.tmp')
    with temporary.open('wb') as stream:
        np.savez_compressed(stream, **selected)
    temporary.replace(path)


def print_generation_progress(split, processed, total, generated, elapsed, cache_bytes,
                              environment_counts):
    rate = generated / elapsed if elapsed else 0.0
    proposals_per_second = generated * 15 * 256 / elapsed if elapsed else 0.0
    print(
        f'[{split}] processed={processed}/{total} remaining={total - processed} '
        f'progress={100.0 * processed / total:.2f}% generated={generated} '
        f'obs/s={rate:.2f} proposals/s={proposals_per_second:.0f} '
        f'cache_bytes={cache_bytes} env={dict(sorted(environment_counts.items()))}',
        flush=True,
    )


@torch.no_grad()
def generate_split(model, objective, dataset, manifest_split, output_dir, args, tolerance):
    settings = dict(cfg['flow_target'])
    settings['seed_num'] = EXPECTED_V2['proposal']['M']
    settings['seed_ratio'] = dict(EXPECTED_V2['proposal']['source_ratio'])
    evaluator = AeroCandidateEvaluator(objective, 64)
    aero_evaluator = AeroCandidateEvaluator(objective, 1)
    model_device = next(model.parameters()).device
    objective_device = objective.device
    split = 'val' if dataset.mode == 'valid' else 'train'
    split_dir = Path(output_dir) / split
    split_dir.mkdir(parents=True, exist_ok=True)
    start_index = min(args.start_index, len(dataset))
    stop_index = len(dataset)
    if args.max_samples is not None:
        stop_index = min(stop_index, start_index + args.max_samples)
    indices = list(range(start_index, stop_index))
    generated = skipped = cache_bytes = 0
    environment_counts = Counter()
    model_seconds = cost_seconds = cache_seconds = 0.0
    started = time.perf_counter()
    last_report = started
    if model_device.type == 'cuda':
        torch.cuda.reset_peak_memory_stats(model_device)

    for batch_start in range(0, len(indices), args.model_batch_size):
        batch_indices = indices[batch_start:batch_start + args.model_batch_size]
        batch_samples = []
        cases = []
        for batch_position, dataset_index in enumerate(batch_indices):
            row = manifest_split['samples'][dataset_index]
            sample = dataset.get_observation(dataset_index)
            fingerprint = observation_fingerprint(sample)
            path = split_dir / f'{row["sample_id"]}.npz'
            batch_samples.append(sample)
            if path.exists():
                if not args.resume:
                    raise FileExistsError(f'Refusing to overwrite existing cache: {path}')
                load_and_validate_cache(path, row, fingerprint, tolerance)
                skipped += 1
                cache_bytes += path.stat().st_size
            else:
                cases.append((batch_position, dataset_index, row, sample, fingerprint, path))
            environment_counts[row['environment_id']] += 1

        if cases:
            depth = torch.stack([torch.as_tensor(sample[0])
                                 for sample in batch_samples]).to(model_device)
            state = torch.stack([torch.as_tensor(sample[3])
                                 for sample in batch_samples]).to(model_device)
            synchronize(model_device)
            start = time.perf_counter()
            prepared = model.state_transform.prepare_input(
                model.state_transform.normalize_obs(state.clone()))
            prediction, _ = model.forward_baseline(depth, prepared)
            synchronize(model_device)
            model_seconds += time.perf_counter() - start
            baselines = prediction.flatten(2).transpose(1, 2)

            for batch_position, _, row, sample, fingerprint, path in cases:
                baseline = baselines[batch_position].to(objective_device)
                proposal_seed = ((int(row['sample_id'][:8], 16) + settings['generation_seed'])
                                 % (2**31))
                params, sources = generate_seeds(
                    baseline, model.state_transform.lattice_primitive, settings, proposal_seed)
                synchronize(objective_device)
                start = time.perf_counter()
                proposal_costs, descriptors, valid, _ = evaluator(params, sample)
                aero_costs, aero_descriptors, aero_valid, _ = aero_evaluator(
                    baseline[:, None], sample)
                synchronize(objective_device)
                cost_seconds += time.perf_counter() - start
                if not aero_valid.all():
                    raise ValueError(f'Invalid AERO reference: {row["sample_id"]}')
                selected = select_quality_targets(
                    params, proposal_costs, descriptors, valid, sources, baseline,
                    aero_costs[:, 0], aero_descriptors[:, 0], settings, tolerance)
                selected.update(
                    sample_id=np.array(row['sample_id']),
                    observation_fingerprint=np.array(fingerprint),
                    environment_id=np.array(row['environment_id'], dtype=np.int64),
                    scene_id=np.array(row['scene_id'], dtype=np.int64),
                )
                enforce_cache_identity_and_hard_conditions(selected, row, fingerprint, tolerance)
                start = time.perf_counter()
                write_cache_atomic(path, selected)
                loaded = load_and_validate_cache(path, row, fingerprint, tolerance)
                del loaded
                cache_seconds += time.perf_counter() - start
                generated += 1
                cache_bytes += path.stat().st_size

        processed = min(batch_start + len(batch_indices), len(indices))
        now = time.perf_counter()
        if (processed == len(indices) or processed % args.progress_interval < len(batch_indices)
                or now - last_report >= 30):
            print_generation_progress(split, processed, len(indices), generated, now - started,
                                      cache_bytes, environment_counts)
            last_report = now

    wall_seconds = time.perf_counter() - started
    return {
        'split': split,
        'requested_index_range': [start_index, stop_index],
        'processed_observations': len(indices),
        'generated_observations': generated,
        'validated_and_skipped_observations': skipped,
        'wall_time_seconds': wall_seconds,
        'generated_observations_per_second': generated / wall_seconds if wall_seconds else 0.0,
        'generated_proposals': generated * 15 * 256,
        'generated_proposals_per_second': (generated * 15 * 256 / wall_seconds
                                           if wall_seconds else 0.0),
        'cost_evaluation_seconds': cost_seconds,
        'cost_evaluation_proposals_per_second': (generated * 15 * 256 / cost_seconds
                                                  if cost_seconds else 0.0),
        'model_forward_seconds': model_seconds,
        'cache_write_and_validation_seconds': cache_seconds,
        'cache_bytes_processed': cache_bytes,
        'peak_CUDA_memory_bytes': (torch.cuda.max_memory_allocated(model_device)
                                   if model_device.type == 'cuda' else None),
        'CPU_peak_RSS_MB': rss_mb(),
    }


def cache_vectors(data):
    mask = data['valid_mask']
    weights_raw = data['target_weights']
    costs_raw = data['target_total_cost']
    aero_raw = data['J_AERO']
    expected_raw = np.sum(
        weights_raw * costs_raw, axis=-1, dtype=costs_raw.dtype)
    expected_gain_raw = aero_raw - expected_raw
    expected_qualified = is_quality_qualified(
        expected_raw, aero_raw, AUDIT_POLICY['epsilon'])
    weights = weights_raw.astype(np.float64)
    costs = costs_raw.astype(np.float64)
    aero = aero_raw.astype(np.float64)
    expected = expected_raw.astype(np.float64)
    selected_cost = np.where(mask, costs, np.inf)
    best = selected_cost.min(axis=-1)
    positions = data['target_descriptor'][..., 3:6].astype(np.float64)
    distance = np.linalg.norm(positions[:, :, None, :] - positions[:, None, :, :], axis=-1)
    pair_mask = mask[:, :, None] & mask[:, None, :]
    pair_mask &= ~np.eye(mask.shape[1], dtype=bool)[None]
    pair_count = pair_mask.sum(axis=(1, 2))
    weighted_diversity = np.sum(
        weights[:, :, None] * weights[:, None, :] * distance * pair_mask, axis=(1, 2))
    unweighted_sum = np.sum(distance * pair_mask, axis=(1, 2))
    unweighted_diversity = np.divide(
        unweighted_sum, pair_count, out=np.zeros(15, dtype=np.float64), where=pair_count > 0)
    counts = mask.sum(axis=-1)
    entropy = -np.sum(np.where(mask, weights * np.log(np.maximum(weights, 1e-300)), 0), axis=-1)
    worse = worse_probability_vectors(data, AUDIT_POLICY['epsilon'])
    return {
        'J_AERO': aero,
        'J_best': best,
        'J_expected': expected,
        'expected_gain': expected_gain_raw.astype(np.float64),
        'P_strict_worse': worse['P_strict_worse'],
        'P_within_tolerance_worse': worse['P_within_tolerance_worse'],
        'P_gate_violation': worse['P_gate_violation'],
        'P_beyond_tolerance': worse['P_beyond_tolerance'],
        'probability_partition_error': worse['probability_partition_error'],
        'expected_canonical_qualified': expected_qualified,
        'quality_threshold_stored_64': worse['quality_threshold'][:, 0].astype(np.float64),
        'selected_delta_stored_64': worse['delta_stored_64'][mask],
        'selected_gate_margin_64': worse['gate_margin_64'][mask],
        'max_target_minus_AERO': np.nanmax(worse['delta_stored_64'], axis=-1),
        'P_better': np.sum(weights * (mask & (costs < aero[:, None])), axis=-1),
        'N_eff': 1.0 / np.sum(weights * weights, axis=-1),
        'weight_entropy_nats': entropy,
        'max_target_weight': weights.max(axis=-1),
        'weighted_diversity_m': weighted_diversity,
        'unweighted_diversity_m': unweighted_diversity,
        'target_count': counts,
        'best_target_gain': aero - best,
    }


class ScopeAccumulator:
    def __init__(self):
        self.observations = 0
        self.groups = 0
        self.sums = {key: 0.0 for key in SUM_KEYS}
        self.max_p_strict_worse = 0.0
        self.max_p_within_tolerance_worse = 0.0
        self.max_p_gate_violation = 0.0
        self.max_target_minus_aero = -float('inf')
        self.max_probability_partition_error = 0.0
        self.threshold_sum = 0.0
        self.threshold_min = float('inf')
        self.threshold_max = -float('inf')
        self.selected_targets = 0
        self.delta_sum = 0.0
        self.delta_min = float('inf')
        self.delta_max = -float('inf')
        self.gate_margin_sum = 0.0
        self.gate_margin_min = float('inf')
        self.gate_margin_max = -float('inf')
        self.no_worse = 0
        self.within_tolerance = 0
        self.multimodal = 0
        self.multimodal_weighted_diversity = 0.0
        self.multimodal_unweighted_diversity = 0.0
        self.target_counts = np.zeros(9, dtype=np.int64)
        self.qualified_histogram = np.zeros(257, dtype=np.int64)
        self.fallback = 0
        self.selected_source_count = np.zeros(4, dtype=np.int64)
        self.selected_source_mass = np.zeros(4, dtype=np.float64)
        self.best_source_count = np.zeros(3, dtype=np.int64)

    def update(self, data, vectors, tolerance):
        self.observations += 1
        self.groups += 15
        for key in SUM_KEYS:
            self.sums[key] += float(np.sum(vectors[key]))
        self.max_p_strict_worse = max(
            self.max_p_strict_worse, float(vectors['P_strict_worse'].max()))
        self.max_p_within_tolerance_worse = max(
            self.max_p_within_tolerance_worse,
            float(vectors['P_within_tolerance_worse'].max()))
        self.max_p_gate_violation = max(
            self.max_p_gate_violation, float(vectors['P_gate_violation'].max()))
        self.max_target_minus_aero = max(
            self.max_target_minus_aero, float(vectors['max_target_minus_AERO'].max()))
        self.max_probability_partition_error = max(
            self.max_probability_partition_error,
            float(vectors['probability_partition_error'].max()))
        thresholds = vectors['quality_threshold_stored_64']
        self.threshold_sum += float(thresholds.sum())
        self.threshold_min = min(self.threshold_min, float(thresholds.min()))
        self.threshold_max = max(self.threshold_max, float(thresholds.max()))
        deltas = vectors['selected_delta_stored_64']
        margins = vectors['selected_gate_margin_64']
        self.selected_targets += int(deltas.size)
        self.delta_sum += float(deltas.sum())
        self.delta_min = min(self.delta_min, float(deltas.min()))
        self.delta_max = max(self.delta_max, float(deltas.max()))
        self.gate_margin_sum += float(margins.sum())
        self.gate_margin_min = min(self.gate_margin_min, float(margins.min()))
        self.gate_margin_max = max(self.gate_margin_max, float(margins.max()))
        gain = vectors['expected_gain']
        self.no_worse += int(np.sum(gain >= 0))
        self.within_tolerance += int(np.sum(vectors['expected_canonical_qualified']))
        counts = vectors['target_count'].astype(np.int64)
        self.target_counts += np.bincount(counts, minlength=9)[:9]
        multimodal = counts >= 2
        self.multimodal += int(multimodal.sum())
        self.multimodal_weighted_diversity += float(
            vectors['weighted_diversity_m'][multimodal].sum())
        self.multimodal_unweighted_diversity += float(
            vectors['unweighted_diversity_m'][multimodal].sum())
        qualified = data['quality_qualified_count'].astype(np.int64)
        self.qualified_histogram += np.bincount(qualified, minlength=257)[:257]
        self.fallback += int(data['fallback_mask'].sum())
        source = data['target_source']
        mask = data['valid_mask']
        weights = data['target_weights']
        for source_id in range(4):
            selected = (source == source_id) & mask
            self.selected_source_count[source_id] += int(selected.sum())
            self.selected_source_mass[source_id] += float(weights[selected].sum())
        self.best_source_count += np.bincount(
            data['best_proposal_source'].astype(np.int64), minlength=3)[:3]

    def summary(self, tolerance, gains=None, neffs=None, best_gains=None, qualified=None):
        groups = self.groups
        target_total = int(self.selected_source_count.sum())
        result = {
            'observations': self.observations,
            'groups': groups,
            'mean_J_AERO': self.sums['J_AERO'] / groups,
            'mean_J_best': self.sums['J_best'] / groups,
            'mean_J_expected': self.sums['J_expected'] / groups,
            'mean_expected_gain': self.sums['expected_gain'] / groups,
            'percentage_J_expected_no_worse_than_AERO': 100.0 * self.no_worse / groups,
            'percentage_J_expected_within_tolerance': 100.0 * self.within_tolerance / groups,
            'mean_P_strict_worse': self.sums['P_strict_worse'] / groups,
            'max_P_strict_worse': self.max_p_strict_worse,
            'mean_P_within_tolerance_worse': (
                self.sums['P_within_tolerance_worse'] / groups),
            'max_P_within_tolerance_worse': self.max_p_within_tolerance_worse,
            'mean_P_gate_violation': self.sums['P_gate_violation'] / groups,
            'max_P_gate_violation': self.max_p_gate_violation,
            'mean_P_beyond_tolerance': self.sums['P_gate_violation'] / groups,
            'max_P_beyond_tolerance': self.max_p_gate_violation,
            'max_target_minus_AERO': self.max_target_minus_aero,
            'max_probability_partition_error': self.max_probability_partition_error,
            'quality_threshold_stored_64_statistics': {
                'count': groups,
                'mean': self.threshold_sum / groups,
                'min': self.threshold_min,
                'max': self.threshold_max,
            },
            'selected_target_delta_stored_64_statistics': {
                'count': self.selected_targets,
                'mean': self.delta_sum / self.selected_targets,
                'min': self.delta_min,
                'max': self.delta_max,
            },
            'selected_target_canonical_gate_margin_64_statistics': {
                'count': self.selected_targets,
                'mean': self.gate_margin_sum / self.selected_targets,
                'min': self.gate_margin_min,
                'max': self.gate_margin_max,
            },
            'mean_P_worse': self.sums['P_strict_worse'] / groups,
            'max_P_worse': self.max_p_strict_worse,
            'mean_P_better': self.sums['P_better'] / groups,
            'mean_N_eff': self.sums['N_eff'] / groups,
            'mean_weight_entropy_nats': self.sums['weight_entropy_nats'] / groups,
            'mean_max_target_weight': self.sums['max_target_weight'] / groups,
            'mean_weighted_diversity_all_groups_m': (
                self.sums['weighted_diversity_m'] / groups),
            'mean_unweighted_diversity_all_groups_m': (
                self.sums['unweighted_diversity_m'] / groups),
            'mean_weighted_diversity_multimodal_groups_m': (
                self.multimodal_weighted_diversity / self.multimodal
                if self.multimodal else 0.0),
            'mean_unweighted_diversity_multimodal_groups_m': (
                self.multimodal_unweighted_diversity / self.multimodal
                if self.multimodal else 0.0),
            'mean_target_count': self.sums['target_count'] / groups,
            'percentage_target_count_at_least_2': 100.0 * self.multimodal / groups,
            'target_count_distribution': {
                'R=1': int(self.target_counts[1]),
                'R=2': int(self.target_counts[2]),
                'R=3-4': int(self.target_counts[3:5].sum()),
                'R=5-8': int(self.target_counts[5:9].sum()),
            },
            'fallback_AERO_percentage': 100.0 * self.fallback / groups,
            'percentage_with_at_least_2_quality_qualified_proposals': (
                100.0 * self.qualified_histogram[2:].sum() / groups),
            'mean_quality_qualified_proposals': (
                float(np.dot(np.arange(257), self.qualified_histogram)) / groups),
            'mean_best_target_gain': self.sums['best_target_gain'] / groups,
            'source_statistics': {
                'selected_target_count': {
                    name: int(self.selected_source_count[index])
                    for index, name in enumerate(SOURCE_NAMES)
                },
                'selected_target_count_ratio': {
                    name: float(self.selected_source_count[index] / target_total)
                    for index, name in enumerate(SOURCE_NAMES)
                },
                'weighted_probability_mass_ratio': {
                    name: float(self.selected_source_mass[index] / groups)
                    for index, name in enumerate(SOURCE_NAMES)
                },
                'best_proposal_source_count': {
                    name: int(self.best_source_count[index])
                    for index, name in enumerate(PROPOSAL_SOURCE_NAMES)
                },
                'best_proposal_source_ratio': {
                    name: float(self.best_source_count[index] / groups)
                    for index, name in enumerate(PROPOSAL_SOURCE_NAMES)
                },
            },
        }
        cumulative = np.cumsum(self.target_counts)
        median_index = int(np.searchsorted(cumulative, (groups + 1) / 2))
        result['median_target_count'] = float(median_index)
        if gains is not None:
            result['median_expected_gain'] = float(np.median(gains))
            result['median_N_eff'] = float(np.median(neffs))
            result['median_best_target_gain'] = float(np.median(best_gains))
            result['expected_gain_distribution'] = gain_distribution(gains)
            result['quality_qualified_count_distribution'] = qualified_count_statistics(qualified)
        return result


class FullAuditAccumulator:
    def __init__(self, observations):
        groups = observations * 15
        self.expected_groups = groups
        self.cursor = 0
        self.gains = np.empty(groups, dtype=np.float32)
        self.neffs = np.empty(groups, dtype=np.float32)
        self.best_gains = np.empty(groups, dtype=np.float32)
        self.qualified = np.empty(groups, dtype=np.uint16)
        self.overall = ScopeAccumulator()
        self.environments = defaultdict(ScopeAccumulator)
        self.scenes = defaultdict(ScopeAccumulator)

    def update(self, data, manifest_row, tolerance):
        vectors = cache_vectors(data)
        end = self.cursor + 15
        self.gains[self.cursor:end] = vectors['expected_gain']
        self.neffs[self.cursor:end] = vectors['N_eff']
        self.best_gains[self.cursor:end] = vectors['best_target_gain']
        self.qualified[self.cursor:end] = data['quality_qualified_count']
        self.cursor = end
        environment = manifest_row['environment_id']
        scene = f'env={environment}/scene={manifest_row["scene_id"]}'
        self.overall.update(data, vectors, tolerance)
        self.environments[environment].update(data, vectors, tolerance)
        self.scenes[scene].update(data, vectors, tolerance)

    def finalize(self, tolerance):
        if self.cursor != self.expected_groups:
            raise ValueError(f'Audit group count mismatch: {self.cursor} != {self.expected_groups}')
        overall = self.overall.summary(
            tolerance, self.gains, self.neffs, self.best_gains, self.qualified)
        environments = {
            str(key): accumulator.summary(tolerance)
            for key, accumulator in sorted(self.environments.items())
        }
        scenes = {
            key: accumulator.summary(tolerance)
            for key, accumulator in sorted(self.scenes.items())
        }
        concise = lambda key, value: {
            'environment_scene': key,
            'observations': value['observations'],
            'mean_expected_gain': value['mean_expected_gain'],
            'fallback_AERO_percentage': value['fallback_AERO_percentage'],
            'percentage_target_count_at_least_2': value['percentage_target_count_at_least_2'],
            'mean_N_eff': value['mean_N_eff'],
            'mean_weighted_diversity_all_groups_m': (
                value['mean_weighted_diversity_all_groups_m']),
        }
        return {
            'overall': overall,
            'by_environment': environments,
            'by_environment_scene': scenes,
            'scene_extremes': {
                'lowest_expected_gain': [concise(*item) for item in sorted(
                    scenes.items(), key=lambda item: item[1]['mean_expected_gain'])[:10]],
                'highest_fallback': [concise(*item) for item in sorted(
                    scenes.items(), key=lambda item: -item[1]['fallback_AERO_percentage'])[:10]],
                'lowest_R_at_least_2': [concise(*item) for item in sorted(
                    scenes.items(),
                    key=lambda item: item[1]['percentage_target_count_at_least_2'])[:10]],
            },
        }


def validate_file_inventory(split_dir, manifest_split):
    expected = {row['sample_id'] for row in manifest_split['samples']}
    actual = set()
    for path in Path(split_dir).iterdir():
        if path.name.endswith('.npz.tmp'):
            raise ValueError(f'Incomplete temporary cache remains: {path}')
        if path.suffix == '.npz':
            if path.stem not in expected:
                raise ValueError(f'Cache file is not in manifest: {path}')
            if path.stem in actual:
                raise ValueError(f'Duplicate cache filename: {path.stem}')
            actual.add(path.stem)
    missing = expected - actual
    if missing:
        raise FileNotFoundError(f'{len(missing)} manifest caches missing; example={next(iter(missing))}')
    return len(actual)


def full_validate_and_audit(cache_dir, manifest, tolerance, progress_interval):
    result = {}
    for split in ('train', 'val'):
        manifest_split = manifest['splits'][split]
        split_dir = Path(cache_dir) / split
        file_count = validate_file_inventory(split_dir, manifest_split)
        accumulator = FullAuditAccumulator(manifest_split['observations'])
        compressed_bytes = uncompressed_bytes = 0
        started = time.perf_counter()
        for index, row in enumerate(manifest_split['samples']):
            path = split_dir / f'{row["sample_id"]}.npz'
            data = load_and_validate_cache(path, row, None, tolerance)
            accumulator.update(data, row, tolerance)
            compressed_bytes += path.stat().st_size
            uncompressed_bytes += sum(value.nbytes for value in data.values())
            processed = index + 1
            if processed == file_count or processed % progress_interval == 0:
                elapsed = time.perf_counter() - started
                print(f'[audit {split}] {processed}/{file_count} '
                      f'({100.0 * processed / file_count:.2f}%) files/s={processed / elapsed:.1f}',
                      flush=True)
        audit = accumulator.finalize(tolerance)
        audit['storage'] = {
            'cache_file_count': file_count,
            'compressed_npz_bytes': compressed_bytes,
            'uncompressed_array_payload_bytes': uncompressed_bytes,
            'mean_compressed_bytes_per_sample': compressed_bytes / file_count,
        }
        audit['validation'] = {
            'manifest_entries_unique': True,
            'one_cache_per_manifest_entry': True,
            'all_cache_schemas_and_values_valid': True,
            'all_cache_identities_valid': True,
            'wall_time_seconds': time.perf_counter() - started,
        }
        result[split] = audit
    return result


def phase79_comparison(full_splits, scaleup_audit):
    metrics = (
        'mean_expected_gain', 'median_expected_gain', 'mean_P_worse', 'mean_N_eff',
        'percentage_target_count_at_least_2', 'fallback_AERO_percentage',
        'mean_weighted_diversity_all_groups_m',
    )
    result = {}
    for split in ('train', 'val'):
        before = scaleup_audit['splits'][split]['overall']
        after = full_splits[split]['overall']
        result[split] = {
            key: {
                'phase7_9_scaleup': float(before[key]),
                'phase7_10A_full': float(after[key]),
                'full_minus_scaleup': float(after[key] - before[key]),
            }
            for key in metrics
        }
    return result


def hard_acceptance(splits, tolerance):
    checks = {}
    passed = True
    for split, audit in splits.items():
        overall = audit['overall']
        split_checks = {
            'P_gate_violation_zero': overall['max_P_gate_violation'] == 0.0,
            'all_selected_targets_canonical_qualified': (
                overall['max_P_gate_violation'] == 0.0),
            'probability_partition_identity_valid': (
                overall['max_probability_partition_error'] <= 1e-12),
        }
        checks[split] = split_checks
        passed &= all(split_checks.values())
    return {'numerical_tolerance': tolerance,
            'canonical_predicate': AUDIT_POLICY['canonical_predicate'],
            'all_hard_acceptance_passed': passed,
            'per_split': checks}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--aero_checkpoint', type=Path,
                        default=ROOT / 'saved/YopoDROMoE_27/epoch150.pth')
    parser.add_argument('--v1_dir', type=Path, default=ROOT / 'flow_targets')
    parser.add_argument('--debug_v2_dir', type=Path, default=ROOT / 'flow_targets_v2')
    parser.add_argument('--scaleup_v2_dir', type=Path, default=ROOT / 'flow_targets_v2_scaleup')
    parser.add_argument('--full_v2_dir', type=Path, default=ROOT / 'flow_targets_v2_full')
    parser.add_argument('--output_dir', type=Path, default=ROOT / 'outputs/flow_phase7_10A')
    parser.add_argument('--phase79_audit', type=Path,
                        default=ROOT / 'outputs/flow_phase7_9/phase7_9_audit.json')
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--split', choices=('train', 'val', 'all'), default='all')
    parser.add_argument('--start_index', type=int, default=0)
    parser.add_argument('--max_samples', type=int)
    parser.add_argument('--model_batch_size', type=int, default=32)
    parser.add_argument('--progress_interval', type=int, default=1000)
    args = parser.parse_args()
    if args.start_index < 0 or (args.max_samples is not None and args.max_samples < 1):
        parser.error('start_index must be nonnegative and max_samples must be positive')
    if min(args.model_batch_size, args.progress_interval) < 1:
        parser.error('batch size and progress interval must be positive')
    existed = args.full_v2_dir.exists()
    if existed and not args.resume:
        parser.error(f'{args.full_v2_dir} exists; use --resume after compatibility validation')
    if args.resume and not existed:
        parser.error(f'{args.full_v2_dir} does not exist; omit --resume for initial generation')

    torch.set_num_threads(2)
    torch.manual_seed(79)
    with (args.debug_v2_dir / 'metadata.yaml').open() as stream:
        debug_metadata = YAML(typ='safe').load(stream)
    validate_accepted_v2_configuration(debug_metadata)
    if file_hash(args.aero_checkpoint) != debug_metadata['checkpoint_sha256']:
        raise ValueError('AERO checkpoint does not match accepted Target V2')
    protected_before = protected_fingerprints(args)

    datasets = {
        'train': YOPODataset('train', use_flow_matching=False,
                             deterministic_observations=True),
        'val': YOPODataset('valid', use_flow_matching=False,
                           deterministic_observations=True),
    }
    if len(datasets['train']) != 360000 or len(datasets['val']) != 40000:
        raise ValueError('Real dataset split size changed from required 360000/40000')
    manifest = build_full_manifest(datasets)
    args.full_v2_dir.mkdir(parents=True, exist_ok=True)
    manifest_sha256 = ensure_manifest(args.full_v2_dir, manifest, args.resume)
    metadata = full_metadata(args, debug_metadata, manifest_sha256, protected_before)
    ensure_metadata(args.full_v2_dir, metadata, args.resume)

    selected_splits = ('train', 'val') if args.split == 'all' else (args.split,)
    map_keys = {(environment, scene) for split in selected_splits
                for environment, scene, _ in datasets[split].index}
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = load_aero_checkpoint(args.aero_checkpoint, device, False).eval()
    objective = YOPOLoss(map_keys=map_keys).eval()
    tolerance = float(EXPECTED_V2['quality_gate']['numerical_tolerance'])
    generation = {}
    try:
        for split in selected_splits:
            generation[split] = generate_split(
                model, objective, datasets[split], manifest['splits'][split], args.full_v2_dir,
                args, tolerance)
    except HardAcceptanceError as error:
        args.output_dir.mkdir(parents=True, exist_ok=True)
        atomic_write_json(args.output_dir / 'hard_failure_latest.json', {
            'phase': '7.10A-R2', 'status': 'hard_stop', 'epsilon': tolerance,
            'details': error.details, 'flow_training_performed': False,
        })
        raise
    atomic_write_json(args.full_v2_dir / 'generation_last_run.json', generation)

    complete_run = (args.split == 'all' and args.start_index == 0 and args.max_samples is None)
    if not complete_run:
        print('Partial generation requested; full validation/audit deferred until a complete --resume run.',
              flush=True)
        return

    splits = full_validate_and_audit(
        args.full_v2_dir, manifest, tolerance, max(args.progress_interval, 5000))
    protected_after = protected_fingerprints(args)
    if protected_after != protected_before:
        raise AssertionError('V1, debug V2, or scale-up V2 cache changed')
    with args.phase79_audit.open() as stream:
        scaleup_audit = json.load(stream)
    result = {
        'experiment': {
            'phase': '7.10A-R2',
            'device': str(device),
            'flow_training_performed': False,
            'cache_dir': str(args.full_v2_dir.resolve()),
            'manifest_sha256': manifest_sha256,
            'source_hashes': metadata['source_hashes'],
            'checkpoint_sha256': metadata['checkpoint_sha256'],
            'SafetyCost': metadata['SafetyCost'],
        },
        'generation': generation,
        'splits': splits,
        'phase7_9_comparison': phase79_comparison(splits, scaleup_audit),
        'hard_acceptance': hard_acceptance(splits, tolerance),
        'protected_caches_unchanged': True,
        'protected_cache_fingerprints': protected_before,
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    atomic_write_json(args.output_dir / 'phase7_10A_R2_audit.json', result)
    print(json.dumps({
        'hard_acceptance': result['hard_acceptance'],
        'overall': {split: audit['overall'] for split, audit in splits.items()},
        'storage': {split: audit['storage'] for split, audit in splits.items()},
    }, indent=2, allow_nan=False), flush=True)


if __name__ == '__main__':
    main()
