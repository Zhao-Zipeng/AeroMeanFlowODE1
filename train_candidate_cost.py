"""Phase 9 GPU-only CandidateCostHead training with frozen AERO and Phase 8 Flow."""

import argparse
import json
import math
import random
import time
from collections import deque
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader, Subset

from eval.candidate_cost_metrics import summarize_candidate_cost_predictions
from loss.loss_function import YOPOLoss
from policy.candidate_cost_training import (candidate_cost_objective,
                                            freeze_for_candidate_cost_training,
                                            frozen_candidate_supervision)
from policy.flow_checkpoint import load_aero_checkpoint
from policy.flow_planning import canonical_true_planning_cost
from policy.flow_trainer import batch_to_device
from policy.flow_v2_dataset import FullTargetV2Dataset, file_sha256
from train_flow_v2 import atomic_json, module_state, tensor_state_sha256
from train_flow_v2_full import (cache_inventory, cuda_hardware, epoch_loader,
                                progress_after_batch, read_phase7_10b_diagnostics,
                                verify_diagnostic_rows)
from train_flow_v2_plan import safe_torch_load


PHASE = '9-candidate-cost-learning'
SOURCE_PHASE = '8-weak-planning-refinement'
ENVIRONMENT_NAMES = {'0': 'cave', '1': 'forest', '2': 'pillar', '3': 'wall'}


def require_phase9_cuda():
    if not torch.cuda.is_available() or torch.cuda.device_count() < 1:
        raise RuntimeError(
            'Phase 9 formal CandidateCostHead training requires a real CUDA GPU; '
            'CPU fallback is forbidden. Run this entry in the RTX 5090 terminal.')


def load_phase8_best(checkpoint, run_summary, model):
    checkpoint = Path(checkpoint)
    summary = json.loads(Path(run_summary).read_text())
    state = safe_torch_load(checkpoint)
    if summary.get('phase') != SOURCE_PHASE or state.get('phase') != SOURCE_PHASE:
        raise ValueError('Phase 9 requires a formal Phase 8 checkpoint')
    if state.get('identity') != summary.get('identity'):
        raise ValueError('Phase 8 checkpoint identity differs from run_summary.json')
    if state.get('configuration') != summary.get('configuration'):
        raise ValueError('Phase 8 checkpoint configuration differs from run_summary.json')
    configuration = state['configuration']
    progress = state.get('progress', {})
    audit = summary.get('training_audit', {})
    if progress.get('update') != 15000:
        raise ValueError('Phase 9 must use the Phase 8 best checkpoint at update 15000')
    if (configuration.get('lambda_plan') != .01 or configuration.get('tau_plan') != .2
            or configuration.get('K_plan') != 4 or configuration.get('euler_steps') != 4):
        raise ValueError('Unexpected Phase 8 source configuration')
    if (not audit.get('non_flow_state_unchanged')
            or audit.get('non_flow_before_sha256') != audit.get('non_flow_after_sha256')
            or not audit.get('full_target_v2_read_only')):
        raise ValueError('Phase 8 source failed its frozen non-Flow/cache audit')
    if summary.get('best_checkpoint_selection') != \
            'fixed validation mean Best-of-K true planning cost':
        raise ValueError('Phase 8 source was not selected by true planning cost')
    periodic_path = checkpoint.parent / 'flow_plan_015000.pt'
    periodic = safe_torch_load(periodic_path)
    for key in ('phase', 'identity', 'configuration', 'progress'):
        if periodic.get(key) != state.get(key):
            raise ValueError(f'Phase 8 best checkpoint differs from update-15000 {key}')
    checkpoint_flow_sha = tensor_state_sha256(state['flow_head'])
    if tensor_state_sha256(periodic['flow_head']) != checkpoint_flow_sha:
        raise ValueError('Phase 8 best Flow state differs from flow_plan_015000.pt')
    model.flow_head.load_state_dict(state['flow_head'], strict=True)
    if tensor_state_sha256(model.flow_head.state_dict()) != checkpoint_flow_sha:
        raise RuntimeError('Phase 8 Flow SHA changed while loading the source state')
    flow_sha = tensor_state_sha256(module_state(model, 'flow_head.', True))
    return state, summary, flow_sha


def save_cost_checkpoint(path, model, optimizer, identity, configuration, progress,
                         candidate_generator):
    torch.save({
        'phase': PHASE,
        'candidate_cost_head': model.candidate_cost_head.state_dict(),
        'optimizer': optimizer.state_dict(),
        'identity': identity,
        'configuration': configuration,
        'progress': progress,
        'candidate_generator_state': candidate_generator.get_state(),
    }, path)
    return file_sha256(path)


def _optimizer_to(optimizer, device):
    for state in optimizer.state.values():
        for key, value in state.items():
            if torch.is_tensor(value):
                state[key] = value.to(device)


def load_cost_checkpoint(path, model, optimizer=None, candidate_generator=None,
                         expected_identity=None, expected_configuration=None):
    state = safe_torch_load(path)
    if state.get('phase') != PHASE:
        raise ValueError('Only a Phase 9 checkpoint can resume CandidateCostHead training')
    if expected_identity is not None and state.get('identity') != expected_identity:
        raise ValueError('Phase 9 checkpoint identity mismatch')
    if expected_configuration is not None and state.get('configuration') != expected_configuration:
        raise ValueError('Phase 9 checkpoint configuration mismatch')
    model.candidate_cost_head.load_state_dict(state['candidate_cost_head'], strict=True)
    if optimizer is not None:
        optimizer.load_state_dict(state['optimizer'])
        _optimizer_to(optimizer, next(model.candidate_cost_head.parameters()).device)
    if candidate_generator is not None:
        candidate_generator.set_state(state['candidate_generator_state'])
    return state


@torch.no_grad()
def cache_diagnostic_observations(model, dataset, indices, batch_size, device):
    loader = DataLoader(Subset(dataset, indices), batch_size=batch_size, shuffle=False,
                        num_workers=0)
    blocks = {key: [] for key in (
        'condition', 'aero_params', 'aero_scores', 'environment_id',
        'position', 'rotation', 'state', 'map_id')}
    sample_ids = []
    model.eval()
    for batch in loader:
        batch = batch_to_device(batch, device)
        condition = model.extract_condition(batch['depth'], batch['state'])
        baseline = model.yopo_head(condition)
        blocks['condition'].append(condition.cpu())
        blocks['aero_params'].append(
            torch.tanh(baseline[:, :9]).permute(0, 2, 3, 1).reshape(-1, 15, 1, 9).cpu())
        blocks['aero_scores'].append(
            F.softplus(baseline[:, 9]).reshape(-1, 15).cpu())
        blocks['environment_id'].append(batch['environment_id'].cpu())
        for key in ('position', 'rotation', 'state', 'map_id'):
            blocks[key].append(batch[key].cpu())
        sample_ids.extend(batch['sample_id'])
    return {key: torch.cat(values) for key, values in blocks.items()} | {
        'sample_id': sample_ids}


def _planning_batch(cached, start, end, device):
    return {key: cached[key][start:end].to(device)
            for key in ('position', 'rotation', 'state', 'map_id')}


def _cpu_costs(result):
    return {
        'total': result['total'].detach().cpu(),
        'components': {name: value.detach().cpu()
                       for name, value in result['components'].items()},
    }


@torch.no_grad()
def prepare_fixed_diagnostic(model, objective, cached, noise, device, batch_size,
                             num_steps=4):
    """Cache frozen K=8 Flow candidates and privileged labels once per split."""
    blocks = {
        'raw_candidates': [], 'candidates': [], 'valid_candidates': [],
        'true_total': [], 'aero_total': [],
        'true_components': {'safe': [], 'smooth': [], 'goal': []},
        'aero_components': {'safe': [], 'smooth': [], 'goal': []},
    }
    nonfinite_count = 0
    model.eval()
    for start in range(0, len(cached['condition']), batch_size):
        end = min(start + batch_size, len(cached['condition']))
        condition = cached['condition'][start:end].to(device)
        raw = model.flow_head.sample(
            condition, noise.shape[2], num_steps, noise[start:end].to(device))
        planning_batch = _planning_batch(cached, start, end, device)
        flow = canonical_true_planning_cost(model, objective, raw, planning_batch)
        aero = canonical_true_planning_cost(
            model, objective, cached['aero_params'][start:end].to(device), planning_batch)
        blocks['raw_candidates'].append(raw.cpu())
        blocks['candidates'].append(flow['projected_candidates'].cpu())
        blocks['valid_candidates'].append(flow['valid_candidates'].cpu())
        blocks['true_total'].append(flow['total'].cpu())
        blocks['aero_total'].append(aero['total'].cpu())
        for name in blocks['true_components']:
            blocks['true_components'][name].append(flow['components'][name].cpu())
            blocks['aero_components'][name].append(aero['components'][name].cpu())
        nonfinite_count += flow['nonfinite_count'] + aero['nonfinite_count']
    return {
        'condition': cached['condition'],
        'aero_scores': cached['aero_scores'],
        'environment_id': cached['environment_id'],
        'sample_id': cached['sample_id'],
        'raw_candidates': torch.cat(blocks['raw_candidates']),
        'candidates': torch.cat(blocks['candidates']),
        'valid_candidates': torch.cat(blocks['valid_candidates']),
        'true_costs': {
            'total': torch.cat(blocks['true_total']),
            'components': {name: torch.cat(values)
                           for name, values in blocks['true_components'].items()},
        },
        'aero_costs': {
            'total': torch.cat(blocks['aero_total']),
            'components': {name: torch.cat(values)
                           for name, values in blocks['aero_components'].items()},
        },
        'nan_inf_count': nonfinite_count,
    }


@torch.no_grad()
def evaluate_fixed_split(model, cached, device, batch_size):
    predictions = {'cost_components': [], 'feasible_logits': [], 'total_pred_cost': []}
    was_training = model.candidate_cost_head.training
    model.candidate_cost_head.eval()
    for start in range(0, len(cached['condition']), batch_size):
        end = min(start + batch_size, len(cached['condition']))
        condition = cached['condition'][start:end].to(device).flatten(2).transpose(1, 2)
        candidates = cached['candidates'][start:end].to(device)
        result = model.candidate_cost_head(condition, candidates)
        for key in predictions:
            predictions[key].append(result[key].cpu())
    model.candidate_cost_head.train(was_training)
    prediction = {key: torch.cat(values) for key, values in predictions.items()}
    result = summarize_candidate_cost_predictions(
        prediction, cached['true_costs'], cached['aero_costs'], cached['aero_scores'],
        cached['valid_candidates'], cached['environment_id'], cached['raw_candidates'])
    result['nan_inf_count'] += cached['nan_inf_count']
    return result


def fixed_diagnostics(model, cached_splits, device, batch_size):
    return {split: evaluate_fixed_split(model, cached, device, batch_size)
            for split, cached in cached_splits.items()}


def _environment_section(metrics, sections):
    return {
        'global': {key: metrics['global'][key] for key in sections},
        'by_environment': {
            environment: {key: value[key] for key in sections}
            for environment, value in metrics['by_environment'].items()
        },
        'nan_inf_count': metrics['nan_inf_count'],
    }


def write_logs(output_dir, identity, configuration, training_records,
               diagnostic_records, audit=None):
    atomic_json(output_dir / 'training_log.json', {
        'phase': PHASE, 'identity': identity, 'configuration': configuration,
        'audit': audit, 'training_records': training_records,
        'validation_records': diagnostic_records,
    })
    definitions = {
        'cost_metrics.json': ('regression',),
        'ranking_metrics.json': ('ranking',),
        'selection_metrics.json': ('selection', 'components', 'boundary'),
    }
    for filename, sections in definitions.items():
        records = []
        for record in diagnostic_records:
            common = {key: record[key] for key in
                      ('update', 'epoch', 'samples_consumed', 'elapsed_seconds')}
            records.append(common | {
                split: _environment_section(record[split], sections)
                for split in ('train', 'val')
            })
        atomic_json(output_dir / filename, {
            'phase': PHASE, 'identity': identity, 'configuration': configuration,
            'records': records,
        })


def _selection_key(metrics):
    global_metrics = metrics['val']['global']
    return (
        global_metrics['selection']['selection_regret']['mean'],
        global_metrics['selection']['selection_regret']['p90'],
        -global_metrics['selection']['fraction_selected_better_than_AERO'],
        global_metrics['components']['safe']['selected_true']['mean'],
    )


def _is_better_selection(candidate, best, tolerance=1e-6):
    if best is None:
        return True
    if candidate[0] < best[0] - tolerance:
        return True
    return abs(candidate[0] - best[0]) <= tolerance and candidate[1:] < best[1:]


def _parameter_norm(module):
    return math.sqrt(sum(parameter.detach().double().square().sum().item()
                         for parameter in module.parameters()))


def train(args):
    require_phase9_cuda()
    if (args.k_train != 4 or args.k_eval != 8 or args.num_steps != 4
            or args.lambda_rank != .1 or args.tau_rank != .2):
        raise ValueError('Phase 9 locks K_train=4, K_eval=8, steps=4, lambda_rank=.1, tau_rank=.2')
    if args.epochs != 5 or args.learning_rate != 1e-3:
        raise ValueError('Phase 9 first run locks epochs=5 and learning_rate=1e-3')
    if args.batch_size not in (32, 64):
        raise ValueError('Phase 9 permits only actual batch size 64 or 32')
    if min(args.diagnostic_interval, args.checkpoint_interval, args.log_interval) < 1:
        raise ValueError('Diagnostic, checkpoint, and log intervals must be positive')
    if args.resume and args.fresh:
        raise ValueError('--resume and --fresh are mutually exclusive')
    device = torch.device(args.device)
    if device.type != 'cuda':
        raise ValueError('Formal Phase 9 forbids CPU execution')
    torch.cuda.set_device(device)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)

    output_dir = Path(args.output_dir)
    if args.resume:
        if not output_dir.is_dir():
            raise FileNotFoundError('Phase 9 resume output directory does not exist')
    elif output_dir.exists():
        raise FileExistsError(f'Fresh Phase 9 output directory exists: {output_dir}')

    cache_before = cache_inventory(args.cache_dir)
    train_dataset = FullTargetV2Dataset('train', args.cache_dir, verify_manifest=True)
    val_dataset = FullTargetV2Dataset('val', args.cache_dir, verify_manifest=False)
    metadata = train_dataset.metadata
    if file_sha256(args.aero_checkpoint) != metadata['checkpoint_sha256']:
        raise ValueError('AERO checkpoint differs from frozen Target V2')

    model = load_aero_checkpoint(args.aero_checkpoint, device, use_flow_matching=True)
    source_state, source_summary, source_flow_sha = load_phase8_best(
        args.flow_checkpoint, args.phase8_summary, model)
    parameter_audit = freeze_for_candidate_cost_training(model)
    flow_before = tensor_state_sha256(module_state(model, 'flow_head.', True))
    non_cost_before = tensor_state_sha256(
        module_state(model, 'candidate_cost_head.', False))
    cost_before = tensor_state_sha256(module_state(model, 'candidate_cost_head.', True))
    if flow_before != source_flow_sha:
        raise RuntimeError('Loaded Flow SHA changed during Phase 9 initialization')

    diagnostic_manifest, diagnostic_noises, diagnostic_source = read_phase7_10b_diagnostics(
        args.phase7_10b_output)
    diagnostic_indices = {
        'train': verify_diagnostic_rows(train_dataset, diagnostic_manifest['train']['samples']),
        'val': verify_diagnostic_rows(val_dataset, diagnostic_manifest['val']['samples']),
    }
    map_keys = {(int(environment), int(scene))
                for environment, scene, _ in train_dataset.base.index}
    objective = YOPOLoss(map_keys=map_keys)
    observations = {
        'train': cache_diagnostic_observations(
            model, train_dataset, diagnostic_indices['train'], args.diagnostic_batch_size, device),
        'val': cache_diagnostic_observations(
            model, val_dataset, diagnostic_indices['val'], args.diagnostic_batch_size, device),
    }
    fixed = {
        split: prepare_fixed_diagnostic(
            model, objective, observations[split], diagnostic_noises[split], device,
            args.planning_diagnostic_batch_size, args.num_steps)
        for split in ('train', 'val')
    }
    for split in ('train', 'val'):
        expected = [row['sample_id'] for row in diagnostic_manifest[split]['samples']]
        if fixed[split]['sample_id'] != expected:
            raise RuntimeError(f'{split} diagnostics differ from Phase 7.10B order')

    steps_per_epoch = len(train_dataset) // args.batch_size
    total_updates = steps_per_epoch * args.epochs
    identity = {
        'aero_checkpoint_sha256': metadata['checkpoint_sha256'],
        'target_v2_generation_fingerprint_sha256': metadata['generation_fingerprint_sha256'],
        'target_v2_manifest_sha256': metadata['manifest_sha256'],
        'source_phase': SOURCE_PHASE,
        'source_flow_checkpoint': str(Path(args.flow_checkpoint).resolve()),
        'source_flow_checkpoint_sha256': file_sha256(args.flow_checkpoint),
        'source_flow_state_sha256': source_flow_sha,
        'source_phase8_identity': source_state['identity'],
        'source_phase8_configuration': source_state['configuration'],
        'source_phase8_progress': source_state['progress'],
        'source_phase8_non_flow_sha256': source_summary['training_audit']['non_flow_after_sha256'],
        'source_phase8_non_flow_sha_verified': True,
        'diagnostic_source': diagnostic_source,
        'cost_head_initialization_seed': args.seed,
        'fresh_cost_head': True,
    }
    configuration = {
        'device': str(device), 'epochs': args.epochs, 'batch_size': args.batch_size,
        'gradient_accumulation': False, 'steps_per_epoch': steps_per_epoch,
        'total_updates': total_updates, 'optimizer': 'Adam',
        'learning_rate': args.learning_rate, 'scheduler': None,
        'objective': 'SmoothL1(total true cost) + lambda_rank * global listwise cross-entropy',
        'lambda_rank': args.lambda_rank, 'tau_rank': args.tau_rank,
        'K_train': args.k_train, 'K_eval': args.k_eval,
        'ranking_scope_train': 15 * args.k_train,
        'ranking_scope_eval': 15 * args.k_eval,
        'euler_steps': args.num_steps,
        'diagnostic_interval': args.diagnostic_interval,
        'checkpoint_interval': args.checkpoint_interval,
        'flow_trained': False, 'AERO_trained': False, 'DRO': False,
        'checkpoint_selection': 'mean fixed-validation selection regret; tie-break P90, AERO win rate, safety',
    }
    optimizer = torch.optim.Adam(model.candidate_cost_head.parameters(), lr=args.learning_rate)
    candidate_generator = torch.Generator(device=device).manual_seed(args.candidate_seed)
    progress = {'update': 0, 'samples_consumed': 0,
                'next_epoch': 1, 'next_sample_offset': 0}
    training_records, diagnostic_records = [], []
    best_key = None
    if args.resume:
        state = load_cost_checkpoint(
            args.resume, model, optimizer, candidate_generator, identity, configuration)
        progress = state['progress']
        log = json.loads((output_dir / 'training_log.json').read_text())
        limit = int(progress['update'])
        training_records = [row for row in log['training_records'] if row['update'] <= limit]
        diagnostic_records = [row for row in log['validation_records'] if row['update'] <= limit]
        for row in diagnostic_records:
            key = _selection_key(row)
            if _is_better_selection(key, best_key):
                best_key = key
    else:
        output_dir.mkdir(parents=True, exist_ok=False)
        save_cost_checkpoint(output_dir / 'cost_head_000000.pt', model, optimizer,
                             identity, configuration, progress, candidate_generator)

    atomic_json(output_dir / 'parameters.json', parameter_audit | {
        'flow_state_sha256': flow_before,
        'non_cost_head_state_sha256': non_cost_before,
        'initial_cost_head_sha256': cost_before,
        'identity': identity, 'configuration': configuration,
        'cache_inventory_before': cache_before,
    })
    rolling_cost, rolling_rank = deque(maxlen=1000), deque(maxlen=1000)
    for row in training_records[-1000:]:
        rolling_cost.append(row['L_cost'])
        rolling_rank.append(row['L_rank'])
    start_time = time.time()

    def diagnose(update, epoch):
        nonlocal best_key
        metrics = fixed_diagnostics(
            model, fixed, device, args.diagnostic_batch_size)
        record = {
            'update': update, 'epoch': epoch,
            'samples_consumed': progress['samples_consumed'],
            'elapsed_seconds': time.time() - start_time,
            **metrics,
        }
        key = _selection_key(record)
        record['best_checkpoint_selection_key'] = list(key)
        record['is_best'] = _is_better_selection(key, best_key)
        diagnostic_records.append(record)
        if record['is_best']:
            best_key = key
            save_cost_checkpoint(output_dir / 'cost_head_best.pt', model, optimizer,
                                 identity, configuration, progress, candidate_generator)

    if progress['update'] == 0 and not diagnostic_records:
        diagnose(0, 0)
        write_logs(output_dir, identity, configuration, training_records, diagnostic_records)

    update = int(progress['update'])
    samples_consumed = int(progress['samples_consumed'])
    first_epoch = int(progress['next_epoch'])
    for epoch in range(first_epoch, args.epochs + 1):
        offset = int(progress['next_sample_offset']) if epoch == first_epoch else 0
        loader = epoch_loader(train_dataset, epoch, offset, args.batch_size,
                              args.num_workers, args.seed)
        for batch in loader:
            batch = batch_to_device(batch, device)
            optimizer.zero_grad(set_to_none=True)
            try:
                supervision = frozen_candidate_supervision(
                    model, objective, batch, args.k_train, args.num_steps,
                    generator=candidate_generator)
                loss, details = candidate_cost_objective(
                    model.candidate_cost_head, supervision,
                    args.lambda_rank, args.tau_rank)
                loss.backward()
                gradient_norm = torch.nn.utils.clip_grad_norm_(
                    model.candidate_cost_head.parameters(), float('inf'),
                    error_if_nonfinite=True, foreach=True).item()
                optimizer.step()
            except torch.OutOfMemoryError as error:
                raise RuntimeError(
                    'CUDA OOM: restart fresh with --batch-size 32; no accumulation') from error
            update += 1
            samples_consumed += len(batch['depth'])
            progress = progress_after_batch(
                epoch, offset, len(batch['depth']), len(train_dataset),
                update, samples_consumed)
            offset += len(batch['depth'])
            cost_value = details['L_cost'].item()
            rank_value = details['L_rank'].item()
            rolling_cost.append(cost_value)
            rolling_rank.append(rank_value)
            finite = all(math.isfinite(value) for value in (
                loss.item(), cost_value, rank_value, gradient_norm))
            if not finite or details['nan_inf_count']:
                raise FloatingPointError('NaN/Inf in Phase 9 training')
            record_norm = update == 1 or update % 100 == 0 or update == total_updates
            training_records.append({
                'epoch': epoch, 'update': update,
                'samples_consumed': samples_consumed,
                'L_total': loss.item(), 'L_cost': cost_value, 'L_rank': rank_value,
                'lambda_rank': args.lambda_rank, 'tau_rank': args.tau_rank,
                'valid_candidate_ratio': details['valid_candidate_ratio'],
                'valid_observation_ratio': details['valid_observation_ratio'],
                'ranking_scope': details['ranking']['ranking_scope'],
                'nan_inf_count': details['nan_inf_count'],
                'gradient_norm': gradient_norm if record_norm else None,
                'cost_head_parameter_norm': _parameter_norm(model.candidate_cost_head)
                if record_norm else None,
                'learning_rate': float(optimizer.param_groups[0]['lr']),
                'finite': finite, 'elapsed_seconds': time.time() - start_time,
            })
            final_update = update == total_updates
            if update % args.diagnostic_interval == 0 or final_update:
                diagnose(update, epoch)
            if update % args.checkpoint_interval == 0:
                save_cost_checkpoint(
                    output_dir / f'cost_head_{update:06d}.pt', model, optimizer,
                    identity, configuration, progress, candidate_generator)
            if update % args.log_interval == 0 or final_update:
                write_logs(output_dir, identity, configuration,
                           training_records, diagnostic_records)
                print(json.dumps({
                    'epoch': epoch, 'update': update,
                    'samples_consumed': samples_consumed,
                    'rolling_L_cost': sum(rolling_cost) / len(rolling_cost),
                    'rolling_L_rank': sum(rolling_rank) / len(rolling_rank),
                    'best_val_selection_regret': best_key[0],
                }, allow_nan=False), flush=True)

    flow_after = tensor_state_sha256(module_state(model, 'flow_head.', True))
    non_cost_after = tensor_state_sha256(
        module_state(model, 'candidate_cost_head.', False))
    cost_after = tensor_state_sha256(module_state(model, 'candidate_cost_head.', True))
    cache_after = cache_inventory(args.cache_dir)
    audit = {
        'actual_updates': update, 'samples_consumed': samples_consumed,
        'nan_inf_updates': sum(not row['finite'] for row in training_records),
        'flow_before_sha256': flow_before, 'flow_after_sha256': flow_after,
        'flow_state_unchanged': flow_before == flow_after,
        'non_cost_head_before_sha256': non_cost_before,
        'non_cost_head_after_sha256': non_cost_after,
        'non_cost_head_state_unchanged': non_cost_before == non_cost_after,
        'cost_head_before_sha256': cost_before,
        'cost_head_after_sha256': cost_after,
        'cost_head_state_changed': cost_before != cost_after,
        'cache_inventory_before': cache_before,
        'cache_inventory_after': cache_after,
        'full_target_v2_read_only': cache_before == cache_after,
    }
    expected_samples = len(train_dataset) * args.epochs
    if update != total_updates or samples_consumed != expected_samples:
        raise RuntimeError('Phase 9 did not consume the exact five-epoch budget')
    if not all((audit['flow_state_unchanged'],
                audit['non_cost_head_state_unchanged'],
                audit['cost_head_state_changed'],
                audit['full_target_v2_read_only'])):
        raise RuntimeError(f'Phase 9 immutability audit failed: {audit}')
    final_path = output_dir / 'cost_head_final.pt'
    save_cost_checkpoint(final_path, model, optimizer, identity, configuration,
                         progress, candidate_generator)
    roundtrip = load_aero_checkpoint(args.aero_checkpoint, device, use_flow_matching=True)
    roundtrip.flow_head.load_state_dict(source_state['flow_head'], strict=True)
    load_cost_checkpoint(final_path, roundtrip, expected_identity=identity,
                         expected_configuration=configuration)
    audit['checkpoint_roundtrip_exact'] = tensor_state_sha256(
        module_state(roundtrip, 'candidate_cost_head.', True)) == cost_after
    if not audit['checkpoint_roundtrip_exact']:
        raise RuntimeError('Phase 9 final checkpoint round trip failed')
    write_logs(output_dir, identity, configuration,
               training_records, diagnostic_records, audit)
    final_global = diagnostic_records[-1]['val']['global']
    atomic_json(output_dir / 'run_summary.json', {
        'phase': PHASE, 'identity': identity, 'configuration': configuration,
        'hardware': cuda_hardware(device),
        'parameter_audit': parameter_audit, 'training_audit': audit,
        'update0_val_selection_regret': diagnostic_records[0]['val']['global']
        ['selection']['selection_regret']['mean'],
        'best_val_selection_key': list(best_key),
        'final_val_selection_regret': final_global['selection']['selection_regret']['mean'],
        'final_val_selected_true_cost': final_global['selection']['J_selected_true']['mean'],
        'final_val_oracle_true_cost': final_global['selection']['J_oracle']['mean'],
        'best_checkpoint_selection': configuration['checkpoint_selection'],
        'elapsed_seconds': time.time() - start_time,
    })


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--aero-checkpoint', default='saved/YopoDROMoE_27/epoch150.pth')
    parser.add_argument('--flow-checkpoint',
                        default='outputs/flow_phase8_plan/flow_plan_best.pt')
    parser.add_argument('--phase8-summary',
                        default='outputs/flow_phase8_plan/run_summary.json')
    parser.add_argument('--phase7-10b-output', default='outputs/flow_phase7_10B')
    parser.add_argument('--cache-dir', default='flow_targets_v2_full')
    parser.add_argument('--output-dir', default='outputs/flow_phase9_cost')
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--batch-size', type=int, default=64, choices=(32, 64))
    parser.add_argument('--epochs', type=int, default=5)
    parser.add_argument('--learning-rate', type=float, default=1e-3)
    parser.add_argument('--lambda-rank', type=float, default=.1)
    parser.add_argument('--tau-rank', type=float, default=.2)
    parser.add_argument('--k-train', type=int, default=4)
    parser.add_argument('--k-eval', type=int, default=8)
    parser.add_argument('--num-steps', type=int, default=4)
    parser.add_argument('--num-workers', type=int, default=4)
    parser.add_argument('--diagnostic-batch-size', type=int, default=64)
    parser.add_argument('--planning-diagnostic-batch-size', type=int, default=16)
    parser.add_argument('--diagnostic-interval', type=int, default=1000)
    parser.add_argument('--checkpoint-interval', type=int, default=5000)
    parser.add_argument('--log-interval', type=int, default=1000)
    parser.add_argument('--seed', type=int, default=910)
    parser.add_argument('--candidate-seed', type=int, default=911)
    parser.add_argument('--resume', default=None)
    parser.add_argument('--fresh', action='store_true')
    return parser.parse_args()


if __name__ == '__main__':
    train(parse_args())
