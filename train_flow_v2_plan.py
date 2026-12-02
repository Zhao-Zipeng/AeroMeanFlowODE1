"""Phase 8 GPU-only weak true-planning refinement of the converged V2 Flow."""

import argparse
import json
import math
import random
import time
from collections import deque
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

from eval.flow_planning_metrics import summarize_true_planning
from loss.loss_function import YOPOLoss
from policy.flow_checkpoint import load_aero_checkpoint
from policy.flow_planning import (canonical_true_planning_cost, flow_plan_objective,
                                  sample_flow_candidates_differentiable)
from policy.flow_trainer import batch_to_device, freeze_for_flow_training
from policy.flow_v2_dataset import FullTargetV2Dataset, file_sha256
from train_flow_v2 import (atomic_json, distribution_diagnostic, fixed_fm_loss,
                           flow_parameter_norm, module_state, tensor_state_sha256)
from train_flow_v2_full import (cache_inventory, epoch_loader, full_validation_fm,
                                progress_after_batch, read_phase7_10b_diagnostics,
                                verify_diagnostic_rows)


PHASE = '8-weak-planning-refinement'
SOURCE_PHASE = '7.10C-gpu-pure-fm-full'


def mean_or_none(values):
    return sum(values) / len(values) if values else None


def require_phase8_cuda():
    if not torch.cuda.is_available() or torch.cuda.device_count() < 1:
        raise RuntimeError(
            'Phase 8 formal planning refinement requires a real CUDA GPU; CPU fallback '
            'is forbidden. Run this entry in the RTX 5090 terminal.')


def safe_torch_load(path):
    with torch.serialization.safe_globals([torch.torch_version.TorchVersion]):
        return torch.load(path, map_location='cpu', weights_only=True)


def load_phase7_10c_flow(checkpoint, run_summary, model):
    checkpoint = Path(checkpoint)
    summary = json.loads(Path(run_summary).read_text())
    state = safe_torch_load(checkpoint)
    if summary.get('phase') != SOURCE_PHASE or state.get('phase') != SOURCE_PHASE:
        raise ValueError('Phase 8 requires a formal Phase 7.10C checkpoint')
    if state.get('identity') != summary.get('identity'):
        raise ValueError('Phase 7.10C checkpoint identity differs from run_summary.json')
    if state.get('configuration') != summary.get('configuration'):
        raise ValueError('Phase 7.10C checkpoint configuration differs from run_summary.json')
    identity = state['identity']
    if (identity.get('loaded_phase7_10b_cpu_smoke') is not False
            or identity.get('loaded_v1_flow_checkpoint') is not False
            or identity.get('source_flow_checkpoint') is not None):
        raise ValueError('Phase 7.10C source was not a permitted fresh formal run')
    if state['configuration'].get('objective', '').split(';')[0] != 'pure L_FM':
        raise ValueError('Phase 7.10C source was not pure Flow Matching')
    model.flow_head.load_state_dict(state['flow_head'], strict=True)
    return state, summary


def save_plan_checkpoint(path, model, optimizer, identity, configuration, progress,
                         fm_generator, plan_generator):
    torch.save({
        'phase': PHASE,
        'flow_head': model.flow_head.state_dict(),
        'optimizer': optimizer.state_dict(),
        'identity': identity,
        'configuration': configuration,
        'progress': progress,
        'fm_generator_state': fm_generator.get_state(),
        'plan_generator_state': plan_generator.get_state(),
    }, path)
    return file_sha256(path)


def _optimizer_to(optimizer, device):
    for state in optimizer.state.values():
        for key, value in state.items():
            if torch.is_tensor(value):
                state[key] = value.to(device)


def load_plan_checkpoint(path, model, optimizer=None, fm_generator=None,
                         plan_generator=None, expected_identity=None,
                         expected_configuration=None):
    state = safe_torch_load(path)
    if state.get('phase') != PHASE:
        raise ValueError('Only a Phase 8 checkpoint can resume planning refinement')
    if expected_identity is not None and state.get('identity') != expected_identity:
        raise ValueError('Phase 8 checkpoint identity mismatch')
    if expected_configuration is not None and state.get('configuration') != expected_configuration:
        raise ValueError('Phase 8 checkpoint configuration mismatch')
    model.flow_head.load_state_dict(state['flow_head'], strict=True)
    if optimizer is not None:
        optimizer.load_state_dict(state['optimizer'])
        _optimizer_to(optimizer, next(model.flow_head.parameters()).device)
    if fm_generator is not None:
        fm_generator.set_state(state['fm_generator_state'])
    if plan_generator is not None:
        plan_generator.set_state(state['plan_generator_state'])
    return state


@torch.no_grad()
def cache_plan_diagnostic_split(model, dataset, indices, batch_size, device):
    loader = DataLoader(Subset(dataset, indices), batch_size=batch_size, shuffle=False,
                        num_workers=0)
    tensor_keys = ('target', 'weights', 'mask', 'primitive_valid', 'environment_id',
                   'position', 'rotation', 'state', 'map_id', 'aero_params')
    blocks = {key: [] for key in tensor_keys}
    blocks['condition'] = []
    sample_ids = []
    model.eval()
    for batch in loader:
        batch = batch_to_device(batch, device)
        condition = model.extract_condition(batch['depth'], batch['state'])
        aero_grid, _ = model.forward_baseline(batch['depth'], batch['state'])
        blocks['condition'].append(condition.cpu())
        blocks['target'].append(batch['flow_target_params'].cpu())
        blocks['weights'].append(batch['flow_target_weights'].cpu())
        blocks['mask'].append(batch['flow_target_valid_mask'].cpu())
        blocks['primitive_valid'].append(batch['flow_primitive_valid'].cpu())
        blocks['environment_id'].append(batch['environment_id'].cpu())
        for key in ('position', 'rotation', 'state', 'map_id'):
            blocks[key].append(batch[key].cpu())
        blocks['aero_params'].append(aero_grid.permute(0, 2, 3, 1).reshape(-1, 15, 1, 9).cpu())
        sample_ids.extend(batch['sample_id'])
    return {key: torch.cat(values) for key, values in blocks.items()} | {'sample_id': sample_ids}


def _planning_batch(cached, start, end, device):
    return {key: cached[key][start:end].to(device)
            for key in ('position', 'rotation', 'state', 'map_id')}


def _cpu_costs(result):
    return {
        'total': result['total'].cpu(),
        'components': {name: values.cpu() for name, values in result['components'].items()},
    }


@torch.no_grad()
def fixed_true_planning_metrics(model, objective, cached, noise, device, batch_size,
                                num_steps, k_plan):
    aero_blocks = {'total': [], 'components': {'safe': [], 'smooth': [], 'goal': []}}
    flow_blocks = {'total': [], 'components': {'safe': [], 'smooth': [], 'goal': []}}
    valid_candidates = 0
    total_candidates = 0
    nonfinite_count = 0
    for start in range(0, len(cached['condition']), batch_size):
        end = min(start + batch_size, len(cached['condition']))
        condition = cached['condition'][start:end].to(device)
        planning_batch = _planning_batch(cached, start, end, device)
        candidates = sample_flow_candidates_differentiable(
            model.flow_head, condition, k_plan, num_steps,
            noise[start:end, :, :k_plan].to(device))
        aero = canonical_true_planning_cost(
            model, objective, cached['aero_params'][start:end].to(device), planning_batch)
        flow = canonical_true_planning_cost(model, objective, candidates, planning_batch)
        valid_candidates += int(flow['valid_candidates'].sum())
        total_candidates += flow['valid_candidates'].numel()
        nonfinite_count += flow['nonfinite_count'] + aero['nonfinite_count']
        for destination, source in ((aero_blocks, _cpu_costs(aero)),
                                    (flow_blocks, _cpu_costs(flow))):
            destination['total'].append(source['total'])
            for name in destination['components']:
                destination['components'][name].append(source['components'][name])

    def concatenate(blocks):
        return {'total': torch.cat(blocks['total']),
                'components': {name: torch.cat(values)
                               for name, values in blocks['components'].items()}}
    metrics = summarize_true_planning(
        concatenate(aero_blocks), concatenate(flow_blocks), cached['primitive_valid'],
        cached['environment_id'])
    metrics['valid_candidate_ratio'] = valid_candidates / total_candidates
    metrics['valid_primitive_ratio'] = cached['primitive_valid'].float().mean().item()
    metrics['nan_inf_count'] = nonfinite_count
    return metrics


def fixed_phase8_diagnostics(model, objective, cached_splits, noises, device, args):
    was_training = model.flow_head.training
    model.flow_head.eval()
    distribution = {}
    planning = {}
    for split, cached in cached_splits.items():
        distribution[split] = {
            'fm_loss': fixed_fm_loss(model, cached, device, args.validation_seed,
                                     args.diagnostic_batch_size),
            'K_eval': 8,
            **distribution_diagnostic(model, cached, noises[split], device,
                                      args.diagnostic_batch_size, args.num_steps),
        }
        planning[split] = fixed_true_planning_metrics(
            model, objective, cached, noises[split], device,
            args.planning_diagnostic_batch_size, args.num_steps, args.k_plan)
    model.flow_head.train(was_training)
    return distribution, planning


def write_logs(output_dir, identity, configuration, training, validation,
               distribution, planning, audit=None):
    atomic_json(output_dir / 'training_log.json', {
        'phase': PHASE, 'identity': identity, 'configuration': configuration,
        'audit': audit, 'training_records': training, 'validation_records': validation})
    atomic_json(output_dir / 'distribution_metrics.json', {
        'phase': PHASE, 'identity': identity, 'configuration': configuration,
        'records': distribution})
    atomic_json(output_dir / 'planning_metrics.json', {
        'phase': PHASE, 'identity': identity, 'configuration': configuration,
        'records': planning})


def train(args):
    require_phase8_cuda()
    if args.k_plan != 4 or args.tau_plan != .2 or args.lambda_plan != .01:
        raise ValueError('First Phase 8 run locks K_plan=4, tau_plan=0.2, lambda_plan=0.01')
    if args.batch_size not in (32, 64) or args.epochs != 3:
        raise ValueError('Phase 8 permits batch 64/32 and locks the first run to 3 epochs')
    if args.learning_rate <= 0:
        raise ValueError('Learning rate must be positive')
    if args.resume and args.fresh:
        raise ValueError('--resume and --fresh are mutually exclusive')
    device = torch.device(args.device)
    if device.type != 'cuda':
        raise ValueError('Formal Phase 8 forbids CPU execution')
    torch.cuda.set_device(device)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)

    output_dir = Path(args.output_dir)
    if args.resume:
        if not output_dir.is_dir():
            raise FileNotFoundError('Phase 8 resume output directory does not exist')
    elif output_dir.exists():
        raise FileExistsError(f'Fresh Phase 8 output directory exists: {output_dir}')

    cache_before = cache_inventory(args.cache_dir)
    train_dataset = FullTargetV2Dataset('train', args.cache_dir, verify_manifest=True)
    val_dataset = FullTargetV2Dataset('val', args.cache_dir, verify_manifest=False)
    metadata = train_dataset.metadata
    if file_sha256(args.aero_checkpoint) != metadata['checkpoint_sha256']:
        raise ValueError('AERO checkpoint differs from frozen Target V2')
    model = load_aero_checkpoint(args.aero_checkpoint, device, use_flow_matching=True)
    source_state, source_summary = load_phase7_10c_flow(
        args.flow_checkpoint, args.phase7_10c_summary, model)
    source_flow_sha = tensor_state_sha256(module_state(model, 'flow_head.', True))
    parameter_audit = freeze_for_flow_training(model)
    frozen_before = tensor_state_sha256(module_state(model, 'flow_head.', False))

    diagnostic_manifest, diagnostic_noises, diagnostic_source = read_phase7_10b_diagnostics(
        args.phase7_10b_output)
    diagnostic_indices = {
        'train': verify_diagnostic_rows(train_dataset, diagnostic_manifest['train']['samples']),
        'val': verify_diagnostic_rows(val_dataset, diagnostic_manifest['val']['samples']),
    }
    map_keys = {(int(environment), int(scene))
                for environment, scene, _ in train_dataset.base.index}
    objective = YOPOLoss(map_keys=map_keys)
    cached = {
        'train': cache_plan_diagnostic_split(model, train_dataset, diagnostic_indices['train'],
                                             args.diagnostic_batch_size, device),
        'val': cache_plan_diagnostic_split(model, val_dataset, diagnostic_indices['val'],
                                           args.diagnostic_batch_size, device),
    }
    for split in ('train', 'val'):
        expected = [row['sample_id'] for row in diagnostic_manifest[split]['samples']]
        if cached[split]['sample_id'] != expected:
            raise RuntimeError(f'{split} diagnostics differ from Phase 7.10B order')
    model.eval()
    model.flow_head.train()

    identity = {
        'aero_checkpoint_sha256': metadata['checkpoint_sha256'],
        'target_v2_generation_fingerprint_sha256': metadata['generation_fingerprint_sha256'],
        'target_v2_manifest_sha256': metadata['manifest_sha256'],
        'source_phase': SOURCE_PHASE,
        'source_flow_checkpoint': str(Path(args.flow_checkpoint).resolve()),
        'source_flow_checkpoint_sha256': file_sha256(args.flow_checkpoint),
        'source_flow_state_sha256': source_flow_sha,
        'source_phase7_10c_identity': source_summary['identity'],
        'source_phase7_10c_progress': source_state['progress'],
        'fresh_initialized': False,
        'loaded_phase7_10b_cpu_smoke': False,
        'loaded_v1_flow_checkpoint': False,
        'diagnostic_source': diagnostic_source,
    }
    steps_per_epoch = len(train_dataset) // args.batch_size
    total_updates = steps_per_epoch * args.epochs
    configuration = {
        'device': str(device), 'epochs': args.epochs,
        'batch_size': args.batch_size, 'gradient_accumulation': False,
        'steps_per_epoch': steps_per_epoch, 'total_updates': total_updates,
        'optimizer': 'Adam', 'learning_rate': args.learning_rate, 'scheduler': None,
        'objective': 'L_FM + lambda_plan * detached per-primitive SoftMin true planning cost',
        'lambda_plan': args.lambda_plan, 'tau_plan': args.tau_plan,
        'K_plan': args.k_plan, 'K_eval': 8, 'euler_steps': args.num_steps,
        'validation_interval': 1000, 'diagnostic_interval': 2500,
        'checkpoint_interval': 5000,
        'candidate_cost_head_trained': False, 'DRO': False,
    }
    optimizer = torch.optim.Adam(model.flow_head.parameters(), lr=args.learning_rate)
    fm_generator = torch.Generator(device=device).manual_seed(args.fm_seed)
    plan_generator = torch.Generator(device=device).manual_seed(args.plan_seed)

    training_records, validation_records = [], []
    distribution_records, planning_records = [], []
    progress = {'update': 0, 'samples_consumed': 0,
                'next_epoch': 1, 'next_sample_offset': 0}
    best_planning_cost = float('inf')
    if args.resume:
        state = load_plan_checkpoint(args.resume, model, optimizer, fm_generator,
                                     plan_generator, identity, configuration)
        progress = state['progress']
        training_log = (json.loads((output_dir / 'training_log.json').read_text())
                        if (output_dir / 'training_log.json').is_file()
                        else {'training_records': [], 'validation_records': []})
        distribution_log = (json.loads((output_dir / 'distribution_metrics.json').read_text())
                            if (output_dir / 'distribution_metrics.json').is_file()
                            else {'records': []})
        planning_log = (json.loads((output_dir / 'planning_metrics.json').read_text())
                        if (output_dir / 'planning_metrics.json').is_file()
                        else {'records': []})
        limit = int(progress['update'])
        training_records = [row for row in training_log['training_records'] if row['update'] <= limit]
        validation_records = [row for row in training_log['validation_records'] if row['update'] <= limit]
        distribution_records = [row for row in distribution_log['records'] if row['update'] <= limit]
        planning_records = [row for row in planning_log['records'] if row['update'] <= limit]
        if planning_records:
            best_planning_cost = min(row['val']['global']['J_Flow_best']['mean']
                                     for row in planning_records)
    else:
        output_dir.mkdir(parents=True, exist_ok=False)
        save_plan_checkpoint(output_dir / 'flow_plan_000000.pt', model, optimizer, identity,
                             configuration, progress, fm_generator, plan_generator)

    atomic_json(output_dir / 'parameters.json', parameter_audit | {
        'non_flow_state_sha256': frozen_before, 'identity': identity,
        'configuration': configuration, 'cache_inventory_before': cache_before})
    rolling_fm, rolling_plan = deque(maxlen=1000), deque(maxlen=1000)
    for row in training_records[-1000:]:
        rolling_fm.append(row['L_FM'])
        rolling_plan.append(row['L_plan'])
    start_time = time.time()

    def validate(update, epoch):
        value = full_validation_fm(model, val_dataset, device, args.batch_size,
                                   args.num_workers, args.validation_seed)
        validation_records.append({
            'update': update, 'epoch': epoch,
            'samples_consumed': progress['samples_consumed'], 'val_fm': value,
            'train_rolling_fm': mean_or_none(rolling_fm),
            'train_rolling_plan': mean_or_none(rolling_plan),
            'elapsed_seconds': time.time()-start_time})

    def diagnose(update, epoch):
        nonlocal best_planning_cost
        distribution, planning = fixed_phase8_diagnostics(
            model, objective, cached, diagnostic_noises, device, args)
        common = {'update': update, 'epoch': epoch,
                  'samples_consumed': progress['samples_consumed'],
                  'elapsed_seconds': time.time()-start_time}
        distribution_records.append(common | distribution)
        planning_record = common | planning
        planning_records.append(planning_record)
        selection_cost = planning['val']['global']['J_Flow_best']['mean']
        planning_record['best_checkpoint_selection_metric'] = selection_cost
        if selection_cost < best_planning_cost:
            best_planning_cost = selection_cost
            planning_record['is_best'] = True
            save_plan_checkpoint(output_dir / 'flow_plan_best.pt', model, optimizer,
                                 identity, configuration, progress, fm_generator, plan_generator)
        else:
            planning_record['is_best'] = False

    # Also repairs a valid update-0 resume whose first diagnostic was interrupted.
    if progress['update'] == 0 and not planning_records:
        validate(0, 0)
        diagnose(0, 0)
        write_logs(output_dir, identity, configuration, training_records, validation_records,
                   distribution_records, planning_records)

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
            with torch.no_grad():
                condition = model.extract_condition(batch['depth'], batch['state'])
            target_batch = {
                'flow_target_params': batch['flow_target_params'],
                'flow_target_weights': batch['flow_target_weights'],
                'flow_target_valid_mask': batch['flow_target_valid_mask'],
                'flow_primitive_valid': batch['flow_primitive_valid'],
            }
            planning_batch = {key: batch[key] for key in ('position', 'rotation', 'state', 'map_id')}
            try:
                loss, details = flow_plan_objective(
                    model.flow_head, condition, target_batch, planning_batch, model, objective,
                    args.lambda_plan, args.tau_plan, args.k_plan, args.num_steps,
                    fm_generator, plan_generator)
                loss.backward()
                grad_norm = torch.nn.utils.clip_grad_norm_(
                    model.flow_head.parameters(), float('inf'), error_if_nonfinite=True,
                    foreach=True).item()
                optimizer.step()
            except torch.OutOfMemoryError as error:
                raise RuntimeError('CUDA OOM: restart fresh with --batch-size 32; no accumulation') from error
            update += 1
            samples_consumed += len(batch['depth'])
            progress = progress_after_batch(epoch, offset, len(batch['depth']),
                                            len(train_dataset), update, samples_consumed)
            offset += len(batch['depth'])
            fm_value = details['L_FM'].item()
            plan_value = details['L_plan'].item()
            rolling_fm.append(fm_value)
            rolling_plan.append(plan_value)
            finite = all(math.isfinite(value) for value in (loss.item(), fm_value, plan_value, grad_norm))
            if not finite or details['planning']['nonfinite_count']:
                raise FloatingPointError('NaN/Inf in Phase 8 training')
            record_norm = update == 1 or update % 100 == 0 or update == total_updates
            training_records.append({
                'epoch': epoch, 'update': update, 'samples_consumed': samples_consumed,
                'L_total': loss.item(), 'L_FM': fm_value, 'L_plan': plan_value,
                'lambda_plan': args.lambda_plan, 'tau_plan': args.tau_plan,
                'valid_primitive_ratio': details['planning']['valid_primitive_ratio'],
                'valid_candidate_ratio': details['planning']['valid_candidate_ratio'],
                'nan_inf_count': details['planning']['nonfinite_count'],
                'gradient_norm': grad_norm if record_norm else None,
                'flow_parameter_norm': flow_parameter_norm(model.flow_head) if record_norm else None,
                'learning_rate': float(optimizer.param_groups[0]['lr']), 'finite': finite,
                'elapsed_seconds': time.time()-start_time})
            final_update = update == total_updates
            if update % 1000 == 0 or final_update:
                validate(update, epoch)
            if update % 2500 == 0 or final_update:
                diagnose(update, epoch)
            if update % 5000 == 0:
                save_plan_checkpoint(output_dir / f'flow_plan_{update:06d}.pt', model,
                                     optimizer, identity, configuration, progress,
                                     fm_generator, plan_generator)
            if update % args.log_interval == 0 or final_update:
                write_logs(output_dir, identity, configuration, training_records,
                           validation_records, distribution_records, planning_records)
                print(json.dumps({
                    'epoch': epoch, 'update': update, 'samples_consumed': samples_consumed,
                    'rolling_L_FM': sum(rolling_fm)/len(rolling_fm),
                    'rolling_L_plan': sum(rolling_plan)/len(rolling_plan),
                    'best_val_best_of_K_cost': best_planning_cost}, allow_nan=False), flush=True)

    frozen_after = tensor_state_sha256(module_state(model, 'flow_head.', False))
    cache_after = cache_inventory(args.cache_dir)
    audit = {
        'actual_updates': update, 'samples_consumed': samples_consumed,
        'nan_inf_updates': sum(not row['finite'] for row in training_records),
        'non_flow_before_sha256': frozen_before, 'non_flow_after_sha256': frozen_after,
        'non_flow_state_unchanged': frozen_before == frozen_after,
        'source_flow_sha256': source_flow_sha,
        'final_flow_sha256': tensor_state_sha256(module_state(model, 'flow_head.', True)),
        'flow_state_changed': source_flow_sha != tensor_state_sha256(module_state(model, 'flow_head.', True)),
        'cache_inventory_before': cache_before, 'cache_inventory_after': cache_after,
        'full_target_v2_read_only': cache_before == cache_after,
    }
    if update != total_updates or samples_consumed != len(train_dataset)*args.epochs:
        raise RuntimeError('Phase 8 did not consume the exact three-epoch budget')
    if not all((audit['non_flow_state_unchanged'], audit['flow_state_changed'],
                audit['full_target_v2_read_only'])):
        raise RuntimeError(f'Phase 8 immutability audit failed: {audit}')
    final_path = output_dir / 'flow_plan_final.pt'
    save_plan_checkpoint(final_path, model, optimizer, identity, configuration, progress,
                         fm_generator, plan_generator)
    roundtrip_model = load_aero_checkpoint(args.aero_checkpoint, device, use_flow_matching=True)
    load_plan_checkpoint(final_path, roundtrip_model, expected_identity=identity,
                         expected_configuration=configuration)
    audit['checkpoint_roundtrip_exact'] = tensor_state_sha256(
        module_state(roundtrip_model, 'flow_head.', True)) == audit['final_flow_sha256']
    if not audit['checkpoint_roundtrip_exact']:
        raise RuntimeError('Phase 8 final checkpoint round trip failed')
    write_logs(output_dir, identity, configuration, training_records, validation_records,
               distribution_records, planning_records, audit)
    atomic_json(output_dir / 'run_summary.json', {
        'phase': PHASE, 'identity': identity, 'configuration': configuration,
        'parameter_audit': parameter_audit, 'training_audit': audit,
        'update0_val_best_of_K_cost': planning_records[0]['val']['global']['J_Flow_best']['mean'],
        'best_val_best_of_K_cost': best_planning_cost,
        'final_val_best_of_K_cost': planning_records[-1]['val']['global']['J_Flow_best']['mean'],
        'best_checkpoint_selection': 'fixed validation mean Best-of-K true planning cost',
        'elapsed_seconds': time.time()-start_time})


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--aero-checkpoint', default='saved/YopoDROMoE_27/epoch150.pth')
    parser.add_argument('--flow-checkpoint', default='outputs/flow_phase7_10C/flow_fresh_best.pt')
    parser.add_argument('--phase7-10c-summary', default='outputs/flow_phase7_10C/run_summary.json')
    parser.add_argument('--phase7-10b-output', default='outputs/flow_phase7_10B')
    parser.add_argument('--cache-dir', default='flow_targets_v2_full')
    parser.add_argument('--output-dir', default='outputs/flow_phase8_plan')
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--batch-size', type=int, default=64, choices=(32, 64))
    parser.add_argument('--epochs', type=int, default=3)
    parser.add_argument('--learning-rate', type=float, default=3e-4)
    parser.add_argument('--lambda-plan', type=float, default=.01)
    parser.add_argument('--tau-plan', type=float, default=.2)
    parser.add_argument('--k-plan', type=int, default=4)
    parser.add_argument('--num-steps', type=int, default=4)
    parser.add_argument('--num-workers', type=int, default=4)
    parser.add_argument('--diagnostic-batch-size', type=int, default=64)
    parser.add_argument('--planning-diagnostic-batch-size', type=int, default=16)
    parser.add_argument('--seed', type=int, default=810)
    parser.add_argument('--fm-seed', type=int, default=811)
    parser.add_argument('--plan-seed', type=int, default=812)
    parser.add_argument('--validation-seed', type=int, default=714)
    parser.add_argument('--log-interval', type=int, default=1000)
    parser.add_argument('--resume', default=None)
    parser.add_argument('--fresh', action='store_true')
    return parser.parse_args()


if __name__ == '__main__':
    train(parse_args())
