"""Phase 7.10C GPU-only pure-FM full training against frozen Target V2."""

import argparse
import hashlib
import json
import math
import os
import platform
import random
import time
from collections import deque
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from config.config import cfg
from policy.flow_checkpoint import load_aero_checkpoint
from policy.flow_trainer import batch_to_device, flow_matching_loss, freeze_for_flow_training
from policy.flow_v2_dataset import FullTargetV2Dataset, file_sha256
from train_flow_v2 import (atomic_json, cache_diagnostic_split, distribution_diagnostic,
                           fixed_fm_loss, flow_parameter_norm,
                           module_state, tensor_state_sha256)


PHASE = '7.10C-gpu-pure-fm-full'
ENVIRONMENT_NAMES = {'0': 'cave', '1': 'forest', '2': 'pillar', '3': 'wall'}


def require_cuda():
    if not torch.cuda.is_available() or torch.cuda.device_count() < 1:
        raise RuntimeError(
            'Phase 7.10C requires a real CUDA GPU; CPU fallback is forbidden. '
            'Check the NVIDIA driver and rerun after torch.cuda.is_available() is true.')


def cuda_hardware(device):
    index = device.index if device.index is not None else torch.cuda.current_device()
    properties = torch.cuda.get_device_properties(index)
    return {
        'platform': platform.platform(),
        'torch_version': torch.__version__,
        'cuda_runtime': torch.version.cuda,
        'device_index': index,
        'device_name': properties.name,
        'compute_capability': f'{properties.major}.{properties.minor}',
        'total_memory_bytes': properties.total_memory,
    }


def cache_inventory(cache_dir):
    """A commutative name/size/mtime guard without reading 400k cache payloads."""
    cache_dir = Path(cache_dir)
    result = {
        'metadata_sha256': file_sha256(cache_dir / 'metadata.yaml'),
        'manifest_sha256': file_sha256(cache_dir / 'manifest.json'),
        'splits': {},
    }
    for split in ('train', 'val'):
        count = total_size = aggregate = 0
        with os.scandir(cache_dir / split) as entries:
            for entry in entries:
                if not entry.is_file() or not entry.name.endswith('.npz'):
                    continue
                stat = entry.stat()
                encoded = f'{entry.name}:{stat.st_size}:{stat.st_mtime_ns}'.encode()
                aggregate ^= int.from_bytes(hashlib.sha256(encoded).digest(), 'big')
                count += 1
                total_size += stat.st_size
        result['splits'][split] = {
            'npz_count': count,
            'total_size_bytes': total_size,
            'name_size_mtime_xor_sha256': f'{aggregate:064x}',
        }
    return result


def read_phase7_10b_diagnostics(path):
    path = Path(path)
    manifest_path = path / 'diagnostic_manifest.json'
    noise_path = path / 'diagnostic_noise.pt'
    manifest = json.loads(manifest_path.read_text())
    required = {'train': 400, 'val': 200}
    if manifest.get('K_eval') != 8:
        raise ValueError('Phase 7.10B diagnostic manifest must use K_eval=8')
    for split, count in required.items():
        if manifest.get(split, {}).get('observations') != count:
            raise ValueError(f'Phase 7.10B {split} diagnostic count must be {count}')
        rows = manifest[split].get('samples', [])
        if len(rows) != count or len({row['sample_id'] for row in rows}) != count:
            raise ValueError(f'Invalid Phase 7.10B {split} diagnostic rows')
        strata = {(row['environment_id'], row['scene_id']) for row in rows}
        if len(strata) != 40:
            raise ValueError(f'Phase 7.10B {split} diagnostics must cover 40 strata')
    if file_sha256(noise_path) != manifest.get('diagnostic_noise_sha256'):
        raise ValueError('Phase 7.10B diagnostic noise hash mismatch')
    noises = torch.load(noise_path, map_location='cpu', weights_only=True)
    for split, count in required.items():
        if noises.get(split, torch.empty(0)).shape != (count, 15, 8, 9):
            raise ValueError(f'Invalid fixed {split} diagnostic noise shape')
    return manifest, noises, {
        'manifest_path': str(manifest_path.resolve()),
        'manifest_sha256': file_sha256(manifest_path),
        'noise_path': str(noise_path.resolve()),
        'noise_sha256': file_sha256(noise_path),
    }


def verify_diagnostic_rows(dataset, rows):
    indices = []
    identity_keys = ('index', 'sample_id', 'environment_id', 'environment_name',
                     'scene_id', 'local_split_index', 'relative_image')
    for row in rows:
        index = int(row['index'])
        actual = dataset.identity(index)
        if any(actual[key] != row[key] for key in identity_keys):
            raise ValueError(f"Diagnostic manifest no longer matches {dataset.split}/{row['sample_id']}")
        indices.append(index)
    return indices


def save_full_checkpoint(path, model, optimizer, identity, configuration, progress,
                         fm_generator):
    state = {
        'phase': PHASE,
        'flow_head': model.flow_head.state_dict(),
        'optimizer': optimizer.state_dict(),
        'identity': identity,
        'configuration': configuration,
        'progress': progress,
        'fm_generator_state': fm_generator.get_state(),
    }
    torch.save(state, path)
    return file_sha256(path)


def _optimizer_to(optimizer, device):
    for state in optimizer.state.values():
        for key, value in state.items():
            if torch.is_tensor(value):
                state[key] = value.to(device)


def load_full_checkpoint(path, model, optimizer=None, fm_generator=None,
                         expected_identity=None, expected_configuration=None):
    # state = torch.load(path, map_location='cpu', weights_only=True)
    with torch.serialization.safe_globals([
    torch.torch_version.TorchVersion]):
        state = torch.load(
            path,
            map_location="cpu",
            weights_only=True,
        )
    if state.get('phase') != PHASE:
        raise ValueError('Only a Phase 7.10C checkpoint can resume full training')
    if expected_identity is not None and state.get('identity') != expected_identity:
        raise ValueError('Phase 7.10C checkpoint identity mismatch')
    if expected_configuration is not None and state.get('configuration') != expected_configuration:
        raise ValueError('Phase 7.10C checkpoint configuration mismatch')
    model.flow_head.load_state_dict(state['flow_head'], strict=True)
    if optimizer is not None:
        optimizer.load_state_dict(state['optimizer'])
        _optimizer_to(optimizer, next(model.flow_head.parameters()).device)
    if fm_generator is not None:
        fm_generator.set_state(state['fm_generator_state'])
    return state


def progress_after_batch(epoch, offset, batch_size, dataset_size, update, samples_consumed):
    next_offset = offset + batch_size
    next_epoch = epoch
    if next_offset == dataset_size:
        next_epoch += 1
        next_offset = 0
    elif next_offset > dataset_size:
        raise RuntimeError('Full split must be divisible by the selected batch size')
    return {
        'update': int(update),
        'samples_consumed': int(samples_consumed),
        'next_epoch': int(next_epoch),
        'next_sample_offset': int(next_offset),
    }


def epoch_loader(dataset, epoch, sample_offset, batch_size, workers, seed):
    generator = torch.Generator().manual_seed(seed + epoch)
    permutation = torch.randperm(len(dataset), generator=generator)
    remaining = permutation[sample_offset:].tolist()
    return DataLoader(dataset, batch_size=batch_size, sampler=remaining, num_workers=workers,
                      pin_memory=True, persistent_workers=workers > 0, drop_last=True)


@torch.no_grad()
def full_validation_fm(model, dataset, device, batch_size, workers, seed):
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=workers,
                        pin_memory=True)
    generator = torch.Generator(device=device).manual_seed(seed)
    was_training = model.flow_head.training
    model.flow_head.eval()
    total = groups = 0
    for batch in loader:
        batch = batch_to_device(batch, device)
        condition = model.extract_condition(batch['depth'], batch['state'])
        loss, _ = flow_matching_loss(model.flow_head, condition, batch, generator)
        count = int(batch['flow_primitive_valid'].sum())
        total += loss.item() * count
        groups += count
    model.flow_head.train(was_training)
    return total / groups


def diagnostic_evaluation(model, cached, noises, device, args):
    was_training = model.flow_head.training
    model.flow_head.eval()
    result = {}
    for split in ('train', 'val'):
        result[split] = {
            'fm_loss': fixed_fm_loss(model, cached[split], device, args.validation_seed,
                                     args.diagnostic_batch_size),
            'K_eval': 8,
            **distribution_diagnostic(model, cached[split], noises[split], device,
                                      args.diagnostic_batch_size, args.num_steps),
        }
    model.flow_head.train(was_training)
    return result


def write_logs(output_dir, identity, configuration, training_records,
               validation_records, distribution_records, audit=None):
    atomic_json(output_dir / 'training_log.json', {
        'phase': PHASE,
        'identity': identity,
        'configuration': configuration,
        'audit': audit,
        'training_records': training_records,
        'validation_records': validation_records,
    })
    atomic_json(output_dir / 'distribution_metrics.json', {
        'phase': PHASE,
        'identity': identity,
        'configuration': configuration,
        'records': distribution_records,
    })


def load_existing_logs(output_dir):
    training = json.loads((output_dir / 'training_log.json').read_text())
    distribution = json.loads((output_dir / 'distribution_metrics.json').read_text())
    return (training.get('training_records', []), training.get('validation_records', []),
            distribution.get('records', []))


def train(args):
    require_cuda()
    if args.batch_size not in (32, 64):
        raise ValueError('Phase 7.10C permits only actual batch size 64 or 32')
    if args.epochs != 10 or args.learning_rate != 1e-3:
        raise ValueError('Phase 7.10C locks epochs=10 and learning_rate=1e-3')
    if args.resume and args.fresh:
        raise ValueError('--resume and --fresh are mutually exclusive')

    device = torch.device(args.device)
    if device.type != 'cuda':
        raise ValueError('Phase 7.10C forbids CPU execution')
    torch.cuda.set_device(device)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)

    output_dir = Path(args.output_dir)
    if args.resume:
        if not output_dir.is_dir():
            raise FileNotFoundError('Resume output directory does not exist')
    else:
        if output_dir.exists():
            raise FileExistsError(f'Fresh output directory already exists: {output_dir}')

    cache_before = cache_inventory(args.cache_dir)
    train_dataset = FullTargetV2Dataset('train', args.cache_dir, verify_manifest=True)
    val_dataset = FullTargetV2Dataset('val', args.cache_dir, verify_manifest=False)
    metadata = train_dataset.metadata
    checkpoint_sha = file_sha256(args.aero_checkpoint)
    if checkpoint_sha != metadata['checkpoint_sha256']:
        raise ValueError('Official AERO checkpoint differs from frozen Target V2')

    diagnostic_manifest, diagnostic_noises, diagnostic_source = read_phase7_10b_diagnostics(
        args.phase7_10b_output)
    diagnostic_indices = {
        'train': verify_diagnostic_rows(train_dataset, diagnostic_manifest['train']['samples']),
        'val': verify_diagnostic_rows(val_dataset, diagnostic_manifest['val']['samples']),
    }

    model = load_aero_checkpoint(args.aero_checkpoint, device, use_flow_matching=True)
    parameter_audit = freeze_for_flow_training(model)
    if any(not name.startswith('flow_head.') for name in parameter_audit['trainable_parameters']):
        raise RuntimeError('Only flow_head parameters may be trainable')
    initial_flow_sha = tensor_state_sha256(module_state(model, 'flow_head.', True))
    frozen_before = tensor_state_sha256(module_state(model, 'flow_head.', False))

    smoke_summary = json.loads((Path(args.phase7_10b_output) / 'run_summary.json').read_text())
    smoke_initial_sha = smoke_summary['identity']['fresh_initial_flow_sha256']
    if initial_flow_sha != smoke_initial_sha:
        raise RuntimeError('Seed 710 fresh Flow initialization no longer matches Phase 7.10B')
    identity = {
        'aero_checkpoint_sha256': checkpoint_sha,
        'target_v2_generation_fingerprint_sha256': metadata['generation_fingerprint_sha256'],
        'target_v2_manifest_sha256': metadata['manifest_sha256'],
        'phase7_10b_initial_flow_sha256': smoke_initial_sha,
        'fresh_initial_flow_sha256': initial_flow_sha,
        'fresh_random_seed': args.seed,
        'source_flow_checkpoint': None,
        'loaded_phase7_10b_cpu_smoke': False,
        'loaded_v1_flow_checkpoint': False,
        'diagnostic_source': diagnostic_source,
    }
    steps_per_epoch = len(train_dataset) // args.batch_size
    total_updates = steps_per_epoch * args.epochs
    configuration = {
        'device': str(device),
        'hardware': cuda_hardware(device),
        'epochs': args.epochs,
        'train_observations': len(train_dataset),
        'val_observations': len(val_dataset),
        'batch_size': args.batch_size,
        'gradient_accumulation': False,
        'steps_per_epoch': steps_per_epoch,
        'total_updates': total_updates,
        'optimizer': 'Adam',
        'learning_rate': args.learning_rate,
        'objective': 'pure L_FM; one weighted x1 per valid observation/primitive',
        'K_train_config': int(cfg['flow']['num_samples_train']),
        'K_eval': 8,
        'euler_steps': args.num_steps,
        'validation_interval': 1000,
        'diagnostic_interval': 2500,
        'checkpoint_interval': 5000,
        'losses_explicitly_disabled': ['L_plan', 'CandidateCostHead loss', 'DRO',
                                       'SafetyCost gradient', 'backbone fine-tuning'],
    }
    optimizer = torch.optim.Adam(model.flow_head.parameters(), lr=args.learning_rate)
    fm_generator = torch.Generator(device=device).manual_seed(args.training_noise_seed)

    cached = {
        'train': cache_diagnostic_split(model, train_dataset, diagnostic_indices['train'],
                                        args.diagnostic_batch_size, device),
        'val': cache_diagnostic_split(model, val_dataset, diagnostic_indices['val'],
                                      args.diagnostic_batch_size, device),
    }
    for split in ('train', 'val'):
        expected_ids = [row['sample_id'] for row in diagnostic_manifest[split]['samples']]
        if cached[split]['sample_id'] != expected_ids:
            raise RuntimeError(f'{split} diagnostic order differs from Phase 7.10B')
    model.eval()
    model.flow_head.train()
    if not args.resume:
        output_dir.mkdir(parents=True, exist_ok=False)

    training_records = []
    validation_records = []
    distribution_records = []
    best_val = float('inf')
    progress = {'update': 0, 'samples_consumed': 0,
                'next_epoch': 1, 'next_sample_offset': 0}
    if args.resume:
        state = load_full_checkpoint(args.resume, model, optimizer, fm_generator,
                                     identity, configuration)
        progress = state['progress']
        training_records, validation_records, distribution_records = load_existing_logs(output_dir)
        checkpoint_update = int(progress['update'])
        training_records = [row for row in training_records if row['update'] <= checkpoint_update]
        validation_records = [row for row in validation_records if row['update'] <= checkpoint_update]
        distribution_records = [row for row in distribution_records if row['update'] <= checkpoint_update]
        if validation_records:
            best_val = min(row['val_fm'] for row in validation_records)
    else:
        save_full_checkpoint(output_dir / 'flow_fresh_000000.pt', model, optimizer,
                             identity, configuration, progress, fm_generator)

    atomic_json(output_dir / 'parameters.json', parameter_audit | {
        'non_flow_state_sha256': frozen_before,
        'identity': identity,
        'configuration': configuration,
        'cache_inventory_before': cache_before,
    })
    rolling = deque((row['train_fm_loss'] for row in training_records[-1000:]), maxlen=1000)
    start_time = time.time()

    def validate(update, epoch):
        nonlocal best_val
        value = full_validation_fm(model, val_dataset, device, args.batch_size,
                                   args.num_workers, args.validation_seed)
        record = {
            'update': update,
            'epoch': epoch,
            'samples_consumed': progress['samples_consumed'],
            'val_fm': value,
            'best_val_fm_before_update': None if math.isinf(best_val) else best_val,
            'train_rolling_fm': sum(rolling) / len(rolling) if rolling else None,
            'elapsed_seconds': time.time() - start_time,
        }
        validation_records.append(record)
        if value < best_val:
            best_val = value
            record['is_best'] = True
            save_full_checkpoint(output_dir / 'flow_fresh_best.pt', model, optimizer,
                                 identity, configuration, progress, fm_generator)
        else:
            record['is_best'] = False

    def diagnose(update, epoch):
        values = diagnostic_evaluation(model, cached, diagnostic_noises, device, args)
        distribution_records.append({
            'update': update,
            'epoch': epoch,
            'samples_consumed': progress['samples_consumed'],
            'elapsed_seconds': time.time() - start_time,
            **values,
        })

    if not args.resume:
        validate(0, 0)
        diagnose(0, 0)
        write_logs(output_dir, identity, configuration, training_records,
                   validation_records, distribution_records)

    update = int(progress['update'])
    samples_consumed = int(progress['samples_consumed'])
    first_epoch = int(progress['next_epoch'])
    for epoch in range(first_epoch, args.epochs + 1):
        sample_offset = int(progress['next_sample_offset']) if epoch == first_epoch else 0
        loader = epoch_loader(train_dataset, epoch, sample_offset, args.batch_size,
                              args.num_workers, args.seed)
        offset = sample_offset
        for batch in loader:
            batch = batch_to_device(batch, device)
            optimizer.zero_grad(set_to_none=True)
            with torch.no_grad():
                condition = model.extract_condition(batch['depth'], batch['state'])
            try:
                loss, intermediates = flow_matching_loss(
                    model.flow_head, condition, batch, fm_generator)
                if loss is None:
                    raise RuntimeError('Full Target V2 produced an all-invalid batch')
                loss.backward()
                grad_norm = torch.nn.utils.clip_grad_norm_(
                    model.flow_head.parameters(), float('inf'), error_if_nonfinite=True,
                    foreach=True).item()
                optimizer.step()
            except torch.OutOfMemoryError as error:
                raise RuntimeError(
                    'CUDA OOM at the actual configured batch size. Restart this fresh run '
                    'with --batch-size 32; gradient accumulation is forbidden.') from error
            update += 1
            samples_consumed += len(batch['depth'])
            progress = progress_after_batch(
                epoch, offset, len(batch['depth']), len(train_dataset), update, samples_consumed)
            offset += len(batch['depth'])
            prediction = intermediates['v_pred'].detach()
            finite = bool(torch.isfinite(prediction).all() and math.isfinite(loss.item()))
            if not finite:
                raise FloatingPointError('NaN/Inf encountered during Phase 7.10C')
            rolling.append(loss.item())
            record_norms = update == 1 or update % 100 == 0 or update == total_updates
            training_records.append({
                'epoch': epoch,
                'update': update,
                'samples_consumed': samples_consumed,
                'train_fm_loss': loss.item(),
                'train_rolling_fm': sum(rolling) / len(rolling),
                'gradient_norm': grad_norm if record_norms else None,
                'flow_parameter_norm': flow_parameter_norm(model.flow_head) if record_norms else None,
                'learning_rate': float(optimizer.param_groups[0]['lr']),
                'finite': finite,
                'elapsed_seconds': time.time() - start_time,
            })

            final_update = update == total_updates
            if update % 1000 == 0 or final_update:
                validate(update, epoch)
            if update % 2500 == 0 or final_update:
                diagnose(update, epoch)
            if update % 5000 == 0:
                save_full_checkpoint(output_dir / f'flow_fresh_{update:06d}.pt', model,
                                     optimizer, identity, configuration, progress, fm_generator)
            if update % args.log_interval == 0 or final_update:
                write_logs(output_dir, identity, configuration, training_records,
                           validation_records, distribution_records)
                print(json.dumps({
                    'epoch': epoch,
                    'update': update,
                    'samples_consumed': samples_consumed,
                    'train_rolling_fm': sum(rolling) / len(rolling),
                    'best_val_fm': best_val,
                }, allow_nan=False), flush=True)

    if update != total_updates or samples_consumed != len(train_dataset) * args.epochs:
        raise RuntimeError('Full training budget was not consumed exactly')
    frozen_after = tensor_state_sha256(module_state(model, 'flow_head.', False))
    final_flow_sha = tensor_state_sha256(module_state(model, 'flow_head.', True))
    cache_after = cache_inventory(args.cache_dir)
    audit = {
        'actual_updates': update,
        'samples_consumed': samples_consumed,
        'nan_or_inf_updates': sum(not row['finite'] for row in training_records),
        'non_flow_before_sha256': frozen_before,
        'non_flow_after_sha256': frozen_after,
        'non_flow_state_unchanged': frozen_before == frozen_after,
        'initial_flow_sha256': initial_flow_sha,
        'final_flow_sha256': final_flow_sha,
        'flow_state_changed': initial_flow_sha != final_flow_sha,
        'cache_inventory_before': cache_before,
        'cache_inventory_after': cache_after,
        'full_target_v2_read_only': cache_before == cache_after,
    }
    if not all((audit['non_flow_state_unchanged'], audit['flow_state_changed'],
                audit['full_target_v2_read_only'])):
        raise RuntimeError(f'Final immutability audit failed: {audit}')
    final_path = output_dir / 'flow_fresh_final.pt'
    save_full_checkpoint(final_path, model, optimizer, identity, configuration,
                         progress, fm_generator)
    roundtrip_model = load_aero_checkpoint(args.aero_checkpoint, device, use_flow_matching=True)
    load_full_checkpoint(final_path, roundtrip_model, expected_identity=identity,
                         expected_configuration=configuration)
    audit['checkpoint_roundtrip_exact'] = tensor_state_sha256(
        module_state(roundtrip_model, 'flow_head.', True)) == final_flow_sha
    if not audit['checkpoint_roundtrip_exact']:
        raise RuntimeError('Final checkpoint round trip changed Flow parameters')
    write_logs(output_dir, identity, configuration, training_records,
               validation_records, distribution_records, audit)
    atomic_json(output_dir / 'run_summary.json', {
        'phase': PHASE,
        'identity': identity,
        'configuration': configuration,
        'parameter_audit': parameter_audit,
        'training_audit': audit,
        'best_val_fm': best_val,
        'final_val_fm': validation_records[-1]['val_fm'],
        'elapsed_seconds': time.time() - start_time,
    })
    from eval.flow_phase7_10c_report import write_phase7_10c_report
    write_phase7_10c_report(output_dir, Path('docs/Flow_Phase7_10C.md'))


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--aero-checkpoint', default='saved/YopoDROMoE_27/epoch150.pth')
    parser.add_argument('--cache-dir', default='flow_targets_v2_full')
    parser.add_argument('--phase7-10b-output', default='outputs/flow_phase7_10B')
    parser.add_argument('--output-dir', default='outputs/flow_phase7_10C')
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--batch-size', type=int, default=64, choices=(32, 64))
    parser.add_argument('--epochs', type=int, default=10)
    parser.add_argument('--learning-rate', type=float, default=1e-3)
    parser.add_argument('--num-workers', type=int, default=4)
    parser.add_argument('--diagnostic-batch-size', type=int, default=64)
    parser.add_argument('--num-steps', type=int, default=4)
    parser.add_argument('--seed', type=int, default=710)
    parser.add_argument('--training-noise-seed', type=int, default=713)
    parser.add_argument('--validation-seed', type=int, default=714)
    parser.add_argument('--log-interval', type=int, default=1000)
    parser.add_argument('--resume', default=None,
                        help='Resume only an identity-matched Phase 7.10C checkpoint.')
    parser.add_argument('--fresh', action='store_true',
                        help='Explicit fresh-run marker; this is the default behavior.')
    return parser.parse_args()


if __name__ == '__main__':
    train(parse_args())
