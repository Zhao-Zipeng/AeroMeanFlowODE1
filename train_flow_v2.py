"""Phase 7.10B: train a fresh Flow head against the frozen full Target V2 cache."""

import argparse
import hashlib
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

from config.config import cfg
from eval.flow_distribution_metrics import distribution_metrics
from policy.flow_checkpoint import load_aero_checkpoint
from policy.flow_trainer import batch_to_device, flow_matching_loss, freeze_for_flow_training
from policy.flow_v2_dataset import (FullTargetV2Dataset, file_sha256,
                                    stratified_indices)


PHASE = '7.10B-fresh-flow-v2'


def atomic_json(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    temporary.replace(path)


def tensor_state_sha256(state):
    digest = hashlib.sha256()
    for name, value in sorted(state.items()):
        digest.update(name.encode())
        array = value.detach().cpu().contiguous().numpy()
        digest.update(str(array.dtype).encode())
        digest.update(str(array.shape).encode())
        digest.update(array.tobytes())
    return digest.hexdigest()


def module_state(model, prefix, include):
    return {name: value for name, value in model.state_dict().items()
            if name.startswith(prefix) == include}


def flow_parameter_norm(head):
    return math.sqrt(sum(parameter.detach().double().square().sum().item()
                         for parameter in head.parameters()))


def gradient_norm(head):
    gradients = [parameter.grad for parameter in head.parameters()
                 if parameter.grad is not None]
    if not gradients or not all(torch.isfinite(value).all() for value in gradients):
        raise FloatingPointError('Missing or non-finite Flow gradients')
    return math.sqrt(sum(value.detach().double().square().sum().item()
                         for value in gradients))


def fixed_noise(sample_ids, seed, samples=8):
    values = []
    for sample_id in sample_ids:
        digest = hashlib.sha256(f'{seed}:{sample_id}'.encode()).hexdigest()
        generator = torch.Generator().manual_seed(int(digest[:16], 16) % (2**63 - 1))
        values.append(torch.randn(15, samples, 9, generator=generator))
    return torch.stack(values)


def save_checkpoint(path, model, optimizer, update, identity, config):
    state = {
        'phase': PHASE,
        'update': int(update),
        'flow_head': model.flow_head.state_dict(),
        'optimizer': optimizer.state_dict(),
        'identity': identity,
        'configuration': config,
    }
    torch.save(state, path)
    return file_sha256(path)


def load_fresh_checkpoint(path, model, optimizer=None, expected_identity=None):
    state = torch.load(path, map_location='cpu', weights_only=True)
    if state.get('phase') != PHASE:
        raise ValueError('Refusing a non-Phase-7.10B Flow checkpoint')
    if expected_identity is not None and state.get('identity') != expected_identity:
        raise ValueError('Fresh Flow checkpoint identity mismatch')
    model.flow_head.load_state_dict(state['flow_head'], strict=True)
    if optimizer is not None:
        optimizer.load_state_dict(state['optimizer'])
    return state


def diagnostic_rows(dataset, indices):
    return [dataset.identity(index) for index in indices]


def create_diagnostic_manifest(train_dataset, val_dataset, train_per_stratum,
                               val_per_stratum, seed, noise_seed, k_eval):
    train_indices = stratified_indices(train_dataset, train_per_stratum, seed)
    val_indices = stratified_indices(val_dataset, val_per_stratum, seed + 1)
    return {
        'version': 'phase7.10B-fixed-stratified-v1',
        'selection_seed': seed,
        'noise_seed': noise_seed,
        'flow_sampling_seed': noise_seed,
        'K_eval': k_eval,
        'stratification': 'real environment_id x scene_id; equal count per stratum',
        'train': {'observations': len(train_indices),
                  'per_environment_scene': train_per_stratum,
                  'samples': diagnostic_rows(train_dataset, train_indices)},
        'val': {'observations': len(val_indices),
                'per_environment_scene': val_per_stratum,
                'samples': diagnostic_rows(val_dataset, val_indices)},
    }, train_indices, val_indices


@torch.no_grad()
def cache_diagnostic_split(model, dataset, indices, batch_size, device):
    loader = DataLoader(Subset(dataset, indices), batch_size=batch_size, shuffle=False,
                        num_workers=0)
    blocks = {'condition': [], 'target': [], 'weights': [], 'mask': [],
              'primitive_valid': [], 'environment_id': []}
    sample_ids = []
    model.eval()
    for batch in loader:
        batch = batch_to_device(batch, device)
        blocks['condition'].append(model.extract_condition(batch['depth'], batch['state']).cpu())
        blocks['target'].append(batch['flow_target_params'].cpu())
        blocks['weights'].append(batch['flow_target_weights'].cpu())
        blocks['mask'].append(batch['flow_target_valid_mask'].cpu())
        blocks['primitive_valid'].append(batch['flow_primitive_valid'].cpu())
        blocks['environment_id'].append(batch['environment_id'].cpu())
        sample_ids.extend(batch['sample_id'])
    return {key: torch.cat(values) for key, values in blocks.items()} | {'sample_id': sample_ids}


@torch.no_grad()
def fixed_fm_loss(model, cached, device, seed, batch_size):
    generator = torch.Generator(device=device).manual_seed(seed)
    total, groups = 0., 0
    for start in range(0, len(cached['condition']), batch_size):
        end = start + batch_size
        batch = {
            'flow_target_params': cached['target'][start:end].to(device),
            'flow_target_weights': cached['weights'][start:end].to(device),
            'flow_target_valid_mask': cached['mask'][start:end].to(device),
            'flow_primitive_valid': cached['primitive_valid'][start:end].to(device),
        }
        loss, _ = flow_matching_loss(
            model.flow_head, cached['condition'][start:end].to(device), batch, generator)
        count = int(batch['flow_primitive_valid'].sum())
        total += loss.item() * count
        groups += count
    return total / groups


def compact_metrics(metrics):
    return {key: value for key, value in metrics.items() if key != 'per_group'}


@torch.no_grad()
def distribution_diagnostic(model, cached, noise, device, batch_size, num_steps):
    raw_blocks = []
    for start in range(0, len(cached['condition']), batch_size):
        end = start + batch_size
        raw_blocks.append(model.flow_head.sample(
            cached['condition'][start:end].to(device), noise.shape[2], num_steps,
            noise[start:end].to(device)).cpu())
    raw = torch.cat(raw_blocks)
    global_metrics = distribution_metrics(raw, cached['target'], cached['mask'],
                                          model.state_transform, cached['weights'])
    by_environment = {}
    for environment in sorted(cached['environment_id'].unique().tolist()):
        select = cached['environment_id'] == environment
        result = distribution_metrics(raw[select], cached['target'][select],
                                      cached['mask'][select], model.state_transform,
                                      cached['weights'][select])
        by_environment[str(environment)] = compact_metrics(result)
    return {'global': compact_metrics(global_metrics), 'by_environment': by_environment}


def evaluate(model, cached_splits, noises, device, args):
    was_training = model.flow_head.training
    model.flow_head.eval()
    result = {}
    for split, cached in cached_splits.items():
        result[split] = {
            'fm_loss': fixed_fm_loss(model, cached, device, args.validation_seed,
                                     args.diagnostic_batch_size),
            'K_eval': args.k_eval,
            **distribution_diagnostic(model, cached, noises[split], device,
                                      args.diagnostic_batch_size, args.num_steps),
        }
    model.flow_head.train(was_training)
    return result


def copy_checkpoint_state(source, destination):
    state = torch.load(source, map_location='cpu', weights_only=True)
    torch.save(state, destination)
    return file_sha256(destination)


def train(args):
    if args.flow_checkpoint is not None:
        raise ValueError('Phase 7.10B forbids loading or warm-starting any Flow checkpoint')
    if args.max_updates < 1 or args.k_eval != 8:
        raise ValueError('Smoke requires positive updates and fixed K_eval=8')
    checkpoints = sorted(set([0, args.max_updates] + args.checkpoint_updates))
    if checkpoints[0] != 0 or checkpoints[-1] != args.max_updates:
        raise ValueError('Checkpoint schedule must stay inside [0,max_updates]')
    if any(update < 0 or update > args.max_updates for update in checkpoints):
        raise ValueError('Checkpoint update outside smoke budget')

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=False)
    device = torch.device(args.device)
    if device.type == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA requested but unavailable')
    torch.set_num_threads(args.cpu_threads)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    train_dataset = FullTargetV2Dataset('train', args.cache_dir, verify_manifest=True)
    val_dataset = FullTargetV2Dataset('val', args.cache_dir, verify_manifest=False)
    metadata = train_dataset.metadata
    checkpoint_sha = file_sha256(args.aero_checkpoint)
    if checkpoint_sha != metadata['checkpoint_sha256']:
        raise ValueError('Official AERO checkpoint differs from the frozen Target V2 builder')

    model = load_aero_checkpoint(args.aero_checkpoint, device, use_flow_matching=True)
    parameter_audit = freeze_for_flow_training(model)
    if not parameter_audit['trainable_parameters'] or any(
            not name.startswith('flow_head.') for name in parameter_audit['trainable_parameters']):
        raise RuntimeError('Only flow_head parameters may be trainable')
    initial_flow_sha = tensor_state_sha256(module_state(model, 'flow_head.', True))
    frozen_before = tensor_state_sha256(module_state(model, 'flow_head.', False))
    optimizer = torch.optim.Adam(model.flow_head.parameters(), lr=args.learning_rate)

    identity = {
        'aero_checkpoint_sha256': checkpoint_sha,
        'target_v2_generation_fingerprint_sha256': metadata['generation_fingerprint_sha256'],
        'target_v2_manifest_sha256': metadata['manifest_sha256'],
        'fresh_random_seed': args.seed,
        'fresh_initial_flow_sha256': initial_flow_sha,
        'source_flow_checkpoint': None,
        'loaded_v1_flow_checkpoint': False,
    }
    configuration = {
        'device': str(device), 'max_updates': args.max_updates,
        'batch_size': args.batch_size, 'optimizer': 'Adam',
        'learning_rate': args.learning_rate, 'K_train_config': int(cfg['flow']['num_samples_train']),
        'K_eval': args.k_eval, 'euler_steps': args.num_steps,
        'objective': 'pure L_FM; one weighted x1 per valid observation/primitive',
        'losses_explicitly_disabled': ['L_plan', 'CandidateCostHead loss', 'DRO',
                                       'SafetyCost gradient', 'backbone fine-tuning'],
        'checkpoint_updates': checkpoints,
    }
    atomic_json(output_dir / 'parameters.json', parameter_audit | {'identity': identity})

    manifest, train_indices, val_indices = create_diagnostic_manifest(
        train_dataset, val_dataset, args.train_per_stratum, args.val_per_stratum,
        args.diagnostic_seed, args.noise_seed, args.k_eval)
    atomic_json(output_dir / 'diagnostic_manifest.json', manifest)
    cached_splits = {
        'train': cache_diagnostic_split(model, train_dataset, train_indices,
                                        args.diagnostic_batch_size, device),
        'val': cache_diagnostic_split(model, val_dataset, val_indices,
                                      args.diagnostic_batch_size, device),
    }
    noises = {split: fixed_noise(data['sample_id'], args.noise_seed, args.k_eval)
              for split, data in cached_splits.items()}
    torch.save(noises, output_dir / 'diagnostic_noise.pt')
    manifest['diagnostic_noise_sha256'] = file_sha256(output_dir / 'diagnostic_noise.pt')
    atomic_json(output_dir / 'diagnostic_manifest.json', manifest)
    model.eval()
    model.flow_head.train()

    loader_generator = torch.Generator().manual_seed(args.seed)
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True,
                              generator=loader_generator, num_workers=0, drop_last=True)
    train_iterator = iter(train_loader)
    fm_generator = torch.Generator(device=device).manual_seed(args.training_noise_seed)
    training_records = []
    distribution_records = []
    best_val = float('inf')
    start_time = time.time()

    def checkpoint(update):
        nonlocal best_val
        metrics = evaluate(model, cached_splits, noises, device, args)
        path = output_dir / f'fresh_flow_{update:06d}.pt'
        sha = save_checkpoint(path, model, optimizer, update, identity, configuration)
        record = {'update': update, 'elapsed_seconds': time.time() - start_time,
                  'checkpoint': path.name, 'checkpoint_sha256': sha, **metrics}
        distribution_records.append(record)
        if metrics['val']['fm_loss'] < best_val:
            best_val = metrics['val']['fm_loss']
            copy_checkpoint_state(path, output_dir / 'fresh_flow_best.pt')
        atomic_json(output_dir / 'distribution_metrics.json', {
            'phase': PHASE, 'identity': identity, 'configuration': configuration,
            'records': distribution_records})
        print(json.dumps({'update': update, 'train_fm': metrics['train']['fm_loss'],
                          'val_fm': metrics['val']['fm_loss'],
                          'val_D_FT': metrics['val']['global']['summary']['D_FT_norm'],
                          'val_weighted_D_TF': metrics['val']['global']['summary']['D_TF_weighted_norm'],
                          'val_diversity_ratio': metrics['val']['global']['summary'][
                              'flow_to_weighted_teacher_ratio_R_ge_2']}, allow_nan=False), flush=True)

    checkpoint(0)
    for update in range(1, args.max_updates + 1):
        try:
            batch = next(train_iterator)
        except StopIteration:
            train_iterator = iter(train_loader)
            batch = next(train_iterator)
        batch = batch_to_device(batch, device)
        optimizer.zero_grad(set_to_none=True)
        with torch.no_grad():
            condition = model.extract_condition(batch['depth'], batch['state'])
        loss, intermediates = flow_matching_loss(model.flow_head, condition, batch, fm_generator)
        if loss is None:
            raise RuntimeError('Full Target V2 unexpectedly produced an all-invalid batch')
        loss.backward()
        grad_norm = gradient_norm(model.flow_head)
        optimizer.step()
        raw_prediction = intermediates['v_pred'].detach()
        record = {
            'update': update, 'train_fm_loss': loss.item(),
            'gradient_norm': grad_norm, 'flow_parameter_norm': flow_parameter_norm(model.flow_head),
            'learning_rate': float(optimizer.param_groups[0]['lr']),
            'finite': bool(torch.isfinite(raw_prediction).all() and math.isfinite(loss.item())),
            'raw_velocity_mean': raw_prediction.mean().item(),
            'raw_velocity_std': raw_prediction.std(unbiased=False).item(),
            'raw_velocity_min': raw_prediction.min().item(),
            'raw_velocity_max': raw_prediction.max().item(),
            'elapsed_seconds': time.time() - start_time,
        }
        if not record['finite']:
            raise FloatingPointError('NaN/Inf encountered during fresh Flow training')
        training_records.append(record)
        if update % args.log_interval == 0:
            recent = training_records[-args.log_interval:]
            print(json.dumps({'update': update,
                              'mean_train_fm': sum(row['train_fm_loss'] for row in recent)/len(recent),
                              'gradient_norm': grad_norm,
                              'flow_parameter_norm': record['flow_parameter_norm']}), flush=True)
            atomic_json(output_dir / 'training_log.json', {
                'phase': PHASE, 'identity': identity, 'configuration': configuration,
                'records': training_records})
        if update in checkpoints[1:]:
            checkpoint(update)

    frozen_after = tensor_state_sha256(module_state(model, 'flow_head.', False))
    final_flow_sha = tensor_state_sha256(module_state(model, 'flow_head.', True))
    audit = {
        'frozen_state_before_sha256': frozen_before,
        'frozen_state_after_sha256': frozen_after,
        'frozen_state_unchanged': frozen_before == frozen_after,
        'initial_flow_sha256': initial_flow_sha,
        'final_flow_sha256': final_flow_sha,
        'flow_state_changed': initial_flow_sha != final_flow_sha,
        'nan_or_inf_updates': sum(not row['finite'] for row in training_records),
        'actual_updates': len(training_records),
    }
    if not audit['frozen_state_unchanged'] or not audit['flow_state_changed']:
        raise RuntimeError(f'Parameter ownership audit failed: {audit}')
    final_numbered = output_dir / f'fresh_flow_{args.max_updates:06d}.pt'
    copy_checkpoint_state(final_numbered, output_dir / 'fresh_flow_smoke.pt')
    roundtrip_model = load_aero_checkpoint(args.aero_checkpoint, device, use_flow_matching=True)
    load_fresh_checkpoint(output_dir / 'fresh_flow_smoke.pt', roundtrip_model,
                          expected_identity=identity)
    audit['checkpoint_roundtrip_flow_sha256'] = tensor_state_sha256(
        module_state(roundtrip_model, 'flow_head.', True))
    audit['checkpoint_roundtrip_exact'] = audit['checkpoint_roundtrip_flow_sha256'] == final_flow_sha
    if not audit['checkpoint_roundtrip_exact']:
        raise RuntimeError('Fresh Flow checkpoint round trip changed parameters')
    atomic_json(output_dir / 'training_log.json', {
        'phase': PHASE, 'identity': identity, 'configuration': configuration,
        'audit': audit, 'records': training_records})
    atomic_json(output_dir / 'run_summary.json', {
        'phase': PHASE, 'identity': identity, 'configuration': configuration,
        'parameter_audit': parameter_audit, 'training_audit': audit,
        'best_val_fm_loss': best_val, 'elapsed_seconds': time.time() - start_time,
    })
    print(json.dumps(audit, allow_nan=False), flush=True)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--aero-checkpoint', default='saved/YopoDROMoE_27/epoch150.pth')
    parser.add_argument('--cache-dir', default='flow_targets_v2_full')
    parser.add_argument('--output-dir', default='outputs/flow_phase7_10B')
    parser.add_argument('--flow-checkpoint', default=None,
                        help='Forbidden; present only to make warm-start attempts fail explicitly.')
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--max-updates', type=int, default=1000)
    parser.add_argument('--checkpoint-updates', type=int, nargs='*', default=[100, 500])
    parser.add_argument('--batch-size', type=int, default=8)
    parser.add_argument('--diagnostic-batch-size', type=int, default=16)
    parser.add_argument('--learning-rate', type=float, default=1e-3)
    parser.add_argument('--num-steps', type=int, default=4)
    parser.add_argument('--k-eval', type=int, default=8)
    parser.add_argument('--train-per-stratum', type=int, default=10)
    parser.add_argument('--val-per-stratum', type=int, default=5)
    parser.add_argument('--seed', type=int, default=710)
    parser.add_argument('--diagnostic-seed', type=int, default=711)
    parser.add_argument('--noise-seed', type=int, default=712)
    parser.add_argument('--training-noise-seed', type=int, default=713)
    parser.add_argument('--validation-seed', type=int, default=714)
    parser.add_argument('--log-interval', type=int, default=10)
    parser.add_argument('--cpu-threads', type=int, default=4)
    return parser.parse_args()


if __name__ == '__main__':
    train(parse_args())
