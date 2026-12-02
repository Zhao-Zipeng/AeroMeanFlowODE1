"""Phase 11 GPU-only safety-aware CandidateCostHead refinement.

This stage keeps AERO, Flow, Target V2, YOPOLoss, and SafetyLoss fixed.  It
starts from the formal Phase 9 best CandidateCostHead and adds explicit cost
component regression plus safety ranking supervision.
"""

import argparse
import json
import math
import random
import time
from collections import deque
from pathlib import Path

import numpy as np
import torch

from eval.candidate_cost_metrics import summarize_candidate_cost_predictions
from eval.safety_cost_metrics import summarize_safety_predictions
from loss.loss_function import YOPOLoss
from policy.candidate_cost_training import (
    freeze_for_candidate_cost_training,
    frozen_candidate_supervision,
    safety_aware_candidate_cost_objective,
)
from policy.flow_checkpoint import load_aero_checkpoint
from policy.flow_v2_dataset import FullTargetV2Dataset, file_sha256
from policy.flow_trainer import batch_to_device
from run_phase10_integration import load_phase9_best
from train_candidate_cost import (
    cache_diagnostic_observations,
    load_phase8_best,
    prepare_fixed_diagnostic,
)
from train_flow_v2 import atomic_json, module_state, tensor_state_sha256
from train_flow_v2_full import (
    cache_inventory,
    cuda_hardware,
    epoch_loader,
    progress_after_batch,
    read_phase7_10b_diagnostics,
    verify_diagnostic_rows,
)
from train_flow_v2_plan import safe_torch_load


PHASE = '11-safety-aware-candidate-cost'
SOURCE_PHASE = '9-candidate-cost-learning'


def require_cuda():
    if not torch.cuda.is_available() or torch.cuda.device_count() < 1:
        raise RuntimeError(
            'Formal safety-aware CandidateCostHead training requires a real CUDA GPU; '
            'run this entry in the RTX 5090 terminal.')


def save_checkpoint(path, model, optimizer, identity, configuration, progress,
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


def load_checkpoint(path, model, optimizer=None, candidate_generator=None,
                    expected_identity=None, expected_configuration=None):
    state = safe_torch_load(path)
    if state.get('phase') != PHASE:
        raise ValueError(f'Expected a {PHASE} checkpoint')
    if expected_identity is not None and state.get('identity') != expected_identity:
        raise ValueError('Safety-aware checkpoint identity mismatch')
    if expected_configuration is not None and state.get('configuration') != expected_configuration:
        raise ValueError('Safety-aware checkpoint configuration mismatch')
    model.candidate_cost_head.load_state_dict(state['candidate_cost_head'], strict=True)
    if optimizer is not None:
        optimizer.load_state_dict(state['optimizer'])
        _optimizer_to(optimizer, next(model.candidate_cost_head.parameters()).device)
    if candidate_generator is not None:
        candidate_generator.set_state(state['candidate_generator_state'])
    return state


@torch.no_grad()
def evaluate_fixed_split(model, cached, device, batch_size):
    predictions = {'cost_components': [], 'feasible_logits': [], 'total_pred_cost': []}
    was_training = model.candidate_cost_head.training
    model.candidate_cost_head.eval()
    for start in range(0, len(cached['condition']), batch_size):
        end = min(start + batch_size, len(cached['condition']))
        tokens = cached['condition'][start:end].to(device).flatten(2).transpose(1, 2)
        candidates = cached['candidates'][start:end].to(device)
        prediction = model.candidate_cost_head(tokens, candidates)
        for key in predictions:
            predictions[key].append(prediction[key].cpu())
    model.candidate_cost_head.train(was_training)
    prediction = {key: torch.cat(values) for key, values in predictions.items()}
    total = summarize_candidate_cost_predictions(
        prediction, cached['true_costs'], cached['aero_costs'], cached['aero_scores'],
        cached['valid_candidates'], cached['environment_id'], cached['raw_candidates'])
    total['nan_inf_count'] += cached['nan_inf_count']
    safety = summarize_safety_predictions(
        model.candidate_cost_head, prediction, cached['true_costs'],
        cached['valid_candidates'], cached['environment_id'])
    return {'total': total, 'safety': safety}


def fixed_diagnostics(model, cached_splits, device, batch_size):
    return {split: evaluate_fixed_split(model, cached, device, batch_size)
            for split, cached in cached_splits.items()}


def _selection_values(metrics):
    total = metrics['val']['total']['global']
    safety = metrics['val']['safety']['global']
    return {
        'mean_regret': total['selection']['selection_regret']['mean'],
        'p90_regret': total['selection']['selection_regret']['p90'],
        'better_than_aero': total['selection']['fraction_selected_better_than_AERO'],
        'mean_safety_gap': total['components']['safe']['selected_minus_oracle']['mean'],
        'p90_safety_gap': total['components']['safe']['selected_minus_oracle']['p90'],
        'pure_safety_regret': safety['deployed_selection']['safety_regret']['mean'],
    }


def _selection_key(metrics, baseline, max_total_regret_increase, tolerance=1e-6):
    values = _selection_values(metrics)
    total_limit = baseline['mean_regret'] + max_total_regret_increase
    constraint_violation = max(0.0, values['mean_regret'] - total_limit - tolerance)
    return (
        constraint_violation > 0,
        constraint_violation,
        values['mean_safety_gap'],
        values['mean_regret'],
        values['p90_safety_gap'],
        values['p90_regret'],
        -values['better_than_aero'],
    )


def _is_better(candidate, best, tolerance=1e-6):
    if best is None:
        return True
    if candidate[0] != best[0]:
        return candidate[0] < best[0]
    for left, right in zip(candidate[1:], best[1:]):
        if left < right - tolerance:
            return True
        if left > right + tolerance:
            return False
    return False


def _parameter_norm(module):
    return math.sqrt(sum(parameter.detach().double().square().sum().item()
                         for parameter in module.parameters()))


def write_logs(output_dir, identity, configuration, training_records,
               diagnostic_records, audit=None):
    atomic_json(output_dir / 'training_log.json', {
        'phase': PHASE, 'identity': identity, 'configuration': configuration,
        'audit': audit, 'training_records': training_records,
        'validation_records': diagnostic_records,
    })
    atomic_json(output_dir / 'safety_metrics.json', {
        'phase': PHASE, 'identity': identity, 'configuration': configuration,
        'records': [{
            'update': row['update'], 'epoch': row['epoch'],
            'samples_consumed': row['samples_consumed'],
            'train': row['train']['safety'], 'val': row['val']['safety'],
        } for row in diagnostic_records],
    })
    atomic_json(output_dir / 'selection_metrics.json', {
        'phase': PHASE, 'identity': identity, 'configuration': configuration,
        'records': [{
            'update': row['update'], 'epoch': row['epoch'],
            'samples_consumed': row['samples_consumed'],
            'train': row['train']['total'], 'val': row['val']['total'],
            'selection_values': row['selection_values'],
            'selection_key': row['selection_key'], 'is_best': row['is_best'],
        } for row in diagnostic_records],
    })


def write_report(path, summary):
    baseline = summary['baseline_val']
    best = summary['best_val']
    path.write_text(f"""# AERO Flow Phase 11 Safety-aware CostHead

## Scope

Only `candidate_cost_head` was trained. AERO, Flow, Target V2, YOPOLoss and
SafetyLoss were frozen/read-only. The source is the formal Phase 9 best at
update 27000.

## Objective

`L_total_reg + 0.1 L_total_rank + 0.5 L_components + 0.2 L_safety_rank`.
The safety ranking score includes the predicted safe component and the existing
feasibility penalty, so the deployed total-score formula is unchanged.

## Fixed validation

| Metric | Phase 9 source | Phase 11 best |
| --- | ---: | ---: |
| Mean selection regret | {baseline['mean_regret']:.6f} | {best['mean_regret']:.6f} |
| P90 selection regret | {baseline['p90_regret']:.6f} | {best['p90_regret']:.6f} |
| Mean safety gap vs total oracle | {baseline['mean_safety_gap']:.6f} | {best['mean_safety_gap']:.6f} |
| P90 safety gap vs total oracle | {baseline['p90_safety_gap']:.6f} | {best['p90_safety_gap']:.6f} |
| Pure safety regret | {baseline['pure_safety_regret']:.6f} | {best['pure_safety_regret']:.6f} |
| Better than AERO | {100 * baseline['better_than_aero']:.2f}% | {100 * best['better_than_aero']:.2f}% |

The checkpoint gate never accepts a model whose mean total selection regret is
more than `{summary['configuration']['max_total_regret_increase']:.6f}` above
the Phase 9 source. If update 0 remains best, the safety refinement did not pass
and closed-loop Flow evaluation must not claim an improved CostHead.
""", encoding='utf-8')


def train(args):
    require_cuda()
    if (args.k_train != 4 or args.k_eval != 8 or args.num_steps != 4
            or args.lambda_rank != .1 or args.tau_rank != .2
            or args.lambda_components != .5 or args.lambda_safety_rank != .2
            or args.tau_safety_rank != .2):
        raise ValueError('Phase 11 locks K=4/8, steps=4 and safety objective weights')
    if args.epochs != 3 or args.learning_rate != 3e-4:
        raise ValueError('Phase 11 locks epochs=3 and learning_rate=3e-4')
    if args.max_total_regret_increase < 0:
        raise ValueError('max-total-regret-increase must be non-negative')
    if args.resume and args.fresh:
        raise ValueError('--resume and --fresh are mutually exclusive')
    device = torch.device(args.device)
    if device.type != 'cuda':
        raise ValueError('Formal Phase 11 forbids CPU execution')
    torch.cuda.set_device(device)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)

    output_dir = Path(args.output_dir)
    if args.resume:
        if not output_dir.is_dir():
            raise FileNotFoundError('Phase 11 resume output directory does not exist')
    elif output_dir.exists():
        raise FileExistsError(f'Fresh Phase 11 output directory exists: {output_dir}')

    cache_before = cache_inventory(args.cache_dir)
    train_dataset = FullTargetV2Dataset('train', args.cache_dir, verify_manifest=True)
    val_dataset = FullTargetV2Dataset('val', args.cache_dir, verify_manifest=False)
    metadata = train_dataset.metadata
    if file_sha256(args.aero_checkpoint) != metadata['checkpoint_sha256']:
        raise ValueError('AERO checkpoint differs from frozen Target V2')

    model = load_aero_checkpoint(args.aero_checkpoint, device, use_flow_matching=True)
    phase8_state, phase8_summary, flow_sha = load_phase8_best(
        args.flow_checkpoint, args.phase8_summary, model)
    phase9_state, phase9_summary, source_cost_sha, phase9_best = load_phase9_best(
        args.cost_checkpoint, args.phase9_summary, args.phase9_training_log, model,
        flow_sha, file_sha256(args.flow_checkpoint))
    parameter_audit = freeze_for_candidate_cost_training(model)
    flow_before = tensor_state_sha256(module_state(model, 'flow_head.', True))
    non_cost_before = tensor_state_sha256(module_state(model, 'candidate_cost_head.', False))
    cost_before = tensor_state_sha256(model.candidate_cost_head.state_dict())
    if flow_before != flow_sha or cost_before != source_cost_sha:
        raise RuntimeError('Source states changed during Phase 11 initialization')

    manifest, noises, diagnostic_source = read_phase7_10b_diagnostics(
        args.phase7_10b_output)
    indices = {
        'train': verify_diagnostic_rows(train_dataset, manifest['train']['samples']),
        'val': verify_diagnostic_rows(val_dataset, manifest['val']['samples']),
    }
    map_keys = {(int(environment), int(scene))
                for environment, scene, _ in train_dataset.base.index}
    objective = YOPOLoss(map_keys=map_keys)
    observations = {
        'train': cache_diagnostic_observations(
            model, train_dataset, indices['train'], args.diagnostic_batch_size, device),
        'val': cache_diagnostic_observations(
            model, val_dataset, indices['val'], args.diagnostic_batch_size, device),
    }
    fixed = {
        split: prepare_fixed_diagnostic(
            model, objective, observations[split], noises[split], device,
            args.planning_diagnostic_batch_size, args.num_steps)
        for split in ('train', 'val')
    }

    steps_per_epoch = len(train_dataset) // args.batch_size
    total_updates = steps_per_epoch * args.epochs
    initial_metrics = fixed_diagnostics(model, fixed, device, args.diagnostic_batch_size)
    baseline = _selection_values(initial_metrics)
    identity = {
        'aero_checkpoint_sha256': metadata['checkpoint_sha256'],
        'target_v2_manifest_sha256': metadata['manifest_sha256'],
        'source_phase': SOURCE_PHASE,
        'source_flow_checkpoint': str(Path(args.flow_checkpoint).resolve()),
        'source_flow_checkpoint_sha256': file_sha256(args.flow_checkpoint),
        'source_flow_state_sha256': flow_sha,
        'source_cost_checkpoint': str(Path(args.cost_checkpoint).resolve()),
        'source_cost_checkpoint_sha256': file_sha256(args.cost_checkpoint),
        'source_cost_head_state_sha256': source_cost_sha,
        'source_phase8_identity': phase8_state['identity'],
        'source_phase9_identity': phase9_state['identity'],
        'source_phase9_best_update': phase9_best['update'],
        'diagnostic_source': diagnostic_source,
    }
    configuration = {
        'device': str(device), 'epochs': args.epochs, 'batch_size': args.batch_size,
        'steps_per_epoch': steps_per_epoch, 'total_updates': total_updates,
        'optimizer': 'Adam', 'learning_rate': args.learning_rate,
        'objective': 'total regression + total rank + component regression + safety rank',
        'lambda_rank': args.lambda_rank, 'tau_rank': args.tau_rank,
        'lambda_components': args.lambda_components,
        'lambda_safety_rank': args.lambda_safety_rank,
        'tau_safety_rank': args.tau_safety_rank,
        'K_train': args.k_train, 'K_eval': args.k_eval,
        'euler_steps': args.num_steps,
        'max_total_regret_increase': args.max_total_regret_increase,
        'baseline_val': baseline,
        'flow_trained': False, 'AERO_trained': False,
        'target_v2_modified': False, 'SafetyLoss_modified': False,
        'checkpoint_selection': 'minimize safety gap subject to Phase 9 mean-regret gate',
    }
    optimizer = torch.optim.Adam(model.candidate_cost_head.parameters(), lr=args.learning_rate)
    generator = torch.Generator(device=device).manual_seed(args.candidate_seed)
    progress = {'update': 0, 'samples_consumed': 0,
                'next_epoch': 1, 'next_sample_offset': 0}
    training_records, diagnostic_records = [], []
    best_key = None
    if args.resume:
        state = load_checkpoint(args.resume, model, optimizer, generator,
                                identity, configuration)
        progress = state['progress']
        log = json.loads((output_dir / 'training_log.json').read_text())
        limit = progress['update']
        training_records = [row for row in log['training_records'] if row['update'] <= limit]
        diagnostic_records = [row for row in log['validation_records'] if row['update'] <= limit]
        for row in diagnostic_records:
            key = tuple(row['selection_key'])
            if _is_better(key, best_key):
                best_key = key
    else:
        output_dir.mkdir(parents=True, exist_ok=False)
        save_checkpoint(output_dir / 'safety_cost_000000.pt', model, optimizer,
                        identity, configuration, progress, generator)

    atomic_json(output_dir / 'parameters.json', parameter_audit | {
        'flow_state_sha256': flow_before,
        'non_cost_head_state_sha256': non_cost_before,
        'source_cost_head_state_sha256': cost_before,
        'identity': identity, 'configuration': configuration,
        'cache_inventory_before': cache_before,
    })
    rolling = {name: deque(maxlen=1000) for name in
               ('L_cost', 'L_rank', 'L_components', 'L_safety_rank')}
    for row in training_records[-1000:]:
        for name in rolling:
            rolling[name].append(row[name])
    start_time = time.time()

    def diagnose(update, epoch, metrics=None):
        nonlocal best_key
        metrics = metrics or fixed_diagnostics(
            model, fixed, device, args.diagnostic_batch_size)
        values = _selection_values(metrics)
        key = _selection_key(metrics, baseline, args.max_total_regret_increase)
        record = {
            'update': update, 'epoch': epoch,
            'samples_consumed': progress['samples_consumed'],
            'elapsed_seconds': time.time() - start_time,
            'train': metrics['train'], 'val': metrics['val'],
            'selection_values': values, 'selection_key': list(key),
            'is_best': _is_better(key, best_key),
        }
        diagnostic_records.append(record)
        if record['is_best']:
            best_key = key
            save_checkpoint(output_dir / 'safety_cost_best.pt', model, optimizer,
                            identity, configuration, progress, generator)

    if progress['update'] == 0 and not diagnostic_records:
        diagnose(0, 0, initial_metrics)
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
            supervision = frozen_candidate_supervision(
                model, objective, batch, args.k_train, args.num_steps,
                generator=generator)
            loss, details = safety_aware_candidate_cost_objective(
                model.candidate_cost_head, supervision,
                args.lambda_rank, args.tau_rank, args.lambda_components,
                args.lambda_safety_rank, args.tau_safety_rank)
            loss.backward()
            gradient_norm = torch.nn.utils.clip_grad_norm_(
                model.candidate_cost_head.parameters(), float('inf'),
                error_if_nonfinite=True, foreach=True).item()
            optimizer.step()
            update += 1
            samples_consumed += len(batch['depth'])
            progress = progress_after_batch(
                epoch, offset, len(batch['depth']), len(train_dataset),
                update, samples_consumed)
            offset += len(batch['depth'])
            values = {name: details[name].item() for name in rolling}
            for name, value in values.items():
                rolling[name].append(value)
            finite = all(math.isfinite(value) for value in
                         (loss.item(), gradient_norm, *values.values()))
            if not finite or details['nan_inf_count']:
                raise FloatingPointError('NaN/Inf in Phase 11 training')
            record_norm = update == 1 or update % 100 == 0 or update == total_updates
            training_records.append({
                'epoch': epoch, 'update': update,
                'samples_consumed': samples_consumed, 'L_total': loss.item(),
                **values,
                'valid_candidate_ratio': details['valid_candidate_ratio'],
                'valid_observation_ratio': details['valid_observation_ratio'],
                'gradient_norm': gradient_norm if record_norm else None,
                'cost_head_parameter_norm': _parameter_norm(model.candidate_cost_head)
                if record_norm else None,
                'learning_rate': optimizer.param_groups[0]['lr'],
                'finite': finite, 'elapsed_seconds': time.time() - start_time,
            })
            final_update = update == total_updates
            if update % args.diagnostic_interval == 0 or final_update:
                diagnose(update, epoch)
            if update % args.checkpoint_interval == 0:
                save_checkpoint(output_dir / f'safety_cost_{update:06d}.pt', model,
                                optimizer, identity, configuration, progress, generator)
            if update % args.log_interval == 0 or final_update:
                write_logs(output_dir, identity, configuration,
                           training_records, diagnostic_records)
                print(json.dumps({
                    'epoch': epoch, 'update': update,
                    'samples_consumed': samples_consumed,
                    **{f'rolling_{name}': sum(values_) / len(values_)
                       for name, values_ in rolling.items()},
                    'best_val_safety_gap': best_key[2],
                    'best_val_selection_regret': best_key[3],
                }, allow_nan=False), flush=True)

    flow_after = tensor_state_sha256(module_state(model, 'flow_head.', True))
    non_cost_after = tensor_state_sha256(module_state(model, 'candidate_cost_head.', False))
    cost_after = tensor_state_sha256(model.candidate_cost_head.state_dict())
    cache_after = cache_inventory(args.cache_dir)
    audit = {
        'actual_updates': update, 'samples_consumed': samples_consumed,
        'flow_state_unchanged': flow_before == flow_after,
        'non_cost_head_state_unchanged': non_cost_before == non_cost_after,
        'cost_head_state_changed': cost_before != cost_after,
        'full_target_v2_read_only': cache_before == cache_after,
        'nan_inf_updates': sum(not row['finite'] for row in training_records),
    }
    expected_samples = len(train_dataset) * args.epochs
    if update != total_updates or samples_consumed != expected_samples:
        raise RuntimeError('Phase 11 did not consume the exact three-epoch budget')
    if not all(audit[key] for key in (
            'flow_state_unchanged', 'non_cost_head_state_unchanged',
            'cost_head_state_changed', 'full_target_v2_read_only')):
        raise RuntimeError(f'Phase 11 immutability audit failed: {audit}')
    final_path = output_dir / 'safety_cost_final.pt'
    save_checkpoint(final_path, model, optimizer, identity, configuration,
                    progress, generator)
    roundtrip = load_aero_checkpoint(args.aero_checkpoint, device, use_flow_matching=True)
    roundtrip.flow_head.load_state_dict(phase8_state['flow_head'], strict=True)
    load_checkpoint(final_path, roundtrip, expected_identity=identity,
                    expected_configuration=configuration)
    audit['checkpoint_roundtrip_exact'] = tensor_state_sha256(
        roundtrip.candidate_cost_head.state_dict()) == cost_after
    if not audit['checkpoint_roundtrip_exact']:
        raise RuntimeError('Phase 11 checkpoint round trip failed')
    write_logs(output_dir, identity, configuration,
               training_records, diagnostic_records, audit)
    best_records = [row for row in diagnostic_records if row['is_best']]
    best_record = best_records[-1]
    summary = {
        'phase': PHASE, 'identity': identity, 'configuration': configuration,
        'hardware': cuda_hardware(device), 'parameter_audit': parameter_audit,
        'training_audit': audit, 'baseline_val': baseline,
        'best_val': best_record['selection_values'],
        'best_update': best_record['update'], 'best_selection_key': list(best_key),
        'best_checkpoint_selection': configuration['checkpoint_selection'],
        'elapsed_seconds': time.time() - start_time,
    }
    atomic_json(output_dir / 'run_summary.json', summary)
    write_report(Path(args.report), summary)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--aero-checkpoint', default='saved/YopoDROMoE_27/epoch150.pth')
    parser.add_argument('--flow-checkpoint', default='outputs/flow_phase8_plan/flow_plan_best.pt')
    parser.add_argument('--phase8-summary', default='outputs/flow_phase8_plan/run_summary.json')
    parser.add_argument('--cost-checkpoint', default='outputs/flow_phase9_cost/cost_head_best.pt')
    parser.add_argument('--phase9-summary', default='outputs/flow_phase9_cost/run_summary.json')
    parser.add_argument('--phase9-training-log', default='outputs/flow_phase9_cost/training_log.json')
    parser.add_argument('--phase7-10b-output', default='outputs/flow_phase7_10B')
    parser.add_argument('--cache-dir', default='flow_targets_v2_full')
    parser.add_argument('--output-dir', default='outputs/flow_phase11_safety_cost')
    parser.add_argument('--report', default='docs/Flow_Phase11.md')
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--batch-size', type=int, default=64, choices=(32, 64))
    parser.add_argument('--epochs', type=int, default=3)
    parser.add_argument('--learning-rate', type=float, default=3e-4)
    parser.add_argument('--lambda-rank', type=float, default=.1)
    parser.add_argument('--tau-rank', type=float, default=.2)
    parser.add_argument('--lambda-components', type=float, default=.5)
    parser.add_argument('--lambda-safety-rank', type=float, default=.2)
    parser.add_argument('--tau-safety-rank', type=float, default=.2)
    parser.add_argument('--max-total-regret-increase', type=float, default=0.)
    parser.add_argument('--k-train', type=int, default=4)
    parser.add_argument('--k-eval', type=int, default=8)
    parser.add_argument('--num-steps', type=int, default=4)
    parser.add_argument('--num-workers', type=int, default=4)
    parser.add_argument('--diagnostic-batch-size', type=int, default=64)
    parser.add_argument('--planning-diagnostic-batch-size', type=int, default=16)
    parser.add_argument('--diagnostic-interval', type=int, default=1000)
    parser.add_argument('--checkpoint-interval', type=int, default=5000)
    parser.add_argument('--log-interval', type=int, default=1000)
    parser.add_argument('--seed', type=int, default=1110)
    parser.add_argument('--candidate-seed', type=int, default=1111)
    parser.add_argument('--resume', default=None)
    parser.add_argument('--fresh', action='store_true')
    return parser.parse_args()


if __name__ == '__main__':
    train(parse_args())
