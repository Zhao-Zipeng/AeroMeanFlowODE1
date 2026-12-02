"""Phase 7.5 diagnostics and bounded-duration tiny-set FM experiments."""

import argparse
import hashlib
import json
import sys
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import torch
from ruamel.yaml.scalarfloat import ScalarFloat
from torch.utils.data import DataLoader

from config.config import cfg
from eval.flow_distribution_metrics import (DIMENSIONS, compare_aero_target_costs,
                                            distribution_metrics, euler_diagnostic_sweep)
from policy.flow_checkpoint import load_aero_checkpoint
from policy.flow_targets import read_metadata
from policy.flow_trainer import (FlowMatchingTrainer, batch_to_device, flow_matching_loss,
                                 freeze_for_flow_training)
from policy.yopo_dataset import YOPODataset


def write_json(path, value):
    with Path(path).open('w') as stream:
        json.dump(value, stream, indent=2, allow_nan=False)


def file_hash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_flow_artifact(path, device):
    # Phase 7 saved its YAML-derived optimizer LR as this specific scalar type.
    with torch.serialization.safe_globals([ScalarFloat]):
        artifact = torch.load(path, map_location=device, weights_only=True)
    if 'optimizer' in artifact:
        for group in artifact['optimizer']['param_groups']:
            group['lr'] = float(group['lr'])
    return artifact


def protected_hashes(cache_dir):
    files = [ROOT / name for name in (
        'config/traj_opt.yaml', 'policy/models/flow_head.py', 'policy/state_transform.py',
        'policy/yopo_network_moe.py', 'policy/models/candidate_cost_head.py',
        'policy/flow_trainer.py', 'policy/flow_targets.py', 'policy/yopo_dataset.py',
        'policy/flow_checkpoint.py', 'data_process/build_flow_targets.py', 'train_yopo.py')]
    files += sorted(Path(cache_dir).rglob('*.npz')) + [Path(cache_dir) / 'metadata.yaml']
    return {str(path.resolve()): file_hash(path) for path in files}


@torch.no_grad()
def load_fixed_sets(model, cache_dir, metadata, device):
    datasets, batches, conditions = {}, {}, {}
    for split, mode in (('train', 'train'), ('val', 'valid')):
        ids = metadata.get('splits', {}).get(split, [])
        if not ids:
            raise ValueError(f'Missing {split} cache manifest')
        dataset = YOPODataset(mode, max_samples_train=len(ids), max_samples_valid=len(ids),
                              sample_seed=cfg['flow_target']['observation_seed'],
                              use_flow_matching=True, flow_cache_dir=cache_dir)
        if [dataset.sample_id(i) for i in range(len(dataset))] != ids:
            raise ValueError(f'{split} sample manifest mismatch')
        batch = batch_to_device(next(iter(DataLoader(dataset, batch_size=len(dataset)))), device)
        conditions[split] = model.extract_condition(batch['depth'], batch['state']).detach()
        batches[split], datasets[split] = batch, dataset
    return datasets, batches, conditions


def fixed_diagnostic_noise(sample_ids, seed, device):
    noise = []
    for sid in sample_ids:
        local_seed = int(hashlib.sha256(f'{seed}:{sid}'.encode()).hexdigest()[:8], 16)
        noise.append(torch.randn(15, 32, 9, generator=torch.Generator().manual_seed(local_seed)))
    return torch.stack(noise).to(device)


@torch.no_grad()
def reproduce_phase7(model, dataset, run_dir, device):
    """Replay existing validation methods with the saved observations/noise."""
    run_dir = Path(run_dir)
    ids = json.loads((run_dir / 'validation_samples.json').read_text())
    previous = json.loads((run_dir / 'metrics.jsonl').read_text().splitlines()[-1])
    trainer = FlowMatchingTrainer.__new__(FlowMatchingTrainer)
    trainer.model, trainer.device = model, device
    trainer.noise = torch.load(run_dir / 'validation_noise.pt', map_location=device, weights_only=True)
    trainer.val_loader = DataLoader(dataset, batch_size=len(ids), shuffle=False)
    trainer.fixed_batch = batch_to_device(next(iter(trainer.val_loader)), device)
    if trainer.fixed_batch['sample_id'] != ids:
        raise ValueError('Saved Phase 7 validation observations do not match current cache')
    measured = {'val/fm_loss': trainer.validate(), **trainer.diagnostics()}
    errors = {key: abs(value - previous[key]) for key, value in measured.items()}
    if max(errors.values()) > 1e-5:
        raise ValueError(f'Phase 7 replay mismatch (wrong checkpoint/config?): {errors}')
    raw = model.flow_head.sample(trainer.condition(trainer.fixed_batch), 8, 4, trainer.noise)
    detailed = distribution_metrics(raw, trainer.fixed_batch['flow_target_params'],
                                     trainer.fixed_batch['flow_target_valid_mask'], model.state_transform)
    return {'recorded': {key: previous[key] for key in measured}, 'reproduced': measured,
            'max_absolute_error': max(errors.values()),
            'distribution_diagnostics_K8': detailed,
            'note': 'K=8 saved validation noise, before any Phase 7.5 optimizer updates'}


@torch.no_grad()
def aero_cost_diagnostics(model, datasets, cache_dir):
    # Load ESDF only for this diagnostic, reusing the unmodified target evaluator.
    from data_process.build_flow_targets import AeroCandidateEvaluator
    from loss.loss_function import YOPOLoss
    keys = {(e, s) for dataset in datasets.values() for e, s, _ in dataset.index}
    objective = YOPOLoss(map_keys=keys)
    # Evaluate each candidate slot as one original 15-primitive AERO group.
    # SafetyLoss's local ESDF cropping can depend on batching context.
    evaluator = AeroCandidateEvaluator(objective, 1)
    model_device = next(model.parameters()).device
    results = {}
    for split, dataset in datasets.items():
        aero, costs, cached_costs, masks, components = [], [], [], [], []
        recheck_errors, component_errors = [], []
        discrepancies = []
        for i in range(len(dataset)):
            sample = dataset.get_observation(i)
            depth = torch.as_tensor(sample[0], device=model_device)[None]
            obs = torch.as_tensor(sample[3], device=model_device)[None]
            prepared = model.state_transform.prepare_input(model.state_transform.normalize_obs(obs.clone()))
            prediction, _ = model.forward_baseline(depth, prepared)
            params = prediction[0].flatten(1).transpose(0, 1)[:, None].to(objective.device)
            baseline_cost, _, baseline_valid, _ = evaluator(params, sample)
            with np.load(Path(cache_dir) / split / f'{dataset.sample_id(i)}.npz', allow_pickle=False) as archive:
                target = torch.as_tensor(archive['target_params'], device=objective.device)
                mask = torch.as_tensor(archive['valid_mask'], device=objective.device)
                cached_cost = torch.as_tensor(archive['target_total_cost'], device=objective.device)
                cached_components = torch.as_tensor(archive['target_costs'], device=objective.device)
            recalculated, _, target_valid, _ = evaluator(target, sample)
            if not target_valid[mask].all() or not baseline_valid.all():
                raise ValueError('Non-finite original AERO trajectory evaluation')
            recheck_errors.append((recalculated.sum(-1)[mask] - cached_cost[mask]).abs().max().item())
            component_errors.append((recalculated[mask] - cached_components[mask]).abs().amax(0).cpu())
            discrepancies.append({'sample_id': dataset.sample_id(i), 'max_total_absolute_error': recheck_errors[-1],
                                  'max_component_error_safe_smooth_goal': component_errors[-1].tolist()})
            aero.append(baseline_cost[:, 0].sum(-1).cpu())
            components.append(baseline_cost[:, 0].cpu())
            costs.append(recalculated.sum(-1).cpu())
            cached_costs.append(cached_cost.cpu())
            masks.append(mask.cpu())
            print(f'Cost diagnostic {split} {i+1}/{len(dataset)}', flush=True)
        result = compare_aero_target_costs(torch.stack(aero), torch.stack(costs), torch.stack(masks))
        result['cache_cost_recheck_max_abs_error'] = max(recheck_errors)
        result['cache_comparison'] = compare_aero_target_costs(torch.stack(aero), torch.stack(cached_costs),
                                                              torch.stack(masks))
        result['cache_recheck_by_observation'] = discrepancies
        result['cost_evaluation_context'] = 'Recomputed AERO and targets with chunk_size=1 (15 primitives per original group)'
        result['AERO_component_means_safe_smooth_goal'] = torch.stack(components).mean(dim=(0, 1)).tolist()
        results[split] = result
    return results


def frozen_state_hash(model):
    digest = hashlib.sha256()
    for name, value in model.state_dict().items():
        if not name.startswith('flow_head.'):
            digest.update(name.encode())
            digest.update(value.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


@torch.no_grad()
def fixed_fm_loss(model, condition, batch, seed):
    generator = torch.Generator(device=condition.device).manual_seed(seed)
    loss, _ = flow_matching_loss(model.flow_head, condition, batch, generator)
    return None if loss is None else loss.item()


def tiny_overfit(model, batches, conditions, noises, initial_checkpoint, output,
                 max_updates, eval_interval, batch_size, seed):
    """Reuse L_FM exactly. Cached fixed conditions are valid because representation is frozen."""
    report = freeze_for_flow_training(model)
    write_json(output / 'tiny_parameters.json', report)
    before = frozen_state_hash(model)
    optimizer = torch.optim.Adam(model.flow_head.parameters(), lr=float(cfg['flow']['learning_rate']))
    if 'optimizer' in initial_checkpoint:
        optimizer.load_state_dict(initial_checkpoint['optimizer'])
    train = batches['train']
    if not train['flow_primitive_valid'].any():
        raise ValueError('Tiny training set has no valid primitive; no optimizer steps possible')
    generator = torch.Generator(device=conditions['train'].device).manual_seed(seed + 1)
    order_generator = torch.Generator().manual_seed(seed + 2)
    loss_history, window = [], []
    step, skipped = 0, 0
    records = []

    def evaluate(update):
        record = {'update': update, 'train/fm_loss': loss_history[-1] if loss_history else None,
                  'train/fm_loss_smoothed': sum(window)/len(window) if window else None,
                  'smoothed_window_batches': len(window), 'skipped_batches': skipped}
        for split, batch in batches.items():
            with torch.no_grad():
                raw = model.flow_head.sample(conditions[split], 32, 4, noises[split])
                diagnostic = distribution_metrics(raw, batch['flow_target_params'],
                                                    batch['flow_target_valid_mask'], model.state_transform)
            record[split] = {**diagnostic['summary'],
                             'fixed_fm_loss': fixed_fm_loss(model, conditions[split], batch, seed + 3)}
            write_json(output / f'tiny_{update:06d}_{split}.json', diagnostic)
        records.append(record)
        with (output / 'tiny_metrics.jsonl').open('a') as stream:
            stream.write(json.dumps(record, allow_nan=False) + '\n')
        print(json.dumps(record, allow_nan=False), flush=True)
        torch.save({'flow_head': model.flow_head.state_dict(), 'optimizer': optimizer.state_dict(),
                    'update': update}, output / f'tiny_{update:06d}.pt')

    evaluate(0)
    while step < max_updates:
        permutation = torch.randperm(len(train['depth']), generator=order_generator)
        for indices in permutation.split(batch_size):
            if step >= max_updates:
                break
            indices = indices.to(conditions['train'].device)
            batch = {key: value[indices] for key, value in train.items() if isinstance(value, torch.Tensor)}
            optimizer.zero_grad(set_to_none=True)
            loss, _ = flow_matching_loss(model.flow_head, conditions['train'][indices], batch, generator)
            if loss is None:
                skipped += 1
                continue
            loss.backward()
            grads = [p.grad for p in model.flow_head.parameters() if p.grad is not None]
            if not grads or not all(torch.isfinite(g).all() for g in grads):
                raise FloatingPointError('Non-finite tiny-overfit gradient')
            optimizer.step()
            step += 1
            loss_history.append(loss.item())
            window.append(loss.item())
            if step % eval_interval == 0 or step == max_updates:
                evaluate(step)
                window.clear()
    after = frozen_state_hash(model)
    if before != after:
        raise AssertionError('Frozen AERO/CostHead state changed')
    write_json(output / 'tiny_training.json', {'max_updates': max_updates, 'actual_updates': step,
               'eval_interval': eval_interval, 'batch_size': batch_size, 'seed': seed,
               'optimizer': 'Adam, flow_head only', 'learning_rates': [g['lr'] for g in optimizer.param_groups],
               'restored_optimizer': 'optimizer' in initial_checkpoint,
               'frozen_state_before': before, 'frozen_state_after': after, 'loss_history': loss_history})
    return records


@torch.no_grad()
def plot_terminal_sets(model, batch, condition, noise, path, primitives=(0, 7, 14)):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    raw = model.flow_head.sample(condition[:1], 32, 4, noise[:1])
    flow = model.state_transform.pred_to_endstate_flow(raw.clamp(-1, 1))[0, ..., :3].cpu()
    target = model.state_transform.pred_to_endstate_flow(batch['flow_target_params'][:1])[0, ..., :3].cpu()
    mask = batch['flow_target_valid_mask'][0].cpu()
    anchors = model.state_transform.lattice_primitive.getStateLattice().flip(0).cpu()
    fig = plt.figure(figsize=(15, 5))
    for column, primitive in enumerate(primitives, 1):
        ax = fig.add_subplot(1, len(primitives), column, projection='3d')
        t, f, a = target[primitive][mask[primitive]], flow[primitive], anchors[primitive]
        ax.scatter(*t.T, c='#ca3245', marker='x', s=55, label='Selected targets')
        ax.scatter(*f.T, facecolors='none', edgecolors='#1676ad', s=30, label='Flow K=32')
        ax.scatter(*a, c='black', marker='^', s=70, label='Primitive anchor')
        ax.set(xlabel='Body x (m)', ylabel='Body y (m)', zlabel='Body z (m)',
               title=f'Grid primitive {primitive} / lattice {14-primitive}')
        # Fixed physical limits make before/after figures directly comparable.
        ax.set_xlim(0, 10)
        ax.set_ylim(-9, 9)
        ax.set_zlim(-7, 7)
        ax.legend(fontsize=8, loc='upper left')
    fig.suptitle(f"{path.stem}: observation {batch['sample_id'][0]}", fontsize=11)
    fig.subplots_adjust(left=.02, right=.96, bottom=.1, top=.88, wspace=.2)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_diagnostic_summary(sweep, records, path):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    reference = sweep['val']['4']
    x = np.arange(9)
    for delta, field, color, label in ((-.25, 'target', '#ca3245', 'Target boundary'),
                                        (0, 'raw', '#1676ad', 'Raw outside [-1,1]'),
                                        (.25, 'post', '#228553', 'Post boundary')):
        metric = 'out_of_range_ratio' if field == 'raw' else 'boundary_ratio'
        axes[0].bar(x+delta, np.array(reference[field]['per_dimension'][metric])*100, width=.25,
                    color=color, label=label)
    axes[0].set_xticks(x, DIMENSIONS, rotation=60)
    axes[0].set(ylabel='Percent', title='Phase 7 checkpoint: val, K=32')
    axes[0].legend(fontsize=8)
    for key, label in (('D_FT_norm', 'Flow -> target'), ('D_TF_norm', 'Target -> flow')):
        axes[1].plot([4, 8, 16], [sweep['val'][str(s)]['summary'][key] for s in (4, 8, 16)],
                     marker='o', label=label)
    axes[1].set(xlabel='Euler steps', ylabel='Normalized 9D distance', title='Same noise and weights')
    axes[1].legend(fontsize=8)
    if records:
        for key in ('D_FT_norm', 'D_TF_norm', 'D_sym_norm'):
            axes[2].plot([r['update'] for r in records], [r['train'][key] for r in records], marker='o', label=key)
        axes[2].legend(fontsize=8)
    axes[2].set(xlabel='Additional tiny updates', ylabel='Normalized 9D distance', title='Fixed training diagnostic set')
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--aero_checkpoint', type=Path, required=True)
    parser.add_argument('--flow_checkpoint', type=Path, required=True)
    parser.add_argument('--cache_dir', type=Path, default=ROOT / 'flow_targets')
    parser.add_argument('--output_dir', type=Path, default=ROOT / 'outputs/flow_phase7_5')
    parser.add_argument('--phase7_run_dir', type=Path, help='Replay original K=8 metrics before diagnostics')
    parser.add_argument('--device', choices=('auto', 'cpu', 'cuda'), default='auto')
    parser.add_argument('--seed', type=int, default=75)
    parser.add_argument('--tiny_overfit', action='store_true')
    parser.add_argument('--max_updates', type=int, default=20)
    parser.add_argument('--eval_interval', type=int, default=10)
    parser.add_argument('--batch_size', type=int, default=2)
    args = parser.parse_args()
    if min(args.max_updates, args.eval_interval, args.batch_size) < 1:
        parser.error('max_updates, eval_interval, batch_size must be positive')
    device_name = ('cuda' if torch.cuda.is_available() else 'cpu') if args.device == 'auto' else args.device
    if device_name == 'cuda' and not torch.cuda.is_available():
        parser.error('CUDA requested but unavailable')
    device = torch.device(device_name)
    torch.set_num_threads(2)
    torch.manual_seed(args.seed)
    if device.type == 'cuda':
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
    if device.type == 'cpu' and args.tiny_overfit:
        warnings.warn('CPU tiny run is a functional smoke test, not evidence of completed overfitting')
    metadata = read_metadata(args.cache_dir)
    if file_hash(args.aero_checkpoint) != metadata['checkpoint_sha256']:
        raise ValueError('AERO checkpoint must match target cache')
    hashes_before = protected_hashes(args.cache_dir)
    model = load_aero_checkpoint(args.aero_checkpoint, device, True).eval()
    checkpoint = load_flow_artifact(args.flow_checkpoint, device)
    args.output_dir.mkdir(parents=True, exist_ok=False)
    model.flow_head.load_state_dict(checkpoint['flow_head'], strict=True)
    datasets, batches, conditions = load_fixed_sets(model, args.cache_dir, metadata, device)
    if args.phase7_run_dir:
        replay = reproduce_phase7(model, datasets['val'], args.phase7_run_dir, device)
        write_json(args.output_dir / 'phase7_reproduction.json', replay)
        print('Phase 7 replay:', replay, flush=True)
    noises = {split: fixed_diagnostic_noise(batch['sample_id'], args.seed, device) for split, batch in batches.items()}
    torch.save({split: n.cpu() for split, n in noises.items()}, args.output_dir / 'diagnostic_noise.pt')
    write_json(args.output_dir / 'experiment.json', {
        'arguments': {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        'torch_version': str(torch.__version__), 'device': str(device), 'K_diag': 32,
        'source_flow_checkpoint_sha256': file_hash(args.flow_checkpoint),
        'source_aero_checkpoint_sha256': file_hash(args.aero_checkpoint),
        'sample_ids': {split: batch['sample_id'] for split, batch in batches.items()},
        'aggregation': 'Equal group mean for nearest distances and pair diversity; unweighted selected target set',
        'boundary_aggregation': 'Unweighted pooled valid target points; raw/post over eligible primitive samples',
        'valid_definition': 'Numerically valid selected targets; not a collision-free or feasible label'})
    sweep = {split: euler_diagnostic_sweep(model, conditions[split], batch['flow_target_params'],
                                           batch['flow_target_valid_mask'], noises[split])
             for split, batch in batches.items()}
    write_json(args.output_dir / 'euler_sweep_before.json', sweep)
    for split in batches:
        print(split, {s: data['summary'] for s, data in sweep[split].items()}, flush=True)
        plot_terminal_sets(model, batches[split], conditions[split], noises[split],
                           args.output_dir / f'{split}_before.png')
    costs = aero_cost_diagnostics(model, datasets, args.cache_dir)
    write_json(args.output_dir / 'aero_target_costs.json', costs)
    print('AERO vs targets:', {split: data['summary'] for split, data in costs.items()}, flush=True)
    records = []
    if args.tiny_overfit:
        records = tiny_overfit(model, batches, conditions, noises, checkpoint, args.output_dir,
                               args.max_updates, args.eval_interval, args.batch_size, args.seed)
        after = {split: euler_diagnostic_sweep(model, conditions[split], batch['flow_target_params'],
                                               batch['flow_target_valid_mask'], noises[split])
                 for split, batch in batches.items()}
        write_json(args.output_dir / 'euler_sweep_after.json', after)
        for split in batches:
            plot_terminal_sets(model, batches[split], conditions[split], noises[split],
                               args.output_dir / f'{split}_after.png')
    plot_diagnostic_summary(sweep, records, args.output_dir / 'diagnostic_summary.png')
    hashes_after = protected_hashes(args.cache_dir)
    if hashes_after != hashes_before:
        raise AssertionError('Protected source/config/cache changed during diagnostics')
    write_json(args.output_dir / 'unchanged_inputs.json', {'unchanged': True, 'sha256': hashes_after})


if __name__ == '__main__':
    main()
