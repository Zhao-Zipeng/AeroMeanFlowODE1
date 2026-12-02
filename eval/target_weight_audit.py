"""Audit cached Flow target weights without changing cache or training behavior."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from ruamel.yaml import YAML


ROOT = Path(__file__).resolve().parents[1]


def _mean(values):
    return float(np.mean(values))


def _median(values):
    return float(np.median(values))


def _sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _weight_metrics(weights, costs, positions, aero_cost):
    pair_distance = np.linalg.norm(positions[:, None] - positions[None, :], axis=-1)
    pair_mass = weights[:, None] * weights[None, :]
    sum_squares = float(np.dot(weights, weights))
    diversity = float(np.sum(pair_mass * pair_distance))
    nonidentical_mass = 1.0 - sum_squares
    return {
        'J_expected': float(np.dot(weights, costs)),
        'P_worse': float(weights[costs > aero_cost].sum()),
        'P_better': float(weights[costs < aero_cost].sum()),
        'P_equal': float(weights[costs == aero_cost].sum()),
        'N_eff': 1.0 / sum_squares,
        'weight_entropy_nats': float(-np.sum(weights * np.log(weights))),
        'max_target_weight': float(weights.max()),
        'weighted_target_terminal_position_diversity_m': diversity,
        'conditional_nonidentical_target_diversity_m': (
            diversity / nonidentical_mass if nonidentical_mass > 0 else 0.0),
    }


def _softmax_weights(costs, temperature, uniform_mix):
    logits = -(costs - costs.min()) / temperature
    probabilities = np.exp(logits - logits.max())
    probabilities /= probabilities.sum()
    return (1.0 - uniform_mix) * probabilities + uniform_mix / len(costs)


def _neff_histogram(values):
    edges = np.array([1., 2., 3., 4., 5., 6., 7., 8. + 1e-9])
    counts, _ = np.histogram(values, bins=edges)
    total = len(values)
    return {
        f'[{int(low)},{int(high)})' if high < 8 else '[7,8]': {
            'count': int(count), 'percentage': 100.0 * int(count) / total}
        for low, high, count in zip(edges[:-1], edges[1:], counts)
    }


def _summarize(groups, prefix=''):
    key = lambda name: prefix + name
    gains = np.array([row['J_AERO'] - row[key('J_expected')] for row in groups])
    p_worse = np.array([row[key('P_worse')] for row in groups])
    p_better = np.array([row[key('P_better')] for row in groups])
    neff = np.array([row[key('N_eff')] for row in groups])
    return {
        'groups': len(groups),
        'mean_J_AERO': _mean([row['J_AERO'] for row in groups]),
        'mean_J_expected': _mean([row[key('J_expected')] for row in groups]),
        'mean_expected_gain': _mean(gains),
        'median_expected_gain': _median(gains),
        'percentage_J_expected_better_than_AERO': 100.0 * _mean(gains > 0),
        'mean_P_worse': _mean(p_worse),
        'median_P_worse': _median(p_worse),
        'mean_P_better': _mean(p_better),
        'mean_N_eff': _mean(neff),
        'median_N_eff': _median(neff),
        'N_eff_histogram': _neff_histogram(neff),
        'mean_max_target_weight': _mean([row[key('max_target_weight')] for row in groups]),
        'mean_weight_entropy_nats': _mean([row[key('weight_entropy_nats')] for row in groups]),
        'mean_weighted_target_terminal_position_diversity_m': _mean(
            [row[key('weighted_target_terminal_position_diversity_m')] for row in groups]),
        'mean_conditional_nonidentical_target_diversity_m': _mean(
            [row[key('conditional_nonidentical_target_diversity_m')] for row in groups]),
    }


def audit_split(cache_dir, sample_ids, cost_diagnostic, uniform_mix):
    aero_lookup = {
        tuple(index): float(row[0])
        for index, row in zip(cost_diagnostic['group_indices'], cost_diagnostic['per_group'])
    }
    groups = []
    sensitivity_settings = [(0.50, 0.20), (0.50, 0.00), (0.50, 0.05),
                            (0.25, 0.00), (0.25, 0.05), (0.10, 0.00), (0.10, 0.05)]
    sensitivity_rows = {f'T={t:.2f},mix={m:.2f}': [] for t, m in sensitivity_settings}
    max_weight_reconstruction_error = 0.0
    unweighted_diversities = []
    for observation, sample_id in enumerate(sample_ids):
        path = Path(cache_dir) / f'{sample_id}.npz'
        with np.load(path, allow_pickle=False) as archive:
            data = dict(archive)
        for primitive in range(15):
            mask = data['valid_mask'][primitive]
            if not mask.any():
                continue
            weights = data['target_weights'][primitive, mask].astype(np.float64)
            costs = data['target_total_cost'][primitive, mask].astype(np.float64)
            # descriptor[3:6] is terminal position relative to the observation position.
            positions = data['target_descriptor'][primitive, mask, 3:6].astype(np.float64)
            aero_cost = aero_lookup[(observation, primitive)]
            reconstructed = _softmax_weights(costs, 0.50, uniform_mix)
            max_weight_reconstruction_error = max(
                max_weight_reconstruction_error, float(np.max(np.abs(reconstructed - weights))))
            base_weights = (weights - uniform_mix / len(weights)) / (1.0 - uniform_mix)
            base_weights = np.clip(base_weights, 0.0, None)
            base_weights /= base_weights.sum()
            actual = _weight_metrics(weights, costs, positions, aero_cost)
            no_uniform = _weight_metrics(base_weights, costs, positions, aero_cost)
            pair_distance = np.linalg.norm(positions[:, None] - positions[None, :], axis=-1)
            off_diagonal = ~np.eye(len(weights), dtype=bool)
            unweighted_diversity = float(pair_distance[off_diagonal].mean())
            unweighted_diversities.append(unweighted_diversity)
            row = {
                'sample_id': sample_id,
                'observation_index': observation,
                'primitive_index': primitive,
                'valid_targets': int(mask.sum()),
                'J_AERO': aero_cost,
                'best_target_cost': float(costs.min()),
                **actual,
                **{f'no_uniform_{key}': value for key, value in no_uniform.items()},
                'uniform_component_P_worse': uniform_mix * float(np.mean(costs > aero_cost)),
                'uniform_component_P_better': uniform_mix * float(np.mean(costs < aero_cost)),
                'uniform_discrete_target_diversity_m': (
                    unweighted_diversity * (len(weights) - 1) / len(weights)),
            }
            groups.append(row)
            for temperature, mix in sensitivity_settings:
                metrics = _weight_metrics(_softmax_weights(costs, temperature, mix), costs,
                                          positions, aero_cost)
                sensitivity_rows[f'T={temperature:.2f},mix={mix:.2f}'].append(
                    {'J_AERO': aero_cost, **metrics})
    if not groups:
        raise ValueError(f'No valid target groups in {cache_dir}')
    summary = _summarize(groups)
    summary['mean_best_target_cost'] = _mean([row['best_target_cost'] for row in groups])
    summary['percentage_best_target_better_than_AERO'] = 100.0 * _mean(
        [row['best_target_cost'] < row['J_AERO'] for row in groups])
    summary['mean_unweighted_off_diagonal_target_diversity_m'] = _mean(unweighted_diversities)
    summary['mean_uniform_discrete_target_diversity_m'] = _mean(
        [row['uniform_discrete_target_diversity_m'] for row in groups])
    counterfactual = _summarize(groups, 'no_uniform_')
    attribution = {
        'mean_J_expected_increase_from_uniform_mix': (
            summary['mean_J_expected'] - counterfactual['mean_J_expected']),
        'mean_P_worse_increase_from_uniform_mix': (
            summary['mean_P_worse'] - counterfactual['mean_P_worse']),
        'mean_N_eff_increase_from_uniform_mix': summary['mean_N_eff'] - counterfactual['mean_N_eff'],
        'mean_diversity_increase_from_uniform_mix_m': (
            summary['mean_weighted_target_terminal_position_diversity_m']
            - counterfactual['mean_weighted_target_terminal_position_diversity_m']),
        'mean_absolute_probability_from_uniform_component_to_worse_targets': _mean(
            [row['uniform_component_P_worse'] for row in groups]),
        'mean_absolute_probability_from_uniform_component_to_better_targets': _mean(
            [row['uniform_component_P_better'] for row in groups]),
    }
    sensitivity = {}
    for name, rows in sensitivity_rows.items():
        data = _summarize(rows)
        sensitivity[name] = {key: data[key] for key in (
            'mean_J_expected', 'mean_expected_gain', 'percentage_J_expected_better_than_AERO',
            'mean_P_worse', 'mean_N_eff', 'mean_weighted_target_terminal_position_diversity_m')}
    return {
        'summary': summary,
        'no_uniform_mix_counterfactual': counterfactual,
        'uniform_mix_attribution': attribution,
        'temperature_mix_sensitivity': sensitivity,
        'max_cached_weight_reconstruction_error': max_weight_reconstruction_error,
        'per_group': groups,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cache_dir', type=Path, default=ROOT / 'flow_targets')
    parser.add_argument('--phase7_5_run_dir', type=Path,
                        default=ROOT / 'outputs/flow_phase7_5_gpu1000')
    parser.add_argument('--output_dir', type=Path, default=ROOT / 'outputs/flow_phase7_6')
    args = parser.parse_args()

    with (args.cache_dir / 'metadata.yaml').open() as stream:
        metadata = YAML(typ='safe').load(stream)
    costs = json.loads((args.phase7_5_run_dir / 'aero_target_costs.json').read_text())
    experiment = json.loads((args.phase7_5_run_dir / 'experiment.json').read_text())
    records = [json.loads(line) for line in
               (args.phase7_5_run_dir / 'tiny_metrics.jsonl').read_text().splitlines()]
    flow_record = next((row for row in records if row['update'] == 1000), None)
    if flow_record is None:
        raise ValueError('GPU tiny-overfit run has no update=1000 diagnostic')
    if experiment['sample_ids'] != metadata['splits']:
        raise ValueError('Phase 7.5 diagnostic observations do not match target cache manifest')
    uniform_mix = float(metadata['flow_target']['uniform_mix'])
    result = {
        'sources': {
            'target_cache': str(args.cache_dir.resolve()),
            'phase7_5_run': str(args.phase7_5_run_dir.resolve()),
            'flow_checkpoint': str((args.phase7_5_run_dir / 'tiny_001000.pt').resolve()),
            'flow_checkpoint_sha256': _sha256(args.phase7_5_run_dir / 'tiny_001000.pt'),
            'flow_update': 1000,
            'flow_K': 32,
            'flow_Euler_steps': 4,
            'target_temperature': float(metadata['flow_target']['target_temperature']),
            'uniform_mix': uniform_mix,
            'cost_contract': ('J_AERO is the GPU Phase 7.5 chunk_size=1 reevaluation; target J and '
                              'weights are the unchanged cache-generation values.'),
            'diversity_contract': ('Target diversity is sum_{i!=j} w_i w_j ||p_i-p_j|| using '
                                   'cached physical terminal positions; groups are equally averaged.'),
        }
    }
    for split in ('train', 'val'):
        result[split] = audit_split(args.cache_dir / split, metadata['splits'][split],
                                    costs[split], uniform_mix)
        summary = result[split]['summary']
        flow_diversity = float(flow_record[split]['flow_diversity'])
        weighted_diversity = summary['mean_weighted_target_terminal_position_diversity_m']
        unweighted_diversity = summary['mean_unweighted_off_diagonal_target_diversity_m']
        uniform_discrete_diversity = summary['mean_uniform_discrete_target_diversity_m']
        saved_unweighted = float(flow_record[split]['target_diversity'])
        if abs(unweighted_diversity - saved_unweighted) > 1e-5:
            raise ValueError('Cached terminal-position diversity does not reproduce Phase 7.5')
        total_drop = unweighted_diversity - flow_diversity
        weight_effect = unweighted_diversity - weighted_diversity
        result[split]['flow_diversity_comparison'] = {
            'unweighted_target_diversity_m': unweighted_diversity,
            'uniform_discrete_target_diversity_m': uniform_discrete_diversity,
            'weighted_target_diversity_m': weighted_diversity,
            'conditional_nonidentical_weighted_target_diversity_m': summary[
                'mean_conditional_nonidentical_target_diversity_m'],
            'GPU_1000_update_Flow_diversity_m': flow_diversity,
            'Flow_over_weighted_target_ratio': flow_diversity / weighted_diversity,
            'drop_from_unweighted_target_to_Flow_m': total_drop,
            'drop_from_discrete_self_repeat_m': unweighted_diversity - uniform_discrete_diversity,
            'drop_from_nonuniform_weight_concentration_m': (
                uniform_discrete_diversity - weighted_diversity),
            'total_drop_from_teacher_probability_law_m': weight_effect,
            'residual_Flow_below_weighted_teacher_m': weighted_diversity - flow_diversity,
            'teacher_probability_share_of_total_diversity_drop': weight_effect / total_drop,
            'nonuniform_weight_share_of_total_diversity_drop': (
                uniform_discrete_diversity - weighted_diversity) / total_drop,
        }

    args.output_dir.mkdir(parents=True, exist_ok=True)
    output = args.output_dir / 'target_weight_audit.json'
    output.write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
    print(json.dumps({split: {'summary': result[split]['summary'],
                             'uniform_mix_attribution': result[split]['uniform_mix_attribution'],
                             'flow_diversity_comparison': result[split]['flow_diversity_comparison']}
                      for split in ('train', 'val')}, indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
