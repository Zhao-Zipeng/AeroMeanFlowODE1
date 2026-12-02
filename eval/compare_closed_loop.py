#!/usr/bin/env python3
"""Paired comparison of baseline AERO and AERO Flow closed-loop trials."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np


KEY = ('scene', 'map_index', 'trial_id')
METRICS = {
    'success': 'higher',
    'reached_goal': 'higher',
    'collision_detected': 'lower',
    'oi_m': 'higher',
    'average_jerk_mps3': 'lower',
    'trajectory_length_m': 'lower',
    'trajectory_time_s': 'lower',
    'time_to_success_s': 'lower',
    'average_speed_mps': 'diagnostic',
}


def _read(path):
    with path.open(newline='', encoding='utf-8') as stream:
        rows = list(csv.DictReader(stream))
    return {tuple(row[name] for name in KEY): row for row in rows}


def _number(row, name):
    value = row.get(name)
    if value in (None, '', 'None', 'nan'):
        return None
    value = float(value)
    return value if np.isfinite(value) else None


def _paired_metric(baseline, flow, name, rng, samples):
    pairs = [(_number(baseline[key], name), _number(flow[key], name))
             for key in sorted(baseline)]
    pairs = np.asarray([(left, right) for left, right in pairs
                        if left is not None and right is not None], dtype=np.float64)
    if not len(pairs):
        return {'count': 0, 'baseline_mean': None, 'flow_mean': None,
                'delta_flow_minus_baseline': None, 'ci95': [None, None]}
    delta = pairs[:, 1] - pairs[:, 0]
    indices = rng.integers(0, len(delta), size=(samples, len(delta)))
    bootstrap = delta[indices].mean(1)
    return {
        'count': int(len(delta)),
        'baseline_mean': float(pairs[:, 0].mean()),
        'flow_mean': float(pairs[:, 1].mean()),
        'delta_flow_minus_baseline': float(delta.mean()),
        'ci95': [float(np.quantile(bootstrap, .025)),
                 float(np.quantile(bootstrap, .975))],
        'preferred_direction': METRICS[name],
    }


def compare(baseline_path, flow_path, bootstrap_samples=10000, seed=11):
    baseline = _read(Path(baseline_path))
    flow = _read(Path(flow_path))
    if set(baseline) != set(flow):
        missing_flow = sorted(set(baseline) - set(flow))
        missing_baseline = sorted(set(flow) - set(baseline))
        raise ValueError(
            f'Closed-loop plans are not paired; missing_flow={missing_flow[:5]}, '
            f'missing_baseline={missing_baseline[:5]}')
    if not baseline:
        raise ValueError('No paired closed-loop trials found')
    rng = np.random.default_rng(seed)
    metrics = {name: _paired_metric(
        baseline, flow, name, rng, bootstrap_samples) for name in METRICS}
    safety_gate = (
        metrics['collision_detected']['delta_flow_minus_baseline'] <= 0
        and metrics['success']['delta_flow_minus_baseline'] >= 0
        and metrics['oi_m']['delta_flow_minus_baseline'] >= 0
    )
    return {
        'paired_trials': len(baseline),
        'baseline': str(Path(baseline_path).resolve()),
        'flow': str(Path(flow_path).resolve()),
        'bootstrap_samples': bootstrap_samples,
        'metrics': metrics,
        'strict_safety_gate': {
            'pass': bool(safety_gate),
            'definition': 'collision delta <= 0, success delta >= 0, mean OI delta >= 0',
        },
    }


def write_report(path, result):
    lines = [
        '# AERO Flow Closed-loop Comparison', '',
        f"Paired trials: {result['paired_trials']}", '',
        '| Metric | Baseline | Flow | Flow - baseline | 95% paired bootstrap CI | Direction |',
        '| --- | ---: | ---: | ---: | ---: | --- |',
    ]
    for name, metric in result['metrics'].items():
        if metric['count'] == 0:
            lines.append(f'| {name} | N/A | N/A | N/A | N/A | {METRICS[name]} |')
            continue
        lines.append(
            f"| {name} | {metric['baseline_mean']:.6f} | {metric['flow_mean']:.6f} | "
            f"{metric['delta_flow_minus_baseline']:.6f} | "
            f"[{metric['ci95'][0]:.6f}, {metric['ci95'][1]:.6f}] | "
            f"{metric['preferred_direction']} |")
    gate = result['strict_safety_gate']
    lines.extend(['', '## Safety Gate', '',
                  f"Pass: **{gate['pass']}**", '', gate['definition'], ''])
    path.write_text('\n'.join(lines), encoding='utf-8')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--baseline', type=Path, required=True,
                        help='baseline benchmark trials.csv')
    parser.add_argument('--flow', type=Path, required=True,
                        help='Flow benchmark trials.csv')
    parser.add_argument('--output-dir', type=Path,
                        default=Path('outputs/flow_closed_loop_comparison'))
    parser.add_argument('--bootstrap-samples', type=int, default=10000)
    parser.add_argument('--seed', type=int, default=11)
    args = parser.parse_args()
    if args.bootstrap_samples < 100:
        raise ValueError('Use at least 100 paired bootstrap samples')
    result = compare(args.baseline, args.flow, args.bootstrap_samples, args.seed)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / 'comparison.json').write_text(
        json.dumps(result, indent=2), encoding='utf-8')
    write_report(args.output_dir / 'comparison.md', result)
    print(json.dumps(result['strict_safety_gate']))


if __name__ == '__main__':
    main()
