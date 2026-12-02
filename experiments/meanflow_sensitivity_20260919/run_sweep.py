"""Validate/print a 9-run MeanFlow sensitivity sweep; --run executes sequentially."""
import argparse
from datetime import datetime
from pathlib import Path
import shlex
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from config.aero_flow_config import AeroFlowConfig
from train_aero_flow import parser as training_parser


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', action='store_true', help='Actually train the selected experiments')
    parser.add_argument('--only', nargs='+', help='Run IDs, e.g. t0_lr2e-4 t10_lr1e-4')
    parser.add_argument('--epochs', type=int, default=5)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--wandb-mode', choices=['offline', 'online', 'disabled'], default='offline')
    parser.add_argument('--tag', default=datetime.now().strftime('%Y%m%d_%H%M%S'),
                        help='Directory suffix; use a new value for each fresh sweep')
    args = parser.parse_args()
    if not args.tag or any(c not in 'abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-' for c in args.tag):
        parser.error('--tag must contain only letters, digits, underscores or hyphens')
    jobs = [(f't{t}_lr{label}', t, lr) for t in (0, 10, 20)
            for label, lr in [('2e-4', 2e-4), ('1e-4', 1e-4), ('5e-5', 5e-5)]]
    if args.only:
        unknown = set(args.only) - {name for name, _, _ in jobs}
        if unknown:
            parser.error(f'Unknown run IDs: {sorted(unknown)}')
        jobs = [job for job in jobs if job[0] in args.only]
    prepared = []
    for name, steps, lr in jobs:
        run_dir = ROOT / 'saved' / f'meanflow_sensitivity_{args.tag}' / name
        command = [sys.executable, str(ROOT / 'train_aero_flow.py'),
                   '--config', str(ROOT / 'config/aero_meanflow.yaml'),
                   '--method', 'meanflow', '--initialization', 'aero_only',
                   '--init-checkpoint', 'null', '--flow-checkpoint', 'null',
                   '--meanflow-time-steps', str(steps), '--student-lr', str(lr),
                   '--lambda-mf', '1', '--trajectory-weight', '1', '--score-weight', '1',
                   '--backbone-mode', 'full', '--backbone-lr', '0.00001',
                   '--k-train', '8', '--k-eval', '8', '--batch-size', '64',
                   '--meanflow-adaptive-power', '0.2', '--meanflow-epsilon', '0.0001',
                   '--epochs', str(args.epochs), '--max-updates', '0',
                   '--seed', str(args.seed), '--device', args.device,
                   '--run-dir', str(run_dir), '--wandb-mode', args.wandb_mode,
                   '--wandb-group', f'meanflow_sensitivity_{args.tag}', '--wandb-run-name', name]
        parsed = training_parser().parse_args(command[2:])
        overrides = {k: v for k, v in vars(parsed).items() if k not in ('config', 'resume', 'check_config')}
        AeroFlowConfig.from_yaml(parsed.config, overrides=overrides)
        if args.run and run_dir.exists():
            parser.error(f'Run directory already exists: {run_dir}; choose a new --tag or select unstarted jobs')
        prepared.append((name, command))
    print(f'{len(prepared)} configurations validated. Python: {sys.executable}', flush=True)
    for name, command in prepared:
        print(f'\n{name}\n{shlex.join(command)}', flush=True)
        if args.run:
            subprocess.run(command, cwd=ROOT, check=True)
    if not args.run:
        print('\nNo training started. Add --run to execute these jobs sequentially.')


if __name__ == '__main__':
    main()
