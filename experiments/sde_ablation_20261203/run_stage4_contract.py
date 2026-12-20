"""Stage 4 收缩锚点扰动正式对比训练（100 epochs 从零训练）：
串行训练两套 AeroCSDE-MeanFlow（S4 + 统一收缩锚点扰动 + L_diff_off 干净样本隔离）：
1. S4_ode_contract：std=0.3, prob=0.5, decay=0.3（ODE Policy Eq. 7 柔和几何收缩，优先主线）
2. S4_prop41_contract：std=0.3, prob=0.5, decay=0.0（SDE Policy Prop. 4.1 一步强收缩对照）

共享只读 ESDF YOPOLoss 与 Target V2 AeroFlowData，严格保持与 Stage 2 S4_follow5 完全一致的
优化器、数据、批量与评估设置，仅开启收缩锚点扰动对照变量。
"""

import argparse
import gc
import json
import sys
import time
from pathlib import Path
from unittest import mock

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from experiments.sde_ablation_20261203.run_ablation import (
    controllability_probe,
    evaluate_unified_metrics,
    seed_all,
)
from experiments.sde_ablation_20261203.run_stage2 import make_stage2_config
from loss.loss_function import YOPOLoss
from policy.aero_flow_dataset import AeroFlowData
from policy.aero_flow_train import AeroFlowTrainer, require_training_cuda


STAGE4_RUNS = [
    ("S4_ode_contract", "saved/AeroCSDE_ode_decay03_100ep", dict(
        method="sde_meanflow",
        sde_diffusion_mode="learned",
        sde_terminal_mode="jvp",
        sde_beta=0.2,
        lambda_sde_follow=5.0,
        sde_anchor_noise_std=0.3,
        sde_anchor_noise_prob=0.5,
        sde_anchor_decay=0.3,
    )),
    ("S4_prop41_contract", "saved/AeroCSDE_prop41_decay00_100ep", dict(
        method="sde_meanflow",
        sde_diffusion_mode="learned",
        sde_terminal_mode="jvp",
        sde_beta=0.2,
        lambda_sde_follow=5.0,
        sde_anchor_noise_std=0.3,
        sde_anchor_noise_prob=0.5,
        sde_anchor_decay=0.0,
    )),
]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--summary-dir", type=Path,
                        default=ROOT / "outputs" / "sde_experiments" / "stage4_contract_100ep")
    args = parser.parse_args()

    device = require_training_cuda("cuda:0")
    args.summary_dir.mkdir(parents=True, exist_ok=True)

    print(f"=== Stage 4 ({args.epochs} epochs) Loading shared ESDF YOPOLoss and AeroFlowData ===", flush=True)
    yopo_loss = YOPOLoss()
    init_cfg = make_stage2_config(
        args.summary_dir / "_init", {"method": "meanflow"}, args.epochs, args.seed)
    shared_data = AeroFlowData(init_cfg)

    results = {}
    summary_path = args.summary_dir / "stage4_summary.json"
    if summary_path.is_file():
        results = json.loads(summary_path.read_text())

    for name, rel_run_dir, overrides in STAGE4_RUNS:
        run_path = ROOT / rel_run_dir
        if (run_path / "final_inference.pt").is_file() and (run_path / "run_summary.json").is_file():
            print(f"[SKIP] {name} already completed at {run_path}", flush=True)
            train_elapsed = json.loads((run_path / "run_summary.json").read_text())["elapsed_seconds"]
        else:
            print(f"\n>>> Starting Stage 4 run: {name} ({args.epochs} epochs) -> {run_path} <<<", flush=True)
            seed_all(args.seed)
            cfg = make_stage2_config(run_path, overrides, args.epochs, args.seed)
            t0 = time.perf_counter()
            trainer = AeroFlowTrainer(cfg, objective=yopo_loss)
            with mock.patch("policy.aero_flow_train.AeroFlowData", return_value=shared_data):
                trainer.train()
            train_elapsed = time.perf_counter() - t0
            del trainer
            gc.collect()
            torch.cuda.empty_cache()

        best_inf = run_path / "best_inference.pt"
        final_inf = run_path / "final_inference.pt"
        run_sum = json.loads((run_path / "run_summary.json").read_text())
        entry = {
            "run_dir": str(run_path),
            "epochs": args.epochs,
            "overrides": overrides,
            "train_elapsed_s": round(train_elapsed, 2),
            "best_val_selected_J_logged": round(float(run_sum["best_selected_true_cost"]), 5),
            "best_stochastic_eval": evaluate_unified_metrics(
                best_inf, shared_data, yopo_loss, device, deterministic_sde=False),
            "best_deterministic_ode_eval": evaluate_unified_metrics(
                best_inf, shared_data, yopo_loss, device, deterministic_sde=True),
            "final_stochastic_eval": evaluate_unified_metrics(
                final_inf, shared_data, yopo_loss, device, deterministic_sde=False),
            "final_deterministic_ode_eval": evaluate_unified_metrics(
                final_inf, shared_data, yopo_loss, device, deterministic_sde=True),
            "controllability": controllability_probe(best_inf, shared_data, device),
        }
        results[name] = entry
        summary_path.write_text(json.dumps(results, indent=2, ensure_ascii=False))
        print(f"<<< Completed {name}: {json.dumps(entry, ensure_ascii=False)} >>>", flush=True)

    print("\n=== Stage 4 All Runs Completed ===", flush=True)


if __name__ == "__main__":
    main()
