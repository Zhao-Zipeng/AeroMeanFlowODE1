"""Stage 2 长程训练入口（100 epochs）：串行训练 S5_follow5_perturb03 与 S4_follow5。

共享只读 ESDF YOPOLoss 与 Target V2 AeroFlowData，严格按照标准 saved/AeroSDE0JVP_1 与
saved/AeroSDEMeanFlow_1 格式保存 best.pt / best_inference.pt / epoch20..100.pth / final.pt，
并在每组完成后自动输出统一 val200（SDE + ODE 零噪声）与横向可控性汇总报告。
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

from config.aero_flow_config import AeroFlowConfig
from experiments.sde_ablation_20261203.run_ablation import (
    controllability_probe,
    evaluate_unified_metrics,
    seed_all,
)
from loss.loss_function import YOPOLoss
from policy.aero_flow_dataset import AeroFlowData
from policy.aero_flow_train import AeroFlowTrainer, require_training_cuda


STAGE2_RUNS = [
    ("S5_follow5_perturb03", "saved/AeroSDE0JVP_stage2_100ep", dict(
        method="sde_meanflow",
        sde_diffusion_mode="learned",
        sde_terminal_mode="zero_jvp",
        sde_beta=0.2,
        lambda_sde_follow=5.0,
        sde_anchor_noise_std=0.3,
    )),
    ("S4_follow5", "saved/AeroSDEMeanFlow_stage2_100ep", dict(
        method="sde_meanflow",
        sde_diffusion_mode="learned",
        sde_terminal_mode="jvp",
        sde_beta=0.2,
        lambda_sde_follow=5.0,
        sde_anchor_noise_std=0.0,
    )),
]


def make_stage2_config(run_dir, overrides, epochs, seed):
    common = dict(
        aero_checkpoint="saved/YopoDROMoE_27/epoch150.pth",
        cache_dir="flow_targets_v2_full",
        diagnostic_dir="outputs/flow_phase7_10B",
        run_dir=str(run_dir),
        device="cuda:0",
        seed=seed,
        epochs=epochs,
        batch_size=64,
        num_workers=4,
        backbone_mode="full",
        backbone_lr=1e-5,
        student_hidden_dim=256,
        student_lr=2e-4,
        k_train=8,
        k_eval=8,
        lambda_mf=0.5,
        lambda_distill=0.0,
        meanflow_time_embed_dim=64,
        meanflow_time_steps=50,
        meanflow_adaptive_power=0.2,
        meanflow_epsilon=1e-4,
        trajectory_weight=1.0,
        trajectory_weighting="harmonic",
        score_weight=1.0,
        lambda_rank=0.1,
        lambda_safe=0.5,
        lambda_safe_rank=0.1,
        tau_plan=0.2,
        tau_rank=0.2,
        tau_safe=0.2,
        sde_hidden_dim=128,
        sde_lookahead_dt=0.10,
        sde_rho=1.0,
        sde_sigma_init=1.0,
        sde_gain_min=0.1,
        sde_gain_max=3.0,
        sde_cost_quantile=0.5,
        sde_cost_drift_weight=0.5,
        sde_cost_diff_weight=0.5,
        lambda_sde_drift=1.0,
        lambda_sde_diff=0.2,
        log_interval=500,
        eval_interval=2500,
        save_interval=10000,
        gradient_interval=5000,
        gradient_batch_size=2,
        progress_bar=False,
        wandb_mode="disabled",
        max_updates=0,
    )
    common.update(overrides)
    return AeroFlowConfig(**common).validate()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--summary-dir", type=Path,
                        default=ROOT / "outputs" / "sde_experiments" / "stage2_100ep")
    args = parser.parse_args()

    device = require_training_cuda("cuda:0")
    args.summary_dir.mkdir(parents=True, exist_ok=True)

    print(f"=== Stage 2 ({args.epochs} epochs) Loading shared ESDF YOPOLoss and AeroFlowData ===", flush=True)
    yopo_loss = YOPOLoss()
    init_cfg = make_stage2_config(
        args.summary_dir / "_init", {"method": "meanflow"}, args.epochs, args.seed)
    shared_data = AeroFlowData(init_cfg)

    results = {}
    summary_path = args.summary_dir / "stage2_summary.json"
    for name, rel_run_dir, overrides in STAGE2_RUNS:
        run_path = ROOT / rel_run_dir
        if (run_path / "final_inference.pt").is_file() and (run_path / "run_summary.json").is_file():
            print(f"[SKIP] {name} already completed at {run_path}", flush=True)
            train_elapsed = json.loads((run_path / "run_summary.json").read_text())["elapsed_seconds"]
        else:
            print(f"\n>>> Starting Stage 2 run: {name} ({args.epochs} epochs) -> {run_path} <<<", flush=True)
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

    print("\n=== Stage 2 All Runs Completed ===", flush=True)


if __name__ == "__main__":
    main()
