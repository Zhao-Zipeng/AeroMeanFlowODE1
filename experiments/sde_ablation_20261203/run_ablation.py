"""受控消融实验脚本：B0(AeroMeanFlowTIO) vs S1(DriftOnly) vs S3(Beta0) vs S4(SDE-MeanFlow) vs S5(SDE-0JVP)。

复用同一份 ESDF YOPOLoss 与 AeroFlowData（只读无状态），保证 5 组完全一致的数据顺序、
固定诊断集与随机种子，并自动执行训练吞吐统计、100ms 动作覆盖评测、横向可控性扫描与
ODE(xi=0) vs SDE(xi~N(0,I)) 推理延迟/代价对照。
"""

import argparse
import gc
import json
import random
import sys
import time
from pathlib import Path
from unittest import mock

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from config.aero_flow_config import AeroFlowConfig
from loss.loss_function import YOPOLoss
from policy.aero_flow_dataset import AeroFlowData
from policy.aero_flow_network import AeroFlowNetwork
from policy.aero_flow_train import AeroFlowTrainer, require_training_cuda
from policy.flow_planning import canonical_true_planning_cost
from policy.flow_trainer import batch_to_device
from policy.models.sde_meanflow_head import Poly5LookaheadOperator


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


VARIANTS = [
    ("B0_meanflow_tio", dict(
        method="meanflow",
    )),
    ("S1_sde_drift_only", dict(
        method="sde_meanflow",
        sde_diffusion_mode="zero",
        sde_terminal_mode="jvp",
        sde_beta=0.2,
    )),
    ("S3_sde_beta0", dict(
        method="sde_meanflow",
        sde_diffusion_mode="learned",
        sde_terminal_mode="jvp",
        sde_beta=0.0,
    )),
    ("S4_sde_meanflow", dict(
        method="sde_meanflow",
        sde_diffusion_mode="learned",
        sde_terminal_mode="jvp",
        sde_beta=0.2,
    )),
    ("S5_sde_0jvp", dict(
        method="sde_meanflow",
        sde_diffusion_mode="learned",
        sde_terminal_mode="zero_jvp",
        sde_beta=0.2,
    )),
]


SUITES = {
    "ablation": VARIANTS,
    "tune_follow": [
        ("S5_follow2", dict(
            method="sde_meanflow",
            sde_diffusion_mode="learned",
            sde_terminal_mode="zero_jvp",
            sde_beta=0.2,
            lambda_sde_follow=2.0,
            sde_anchor_noise_std=0.0,
        )),
        ("S5_follow5", dict(
            method="sde_meanflow",
            sde_diffusion_mode="learned",
            sde_terminal_mode="zero_jvp",
            sde_beta=0.2,
            lambda_sde_follow=5.0,
            sde_anchor_noise_std=0.0,
        )),
        ("S4_follow2", dict(
            method="sde_meanflow",
            sde_diffusion_mode="learned",
            sde_terminal_mode="jvp",
            sde_beta=0.2,
            lambda_sde_follow=2.0,
            sde_anchor_noise_std=0.0,
        )),
        ("S4_follow5", dict(
            method="sde_meanflow",
            sde_diffusion_mode="learned",
            sde_terminal_mode="jvp",
            sde_beta=0.2,
            lambda_sde_follow=5.0,
            sde_anchor_noise_std=0.0,
        )),
        ("S5_follow2_perturb03", dict(
            method="sde_meanflow",
            sde_diffusion_mode="learned",
            sde_terminal_mode="zero_jvp",
            sde_beta=0.2,
            lambda_sde_follow=2.0,
            sde_anchor_noise_std=0.3,
        )),
    ],
}


def make_config(base_dir, name, overrides, max_updates, eval_interval, seed):
    common = dict(
        aero_checkpoint="saved/YopoDROMoE_27/epoch150.pth",
        cache_dir="flow_targets_v2_full",
        diagnostic_dir="outputs/flow_phase7_10B",
        run_dir=str(base_dir / name),
        device="cuda:0",
        seed=seed,
        epochs=2,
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
        sde_anchor_noise_std=0.0,
        lambda_sde_drift=1.0,
        lambda_sde_diff=0.2,
        lambda_sde_follow=0.5,
        log_interval=250,
        eval_interval=eval_interval,
        save_interval=max_updates,
        gradient_interval=eval_interval,
        gradient_batch_size=2,
        progress_bar=False,
        wandb_mode="disabled",
        max_updates=max_updates,
    )
    common.update(overrides)
    return AeroFlowConfig(**common).validate()


@torch.no_grad()
def evaluate_unified_metrics(ckpt_path, shared_data, yopo_loss, device, deterministic_sde=False):
    """在统一 val200 上评估：真实选中代价、oracle、regret、安全代价、OOR、100ms 覆盖与推理耗时。"""
    policy = AeroFlowNetwork.from_checkpoint(ckpt_path, device=device)
    lookahead_op = Poly5LookaheadOperator(
        duration=float(policy.state_transform.lattice_primitive.segment_time), lookahead_dt=0.10).to(device)
    sde_gen = torch.Generator(device=device).manual_seed(144)

    sel_j, orc_j, sel_safe, oor_flags = [], [], [], []
    ach_covs, prop_covs, follow_errs, sigmas = [], [], [], []
    high_cost_sigmas, low_cost_sigmas = [], []
    offset = 0
    for batch in shared_data.loader(shared_data.fixed_datasets["val"]):
        batch = batch_to_device(batch, device)
        n = len(batch["depth"])
        noise = shared_data.noises["val"][offset:offset + n].to(device)
        sde_noise = (None if policy.method != "sde_meanflow" or deterministic_sde else
                     torch.randn(n, 15, noise.shape[2], 3, device=device, generator=sde_gen))
        out = policy.inference(
            batch["depth"], batch["state"], num_samples=noise.shape[2],
            noise=noise, sde_noise=sde_noise, deterministic_sde=deterministic_sde)
        costs = canonical_true_planning_cost(policy, yopo_loss, out["e"], batch)
        flat_total = costs["total"].flatten(1)
        flat_safe = costs["components"]["safe"].flatten(1)
        idx = out["selected_index"]
        b_idx = torch.arange(n, device=device)
        sel_j.append(flat_total[b_idx, idx].cpu())
        orc_j.append(flat_total.amin(-1).cpu())
        sel_safe.append(flat_safe[b_idx, idx].cpu())
        raw_sel = out["e"].flatten(1, 2)[b_idx, idx]
        oor_flags.append((raw_sel.abs() > 1.0).any(-1).float().cpu())

        # 统一计算 100ms 实际解码 Poly5 动作对 Target V2 多目标组的覆盖距离
        target_phys = policy.state_transform.pred_to_endstate_flow(
            batch["flow_target_params"].clamp(-1.0, 1.0))
        target_u = lookahead_op.acceleration_at(target_phys, batch["state"])
        achieved_u = lookahead_op.acceleration_at(costs["physical_terminal"], batch["state"])
        weights = batch["flow_target_weights"].float() * batch["flow_target_valid_mask"].float()
        multi = (weights > 0).sum(-1) > 1
        if multi.any():
            ach_cov = (weights * torch.cdist(target_u, achieved_u).amin(-1)).sum(-1)[multi]
            ach_covs.append(ach_cov.cpu())
            if "sde_u" in out:
                prop_cov = (weights * torch.cdist(target_u, out["sde_u"]).amin(-1)).sum(-1)[multi]
                prop_covs.append(prop_cov.cpu())
        if "sde_u" in out:
            follow_errs.append((achieved_u - out["sde_u"]).norm(dim=-1).cpu().flatten())
        if "sde_sigma" in out:
            sig = out["sde_sigma"].mean(-1)  # [B,15]
            sigmas.append(out["sde_sigma"].cpu().flatten())
            prim_min_cost = costs["total"].amin(-1)  # [B,15]
            med = prim_min_cost.median()
            high_cost_sigmas.append(sig[prim_min_cost >= med].cpu())
            low_cost_sigmas.append(sig[prim_min_cost < med].cpu())
        offset += n

    # 测量单帧 (B=1, K=8) GPU 推理延迟（ms）
    sample_batch = batch_to_device(next(iter(shared_data.loader(shared_data.fixed_datasets["val"]))), device)
    d1, s1 = sample_batch["depth"][:1], sample_batch["state"][:1]
    for _ in range(20):
        policy.inference(d1, s1, num_samples=8, deterministic_sde=deterministic_sde)
    torch.cuda.synchronize(device)
    t0 = time.perf_counter()
    iters = 200
    for _ in range(iters):
        policy.inference(d1, s1, num_samples=8, deterministic_sde=deterministic_sde)
    torch.cuda.synchronize(device)
    infer_ms = (time.perf_counter() - t0) * 1000.0 / iters

    sel_t = torch.cat(sel_j)
    orc_t = torch.cat(orc_j)
    res = {
        "selected_J_mean": round(sel_t.mean().item(), 5),
        "oracle_J_mean": round(orc_t.mean().item(), 5),
        "regret_mean": round((sel_t - orc_t).mean().item(), 5),
        "selected_J_safe_mean": round(torch.cat(sel_safe).mean().item(), 5),
        "selected_raw_oor_rate": round(torch.cat(oor_flags).mean().item(), 4),
        "achieved_100ms_cov_mps2": round(torch.cat(ach_covs).mean().item(), 4),
        "infer_ms_b1_k8": round(infer_ms, 3),
    }
    if prop_covs:
        res["proposal_100ms_cov_mps2"] = round(torch.cat(prop_covs).mean().item(), 4)
    if follow_errs:
        res["follow_mae_mps2"] = round(torch.cat(follow_errs).mean().item(), 4)
    if sigmas:
        sig_all = torch.cat(sigmas)
        res["sigma_mean"] = round(sig_all.mean().item(), 4)
        res["sigma_p10"] = round(sig_all.quantile(0.1).item(), 4)
        res["sigma_p90"] = round(sig_all.quantile(0.9).item(), 4)
        hi = torch.cat(high_cost_sigmas).mean().item()
        lo = torch.cat(low_cost_sigmas).mean().item()
        res["sigma_high_vs_low_cost_ratio"] = round(hi / max(lo, 1e-6), 4)
    return res


@torch.no_grad()
def controllability_probe(ckpt_path, shared_data, device):
    """固定观测、方向与原始噪声 z，扫描横向提议 u_y in [-3, 3] m/s^2，检验 Poly5 100ms 跟随性。"""
    policy = AeroFlowNetwork.from_checkpoint(ckpt_path, device=device)
    if policy.method != "sde_meanflow":
        return None
    batch = batch_to_device(next(iter(shared_data.loader(shared_data.fixed_datasets["val"]))), device)
    n = min(32, len(batch["depth"]))
    depth, state = batch["depth"][:n], batch["state"][:n]
    cond = policy.extract_condition(depth, state)
    sde_base = policy.student_head.sample_tube(cond, state[:, 3:6], num_samples=1, deterministic=True)
    mu = sde_base["mu"]  # [n,15,3]
    sweeps = torch.tensor([-3.0, -2.0, -1.0, 0.0, 1.0, 2.0, 3.0], device=device)
    K = len(sweeps)
    u_sweep = mu.unsqueeze(2).repeat(1, 1, K, 1)
    u_sweep[..., 1] = (mu[..., 1:2] + sweeps[None, None, :]).clamp(-policy.student_head.sde_tube.u_bound,
                                                                   policy.student_head.sde_tube.u_bound)
    fixed_z = torch.zeros((n, 15, K, 9), device=device, dtype=cond.dtype)
    pred = policy.student_head(cond, fixed_z, u_action=u_sweep)
    phys = policy.state_transform.pred_to_endstate_flow(pred["e"].clamp(-1.0, 1.0))
    ach = policy.student_head.lookahead_op.acceleration_at(phys, state)  # [n,15,K,3]
    ach_y = ach[..., 1]
    prop_y = u_sweep[..., 1]
    err_y = (ach_y - prop_y).abs().mean().item()
    # 计算每个 (frame, primitive) 上 ach_y 随 sweep 单调递增的比例及平均斜率
    diffs = ach_y[..., 1:] - ach_y[..., :-1]
    mono_rate = (diffs > 0).float().mean().item()
    slope = ((ach_y[..., -1] - ach_y[..., 0]) / (prop_y[..., -1] - prop_y[..., 0]).clamp_min(1e-4)).mean().item()
    return {
        "lateral_u_y_mae_mps2": round(err_y, 4),
        "lateral_monotonic_step_rate": round(mono_rate, 4),
        "lateral_response_slope": round(slope, 4),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--suite", choices=tuple(SUITES), default="ablation")
    parser.add_argument("--max-updates", type=int, default=2000)
    parser.add_argument("--eval-interval", type=int, default=500)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", type=Path, default=None)
    args = parser.parse_args()
    if args.output_dir is None:
        default_name = "ablation_2000" if args.suite == "ablation" else "tune_follow_2000"
        args.output_dir = ROOT / "outputs" / "sde_experiments" / default_name

    device = require_training_cuda("cuda:0")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    variants = SUITES[args.suite]

    print("=== [1/3] Loading shared ESDF YOPOLoss and Target V2 AeroFlowData once ===", flush=True)
    yopo_loss = YOPOLoss()
    init_cfg = make_config(args.output_dir, "_init", {"method": "meanflow"}, args.max_updates, args.eval_interval, args.seed)
    shared_data = AeroFlowData(init_cfg)

    results = {}
    print(f"=== [2/3] Running {len(variants)} controlled variants [{args.suite}] (max_updates={args.max_updates}) ===", flush=True)
    for name, overrides in variants:
        run_path = args.output_dir / name
        if (run_path / "best_inference.pt").is_file() and (run_path / "run_summary.json").is_file():
            print(f"[SKIP] {name} already finished at {run_path}", flush=True)
            summary = json.loads((run_path / "run_summary.json").read_text())
            train_elapsed = summary["elapsed_seconds"]
        else:
            print(f"\n>>> Starting variant: {name} <<<", flush=True)
            seed_all(args.seed)
            cfg = make_config(args.output_dir, name, overrides, args.max_updates, args.eval_interval, args.seed)
            t_start = time.perf_counter()
            trainer = AeroFlowTrainer(cfg, objective=yopo_loss)
            with mock.patch("policy.aero_flow_train.AeroFlowData", return_value=shared_data):
                trainer.train()
            train_elapsed = time.perf_counter() - t_start
            del trainer
            gc.collect()
            torch.cuda.empty_cache()

        best_inf = run_path / "best_inference.pt"
        run_sum = json.loads((run_path / "run_summary.json").read_text())
        val_metrics = evaluate_unified_metrics(best_inf, shared_data, yopo_loss, device, deterministic_sde=False)
        entry = {
            "method": overrides["method"],
            "train_elapsed_s": round(train_elapsed, 2),
            "steps_per_sec": round(args.max_updates / max(train_elapsed, 1e-6), 2),
            "best_val_selected_J_logged": round(float(run_sum["best_selected_true_cost"]), 5),
            "stochastic_eval": val_metrics,
        }
        if overrides["method"] == "sde_meanflow":
            entry["deterministic_ode_eval"] = evaluate_unified_metrics(
                best_inf, shared_data, yopo_loss, device, deterministic_sde=True)
            entry["controllability"] = controllability_probe(best_inf, shared_data, device)
        results[name] = entry
        print(f"<<< Finished {name}: {json.dumps(entry, ensure_ascii=False)} >>>", flush=True)
        (args.output_dir / "ablation_summary.json").write_text(
            json.dumps(results, indent=2, ensure_ascii=False))

    print("\n=== [3/3] All variants completed ===", flush=True)
    print(json.dumps(results, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
