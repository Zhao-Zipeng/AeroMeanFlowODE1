"""Action-Local SDE MeanFlow / 0-JVP 数学契约与完整训练生命周期单元测试。"""

import copy
import math
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np
import torch

from config.aero_flow_config import AeroFlowConfig, ROOT
from loss.sde_meanflow_loss import (
    action_follow_loss,
    conditional_meanflow_identity_loss,
    cost_advantage_weights,
    extract_target_lookahead_actions,
    forward_sde_meanflow_loss,
    sample_paired_flow_targets,
    sde_tube_losses,
    zero_jvp_endpoint_loss,
)
from policy.aero_flow_checkpoint import (
    SDE_MEANFLOW_FORMAT,
    SDE_MEANFLOW_INFERENCE_FORMAT,
    create_run_directory,
    export_inference_checkpoint,
    load_checkpoint,
    safe_load,
    save_checkpoint,
)
from policy.aero_flow_network import AeroFlowNetwork, extract_sde_kwargs
from policy.aero_flow_ros_adapter import StudentPlanner
from policy.aero_flow_train import AeroFlowTrainer
from policy.models.sde_meanflow_head import Poly5LookaheadOperator
from policy.poly_solver import Poly5Solver
from policy.yopo_network_moe import YopoNetworkMoEV2
from tests.test_aero_flow_backbone import TinyImageBackbone
from tests.test_aero_flow_unified import batch, poly_objective


class SDEMeanFlowTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.threads = torch.get_num_threads()
        torch.set_num_threads(2)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.threads)

    def setUp(self):
        torch.manual_seed(2026)
        patcher = mock.patch("policy.yopo_network_moe.YopoBackbone", TinyImageBackbone)
        patcher.start()
        self.addCleanup(patcher.stop)
        self.aero = YopoNetworkMoEV2(hidden_state=8, num_experts=2, fusion_hidden_dim=16,
                                     use_flow_matching=False)
        self.batch = batch(2)
        self.noise = torch.randn(2, 15, 4, 9)

    def make_policy(self, **sde_overrides):
        cfg = AeroFlowConfig(
            method="sde_meanflow", device="cpu", student_hidden_dim=16,
            meanflow_time_embed_dim=8, sde_hidden_dim=16,
            trajectory_weighting="harmonic", **sde_overrides).validate()
        return AeroFlowNetwork(
            copy.deepcopy(self.aero), 16, method="sde_meanflow",
            meanflow_time_embed_dim=8, sde_kwargs=extract_sde_kwargs(cfg)), cfg

    def make_trainer(self, **overrides):
        values = dict(method="sde_meanflow", device="cpu", student_hidden_dim=16,
                      meanflow_time_embed_dim=8, sde_hidden_dim=16,
                      trajectory_weighting="harmonic", num_workers=0, batch_size=2,
                      k_train=4, k_eval=4, wandb_mode="disabled", progress_bar=False)
        values.update(overrides)
        cfg = AeroFlowConfig(**values).validate()
        policy = AeroFlowNetwork(
            copy.deepcopy(self.aero), 16, method="sde_meanflow",
            meanflow_time_embed_dim=8, sde_kwargs=extract_sde_kwargs(cfg))
        return AeroFlowTrainer(cfg, policy, poly_objective())

    def fake_data(self):
        return SimpleNamespace(
            fixed_datasets={"train": [0, 1], "val": [0, 1]},
            noises={"train": self.noise, "val": self.noise},
            loader=lambda _: [self.batch], train_dataset=[0, 1],
            train_loader=lambda epoch, offset: [self.batch] if offset == 0 else [], identity={})

    def test_poly5_lookahead_operator_matches_solver_exactly(self):
        duration = 1.6667
        dt = 0.10
        op = Poly5LookaheadOperator(duration=duration, lookahead_dt=dt)
        state = torch.randn(2, 9)
        ends = torch.randn(2, 15, 3, 9)
        got = op.acceleration_at(ends, state).numpy()
        for b in range(2):
            v0, a0 = state[b, :3].numpy(), state[b, 3:6].numpy()
            for p in range(15):
                for k in range(3):
                    pT, vT, aT = ends[b, p, k, :3].numpy(), ends[b, p, k, 3:6].numpy(), ends[b, p, k, 6:9].numpy()
                    expected = np.array([
                        Poly5Solver(0.0, v0[axis], a0[axis], pT[axis], vT[axis], aT[axis], duration).get_acceleration(dt)
                        for axis in range(3)
                    ], dtype=np.float32)
                    np.testing.assert_allclose(got[b, p, k], expected, atol=1e-5, rtol=1e-5)

    def test_config_yaml_and_validation(self):
        cfg = AeroFlowConfig.from_yaml(ROOT / "config/aero_sde_meanflow.yaml")
        self.assertEqual(cfg.method, "sde_meanflow")
        self.assertEqual(cfg.trajectory_weighting, "harmonic")
        dual_cfg = AeroFlowConfig.from_yaml(ROOT / "config/aero_dual_flow.yaml")
        self.assertEqual(dual_cfg.method, "sde_meanflow")
        self.assertEqual(dual_cfg.epochs, 150)
        self.assertEqual(dual_cfg.lambda_sde_follow, 5.0)
        self.assertEqual(dual_cfg.sde_anchor_noise_std, 0.3)
        self.assertEqual(dual_cfg.sde_anchor_noise_prob, 0.5)
        self.assertEqual(dual_cfg.sde_anchor_decay, 0.3)
        with tempfile.TemporaryDirectory() as tmp:
            run_cfg = AeroFlowConfig(
                method="sde_meanflow", trajectory_weighting="harmonic", save_dir=tmp).validate()
            self.assertEqual(create_run_directory(run_cfg).name, "AeroDualFlow_1")
            self.assertEqual(create_run_directory(run_cfg).name, "AeroDualFlow_2")
        for bad in ({"sde_beta": 1.0}, {"sde_beta": -0.1}, {"sde_diffusion_mode": "invalid"},
                    {"sde_terminal_mode": "other"}, {"sde_gain_min": 1.5, "sde_gain_max": 3.0},
                    {"sde_lookahead_dt": 0.0},
                    {"sde_anchor_noise_prob": -0.1}, {"sde_anchor_noise_prob": 1.1},
                    {"sde_anchor_decay": -0.1}, {"sde_anchor_decay": 1.0}):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                AeroFlowConfig(method="sde_meanflow", **bad).validate()

    def test_prop43_gradient_decoupling_and_closed_form_equilibrium(self):
        """验证 Prop. 4.3: d L_drift / d G_psi == 0 且 d L_diff / d drift == 0，且收敛到闭式平衡点。"""
        policy, cfg = self.make_policy(sde_beta=0.36, sde_diffusion_mode="learned", sde_cost_diff_weight=0.0)
        condition = policy.extract_condition(self.batch["depth"], self.batch["state"])
        pred = policy.student_head(condition, self.noise, a0=self.batch["state"][:, 3:6])
        u_targets = extract_target_lookahead_actions(policy, self.batch)
        costs = {"total": torch.rand(2, 15, 4), "valid_candidates": torch.ones(2, 15, 4, dtype=torch.bool)}

        # 1. L_drift 绝不向 scale_net 传梯度
        drift_loss, diff_loss, _ = sde_tube_losses(
            pred, u_targets, self.batch["flow_target_weights"],
            self.batch["flow_target_valid_mask"], self.batch["flow_primitive_valid"], costs, cfg)
        policy.zero_grad()
        drift_loss.backward(retain_graph=True)
        for p in policy.student_head.sde_tube.parameters_scale():
            self.assertIsNone(p.grad)
        self.assertTrue(any(p.grad is not None and p.grad.abs().sum() > 0
                            for p in policy.student_head.sde_tube.parameters_drift()))

        # 2. L_diff 绝不向 drift_net 传梯度
        policy.zero_grad()
        diff_loss.backward()
        for p in policy.student_head.sde_tube.parameters_drift():
            self.assertIsNone(p.grad)
        self.assertTrue(any(p.grad is not None and p.grad.abs().sum() > 0
                            for p in policy.student_head.sde_tube.parameters_scale()))

        # 3. 闭式平衡点数值校验：beta = 0.36, sqrt(1-beta)=0.8, 目标 RMS=0.64 -> sigma* = 0.80
        beta = 0.36
        target_rms = 0.64
        expected_sigma = target_rms / math.sqrt(1.0 - beta)
        log_sigma = torch.nn.Parameter(torch.tensor(0.5))
        opt = torch.optim.Adam([log_sigma], lr=0.05)
        for _ in range(300):
            sigma = log_sigma.exp()
            loss = 0.5 * (target_rms / sigma) ** 2 + (1.0 - beta) * log_sigma
            opt.zero_grad()
            loss.backward()
            opt.step()
        self.assertAlmostEqual(log_sigma.exp().item(), expected_sigma, places=3)

    def test_cost_advantage_weights_degenerate_tie_safe(self):
        same = torch.ones(2, 15, 4)
        valid = torch.ones(2, 15, 4, dtype=torch.bool)
        w = cost_advantage_weights(same, valid)
        self.assertTrue(torch.isfinite(w).all())
        self.assertEqual(w.sum().item(), 0.0)

        varied = torch.tensor([[[1.0, 2.0, 3.0, 4.0]] * 15] * 2)
        w2 = cost_advantage_weights(varied, valid, quantile=0.5)
        self.assertGreater(w2[..., 0].mean().item(), 0.0)
        self.assertEqual(w2[..., 3].mean().item(), 0.0)

    def test_sparse_targets_keep_action_endpoint_pairs_and_clear_empty_rows(self):
        params = self.batch["flow_target_params"]
        actions = params[..., :3] + 2.0
        weights = torch.zeros_like(self.batch["flow_target_weights"])
        weights[0, 1, 5] = 1.0
        weights[1, 8, 2:4] = 0.5
        valid = weights > 0
        primitive_valid = valid.any(-1)
        e, u = sample_paired_flow_targets(params, actions, weights, valid, primitive_valid,
                                          torch.Generator().manual_seed(4))
        torch.testing.assert_close(e[0, 1, 0], params[0, 1, 5])
        self.assertTrue(any(torch.equal(e[1, 8, 0], params[1, 8, r]) for r in (2, 3)))
        torch.testing.assert_close(u[primitive_valid], e[primitive_valid][..., :3] + 2.0)
        self.assertEqual(e[~primitive_valid].count_nonzero().item(), 0)
        self.assertEqual(u[~primitive_valid].count_nonzero().item(), 0)

    def test_tube_reductions_handle_empty_groups_single_targets_and_saturation(self):
        policy, cfg = self.make_policy()
        cond = policy.extract_condition(self.batch["depth"], self.batch["state"])
        pred = policy.student_head(cond, self.noise, a0=self.batch["state"][:, 3:6])
        targets = pred["sde_mu"].detach().unsqueeze(2) + policy.student_head.acc_scale
        weights = torch.zeros_like(targets[..., 0])
        costs = {"total": torch.ones_like(pred["c"]), "valid_candidates": torch.ones_like(pred["c"], dtype=torch.bool)}
        drift, diff, _ = sde_tube_losses(pred, targets, weights, weights.bool(), weights.any(-1), costs, cfg)
        self.assertEqual(drift.item(), 0.0)
        self.assertEqual(diff.item(), 0.0)
        (drift + diff).backward()
        for p in policy.student_head.sde_tube.parameters():
            self.assertEqual(p.grad.count_nonzero().item(), 0)

        weights[0, 1, 0] = 1.0
        costs["total"] = torch.arange(4, dtype=targets.dtype).expand_as(pred["c"])
        pred["sde_interior"] = torch.zeros_like(pred["sde_interior"])
        _, diff, terms = sde_tube_losses(pred, targets, weights, weights.bool(), weights.any(-1), costs, cfg)
        self.assertAlmostEqual(terms["sde_drift_off"].item(), 0.75, places=6)
        self.assertGreater(terms["sde_drift_cost"].item(), 0.0)
        self.assertEqual(diff.item(), 0.0)

    def test_joint_loss_rejects_batch_without_labels(self):
        for name in ("flow_target_weights", "flow_target_valid_mask", "flow_primitive_valid"):
            self.batch[name].zero_()
        for mode in ("jvp", "zero_jvp"):
            with self.subTest(mode=mode):
                trainer = self.make_trainer(sde_terminal_mode=mode)
                with self.assertRaisesRegex(ValueError, "at least one valid target"):
                    trainer.train_batch(self.batch)
                self.assertEqual(trainer.progress["global_step"], 0)

    def test_fused_gradient_norm_and_nonfinite_rejection(self):
        for device in (["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"]):
            with self.subTest(device=device):
                layer = torch.nn.Linear(3, 2, device=device)
                with self.assertRaises(FloatingPointError):
                    AeroFlowTrainer.check_gradients(layer)
                layer.weight.grad = torch.randn_like(layer.weight)
                layer.bias.grad = torch.randn_like(layer.bias)
                reference = torch.cat([p.grad.flatten().double() for p in layer.parameters()]).norm().item()
                self.assertAlmostEqual(AeroFlowTrainer.check_gradients(layer), reference, delta=1e-6)
                for invalid in (float("nan"), float("inf")):
                    layer.bias.grad[0] = invalid
                    with self.assertRaises(FloatingPointError):
                        AeroFlowTrainer.check_gradients(layer)

    def test_full_backbone_checks_both_norms_before_the_optimizer_step(self):
        trainer = self.make_trainer(backbone_mode="full", sde_terminal_mode="zero_jvp")
        expected = {}

        def record_norms(optimizer, args, kwargs):
            for key, module in (("student_gradient_norm", trainer.policy.student_head),
                                ("backbone_gradient_norm", trainer.policy.aero)):
                grads = [p.grad.flatten().double() for p in module.parameters() if p.grad is not None]
                expected[key] = torch.cat(grads).norm().item()

        with trainer.optimizer_student.register_step_pre_hook(record_norms):
            record = trainer.train_batch(self.batch)
        for key in ("student_gradient_norm", "backbone_gradient_norm"):
            self.assertAlmostEqual(record[key], expected[key], delta=1e-6)
        param = next(trainer.policy.aero.image_backbone.parameters())
        with param.register_hook(lambda g: torch.full_like(g, float("nan"))), \
                mock.patch.object(trainer.optimizer_student, "step") as update:
            with self.assertRaises(FloatingPointError):
                trainer.train_batch(self.batch)
            update.assert_not_called()

    def test_planner_stochastic_noise_and_warmup(self):
        depth, state = self.batch["depth"][:1], self.batch["state"][:1]
        for mode in ("fresh", "fixed"):
            with self.subTest(mode=mode):
                policy, _ = self.make_policy(sde_terminal_mode="zero_jvp")
                planner = StudentPlanner(policy, num_samples=3, noise_mode=mode, seed=17)
                reference_rng = torch.Generator().manual_seed(17)
                planner.warm_up()
                self.assertIsNone(planner.fixed_noise)
                self.assertIsNone(planner.fixed_sde_noise)
                self.assertTrue(torch.equal(planner.generator.get_state(), reference_rng.get_state()))
                with mock.patch.object(policy, "inference", wraps=policy.inference) as inference:
                    first = planner.plan(depth, state)
                    first_args = inference.call_args.kwargs
                    planner.warm_up()  # 也覆盖缓存已填充后的预热。
                    second = planner.plan(depth, state)
                    second_args = inference.call_args.kwargs
                for args in (first_args, second_args):
                    self.assertFalse(args["deterministic_sde"])
                    if mode == "fresh" or args is first_args:
                        for key, dim in (("noise", 9), ("sde_noise", 3)):
                            expected = torch.randn(1, 15, 3, dim, generator=reference_rng)
                            self.assertTrue(torch.equal(args[key], expected))
                self.assertTrue(torch.equal(planner.generator.get_state(), reference_rng.get_state()))
                if mode == "fixed":
                    self.assertIs(first_args["sde_noise"], planner.fixed_sde_noise)
                    self.assertIs(second_args["sde_noise"], planner.fixed_sde_noise)
                    self.assertIs(second_args["noise"], first_args["noise"])
                    np.testing.assert_array_equal(first["scores"], second["scores"])
                else:
                    self.assertIsNone(planner.fixed_sde_noise)
                    self.assertFalse(np.array_equal(first["scores"], second["scores"]))

    def test_planner_deterministic_sde_is_repeatable_in_both_terminal_modes(self):
        depth, state = self.batch["depth"][:1], self.batch["state"][:1]
        for mode in ("jvp", "zero_jvp"):
            with self.subTest(mode=mode):
                policy, _ = self.make_policy(sde_terminal_mode=mode)
                # 新建的终点分支为零，让输出实际依赖终点头输入。
                torch.nn.init.normal_(policy.student_head.e_branch.weight, std=0.05)
                planner = StudentPlanner(policy, num_samples=3, seed=17, deterministic_sde=True)
                with mock.patch.object(policy, "inference", wraps=policy.inference) as inference:
                    first = planner.plan(depth, state)
                    rng = planner.generator.get_state()
                    second = planner.plan(depth, state)
                for call in inference.call_args_list:
                    self.assertTrue(call.kwargs["deterministic_sde"])
                    self.assertIsNone(call.kwargs["sde_noise"])
                    self.assertIs(call.kwargs["noise"], planner.fixed_noise)
                self.assertIsNone(planner.fixed_sde_noise)
                self.assertTrue(torch.equal(rng, planner.generator.get_state()))
                np.testing.assert_array_equal(first["terminals"], second["terminals"])
                np.testing.assert_array_equal(first["scores"], second["scores"])
                terminals = first["terminals"].reshape(15, 3, 9)
                self.assertEqual(np.array_equal(terminals[:, 0], terminals[:, 1]), mode == "zero_jvp")

    def test_planner_rejects_deterministic_sde_for_plain_meanflow(self):
        policy = AeroFlowNetwork(self.aero, 16, method="meanflow", meanflow_time_embed_dim=8)
        with self.assertRaisesRegex(ValueError, "sde_meanflow checkpoint"):
            StudentPlanner(policy, deterministic_sde=True)

    def test_jvp_and_zero_jvp_modes_and_deterministic_ode_inference(self):
        for mode in ("jvp", "zero_jvp"):
            with self.subTest(sde_terminal_mode=mode):
                trainer = self.make_trainer(sde_terminal_mode=mode, sde_diffusion_mode="learned")
                record = trainer.train_batch(self.batch)
                for key in ("meanflow", "trajectory", "score", "sde_drift", "sde_diff",
                            "sde_follow", "sde_follow_mae_mps2", "sde_sigma_mean"):
                    self.assertIn(key, record)
                    self.assertTrue(math.isfinite(record[key]))
                if mode == "zero_jvp":
                    self.assertEqual(record["meanflow_jvp_rms"], 0.0)
                # 确定性 ODE 部署（xi=0）下所有 K 候选在 zero_jvp 中完全一致，推理无 NaN
                trainer.policy.eval()
                out_det = trainer.policy.inference(
                    self.batch["depth"], self.batch["state"], num_samples=4, deterministic_sde=True)
                self.assertEqual(out_det["selected_terminal"].shape, (2, 9))
                self.assertTrue(torch.isfinite(out_det["selected_terminal"]).all())
                if mode == "zero_jvp":
                    self.assertTrue(torch.allclose(out_det["e"][:, :, 0], out_det["e"][:, :, 1]))

    def test_diffusion_modes_zero_and_fixed(self):
        for diff_mode in ("zero", "fixed"):
            with self.subTest(sde_diffusion_mode=diff_mode):
                trainer = self.make_trainer(sde_diffusion_mode=diff_mode, sde_terminal_mode="zero_jvp")
                record = trainer.train_batch(self.batch)
                self.assertEqual(record["sde_diff"], 0.0)
                if diff_mode == "zero":
                    self.assertEqual(record["sde_sigma_mean"], 0.0)
                else:
                    self.assertAlmostEqual(record["sde_sigma_mean"], 1.0, places=5)

    def test_checkpoint_resume_and_inference_export_roundtrip(self):
        for mode in ("jvp", "zero_jvp"):
            with self.subTest(mode=mode), tempfile.TemporaryDirectory() as tmp:
                tmp = Path(tmp)
                trainer = self.make_trainer(sde_terminal_mode=mode, backbone_mode="partial")
                trainer.data = self.fake_data()
                trainer.run_dir = tmp / "run"
                trainer.run_dir.mkdir()
                trainer.train_batch(self.batch)
                eval_res = trainer.eval_one_epoch("val")
                self.assertIn("sde_follow_error_mps2", eval_res["planning"])

                ckpt = tmp / "step1.pt"
                save_checkpoint(ckpt, trainer)
                self.assertEqual(safe_load(ckpt)["format"], SDE_MEANFLOW_FORMAT)

                # 续训严格下一步一致
                next_ref = trainer.train_batch(self.batch)
                resumed = self.make_trainer(sde_terminal_mode=mode, backbone_mode="partial")
                resumed.data = self.fake_data()
                load_checkpoint(ckpt, resumed)
                next_resumed = resumed.train_batch(self.batch)
                self.assertAlmostEqual(next_ref["meanflow_total"], next_resumed["meanflow_total"], places=5)

                # 导出精简推理权重并由 AeroFlowNetwork.from_checkpoint 恢复
                inf_path = tmp / "step1_inference.pt"
                export_inference_checkpoint(ckpt, inf_path)
                self.assertEqual(safe_load(inf_path)["format"], SDE_MEANFLOW_INFERENCE_FORMAT)
                loaded = AeroFlowNetwork.from_checkpoint(inf_path, device="cpu")
                self.assertEqual(loaded.method, "sde_meanflow")
                self.assertEqual(loaded.student_head.sde_terminal_mode, mode)
                sde_noise = torch.randn(2, 15, 4, 3)
                out1 = trainer.policy.eval().inference(
                    self.batch["depth"], self.batch["state"], noise=self.noise, sde_noise=sde_noise)
                # Note: trainer stepped once more after ckpt; compare loaded against resumed_ckpt before step
                ckpt_policy = AeroFlowNetwork.from_checkpoint(ckpt, device="cpu")
                out_ckpt = ckpt_policy.inference(
                    self.batch["depth"], self.batch["state"], noise=self.noise, sde_noise=sde_noise)
                out_inf = loaded.inference(
                    self.batch["depth"], self.batch["state"], noise=self.noise, sde_noise=sde_noise)
                self.assertTrue(torch.allclose(out_ckpt["selected_terminal"], out_inf["selected_terminal"], atol=1e-6))
                self.assertTrue(torch.isfinite(out1["selected_terminal"]).all())

    def test_contractive_anchor_perturbation_decay_and_diff_isolation(self):
        """验证收缩锚点扰动的几何衰减目标（ODE Eq. 7）与 L_diff_off 干净样本隔离。"""
        policy, cfg = self.make_policy(
            sde_anchor_noise_std=0.3, sde_anchor_noise_prob=0.5, sde_anchor_decay=0.3,
            sde_cost_diff_weight=0.0, sde_cost_drift_weight=0.0)
        cond = policy.extract_condition(self.batch["depth"], self.batch["state"])
        pred = policy.student_head(cond, self.noise, a0=self.batch["state"][:, 3:6])
        mu = pred["sde_mu"].detach()
        delta = torch.tensor([[1.0, -2.0, 0.5], [0.0, 0.0, 0.0]], dtype=mu.dtype)
        perturbed = torch.tensor([True, False])

        # 构造两个多目标组：sample 0 (perturbed) 精确命中 u* + decay*delta，sample 1 (clean) 有非零多峰方差
        u_targets = torch.zeros(2, 15, 2, 3, dtype=mu.dtype)
        u_targets[0] = mu[0, :, None, :] - 0.3 * delta[0, None, None, :]
        u_targets[1, :, 0, :] = mu[1] + 1.0
        u_targets[1, :, 1, :] = mu[1] - 1.0
        weights = torch.full((2, 15, 2), 0.5, dtype=mu.dtype)
        valid_mask = torch.ones(2, 15, 2, dtype=torch.bool)
        prim_valid = torch.ones(2, 15, dtype=torch.bool)
        costs = {"total": torch.ones_like(pred["c"]), "valid_candidates": torch.ones_like(pred["c"], dtype=torch.bool)}

        # 1. decay=0.3 时 sample 0 漂移残差为 0；若故意给 sample 0 塞大误差，diff_off 也因干净样本隔离完全不受影响
        drift_0, diff_clean, _ = sde_tube_losses(
            pred, u_targets, weights, valid_mask, prim_valid, costs, cfg,
            anchor_delta=delta, anchor_perturbed=perturbed)
        u_targets_noisy_p0 = u_targets.clone()
        u_targets_noisy_p0[0] += 50.0
        drift_big, diff_isolated, _ = sde_tube_losses(
            pred, u_targets_noisy_p0, weights, valid_mask, prim_valid, costs, cfg,
            anchor_delta=delta, anchor_perturbed=perturbed)
        self.assertGreater(drift_big.item(), drift_0.item())
        self.assertAlmostEqual(diff_isolated.item(), diff_clean.item(), places=6)

        # 2. 全批次均被扰动时，diff_off 安全归零且有限
        _, diff_all_perturbed, terms_all = sde_tube_losses(
            pred, u_targets, weights, valid_mask, prim_valid, costs, cfg,
            anchor_delta=delta, anchor_perturbed=torch.tensor([True, True]))
        self.assertEqual(diff_all_perturbed.item(), 0.0)
        self.assertEqual(terms_all["sde_diff_off"].item(), 0.0)

        # 3. forward_sde_meanflow_loss 在 eval 模式下绝不施加锚点扰动，在 train 模式下正常反传
        obj = poly_objective()
        policy.eval()
        g_eval1, g_eval2 = torch.Generator().manual_seed(9), torch.Generator().manual_seed(9)
        sde_g1, sde_g2 = torch.Generator().manual_seed(11), torch.Generator().manual_seed(11)
        cfg_zero = copy.copy(cfg)
        cfg_zero.sde_anchor_noise_std = 0.0
        with torch.no_grad():
            loss_p, _, _, pred_p, _, _ = forward_sde_meanflow_loss(
                policy, obj, self.batch, cond, self.noise, cfg,
                generator=g_eval1, sde_generator=sde_g1)
            loss_0, _, _, pred_0, _, _ = forward_sde_meanflow_loss(
                policy, obj, self.batch, cond, self.noise, cfg_zero,
                generator=g_eval2, sde_generator=sde_g2)
        self.assertAlmostEqual(loss_p.item(), loss_0.item(), places=6)
        torch.testing.assert_close(pred_p["sde_mu"], pred_0["sde_mu"])

        trainer = self.make_trainer(
            sde_terminal_mode="jvp", sde_anchor_noise_std=0.3,
            sde_anchor_noise_prob=0.5, sde_anchor_decay=0.3)
        rec = trainer.train_batch(self.batch)
        self.assertTrue(math.isfinite(rec["meanflow_total"]))

    def test_resume_backward_compat_without_anchor_prob_decay_keys(self):
        """旧 checkpoint 缺失 sde_anchor_noise_prob / sde_anchor_decay 字段时的兼容续训契约。"""
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            # 1) 旧 S4 (std=0.0) 默认可无缝续训
            trainer0 = self.make_trainer(sde_anchor_noise_std=0.0)
            trainer0.data = self.fake_data()
            trainer0.train_batch(self.batch)
            ckpt0 = tmp / "legacy_std0.pt"
            save_checkpoint(ckpt0, trainer0)
            art0 = safe_load(ckpt0)
            art0["configuration"].pop("sde_anchor_noise_prob")
            art0["configuration"].pop("sde_anchor_decay")
            torch.save(art0, ckpt0)
            resumed0 = self.make_trainer(sde_anchor_noise_std=0.0)
            resumed0.data = self.fake_data()
            load_checkpoint(ckpt0, resumed0)

            # 2) 旧 S5 (std=0.3) 历史语义为 prob=1.0；默认 prob=0.5 必须拒绝，传 prob=1.0 才允许续训
            trainer3 = self.make_trainer(sde_anchor_noise_std=0.3, sde_anchor_noise_prob=1.0)
            trainer3.data = self.fake_data()
            trainer3.train_batch(self.batch)
            ckpt3 = tmp / "legacy_std03.pt"
            save_checkpoint(ckpt3, trainer3)
            art3 = safe_load(ckpt3)
            art3["configuration"].pop("sde_anchor_noise_prob")
            art3["configuration"].pop("sde_anchor_decay")
            torch.save(art3, ckpt3)
            with self.assertRaisesRegex(ValueError, "sde_anchor_noise_prob"):
                bad = self.make_trainer(sde_anchor_noise_std=0.3, sde_anchor_noise_prob=0.5)
                bad.data = self.fake_data()
                load_checkpoint(ckpt3, bad)
            ok = self.make_trainer(sde_anchor_noise_std=0.3, sde_anchor_noise_prob=1.0)
            ok.data = self.fake_data()
            load_checkpoint(ckpt3, ok)


if __name__ == "__main__":
    unittest.main()
