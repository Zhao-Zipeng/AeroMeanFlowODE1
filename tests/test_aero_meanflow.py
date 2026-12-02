"""MeanFlow contracts with real decoding/Poly5 costs and an analytic safety field.

The tiny CNN is a test fixture; these tests do not claim real-map flight quality.
"""

import copy
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import torch
from torch import nn

from config.aero_flow_config import AeroFlowConfig, ROOT
from loss.meanflow_loss import meanflow_identity_loss
from policy.aero_flow_checkpoint import (
    MEANFLOW_FORMAT, MEANFLOW_INFERENCE_FORMAT, export_inference_checkpoint,
    load_checkpoint, load_initial_weights, safe_load, save_checkpoint, state_sha256)
from policy.aero_flow_network import AeroFlowNetwork
from policy.aero_flow_train import AeroFlowTrainer
from policy.models.meanflow_head import AeroMeanFlowHead
from policy.yopo_network_moe import YopoNetworkMoEV2
from tests.test_aero_flow_backbone import TinyImageBackbone
from tests.test_aero_flow_unified import batch, poly_objective


class MeanFlowTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.threads = torch.get_num_threads()
        torch.set_num_threads(2)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.threads)

    def setUp(self):
        torch.manual_seed(193)
        patcher = mock.patch("policy.yopo_network_moe.YopoBackbone", TinyImageBackbone)
        patcher.start()
        self.addCleanup(patcher.stop)
        aero = YopoNetworkMoEV2(hidden_state=8, num_experts=2, fusion_hidden_dim=16,
                                use_flow_matching=False)
        self.base = AeroFlowNetwork(aero, 16, method="meanflow", meanflow_time_embed_dim=8)
        self.batch = batch(2)
        self.noise = torch.randn(2, 15, 2, 9)

    def trainer(self, **overrides):
        values = dict(method="meanflow", device="cpu", student_hidden_dim=16,
                      trajectory_weighting="harmonic",
                      meanflow_time_embed_dim=8, num_workers=0, batch_size=2,
                      k_train=2, k_eval=2, wandb_mode="disabled", progress_bar=False)
        values.update(overrides)
        return AeroFlowTrainer(AeroFlowConfig(**values), copy.deepcopy(self.base), poly_objective())

    def data(self):
        return SimpleNamespace(
            fixed_datasets={"train": [0, 1], "val": [0, 1]},
            noises={"train": self.noise, "val": self.noise},
            loader=lambda _: [self.batch], train_dataset=[0, 1],
            train_loader=lambda epoch, offset: [self.batch] if offset == 0 else [], identity={})

    def test_config_and_no_teacher(self):
        configuration = AeroFlowConfig.from_yaml(ROOT / "config/aero_meanflow.yaml")
        self.assertEqual(configuration.method, "meanflow")
        self.assertEqual(configuration.trajectory_weighting, "harmonic")
        trainer = self.trainer()
        self.assertFalse(hasattr(trainer.policy, "flow_head"))
        self.assertIsNone(trainer.optimizer_flow)
        self.assertFalse(any(name.startswith("flow_head.") for name in trainer.policy.state_dict()))
        trainable = {id(p) for p in trainer.policy.parameters() if p.requires_grad}
        optimized = {id(p) for group in trainer.optimizer_student.param_groups for p in group["params"]}
        self.assertEqual(trainable, optimized)
        for values in ({"initialization": "warm_start", "flow_checkpoint": "x"},
                       {"meanflow_time_embed_dim": 3}, {"meanflow_time_steps": -1},
                       {"lambda_mf": float("nan")}, {"meanflow_epsilon": 0}):
            with self.subTest(values=values), self.assertRaises(ValueError):
                AeroFlowConfig(method="meanflow", **values).validate()

    def test_identity_sign_and_stop_gradient_analytically(self):
        class Affine(nn.Module):
            def __init__(self):
                super().__init__()
                self.w = nn.Parameter(torch.tensor(0.3, dtype=torch.double))

            def terminal(self, h, z, t):
                return self.w * z + 2 * t

        head = Affine()
        a = torch.randn(2, 15, 1, 9, dtype=torch.double)
        eps = torch.randn_like(a)
        t = torch.rand(2, 15, 1, 1, dtype=torch.double)
        valid = torch.ones(2, 15, dtype=torch.bool)
        config = AeroFlowConfig(meanflow_adaptive_power=0)
        loss, _, details = meanflow_identity_loss(head, a, a, eps, t, valid, config)
        z = (1-t)*a+t*eps
        # 从原始平均速度 identity u_target=v-t*D_t u 独立推导，
        # 避免测试只重复生产代码的 g_target 表达式。
        # g=w*z+2*t => u=z-g=(1-w)*z-2*t。
        velocity = eps-a
        derivative_u = (1-head.w.detach())*velocity-2
        expected_target = (z-(velocity-t*derivative_u)).clamp(-5, 5)
        torch.testing.assert_close(details["meanflow_target"], expected_target)
        self.assertFalse(details["meanflow_target"].requires_grad)
        expected_gradient = (2*(head.w.detach()*z+2*t-expected_target)*z).mean()
        loss.backward()
        torch.testing.assert_close(head.w.grad, expected_gradient)

    def test_constant_velocity_identity_has_zero_residual(self):
        # 恒定速度场 u=v：任意 t 都有 D_t u=0，g=z-v 应严格满足 identity。
        # 特别覆盖 t!=0.5；旧错误目标恰好在 t=0.5 与正确公式相同。
        velocity = torch.linspace(-2, 2, 9, dtype=torch.double).reshape(1, 1, 1, 9)

        class ConstantVelocity(nn.Module):
            def terminal(self, h, z, t):
                return z-velocity

        head = ConstantVelocity()
        # 控制解析解在限幅区间内，验证未触发限幅时的 identity 零残差。
        a = torch.randn(1, 15, 1, 9, dtype=torch.double).tanh()
        eps = a+velocity
        valid = torch.ones(1, 15, dtype=torch.bool)
        config = AeroFlowConfig(meanflow_adaptive_power=0)
        for value in (0.0, 0.2, 0.5, 0.8, 1.0):
            with self.subTest(t=value):
                t = torch.full((1, 15, 1, 1), value, dtype=torch.double)
                loss, terms, details = meanflow_identity_loss(head, a, a, eps, t, valid, config)
                expected_g = a+(t-1)*velocity
                torch.testing.assert_close(details["meanflow_target"], expected_g)
                torch.testing.assert_close(loss, torch.zeros_like(loss), atol=1e-24, rtol=0)
                torch.testing.assert_close(terms["meanflow_raw_mse"], loss)
                if value == 1.0:
                    torch.testing.assert_close(head.terminal(a, eps, t), a)

    def test_regression_target_clip_preserves_prediction_gradient(self):
        class Linear(nn.Module):
            def __init__(self):
                super().__init__()
                self.w = nn.Parameter(torch.tensor(10.0, dtype=torch.double))

            def terminal(self, h, z, t):
                return self.w*z

        head = Linear()
        a = torch.zeros(1, 15, 1, 9, dtype=torch.double)
        eps = torch.tensor([1.0, -1.0, 0.01]*3, dtype=torch.double).expand_as(a)
        t = torch.ones(1, 15, 1, 1, dtype=torch.double)
        valid = torch.ones(1, 15, dtype=torch.bool)
        config = AeroFlowConfig(meanflow_adaptive_power=0)
        loss, _, details = meanflow_identity_loss(head, a, a, eps, t, valid, config)
        # t=1 时 z=eps，D_t g=10*eps，未限幅目标为 -9*eps。
        # 同时覆盖上下界、区间内部，以及 prediction 超界时仍能反传的行为。
        expected = torch.tensor([-5.0, 5.0, -0.09]*3, dtype=torch.double).expand_as(a)
        torch.testing.assert_close(details["meanflow_target"], expected)
        self.assertFalse(details["meanflow_target"].requires_grad)
        torch.testing.assert_close(loss, (10*eps-expected).square().mean())
        loss.backward()
        torch.testing.assert_close(head.w.grad, (2*(10*eps-expected)*eps).mean())

    def test_head_jvp_matches_finite_difference(self):
        head = AeroMeanFlowHead(3, 16, 8).double()
        nn.init.normal_(head.e_branch.weight, std=0.1)  # Nonzero derivative after initialization.
        h = torch.randn(2, 3, 3, 5, dtype=torch.double)
        z = torch.randn(2, 15, 2, 9, dtype=torch.double)
        v = torch.randn_like(z)
        t = torch.rand(2, 15, 2, 1, dtype=torch.double)
        f = lambda x, time: head.terminal(h, x, time)
        _, derivative = torch.func.jvp(f, (z, t), (v, torch.ones_like(t)))
        delta = 1e-5
        finite_difference = (f(z+delta*v, t+delta)-f(z-delta*v, t-delta))/(2*delta)
        torch.testing.assert_close(derivative, finite_difference, atol=1e-9, rtol=1e-6)

    def test_three_terms_endpoint_and_gradient_boundaries(self):
        trainer = self.trainer(lambda_mf=1.7, trajectory_weight=0.3, score_weight=0.6)
        h = trainer.condition(self.batch)
        total, terms, details, prediction, costs, teacher = trainer.forward_and_compute_loss(self.batch, h, self.noise)
        self.assertIsNone(teacher)
        self.assertNotIn("distill", terms)
        self.assertFalse(any("boundary" in key for key in terms))
        torch.testing.assert_close(total, 1.7*terms["meanflow"]+0.3*terms["trajectory"]+0.6*terms["score_system"])
        torch.testing.assert_close(prediction["e"], trainer.policy.student_head.terminal(h, self.noise, 1.0))
        self.assertFalse(details["score_label"].requires_grad)
        self.assertFalse(details["meanflow_target"].requires_grad)
        terms["meanflow"].backward(retain_graph=True)
        self.assertTrue(all(p.grad is None for p in trainer.policy.student_head.c_branch.parameters()))
        self.assertTrue(all(p.grad is None for p in trainer.policy.student_head.safe_branch.parameters()))
        trainer.optimizer_student.zero_grad(set_to_none=True)
        prediction["e"].retain_grad()
        costs["total"].retain_grad()
        terms["score_system"].backward()
        self.assertIsNone(prediction["e"].grad)
        self.assertIsNone(costs["total"].grad)
        self.assertTrue(all(p.grad is None for p in trainer.policy.student_head.e_branch.parameters()))
        self.assertTrue(any(p.grad is not None and p.grad.abs().sum() > 0
                            for p in trainer.policy.student_head.shared_trunk.parameters()))

    def test_training_modes_and_single_update(self):
        for mode in ("frozen", "partial", "full"):
            with self.subTest(mode=mode):
                trainer = self.trainer(backbone_mode=mode)
                before = state_sha256(trainer.policy.student_head.state_dict())
                frozen = state_sha256(trainer.policy.frozen_aero_state())
                for _ in range(2):
                    result = trainer.train_batch(self.batch)
                self.assertEqual(result["step"], 2)
                self.assertEqual(trainer.progress["meanflow_updates"], 2)
                self.assertNotIn("fm", result)
                self.assertNotEqual(before, state_sha256(trainer.policy.student_head.state_dict()))
                self.assertEqual(frozen, state_sha256(trainer.policy.frozen_aero_state()))
                self.assertTrue(all(torch.isfinite(p).all() for p in trainer.policy.parameters()))

    def test_harmonic_cost_gradient_components_and_diagnostics(self):
        trainer = self.trainer(k_train=4)
        trainer.train_batch(self.batch)
        trainer.train_batch(self.batch)
        _, terms, details, _, costs, _ = trainer.forward_and_compute_loss(self.batch)
        gradient, = torch.autograd.grad(terms["trajectory"], costs["total"])
        torch.testing.assert_close(gradient, details["plan_weights"] / (2 * 15))
        torch.testing.assert_close(terms["trajectory"].detach(), sum(
            terms[f"trajectory_component/{name}"] for name in ("smooth", "safe", "goal")))
        weights = details["plan_weights"]
        self.assertTrue((weights > 0).all())
        torch.testing.assert_close(terms["planning/effective_candidates"], weights.square().sum(-1).reciprocal().mean())
        torch.testing.assert_close(terms["planning/top1_weight"], weights.amax(-1).mean())
        self.assertFalse(terms["planning/top3_weight"].requires_grad)

    def test_legacy_softmin_resume_and_weighting_mismatch(self):
        trainer = self.trainer(trajectory_weighting="softmin")
        trainer.train_batch(self.batch)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/"legacy.pt"
            save_checkpoint(path, trainer)
            artifact = safe_load(path)
            del artifact["configuration"]["trajectory_weighting"]
            torch.save(artifact, path)
            resumed = self.trainer(trajectory_weighting="softmin")
            load_checkpoint(path, resumed)
            self.assertEqual(trainer.train_batch(self.batch), resumed.train_batch(self.batch))
            with self.assertRaisesRegex(ValueError, "trajectory_weighting"):
                load_checkpoint(path, self.trainer())
            harmonic_path = Path(directory)/"harmonic.pt"
            save_checkpoint(harmonic_path, self.trainer())
            with self.assertRaisesRegex(ValueError, "trajectory_weighting"):
                load_checkpoint(harmonic_path, self.trainer(trajectory_weighting="softmin"))

    def test_discrete_times_and_invalid_targets(self):
        trainer = self.trainer(meanflow_time_steps=4)
        _, _, details, _, _, _ = trainer.forward_and_compute_loss(self.batch)
        t = details["meanflow_time"]
        self.assertTrue(((t > 0) & (t <= 1)).all())
        torch.testing.assert_close(t*4, (t*4).round())
        invalid = copy.deepcopy(self.batch)
        for name in ("flow_target_weights", "flow_target_valid_mask", "flow_primitive_valid"):
            invalid[name].zero_()
        with self.assertRaisesRegex(ValueError, "valid target"):
            trainer.forward_and_compute_loss(invalid)

    def test_eval_diagnostics_do_not_consume_training_rng(self):
        trainer = self.trainer()
        trainer.train_batch(self.batch)
        trainer.data = self.data()
        states = [g.get_state().clone() for g in (trainer.fm_generator, trainer.student_generator)]
        before = state_sha256(trainer.policy.state_dict())
        first = trainer.eval_one_epoch()
        second = trainer.eval_one_epoch()
        self.assertEqual(first, second)
        self.assertEqual(set(first["distribution"]), {"meanflow"})
        self.assertNotIn("teacher_oracle", first["planning"])
        trainer.gradient_diagnostics()
        self.assertIn("meanflow_gradient_norm", trainer.history["gradient_conflict"][-1])
        self.assertEqual(before, state_sha256(trainer.policy.state_dict()))
        for expected, generator in zip(states, (trainer.fm_generator, trainer.student_generator)):
            self.assertTrue(torch.equal(expected, generator.get_state()))

    def test_resume_export_and_inference_identical(self):
        trainer = self.trainer()
        trainer.train_batch(self.batch)
        with tempfile.TemporaryDirectory() as directory:
            path, exported = Path(directory)/"full.pt", Path(directory)/"inference.pt"
            save_checkpoint(path, trainer)
            artifact = safe_load(path)
            self.assertEqual(artifact["format"], MEANFLOW_FORMAT)
            self.assertNotIn("optimizer_flow", artifact)
            self.assertIn("meanflow_rng", artifact)
            export_inference_checkpoint(path, exported)
            self.assertEqual(safe_load(exported)["format"], MEANFLOW_INFERENCE_FORMAT)
            for source in (path, exported):
                loaded = AeroFlowNetwork.from_checkpoint(source)
                expected = trainer.policy.inference(self.batch["depth"], self.batch["state"], noise=self.noise)
                actual = loaded.inference(self.batch["depth"], self.batch["state"], noise=self.noise)
                for key in expected:
                    torch.testing.assert_close(actual[key], expected[key], rtol=0, atol=0)
                self.assertTrue(torch.equal(actual["selected_index"], actual["c"].flatten(1).argmin(-1)))
            resumed = self.trainer()
            load_checkpoint(path, resumed)
            expected = trainer.train_batch(self.batch)
            actual = resumed.train_batch(self.batch)
            self.assertEqual(expected, actual)
            self.assertEqual(state_sha256(trainer.policy.state_dict()), state_sha256(resumed.policy.state_dict()))
            with self.assertRaisesRegex(ValueError, "Inference checkpoint"):
                load_checkpoint(exported, resumed)
            old_policy = AeroFlowNetwork(copy.deepcopy(self.base.aero), 16)
            with self.assertRaisesRegex(ValueError, "method mismatch"):
                load_initial_weights(old_policy, path, resumed.reference_aero_sha256)

    def test_bounded_train_resume_lifecycle(self):
        with tempfile.TemporaryDirectory() as directory:
            data = self.data()
            trainer = self.trainer(save_dir=directory, epochs=2, max_updates=1,
                                   gradient_interval=1, eval_interval=1, log_interval=1)
            with mock.patch("policy.aero_flow_train.AeroFlowData", return_value=data), \
                 mock.patch("policy.aero_flow_train.cache_inventory", return_value={}):
                trainer.train()
                self.assertEqual(trainer.run_dir.name, "AeroMeanFlowTIO_1")
                self.assertTrue((trainer.run_dir/"best.pt").is_file())
                self.assertEqual(list(trainer.run_dir.glob("best_step_*.pt")), [])
                self.assertEqual(safe_load(trainer.run_dir/"best_inference.pt")["format"], MEANFLOW_INFERENCE_FORMAT)
                resumed = self.trainer(save_dir=directory, epochs=2, max_updates=2,
                                       gradient_interval=1, eval_interval=1, log_interval=1)
                resumed.train(resume=trainer.run_dir/"final.pt")
                self.assertEqual(resumed.run_dir.name, "AeroMeanFlowTIO_2")
                self.assertEqual(resumed.progress["global_step"], 2)
                self.assertTrue((resumed.run_dir/"best.pt").is_file())
                self.assertEqual(list(resumed.run_dir.glob("best_step_*.pt")), [])
                summary = json.loads((resumed.run_dir/"run_summary.json").read_text())
                self.assertEqual(summary["status"], "complete")
                self.assertTrue(summary["frozen_aero_unchanged"])

    def test_resume_old_epoch_does_not_reuse_future_best(self):
        with tempfile.TemporaryDirectory() as directory:
            trainer = self.trainer()
            best = Path(directory)/"best.pt"
            epoch = Path(directory)/"epoch20.pth"
            trainer.best_checkpoint = str(best)
            trainer.best_selected_cost = 5.0
            trainer.progress["global_step"] = 20
            save_checkpoint(best, trainer)
            save_checkpoint(epoch, trainer)

            # 当 best 尚未覆盖时，正常保留该权重与分数。
            resumed = self.trainer()
            load_checkpoint(epoch, resumed)
            self.assertEqual(resumed.best_checkpoint, str(best))
            self.assertEqual(resumed.best_selected_cost, 5.0)

            trainer.progress["global_step"] = 30
            trainer.best_selected_cost = 4.0
            save_checkpoint(best, trainer)
            load_checkpoint(epoch, resumed)
            self.assertEqual(resumed.progress["global_step"], 20)
            self.assertIsNone(resumed.best_checkpoint)
            self.assertIsNone(resumed.best_selected_cost)
            self.assertEqual(safe_load(best)["progress"]["global_step"], 30)


if __name__ == "__main__":
    unittest.main()
