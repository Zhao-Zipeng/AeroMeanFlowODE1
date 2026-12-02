"""AERO-Flow e/c Student 的 CPU 合约测试；不冒充真实 ESDF/GPU 训练。

使用原 StateTransform、Poly5 矩阵与 YOPOLoss，仅将地图查询替换为解析场。
运行：python -m unittest tests.test_aero_flow_unified -v
"""

import copy
import math
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import torch
from torch.utils.data import DataLoader, Subset

from config.aero_flow_config import AeroFlowConfig, ROOT
from config.config import cfg
from eval.aero_flow_metrics import evaluate_collected, safety_metrics
from loss.aero_flow_loss import gradient_pair_metrics, student_objective
from loss.guidance_loss import GuidanceLoss
from loss.loss_function import YOPOLoss
from loss.safety_loss import SafetyLoss
from loss.smoothness_loss import SmoothnessLoss
from policy.aero_flow_checkpoint import (cache_inventory, create_run_directory, load_checkpoint, load_fm_teacher,
                                         save_checkpoint, save_inference_checkpoint, state_sha256)
from policy.aero_flow_dataset import epoch_indices, validate_target_identity
from policy.aero_flow_network import AeroFlowNetwork
from policy.aero_flow_train import AeroFlowTrainer, require_training_cuda
from policy.candidate_cost_training import listwise_ranking_cross_entropy
from policy.flow_planning import canonical_true_planning_cost, detached_softmin_planning_loss


class AnalyticSafety(SafetyLoss):
    def __init__(self, matrix):
        torch.nn.Module.__init__(self)
        self.traj_num, self._L = 15, matrix
        self.sgm_time, self.eval_points, self.device = cfg["sgm_time"], 30, matrix.device

    def get_distance_cost(self, positions, map_id):
        # 多地图 offset 有助于暴露 B/K/primitive 展开时的地图索引错误。
        return positions.square().sum(-1) + map_id[:, :1].to(positions)


def poly_objective():
    objective = YOPOLoss.__new__(YOPOLoss)
    torch.nn.Module.__init__(objective)
    objective.device = torch.device("cpu")
    objective.sgm_time = cfg["sgm_time"]
    objective._C, objective._B, objective._L, objective._R = objective.qp_generation()
    objective.smoothness_weight, objective.safety_weight, objective.goal_weight = cfg["ws"], cfg["wc"], cfg["wg"]
    objective.denormalize_weight(cfg["vel_max_train"])
    objective.smoothness_loss = SmoothnessLoss(objective._R)
    objective.safety_loss = AnalyticSafety(objective._L)
    objective.goal_loss = GuidanceLoss()
    return objective


def batch(n=2):
    mask = torch.ones(n, 15, 8, dtype=torch.bool)
    result = {"depth": torch.rand(n, 1, 96, 160), "state": torch.randn(n, 9) * .2,
              "position": torch.randn(n, 3), "rotation": torch.eye(3).repeat(n, 1, 1),
              "map_id": torch.zeros(n, 3, dtype=torch.long), "environment_id": torch.arange(n),
              "flow_target_params": torch.rand(n, 15, 8, 9) * 1.6 - .8,
              "flow_target_weights": torch.full((n, 15, 8), 1/8),
              "flow_target_valid_mask": mask, "flow_primitive_valid": mask.any(-1)}
    result["map_id"][:, 0] = torch.arange(n)
    return result


class AeroFlowTests(unittest.TestCase):
    """依次覆盖冻结表征、梯度边界、坐标/候选、评估、保存和完整训练生命周期。"""
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        torch.manual_seed(110)
        cls.base = AeroFlowNetwork.from_aero_checkpoint(
            ROOT / "saved/YopoDROMoE_27/epoch150.pth", student_hidden_dim=32)

    def setUp(self):
        torch.manual_seed(111)
        self.policy = copy.deepcopy(self.base)
        self.config = AeroFlowConfig(device="cpu", student_hidden_dim=32, num_workers=0, wandb_mode="disabled")
        self.trainer = AeroFlowTrainer(self.config, self.policy, poly_objective())
        self.batch = batch()
        self.condition = self.trainer.condition(self.batch)
        self.noise = torch.randn(2, 15, 4, 9)

    def hashes(self):
        return [state_sha256(module.state_dict()) for module in
                (self.policy.aero, self.policy.flow_head, self.policy.student_head)]

    def test_original_checkpoint_and_frozen_buffers(self):
        expected = torch.load(self.config.path("aero_checkpoint"), map_location="cpu", weights_only=True)
        self.assertEqual(state_sha256(expected), state_sha256(self.policy.aero.state_dict()))
        original = state_sha256(self.policy.aero.state_dict())
        self.policy.train()
        self.policy(self.batch["depth"], self.batch["state"], noise=self.noise)
        self.assertFalse(self.policy.aero.training)
        self.assertTrue(all(not p.requires_grad for p in self.policy.aero.parameters()))
        self.assertEqual(original, state_sha256(self.policy.aero.state_dict()))

    def test_optimizer_partition(self):
        first = {id(p) for g in self.trainer.optimizer_flow.param_groups for p in g["params"]}
        second = {id(p) for g in self.trainer.optimizer_student.param_groups for p in g["params"]}
        self.assertFalse(first & second)
        self.assertEqual(first | second, {id(p) for p in self.policy.parameters() if p.requires_grad})

    def test_fm_only_changes_teacher(self):
        before = self.hashes()
        self.trainer.fm_step(self.batch, self.condition)
        after = self.hashes()
        self.assertEqual(before[0], after[0])
        self.assertNotEqual(before[1], after[1])
        self.assertEqual(before[2], after[2])
        self.assertTrue(all(p.grad is None for p in self.policy.student_head.parameters()))

    def test_student_only_changes_student(self):
        before = self.hashes()
        self.trainer.student_step(self.batch, self.condition)
        after = self.hashes()
        self.assertEqual(before[:2], after[:2])
        self.assertNotEqual(before[2], after[2])
        self.assertTrue(all(p.grad is None for p in self.policy.flow_head.parameters()))

    def test_score_updates_shared_trunk_but_not_terminal_branch_or_label(self):
        _, terms, details, prediction, costs, _ = self.trainer.forward_and_compute_loss(
            self.batch, self.condition, self.noise)
        prediction["e"].retain_grad()
        costs["total"].retain_grad()
        terms["score_system"].backward()
        self.assertIsNone(prediction["e"].grad)
        self.assertIsNone(costs["total"].grad)
        self.assertFalse(details["score_label"].requires_grad)
        self.assertTrue(all(p.grad is None for p in self.policy.student_head.e_branch.parameters()))
        self.assertTrue(any(p.grad is not None and p.grad.abs().sum() > 0
                            for p in self.policy.student_head.shared_trunk.parameters()))
        self.assertTrue(any(p.grad is not None for p in self.policy.student_head.c_branch.parameters()))

    def test_planning_gradient_and_detached_softmin(self):
        _, terms, details, prediction, costs, _ = self.trainer.forward_and_compute_loss(
            self.batch, self.condition, self.noise)
        self.assertTrue(costs["total"].requires_grad)
        self.assertFalse(details["plan_weights"].requires_grad)
        prediction["e"].retain_grad()
        terms["trajectory"].backward()
        self.assertGreater(prediction["e"].grad.abs().sum().item(), 0)
        self.assertTrue(all(p.grad is None for p in self.policy.student_head.c_branch.parameters()))

    def test_logged_sublosses_reconstruct_actual_objectives(self):
        _, terms, _, _, _, _ = self.trainer.forward_and_compute_loss(self.batch, self.condition, self.noise)
        torch.testing.assert_close(terms["trajectory"], sum(
            terms[f"trajectory_component/{name}"] for name in ("safe", "smooth", "goal")))
        torch.testing.assert_close(terms["student_total"], sum(
            terms[f"weighted/{name}"] for name in ("distill", "trajectory", "score_system")))
        torch.testing.assert_close(terms["weighted/score_system"], sum(
            terms[f"weighted/{name}"] for name in ("score", "ranking", "safety", "safety_ranking")))
        dimensions = [value for name, value in terms.items() if name.startswith("distill_dimension/")]
        torch.testing.assert_close(terms["distill"], torch.stack(dimensions).mean())
        fm, _, dimensions = self.trainer.fm_step(self.batch, self.condition)
        self.assertAlmostEqual(fm, sum(dimensions.values()) / 9, places=6)

    def test_teacher_pairing_and_fresh_forward(self):
        before = state_sha256(self.policy.flow_head.state_dict())
        seen = []
        original = self.policy.teacher_terminal
        def capture(condition, noise, num_steps):
            seen.append(state_sha256(self.policy.flow_head.state_dict()))
            return original(condition, noise, num_steps)
        with mock.patch.object(self.policy, "teacher_terminal", side_effect=capture):
            self.trainer.train_batch(self.batch)
        self.assertNotEqual(seen[0], before)
        self.assertEqual(seen[0], state_sha256(self.policy.flow_head.state_dict()))
        _, _, _, prediction, _, teacher = self.trainer.forward_and_compute_loss(self.batch, self.condition, self.noise)
        self.assertFalse(teacher.requires_grad)
        self.assertTrue(torch.equal(teacher, original(self.condition, self.noise, 4)))
        self.assertEqual(prediction["e"].shape, teacher.shape)

    def test_e_c_shapes_noise_sensitivity_and_determinism(self):
        a = self.policy.student_head(self.condition, self.noise)
        b = self.policy.student_head(self.condition, self.noise)
        self.assertEqual(a["e"].shape, (2, 15, 4, 9))
        for key in ("c", "c_safe"):
            self.assertEqual(a[key].shape, (2, 15, 4))
            self.assertTrue((a[key] > 0).all())
            self.assertTrue(torch.equal(a[key], b[key]))
        self.assertFalse(torch.equal(a["e"][:, :, 0], a["e"][:, :, 1]))
        self.assertFalse(torch.equal(a["c"][:, :, 0], a["c"][:, :, 1]))

    def test_distillation_raw_oor_retains_gradient(self):
        raw = torch.full((1, 15, 2, 9), 2., requires_grad=True)
        teacher = torch.full_like(raw, .5)
        loss = torch.nn.functional.mse_loss(raw, teacher)
        loss.backward()
        self.assertTrue((raw.grad > 0).all())
        self.assertEqual(raw.clamp(-1, 1).max().item(), 1.)

    def test_canonical_cost_candidate_and_batch_independence(self):
        e = torch.rand(2, 15, 3, 9) * 1.6 - .8
        full = canonical_true_planning_cost(self.policy, self.trainer.yopo_loss, e, self.batch)
        for slot in range(3):
            single = canonical_true_planning_cost(self.policy, self.trainer.yopo_loss, e[:, :, slot:slot+1], self.batch)
            torch.testing.assert_close(full["total"][:, :, slot:slot+1], single["total"])
        torch.testing.assert_close(full["total"], sum(full["components"].values()))

    def test_listwise_ranks_across_all_primitives_and_slots(self):
        target = torch.arange(30.).reshape(1, 15, 2)
        valid = torch.ones_like(target, dtype=torch.bool)
        good, info = listwise_ranking_cross_entropy(target, target, valid)
        bad, _ = listwise_ranking_cross_entropy(-target, target, valid)
        self.assertLess(good.item(), bad.item())
        torch.testing.assert_close(info["true_ranking_target"], torch.softmax(-target.flatten(1)/.2, -1))
        self.assertEqual(info["ranking_scope"], 30)

    def test_extreme_rank_logits_remain_finite(self):
        target = torch.linspace(0, 1e5, 30).reshape(1, 15, 2)
        pred = (-target).requires_grad_()
        loss, _ = listwise_ranking_cross_entropy(pred, target, torch.ones_like(target, dtype=torch.bool))
        loss.backward()
        self.assertTrue(torch.isfinite(loss))
        self.assertTrue(torch.isfinite(pred.grad).all())

    def test_softmin_gradient_is_detached_weights(self):
        costs = torch.rand(1, 15, 4, requires_grad=True)
        loss, details = detached_softmin_planning_loss(costs, torch.ones_like(costs, dtype=torch.bool))
        gradient, = torch.autograd.grad(loss, costs)
        torch.testing.assert_close(gradient, details["plan_weights"] / 15)

    def test_teacher_target_must_not_have_graph(self):
        _, _, _, pred, costs, teacher = self.trainer.forward_and_compute_loss(self.batch, self.condition, self.noise)
        with self.assertRaisesRegex(ValueError, "detached"):
            student_objective(pred, teacher.requires_grad_(), costs, self.config)

    def test_inference_uses_only_student_and_global_c_argmin(self):
        with mock.patch.object(self.policy.flow_head, "sample", side_effect=AssertionError("Teacher used online")):
            result = self.policy.inference(self.batch["depth"], self.batch["state"], noise=self.noise)
        torch.testing.assert_close(result["selected_index"], result["c"].flatten(1).argmin(-1))
        self.assertEqual(result["selected_terminal"].shape, (2, 9))
        self.assertTrue((result["selected_e"].abs() <= 1).all())

    def test_gradient_conflict_does_not_populate_grads(self):
        p = torch.tensor([1., 2.], requires_grad=True)
        result = gradient_pair_metrics(p.sum(), -p.sum(), [p])
        self.assertAlmostEqual(result["cosine"], -1., places=6)
        self.assertIsNone(p.grad)
        zero = gradient_pair_metrics((p*0).sum(), p.sum(), [p])
        self.assertIsNone(zero["cosine"])

    def test_large_finite_gradients_have_finite_diagnostics(self):
        # 梯度 1e20 本身是有限 float32，但直接 square() 会溢出；诊断归约应使用 double。
        p = torch.nn.Parameter(torch.ones(2))
        module = torch.nn.ParameterList([p])
        p.grad = torch.full_like(p, 1e20)
        norm = self.trainer.check_gradients(module)
        self.assertTrue(math.isfinite(norm))
        before = p.grad.clone()
        result = gradient_pair_metrics((p * 1e20).sum(), -(p * 1e20).sum(), [p])
        self.assertAlmostEqual(result["cosine"], -1., places=6)
        self.assertTrue(math.isfinite(result["distill_gradient_norm"]))
        torch.testing.assert_close(p.grad, before)  # 诊断不能修改已存在的训练梯度。

    def test_all_invalid_fm_skips_teacher_but_student_can_train(self):
        invalid = {key: value.clone() for key, value in self.batch.items()}
        invalid["flow_target_weights"].zero_()
        invalid["flow_target_valid_mask"].zero_()
        invalid["flow_primitive_valid"].zero_()
        before = self.hashes()
        with self.assertWarnsRegex(RuntimeWarning, "No valid Flow"):
            record = self.trainer.train_batch(invalid)
        after = self.hashes()
        self.assertEqual(before[:2], after[:2])
        self.assertNotEqual(before[2], after[2])
        self.assertIsNone(record["fm"])
        self.assertEqual(self.trainer.progress["fm_updates"], 0)
        self.assertEqual(self.trainer.progress["student_updates"], 1)

    def test_inference_candidate_index_matches_physical_terminal(self):
        # 用每条候选不同的终端与指定 winner 暴露 primitive-major / sample-major 混淆。
        e = torch.linspace(-.8, .8, 2 * 15 * 3 * 9).reshape(2, 15, 3, 9)
        c = torch.ones(2, 15, 3)
        c[0, 7, 2], c[1, 13, 1] = 0., 0.
        with mock.patch.object(self.policy.student_head, "forward", return_value={"e": e, "c": c, "c_safe": c}):
            result = self.policy.inference(self.batch["depth"], self.batch["state"], num_samples=3)
        physical = self.policy.state_transform.pred_to_endstate_flow(e)
        torch.testing.assert_close(result["primitive_index"], torch.tensor([7, 13]))
        torch.testing.assert_close(result["sample_index"], torch.tensor([2, 1]))
        torch.testing.assert_close(result["selected_terminal"], torch.stack([physical[0, 7, 2], physical[1, 13, 1]]))

    def test_validation_and_gradient_diagnostics_preserve_training_rng(self):
        # 使用真实评估函数与解析地图，检查验证频率改变不会消费 FM/Student 专用 RNG。
        samples = [{key: value[i] for key, value in self.batch.items()} for i in range(2)]
        noises = torch.randn(2, 15, 8, 9)
        self.trainer.data = mock.Mock()
        self.trainer.data.fixed_datasets = {"train": samples, "val": samples}
        self.trainer.data.noises = {"train": noises, "val": noises}
        self.trainer.data.loader = lambda dataset: DataLoader(
            dataset, batch_size=2, generator=torch.Generator().manual_seed(1))
        before_hashes = self.hashes()
        fm_rng = self.trainer.fm_generator.get_state().clone()
        student_rng = self.trainer.student_generator.get_state().clone()
        global_rng = torch.get_rng_state().clone()
        metrics = self.trainer.eval_one_epoch("val")
        self.trainer.gradient_diagnostics()
        self.assertEqual(metrics["observations"], 2)
        self.assertEqual(before_hashes, self.hashes())
        self.assertTrue(torch.equal(fm_rng, self.trainer.fm_generator.get_state()))
        self.assertTrue(torch.equal(student_rng, self.trainer.student_generator.get_state()))
        self.assertTrue(torch.equal(global_rng, torch.get_rng_state()))
        self.assertTrue(all(p.grad is None for p in self.policy.parameters()))

    def test_resume_matches_next_uninterrupted_update(self):
        self.trainer.train_batch(self.batch)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "checkpoint.pt"
            save_checkpoint(path, self.trainer)
            expected = self.trainer.train_batch(self.batch)
            expected_hashes = self.hashes()
            load_checkpoint(path, self.trainer)
            actual = self.trainer.train_batch(self.batch)
            self.assertEqual(expected, actual)
            self.assertEqual(expected_hashes, self.hashes())
            self.assertEqual(self.trainer.progress["global_step"], 2)

    def test_standalone_inference_checkpoint_round_trip(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "checkpoint.pt"
            save_inference_checkpoint(path, self.trainer)
            loaded = AeroFlowNetwork.from_checkpoint(path)
            actual = loaded.inference(self.batch["depth"], self.batch["state"], noise=self.noise)
            expected = self.policy.inference(self.batch["depth"], self.batch["state"], noise=self.noise)
            torch.testing.assert_close(actual["e"], expected["e"], rtol=0, atol=0)
            torch.testing.assert_close(actual["c"], expected["c"], rtol=0, atol=0)
            self.assertFalse(any(p.requires_grad for p in loaded.parameters()))

    def test_complete_training_lifecycle_and_resume_with_small_fixture(self):
        # 这是两条合成 observation 的集成测试，不读取/替代正式训练数据或 ESDF。
        samples = [{key: value[i] for key, value in self.batch.items()} for i in range(2)]
        configuration = self.config
        class TinyData:
            identity = {}
            train_dataset = samples
            fixed_datasets = {"train": samples, "val": samples}
            noises = {split: torch.randn(2, 15, 8, 9) for split in ("train", "val")}
            def loader(self, dataset):
                return DataLoader(dataset, batch_size=1, shuffle=False)
            def train_loader(self, epoch, offset):
                return self.loader(Subset(samples, epoch_indices(2, configuration.seed, epoch, offset)))
        with tempfile.TemporaryDirectory() as directory:
            self.config.run_dir = None
            self.config.save_dir = directory
            self.config.batch_size = 1  # 与 TinyData 的真实 batch 大小一致，验证进度计数。
            self.assertEqual(self.config.initialization, "aero_only")
            self.config.epochs, self.config.max_updates = 1, 1
            self.config.gradient_interval = 1
            with mock.patch("policy.aero_flow_train.AeroFlowData", return_value=TinyData()), \
                    mock.patch("policy.aero_flow_train.cache_inventory", return_value={"fixture": True}), \
                    mock.patch("policy.aero_flow_train.load_fm_teacher", side_effect=AssertionError("Old Flow loaded")), \
                    mock.patch("policy.aero_flow_train.AeroFlowProgress") as display_type, \
                    mock.patch("policy.aero_flow_train.AeroFlowWandbLogger") as logger_type:
                self.trainer.train()
                first_run = self.trainer.run_dir
                self.assertEqual(first_run.name, "AeroFlow_0")
                checkpoint = first_run / "final.pt"
                self.assertTrue((first_run / "best_inference.pt").is_file())
                self.assertTrue((first_run / "final_inference.pt").is_file())
                deployed_final = torch.load(first_run / "final_inference.pt", weights_only=True)
                self.assertEqual(state_sha256(deployed_final["policy"]), state_sha256(self.policy.state_dict()))
                self.assertEqual(self.trainer.progress["offset"], 1)
                self.assertTrue((first_run / "gradient_conflict_metrics.json").exists())
                self.assertFalse((first_run / "epoch1.pth").exists())
                self.config.max_updates = 0
                self.trainer.train(resume=checkpoint)
                self.assertEqual(self.trainer.progress["epoch"], 1)
                self.assertEqual(self.trainer.progress["offset"], 0)
                self.assertEqual(self.trainer.progress["global_step"], 2)
                self.assertEqual(self.trainer.run_dir.name, "AeroFlow_1")
                self.assertTrue((self.trainer.run_dir / "best.pt").exists())
                resumed_best = torch.load(self.trainer.run_dir / "best.pt", weights_only=True)
                deployed_best = torch.load(self.trainer.run_dir / "best_inference.pt", weights_only=True)
                self.assertEqual(state_sha256(deployed_best["policy"]), state_sha256(resumed_best["policy"]))
                self.assertTrue((self.trainer.run_dir / "run_summary.json").exists())
                # epoch 快照每 20 轮保存；完成第一轮的训练状态由必生成的 final 验证。
                self.assertFalse((self.trainer.run_dir / "epoch1.pth").exists())
                final = torch.load(self.trainer.run_dir / "final.pt", weights_only=True)
                self.assertEqual(final["progress"]["epoch"], 1)
                self.assertEqual(final["progress"]["offset"], 0)
                self.assertEqual(final["progress"]["global_step"], 2)
                self.assertIn("optimizer_flow", final)
                self.assertIn("optimizer_student", final)
                self.assertNotIn("history", final)
                self.assertEqual(final["history_scope"], "current_run")
                self.assertEqual(len(self.trainer.history["training"]), 1)
                logger = logger_type.return_value
                self.assertEqual(logger.finish.call_count, 2)
                self.assertEqual(logger.log_training.call_count, 2)
                self.assertEqual(logger.log_gradients.call_count, 2)
                evaluation = logger.log_evaluation.call_args.args[0]
                self.assertIn("score_system", evaluation["val"]["loss"])
                self.assertIn("trajectory_component/safe", evaluation["val"]["loss"])
                display = display_type.return_value.__enter__.return_value
                self.assertEqual(display.prepare_training.call_args_list,
                                 [mock.call(1, 0), mock.call(2, 1)])
                self.assertEqual(display.update_training.call_args_list,
                                 [mock.call(1, 1), mock.call(2, 2)])
                display.start_epoch.assert_any_call(1, 1, 2, 1)
                display.start_validation.assert_any_call("val", 2)

    def test_training_error_finishes_wandb_as_failed(self):
        logger = mock.Mock()
        def fail_run(resume):
            self.trainer.wandb_logger = logger
            raise RuntimeError("synthetic training failure")
        with mock.patch.object(self.trainer, "_train_run", side_effect=fail_run):
            with self.assertRaisesRegex(RuntimeError, "synthetic training failure"):
                self.trainer.train()
        logger.finish.assert_called_once_with(exit_code=1)

    def test_pre_wandb_checkpoint_can_resume_with_new_logging_settings(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "checkpoint.pt"
            save_checkpoint(path, self.trainer)
            artifact = torch.load(path, weights_only=True)
            artifact["configuration"] = {key: value for key, value in artifact["configuration"].items()
                                         if not key.startswith("wandb_")}
            torch.save(artifact, path)
            self.config.wandb_project = "changed-project"
            load_checkpoint(path, self.trainer)

    def test_resume_rejects_changed_objective(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "checkpoint.pt"
            save_checkpoint(path, self.trainer)
            self.config.lambda_distill = 9.
            with self.assertRaisesRegex(ValueError, "lambda_distill"):
                load_checkpoint(path, self.trainer)

    def test_epoch_resume_order_includes_last_partial_batch(self):
        whole = epoch_indices(13, 42, 2)
        self.assertEqual(whole[8:], epoch_indices(13, 42, 2, 8))
        self.assertEqual(sorted(whole), list(range(13)))

    def test_real_target_identity_and_pure_fm_warm_start(self):
        identity = validate_target_identity(self.config.path("cache_dir"), self.config.path("aero_checkpoint"))
        before = state_sha256(self.policy.flow_head.state_dict())
        student_before = state_sha256(self.policy.student_head.state_dict())
        # 保留真实缓存来源检查；加载契约使用独立 fixture，不依赖已清理的历史训练产物。
        teacher = copy.deepcopy(self.policy.flow_head)
        with torch.no_grad():
            next(teacher.parameters()).add_(.01)
        expected = state_sha256(teacher.state_dict())
        artifact = {"phase": "7.10C-gpu-pure-fm-full", "identity": dict(identity),
                    "flow_head": teacher.state_dict()}
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "teacher.pt"
            torch.save(artifact, path)
            load_fm_teacher(self.policy, path, identity)
            self.assertNotEqual(before, state_sha256(self.policy.flow_head.state_dict()))
            self.assertEqual(expected, state_sha256(self.policy.flow_head.state_dict()))
            self.assertEqual(student_before, state_sha256(self.policy.student_head.state_dict()))
            for key in ("aero_checkpoint_sha256", "target_v2_generation_fingerprint_sha256",
                        "target_v2_manifest_sha256"):
                with self.subTest(identity_key=key):
                    artifact["identity"] = {**identity, key: "mismatched-source"}
                    torch.save(artifact, path)
                    with self.assertRaisesRegex(ValueError, "Teacher checkpoint identity mismatch"):
                        load_fm_teacher(self.policy, path, identity)
                    self.assertEqual(expected, state_sha256(self.policy.flow_head.state_dict()))

    def test_aero_only_has_random_trainable_heads(self):
        self.config.initialization = "aero_only"
        self.assertTrue(all(p.requires_grad for p in self.policy.flow_head.parameters()))
        self.assertTrue(all(p.requires_grad for p in self.policy.student_head.parameters()))
        self.assertEqual(state_sha256(self.policy.flow_head.state_dict()), state_sha256(self.base.flow_head.state_dict()))

    def test_defaults_train_flow_and_student_from_scratch(self):
        for configuration in (AeroFlowConfig().validate(), AeroFlowConfig.from_yaml(ROOT / "config/aero_flow.yaml")):
            self.assertEqual(configuration.initialization, "aero_only")
            self.assertIsNone(configuration.flow_checkpoint)
            self.assertIsNone(configuration.run_dir)
            self.assertEqual(configuration.path("save_dir"), ROOT / "saved")
        with self.assertRaisesRegex(ValueError, "explicit flow_checkpoint"):
            AeroFlowConfig(initialization="warm_start").validate()
        with self.assertRaisesRegex(ValueError, "flow_checkpoint must be null"):
            AeroFlowConfig(flow_checkpoint="old-flow.pt").validate()

    def test_run_directory_numbering_preserves_existing_runs(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for name in ("AeroFlow_0", "AeroFlow_4", "YopoDROMoE_99", "AeroFlow_backup"):
                (root / name).mkdir()
            marker = root / "AeroFlow_4/keep.txt"
            marker.write_text("existing experiment")
            configuration = AeroFlowConfig(save_dir=directory)
            self.assertEqual(create_run_directory(configuration).name, "AeroFlow_5")
            self.assertEqual(create_run_directory(configuration).name, "AeroFlow_6")
            self.assertEqual(marker.read_text(), "existing experiment")
            configuration.run_dir = str(root / "AeroFlow_4")
            with self.assertRaises(FileExistsError):
                create_run_directory(configuration)

    def test_parallel_runs_get_distinct_directories(self):
        from concurrent.futures import ThreadPoolExecutor
        with tempfile.TemporaryDirectory() as directory:
            configuration = AeroFlowConfig(save_dir=directory)
            with ThreadPoolExecutor(max_workers=4) as executor:
                paths = list(executor.map(lambda _: create_run_directory(configuration), range(4)))
            self.assertEqual(len(set(paths)), 4)
            self.assertEqual({path.name for path in paths}, {f"AeroFlow_{i}" for i in range(4)})

    def test_inventory_reads_without_writing(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for split in ("train", "val"):
                (root / split).mkdir()
            for name in ("metadata.yaml", "manifest.json"):
                (root / name).write_text("{}")
            source = root / "train/example.npz"
            source.write_bytes(b"fixture")
            stat = source.stat()
            self.assertEqual(cache_inventory(root), cache_inventory(root))
            self.assertEqual(stat.st_mtime_ns, source.stat().st_mtime_ns)

    def test_safety_gap_and_pure_safety_regret_differ(self):
        total = torch.tensor([[[1., 2.]]]).expand(1, 15, 2).clone()
        safe = torch.tensor([[[.9, .1]]]).expand_as(total).clone()
        c = -total
        result = safety_metrics(c, safe, {"total": total, "components": {"safe": safe}})
        self.assertLess(result["safety_gap_vs_total_oracle"]["mean"], 0)
        self.assertEqual(result["pure_safety_regret"]["mean"], 0)

    def test_existing_esdf_outside_domain_cost_is_zero_not_safety_guarantee(self):
        # 记录被 Target V2 沿用的真实查询规则，不把域外零成本误解释为安全。
        # 此测试只用合成固定网格调用原 _query_sdf，不读取/修改任何正式地图。
        objective = self.trainer.yopo_loss.safety_loss
        objective.voxel_size, objective.d0, objective.r = 1., 1.2, .6
        positions = torch.tensor([[[5., 5., 5.], [100., 100., 100.]]])
        cost = objective._query_sdf(positions, torch.zeros(1, 1, 11, 11, 11),
                                    torch.zeros(1, 3), torch.full((1, 3), 11.))
        self.assertGreater(cost[0, 0].item(), 0.)
        self.assertEqual(cost[0, 1].item(), 0.)

    def test_collected_evaluation_is_json_finite(self):
        import json
        with torch.no_grad():
            _, _, _, pred, costs, teacher = self.trainer.forward_and_compute_loss(self.batch, self.condition, self.noise)
            aero_e, aero_scores = self.policy.baseline_from_condition(self.condition)
            aero = canonical_true_planning_cost(self.policy, self.trainer.yopo_loss, aero_e, self.batch)
            teacher_costs = canonical_true_planning_cost(self.policy, self.trainer.yopo_loss, teacher, self.batch)
            values = {"c": pred["c"], "c_safe": pred["c_safe"], "student_e": pred["e"],
                      "teacher_e": teacher, "true_total": costs["total"], "aero_total": aero["total"],
                      "aero_scores": aero_scores, "teacher_total": teacher_costs["total"],
                      "environment_id": self.batch["environment_id"], "target": self.batch["flow_target_params"],
                      "target_mask": self.batch["flow_target_valid_mask"], "target_weights": self.batch["flow_target_weights"]}
            values.update({f"true_{key}": value for key, value in costs["components"].items()})
            result = evaluate_collected(values, self.policy.state_transform)
            json.dumps(result, allow_nan=False)
            self.assertEqual(result["selection"]["global"]["observations"], 2)

    def test_formal_entry_never_falls_back_to_cpu(self):
        with self.assertRaisesRegex(RuntimeError, "CUDA"):
            require_training_cuda("cpu")

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA unavailable; CPU tests do not substitute GPU validation")
    def test_cuda_student_forward_backward(self):
        head = copy.deepcopy(self.policy.student_head).cuda()
        prediction = head(self.condition.cuda(), self.noise.cuda())
        (prediction["e"].square().mean() + prediction["c"].mean()).backward()
        self.assertTrue(all(torch.isfinite(p.grad).all() for p in head.parameters() if p.grad is not None))


if __name__ == "__main__":
    unittest.main()
