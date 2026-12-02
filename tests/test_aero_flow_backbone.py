"""CPU contracts for optional AERO-Flow encoder training.

Keep the actual AERO fusion, Student/Teacher, decoding, losses and optimizers;
replace only the expensive image CNN with a small network with the same stage
names. No saved production checkpoint, ROS, CUDA or dataset is required.
"""

import copy
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import torch
from torch import nn

from config.aero_flow_config import AeroFlowConfig
from policy.aero_flow_checkpoint import (INFERENCE_FORMAT, export_inference_checkpoint, load_checkpoint,
                                         safe_load, save_checkpoint, save_inference_checkpoint, state_sha256)
from policy.aero_flow_network import AeroFlowNetwork
from policy.aero_flow_train import AeroFlowTrainer
from policy.yopo_network_moe import YopoNetworkMoEV2
from tests.test_aero_flow_unified import batch, poly_objective


class TinyImageCNN(nn.Module):
    """Preserve stage boundaries and BN buffers, including in trainable stages."""

    def __init__(self, output_dim):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 8, 1)
        self.bn1 = nn.BatchNorm2d(8)
        for name in ("layer1", "layer2", "layer3", "layer4"):
            setattr(self, name, nn.Sequential(nn.Conv2d(8, 8, 1), nn.BatchNorm2d(8), nn.SiLU()))
        self.output_layer = nn.Conv2d(8, output_dim, 1, bias=False)

    def forward(self, depth):
        value = torch.nn.functional.adaptive_avg_pool2d(depth, (3, 5))
        value = torch.nn.functional.silu(self.bn1(self.conv1(value)))
        for name in ("layer1", "layer2", "layer3", "layer4"):
            value = getattr(self, name)(value)
        return self.output_layer(value)


class TinyImageBackbone(nn.Module):
    def __init__(self, output_dim):
        super().__init__()
        self.cnn = TinyImageCNN(output_dim)

    def forward(self, depth):
        return self.cnn(depth)


def cloned_state(module):
    return {name: value.detach().clone() for name, value in module.state_dict().items()}


class AeroFlowBackboneTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.previous_threads = torch.get_num_threads()
        torch.set_num_threads(2)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.previous_threads)

    def setUp(self):
        torch.manual_seed(183)
        patcher = mock.patch("policy.yopo_network_moe.YopoBackbone", TinyImageBackbone)
        patcher.start()
        self.addCleanup(patcher.stop)
        aero = YopoNetworkMoEV2(hidden_state=8, num_experts=2, fusion_hidden_dim=16,
                                use_flow_matching=False)
        self.base = AeroFlowNetwork(aero, student_hidden_dim=16)
        self.batch = batch(2)
        self.noise = torch.randn(2, 15, 2, 9)

    def trainer(self, mode="frozen", **overrides):
        values = dict(device="cpu", student_hidden_dim=16, num_workers=0,
                      k_train=2, k_eval=2, backbone_mode=mode, backbone_lr=1e-5,
                      wandb_mode="disabled", progress_bar=False)
        values.update(overrides)
        return AeroFlowTrainer(AeroFlowConfig(**values), copy.deepcopy(self.base), poly_objective())

    @staticmethod
    def expected_encoder_names(policy, mode):
        prefixes = {
            "frozen": (),
            "partial": ("image_backbone.cnn.layer4.", "image_backbone.cnn.output_layer.", "fusion_moe."),
            "full": ("image_backbone.", "fusion_moe."),
        }[mode]
        return {name for name, _ in policy.aero.named_parameters() if name.startswith(prefixes)}

    def test_mode_scope_optimizer_coverage_and_learning_rates(self):
        for mode in ("frozen", "partial", "full"):
            with self.subTest(mode=mode):
                trainer = self.trainer(mode)
                policy = trainer.policy
                expected = self.expected_encoder_names(policy, mode)
                self.assertEqual(expected, {name for name, p in policy.aero.named_parameters() if p.requires_grad})
                flow_ids = {id(p) for group in trainer.optimizer_flow.param_groups for p in group["params"]}
                student_ids = {id(p) for group in trainer.optimizer_student.param_groups for p in group["params"]}
                self.assertFalse(flow_ids & student_ids)
                self.assertEqual(flow_ids, {id(p) for p in policy.flow_head.parameters()})
                self.assertEqual(flow_ids | student_ids, {id(p) for p in policy.parameters() if p.requires_grad})
                rates = {id(p): group["lr"] for group in trainer.optimizer_student.param_groups for p in group["params"]}
                for p in policy.student_head.parameters():
                    self.assertEqual(rates[id(p)], trainer.configuration.student_lr)
                for name, p in policy.aero.named_parameters():
                    if name in expected:
                        self.assertEqual(rates[id(p)], trainer.configuration.backbone_lr)
                condition = trainer.condition(self.batch)
                self.assertEqual(condition.requires_grad, mode != "frozen")

    def test_fm_does_not_update_encoder_or_consume_its_student_graph(self):
        for mode in ("frozen", "partial", "full"):
            with self.subTest(mode=mode):
                trainer = self.trainer(mode)
                condition = trainer.condition(self.batch)
                before_aero = state_sha256(trainer.policy.aero.state_dict())
                before_teacher = state_sha256(trainer.policy.flow_head.state_dict())
                before_student = state_sha256(trainer.policy.student_head.state_dict())
                trainer.fm_step(self.batch, condition)
                self.assertEqual(before_aero, state_sha256(trainer.policy.aero.state_dict()))
                self.assertNotEqual(before_teacher, state_sha256(trainer.policy.flow_head.state_dict()))
                self.assertEqual(before_student, state_sha256(trainer.policy.student_head.state_dict()))
                self.assertTrue(all(p.grad is None for p in trainer.policy.aero.parameters()))
                # A retained encoder graph must remain usable after the detached FM step.
                trainer.student_step(self.batch, condition)
                self.assertEqual(trainer.progress["fm_updates"], 1)
                self.assertEqual(trainer.progress["student_updates"], 1)

    def test_student_changes_only_allowed_stages_and_keeps_all_buffers(self):
        for mode in ("frozen", "partial", "full"):
            with self.subTest(mode=mode):
                trainer = self.trainer(mode)
                policy = trainer.policy
                before = cloned_state(policy.aero)
                expected = self.expected_encoder_names(policy, mode)
                before_teacher = state_sha256(policy.flow_head.state_dict())
                before_student = state_sha256(policy.student_head.state_dict())
                frozen_hash = state_sha256(policy.frozen_aero_state())
                policy.train()
                trainer.student_step(self.batch, trainer.condition(self.batch))
                changed = {name for name, value in policy.aero.state_dict().items()
                           if not torch.equal(before[name], value)}
                self.assertFalse(changed - expected)
                self.assertEqual(bool(changed), mode != "frozen")
                if mode != "frozen":
                    for prefix in ("image_backbone.cnn.layer4.", "image_backbone.cnn.output_layer.", "fusion_moe."):
                        self.assertTrue(any(name.startswith(prefix) for name in changed), prefix)
                if mode == "full":
                    self.assertTrue(any(name.startswith("image_backbone.cnn.conv1.") for name in changed))
                self.assertEqual(frozen_hash, state_sha256(policy.frozen_aero_state()))
                self.assertEqual(before_teacher, state_sha256(policy.flow_head.state_dict()))
                self.assertNotEqual(before_student, state_sha256(policy.student_head.state_dict()))
                self.assertTrue(all(not module.training for module in policy.aero.modules()
                                    if isinstance(module, nn.modules.batchnorm._BatchNorm)))
                self.assertTrue(all(not p.requires_grad for p in policy.aero.yopo_head.parameters()))

    def test_frozen_state_contains_every_buffer_and_only_frozen_parameters(self):
        for mode in ("frozen", "partial", "full"):
            with self.subTest(mode=mode):
                policy = self.trainer(mode).policy
                expected = {name for name, p in policy.aero.named_parameters() if not p.requires_grad}
                expected.update(name for name, _ in policy.aero.named_buffers())
                self.assertEqual(set(policy.frozen_aero_state()), expected)

    def test_switching_scope_refreezes_previously_trainable_stages(self):
        policy = copy.deepcopy(self.base)
        for mode in ("full", "partial", "frozen", "partial"):
            with self.subTest(mode=mode):
                policy.configure_backbone(mode)
                policy.train()
                self.assertEqual(self.expected_encoder_names(policy, mode),
                                 {name for name, p in policy.aero.named_parameters() if p.requires_grad})
                self.assertTrue(all(not module.training for module in policy.aero.modules()
                                    if isinstance(module, nn.modules.batchnorm._BatchNorm)))

    def test_reference_aero_stays_independent_when_encoder_learns(self):
        for mode in ("partial", "full"):
            with self.subTest(mode=mode):
                trainer = self.trainer(mode)
                reference = trainer.reference_aero
                self.assertIsNot(reference, trainer.policy.aero)
                self.assertFalse(reference.training)
                self.assertTrue(all(not p.requires_grad for p in reference.parameters()))
                initial = state_sha256(reference.state_dict())
                self.assertEqual(initial, state_sha256(trainer.policy.aero.state_dict()))
                trainer.data = SimpleNamespace(fixed_datasets={"val": range(2)},
                                               noises={"val": self.noise}, loader=lambda _: [self.batch])
                before = trainer.eval_one_epoch("val")["selection"]["global"]["selection"]["J_AERO_selected_true"]
                trainer.train_batch(self.batch)
                after = trainer.eval_one_epoch("val")["selection"]["global"]["selection"]["J_AERO_selected_true"]
                self.assertEqual(initial, state_sha256(reference.state_dict()))
                self.assertNotEqual(initial, state_sha256(trainer.policy.aero.state_dict()))
                self.assertEqual(before, after)

    def test_each_mode_resume_restores_next_update_and_inference(self):
        for mode in ("frozen", "partial", "full"):
            with self.subTest(mode=mode), tempfile.TemporaryDirectory() as temporary:
                trainer = self.trainer(mode)
                trainer.history["training"].append(trainer.train_batch(self.batch))
                trainer.progress["offset"] = 2
                path = Path(temporary) / "checkpoint.pt"
                save_checkpoint(path, trainer)
                artifact = safe_load(path)
                self.assertNotIn("history", artifact)
                self.assertEqual(artifact["history_scope"], "current_run")
                restored = self.trainer(mode)
                load_checkpoint(path, restored)
                self.assertEqual(trainer.progress, restored.progress)
                self.assertEqual(restored.history, {"training": [], "evaluation": [], "gradient_conflict": []})
                self.assertEqual(trainer.fm_generator.get_state().tolist(), restored.fm_generator.get_state().tolist())
                self.assertEqual(trainer.student_generator.get_state().tolist(), restored.student_generator.get_state().tolist())
                self.assertEqual(state_sha256(trainer.policy.state_dict()), state_sha256(restored.policy.state_dict()))
                if mode != "frozen":
                    self.assertEqual(state_sha256(trainer.reference_aero.state_dict()),
                                     state_sha256(restored.reference_aero.state_dict()))
                deployed = AeroFlowNetwork.from_checkpoint(path, device="cpu")
                self.assertFalse(deployed.training)
                self.assertTrue(all(not p.requires_grad for p in deployed.parameters()))
                expected = trainer.policy.inference(self.batch["depth"], self.batch["state"], noise=self.noise)
                actual = deployed.inference(self.batch["depth"], self.batch["state"], noise=self.noise)
                for key in ("e", "c", "c_safe", "selected_index", "selected_terminal"):
                    torch.testing.assert_close(actual[key], expected[key], rtol=0, atol=0)
                expected_update = trainer.train_batch(self.batch)
                actual_update = restored.train_batch(self.batch)
                self.assertEqual(expected_update, actual_update)
                self.assertEqual(state_sha256(trainer.policy.state_dict()), state_sha256(restored.policy.state_dict()))
                self.assertEqual(trainer.progress, restored.progress)

    def test_old_checkpoint_without_backbone_fields_defaults_to_frozen(self):
        with tempfile.TemporaryDirectory() as temporary:
            trainer = self.trainer()
            trainer.history["training"].append(trainer.train_batch(self.batch))
            path = Path(temporary) / "legacy.pt"
            save_checkpoint(path, trainer)
            artifact = safe_load(path)
            for name in ("backbone_mode", "backbone_lr", "init_checkpoint"):
                artifact["configuration"].pop(name, None)
            artifact.pop("reference_aero_sha256", None)
            artifact.pop("initialization_source", None)
            artifact.pop("history_scope", None)
            artifact["history"] = copy.deepcopy(trainer.history)
            torch.save(artifact, path)
            restored = self.trainer()
            load_checkpoint(path, restored)
            self.assertEqual(trainer.history, restored.history)
            trainer.train_batch(self.batch)
            restored.train_batch(self.batch)
            self.assertEqual(state_sha256(trainer.policy.state_dict()), state_sha256(restored.policy.state_dict()))
            deployed = AeroFlowNetwork.from_checkpoint(path, device="cpu")
            self.assertTrue(all(not p.requires_grad for p in deployed.aero.parameters()))

    def test_resume_rejects_changed_mode_and_changed_bn_buffer(self):
        with tempfile.TemporaryDirectory() as temporary:
            trainer = self.trainer("partial")
            trainer.train_batch(self.batch)
            path = Path(temporary) / "partial.pt"
            save_checkpoint(path, trainer)
            with self.assertRaises(ValueError):
                load_checkpoint(path, self.trainer("full"))
            artifact = safe_load(path)
            # BN in the unfrozen last stage must still remain an audited buffer.
            artifact["policy"]["aero.image_backbone.cnn.layer4.1.running_mean"].add_(1.)
            torch.save(artifact, path)
            with self.assertRaises(ValueError):
                load_checkpoint(path, self.trainer("partial"))

    def test_initial_checkpoint_copies_weights_but_starts_new_training_state(self):
        for mode in ("frozen", "partial", "full"):
            with self.subTest(mode=mode), tempfile.TemporaryDirectory() as temporary:
                source = self.trainer("full")
                source.history["training"].append(source.train_batch(self.batch))
                source.history["training"].append(source.train_batch(self.batch))
                source.progress.update(epoch=3, offset=12)
                source.best_selected_cost = 1.23
                source.best_checkpoint = "unused-old-best.pt"
                path = Path(temporary) / "source.pt"
                save_checkpoint(path, source)
                # New scope and hyperparameters are valid for initialization, unlike resume.
                options = {"seed": 907, "student_lr": 1e-3}
                fresh = self.trainer(mode, **options)
                initialized = self.trainer(mode, init_checkpoint=str(path), **options)
                self.assertEqual(state_sha256(source.policy.state_dict()),
                                 state_sha256(initialized.policy.state_dict()))
                self.assertEqual(initialized.progress, fresh.progress)
                self.assertEqual(initialized.history, fresh.history)
                self.assertIsNone(initialized.best_selected_cost)
                self.assertIsNone(initialized.best_checkpoint)
                self.assertFalse(initialized.optimizer_flow.state)
                self.assertFalse(initialized.optimizer_student.state)
                self.assertTrue(torch.equal(initialized.fm_generator.get_state(), fresh.fm_generator.get_state()))
                self.assertTrue(torch.equal(initialized.student_generator.get_state(), fresh.student_generator.get_state()))
                self.assertFalse(torch.equal(initialized.student_generator.get_state(), source.student_generator.get_state()))
                self.assertEqual(initialized.initialization_source["source_step"], 2)
                self.assertEqual(state_sha256(initialized.reference_aero.state_dict()),
                                 state_sha256(self.base.aero.state_dict()))
                self.assertEqual(self.expected_encoder_names(initialized.policy, mode),
                                 {name for name, p in initialized.policy.aero.named_parameters() if p.requires_grad})
                rates = {id(p): group["lr"] for group in initialized.optimizer_student.param_groups
                         for p in group["params"]}
                self.assertEqual(rates[id(next(initialized.policy.student_head.parameters()))], 1e-3)

    def test_initialized_run_resumes_without_original_initialization_file(self):
        for mode in ("frozen", "partial", "full"):
            with self.subTest(mode=mode), tempfile.TemporaryDirectory() as temporary:
                source = self.trainer("full")
                source.train_batch(self.batch)
                source_path = Path(temporary) / "source.pt"
                save_checkpoint(source_path, source)
                initialized = self.trainer(mode, init_checkpoint=str(source_path))
                initialized.train_batch(self.batch)
                resume_path = Path(temporary) / "resume.pt"
                save_checkpoint(resume_path, initialized)
                source_path.rename(source_path.with_suffix(".moved"))
                restored = self.trainer(mode)
                load_checkpoint(resume_path, restored)
                self.assertEqual(initialized.initialization_source, restored.initialization_source)
                self.assertEqual(state_sha256(initialized.reference_aero.state_dict()),
                                 state_sha256(restored.reference_aero.state_dict()))
                initialized.train_batch(self.batch)
                restored.train_batch(self.batch)
                self.assertEqual(state_sha256(initialized.policy.state_dict()),
                                 state_sha256(restored.policy.state_dict()))
                self.assertEqual(initialized.progress, restored.progress)

    def test_inference_checkpoint_preserves_outputs_without_training_state(self):
        for mode in ("frozen", "partial", "full"):
            with self.subTest(mode=mode), tempfile.TemporaryDirectory() as temporary:
                trainer = self.trainer(mode)
                trainer.history["training"].append(trainer.train_batch(self.batch))
                path = Path(temporary) / "inference.pt"
                save_inference_checkpoint(path, trainer)
                artifact = safe_load(path)
                self.assertEqual(artifact["format"], INFERENCE_FORMAT)
                self.assertEqual(artifact["configuration"]["student_hidden_dim"], 16)
                self.assertEqual(artifact["configuration"]["backbone_mode"], mode)
                for key in ("history", "optimizer_flow", "optimizer_student", "fm_rng", "student_rng",
                            "torch_rng", "cuda_rng"):
                    self.assertNotIn(key, artifact)
                self.assertEqual(state_sha256(artifact["policy"]), state_sha256(trainer.policy.state_dict()))
                deployed = AeroFlowNetwork.from_checkpoint(path, device="cpu")
                expected = trainer.policy.inference(self.batch["depth"], self.batch["state"], noise=self.noise)
                actual = deployed.inference(self.batch["depth"], self.batch["state"], noise=self.noise)
                for key in ("e", "c", "c_safe", "selected_index", "selected_terminal"):
                    torch.testing.assert_close(actual[key], expected[key], rtol=0, atol=0)
                restored = self.trainer(mode)
                before = state_sha256(restored.policy.state_dict())
                with self.assertRaises(ValueError):
                    load_checkpoint(path, restored)
                self.assertEqual(before, state_sha256(restored.policy.state_dict()))
                self.assertFalse(restored.optimizer_flow.state)
                self.assertFalse(restored.optimizer_student.state)

    def test_inference_checkpoint_can_initialize_a_new_experiment(self):
        with tempfile.TemporaryDirectory() as temporary:
            source = self.trainer("full")
            source.train_batch(self.batch)
            path = Path(temporary) / "inference.pt"
            save_inference_checkpoint(path, source)
            initialized = self.trainer("partial", init_checkpoint=str(path))
            self.assertEqual(state_sha256(source.policy.state_dict()), state_sha256(initialized.policy.state_dict()))
            self.assertEqual(initialized.progress["global_step"], 0)
            self.assertEqual(initialized.history, {"training": [], "evaluation": [], "gradient_conflict": []})
            self.assertFalse(initialized.optimizer_flow.state)
            self.assertFalse(initialized.optimizer_student.state)
            self.assertEqual(initialized.configuration.backbone_mode, "partial")
            initialized.train_batch(self.batch)
            self.assertEqual(initialized.progress["global_step"], 1)

    def test_export_legacy_checkpoint_preserves_source_and_protects_existing_output(self):
        with tempfile.TemporaryDirectory() as temporary:
            trainer = self.trainer("full")
            trainer.train_batch(self.batch)
            source = Path(temporary) / "training.pt"
            destination = Path(temporary) / "inference.pt"
            save_checkpoint(source, trainer)
            artifact = safe_load(source)
            artifact.pop("history_scope", None)
            artifact["history"] = {"training": [{"step": step, "loss": 1.0} for step in range(50)],
                                   "evaluation": [], "gradient_conflict": []}
            torch.save(artifact, source)
            source_bytes = source.read_bytes()
            result = export_inference_checkpoint(source, destination)
            self.assertIsInstance(result, dict)
            exported = safe_load(destination)
            self.assertEqual(exported["format"], INFERENCE_FORMAT)
            self.assertNotIn("history", exported)
            self.assertNotIn("optimizer_student", exported)
            self.assertEqual(source.read_bytes(), source_bytes)
            deployed = AeroFlowNetwork.from_checkpoint(destination, device="cpu")
            expected = trainer.policy.inference(self.batch["depth"], self.batch["state"], noise=self.noise)
            actual = deployed.inference(self.batch["depth"], self.batch["state"], noise=self.noise)
            for key in ("e", "c", "c_safe", "selected_index", "selected_terminal"):
                torch.testing.assert_close(actual[key], expected[key], rtol=0, atol=0)
            destination_bytes = destination.read_bytes()
            with self.assertRaises(FileExistsError):
                export_inference_checkpoint(source, destination)
            self.assertEqual(destination.read_bytes(), destination_bytes)
            with self.assertRaises(ValueError):
                export_inference_checkpoint(source, source, overwrite=True)
            self.assertEqual(source.read_bytes(), source_bytes)
            export_inference_checkpoint(source, destination, overwrite=True)
            self.assertEqual(state_sha256(safe_load(destination)["policy"]), state_sha256(exported["policy"]))


if __name__ == "__main__":
    unittest.main()
