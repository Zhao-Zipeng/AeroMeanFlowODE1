"""配置读取回归测试；不构造网络、不访问地图、不需要 CUDA 或 W&B 登录。

覆盖顺序是这些测试的重点：先默认值/YAML/CLI 合并，再验证最终配置。
使用内存文件替代 YAML，避免测试意外修改用户的真实训练设置。
"""

import contextlib
import io
import json
import unittest
from unittest import mock

from config.aero_flow_config import AeroFlowConfig
from train_aero_flow import main


class AeroFlowConfigTests(unittest.TestCase):
    def read(self, contents, overrides=None):
        """模拟 YAML 内容，仍执行真实解析器和 validate。"""
        with mock.patch("pathlib.Path.open", mock.mock_open(read_data=contents)):
            return AeroFlowConfig.from_yaml("memory.yaml", overrides=overrides)

    def test_cli_can_complete_warm_start_before_validation(self):
        configuration = self.read("initialization: warm_start\nflow_checkpoint: null\n",
                                  {"flow_checkpoint": "outputs/example/teacher.pt"})
        self.assertEqual(configuration.initialization, "warm_start")
        self.assertEqual(configuration.flow_checkpoint, "outputs/example/teacher.pt")

    def test_cli_can_replace_invalid_yaml_value(self):
        self.assertEqual(self.read("batch_size: 0\n", {"batch_size": 32}).batch_size, 32)
        with self.assertRaisesRegex(ValueError, "batch_size"):
            self.read("batch_size: 0\n")

    def test_trajectory_weighting_defaults_validation_and_cli(self):
        self.assertEqual(self.read("method: meanflow\n").trajectory_weighting, "softmin")
        for mode in ("softmin", "harmonic"):
            self.assertEqual(self.read(f"method: meanflow\ntrajectory_weighting: {mode}\n").trajectory_weighting, mode)
        for contents in ("trajectory_weighting: harmonic\n", "method: meanflow\ntrajectory_weighting: topk\n"):
            with self.assertRaisesRegex(ValueError, "trajectory_weighting"):
                self.read(contents)
        with contextlib.redirect_stdout(io.StringIO()) as output:
            main(["--config", "config/aero_meanflow.yaml", "--trajectory-weighting", "softmin", "--check-config"])
        self.assertEqual(json.loads(output.getvalue())["trajectory_weighting"], "softmin")

    def test_non_mapping_yaml_is_not_treated_as_empty(self):
        for value in ("[]", "false", "0", '""', "[1, 2]"):
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, "mapping"):
                self.read(value)
        self.assertEqual(self.read("").batch_size, AeroFlowConfig().batch_size)

    def test_unknown_yaml_and_override_keys_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "Unknown"):
            self.read("student_lrr: 0.01")
        with self.assertRaisesRegex(ValueError, "Unknown"):
            self.read("{}", {"student_lrr": 0.01})

    def test_numpy_seed_range_is_checked_early(self):
        self.assertEqual(AeroFlowConfig(seed=2**32 - 1).validate().seed, 2**32 - 1)
        with self.assertRaisesRegex(ValueError, "NumPy"):
            AeroFlowConfig(seed=2**32).validate()

    def test_backbone_defaults_and_supported_modes(self):
        defaults = AeroFlowConfig().validate()
        self.assertEqual(defaults.backbone_mode, "frozen")
        self.assertEqual(defaults.backbone_lr, 1e-5)
        for mode in ("frozen", "partial", "full"):
            with self.subTest(mode=mode):
                self.assertEqual(self.read(f"backbone_mode: {mode}\n").backbone_mode, mode)
        with self.assertRaisesRegex(ValueError, "backbone_mode"):
            self.read("backbone_mode: all\n")
        for value in (0., -1e-5, float("inf"), float("nan")):
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, "backbone_lr"):
                AeroFlowConfig(backbone_lr=value).validate()

    def test_full_checkpoint_initialization_is_exclusive_and_protected(self):
        source = "saved/AeroFlow_6/best.pt"
        configuration = AeroFlowConfig(init_checkpoint=source, backbone_mode="partial").validate()
        self.assertEqual(configuration.init_checkpoint, source)
        for kwargs in ({"flow_checkpoint": "saved/example/teacher.pt"},
                       {"initialization": "warm_start"},
                       {"initialization": "warm_start", "flow_checkpoint": "saved/example/teacher.pt"}):
            with self.subTest(kwargs=kwargs), self.assertRaisesRegex(ValueError, "init_checkpoint"):
                AeroFlowConfig(init_checkpoint=source, **kwargs).validate()
        for destination in ("saved/AeroFlow_6", "saved/AeroFlow_6/new_run"):
            with self.subTest(destination=destination), self.assertRaisesRegex(ValueError, "source checkpoint"):
                AeroFlowConfig(init_checkpoint=source, run_dir=destination).validate()
        for value in ("", " ", False):
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, "init_checkpoint"):
                AeroFlowConfig(init_checkpoint=value).validate()

    def test_check_config_accepts_backbone_and_new_run_initialization(self):
        output = io.StringIO()
        with mock.patch("pathlib.Path.open", mock.mock_open(read_data="{}")), \
                contextlib.redirect_stdout(output):
            main(["--backbone-mode", "partial", "--backbone-lr", "2e-5",
                  "--init-checkpoint", "saved/AeroFlow_6/best.pt", "--check-config"])
        configuration = json.loads(output.getvalue())
        self.assertEqual(configuration["backbone_mode"], "partial")
        self.assertEqual(configuration["backbone_lr"], 2e-5)
        self.assertEqual(configuration["init_checkpoint"], "saved/AeroFlow_6/best.pt")

    def test_check_config_rejects_resume_with_initialization_from_cli_or_yaml(self):
        cases = (("{}", ["--init-checkpoint", "saved/AeroFlow_6/best.pt"]),
                 ("init_checkpoint: saved/AeroFlow_6/best.pt\n", []))
        for contents, flags in cases:
            error = io.StringIO()
            with self.subTest(flags=flags), \
                    mock.patch("pathlib.Path.open", mock.mock_open(read_data=contents)), \
                    contextlib.redirect_stderr(error), self.assertRaises(SystemExit) as raised:
                main(["--resume", "saved/AeroFlow_6/final.pt", *flags, "--check-config"])
            self.assertEqual(raised.exception.code, 2)
            self.assertIn("mutually exclusive", error.getvalue())

    def test_cli_can_clear_yaml_initialization_for_resume(self):
        output = io.StringIO()
        with mock.patch("pathlib.Path.open", mock.mock_open(
                read_data="init_checkpoint: saved/AeroFlow_6/best.pt\n")), \
                contextlib.redirect_stdout(output):
            main(["--resume", "saved/AeroFlow_6/final.pt", "--init-checkpoint", "null", "--check-config"])
        self.assertIsNone(json.loads(output.getvalue())["init_checkpoint"])

    def test_check_config_merges_cli_without_starting_training(self):
        # 若 check-config 误进入 Trainer，测试应立刻失败，而不是加载真实 ESDF。
        output = io.StringIO()
        with mock.patch("pathlib.Path.open", mock.mock_open(read_data="batch_size: 0\n")), \
                mock.patch("policy.aero_flow_train.AeroFlowTrainer", side_effect=AssertionError("Trainer started")), \
                contextlib.redirect_stdout(output):
            main(["--config", "memory.yaml", "--batch-size", "17", "--no-progress", "--check-config"])
        configuration = json.loads(output.getvalue())
        self.assertEqual(configuration["batch_size"], 17)
        self.assertFalse(configuration["progress_bar"])
        self.assertIsNone(configuration["flow_checkpoint"])

    def test_cli_overrides_candidate_counts_and_other_training_fields(self):
        for k in (1, 2, 4, 8, 16):
            output = io.StringIO()
            with self.subTest(k=k), contextlib.redirect_stdout(output), \
                    mock.patch("pathlib.Path.open", mock.mock_open(read_data=
                        "k_train: 4\nk_eval: 8\nflow_checkpoint: old.pt\nprogress_bar: false\n")):
                main(["--k-train", str(k), "--k-eval", str(k),
                      "--flow-checkpoint", "null", "--student-hidden-dim", "128",
                      "--euler-steps", "2", "--tau-plan", "0.3", "--lambda-rank", "0.2",
                      "--gradient-batch-size", "1", "--log-interval", "20",
                      "--num-workers", "0", "--progress", "--check-config"])
            configuration = json.loads(output.getvalue())
            for key, value in {"k_train": k, "k_eval": k, "flow_checkpoint": None,
                               "student_hidden_dim": 128, "euler_steps": 2, "tau_plan": .3,
                               "lambda_rank": .2, "gradient_batch_size": 1, "log_interval": 20,
                               "num_workers": 0, "progress_bar": True, "batch_size": 64}.items():
                self.assertEqual(configuration[key], value)


if __name__ == "__main__":
    unittest.main()
