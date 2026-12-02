"""W&B 指标语义、窗口汇总和退出行为；mock 测试不连接 W&B 服务。"""

import tempfile
import unittest
from pathlib import Path
from unittest import mock

from config.aero_flow_config import AeroFlowConfig
from policy.aero_flow_logging import AeroFlowWandbLogger, flatten_scalars


class WandbLoggingTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.run = mock.Mock(id="test-id", name="test-run", dir=self.directory.name, url="https://example.invalid/run")
        self.run.name = "test-run"  # Mock 的 name 构造参数不是业务对象的 name 属性。
        self.run.summary = {}
        self.patch = mock.patch("wandb.init", return_value=self.run)
        self.init = self.patch.start()
        self.addCleanup(self.patch.stop)
        self.config = AeroFlowConfig(wandb_mode="offline", wandb_log_interval=2)

    def logger(self):
        return AeroFlowWandbLogger(self.config, self.directory.name, {"fixture": True}, start_step=7)

    def test_config_custom_axis_and_run_metadata(self):
        self.config.wandb_group = "initialization-comparison"
        self.logger()
        options = self.init.call_args.kwargs
        self.assertEqual(options["mode"], "offline")
        self.assertEqual(options["group"], self.config.wandb_group)
        self.assertEqual(options["config"]["start_step"], 7)
        self.assertIn("effective_safe", options["config"]["trajectory_cost_weights"])
        self.run.define_metric.assert_any_call("val/*", step_metric="train/step")
        self.assertTrue((Path(self.directory.name) / "wandb_run.json").is_file())

    def test_window_is_sample_weighted_and_missing_fm_is_not_zero(self):
        logger = self.logger()
        logger.log_training({"step": 8, "fm": 4., "distill": 2.,
                             "distill_dimension/vx": 99., "student_gradient_norm": 8.}, 3, {"epoch": 1})
        self.run.log.assert_not_called()
        logger.log_training({"step": 9, "fm": None, "distill": 10.}, 1, {"epoch": 1})
        row = self.run.log.call_args.args[0]
        self.assertEqual(row["train/loss/distill"], 4.)
        self.assertEqual(row["train/loss/fm"], 4.)
        self.assertEqual(row["train/step"], 9)
        self.assertEqual(set(row), {"train/step", "train/loss/fm", "train/loss/distill"})

    def test_evaluation_flushes_tail_and_keeps_same_step(self):
        self.config.method = "meanflow"
        logger = self.logger()
        losses = {"meanflow_total": 3., "meanflow": .5, "trajectory": 2., "score_system": .5,
                  "trajectory_component/smooth": .4, "trajectory_component/safe": 1.3,
                  "trajectory_component/goal": .3}
        logger.log_training({"step": 8, **losses, "score": .2, "weighted/meanflow": .5}, 2, {})
        logger.log_evaluation({"step": 8, "train": {"loss": losses},
                               "val": {"loss": {**losses, "score": .3},
                                       "distribution": {"meanflow": {"oor": .1}}}}, 1.2)
        rows = [call.args[0] for call in self.run.log.call_args_list]
        self.assertEqual([row["train/step"] for row in rows], [8, 8])
        self.assertEqual(rows[0], {"train/step": 8, **{f"train/loss/{k}": v for k, v in losses.items()}})
        self.assertEqual(rows[1], {"train/step": 8, **{f"val/loss/{k}": v for k, v in losses.items()}})
        logger.log_gradients({"step": 8, "cosine": .3, "meanflow_gradient_norm": 2.})
        self.assertEqual(self.run.log.call_count, 2)
        self.assertEqual(self.run.summary["best_selected_true_cost"], 1.2)
        # 不指定 W&B 内部 step，避免同一训练 step 的验证/梯度记录被丢弃。
        self.assertTrue(all("step" not in call.kwargs for call in self.run.log.call_args_list))

    def test_finish_flushes_partial_window_and_marks_failure(self):
        logger = self.logger()
        logger.log_training({"step": 8, "score": 2.}, 1, {})
        logger.finish(exit_code=1)
        self.run.log.assert_called_once()
        self.run.finish.assert_called_once_with(exit_code=1)
        self.assertEqual(self.run.summary["status"], "failed")

    def test_finish_still_closes_sdk_if_flush_fails(self):
        logger = self.logger()
        logger.log_training({"step": 8, "score": 2.}, 1, {})
        self.run.log.side_effect = RuntimeError("mock log failure")
        with self.assertRaisesRegex(RuntimeError, "mock log failure"):
            logger.finish(exit_code=1)
        self.run.finish.assert_called_once_with(exit_code=1)

    def test_disabled_has_no_sdk_run_or_metadata(self):
        self.config.wandb_mode = "disabled"
        logger = self.logger()
        logger.log_training({"step": 8, "score": 2.}, 1, {})
        logger.log_evaluation({"step": 8, "train": {}, "val": {}}, 1.)
        logger.log_gradients({"step": 8, "cosine": None})
        logger.finish()
        self.init.assert_not_called()
        self.assertFalse((Path(self.directory.name) / "wandb_run.json").exists())

    def test_nonfinite_and_none_metrics_are_omitted(self):
        result = flatten_scalars({"gap": None, "bad": float("nan"), "inf": float("inf"),
                                  "oor": [0., .1], "nested": {"mean": 3.}}, "val")
        self.assertEqual(result, {"val/oor/0": 0., "val/oor/1": .1, "val/nested/mean": 3.})


if __name__ == "__main__":
    unittest.main()
