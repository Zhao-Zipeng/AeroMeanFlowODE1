"""新 ROS2 推理适配的 CPU 测试：不创建节点、不发布控制，不需要 ROS 消息包。"""

import copy
from types import SimpleNamespace
import unittest
from unittest import mock

import numpy as np
import torch
from scipy.spatial.transform import Rotation

from config.aero_flow_config import ROOT
from config.config import cfg
from policy.aero_flow_network import AeroFlowNetwork
from policy.aero_flow_ros_adapter import (StudentPlanner, decode_depth_image, preprocess_depth,
                                         physical_observation, terminals_to_world, make_polynomials,
                                         sample_trajectories)


class GeometryTests(unittest.TestCase):
    def test_depth_row_padding_and_big_endian(self):
        for endian in (0, 1):
            values = np.array([[1., 2., 99.], [3., 4., 99.]], dtype=">f4" if endian else "<f4")
            message = SimpleNamespace(encoding="32FC1", height=2, width=2, step=12,
                                      is_bigendian=endian, data=values.tobytes())
            np.testing.assert_array_equal(decode_depth_image(message), [[1., 2.], [3., 4.]])
        message.encoding = "16UC1"
        with self.assertRaises(ValueError):
            decode_depth_image(message)

    def test_depth_preprocessing_and_invalid_frame(self):
        depth = np.full((4, 5), 10., dtype=np.float32)
        result = preprocess_depth(depth, 4, 5)
        self.assertEqual(result.shape, (1, 1, 4, 5))
        np.testing.assert_allclose(result, 127/255.)  # 与原 uint8 量化保持一致。
        depth[0, 0] = np.nan
        depth[0, 1] = np.inf
        self.assertTrue(np.isfinite(preprocess_depth(depth, 4, 5)).all())
        with self.assertRaisesRegex(ValueError, "整帧"):
            preprocess_depth(np.zeros((4, 5)), 4, 5)

    def test_physical_observation_rotation_without_normalization(self):
        rotation = Rotation.from_euler("z", 90, degrees=True).as_matrix()
        position = np.array([10., 20., 2.])
        observation = physical_observation(position, [0., 6., 0.], [0., 3., 0.],
                                           position + [0., 10., 0.], rotation)
        np.testing.assert_allclose(observation, [[6, 0, 0, 3, 0, 0, 10, 0, 0]], atol=1e-6)

    def test_world_terminal_translates_only_position_and_polynomial_boundary(self):
        rotation = Rotation.from_euler("z", 90, degrees=True).as_matrix()
        start = np.array([[10., 20., 2.], [1., 2., 3.], [.1, .2, .3]])
        local = np.array([[1., 0., 0., 2., 0., 0., 3., 0., 0.]])
        terminal = terminals_to_world(local, rotation, start[0])[0]
        np.testing.assert_allclose(terminal, [[10, 21, 2], [0, 2, 0], [0, 3, 0]], atol=1e-6)
        polynomials = make_polynomials(start, terminal, 1.5)
        for derivative, name in enumerate(("get_position", "get_velocity", "get_acceleration")):
            np.testing.assert_allclose([getattr(p, name)(0.) for p in polynomials], start[derivative], atol=1e-8)
            np.testing.assert_allclose([getattr(p, name)(1.5) for p in polynomials], terminal[derivative], atol=1e-8)

    def test_visualization_is_candidate_major(self):
        start = np.zeros((3, 3))
        terminals = np.zeros((2, 3, 3))
        terminals[:, 0, 0] = [1., 2.]
        points = sample_trajectories(start, terminals, 1., points=3)
        self.assertEqual(points.shape, (6, 3))
        np.testing.assert_allclose(points[[0, 2, 3, 5], 0], [0., 1., 0., 2.], atol=1e-6)


class PlannerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        cls.policy = AeroFlowNetwork.from_aero_checkpoint(
            ROOT / "saved/YopoDROMoE_27/epoch150.pth", student_hidden_dim=32)

    def setUp(self):
        self.depth = np.ones((1, 1, 96, 160), dtype=np.float32)
        self.state = np.zeros((1, 9), dtype=np.float32)

    def test_student_only_and_same_global_winner_with_visualization_on_or_off(self):
        planner = StudentPlanner(copy.deepcopy(self.policy), noise_mode="fixed")
        original = planner.policy.inference
        with mock.patch.object(planner.policy.flow_head, "sample", side_effect=AssertionError("Teacher used")), \
                mock.patch.object(planner.policy, "inference", wraps=original) as inference:
            result = planner.plan(self.depth, self.state, return_all=True)
            compact = planner.plan(self.depth, self.state, return_all=False)
        self.assertEqual(result["terminals"].shape, (120, 9))
        self.assertEqual(compact["terminals"].shape, (1, 9))
        self.assertEqual(result["selected_index"], int(np.argmin(result["scores"])))
        np.testing.assert_array_equal(result["selected_terminal"], result["terminals"][result["selected_index"]])
        np.testing.assert_array_equal(result["selected_terminal"], compact["selected_terminal"])
        self.assertEqual(inference.call_args.args[1].shape, (1, 9))
        np.testing.assert_array_equal(inference.call_args.args[1].numpy(), self.state)

    def test_warmup_preserves_noise_rng_and_configuration(self):
        planner = StudentPlanner(copy.deepcopy(self.policy), seed=3)
        original_rng = planner.generator.get_state().clone()
        original_cfg = copy.deepcopy(cfg._data)
        planner.warm_up()
        self.assertTrue(torch.equal(original_rng, planner.generator.get_state()))
        self.assertEqual(cfg._data, original_cfg)
        self.assertFalse(planner.policy.training)
        self.assertTrue(cfg["train"])

    def test_bad_shape_or_nonfinite_state_rejected(self):
        planner = StudentPlanner(copy.deepcopy(self.policy))
        with self.assertRaises(ValueError):
            planner.plan(self.depth, np.zeros((1, 9, 3, 5)))
        self.state[0, 0] = np.nan
        with self.assertRaises(ValueError):
            planner.plan(self.depth, self.state)


if __name__ == "__main__":
    unittest.main()
