"""隔离 ROS 的节点回调测试，模拟消息/发布器；绝不启动 DDS 或实际控制器。"""

import importlib.util
import json
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace as NS
import unittest
import tempfile
from unittest import mock

import numpy as np

from test_aero_flow_ros2 import parser


def header():
    return NS(frame_id="world", stamp=NS(sec=0, nanosec=0))


class FakeCommand:
    TRAJECTORY_STATUS_READY, TRAJECTORY_STATUS_EMPTY = 1, 0

    def __init__(self):
        self.header = header()
        self.position, self.velocity, self.acceleration = NS(), NS(), NS()


class FakeNode:
    def __init__(self, name):
        self.publishers = {}
        self.publisher_count = 1
        self.logger = mock.Mock()

    def create_subscription(self, *args):
        return None

    def create_publisher(self, kind, topic, *args):
        self.publishers[topic] = mock.Mock()
        self.publishers[topic].get_subscription_count.return_value = 1
        return self.publishers[topic]

    def create_timer(self, *args):
        return None

    def count_publishers(self, *args):
        return self.publisher_count

    def get_logger(self):
        return self.logger

    def get_clock(self):
        return NS(now=lambda: NS(nanoseconds=0, to_msg=lambda: NS(sec=0, nanosec=0)))


def load_isolated_node_module():
    """用另一模块名载入同一源码，不污染正式 policy.aero_flow_ros_node 的 import 缓存。"""
    modules = {}
    def module(name, **attrs):
        value = ModuleType(name)
        value.__dict__.update(attrs)
        modules[name] = value
        return value
    module("rclpy.node", Node=FakeNode)
    module("rclpy.qos", QoSProfile=lambda **kwargs: NS(**kwargs),
           ReliabilityPolicy=NS(BEST_EFFORT=1), HistoryPolicy=NS(KEEP_LAST=1))
    module("nav_msgs.msg", Odometry=object)
    module("geometry_msgs.msg", PoseStamped=object)
    module("sensor_msgs.msg", Image=object, PointCloud2=object,
           PointField=type("Field", (), {"FLOAT32": 7, "__init__": lambda self, **kwargs: self.__dict__.update(kwargs)}))
    module("std_msgs.msg", Header=header, String=NS)
    module("quadrotor_msgs.msg", PositionCommand=FakeCommand)
    cloud = module("sensor_msgs_py.point_cloud2", create_cloud_xyz32=lambda h, p: p,
                   create_cloud=lambda h, f, p: p)
    module("sensor_msgs_py", point_cloud2=cloud)
    for name in ("rclpy", "nav_msgs", "geometry_msgs", "sensor_msgs", "std_msgs", "quadrotor_msgs"):
        module(name)
    path = Path(__file__).resolve().parents[1] / "policy/aero_flow_ros_node.py"
    spec = importlib.util.spec_from_file_location("_isolated_student_ros_node", path)
    result = importlib.util.module_from_spec(spec)
    with mock.patch.dict(sys.modules, modules):
        spec.loader.exec_module(result)
    return result


class NodeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.module = load_isolated_node_module()

    def setUp(self):
        self.args = parser().parse_args([])
        self.planner = mock.Mock(num_samples=8, duration=1.5, height=96, width=160)
        terminal = np.array([2., 0., 0., 0., 0., 0., 0., 0., 0.])
        self.planner.plan.return_value = {"selected_terminal": terminal, "terminals": terminal[None],
                                          "scores": np.array([1.]), "selected_index": 0, "primitive_index": 0,
                                          "sample_index": 0, "selected_cost": 1., "selected_raw_oor": False}
        self.clock = mock.patch.object(self.module.time, "monotonic", return_value=100.)
        self.clock.start()
        self.addCleanup(self.clock.stop)
        self.node = self.module.AeroFlowNode(self.args, self.planner)
        self.odom = NS(header=header(), pose=NS(pose=NS(position=NS(x=0., y=0., z=2.),
                         orientation=NS(x=0., y=0., z=0., w=1.))),
                       twist=NS(twist=NS(linear=NS(x=0., y=0., z=0.))))
        self.depth = NS(header=header(), encoding="32FC1", height=96, width=160, step=640,
                        is_bigendian=False, data=np.full((96, 160), 10., np.float32).tobytes())

    def ready(self):
        self.node.callback_odometry(self.odom)
        self.node.callback_depth(self.depth)

    def test_callbacks_publish_ready_and_both_trajectory_clouds(self):
        self.ready()
        self.node.control_pub()
        message = self.node.ctrl_pub.publish.call_args.args[0]
        self.assertEqual(message.trajectory_flag, FakeCommand.TRAJECTORY_STATUS_READY)
        self.assertAlmostEqual(message.position.z, 2.)
        self.node.best_pub.publish.assert_called_once()
        self.node.all_pub.publish.assert_called_once()
        state = self.planner.plan.call_args.args[1]
        np.testing.assert_array_equal(state, [[0., 0., 0., 0., 0., 0., 100., 0., 0.]])

    def test_dry_run_never_creates_control_publisher(self):
        self.args.dry_run = True
        self.node = self.module.AeroFlowNode(self.args, self.planner)
        self.ready()
        self.node.control_pub()
        self.assertNotIn(self.args.ctrl_topic, self.node.publishers)
        self.node.best_pub.publish.assert_called_once()

    def test_fixed_height_projects_trajectory_and_feedback_controls_real_z(self):
        self.args.fixed_height = 2.
        self.args.goal_height = 7.  # Fixed-height also applies to subsequent RViz goals.
        self.node = self.module.AeroFlowNode(self.args, self.planner)
        self.odom.pose.pose.position.z = 2.1
        self.odom.twist.twist.linear.z = .3
        self.planner.plan.return_value["selected_terminal"][[2,5,8]] = [4.,2.,1.]
        self.ready()
        z = self.node.polynomials[2]
        times = np.linspace(0.,self.planner.duration,31)
        np.testing.assert_allclose(z.get_position(times),2.,atol=1.e-12)
        np.testing.assert_allclose(z.get_velocity(times),0.,atol=1.e-12)
        np.testing.assert_allclose(z.get_acceleration(times),0.,atol=1.e-12)
        for pub in (self.node.best_pub,self.node.all_pub):
            np.testing.assert_allclose(pub.publish.call_args.args[0][:,2],2.)
        self.node.control_pub()
        command=self.node.ctrl_pub.publish.call_args.args[0]
        self.assertEqual(command.trajectory_flag,FakeCommand.TRAJECTORY_STATUS_READY)
        self.assertEqual(command.position.z,2.)
        self.assertEqual(command.velocity.z,0.)
        self.assertAlmostEqual(command.acceleration.z,-1.82)
        self.assertEqual(self.node.position[2],2.1)  # No odometry clamping/teleporting.
        self.node.last_depth=98.
        self.node.control_pub()
        command=self.node.ctrl_pub.publish.call_args.args[0]
        self.assertEqual(command.trajectory_flag,FakeCommand.TRAJECTORY_STATUS_EMPTY)
        self.assertEqual(command.position.z,2.)
        self.assertEqual(command.acceleration.z,0.)  # EMPTY already enables controller position feedback.
        self.node.callback_goal(NS(header=header(),pose=NS(position=NS(x=20.,y=3.,z=0.))))
        self.assertEqual(self.node.goal[2],2.)

    def test_timeout_and_invalid_depth_use_zero_derivative_hold(self):
        self.ready()
        self.node.last_depth = 98.
        self.node.control_pub()
        message = self.node.ctrl_pub.publish.call_args.args[0]
        self.assertEqual(message.trajectory_flag, FakeCommand.TRAJECTORY_STATUS_EMPTY)
        self.assertEqual(message.velocity.x, 0.)
        self.assertEqual(message.acceleration.z, 0.)
        self.depth.data = np.zeros((96, 160), np.float32).tobytes()
        self.node.callback_depth(self.depth)
        self.assertIsNone(self.node.polynomials)
        self.assertIsNone(self.node.last_depth)

    def test_arrival_and_new_goal_reset(self):
        self.ready()
        self.node.goal = np.array([0., 0., 2.])
        self.node.callback_odometry(self.odom)
        self.assertTrue(self.node.arrived)
        self.node.control_pub()
        self.assertEqual(self.node.ctrl_pub.publish.call_args.args[0].trajectory_flag, 0)
        self.node.callback_goal(NS(header=header(), pose=NS(position=NS(x=20., y=3., z=0.))))
        self.assertFalse(self.node.arrived)
        np.testing.assert_array_equal(self.node.goal, [20., 3., 2.])

    def test_conflicting_publisher_prevents_commands(self):
        self.ready()
        self.node.publisher_count = 2
        self.node.control_pub()
        self.node.ctrl_pub.publish.assert_not_called()

    def test_wait_for_goal_and_bad_odometry_do_not_plan(self):
        self.node.goal_ready = False
        self.ready()
        self.planner.plan.assert_not_called()
        self.odom.pose.pose.orientation.w = 0.
        self.node.callback_odometry(self.odom)
        self.assertIsNone(self.node.last_odom)

    def test_stale_header_is_rejected(self):
        self.node.callback_odometry(self.odom)
        self.depth.header.stamp.sec = 10  # 测试 ROS 时钟为 0，故消息跨时钟/过期。
        self.node.callback_depth(self.depth)
        self.planner.plan.assert_not_called()

    def test_benchmark_stats_include_all_frames_failures_and_control_states(self):
        self.planner.plan.return_value["selected_raw_oor"] = True
        self.ready()
        self.node.control_pub()
        self.node.last_depth = 98.
        self.node.control_pub()
        self.depth.data = bytes(96 * 160 * 4)
        self.node.callback_depth(self.depth)
        with tempfile.TemporaryDirectory() as temporary:
            self.args.planner_stats = Path(temporary) / "stats.json"
            self.node.save_planner_stats(final=True)
            stats = json.loads(self.args.planner_stats.read_text())
        self.assertTrue(stats["final"])
        self.assertFalse(stats["teacher_used_online"])
        self.assertEqual(stats["frames"], 1)
        self.assertEqual(stats["selected_raw_oor_ratio"], 1.)
        self.assertEqual(stats["planning_failures"], 1)
        self.assertEqual(stats["active_control_ticks"], 1)
        self.assertEqual(stats["input_hold_ticks"], 1)


if __name__ == "__main__":
    unittest.main()
