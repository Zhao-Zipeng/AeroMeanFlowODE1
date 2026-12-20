"""批量评测回归测试：不启动 ROS/DDS、模拟器、GPU 或任何控制进程。"""

import copy
import io
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock

from eval import aero_moe_controller_benchmark as benchmark
from eval.aero_flow_benchmark_config import validate_student_config, prepare_student_output
from policy.aero_flow_planner_stats import PlannerStatistics
from test_aero_flow_ros2 import parser as student_parser


CONFIG = benchmark.REPO_ROOT / "eval/aero_flow_student_controller_eval.yaml"


class BenchmarkTests(unittest.TestCase):
    def setUp(self):
        self.cfg = benchmark.load_config(CONFIG)
        self.spec = benchmark.make_plan(self.cfg, 2)[0]

    def test_defaults_match_original_flight_and_metrics(self):
        validate_student_config(self.cfg)
        original = benchmark.load_config(benchmark.DEFAULT_CONFIG)
        # 地图编号可由实验独立配置；只要求飞行与碰撞参数可对照。
        for section in ("flight", "metrics"):
            self.assertEqual(self.cfg[section], original[section])
        self.assertEqual(len(benchmark.make_plan(self.cfg, 20)), 80)

    def test_preparation_does_not_consume_flight_budget(self):
        timer = benchmark.TrialClock(100., 180., 60., .005)
        timer.observe_motion(0., 200.)
        self.assertIsNone(timer.expired(200.))  # 加载 100 秒仍未占用 60 秒飞行预算。
        timer.observe_motion(.01, 210.)
        timer.observe_motion(0., 240.)  # 悬停不暂停计时。
        timer.observe_motion(1., 265.)  # 恢复运动也不重置。
        self.assertIsNone(timer.expired(269.9))
        self.assertEqual(timer.expired(270.), "timeout")
        self.assertEqual(timer.durations(270.), {"startup_wait_s": 110., "flight_elapsed_wall_s": 60.})

    def test_no_motion_has_separate_startup_timeout(self):
        timer = benchmark.TrialClock(0., 180., 60., .005)
        timer.observe_motion(.005, 179.)
        self.assertIsNone(timer.motion_started)
        self.assertEqual(timer.expired(180.), "startup_timeout")
        timer.observe_motion(2., 181.)
        self.assertIsNone(timer.motion_started)  # 迟到运动不能延长准备期限。

    def test_odom_starts_timer_and_late_goal_does_not_override_timeout(self):
        timer = benchmark.TrialClock(0., 180., 60., .005)
        monitor = SimpleNamespace(active=True, status=None, trial_clock=timer,
                                  _distance=lambda *args, **kwargs: None,
                                  goal=benchmark.np.array([100., 0., 2.]), arrival_radius=5.)
        def odom(x, speed):
            return SimpleNamespace(pose=SimpleNamespace(pose=SimpleNamespace(
                position=SimpleNamespace(x=x, y=0., z=2.))), twist=SimpleNamespace(
                twist=SimpleNamespace(linear=SimpleNamespace(x=speed, y=0., z=0.))))
        with mock.patch.object(benchmark.time, "monotonic", return_value=100.):
            benchmark.RealDynamicsMonitor._odom_callback(monitor, odom(1., 1.))
        self.assertEqual(timer.motion_started, 100.)
        with mock.patch.object(benchmark.time, "monotonic", return_value=161.):
            benchmark.RealDynamicsMonitor._odom_callback(monitor, odom(100., 1.))
        self.assertEqual(monitor.status, "timeout")

    def test_launch_loop_separates_long_loading_flight_and_no_motion(self):
        # 用真实里程计回调和 launch_trial 循环验证计时接线，不启动任何外部进程。
        for moving_at, arrival_at, expected, ended_at in (
                (100., 120., "success", 120.),
                (None, None, "startup_timeout", 180.),
                (100., None, "timeout", 160.)):
            with self.subTest(expected=expected), tempfile.TemporaryDirectory() as temporary:
                output = Path(temporary)
                sensor = output / "sensor.yaml"
                sensor.write_text("resolution: 0.1\n")
                cfg = copy.deepcopy(self.cfg)
                cfg["runtime"]["record_rosbag"] = False
                now = [0.]
                monitor = SimpleNamespace(reset=mock.Mock(), configure=mock.Mock(), ready=mock.Mock(),
                    stable_at_reset=mock.Mock(), status=None, collision_detected=False,
                    first_collision_oi_m=None, safety_hold_observed=False, active=True,
                    goal=benchmark.np.array(self.spec.goal), arrival_radius=5.,
                    _distance=lambda *args, **kwargs: None)
                monitor.begin = mock.Mock()
                def spin(node, timeout_sec):
                    now[0] += 10.
                    if now[0] > 300.:
                        raise AssertionError("trial loop did not terminate")
                    moving = moving_at is not None and now[0] >= moving_at
                    arrived = arrival_at is not None and now[0] >= arrival_at
                    msg = SimpleNamespace(pose=SimpleNamespace(pose=SimpleNamespace(
                        position=SimpleNamespace(x=100. if arrived else 0., y=0., z=2.))),
                        twist=SimpleNamespace(twist=SimpleNamespace(
                            linear=SimpleNamespace(x=1. if moving else 0., y=0., z=0.))))
                    benchmark.RealDynamicsMonitor._odom_callback(node, msg)
                with mock.patch.object(benchmark, "sensor_config", return_value=sensor), \
                        mock.patch.object(benchmark, "Process") as process, \
                        mock.patch.object(benchmark, "assert_clean_ros_graph"), \
                        mock.patch.object(benchmark, "wait_for", return_value=True), \
                        mock.patch.object(benchmark.time, "sleep"), \
                        mock.patch.object(benchmark.time, "monotonic", side_effect=lambda: now[0]), \
                        mock.patch.object(benchmark, "rclpy", SimpleNamespace(spin_once=spin)):
                    process.return_value.alive.return_value = True
                    result = benchmark.launch_trial(cfg, monitor, self.spec, Path("/student.pt"), output)
                self.assertEqual(result["status"], expected)
                self.assertEqual(now[0], ended_at)
                self.assertEqual(result["startup_wait_s"], moving_at if moving_at is not None else 180.)
                self.assertEqual(result["flight_elapsed_wall_s"],
                                 ended_at - moving_at if moving_at is not None else None)

    def test_timer_cli_overrides_and_rejects_invalid_values(self):
        with tempfile.TemporaryDirectory() as temporary:
            checkpoint = Path(temporary) / "student.pt"
            checkpoint.touch()
            with mock.patch("sys.stdout", new_callable=io.StringIO) as output:
                benchmark.main(["--checkpoint", str(checkpoint), "--dry-run",
                                "--flight-timeout", "75", "--startup-timeout", "240"],
                               default_config=CONFIG, student_only=True)
            self.assertIn("准备等待上限=240 s；飞行上限=75 s", output.getvalue())
            for flag, value in (("--flight-timeout", "0"), ("--startup-timeout", "nan")):
                with self.assertRaises(ValueError):
                    benchmark.main(["--checkpoint", str(checkpoint), "--dry-run", flag, value],
                                   default_config=CONFIG, student_only=True)

    def test_current_metrics_and_final_sample_statistics_are_separate(self):
        rows = [dict(scene="forest", map_index=8, success=1, reached_goal=1,
                     oi_m=.6, time_to_success_s=20., status="success", trial_dir="/trial/0"),
                dict(scene="forest", map_index=8, success=0, reached_goal=0,
                     oi_m=.2, time_to_success_s=None, status="timeout", trial_dir="/trial/1")]
        with tempfile.TemporaryDirectory() as temporary:
            summary = benchmark.summarize(rows, Path(temporary))
        with mock.patch("sys.stdout", new_callable=io.StringIO) as output:
            benchmark.print_trial(rows[-1], summary)
        current = output.getvalue()
        self.assertIn("forest_map8: 1/2, 成功率=50.00%, 到达率=50.00%", current)
        self.assertIn("排除 preflight_unstable（0 轮）: 1/2, 成功率=50.00%, 到达率=50.00%", current)
        self.assertIn("OI_m: 0.2000", current)
        self.assertIn("TS_s: N/A", current)
        self.assertIn("status=timeout; log: /trial/1", current)
        self.assertNotIn("±", current)
        with mock.patch("sys.stdout", new_callable=io.StringIO) as output:
            benchmark.print_summary(summary, "AERO-Flow")
        self.assertIn("AERO-Flow closed-loop evaluation (mean ± sample std)", output.getvalue())
        self.assertIn("OI_m: 0.4000 ± 0.2828 (n=2)", output.getvalue())
        self.assertIn("TS_s: 20.0000 ± 0.0000 (n=1)", output.getvalue())

    def test_old_timer_identity_cannot_be_mixed_into_new_results(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            checkpoint = root / "student.pt"
            checkpoint.write_bytes(b"weights")
            output = root / "output"
            prepare_student_output(self.cfg, checkpoint, output, False)
            manifest = output / "benchmark_identity.json"
            identity = json.loads(manifest.read_text())
            identity["schema_version"] = 1
            manifest.write_text(json.dumps(identity))
            with self.assertRaisesRegex(ValueError, "参数不同"):
                prepare_student_output(self.cfg, checkpoint, output, True)

    def test_student_command_is_accepted_by_real_parser(self):
        self.cfg["flight"]["arrival_radius_m"] = 2.5
        self.cfg["runtime"]["use_rviz"] = True
        self.cfg["planner"]["plan_from_reference"] = True
        self.cfg["simulator"]["odom_topic"] = "/custom/odom"
        command = benchmark.build_planner_command(self.cfg, self.spec, Path("/weight.pt"), Path("/stats.json"))
        self.assertTrue(command[2].endswith("test_aero_flow_ros2.py"))
        args = student_parser().parse_args(command[3:])
        self.assertEqual(args.checkpoint, "/weight.pt")
        self.assertEqual(args.planner_stats, Path("/stats.json"))
        self.assertEqual(args.arrival_radius, 2.5)
        self.assertEqual(args.num_samples, 8)
        self.assertEqual(args.odom_topic, "/custom/odom")
        self.assertTrue(args.plan_from_reference)
        self.assertEqual(args.visualize, 1)
        self.assertFalse(args.dry_run or args.wait_for_goal or args.check_model)
        self.assertFalse(args.deterministic_sde)
        self.assertNotIn("--deterministic-sde", command)
        self.assertNotIn("--flow-checkpoint", command)

    def test_deterministic_sde_yaml_and_cli_reach_the_ros_parser(self):
        with tempfile.TemporaryDirectory() as temporary:
            checkpoint = Path(temporary) / "student.pt"
            checkpoint.touch()
            for yaml_value, flags in ((True, []), (False, ["--deterministic-sde"])):
                with self.subTest(yaml_value=yaml_value):
                    cfg = copy.deepcopy(self.cfg)
                    cfg["planner"]["deterministic_sde"] = yaml_value
                    with mock.patch.object(benchmark, "load_config", return_value=cfg), \
                            mock.patch("sys.stdout", new_callable=io.StringIO) as output:
                        benchmark.main(["--checkpoint", str(checkpoint), "--scene", "forest",
                                        "--trials-per-scene", "1", "--dry-run", *flags],
                                       default_config=CONFIG, student_only=True)
                    self.assertIn("--deterministic-sde", output.getvalue())
                    command = benchmark.build_planner_command(cfg, self.spec, checkpoint, Path("stats.json"))
                    self.assertTrue(student_parser().parse_args(command[3:]).deterministic_sde)

    def test_legacy_command_preserved(self):
        for config, mode in ((benchmark.DEFAULT_CONFIG, "baseline"), (CONFIG.with_name("aero_flow_controller_eval.yaml"), "flow")):
            cfg = benchmark.load_config(config)
            command = benchmark.build_planner_command(cfg, self.spec, Path("/aero.pth"), Path("/stats.json"))
            self.assertTrue(command[2].endswith("test_yopo_ros2_moe.py"))
            self.assertEqual(command[command.index("--planner-mode") + 1], mode)
            self.assertEqual("--flow-checkpoint" in command, mode == "flow")

    def test_per_trial_seeds_stable_and_distinct(self):
        plan = benchmark.make_plan(self.cfg, 20)
        seeds = [benchmark.seed_for(self.cfg, spec) for spec in plan]
        self.assertEqual(seeds, [benchmark.seed_for(self.cfg, spec) for spec in plan])
        self.assertEqual(len(seeds), len(set(seeds)))
        self.assertTrue(all(0 <= seed < 2**32 for seed in seeds))

    def test_invalid_student_settings_rejected(self):
        cases = [("planner", "num_samples", 0), ("planner", "noise_mode", "bad"),
                 ("planner", "deterministic_sde", "false"),
                 ("planner", "flow_checkpoint", "old.pt"), ("flight", "arrival_radius_m", float("nan")),
                 ("flight", "startup_timeout_sec", 0), ("runtime", "record_rosbag", False), ("runtime", "rosbag_topics", []),
                 ("runtime", "reject_existing_nodes", False), ("metrics", "terminate_on_safety_hold", True)]
        for section, key, value in cases:
            with self.subTest(key=key):
                cfg = copy.deepcopy(self.cfg)
                cfg[section][key] = value
                with self.assertRaises(ValueError):
                    validate_student_config(cfg)

    def test_dry_run_has_no_output_or_process_side_effects(self):
        with tempfile.TemporaryDirectory() as temporary:
            checkpoint = Path(temporary) / "student.pt"
            checkpoint.write_bytes(b"dry-run does not load a model")
            output = Path(temporary) / "output"
            with mock.patch.object(benchmark.Process, "start") as start, mock.patch("sys.stdout", new_callable=io.StringIO):
                result = benchmark.main(["--checkpoint", str(checkpoint), "--output-dir", str(output),
                                         "--scene", "forest", "--trials-per-scene", "2", "--dry-run"],
                                        default_config=CONFIG, student_only=True)
            self.assertEqual(result, 0)
            start.assert_not_called()
            self.assertFalse(output.exists())

    def test_zero_trials_and_partly_unknown_scenes_rejected(self):
        for flags in (["--trials-per-scene", "0"], ["--scene", "forest", "--scene", "typo"]):
            with tempfile.TemporaryDirectory() as temporary:
                checkpoint = Path(temporary) / "student.pt"
                checkpoint.touch()
                with self.assertRaises(ValueError):
                    benchmark.main(["--checkpoint", str(checkpoint), "--dry-run", *flags],
                                   default_config=CONFIG, student_only=True)

    def test_identity_allows_extension_but_not_changed_weights_or_config(self):
        with tempfile.TemporaryDirectory() as temporary:
            checkpoint = Path(temporary) / "student.pt"
            checkpoint.write_bytes(b"weights-v1")
            output = Path(temporary) / "output"
            prepare_student_output(self.cfg, checkpoint, output, True)
            cfg = copy.deepcopy(self.cfg)
            cfg["experiment"]["trials_per_scene"] = 30
            cfg["planner"]["deterministic_sde"] = False
            prepare_student_output(cfg, checkpoint, output, True)
            cfg["planner"]["deterministic_sde"] = True
            with self.assertRaisesRegex(ValueError, "参数不同"):
                prepare_student_output(cfg, checkpoint, output, True)
            cfg["planner"]["deterministic_sde"] = False
            cfg["planner"]["num_samples"] = 4
            with self.assertRaisesRegex(ValueError, "参数不同"):
                prepare_student_output(cfg, checkpoint, output, True)
            checkpoint.write_bytes(b"weights-v2")
            with self.assertRaises(ValueError):
                prepare_student_output(self.cfg, checkpoint, output, True)

    def test_unknown_output_files_not_overwritten(self):
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary)
            checkpoint = output / "student.pt"
            checkpoint.write_bytes(b"keep")
            with self.assertRaisesRegex(ValueError, "非空"):
                prepare_student_output(self.cfg, checkpoint, output, True)
            self.assertEqual(checkpoint.read_bytes(), b"keep")

    def test_snapshot_is_frozen_when_training_updates_source(self):
        with tempfile.TemporaryDirectory() as temporary:
            checkpoint = Path(temporary) / "best.pt"
            checkpoint.write_bytes(b"old-weights")
            output = Path(temporary) / "output"
            snapshot = prepare_student_output(self.cfg, checkpoint, output, True)
            checkpoint.write_bytes(b"new-weights")
            self.assertEqual(snapshot.read_bytes(), b"old-weights")
            # 用户可显式传入旧副本继续同一批次。
            self.assertEqual(prepare_student_output(self.cfg, snapshot, output, True), snapshot)

    def test_full_and_inference_snapshots_load_through_student_planner(self):
        # Exercise the real benchmark snapshot -> ROS-independent planner chain,
        # using a tiny image backbone without loading any production checkpoint.
        import numpy as np
        import torch
        from config.aero_flow_config import AeroFlowConfig
        from policy.aero_flow_checkpoint import export_inference_checkpoint, save_checkpoint
        from policy.aero_flow_network import AeroFlowNetwork
        from policy.aero_flow_ros_adapter import StudentPlanner
        from policy.aero_flow_train import AeroFlowTrainer
        from policy.yopo_network_moe import YopoNetworkMoEV2
        from tests.test_aero_flow_backbone import TinyImageBackbone
        from tests.test_aero_flow_unified import poly_objective

        previous_threads = torch.get_num_threads()
        torch.set_num_threads(2)
        self.addCleanup(torch.set_num_threads, previous_threads)
        with tempfile.TemporaryDirectory() as temporary, \
                mock.patch("policy.yopo_network_moe.YopoBackbone", TinyImageBackbone):
            root = Path(temporary)
            aero = YopoNetworkMoEV2(hidden_state=8, num_experts=2, fusion_hidden_dim=16,
                                    use_flow_matching=False)
            policy = AeroFlowNetwork(aero, student_hidden_dim=16)
            configuration = AeroFlowConfig(device="cpu", student_hidden_dim=16,
                                           num_workers=0, wandb_mode="disabled")
            trainer = AeroFlowTrainer(configuration, policy, poly_objective())
            full = root / "full.pt"
            compact = root / "inference.pt"
            save_checkpoint(full, trainer)
            export_inference_checkpoint(full, compact)
            results = []
            for checkpoint in (full, compact):
                with self.subTest(checkpoint=checkpoint.name):
                    output = root / checkpoint.stem
                    snapshot = prepare_student_output(self.cfg, checkpoint, output, False)
                    self.assertEqual(snapshot.read_bytes(), checkpoint.read_bytes())
                    # Snapshot identity and command construction need no training metadata.
                    self.assertEqual(prepare_student_output(self.cfg, snapshot, output, True), snapshot)
                    command = benchmark.build_planner_command(self.cfg, self.spec, snapshot, output / "stats.json")
                    args = student_parser().parse_args(command[3:])
                    self.assertEqual(Path(args.checkpoint), snapshot)
                    planner = StudentPlanner.load(snapshot, "cpu", num_samples=args.num_samples,
                                                  seed=37, noise_mode="fixed")
                    planner.warm_up()
                    results.append(planner.plan(np.ones((1, 1, 96, 160), dtype=np.float32),
                                                np.zeros((1, 9), dtype=np.float32), return_all=False))
            np.testing.assert_array_equal(results[0]["selected_terminal"], results[1]["selected_terminal"])
            self.assertEqual(results[0]["selected_index"], results[1]["selected_index"])
            self.assertEqual(results[0]["selected_cost"], results[1]["selected_cost"])

    def test_trial_uses_student_and_offline_collision_overrides_success(self):
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary)
            sensor = output / "sensor.yaml"
            sensor.write_text("resolution: 0.1\n")
            trial_dir = output / "trials" / f"{self.spec.scene}_map{self.spec.map_index}_trial00"
            # 模拟之前 Ctrl+C 留下的目录，重试必须保留它，而不是覆盖日志/rosbag。
            trial_dir.mkdir(parents=True)
            (trial_dir / "previous.log").write_text("keep previous attempt")
            monitor = SimpleNamespace(reset=mock.Mock(), configure=mock.Mock(), ready=mock.Mock(),
                stable_at_reset=mock.Mock(), status=None, collision_detected=False,
                first_collision_oi_m=None, safety_hold_observed=False)
            monitor.begin = mock.Mock(side_effect=lambda *args: setattr(monitor, "status", "success"))
            processes = []

            def fake_process(name, command, cwd, log_path, env):
                def start():
                    if name == "rosbag":
                        (trial_dir / "bag").mkdir(parents=True)
                        (trial_dir / "bag/metadata.yaml").write_text("fake bag, never launches DDS")
                    if name == "aero_flow":
                        (trial_dir / "planner_stats.json").write_text(json.dumps({"frames": 10,
                            "selected_raw_oor_frames": 3, "selected_raw_oor_ratio": .3}))
                process = SimpleNamespace(name=name, command=command, start=mock.Mock(side_effect=start),
                                          stop=mock.Mock(), alive=lambda: True)
                processes.append(process)
                return process

            with mock.patch.object(benchmark, "sensor_config", return_value=sensor), \
                    mock.patch.object(benchmark, "Process", side_effect=fake_process), \
                    mock.patch.object(benchmark, "assert_clean_ros_graph"), \
                    mock.patch.object(benchmark, "wait_for", return_value=True), \
                    mock.patch.object(benchmark.time, "sleep"), \
                    mock.patch.object(benchmark, "run_postprocess", return_value={"oi_m": .4}), \
                    mock.patch("sys.stdout", new_callable=io.StringIO):
                result = benchmark.launch_trial(self.cfg, monitor, self.spec, Path("/student.pt"), output)
            self.assertEqual(result["status"], "collision")
            self.assertEqual(result["success"], 0)
            self.assertEqual(result["reached_goal"], 1)
            self.assertEqual(result["metrics_valid"], 1)
            self.assertEqual(result["planner_selected_raw_oor_ratio"], .3)
            self.assertTrue(next(p for p in processes if p.name == "aero_flow").command[2].endswith("test_aero_flow_ros2.py"))
            self.assertEqual(len(list((output / "interrupted_attempts").glob("*/previous.log"))), 1)
            for process in processes:
                process.stop.assert_called_once()

    def test_keyboard_interrupt_cleans_only_owned_processes(self):
        with tempfile.TemporaryDirectory() as temporary:
            sensor = Path(temporary) / "sensor.yaml"
            sensor.write_text("resolution: 0.1\n")
            monitor = SimpleNamespace(reset=mock.Mock(), configure=mock.Mock(), ready=mock.Mock())
            with mock.patch.object(benchmark, "sensor_config", return_value=sensor), \
                    mock.patch.object(benchmark, "Process") as process, \
                    mock.patch.object(benchmark, "assert_clean_ros_graph"), \
                    mock.patch.object(benchmark, "wait_for", side_effect=KeyboardInterrupt), \
                    mock.patch.object(benchmark.time, "sleep"):
                with self.assertRaises(KeyboardInterrupt):
                    benchmark.launch_trial(self.cfg, monitor, self.spec, Path("/student.pt"), Path(temporary))
            self.assertEqual(process.call_count, 4)
            self.assertEqual(process.return_value.stop.call_count, 4)

    def test_json_status_not_misclassified_as_safety_gate(self):
        monitor = SimpleNamespace(active=True, hold_since=None, safety_hold_observed=False)
        benchmark.RealDynamicsMonitor._status_callback(monitor, SimpleNamespace(data='{"status":"input_hold"}'))
        self.assertEqual(monitor.planner_status, "input_hold")
        self.assertIsNone(monitor.hold_since)
        self.assertFalse(monitor.safety_hold_observed)
        benchmark.RealDynamicsMonitor._status_callback(monitor, SimpleNamespace(data="safety_hold"))
        self.assertIsNotNone(monitor.hold_since)
        self.assertTrue(monitor.safety_hold_observed)

    def test_stats_all_frames_and_atomic_json(self):
        stats = PlannerStatistics()
        self.assertIsNone(stats.snapshot()["selected_raw_oor_ratio"])
        stats.record(True, 2., 3.)
        stats.record(False, 4., 5.)
        stats.failures += 1
        stats.controls["input_hold"] += 2
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "planner_stats.json"
            stats.write(path, {"final": True})
            result = json.loads(path.read_text())
            self.assertEqual(result["frames"], 2)
            self.assertEqual(result["selected_raw_oor_ratio"], .5)
            self.assertEqual(result["inference_ms_mean"], 3.)
            self.assertEqual(result["inference_ms_max"], 4.)
            self.assertEqual(result["planning_failures"], 1)
            self.assertEqual(result["input_hold_ticks"], 2)
            self.assertFalse(path.with_name(path.name + ".tmp").exists())

    def test_summary_keeps_collided_arrivals_separate(self):
        rows = [{"scene": "forest", "map_index": 0, "success": 1, "reached_goal": 1, "time_to_success_s": 20.,
                 "planner_selected_raw_oor_ratio": .5},
                {"scene": "forest", "map_index": 0, "success": 0, "reached_goal": 1, "time_to_success_s": 30.,
                 "planner_selected_raw_oor_ratio": .7}]
        with tempfile.TemporaryDirectory() as temporary:
            row = benchmark.summarize(rows, Path(temporary))[0]
        self.assertEqual(row["success_rate"], .5)
        self.assertEqual(row["reached_goal_rate"], 1.)
        self.assertEqual(row["time_to_success_s_reached_goal_mean"], 25.)
        self.assertAlmostEqual(row["planner_selected_raw_oor_ratio_all_trials_mean"], .6)

    def test_summary_excludes_only_preflight_unstable_from_additional_rates(self):
        rows = [dict(scene="forest", map_index=8, success=str(success), reached_goal=str(reached),
                     status=status, trial_dir=f"/trial/{index}")
                for index, (success, reached, status) in enumerate([
                    (1, 1, "success"), (0, 1, "collision"),
                    (0, 0, "preflight_unstable"), (0, 0, "startup_failure"), (0, 0, "timeout")])]
        with tempfile.TemporaryDirectory() as temporary:
            summary = benchmark.summarize(rows, Path(temporary))
            saved = json.loads((Path(temporary) / "summary.json").read_text())["scenes"]
        self.assertEqual(saved, summary)
        row = summary[0]
        self.assertEqual(row["success_rate"], 1 / 5)
        self.assertEqual(row["reached_goal_rate"], 2 / 5)
        self.assertEqual(row["preflight_unstable_count"], 1)
        self.assertEqual(row["trials_excluding_preflight_unstable"], 4)
        self.assertEqual(row["success_count_excluding_preflight_unstable"], 1)
        self.assertEqual(row["reached_goal_count_excluding_preflight_unstable"], 2)
        self.assertEqual(row["success_rate_excluding_preflight_unstable"], 1 / 4)
        self.assertEqual(row["reached_goal_rate_excluding_preflight_unstable"], 2 / 4)
        expected = "排除 preflight_unstable（1 轮）: 1/4, 成功率=25.00%, 到达率=50.00%"
        with mock.patch("sys.stdout", new_callable=io.StringIO) as output:
            benchmark.print_trial(rows[-1], summary)
        self.assertIn(expected, output.getvalue())
        with mock.patch("sys.stdout", new_callable=io.StringIO) as output:
            benchmark.print_summary(summary)
        self.assertIn(expected, output.getvalue())

    def test_excluded_rates_handle_empty_denominator_per_scene(self):
        rows = [dict(scene="forest", map_index=8, success=0, reached_goal=0, status="preflight_unstable"),
                dict(scene="forest", map_index=9, success=1, reached_goal=1, status="success")]
        with tempfile.TemporaryDirectory() as temporary:
            summary = benchmark.summarize(rows, Path(temporary))
        excluded, success = summary
        self.assertEqual(excluded["trials_excluding_preflight_unstable"], 0)
        self.assertIsNone(excluded["success_rate_excluding_preflight_unstable"])
        self.assertIsNone(excluded["reached_goal_rate_excluding_preflight_unstable"])
        self.assertEqual(success["trials_excluding_preflight_unstable"], 1)
        self.assertEqual(success["success_rate_excluding_preflight_unstable"], 1.)
        self.assertEqual(success["reached_goal_rate_excluding_preflight_unstable"], 1.)
        with mock.patch("sys.stdout", new_callable=io.StringIO) as output:
            benchmark.print_rates(excluded)
        self.assertIn("排除 preflight_unstable（1 轮）: 0/0, 成功率=N/A, 到达率=N/A", output.getvalue())

    def test_baseline_inference_printed_without_student_metrics(self):
        rows = [{"scene": "forest", "map_index": 8, "success": 1, "reached_goal": 1,
                 "planner_inference_ms_mean": value} for value in (2., 4., None)]
        with tempfile.TemporaryDirectory() as temporary:
            summary = benchmark.summarize(rows, Path(temporary))
        self.assertEqual(summary[0]["planner_inference_ms_mean_all_trials_mean"], 3.)
        self.assertEqual(summary[0]["planner_inference_ms_mean_all_trials_count"], 2)
        with mock.patch("sys.stdout", new_callable=io.StringIO) as output:
            benchmark.print_summary(summary)
        self.assertIn("PT_ms: 3.0000 ± 1.4142 (n=2)", output.getvalue())
        self.assertNotIn("Student inference", output.getvalue())



if __name__ == "__main__":
    unittest.main()
