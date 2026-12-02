import csv
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from eval.plot_closed_loop_trajectories import collect_run, load_window


def write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


class TrajectoryPlotTests(unittest.TestCase):
    def test_window_excludes_wait_and_hold_without_sorting_x(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "trajectory.csv"
            positions = [0, 0, 2, 1, 9, 10]
            write_csv(path, [dict(t=i, px=x, py=0, pz=2, vx=int(i >= 1), vy=0, vz=0)
                             for i, x in enumerate(positions)])
            points, info = load_window(path, np.array([10, 0, 2]), .005, 1.)
            np.testing.assert_array_equal(points[:, 0], [0, 2, 1, 9])
            self.assertEqual((info["start_index"], info["end_index"]), (1, 4))
            self.assertTrue(info["arrival_found_in_window"])
            full, _ = load_window(path, np.array([10, 0, 2]), .005, 1., "full")
            self.assertEqual(len(full), 6)

    def test_unreached_flight_keeps_last_sample_and_stationary_is_reported(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "trajectory.csv"
            rows = [dict(t=i, px=i, py=0, pz=2, vx=1, vy=0, vz=0) for i in range(4)]
            write_csv(path, rows)
            points, info = load_window(path, np.array([100, 0, 2]), .005, 5.)
            self.assertEqual(len(points), 4)
            self.assertFalse(info["arrival_found_in_window"])
            for row in rows:
                row["vx"] = 0
            write_csv(path, rows)
            with self.assertRaisesRegex(ValueError, "no motion"):
                load_window(path, np.array([100, 0, 2]), .005, 5.)

    def test_relocated_run_preserves_collision_and_reports_missing_trial(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            row = dict(scene="forest", map_index=8, trial_id=0, status="collision", success=0,
                       trajectory_csv="/missing/old_location/trajectory.csv", metrics_valid=1,
                       start_x=0, start_y=0, start_z=2, goal_x=10, goal_y=0, goal_z=2)
            write_csv(root / "trials.csv", [row, {**row, "trial_id": 1, "trajectory_csv": "",
                                                   "status": "preflight_unstable", "metrics_valid": 0}])
            (root / "effective_config.json").write_text(json.dumps({
                "flight": {"arrival_radius_m": 1, "motion_speed_threshold_mps": .1}}))
            write_csv(root / "trials/forest_map8_trial00/trajectory.csv", [
                dict(t=i, px=x, py=0, pz=2, vx=1, vy=0, vz=0)
                for i, x in enumerate([0, 6, 9, 10])])
            trials, report = collect_run("Flow", root)
            self.assertEqual(len(trials), 1)
            self.assertFalse(trials[0]["success"])
            self.assertEqual(len(trials[0]["points"]), 3)
            self.assertEqual(report["skipped"][0]["status"], "preflight_unstable")
            selected, _ = collect_run("Flow", root, only_success=True)
            self.assertEqual(selected, [])


if __name__ == "__main__":
    unittest.main()
