"""Fixed-height deployment: configuration, control feedback and metric wiring."""
import copy
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
import numpy as np
from scipy.spatial import cKDTree
from policy.aero_flow_height import project_height, height_acceleration, height_metrics
from eval import aero_moe_controller_benchmark as benchmark
from eval.aero_flow_benchmark_config import validate_student_config
from test_aero_flow_ros2 import parser

ROOT = Path(__file__).resolve().parents[1]


class HeightTests(unittest.TestCase):
    def test_projection_preserves_horizontal_motion_and_feedback_direction(self):
        pva=np.arange(18,dtype=float).reshape(2,3,3)
        projected=project_height(pva,2.)
        np.testing.assert_array_equal(projected[...,:2],pva[...,:2])
        np.testing.assert_array_equal(projected[:,0,2],[2.,2.])
        np.testing.assert_array_equal(projected[:,1:,2],0.)
        self.assertLess(height_acceleration(2.,2.1,0.),0.)
        self.assertGreater(height_acceleration(2.,1.9,0.),0.)
        self.assertEqual(height_acceleration(2.,5.,3.),-4.)

    def test_config_forwarding_and_start_goal_agreement(self):
        cfg=benchmark.load_config(ROOT/"data_process/generalization_maps/dynamic_scene/student_pillars_moving_height2m.yaml")
        validate_student_config(cfg)
        spec=benchmark.make_plan(cfg,1)[0]
        command=benchmark.build_planner_command(cfg,spec,Path('/weight.pt'),Path('/stats.json'))
        args=parser().parse_args(command[3:])
        self.assertEqual(args.fixed_height,2.)
        self.assertEqual(args.height_kp,6.2)
        invalid=copy.deepcopy(cfg)
        invalid['flight']['goal'][2]=3.
        with self.assertRaises(ValueError):validate_student_config(invalid)

    def test_online_and_offline_height_violations_are_visible(self):
        mon=SimpleNamespace(active=True,status=None,trial_clock=None,fixed_height_m=2.,height_tolerance_m=.2,
                            height_violation=False)
        msg=SimpleNamespace(pose=SimpleNamespace(pose=SimpleNamespace(position=SimpleNamespace(x=1.,y=0.,z=2.25))),
                            twist=SimpleNamespace(twist=SimpleNamespace(linear=SimpleNamespace(x=1.,y=0.,z=0.))))
        benchmark.RealDynamicsMonitor._odom_callback(mon,msg)
        self.assertEqual(mon.status,'height_violation')
        self.assertTrue(mon.height_violation)
        tree=cKDTree([[0.,0.,0.]])
        mon._exact=lambda:tree
        mon._fold=lambda p:p
        mon.dynamic_distance=None
        mon.arrival_radius=5.
        fields=['t','px','py','pz','vx','vy','vz','wx','wy','wz']
        rows=[dict(zip(fields,[t,1.,0.,z,1.,0.,0.,0.,0.,0.])) for t,z in [(0.,2.),(.02,2.25)]]
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'trajectory.csv'
            benchmark.write_csv(path,rows)
            result=benchmark.RealDynamicsMonitor.offline_metrics(mon,path,(100.,0.,2.),.005)
        self.assertEqual(result['height_violation'],1)
        self.assertEqual(result['height_max_error_m'],.25)


if __name__=='__main__':unittest.main()
