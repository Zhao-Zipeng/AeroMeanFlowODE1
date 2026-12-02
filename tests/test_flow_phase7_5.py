"""Analytic checks of diagnostic metrics and a short unchanged-FM training path."""

import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import torch
from ruamel.yaml.scalarfloat import ScalarFloat

from config.config import cfg
from eval.flow_distribution_diagnostics import (fixed_diagnostic_noise, load_flow_artifact,
                                               tiny_overfit)
from eval.flow_distribution_metrics import (compare_aero_target_costs, dimension_statistics,
                                            distribution_metrics, euler_diagnostic_sweep,
                                            nearest_set_distances, per_group_diversity)
from policy.models.flow_head import PrimitiveFlowGenerator
from policy.state_transform import StateTransform
from policy.yopo_network_moe import YopoNetworkMoEV2

ROOT = Path(__file__).resolve().parents[1]


class FlowDiagnosticTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def test_per_dimension_boundary_statistics(self):
        values = torch.zeros(1, 1, 3, 9)
        values[0, 0, 0, 0] = -1
        values[0, 0, 1, 0] = 1
        values[0, 0, 1, 2] = 1.25
        values[0, 0, 2] = float('nan')
        mask = torch.tensor([[[True, True, False]]])
        stats = dimension_statistics(values, mask)
        self.assertEqual(len(stats['per_dimension']['mean']), 9)
        self.assertEqual(stats['per_dimension']['min'][0], -1)
        self.assertEqual(stats['per_dimension']['max'][0], 1)
        self.assertEqual(stats['per_dimension']['std'][0], 1)
        self.assertEqual(stats['per_dimension']['boundary_ratio'][0], 1)
        self.assertEqual(stats['per_dimension']['out_of_range_ratio'][0], 0)
        self.assertEqual(stats['per_dimension']['out_of_range_ratio'][2], .5)
        self.assertAlmostEqual(stats['overall']['out_of_range_ratio'], 1/18)
        post = dimension_statistics(values.clamp(-1, 1), mask)
        self.assertEqual(post['per_dimension']['boundary_ratio'][2], .5)
        self.assertEqual(post['overall']['out_of_range_ratio'], 0)
        with self.assertRaises(ValueError):
            dimension_statistics(values, torch.zeros_like(mask))

    def test_safety_context_exact_matching_and_decomposition(self):
        from eval.flow_safety_context_diagnostics import match_seed_indices, decompose_safety_change
        seeds = torch.arange(15*4*9).reshape(15, 4, 9).float()
        targets = seeds[:, [2, 0]]
        mask = torch.ones(15, 2, dtype=torch.bool)
        matched = match_seed_indices(seeds, targets, mask)
        torch.testing.assert_close(matched, torch.tensor([2, 0]).expand(15, -1))
        with self.assertRaises(ValueError):
            match_seed_indices(seeds, targets+.1, mask)
        old = {'query_valid': torch.tensor([[True, False]]),
               'unmasked_cost': torch.tensor([[2., 3.]]), 'masked_cost': torch.tensor([[2., 0.]])}
        new = {'query_valid': torch.tensor([[False, True]]),
               'unmasked_cost': torch.tensor([[2., 4.]]), 'masked_cost': torch.tensor([[0., 4.]])}
        result = decompose_safety_change(old, new, .5)
        self.assertEqual(result['mask_delta'].item(), .5)
        self.assertEqual(result['interpolation_delta'].item(), .5)
        self.assertEqual(result['actual_delta'].item(), 1.)
        self.assertEqual(result['decomposition_residual'].item(), 0.)
        self.assertEqual(result['changed_query_points'].item(), 2)

    def test_safety_trace_preserves_original_results_and_restores_methods(self):
        from eval.flow_safety_context_diagnostics import trace_original_safety, trace_arrays
        from loss.safety_loss import SafetyLoss
        safety = SafetyLoss.__new__(SafetyLoss)
        torch.nn.Module.__init__(safety)
        safety.voxel_size, safety.d0, safety.r = .2, 1.2, .6
        def crop(points, ids):
            return (torch.ones(1, 1, 10, 10, 10), torch.zeros(1, 3), torch.full((1, 3), 10.))
        safety.get_batch_sdf = crop
        points = torch.full((1, 15*30, 3), .8)
        points[0, 0] = 0
        ids = torch.zeros(1, 3, dtype=torch.long)
        expected = safety.get_distance_cost(points, ids)
        original = safety.get_distance_cost
        with trace_original_safety(safety) as records:
            actual = safety.get_distance_cost(points, ids)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        self.assertEqual(safety.get_distance_cost, original)
        self.assertIs(safety.get_batch_sdf, crop)
        trace = trace_arrays(records, 30)
        self.assertEqual(trace['query_valid'].shape, (15, 1, 30))
        self.assertFalse(trace['query_valid'][0, 0, 0])
        self.assertEqual(int(trace['query_valid'].sum()), 449)
        with self.assertRaises(RuntimeError):
            with trace_original_safety(safety):
                raise RuntimeError('Simulated failure')
        self.assertEqual(safety.get_distance_cost, original)

    def test_bidirectional_and_symmetric_distance(self):
        flow = torch.tensor([[[[0.]], [[2.]], [[9.]]]])
        target = torch.tensor([[[[0.], [2.], [100.]], [[0.], [100.], [100.]],
                                [[100.], [100.], [100.]]]])
        mask = torch.tensor([[[True, True, False], [True, False, False], [False, False, False]]])
        result = nearest_set_distances(flow, target, mask)
        # First group: FT=0, TF=1; second: FT=2, TF=2; third excluded.
        self.assertEqual(result['D_FT'], 1.)
        self.assertEqual(result['D_TF'], 1.5)
        self.assertEqual(result['D_sym'], 1.25)
        self.assertEqual(result['per_group_FT'].shape, (1, 3))
        self.assertEqual(result['per_group_FT'][0, 2], 0)
        self.assertFalse(result['group_valid'][0, 2])
        # Adjacent primitives cannot provide each other's nearest target.
        isolated = nearest_set_distances(torch.tensor([[[[0.]], [[10.]]]]),
                                         torch.tensor([[[[10.]], [[0.]]]]),
                                         torch.ones(1, 2, 1, dtype=torch.bool))
        self.assertEqual(isolated['D_sym'], 10.)
        with self.assertRaises(ValueError):
            nearest_set_distances(flow, target, torch.zeros_like(mask))

    def test_physical_position_distance_and_diversity(self):
        # Radius normalized -1/+1 -> 0/10m; generated radius 0 -> 5m.
        target = torch.zeros(1, 15, 2, 9)
        target[:, :, 0, 2], target[:, :, 1, 2] = -1, 1
        flow = torch.zeros(1, 15, 1, 9)
        metrics = distribution_metrics(flow, target, torch.ones(1, 15, 2, dtype=torch.bool), StateTransform())
        summary = metrics['summary']
        self.assertAlmostEqual(summary['D_FT_norm'], 1.)
        self.assertAlmostEqual(summary['D_TF_norm'], 1.)
        self.assertAlmostEqual(summary['D_FT_position'], 5., places=5)
        self.assertAlmostEqual(summary['D_TF_position'], 5., places=5)
        self.assertAlmostEqual(summary['target_diversity'], 10., places=5)
        self.assertEqual(summary['flow_diversity'], 0.)
        json.dumps(metrics, allow_nan=False)
        distances, eligible = per_group_diversity(torch.tensor([[[[0., 0., 0.], [3., 4., 0.]]]]),
                                                   torch.ones(1, 1, 2, dtype=torch.bool))
        self.assertEqual(distances.item(), 5.)
        self.assertTrue(eligible.item())

    def test_cost_comparison_median_padding_and_gain(self):
        aero = torch.tensor([[10., 2.]])
        costs = torch.tensor([[[5., 9., 1000.], [3., 4., 1000.]]])
        mask = torch.tensor([[[True, True, False], [True, True, False]]])
        result = compare_aero_target_costs(aero, costs, mask)['summary']
        self.assertEqual(result['mean_gain'], 2.)
        self.assertEqual(result['median_gain'], 2.)
        self.assertEqual(result['percentage_best_target_better_than_AERO'], 50.)
        self.assertEqual(result['J_target_median']['mean'], 5.25)
        self.assertEqual(result['J_target_worst']['max'], 9.)
        self.assertEqual(result['percentage_worst_target_worse_than_AERO'], 50.)
        json.dumps(result, allow_nan=False)

    def test_euler_sweep_fixed_noise_and_metrics(self):
        torch.manual_seed(75)
        model = SimpleNamespace(flow_head=PrimitiveFlowGenerator(73), state_transform=StateTransform())
        conditions = torch.randn(2, 73, 3, 5)
        targets = torch.rand(2, 15, 8, 9)*2-1
        mask = torch.ones(2, 15, 8, dtype=torch.bool)
        noise = fixed_diagnostic_noise(['sample-a', 'sample-b'], 75, 'cpu')
        original_noise = noise.clone()
        original_steps = cfg['flow']['num_steps']
        results = euler_diagnostic_sweep(model, conditions, targets, mask, noise)
        repeated = euler_diagnostic_sweep(model, conditions, targets, mask, noise)
        self.assertEqual(set(results), {'4', '8', '16'})
        self.assertEqual(results, repeated)
        self.assertEqual(cfg['flow']['num_steps'], original_steps)
        torch.testing.assert_close(noise, original_noise, rtol=0, atol=0)
        self.assertEqual(noise.shape, (2, 15, 32, 9))
        # Stable sample-ID noise does not depend on ordering of the diagnostic dataset.
        reversed_noise = fixed_diagnostic_noise(['sample-b', 'sample-a'], 75, 'cpu')
        torch.testing.assert_close(noise[0], reversed_noise[1], rtol=0, atol=0)
        self.assertGreater(noise.std().item(), .9)
        for data in results.values():
            self.assertEqual(len(data['summary']['per_dim_out_of_range_ratio']), 9)
            self.assertGreater(data['summary']['target_diversity'], 0)
            self.assertGreater(data['summary']['flow_diversity'], 0)
        json.dumps(results, allow_nan=False)

    def test_legacy_yaml_lr_checkpoint_loading(self):
        with tempfile.TemporaryDirectory(dir=ROOT) as tmp:
            path = Path(tmp) / 'checkpoint.pt'
            torch.save({'flow_head': {'weight': torch.ones(1)},
                        'optimizer': {'param_groups': [{'lr': ScalarFloat(.001)}]}}, path)
            state = load_flow_artifact(path, 'cpu')
            self.assertIs(type(state['optimizer']['param_groups'][0]['lr']), float)
            self.assertEqual(state['optimizer']['param_groups'][0]['lr'], .001)

    def test_tiny_overfit_fixed_representation_and_update_limit(self):
        torch.manual_seed(1)
        model = YopoNetworkMoEV2(use_flow_matching=True).eval()
        targets = torch.rand(2, 15, 8, 9)*2-1
        batch = dict(depth=torch.randn(2, 1, 96, 160), state=torch.randn(2, 9),
                     flow_target_params=targets, flow_target_weights=torch.full((2, 15, 8), 1/8),
                     flow_target_valid_mask=torch.ones(2, 15, 8, dtype=torch.bool),
                     flow_primitive_valid=torch.ones(2, 15, dtype=torch.bool))
        with torch.no_grad():
            condition = model.extract_condition(batch['depth'], batch['state'])
        head_before = {n: v.clone() for n, v in model.flow_head.state_dict().items()}
        with tempfile.TemporaryDirectory(dir=ROOT) as tmp, contextlib.redirect_stdout(io.StringIO()):
            records = tiny_overfit(model, {'train': batch}, {'train': condition},
                                    {'train': fixed_diagnostic_noise(['a', 'b'], 75, 'cpu')},
                                    {}, Path(tmp), 2, 1, 2, 75)
            self.assertEqual([r['update'] for r in records], [0, 1, 2])
            self.assertTrue(any(not torch.equal(v, model.flow_head.state_dict()[n]) for n, v in head_before.items()))
            state = json.loads((Path(tmp) / 'tiny_training.json').read_text())
            self.assertEqual(state['actual_updates'], 2)
            self.assertEqual(state['frozen_state_before'], state['frozen_state_after'])
            self.assertTrue(all(p.grad is None for n, p in model.named_parameters() if not n.startswith('flow_head.')))
            self.assertFalse(model.image_backbone.training)
            self.assertFalse(model.fusion_moe.training)
            json.dumps(records, allow_nan=False)


if __name__ == '__main__':
    unittest.main()
