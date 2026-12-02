"""CPU contracts and optional CUDA smoke for Phase 8 planning refinement."""

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import torch

from config.config import cfg
from eval.flow_planning_metrics import summarize_true_planning
from loss.guidance_loss import GuidanceLoss
from loss.loss_function import YOPOLoss
from loss.safety_loss import SafetyLoss
from loss.smoothness_loss import SmoothnessLoss
from policy.flow_planning import (canonical_true_planning_cost,
                                  detached_softmin_planning_loss,
                                  flow_plan_objective,
                                  sample_flow_candidates_differentiable)
from policy.flow_trainer import flow_matching_loss, freeze_for_flow_training
from policy.models.flow_head import PrimitiveFlowGenerator
from policy.yopo_network_moe import YopoNetworkMoEV2
from train_flow_v2 import module_state, tensor_state_sha256
from train_flow_v2_full import cache_inventory
from train_flow_v2_plan import (load_phase7_10c_flow, load_plan_checkpoint,
                                fixed_phase8_diagnostics, mean_or_none,
                                save_plan_checkpoint)


ROOT = Path(__file__).resolve().parents[1]


class ToyPolySafety(SafetyLoss):
    def __init__(self, matrix):
        torch.nn.Module.__init__(self)
        self.traj_num = 15
        self._L = matrix
        self.sgm_time = cfg['sgm_time']
        self.eval_points = 30
        self.device = matrix.device

    def get_distance_cost(self, positions, map_id):
        # Retain the real Poly5 generation while replacing only unavailable ESDF data.
        return positions.square().sum(-1)


def toy_poly_objective():
    objective = YOPOLoss.__new__(YOPOLoss)
    torch.nn.Module.__init__(objective)
    objective.sgm_time = cfg['sgm_time']
    objective._C, objective._B, objective._L, objective._R = objective.qp_generation()
    objective.smoothness_weight = cfg['ws']
    objective.safety_weight = cfg['wc']
    objective.goal_weight = cfg['wg']
    objective.denormalize_weight(cfg['vel_max_train'])
    objective.smoothness_loss = SmoothnessLoss(objective._R)
    objective.safety_loss = ToyPolySafety(objective._L)
    objective.goal_loss = GuidanceLoss()
    objective.device = torch.device('cpu')
    return objective


def planning_batch(batch_size=2):
    return {
        'position': torch.randn(batch_size, 3),
        'rotation': torch.eye(3).repeat(batch_size, 1, 1),
        'state': torch.randn(batch_size, 9),
        'map_id': torch.zeros(batch_size, 3, dtype=torch.long),
    }


def target_batch(batch_size=2):
    mask = torch.ones(batch_size, 15, 8, dtype=torch.bool)
    return {
        'flow_target_params': torch.rand(batch_size, 15, 8, 9) * 2 - 1,
        'flow_target_weights': torch.full((batch_size, 15, 8), 1/8),
        'flow_target_valid_mask': mask,
        'flow_primitive_valid': mask.any(-1),
    }


class Phase8Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def test_formal_phase710c_checkpoint_loads_and_replaces_random_flow(self):
        torch.manual_seed(900)
        model = SimpleNamespace(flow_head=PrimitiveFlowGenerator(73))
        random_hash = tensor_state_sha256(model.flow_head.state_dict())
        state, summary = load_phase7_10c_flow(
            ROOT / 'outputs/flow_phase7_10C/flow_fresh_best.pt',
            ROOT / 'outputs/flow_phase7_10C/run_summary.json', model)
        loaded_hash = tensor_state_sha256(model.flow_head.state_dict())
        self.assertNotEqual(random_hash, loaded_hash)
        self.assertEqual(state['phase'], '7.10C-gpu-pure-fm-full')
        self.assertEqual(state['identity'], summary['identity'])
        self.assertFalse(state['identity']['loaded_phase7_10b_cpu_smoke'])
        self.assertFalse(state['identity']['loaded_v1_flow_checkpoint'])

    def test_update0_empty_rolling_metrics_are_null(self):
        self.assertIsNone(mean_or_none([]))
        self.assertEqual(mean_or_none([1., 2.]), 1.5)

    def test_only_flow_trainable_and_candidate_cost_head_has_no_gradient(self):
        torch.manual_seed(8)
        model = YopoNetworkMoEV2(use_flow_matching=True)
        report = freeze_for_flow_training(model)
        self.assertTrue(all(name.startswith('flow_head.')
                            for name in report['trainable_parameters']))
        condition = torch.randn(1, 73, 3, 5)
        candidates = sample_flow_candidates_differentiable(model.flow_head, condition, 4, 4)
        candidates.square().mean().backward()
        self.assertTrue(any(parameter.grad is not None for parameter in model.flow_head.parameters()))
        self.assertTrue(all(parameter.grad is None
                            for parameter in model.candidate_cost_head.parameters()))

    def test_differentiable_k4_sampler_shape_and_gradient(self):
        torch.manual_seed(8)
        head = PrimitiveFlowGenerator(73)
        condition = torch.randn(2, 73, 3, 5)
        noise = torch.randn(2, 15, 4, 9)
        output = sample_flow_candidates_differentiable(head, condition, 4, 4, noise)
        self.assertEqual(output.shape, (2, 15, 4, 9))
        self.assertTrue(output.requires_grad)
        output.mean().backward()
        self.assertGreater(sum(parameter.grad.abs().sum().item()
                               for parameter in head.parameters() if parameter.grad is not None), 0)

    def test_state_transform_poly5_cost_path_is_finite_and_differentiable(self):
        torch.manual_seed(8)
        model = YopoNetworkMoEV2(use_flow_matching=True)
        condition = torch.randn(2, 73, 3, 5)
        candidates = sample_flow_candidates_differentiable(model.flow_head, condition, 4, 4)
        costs = canonical_true_planning_cost(
            model, toy_poly_objective(), candidates, planning_batch())
        self.assertEqual(costs['total'].shape, (2, 15, 4))
        self.assertEqual(costs['physical_terminal'].shape, (2, 15, 4, 9))
        self.assertTrue(costs['total'].requires_grad)
        self.assertTrue(torch.isfinite(costs['total']).all())
        self.assertEqual(costs['nonfinite_count'], 0)

    def test_detached_softmin_only_detaches_weights_and_backpropagates(self):
        costs = torch.tensor([[[1., 2., 3., 4.]]], requires_grad=True)
        valid = torch.ones_like(costs, dtype=torch.bool)
        loss, details = detached_softmin_planning_loss(costs, valid, tau_plan=.2)
        self.assertFalse(details['plan_weights'].requires_grad)
        self.assertTrue(loss.requires_grad)
        loss.backward()
        self.assertIsNotNone(costs.grad)
        self.assertGreater(costs.grad.abs().sum().item(), 0)
        expected = torch.softmax(-costs.detach()/.2, -1)
        torch.testing.assert_close(costs.grad, expected)

    def test_lplan_backward_reaches_flow_but_not_nonflow_state(self):
        torch.manual_seed(8)
        model = YopoNetworkMoEV2(use_flow_matching=True)
        freeze_for_flow_training(model)
        frozen_before = tensor_state_sha256(module_state(model, 'flow_head.', False))
        condition = torch.randn(2, 73, 3, 5)
        candidates = sample_flow_candidates_differentiable(model.flow_head, condition, 4, 4)
        result = canonical_true_planning_cost(
            model, toy_poly_objective(), candidates, planning_batch())
        loss, _ = detached_softmin_planning_loss(
            result['total'], result['valid_candidates'], tau_plan=.2)
        loss.backward()
        flow_gradient = sum(parameter.grad.abs().sum().item()
                            for parameter in model.flow_head.parameters() if parameter.grad is not None)
        self.assertGreater(flow_gradient, 0)
        self.assertTrue(all(parameter.grad is None for name, parameter in model.named_parameters()
                            if not name.startswith('flow_head.')))
        self.assertEqual(frozen_before,
                         tensor_state_sha256(module_state(model, 'flow_head.', False)))

    def test_lambda_zero_is_exact_pure_fm_semantics(self):
        torch.manual_seed(8)
        model = YopoNetworkMoEV2(use_flow_matching=True)
        condition = torch.randn(2, 73, 3, 5)
        targets = target_batch()
        expected_generator = torch.Generator().manual_seed(91)
        actual_generator = torch.Generator().manual_seed(91)
        expected, _ = flow_matching_loss(model.flow_head, condition, targets, expected_generator)
        actual, details = flow_plan_objective(
            model.flow_head, condition, targets, planning_batch(), model,
            toy_poly_objective(), lambda_plan=0, fm_generator=actual_generator)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        self.assertIsNone(details['L_plan'])
        self.assertIsNone(details['planning'])

    def test_nonfinite_cost_fails_loudly(self):
        costs = torch.tensor([[[1., float('nan')]]], requires_grad=True)
        with self.assertRaises(FloatingPointError):
            detached_softmin_planning_loss(costs, torch.ones_like(costs, dtype=torch.bool))

    def test_planning_metrics_best_gain_components_and_environments(self):
        aero = {'total': torch.tensor([[[5.], [2.]]]), 'components': {}}
        flow = {
            'total': torch.tensor([[[4., 6., 7., 8.], [3., 2., 4., 5.]]]),
            'components': {
                'safe': torch.tensor([[[1., 2., 3., 4.], [1., 1., 2., 2.]]]),
                'smooth': torch.ones(1, 2, 4),
                'goal': torch.ones(1, 2, 4) * 2,
            },
        }
        result = summarize_true_planning(
            aero, flow, torch.ones(1, 2, dtype=torch.bool), torch.tensor([0]))
        self.assertEqual(result['global']['best_of_K_gain']['mean'], .5)
        self.assertEqual(result['global']['fraction_best_strictly_better_than_AERO'], .5)
        self.assertEqual(result['global']['fraction_best_less_equal_AERO'], 1.)
        self.assertIn('0', result['by_environment'])

    def test_update0_distribution_and_planning_diagnostics_run_on_cpu(self):
        torch.manual_seed(8)
        model = YopoNetworkMoEV2(use_flow_matching=True).eval()
        batch_size = 2
        targets = target_batch(batch_size)
        observations = planning_batch(batch_size)
        cached = {
            'condition': torch.randn(batch_size, 73, 3, 5),
            'target': targets['flow_target_params'],
            'weights': targets['flow_target_weights'],
            'mask': targets['flow_target_valid_mask'],
            'primitive_valid': targets['flow_primitive_valid'],
            'environment_id': torch.tensor([0, 1]),
            'aero_params': torch.zeros(batch_size, 15, 1, 9),
            'sample_id': ['a', 'b'],
            **observations,
        }
        args = SimpleNamespace(validation_seed=714, diagnostic_batch_size=2,
                               planning_diagnostic_batch_size=2, num_steps=4, k_plan=4)
        noise = torch.randn(batch_size, 15, 8, 9)
        distribution, planning = fixed_phase8_diagnostics(
            model, toy_poly_objective(), {'train': cached, 'val': cached},
            {'train': noise, 'val': noise}, torch.device('cpu'), args)
        self.assertIn('D_TF_weighted_norm', distribution['val']['global']['summary'])
        self.assertIn('J_Flow_best', planning['val']['global'])
        self.assertEqual(planning['val']['nan_inf_count'], 0)

    def test_phase8_checkpoint_roundtrip_resume_and_source_rejection(self):
        torch.manual_seed(8)
        source = SimpleNamespace(flow_head=PrimitiveFlowGenerator(73))
        optimizer = torch.optim.Adam(source.flow_head.parameters(), lr=3e-4)
        fm_generator = torch.Generator().manual_seed(811)
        plan_generator = torch.Generator().manual_seed(812)
        identity = {'source_phase': '7.10C-gpu-pure-fm-full'}
        configuration = {'lambda_plan': .01, 'tau_plan': .2, 'K_plan': 4}
        progress = {'update': 5000, 'samples_consumed': 320000,
                    'next_epoch': 1, 'next_sample_offset': 320000}
        with tempfile.TemporaryDirectory(dir=ROOT) as temporary:
            path = Path(temporary) / 'flow_plan_005000.pt'
            save_plan_checkpoint(path, source, optimizer, identity, configuration, progress,
                                 fm_generator, plan_generator)
            target = SimpleNamespace(flow_head=PrimitiveFlowGenerator(73))
            target_optimizer = torch.optim.Adam(target.flow_head.parameters(), lr=3e-4)
            state = load_plan_checkpoint(path, target, target_optimizer,
                                         expected_identity=identity,
                                         expected_configuration=configuration)
            self.assertEqual(state['progress'], progress)
            self.assertEqual(tensor_state_sha256(source.flow_head.state_dict()),
                             tensor_state_sha256(target.flow_head.state_dict()))
            with self.assertRaises(ValueError):
                load_plan_checkpoint(
                    ROOT / 'outputs/flow_phase7_10C/flow_fresh_best.pt', target)

    def test_target_cache_inventory_is_stable_during_cpu_tests(self):
        before = cache_inventory(ROOT / 'flow_targets_v2_full')
        after = cache_inventory(ROOT / 'flow_targets_v2_full')
        self.assertEqual(before, after)

    @unittest.skipUnless(torch.cuda.is_available(), 'CUDA unavailable for Phase 8 smoke')
    def test_cuda_sampler_and_planning_gradient_smoke(self):
        device = torch.device('cuda:0')
        model = YopoNetworkMoEV2(use_flow_matching=True).to(device)
        freeze_for_flow_training(model)
        condition = torch.randn(1, 73, 3, 5, device=device)
        samples = sample_flow_candidates_differentiable(model.flow_head, condition, 4, 4)
        samples.square().mean().backward()
        self.assertGreater(sum(parameter.grad.abs().sum().item()
                               for parameter in model.flow_head.parameters()
                               if parameter.grad is not None), 0)


if __name__ == '__main__':
    unittest.main()
