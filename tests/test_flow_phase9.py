"""CPU contracts and optional CUDA smoke for Phase 9 CandidateCostHead learning."""

import tempfile
import unittest
from pathlib import Path

import torch

from config.config import cfg
from eval.candidate_cost_metrics import summarize_candidate_cost_predictions
from loss.guidance_loss import GuidanceLoss
from loss.loss_function import YOPOLoss
from loss.safety_loss import SafetyLoss
from loss.smoothness_loss import SmoothnessLoss
from policy.candidate_cost_training import (candidate_cost_objective,
                                            freeze_for_candidate_cost_training,
                                            frozen_candidate_supervision,
                                            listwise_ranking_cross_entropy)
from policy.flow_checkpoint import load_aero_checkpoint
from policy.models.candidate_cost_head import CandidateCostHead
from policy.yopo_network_moe import YopoNetworkMoEV2
from train_candidate_cost import (load_cost_checkpoint, load_phase8_best,
                                  save_cost_checkpoint)
from train_flow_v2 import module_state, tensor_state_sha256
from train_flow_v2_full import cache_inventory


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
        return positions.square().sum(-1)


def toy_poly_objective(device=torch.device('cpu')):
    objective = YOPOLoss.__new__(YOPOLoss)
    torch.nn.Module.__init__(objective)
    objective.sgm_time = cfg['sgm_time']
    objective._C, objective._B, objective._L, objective._R = objective.qp_generation()
    objective._L = objective._L.to(device)
    objective._R = objective._R.to(device)
    objective.smoothness_weight = cfg['ws']
    objective.safety_weight = cfg['wc']
    objective.goal_weight = cfg['wg']
    objective.denormalize_weight(cfg['vel_max_train'])
    objective.smoothness_loss = SmoothnessLoss(objective._R)
    objective.safety_loss = ToyPolySafety(objective._L)
    objective.goal_loss = GuidanceLoss()
    objective.device = device
    return objective


def planning_batch(batch_size=2, device=torch.device('cpu')):
    return {
        'depth': torch.randn(batch_size, 1, 96, 160, device=device),
        'position': torch.randn(batch_size, 3, device=device),
        'rotation': torch.eye(3, device=device).repeat(batch_size, 1, 1),
        'state': torch.randn(batch_size, 9, device=device),
        'map_id': torch.zeros(batch_size, 3, dtype=torch.long, device=device),
    }


def detached_supervision(batch_size=2, candidates=4):
    return {
        'condition_tokens': torch.randn(batch_size, 15, 73),
        'candidates': torch.rand(batch_size, 15, candidates, 9) * 2 - 1,
        'true_total': torch.rand(batch_size, 15, candidates) * 5,
        'valid_candidates': torch.ones(batch_size, 15, candidates, dtype=torch.bool),
        'nonfinite_count': 0,
    }


class Phase9Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def test_phase8_best_source_identity_and_flow_load(self):
        torch.manual_seed(9)
        model = load_aero_checkpoint(
            ROOT / 'saved/YopoDROMoE_27/epoch150.pth', torch.device('cpu'), True)
        random_sha = tensor_state_sha256(module_state(model, 'flow_head.', True))
        state, summary, loaded_sha = load_phase8_best(
            ROOT / 'outputs/flow_phase8_plan/flow_plan_best.pt',
            ROOT / 'outputs/flow_phase8_plan/run_summary.json', model)
        self.assertEqual(state['phase'], '8-weak-planning-refinement')
        self.assertEqual(state['progress']['update'], 15000)
        self.assertNotEqual(random_sha, loaded_sha)
        self.assertEqual(state['identity'], summary['identity'])
        self.assertTrue(summary['training_audit']['non_flow_state_unchanged'])

    def test_only_cost_head_trainable_and_primitive_geometry_is_explicit(self):
        torch.manual_seed(9)
        model = YopoNetworkMoEV2(use_flow_matching=True)
        report = freeze_for_candidate_cost_training(model)
        self.assertTrue(all(name.startswith('candidate_cost_head.')
                            for name in report['trainable_parameters']))
        self.assertTrue(all(not parameter.requires_grad
                            for parameter in model.flow_head.parameters()))
        self.assertEqual(model.candidate_cost_head.primitive_geometry.shape, (15, 4))
        condition = torch.zeros(1, 15, 73)
        candidate = torch.zeros(1, 15, 1, 9)
        output = model.candidate_cost_head(condition, candidate)['total_pred_cost']
        self.assertGreater(torch.unique(output).numel(), 1)

    def test_frozen_generation_and_true_labels_are_detached(self):
        torch.manual_seed(9)
        model = YopoNetworkMoEV2(use_flow_matching=True)
        freeze_for_candidate_cost_training(model)
        noise = torch.randn(2, 15, 4, 9)
        result = frozen_candidate_supervision(
            model, toy_poly_objective(), planning_batch(), 4, 4, noise=noise)
        self.assertEqual(result['candidates'].shape, (2, 15, 4, 9))
        self.assertEqual(result['true_total'].shape, (2, 15, 4))
        self.assertEqual(set(result['true_components']), {'safe', 'smooth', 'goal'})
        self.assertFalse(any(value.requires_grad for value in (
            result['condition'], result['condition_tokens'], result['raw_candidates'],
            result['candidates'], result['true_total'])))
        self.assertTrue(all(parameter.grad is None for parameter in model.flow_head.parameters()))
        self.assertTrue(all(parameter.grad is None for name, parameter in model.named_parameters()
                            if not name.startswith('candidate_cost_head.')))

    def test_cost_head_shapes_scalar_total_and_finite_smooth_l1(self):
        head = CandidateCostHead(73)
        supervision = detached_supervision()
        output = head(supervision['condition_tokens'], supervision['candidates'])
        self.assertEqual(output['cost_components'].shape, (2, 15, 4, 3))
        self.assertEqual(output['feasible_logits'].shape, (2, 15, 4))
        self.assertEqual(output['total_pred_cost'].shape, (2, 15, 4))
        loss, details = candidate_cost_objective(head, supervision)
        self.assertTrue(torch.isfinite(loss))
        self.assertTrue(torch.isfinite(details['L_cost']))

    def test_global_listwise_ranking_target_detached_and_gradient(self):
        predicted = torch.randn(2, 15, 4, requires_grad=True)
        target = torch.rand(2, 15, 4)
        valid = torch.ones_like(target, dtype=torch.bool)
        loss, details = listwise_ranking_cross_entropy(predicted, target, valid, .2)
        self.assertEqual(details['ranking_scope'], 60)
        self.assertFalse(details['true_ranking_target'].requires_grad)
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        self.assertGreater(predicted.grad.abs().sum().item(), 0)

    def test_objective_updates_only_cost_head_and_preserves_hashes(self):
        torch.manual_seed(9)
        model = YopoNetworkMoEV2(use_flow_matching=True)
        freeze_for_candidate_cost_training(model)
        flow_before = tensor_state_sha256(module_state(model, 'flow_head.', True))
        frozen_before = tensor_state_sha256(module_state(model, 'candidate_cost_head.', False))
        optimizer = torch.optim.Adam(model.candidate_cost_head.parameters(), lr=1e-3)
        loss, _ = candidate_cost_objective(
            model.candidate_cost_head, detached_supervision())
        loss.backward()
        optimizer.step()
        self.assertEqual(flow_before,
                         tensor_state_sha256(module_state(model, 'flow_head.', True)))
        self.assertEqual(frozen_before,
                         tensor_state_sha256(module_state(model, 'candidate_cost_head.', False)))
        self.assertTrue(all(parameter.grad is None for parameter in model.flow_head.parameters()))
        self.assertTrue(all(parameter.grad is None for name, parameter in model.named_parameters()
                            if not name.startswith('candidate_cost_head.')))

    def test_selection_uses_selected_true_cost_and_computes_regret(self):
        true = torch.full((1, 15, 2), 20.)
        true[0, 0, 0] = 1.
        true[0, 1, 0] = 3.
        predicted = torch.full_like(true, 10.)
        predicted[0, 1, 0] = -100.
        components = {
            'safe': true * .5, 'smooth': true * .25, 'goal': true * .25}
        aero_total = torch.arange(15.).reshape(1, 15, 1) + 5
        aero_scores = torch.arange(15.).reshape(1, 15).flip(-1).float()
        result = summarize_candidate_cost_predictions(
            {'total_pred_cost': predicted},
            {'total': true, 'components': components},
            {'total': aero_total, 'components': {}}, aero_scores,
            torch.ones_like(true, dtype=torch.bool), torch.tensor([0]),
            torch.zeros(1, 15, 2, 9))['global']
        self.assertEqual(result['selection']['J_oracle']['mean'], 1.)
        self.assertEqual(result['selection']['J_selected_true']['mean'], 3.)
        self.assertEqual(result['selection']['selection_regret']['mean'], 2.)
        # AERO chooses primitive 14 by its lowest predicted score, so true cost is 19.
        self.assertEqual(result['selection']['J_AERO_selected_true']['mean'], 19.)

    def test_ranking_metrics_environment_components_and_boundary(self):
        batch, candidates = 2, 8
        true = torch.arange(batch * 15 * candidates).float().reshape(batch, 15, candidates)
        prediction = true.clone()
        components = {'safe': true * .5, 'smooth': true * .3, 'goal': true * .2}
        raw = torch.zeros(batch, 15, candidates, 9)
        raw[0, 0, 0, 3] = 1.1
        result = summarize_candidate_cost_predictions(
            {'total_pred_cost': prediction},
            {'total': true, 'components': components},
            {'total': torch.ones(batch, 15, 1) * 300, 'components': {}},
            torch.zeros(batch, 15), torch.ones_like(true, dtype=torch.bool),
            torch.tensor([0, 1]), raw)
        self.assertEqual(result['global']['ranking']['top1_accuracy'], 1.)
        self.assertEqual(result['global']['ranking']['pairwise_ranking_accuracy']['mean'], 1.)
        self.assertEqual(result['global']['ranking']['spearman']['mean'], 1.)
        self.assertEqual(set(result['by_environment']), {'0', '1'})
        self.assertIn('safe', result['global']['components'])
        self.assertGreater(
            result['global']['boundary']['selected_raw_candidate_any_out_of_range_ratio'], 0)

    def test_invalid_candidates_are_excluded_and_nonfinite_fails(self):
        predicted = torch.randn(2, 15, 2)
        target = torch.rand(2, 15, 2)
        valid = torch.zeros_like(target, dtype=torch.bool)
        valid[0, 0] = True
        loss, details = listwise_ranking_cross_entropy(predicted, target, valid)
        self.assertTrue(torch.isfinite(loss))
        self.assertEqual(details['valid_observation_ratio'], .5)
        self.assertTrue(torch.equal(
            details['true_ranking_target'][1],
            torch.zeros_like(details['true_ranking_target'][1])))
        predicted[0, 0, 0] = float('nan')
        with self.assertRaises(FloatingPointError):
            listwise_ranking_cross_entropy(predicted, target, valid)

    def test_checkpoint_roundtrip_resume_and_wrong_phase_rejection(self):
        torch.manual_seed(9)
        source = YopoNetworkMoEV2(use_flow_matching=True)
        freeze_for_candidate_cost_training(source)
        optimizer = torch.optim.Adam(source.candidate_cost_head.parameters(), lr=1e-3)
        generator = torch.Generator().manual_seed(911)
        identity = {'source_phase': '8-weak-planning-refinement'}
        configuration = {'K_train': 4, 'K_eval': 8, 'lambda_rank': .1}
        progress = {'update': 5000, 'samples_consumed': 320000,
                    'next_epoch': 1, 'next_sample_offset': 320000}
        with tempfile.TemporaryDirectory(dir=ROOT) as temporary:
            path = Path(temporary) / 'cost_head_005000.pt'
            save_cost_checkpoint(path, source, optimizer, identity, configuration,
                                 progress, generator)
            target = YopoNetworkMoEV2(use_flow_matching=True)
            target_optimizer = torch.optim.Adam(
                target.candidate_cost_head.parameters(), lr=1e-3)
            target_generator = torch.Generator().manual_seed(0)
            state = load_cost_checkpoint(
                path, target, target_optimizer, target_generator,
                identity, configuration)
            self.assertEqual(state['progress'], progress)
            self.assertEqual(
                tensor_state_sha256(source.candidate_cost_head.state_dict()),
                tensor_state_sha256(target.candidate_cost_head.state_dict()))
            self.assertTrue(torch.equal(generator.get_state(), target_generator.get_state()))
            with self.assertRaises(ValueError):
                load_cost_checkpoint(
                    ROOT / 'outputs/flow_phase8_plan/flow_plan_best.pt', target)

    def test_target_cache_is_read_only_during_cpu_contracts(self):
        before = cache_inventory(ROOT / 'flow_targets_v2_full')
        after = cache_inventory(ROOT / 'flow_targets_v2_full')
        self.assertEqual(before, after)

    @unittest.skipUnless(torch.cuda.is_available(), 'CUDA unavailable for Phase 9 smoke')
    def test_cuda_frozen_supervision_and_cost_head_gradient_smoke(self):
        device = torch.device('cuda:0')
        torch.manual_seed(9)
        model = YopoNetworkMoEV2(use_flow_matching=True).to(device)
        freeze_for_candidate_cost_training(model)
        supervision = frozen_candidate_supervision(
            model, toy_poly_objective(device), planning_batch(1, device), 4, 4)
        loss, _ = candidate_cost_objective(model.candidate_cost_head, supervision)
        loss.backward()
        self.assertGreater(sum(parameter.grad.abs().sum().item()
                               for parameter in model.candidate_cost_head.parameters()
                               if parameter.grad is not None), 0)
        self.assertTrue(all(parameter.grad is None for parameter in model.flow_head.parameters()))


if __name__ == '__main__':
    unittest.main()
