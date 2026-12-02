"""CPU contracts for safety-aware CostHead refinement and online planner."""

import tempfile
import unittest
import csv
from pathlib import Path

import torch
from torch import nn

from eval.safety_cost_metrics import summarize_safety_predictions
from eval.compare_closed_loop import compare
from policy.candidate_cost_training import (
    candidate_safety_score,
    freeze_for_candidate_cost_training,
    frozen_candidate_supervision,
    safety_aware_candidate_cost_objective,
)
from policy.generate_then_select import POLICY_A
from policy.models.candidate_cost_head import CandidateCostHead
from policy.flow_online_planner import FrozenFlowOnlinePlanner
from train_candidate_cost_safety import load_checkpoint, save_checkpoint
from policy.yopo_network_moe import YopoNetworkMoEV2
from tests.test_flow_phase9 import planning_batch, toy_poly_objective


ROOT = Path(__file__).resolve().parents[1]


def supervision(batch=2, candidates=4):
    true_safe = torch.rand(batch, 15, candidates)
    true_smooth = torch.rand(batch, 15, candidates) * .2
    true_goal = torch.rand(batch, 15, candidates) * .3
    return {
        'condition_tokens': torch.randn(batch, 15, 73),
        'candidates': torch.randn(batch, 15, candidates, 9).clamp(-1, 1),
        'true_total': true_safe + true_smooth + true_goal,
        'true_components': {
            'safe': true_safe, 'smooth': true_smooth, 'goal': true_goal},
        'valid_candidates': torch.ones(batch, 15, candidates, dtype=torch.bool),
        'nonfinite_count': 0,
    }


class ToyFlow(nn.Module):
    def sample(self, condition, num_samples, num_steps, noise=None):
        return noise if noise is not None else torch.zeros(
            condition.shape[0], 15, num_samples, 9, device=condition.device)


class ToyCost(nn.Module):
    def forward(self, condition, candidate):
        safe = candidate.square().sum(-1)
        components = torch.stack((safe, torch.zeros_like(safe),
                                  torch.zeros_like(safe)), -1)
        return {'cost_components': components,
                'feasible_logits': torch.full_like(safe, 20.),
                'total_pred_cost': safe + 10 * (1 - torch.sigmoid(
                    torch.full_like(safe, 20.)))}


class ToyYopo(nn.Module):
    def forward(self, condition):
        return torch.zeros(condition.shape[0], 10, 3, 5,
                           device=condition.device)


class ToyTransform:
    def pred_to_endstate_flow(self, candidate):
        return candidate


class ToyModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.marker = nn.Parameter(torch.zeros(1))
        self.flow_head = ToyFlow()
        self.candidate_cost_head = ToyCost()
        self.yopo_head = ToyYopo()
        self.state_transform = ToyTransform()

    def extract_condition(self, depth, state):
        return torch.zeros(depth.shape[0], 73, 3, 5, device=depth.device)


class Phase11Tests(unittest.TestCase):
    def test_safety_score_reconstructs_deployed_total(self):
        head = CandidateCostHead(73)
        data = supervision()
        prediction = head(data['condition_tokens'], data['candidates'])
        safety = candidate_safety_score(head, prediction)
        reconstructed = safety + prediction['cost_components'][..., 1:].sum(-1)
        self.assertTrue(torch.allclose(reconstructed, prediction['total_pred_cost']))

    def test_safety_objective_updates_component_and_feasibility_outputs(self):
        torch.manual_seed(11)
        head = CandidateCostHead(73)
        loss, details = safety_aware_candidate_cost_objective(head, supervision())
        self.assertTrue(torch.isfinite(loss))
        self.assertEqual(details['ranking']['ranking_scope'], 60)
        self.assertEqual(details['safety_ranking']['ranking_scope'], 60)
        loss.backward()
        final = head.model[-1]
        self.assertGreater(final.weight.grad[:3].abs().sum().item(), 0)
        self.assertGreater(final.weight.grad[3].abs().sum().item(), 0)

    def test_safety_metrics_measure_deployed_selection_and_safety_head(self):
        head = CandidateCostHead(73)
        head.unsafe_penalty = 0.
        true_safe = torch.full((1, 15, 2), 10.)
        true_safe[0, 0, 0] = 1.
        true_safe[0, 0, 1] = 3.
        components = torch.zeros(1, 15, 2, 3)
        components[..., 0] = 10.
        components[0, 0, 0, 0] = 1.
        components[0, 0, 1, 0] = 3.
        components[0, 0, 0, 1] = 5.
        total = components.sum(-1)
        prediction = {
            'cost_components': components,
            'feasible_logits': torch.zeros_like(total),
            'total_pred_cost': total,
        }
        metrics = summarize_safety_predictions(
            head, prediction, {'components': {'safe': true_safe}},
            torch.ones_like(total, dtype=torch.bool), torch.tensor([0]))
        self.assertEqual(metrics['global']['deployed_selection']['safety_regret']['mean'], 2.)
        self.assertEqual(metrics['global']['safety_head_selection']['safety_regret']['mean'], 0.)

    def test_checkpoint_roundtrip(self):
        head = CandidateCostHead(73)
        model = nn.Module()
        model.candidate_cost_head = head
        optimizer = torch.optim.Adam(head.parameters(), lr=3e-4)
        generator = torch.Generator().manual_seed(1111)
        identity, configuration = {'source_phase': '9-candidate-cost-learning'}, {'epochs': 3}
        progress = {'update': 1}
        with tempfile.TemporaryDirectory(dir=ROOT) as temporary:
            path = Path(temporary) / 'safety.pt'
            save_checkpoint(path, model, optimizer, identity, configuration,
                            progress, generator)
            target = nn.Module()
            target.candidate_cost_head = CandidateCostHead(73)
            load_checkpoint(path, target, expected_identity=identity,
                            expected_configuration=configuration)
            for left, right in zip(head.parameters(), target.candidate_cost_head.parameters()):
                self.assertTrue(torch.equal(left, right))

    def test_frozen_online_planner_returns_selected_body_endstate(self):
        model = ToyModel().eval()
        planner = FrozenFlowOnlinePlanner(model, POLICY_A, seed=3)
        noise = torch.zeros(2, 15, 8, 9)
        noise[:, 4, 2, 0] = .1
        result = planner.plan(torch.zeros(2, 1, 8, 8), torch.zeros(2, 9), noise)
        self.assertEqual(result['selected_endstate'].shape, (2, 9))
        self.assertEqual(result['selected_candidate'].shape, (2, 9))
        self.assertTrue(result['uses_flow'].all())
        self.assertFalse(result['uses_aero_fallback'].any())

    @unittest.skipUnless(torch.cuda.is_available(), 'CUDA unavailable for Phase 11 smoke')
    def test_cuda_safety_objective_updates_only_cost_head(self):
        device = torch.device('cuda:0')
        model = YopoNetworkMoEV2(use_flow_matching=True).to(device)
        freeze_for_candidate_cost_training(model)
        supervision_data = frozen_candidate_supervision(
            model, toy_poly_objective(device), planning_batch(1, device), 4, 4)
        loss, _ = safety_aware_candidate_cost_objective(
            model.candidate_cost_head, supervision_data)
        loss.backward()
        self.assertGreater(sum(
            parameter.grad.abs().sum().item()
            for parameter in model.candidate_cost_head.parameters()
            if parameter.grad is not None), 0)
        self.assertTrue(all(parameter.grad is None
                            for parameter in model.flow_head.parameters()))

    def test_closed_loop_comparison_is_paired_and_directional(self):
        fields = ['scene', 'map_index', 'trial_id', 'success',
                  'reached_goal', 'collision_detected', 'oi_m']
        baseline = [
            {'scene': 'cave', 'map_index': 0, 'trial_id': 0, 'success': 0,
             'reached_goal': 0, 'collision_detected': 1, 'oi_m': .2},
            {'scene': 'cave', 'map_index': 0, 'trial_id': 1, 'success': 1,
             'reached_goal': 1, 'collision_detected': 0, 'oi_m': .8},
        ]
        flow = [
            {'scene': 'cave', 'map_index': 0, 'trial_id': 0, 'success': 1,
             'reached_goal': 1, 'collision_detected': 0, 'oi_m': .7},
            {'scene': 'cave', 'map_index': 0, 'trial_id': 1, 'success': 1,
             'reached_goal': 1, 'collision_detected': 0, 'oi_m': .9},
        ]
        with tempfile.TemporaryDirectory(dir=ROOT) as temporary:
            paths = [Path(temporary) / name for name in ('baseline.csv', 'flow.csv')]
            for path, rows in zip(paths, (baseline, flow)):
                with path.open('w', newline='') as stream:
                    writer = csv.DictWriter(stream, fieldnames=fields)
                    writer.writeheader()
                    writer.writerows(rows)
            result = compare(*paths, bootstrap_samples=100, seed=1)
        self.assertEqual(result['paired_trials'], 2)
        self.assertEqual(result['metrics']['success']['delta_flow_minus_baseline'], .5)
        self.assertEqual(result['metrics']['collision_detected']['delta_flow_minus_baseline'], -.5)
        self.assertTrue(result['strict_safety_gate']['pass'])


if __name__ == '__main__':
    unittest.main()
