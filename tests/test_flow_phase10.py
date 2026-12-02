"""CPU contracts and optional CUDA timing smoke for Phase 10 integration."""

import inspect
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import torch
from torch import nn

from eval.flow_integration_metrics import summarize_integration_policies
from eval.online_latency import benchmark_online_pipeline
from policy.flow_checkpoint import load_aero_checkpoint
from policy.generate_then_select import (POLICY_A, POLICY_B, POLICY_C,
                                         freeze_for_generate_then_select,
                                         generate_then_select, raw_oor_mask,
                                         select_candidate_policies)
from run_phase10_integration import (load_phase9_best, require_phase10_cuda,
                                     run, write_formal_report)
from train_candidate_cost import load_phase8_best
from policy.flow_v2_dataset import file_sha256


ROOT = Path(__file__).resolve().parents[1]


class ToyFlow(nn.Module):
    def __init__(self):
        super().__init__()
        self.offset = nn.Parameter(torch.zeros(1))

    def sample(self, condition, num_samples, num_steps, noise=None):
        if noise is None:
            noise = torch.zeros(condition.shape[0], 15, num_samples, 9,
                                device=condition.device)
        return noise + self.offset


class ToyCostHead(nn.Module):
    def __init__(self):
        super().__init__()
        self.scale = nn.Parameter(torch.ones(1))

    def forward(self, condition, candidate):
        total = candidate.square().sum(-1) * self.scale
        return {
            'cost_components': total[..., None].expand(-1, -1, -1, 3) / 3,
            'feasible_logits': torch.zeros_like(total),
            'total_pred_cost': total,
        }


class ToyYopoHead(nn.Module):
    def __init__(self):
        super().__init__()
        self.bias = nn.Parameter(torch.zeros(10, 3, 5))

    def forward(self, condition):
        return self.bias[None].expand(condition.shape[0], -1, -1, -1)


class ToyStateTransform:
    def pred_to_endstate_flow(self, candidate):
        return candidate


class ToyOnlineModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.representation = nn.Parameter(torch.zeros(1))
        self.flow_head = ToyFlow()
        self.candidate_cost_head = ToyCostHead()
        self.yopo_head = ToyYopoHead()
        self.state_transform = ToyStateTransform()

    def extract_condition(self, depth, state):
        base = depth.mean(dim=(1, 2, 3)) + state.mean(-1) + self.representation
        return base[:, None, None, None].expand(-1, 73, 3, 5)


def policy_inputs(batch=1, candidates=2):
    predicted = torch.full((batch, 15, candidates), 10.)
    raw = torch.zeros(batch, 15, candidates, 9)
    aero_scores = torch.arange(15.).flip(0)[None].expand(batch, -1).float()
    return predicted, raw, aero_scores


def metric_inputs():
    predicted, raw, aero_scores = policy_inputs(batch=2)
    predicted[:, 0, 0] = -10
    raw[:, 0, 0, 3] = 1.2
    predicted[:, 0, 1] = 0
    decisions = select_candidate_policies(predicted, raw, aero_scores)
    total = torch.full((2, 15, 2), 20.)
    total[:, 0, 0] = torch.tensor([4., 6.])
    total[:, 0, 1] = torch.tensor([2., 3.])
    components = {
        'safe': total * .6,
        'smooth': total * .25,
        'goal': total * .15,
    }
    aero_total = torch.full((2, 15, 1), 12.)
    aero_total[:, 14, 0] = torch.tensor([5., 4.])
    aero_components = {
        'safe': aero_total * .6,
        'smooth': aero_total * .25,
        'goal': aero_total * .15,
    }
    return {
        'decisions': decisions,
        'true_costs': {'total': total, 'components': components},
        'aero_costs': {'total': aero_total, 'components': aero_components},
        'aero_scores': aero_scores,
        'valid': torch.ones_like(total, dtype=torch.bool),
        'environment': torch.tensor([0, 1]),
        'raw': raw,
    }


class Phase10Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def test_formal_phase8_and_phase9_best_checkpoints_load(self):
        model = load_aero_checkpoint(
            ROOT / 'saved/YopoDROMoE_27/epoch150.pth', torch.device('cpu'), True)
        flow, _, flow_sha = load_phase8_best(
            ROOT / 'outputs/flow_phase8_plan/flow_plan_best.pt',
            ROOT / 'outputs/flow_phase8_plan/run_summary.json', model)
        cost, _, _, best = load_phase9_best(
            ROOT / 'outputs/flow_phase9_cost/cost_head_best.pt',
            ROOT / 'outputs/flow_phase9_cost/run_summary.json',
            ROOT / 'outputs/flow_phase9_cost/training_log.json', model,
            flow_sha, file_sha256(ROOT / 'outputs/flow_phase8_plan/flow_plan_best.pt'))
        self.assertEqual(flow['progress']['update'], 15000)
        self.assertEqual(cost['progress']['update'], 27000)
        self.assertEqual(best['update'], 27000)

    def test_all_networks_are_frozen(self):
        model = ToyOnlineModel()
        report = freeze_for_generate_then_select(model)
        self.assertEqual(report['trainable_parameter_count'], 0)
        self.assertTrue(report['all_parameters_frozen'])
        self.assertFalse(model.training)
        self.assertTrue(all(not parameter.requires_grad for parameter in model.parameters()))

    def test_inference_is_no_grad_and_has_15_by_8_shapes(self):
        model = ToyOnlineModel()
        freeze_for_generate_then_select(model)
        depth = torch.randn(2, 1, 8, 8, requires_grad=True)
        state = torch.randn(2, 9, requires_grad=True)
        noise = torch.randn(2, 15, 8, 9)
        result = generate_then_select(model, depth, state, noise)
        self.assertEqual(result['raw_candidates'].shape, (2, 15, 8, 9))
        self.assertEqual(result['prediction']['total_pred_cost'].shape, (2, 15, 8))
        self.assertEqual(result['selected_candidates'][POLICY_C].shape, (2, 9))
        self.assertEqual(result['selected_endstates'][POLICY_C].shape, (2, 9))
        self.assertFalse(result['prediction']['total_pred_cost'].requires_grad)

    def test_raw_oor_detection_is_pre_clamp_and_per_dimension(self):
        raw = torch.zeros(1, 15, 2, 9)
        raw[0, 2, 1, 3] = 1.001
        raw[0, 4, 0, 2] = -1.001
        mask = raw_oor_mask(raw)
        self.assertTrue(mask[0, 2, 1, 3])
        self.assertTrue(mask[0, 4, 0, 2])
        self.assertEqual(mask.sum(), 2)
        self.assertFalse(raw.clamp(-1, 1).abs().gt(1).any())

    def test_policy_a_uses_global_predicted_argmin(self):
        predicted, raw, aero = policy_inputs()
        predicted[0, 7, 1] = -5
        decision = select_candidate_policies(predicted, raw, aero)[POLICY_A]
        self.assertEqual(decision['flow_index'].item(), 7 * 2 + 1)
        self.assertTrue(decision['selection_available'].item())

    def test_policy_b_excludes_oor_and_selects_zero_oor(self):
        predicted, raw, aero = policy_inputs()
        predicted[0, 0, 0] = -10
        raw[0, 0, 0, 3] = 1.1
        predicted[0, 2, 1] = -2
        decision = select_candidate_policies(predicted, raw, aero)[POLICY_B]
        self.assertEqual(decision['flow_index'].item(), 2 * 2 + 1)
        selected = raw.flatten(1, 2)[0, decision['flow_index']]
        self.assertFalse((selected.abs() > 1).any())

    def test_policy_c_fallback_requires_no_in_range_candidate(self):
        predicted, raw, aero = policy_inputs()
        raw.fill_(1.1)
        policies = select_candidate_policies(predicted, raw, aero)
        self.assertFalse(policies[POLICY_B]['selection_available'].item())
        self.assertTrue(policies[POLICY_C]['uses_aero_fallback'].item())
        self.assertTrue(policies[POLICY_C]['selection_available'].item())
        self.assertEqual(policies[POLICY_C]['aero_index'].item(), 14)

    def test_selection_code_has_no_privileged_cost_dependency(self):
        source = inspect.getsource(generate_then_select) + inspect.getsource(
            select_candidate_policies)
        for forbidden in ('YOPOLoss', 'SafetyLoss', 'canonical_true_planning_cost',
                          'ESDF', 'map_id', 'true_cost'):
            self.assertNotIn(forbidden, source)

    def test_metrics_use_selected_true_cost_and_compute_regret_gain_safety(self):
        values = metric_inputs()
        result = summarize_integration_policies(
            values['decisions'], values['true_costs'], values['aero_costs'],
            values['aero_scores'], values['valid'], values['environment'],
            values['raw'])
        a = result['global'][POLICY_A]
        b = result['global'][POLICY_B]
        self.assertEqual(a['selection']['J_selected_true']['mean'], 5.)
        self.assertEqual(b['selection']['J_selected_true']['mean'], 2.5)
        self.assertEqual(b['selection']['selection_regret']['mean'], 0.)
        self.assertEqual(b['selection']['gain_vs_AERO']['mean'], 2.)
        self.assertEqual(b['components']['safe']['selected_minus_oracle']['mean'], 0.)
        self.assertGreater(a['components']['safe']['selected_minus_oracle']['mean'], 0.)

    def test_metrics_group_environments_and_enforce_filtered_oor_zero(self):
        values = metric_inputs()
        result = summarize_integration_policies(
            values['decisions'], values['true_costs'], values['aero_costs'],
            values['aero_scores'], values['valid'], values['environment'],
            values['raw'])
        self.assertEqual(set(result['by_environment']), {'0', '1'})
        self.assertGreater(result['global'][POLICY_A]['boundary'][
            'selected_raw_candidate_any_out_of_range_ratio'], 0)
        self.assertEqual(result['global'][POLICY_B]['boundary'][
            'selected_raw_candidate_any_out_of_range_ratio'], 0)
        self.assertEqual(result['global'][POLICY_C]['boundary'][
            'selected_raw_candidate_any_out_of_range_ratio'], 0)
        self.assertEqual(result['global'][POLICY_A]['boundary'][
            'candidate_rejection_ratio'], 0)
        self.assertGreater(result['global'][POLICY_B]['boundary'][
            'candidate_rejection_ratio'], 0)

    def test_runner_declares_no_optimizer_and_required_outputs(self):
        source = inspect.getsource(run)
        self.assertNotIn('torch.optim', source)
        for filename in ('integration_metrics.json', 'policy_comparison.json',
                         'environment_metrics.json', 'latency_metrics.json',
                         'run_summary.json'):
            self.assertIn(filename, source)

    def test_formal_report_renders_all_required_sections(self):
        values = metric_inputs()
        result = summarize_integration_policies(
            values['decisions'], values['true_costs'], values['aero_costs'],
            values['aero_scores'], values['valid'], values['environment'],
            values['raw'])
        latency = {
            'stages': {
                name: {'mean_ms': 1., 'p50_ms': 1., 'p95_ms': 2.}
                for name in ('aero_representation', 'flow_sampling_15x8',
                             'candidate_cost_scoring', 'global_policy_c_selection',
                             'total_generate_then_select')
            }
        }
        summary = {
            'identity': {'flow_checkpoint': 'flow.pt', 'cost_checkpoint': 'cost.pt'},
            'parameter_audit': {'total_parameter_count': 10},
            'audit': {'model_state_unchanged': True, 'target_v2_read_only': True,
                      'nan_inf_count': 0, 'phase9_policy_a_reproduced': True},
        }
        with tempfile.TemporaryDirectory(dir=ROOT) as temporary:
            path = Path(temporary) / 'Flow_Phase10.md'
            write_formal_report(path, summary, {'val': result}, latency)
            report = path.read_text()
        for heading in ('Policy Comparison', 'Safety Gate', 'OOR and Fallback',
                        'Environment-Wise', 'Online Latency', 'Required Questions'):
            self.assertIn(heading, report)
        self.assertIn('Safety-aware CandidateCostHead', report)

    def test_cuda_unavailable_guard_does_not_create_fake_output(self):
        if torch.cuda.is_available():
            self.skipTest('CUDA is available; guard behavior is CUDA-unavailable only')
        with tempfile.TemporaryDirectory(dir=ROOT) as temporary:
            output = Path(temporary) / 'phase10'
            with self.assertRaises(RuntimeError):
                require_phase10_cuda()
            self.assertFalse(output.exists())

    @unittest.skipUnless(torch.cuda.is_available(), 'CUDA unavailable for Phase 10 latency smoke')
    def test_cuda_latency_path_excludes_esdf(self):
        model = ToyOnlineModel().cuda()
        freeze_for_generate_then_select(model)
        depth = torch.randn(1, 1, 8, 8, device='cuda')
        state = torch.randn(1, 9, device='cuda')
        noise = torch.randn(1, 15, 8, 9, device='cuda')
        result = benchmark_online_pipeline(model, depth, state, noise, 1, 2)
        self.assertFalse(result['esdf_true_cost_included'])
        self.assertIn('total_generate_then_select', result['stages'])
        source = inspect.getsource(benchmark_online_pipeline)
        self.assertNotIn('canonical_true_planning_cost', source)
        self.assertNotIn('YOPOLoss', source)


if __name__ == '__main__':
    unittest.main()
