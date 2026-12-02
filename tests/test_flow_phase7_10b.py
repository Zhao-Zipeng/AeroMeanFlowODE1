"""Focused contracts for Phase 7.10B fresh Flow V2 training."""

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import torch

from eval.flow_distribution_metrics import (nearest_set_distances,
                                            per_group_weighted_diversity)
from policy.flow_trainer import freeze_for_flow_training, sample_flow_targets
from policy.models.flow_head import PrimitiveFlowGenerator
from policy.yopo_network_moe import YopoNetworkMoEV2
from train_flow_v2 import (fixed_noise, load_fresh_checkpoint, save_checkpoint,
                           tensor_state_sha256)


ROOT = Path(__file__).resolve().parents[1]


class FreshFlowV2Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def test_weighted_dtf_and_weighted_diversity_are_analytic(self):
        flow = torch.tensor([[[[0.]]]])
        target = torch.tensor([[[[0.], [2.]]]])
        mask = torch.ones(1, 1, 2, dtype=torch.bool)
        weights = torch.tensor([[[.75, .25]]])
        result = nearest_set_distances(flow, target, mask, weights)
        self.assertEqual(result['D_FT'], 0.)
        self.assertEqual(result['D_TF'], 1.)
        self.assertEqual(result['D_TF_weighted'], .5)
        self.assertEqual(result['D_sym_weighted'], .25)
        diversity, eligible = per_group_weighted_diversity(target, mask, weights)
        # Ordered pairs: 0.75*0.25*2 + 0.25*0.75*2.
        self.assertEqual(diversity.item(), .75)
        self.assertTrue(eligible.item())
        with self.assertRaises(ValueError):
            nearest_set_distances(flow, target, mask, torch.tensor([[[.75, .35]]]))

    def test_variable_r_sampling_never_selects_padding_and_handles_fallback(self):
        params = torch.zeros(1, 15, 8, 9)
        params[:, :, :, 0] = torch.arange(8)
        mask = torch.zeros(1, 15, 8, dtype=torch.bool)
        weights = torch.zeros(1, 15, 8)
        mask[:, :14, :3] = True
        weights[:, :14, :3] = torch.tensor([.1, .2, .7])
        mask[:, 14, 0] = True
        weights[:, 14, 0] = 1
        primitive_valid = mask.any(-1)
        for seed in range(20):
            sampled = sample_flow_targets(
                params, weights, mask, primitive_valid,
                torch.Generator().manual_seed(seed))
            self.assertTrue((sampled[:, :14, 0, 0] <= 2).all())
            self.assertEqual(sampled[0, 14, 0, 0], 0)
        broken = weights.clone()
        broken[0, 0, 7] = .1
        with self.assertRaises(ValueError):
            sample_flow_targets(params, broken, mask, primitive_valid)

    def test_fresh_initialization_changes_with_seed_and_only_flow_is_trainable(self):
        torch.manual_seed(1)
        first = PrimitiveFlowGenerator(73)
        torch.manual_seed(2)
        second = PrimitiveFlowGenerator(73)
        self.assertNotEqual(tensor_state_sha256(first.state_dict()),
                            tensor_state_sha256(second.state_dict()))
        model = YopoNetworkMoEV2(use_flow_matching=True)
        report = freeze_for_flow_training(model)
        self.assertTrue(report['trainable_parameters'])
        self.assertTrue(all(name.startswith('flow_head.')
                            for name in report['trainable_parameters']))
        self.assertTrue(all(parameter.grad is None for name, parameter in model.named_parameters()
                            if not name.startswith('flow_head.')))

    def test_fixed_noise_is_id_stable(self):
        first = fixed_noise(['a', 'b'], 712, samples=8)
        repeated = fixed_noise(['a', 'b'], 712, samples=8)
        reversed_order = fixed_noise(['b', 'a'], 712, samples=8)
        torch.testing.assert_close(first, repeated, rtol=0, atol=0)
        torch.testing.assert_close(first[0], reversed_order[1], rtol=0, atol=0)
        self.assertFalse(torch.equal(first, fixed_noise(['a', 'b'], 713, samples=8)))

    def test_fresh_checkpoint_round_trip_and_v1_rejection(self):
        torch.manual_seed(3)
        source = SimpleNamespace(flow_head=PrimitiveFlowGenerator(73))
        optimizer = torch.optim.Adam(source.flow_head.parameters(), lr=1e-3)
        identity = {'source_flow_checkpoint': None, 'loaded_v1_flow_checkpoint': False}
        with tempfile.TemporaryDirectory(dir=ROOT) as temporary:
            path = Path(temporary) / 'fresh.pt'
            save_checkpoint(path, source, optimizer, 7, identity, {'objective': 'L_FM'})
            torch.manual_seed(4)
            target = SimpleNamespace(flow_head=PrimitiveFlowGenerator(73))
            state = load_fresh_checkpoint(path, target, expected_identity=identity)
            self.assertEqual(state['update'], 7)
            self.assertEqual(tensor_state_sha256(source.flow_head.state_dict()),
                             tensor_state_sha256(target.flow_head.state_dict()))
            legacy = Path(temporary) / 'v1.pt'
            torch.save({'flow_head': source.flow_head.state_dict()}, legacy)
            with self.assertRaises(ValueError):
                load_fresh_checkpoint(legacy, target)


if __name__ == '__main__':
    unittest.main()
