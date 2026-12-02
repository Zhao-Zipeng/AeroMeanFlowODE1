"""Run with: python -m unittest discover -s tests -v"""

import subprocess
import unittest

import numpy as np
import torch

from config.config import cfg
from policy.models.flow_head import PrimitiveFlowGenerator
from policy.models.candidate_cost_head import CandidateCostHead
from policy.state_transform import StateTransform
from policy.yopo_network_moe import YopoNetworkMoEV2


class FlowPhaseTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        torch.manual_seed(7)
        cls.transform = StateTransform()

    def test_heads_shapes_and_sampling(self):
        head = PrimitiveFlowGenerator(73)
        cost = CandidateCostHead(73)
        condition = torch.randn(2, 73, 3, 5)
        for k in (1, 4, 8):
            noise = torch.randn(2, 15, k, 9)
            velocity = head(noise, torch.rand(2, 1, 1, 1), condition)
            self.assertEqual(velocity.shape, noise.shape)
            samples = head.sample(condition, k, 4, noise)
            torch.testing.assert_close(samples, head.sample(condition, k, 4, noise), rtol=0, atol=0)
            costs = cost(condition.flatten(2).transpose(1, 2), samples.clamp(-1, 1))
            self.assertEqual(costs['cost_components'].shape, (2, 15, k, 3))
            self.assertEqual(costs['feasible_logits'].shape, (2, 15, k))
            self.assertTrue(all(torch.isfinite(x).all() for x in costs.values()))
        for p in head.vector_field.parameters():
            torch.nn.init.zeros_(p)
        noise = torch.full((2, 15, 1, 9), 2.0)
        torch.testing.assert_close(head.sample(condition, 1, 4, noise), noise)
        with self.assertRaises(ValueError):
            head.sample(condition, 1, 0)
        with self.assertRaises(ValueError):
            head.sample(condition, 2, 4, noise)
        with self.assertRaises(FloatingPointError):
            head.sample(condition, 1, 4, noise * float('nan'))

    def test_transform_matches_baseline_and_lattice_ids(self):
        for k in (1, 4, 8):
            params = torch.randn(2, 15, k, 9)
            actual = self.transform.pred_to_endstate_flow(params)
            for j in range(k):
                grid = params[:, :, j].clamp(-1, 1).transpose(1, 2).reshape(2, 9, 3, 5)
                expected = self.transform.pred_to_endstate(grid).flatten(2).transpose(1, 2)
                torch.testing.assert_close(actual[:, :, j], expected, rtol=0, atol=0)
            # Independent NumPy implementation verifies every grid-to-lattice ID.
            flat = params.clamp(-1, 1).reshape(-1, 9).numpy()
            ids = torch.arange(14, -1, -1).repeat_interleave(k).repeat(2)
            expected = self.transform.pred_to_endstate_cpu(flat, ids)
            np.testing.assert_allclose(actual.reshape(-1, 9).numpy(), expected, rtol=1e-5, atol=2e-6)
        zeros = torch.zeros(1, 15, 1, 9)
        physical = self.transform.pred_to_endstate_flow(zeros)
        torch.testing.assert_close(physical[0, :, 0, :3],
                                   self.transform.lattice_primitive.getStateLattice().cpu().flip(0))
        with self.assertRaises(ValueError):
            self.transform.pred_to_endstate_flow(torch.zeros(1, 14, 1, 9))

    def test_network_shapes_and_gradients(self):
        model = YopoNetworkMoEV2(use_flow_matching=True)
        depth, obs = torch.randn(2, 1, 96, 160), torch.randn(2, 9)
        original_obs = obs.clone()
        for training, k in ((True, 4), (False, 8)):
            model.train(training)
            with torch.no_grad():
                output = model(depth, obs)
            shapes = {key: tuple(value.shape) for key, value in output.items()}
            print(f'Flow training={training}: {shapes}')
            self.assertEqual(output['condition'].shape, (2, 73, 3, 5))
            self.assertEqual(output['endstates'].shape, (2, 15, k, 9))
            self.assertEqual(output['flow_params'].shape, (2, 15, k, 9))
            self.assertTrue(all(torch.isfinite(x).all() for x in output.values()))
        torch.testing.assert_close(obs, original_obs)
        noise = torch.randn(2, 15, 1, 9) * 0.2
        output = model.forward_flow(depth, obs, num_samples=1, noise=noise)
        output['endstates'].square().mean().backward()
        for module in (model.image_backbone, model.fusion_moe, model.flow_head):
            grads = [p.grad for p in module.parameters() if p.grad is not None]
            self.assertTrue(grads)
            self.assertTrue(all(torch.isfinite(g).all() for g in grads))
            self.assertGreater(sum(g.abs().sum().item() for g in grads), 0)
        self.assertTrue(all(p.grad is None for p in model.candidate_cost_head.parameters()))
        model.zero_grad(set_to_none=True)
        costs = model.candidate_cost_head(output['condition'].detach().flatten(2).transpose(1, 2),
                                         output['flow_params'].detach())
        costs['total_pred_cost'].mean().backward()
        self.assertTrue(all(p.grad is None for p in model.flow_head.parameters()))
        self.assertTrue(any(p.grad is not None for p in model.candidate_cost_head.parameters()))

    def test_baseline_matches_original_source(self):
        # Pin the pre-Flow blob so this remains a regression check after committing.
        source = subprocess.check_output(
            ['git', 'show', '2e876d9e6dfb4a092a7c0f6bd4f648088af35473'], text=True)
        namespace = {}
        exec(compile(source, 'original_yopo_network_moe.py', 'exec'), namespace)
        original = namespace['YopoNetworkMoEV2']().eval()
        baseline = YopoNetworkMoEV2(use_flow_matching=False).eval()
        baseline.load_state_dict(original.state_dict(), strict=True)
        flow = YopoNetworkMoEV2(use_flow_matching=True).eval()
        incompatible = flow.load_state_dict(original.state_dict(), strict=False)
        self.assertFalse(incompatible.unexpected_keys)
        self.assertTrue(all(k.startswith(('flow_head.', 'candidate_cost_head.'))
                            for k in incompatible.missing_keys))
        depth = torch.randn(2, 1, 96, 160)
        with torch.no_grad():
            for obs in (torch.randn(2, 9), torch.randn(2, 9, 3, 5)):
                expected = original(depth, obs, return_gates=True)
                actual = baseline(depth, obs, return_gates=True)
                for a, b in zip(actual, expected):
                    torch.testing.assert_close(a, b, rtol=0, atol=0)
            obs = torch.randn(2, 9)
            for a, b in zip(original.inference(depth, obs.clone()), baseline.inference(depth, obs.clone())):
                torch.testing.assert_close(a, b, rtol=0, atol=0)
        print('Baseline: terminal=(2,9,3,5), score=(2,3,5); exact original-source match')

    def test_config_switch(self):
        previous = cfg['use_flow_matching']
        try:
            for enabled in (False, True):
                cfg['use_flow_matching'] = enabled
                model = YopoNetworkMoEV2()
                self.assertEqual(model.use_flow_matching, enabled)
                self.assertEqual(hasattr(model, 'flow_head'), enabled)
        finally:
            cfg['use_flow_matching'] = previous


if __name__ == '__main__':
    unittest.main()
