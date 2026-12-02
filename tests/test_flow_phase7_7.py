import unittest

import numpy as np
import torch

from eval.flow_phase7_7 import source_counts
from loss.safety_loss import SafetyLoss


class Phase77Tests(unittest.TestCase):
    def test_full_esdf_query_is_candidate_batch_and_order_independent(self):
        safety = SafetyLoss.__new__(SafetyLoss)
        torch.nn.Module.__init__(safety)
        safety.device = torch.device('cpu')
        safety.voxel_size = 0.2
        safety.d0 = 1.2
        safety.r = 0.6
        z, y, x = torch.meshgrid(torch.arange(12), torch.arange(14), torch.arange(16),
                                 indexing='ij')
        sdf = (0.1 * x + 0.03 * y + 0.01 * z).float()[None, None]
        safety.sdf_maps = {0: [sdf]}
        safety.min_bounds = {0: torch.tensor([[0., 0., 0.]])}
        safety.sdf_shapes = {0: torch.tensor([[16., 14., 12.]])}
        target = torch.tensor([[[0.8, 1.0, 1.2], [1.4, 1.6, 1.0], [2.0, 1.2, 0.8]]],
                              requires_grad=True)
        companions = torch.tensor([
            [[0.6, 0.8, 0.6], [1.0, 1.2, 1.0], [1.6, 1.4, 1.2]],
            [[2.0, 2.0, 1.6], [1.8, 1.0, 1.4], [1.2, 1.8, 1.0]],
        ])
        map_id = torch.tensor([[0, 0, 0]])
        reference = safety.get_distance_cost(target, map_id)
        batch = torch.cat((companions[:1], target, companions[1:]), dim=0)
        queried = safety.get_distance_cost(batch, map_id.expand(3, -1))
        torch.testing.assert_close(queried[1], reference[0], rtol=0, atol=0)
        order = torch.tensor([2, 0, 1])
        reordered = safety.get_distance_cost(batch[order], map_id.expand(3, -1))
        torch.testing.assert_close(reordered[2], reference[0], rtol=0, atol=0)
        other_sdf = torch.full((1, 1, 8, 9, 10), 2.0)
        safety.sdf_maps[1] = [other_sdf]
        safety.min_bounds[1] = torch.tensor([[0., 0., 0.]])
        safety.sdf_shapes[1] = torch.tensor([[10., 9., 8.]])
        mixed = safety.get_distance_cost(torch.cat((target, companions[:1])),
                                         torch.tensor([[0, 0, 0], [1, 0, 0]]))
        torch.testing.assert_close(mixed[0], reference[0], rtol=0, atol=0)
        reference.sum().backward()
        self.assertIsNotNone(target.grad)
        self.assertTrue(torch.isfinite(target.grad).all())

    def test_source_count_largest_remainder(self):
        self.assertEqual(source_counts(64, [0.25, 0.25, 0.5]), [16, 16, 32])
        self.assertEqual(source_counts(65, [0.25, 0.25, 0.5]), [16, 16, 33])
        self.assertEqual(source_counts(3, [0.25, 0.25, 0.5]), [1, 1, 1])
        for size in range(1, 20):
            counts = source_counts(size, [0.25, 0.25, 0.5])
            self.assertEqual(sum(counts), size)
            self.assertTrue(all(count >= 0 for count in counts))


if __name__ == '__main__':
    unittest.main()
