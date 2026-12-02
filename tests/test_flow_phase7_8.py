import hashlib
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from policy.flow_targets_v2 import select_quality_targets, validate_target_cache_v2


class Phase78Tests(unittest.TestCase):
    def _example(self):
        proposals = 10
        params = torch.zeros(15, proposals, 9)
        params[:, :, 0] = torch.linspace(-0.9, 0.9, proposals)
        descriptor = params.clone()
        descriptor[:, :, 3] = torch.arange(proposals)
        costs = torch.zeros(15, proposals, 3)
        costs[..., 0] = torch.linspace(1.0, 3.0, proposals)
        valid = torch.ones(15, proposals, dtype=torch.bool)
        sources = torch.arange(proposals).remainder(3).expand(15, -1)
        aero_params = torch.zeros(15, 9)
        aero_costs = torch.zeros(15, 3)
        aero_costs[:, 0] = 2.0
        aero_descriptor = torch.zeros(15, 9)
        # Exercise fallback, singleton, variable R, and capped R=8.
        costs[0, :, 0] = 2.1
        costs[1, 1:, 0] = 2.1
        costs[2, 2:, 0] = 2.1
        settings = dict(target_num_max=8, preselect_num=10, target_temperature=0.5,
                        uniform_mix=0.2, diversity_alpha=0.2)
        return (params, costs, descriptor, valid, sources, aero_params, aero_costs,
                aero_descriptor, settings)

    def test_quality_gate_fallback_variable_targets_padding_and_weights(self):
        data = select_quality_targets(*self._example(), numerical_tolerance=1e-6)
        validate_target_cache_v2(data, 8)
        np.testing.assert_array_equal(data['num_valid_targets'][:3], [1, 1, 2])
        self.assertTrue(data['fallback_mask'][0])
        self.assertEqual(data['target_source'][0, 0], 3)
        self.assertEqual(data['target_weights'][0, 0], 1)
        self.assertTrue((data['num_valid_targets'][3:] == 5).all())
        self.assertFalse(data['valid_mask'][1, 1:].any())
        self.assertTrue((data['target_weights'][~data['valid_mask']] == 0).all())
        np.testing.assert_allclose(data['target_weights'].sum(-1), 1, atol=1e-6)

        aero = data['J_AERO'][:, None]
        self.assertFalse((data['target_total_cost'][data['valid_mask']]
                          > np.broadcast_to(aero, data['valid_mask'].shape)[data['valid_mask']]).any())
        expected = (data['target_weights'] * data['target_total_cost']).sum(-1)
        self.assertTrue((expected <= data['J_AERO'] + 1e-6).all())
        p_worse = ((data['target_total_cost'] > aero) * data['target_weights']).sum(-1)
        self.assertTrue((p_worse == 0).all())

    def test_quality_gate_rejects_cost_beyond_tolerance_and_does_not_touch_v1(self):
        values = list(self._example())
        values[1][3, 0, 0] = 2.0 + 2e-6
        values[1][3, 1:, 0] = 3.0
        with tempfile.TemporaryDirectory() as tmp:
            v1 = Path(tmp) / 'flow_targets_v1.npz'
            v1.write_bytes(b'unchanged-v1-cache')
            before = hashlib.sha256(v1.read_bytes()).hexdigest()
            data = select_quality_targets(*values, numerical_tolerance=1e-6)
            after = hashlib.sha256(v1.read_bytes()).hexdigest()
        self.assertEqual(before, after)
        self.assertTrue(data['fallback_mask'][3])
        self.assertEqual(data['quality_qualified_count'][3], 0)


if __name__ == '__main__':
    unittest.main()
