import unittest

import numpy as np

from eval.target_weight_audit import _neff_histogram, _softmax_weights, _weight_metrics


class TargetWeightAuditTests(unittest.TestCase):
    def test_weight_metrics_use_strict_cost_comparison_and_ordered_pair_mass(self):
        weights = np.array([0.5, 0.3, 0.2])
        costs = np.array([1.0, 3.0, 2.0])
        positions = np.array([[0., 0., 0.], [2., 0., 0.], [5., 0., 0.]])
        result = _weight_metrics(weights, costs, positions, aero_cost=2.0)
        self.assertAlmostEqual(result['J_expected'], 1.8)
        self.assertAlmostEqual(result['P_worse'], 0.3)
        self.assertAlmostEqual(result['P_better'], 0.5)
        self.assertAlmostEqual(result['P_equal'], 0.2)
        self.assertAlmostEqual(result['N_eff'], 1 / 0.38)
        expected_diversity = 2 * (0.5 * 0.3 * 2 + 0.5 * 0.2 * 5 + 0.3 * 0.2 * 3)
        self.assertAlmostEqual(result['weighted_target_terminal_position_diversity_m'],
                               expected_diversity)

    def test_softmax_uniform_mix_and_neff_histogram(self):
        weights = _softmax_weights(np.array([1., 2., 3., 4.]), 0.5, 0.2)
        self.assertAlmostEqual(weights.sum(), 1.0)
        self.assertTrue(np.all(weights >= 0.05))
        histogram = _neff_histogram(np.array([1.0, 1.9, 2.0, 7.9, 8.0]))
        self.assertEqual(sum(item['count'] for item in histogram.values()), 5)
        self.assertEqual(histogram['[1,2)']['count'], 2)
        self.assertEqual(histogram['[7,8]']['count'], 2)


if __name__ == '__main__':
    unittest.main()
