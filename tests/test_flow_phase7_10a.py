import unittest
from pathlib import Path

import numpy as np

import data_process.build_flow_targets_v2_full as full_builder
import policy.flow_targets_v2 as target_v2
from data_process.build_flow_targets_v2 import cache_group_rows, summarize_rows
from data_process.build_flow_targets_v2_full import (
    FullAuditAccumulator,
    HardAcceptanceError,
    cache_vectors,
    enforce_cache_identity_and_hard_conditions,
    worse_probability_vectors,
)
from policy.flow_targets_v2 import load_target_cache_v2


ROOT = Path(__file__).resolve().parents[1]


class Phase710ATests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.path = next((ROOT / 'flow_targets_v2/train').glob('*.npz'))
        cls.data = load_target_cache_v2(cls.path, 8, 1e-6)

    def test_streaming_vectors_match_phase79_row_audit(self):
        rows = cache_group_rows(self.data, tolerance=1e-6)
        expected = summarize_rows(rows, tolerance=1e-6)
        vectors = cache_vectors(self.data)
        canonical_expected = np.sum(
            self.data['target_weights'] * self.data['target_total_cost'],
            axis=-1, dtype=self.data['target_total_cost'].dtype)
        canonical_gain = self.data['J_AERO'] - canonical_expected
        np.testing.assert_array_equal(vectors['J_expected'], canonical_expected)
        np.testing.assert_array_equal(vectors['expected_gain'], canonical_gain)
        np.testing.assert_allclose(
            vectors['weighted_diversity_m'],
            [row['weighted_diversity_m'] for row in rows], atol=1e-12)

        accumulator = FullAuditAccumulator(1)
        accumulator.update(self.data, {'environment_id': 0, 'scene_id': 0}, 1e-6)
        actual = accumulator.finalize(1e-6)['overall']
        for key in (
                'mean_J_AERO', 'mean_J_best', 'mean_P_worse', 'mean_P_better', 'mean_N_eff',
                'mean_weight_entropy_nats', 'mean_max_target_weight',
                'mean_weighted_diversity_all_groups_m',
                'mean_unweighted_diversity_all_groups_m', 'mean_target_count'):
            self.assertAlmostEqual(actual[key], expected[key], places=6, msg=key)
        self.assertAlmostEqual(
            actual['mean_J_expected'], canonical_expected.astype(np.float64).mean(), places=7)
        self.assertAlmostEqual(
            actual['mean_expected_gain'], canonical_gain.astype(np.float64).mean(), places=7)
        self.assertEqual(actual['target_count_distribution'], expected['target_count_distribution'])

    def test_identity_and_hard_condition_validation(self):
        data = dict(self.data)
        sample_id = str(np.asarray(data['sample_id']).item())
        fingerprint = str(np.asarray(data['observation_fingerprint']).item())
        data['environment_id'] = np.array(2, dtype=np.int64)
        data['scene_id'] = np.array(7, dtype=np.int64)
        row = {'sample_id': sample_id, 'environment_id': 2, 'scene_id': 7}
        enforce_cache_identity_and_hard_conditions(data, row, fingerprint, 1e-6)
        with self.assertRaisesRegex(ValueError, 'environment ID mismatch'):
            enforce_cache_identity_and_hard_conditions(
                data, {**row, 'environment_id': 3}, fingerprint, 1e-6)

    def test_tolerance_aware_worse_probability_boundaries(self):
        epsilon = 1e-6
        data = {
            'valid_mask': np.ones((1, 4), dtype=bool),
            'target_weights': np.full((1, 4), 0.25, dtype=np.float64),
            'target_total_cost': np.array([[1.0 - epsilon, 1.0, 1.0 + epsilon,
                                            1.0 + 2 * epsilon]], dtype=np.float64),
            'J_AERO': np.array([1.0], dtype=np.float64),
        }
        values = worse_probability_vectors(data, epsilon)
        np.testing.assert_allclose(values['P_strict_worse'], [0.5])
        np.testing.assert_allclose(values['P_within_tolerance_worse'], [0.25])
        np.testing.assert_allclose(values['P_gate_violation'], [0.25])
        np.testing.assert_allclose(
            values['P_strict_worse'],
            values['P_within_tolerance_worse'] + values['P_gate_violation'])

    def test_within_tolerance_strict_worse_passes_hard_acceptance(self):
        epsilon = 1e-6
        data = {
            'sample_id': np.array('boundary'),
            'observation_fingerprint': np.array('fingerprint'),
            'environment_id': np.array(0),
            'scene_id': np.array(0),
            'valid_mask': np.ones((1, 2), dtype=bool),
            'target_weights': np.array([[0.5, 0.5]], dtype=np.float64),
            'target_total_cost': np.array([[1.0 - epsilon, 1.0 + epsilon]],
                                          dtype=np.float64),
            'J_AERO': np.array([1.0], dtype=np.float64),
            'fallback_mask': np.array([False]),
        }
        row = {'sample_id': 'boundary', 'environment_id': 0, 'scene_id': 0}
        enforce_cache_identity_and_hard_conditions(data, row, 'fingerprint', epsilon)
        data['target_total_cost'][0, 1] = 1.0 + 2 * epsilon
        with self.assertRaises(HardAcceptanceError):
            enforce_cache_identity_and_hard_conditions(data, row, 'fingerprint', epsilon)

    def test_original_failure_is_within_tolerance_regression(self):
        data = {
            'valid_mask': np.array([[True]]),
            'target_weights': np.array([[0.0977858230471611]]),
            'target_total_cost': np.array([[2.1752116680145264]]),
            'J_AERO': np.array([2.17521071434021]),
        }
        values = worse_probability_vectors(data, 1e-6)
        self.assertGreater(values['P_strict_worse'][0], 0)
        self.assertGreater(values['P_within_tolerance_worse'][0], 0)
        self.assertEqual(values['P_gate_violation'][0], 0)
        self.assertEqual(values['delta_stored_64'][0, 0], 9.5367431640625e-7)

    def test_float32_gate_rounding_edge_uses_canonical_predicate(self):
        data = {
            'sample_id': np.array('ed3a75252753c91a617d5d12'),
            'observation_fingerprint': np.array('fingerprint'),
            'environment_id': np.array(2),
            'scene_id': np.array(5),
            'valid_mask': np.array([[True]]),
            'target_weights': np.array([[0.31521764397621155]], dtype=np.float32),
            'target_total_cost': np.array([[0.9654014110565186]], dtype=np.float32),
            'J_AERO': np.array([0.9654003977775574], dtype=np.float32),
            'fallback_mask': np.array([False]),
        }
        values = worse_probability_vectors(data, 1e-6)
        self.assertEqual(values['delta_stored_64'][0, 0], 1.0132789611816406e-6)
        self.assertEqual(float(values['quality_threshold'][0, 0]), 0.9654014110565186)
        self.assertEqual(values['gate_margin_64'][0, 0], 0)
        self.assertGreater(values['P_within_tolerance_worse'][0], 0)
        self.assertEqual(values['P_gate_violation'][0], 0)

        row = {
            'sample_id': 'ed3a75252753c91a617d5d12',
            'environment_id': 2,
            'scene_id': 5,
        }
        enforce_cache_identity_and_hard_conditions(data, row, 'fingerprint', 1e-6)

    def test_next_representable_target_above_float32_threshold_fails(self):
        aero = np.float32(0.9654003977775574)
        threshold = target_v2.quality_threshold(aero, 1e-6)
        target = np.nextafter(threshold, np.float32(np.inf))
        data = {
            'sample_id': np.array('nextafter'),
            'observation_fingerprint': np.array('fingerprint'),
            'environment_id': np.array(2),
            'scene_id': np.array(5),
            'valid_mask': np.array([[True]]),
            'target_weights': np.array([[1.0]], dtype=np.float32),
            'target_total_cost': np.array([[target]], dtype=np.float32),
            'J_AERO': np.array([aero], dtype=np.float32),
            'fallback_mask': np.array([False]),
        }
        row = {'sample_id': 'nextafter', 'environment_id': 2, 'scene_id': 5}
        with self.assertRaises(HardAcceptanceError) as raised:
            enforce_cache_identity_and_hard_conditions(
                data, row, 'fingerprint', 1e-6)
        self.assertEqual(raised.exception.details['reason'], 'canonical_gate_violation')
        self.assertEqual(raised.exception.details['primitive_index'], 0)

    def test_generation_and_audit_share_one_gate_helper(self):
        self.assertIs(full_builder.quality_threshold, target_v2.quality_threshold)
        self.assertIs(full_builder.is_quality_qualified, target_v2.is_quality_qualified)

    def test_canonical_predicate_lower_equal_and_historical_boundaries(self):
        epsilon = 1e-6
        aero = np.array([1.0], dtype=np.float32)
        threshold = target_v2.quality_threshold(aero, epsilon)
        targets = np.array([0.5, 1.0, threshold[0]], dtype=np.float32)
        np.testing.assert_array_equal(
            target_v2.is_quality_qualified(targets, aero, epsilon),
            [True, True, True])
        for reference, target in (
                (2.17521071434021, 2.1752116680145264),
                (0.9654003977775574, 0.9654014110565186)):
            reference = np.float32(reference)
            target = np.float32(target)
            self.assertTrue(target_v2.is_quality_qualified(target, reference, epsilon))


if __name__ == '__main__':
    unittest.main()
