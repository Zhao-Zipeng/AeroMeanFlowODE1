import unittest
from collections import Counter
from unittest.mock import patch

from data_process.build_flow_targets_v2_scaleup import (
    EXPECTED_V2,
    stratified_sample_entries,
    validate_accepted_v2_configuration,
)


class Phase79Tests(unittest.TestCase):
    def setUp(self):
        self.entries = [
            (environment, scene, local)
            for environment in range(4)
            for scene in range(10)
            for local in range(30)
        ]

    def test_stratified_sampling_is_fixed_balanced_and_without_replacement(self):
        selected = stratified_sample_entries(self.entries, 1000, seed=79)
        repeated = stratified_sample_entries(self.entries, 1000, seed=79)
        changed = stratified_sample_entries(self.entries, 1000, seed=80)
        self.assertEqual(selected, repeated)
        self.assertNotEqual(selected, changed)
        self.assertEqual(len(selected), len(set(selected)))
        counts = Counter(entry[:2] for entry in selected)
        self.assertEqual(set(counts.values()), {25})

    def test_non_divisible_allocation_remains_nearly_balanced(self):
        selected = stratified_sample_entries(self.entries, 203, seed=80)
        counts = Counter(entry[:2] for entry in selected)
        self.assertEqual(sum(counts.values()), 203)
        self.assertLessEqual(max(counts.values()) - min(counts.values()), 1)

    def test_accepted_metadata_configuration_is_locked(self):
        metadata = {'version': 'v2', **EXPECTED_V2,
                    'SafetyCost': {'safety_loss_sha256': None}}
        with patch('data_process.build_flow_targets_v2_scaleup.file_hash', return_value=None):
            validate_accepted_v2_configuration(metadata)
        changed = {**metadata, 'selection': {**metadata['selection'], 'uniform_mix': 0.3}}
        with patch('data_process.build_flow_targets_v2_scaleup.file_hash', return_value=None):
            with self.assertRaisesRegex(ValueError, 'selection configuration changed'):
                validate_accepted_v2_configuration(changed)


if __name__ == '__main__':
    unittest.main()
