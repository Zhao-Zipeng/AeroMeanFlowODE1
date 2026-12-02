"""Phase 7.10C GPU full-training identity, reuse, and resume contracts."""

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np
import torch

from policy.flow_trainer import flow_matching_loss, freeze_for_flow_training
from policy.models.flow_head import PrimitiveFlowGenerator
from policy.yopo_network_moe import YopoNetworkMoEV2
from train_flow_v2 import tensor_state_sha256
from eval.flow_phase7_10c_report import convergence_assessment
from train_flow_v2_full import (PHASE, cache_inventory, load_full_checkpoint,
                                progress_after_batch, read_phase7_10b_diagnostics,
                                require_cuda, save_full_checkpoint,
                                verify_diagnostic_rows)


ROOT = Path(__file__).resolve().parents[1]


class FullFlowV2Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def test_gpu_is_mandatory_without_cpu_fallback(self):
        with mock.patch('torch.cuda.is_available', return_value=False):
            with self.assertRaisesRegex(RuntimeError, 'CPU fallback is forbidden'):
                require_cuda()
        with mock.patch('torch.cuda.is_available', return_value=True), \
                mock.patch('torch.cuda.device_count', return_value=1):
            require_cuda()

    def test_phase710b_manifest_and_noise_are_reused_exactly(self):
        manifest, noises, source = read_phase7_10b_diagnostics(
            ROOT / 'outputs/flow_phase7_10B')
        self.assertEqual(manifest['train']['observations'], 400)
        self.assertEqual(manifest['val']['observations'], 200)
        self.assertEqual(noises['train'].shape, (400, 15, 8, 9))
        self.assertEqual(noises['val'].shape, (200, 15, 8, 9))
        self.assertEqual(source['noise_sha256'], manifest['diagnostic_noise_sha256'])

        row = manifest['train']['samples'][0]
        dataset = SimpleNamespace(split='train', identity=lambda index: dict(row))
        self.assertEqual(verify_diagnostic_rows(dataset, [row]), [row['index']])
        broken = dict(row, sample_id='different')
        with self.assertRaises(ValueError):
            verify_diagnostic_rows(dataset, [broken])

    def test_checkpoint_roundtrip_resume_state_and_phase_rejection(self):
        torch.manual_seed(10)
        source = SimpleNamespace(flow_head=PrimitiveFlowGenerator(73))
        optimizer = torch.optim.Adam(source.flow_head.parameters(), lr=1e-3)
        generator = torch.Generator().manual_seed(713)
        identity = {'fresh': True, 'cpu_smoke_loaded': False}
        configuration = {'batch_size': 64, 'epochs': 10}
        progress = {'update': 5000, 'samples_consumed': 320000,
                    'next_epoch': 1, 'next_sample_offset': 320000}
        with tempfile.TemporaryDirectory(dir=ROOT) as temporary:
            path = Path(temporary) / 'flow_fresh_005000.pt'
            save_full_checkpoint(path, source, optimizer, identity, configuration,
                                 progress, generator)
            torch.manual_seed(11)
            target = SimpleNamespace(flow_head=PrimitiveFlowGenerator(73))
            target_optimizer = torch.optim.Adam(target.flow_head.parameters(), lr=1e-3)
            target_generator = torch.Generator().manual_seed(1)
            state = load_full_checkpoint(
                path, target, target_optimizer, target_generator,
                expected_identity=identity, expected_configuration=configuration)
            self.assertEqual(state['phase'], PHASE)
            self.assertEqual(state['progress'], progress)
            self.assertEqual(tensor_state_sha256(source.flow_head.state_dict()),
                             tensor_state_sha256(target.flow_head.state_dict()))
            torch.testing.assert_close(generator.get_state(), target_generator.get_state(),
                                       rtol=0, atol=0)
            with self.assertRaisesRegex(ValueError, 'Only a Phase 7.10C'):
                load_full_checkpoint(ROOT / 'outputs/flow_phase7_10B/fresh_flow_smoke.pt',
                                     target)

    def test_progress_tracks_exact_full_split_boundaries(self):
        middle = progress_after_batch(1, 0, 64, 360000, 1, 64)
        self.assertEqual(middle['next_epoch'], 1)
        self.assertEqual(middle['next_sample_offset'], 64)
        end = progress_after_batch(1, 359936, 64, 360000, 5625, 360000)
        self.assertEqual(end['next_epoch'], 2)
        self.assertEqual(end['next_sample_offset'], 0)
        with self.assertRaises(RuntimeError):
            progress_after_batch(1, 359980, 64, 360000, 5625, 360044)

    def test_cache_inventory_detects_changes_without_writing_cache(self):
        with tempfile.TemporaryDirectory(dir=ROOT) as temporary:
            cache = Path(temporary)
            (cache / 'train').mkdir()
            (cache / 'val').mkdir()
            (cache / 'metadata.yaml').write_text('version: v2\n')
            (cache / 'manifest.json').write_text('{}\n')
            np.savez(cache / 'train/a.npz', value=np.ones(1))
            before = cache_inventory(cache)
            self.assertEqual(before['splits']['train']['npz_count'], 1)
            self.assertEqual(before, cache_inventory(cache))
            np.savez(cache / 'val/b.npz', value=np.ones(2))
            self.assertNotEqual(before, cache_inventory(cache))

    def test_joint_convergence_gate_uses_coverage_diversity_and_environments(self):
        def diagnostic(update, dft, weighted_dtf, ratio, boundary):
            summary = {
                'D_FT_norm': dft,
                'D_TF_weighted_norm': weighted_dtf,
                'flow_to_weighted_teacher_ratio_R_ge_2': ratio,
                'raw_out_of_range_ratio': boundary,
            }
            environments = {
                str(index): {'summary': dict(summary)} for index in range(4)
            }
            return {'update': update, 'val': {
                'global': {'summary': summary}, 'by_environment': environments}}

        validation = [{'val_fm': value} for value in (1.0, .99, .98)]
        stable = [diagnostic(0, 1.0, 1.0, 1.05, .06),
                  diagnostic(2500, .99, .99, 1.03, .055),
                  diagnostic(5000, .98, .98, 1.02, .05)]
        result = convergence_assessment(validation, stable)
        self.assertTrue(result['pure_fm_converged'])
        self.assertTrue(result['recommend_phase8'])
        contracted = [diagnostic(0, 1.0, 1.0, .88, .06),
                      diagnostic(2500, .9, 1.1, .8, .05),
                      diagnostic(5000, .8, 1.2, .7, .05)]
        result = convergence_assessment(validation, contracted)
        self.assertTrue(result['possible_mode_contraction'])
        self.assertFalse(result['recommend_phase8'])

    @unittest.skipUnless(torch.cuda.is_available(), 'CUDA unavailable for Phase 7.10C entry smoke')
    def test_cuda_pure_fm_entry_and_only_flow_gradients(self):
        device = torch.device('cuda:0')
        torch.manual_seed(710)
        model = YopoNetworkMoEV2(use_flow_matching=True).to(device)
        report = freeze_for_flow_training(model)
        self.assertTrue(all(name.startswith('flow_head.')
                            for name in report['trainable_parameters']))
        batch_size = 2
        mask = torch.ones(batch_size, 15, 8, dtype=torch.bool, device=device)
        batch = {
            'flow_target_params': torch.rand(batch_size, 15, 8, 9, device=device) * 2 - 1,
            'flow_target_weights': torch.full((batch_size, 15, 8), 1/8, device=device),
            'flow_target_valid_mask': mask,
            'flow_primitive_valid': mask.any(-1),
        }
        condition = torch.randn(batch_size, 73, 3, 5, device=device)
        loss, _ = flow_matching_loss(model.flow_head, condition, batch,
                                     torch.Generator(device=device).manual_seed(713))
        loss.backward()
        self.assertTrue(all(parameter.grad is None for name, parameter in model.named_parameters()
                            if not name.startswith('flow_head.')))


if __name__ == '__main__':
    unittest.main()
