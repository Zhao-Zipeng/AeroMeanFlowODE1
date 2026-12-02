"""Phase 5-7 contracts, frozen training, and original Dataset regression."""

import contextlib
import copy
import io
import json
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np
import torch
from ruamel.yaml import YAML
from torch.utils.data import DataLoader

from config.config import cfg
from policy.flow_targets import (PARAMETERIZATION, configuration_snapshot, generate_seeds,
                                 load_target_cache, observation_fingerprint, select_targets,
                                 validate_target_cache)
from policy.flow_trainer import (FlowMatchingTrainer, flow_matching_loss, freeze_for_flow_training,
                                 sample_flow_targets)
from policy.state_transform import StateTransform
from policy.yopo_dataset import YOPODataset
from policy.yopo_network_moe import YopoNetworkMoEV2

ROOT = Path(__file__).resolve().parents[1]


def example_targets():
    generator = torch.Generator().manual_seed(5)
    params = torch.rand(15, 12, 9, generator=generator) * 2 - 1
    costs = torch.rand(15, 12, 3, generator=generator)
    descriptor = torch.randn(15, 12, 9, generator=generator)
    valid = torch.ones(15, 12, dtype=torch.bool)
    valid[0] = False
    valid[1, 1:] = False
    valid[2, 3:] = False
    sources = torch.arange(12).remainder(3).expand(15, -1)
    return select_targets(params, costs, descriptor, valid, sources, cfg['flow_target'])


def training_batch(target=None):
    target = example_targets() if target is None else target
    mapping = dict(flow_target_params='target_params', flow_target_weights='target_weights',
                   flow_target_valid_mask='valid_mask', flow_primitive_valid='primitive_valid')
    batch = {key: torch.from_numpy(target[value]).unsqueeze(0).repeat(2, *([1] * target[value].ndim))
             for key, value in mapping.items()}
    batch.update(depth=torch.randn(2, 1, 96, 160), state=torch.randn(2, 9))
    return batch


class FlowTargetTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def test_selection_padding_and_weights(self):
        target = example_targets()
        self.assertEqual(target['num_valid_targets'][:4].tolist(), [0, 1, 3, 8])
        self.assertFalse(target['primitive_valid'][0])
        self.assertTrue((target['target_weights'][~target['valid_mask']] == 0).all())
        np.testing.assert_allclose(target['target_weights'].sum(-1), target['primitive_valid'], atol=1e-6)
        validate_target_cache(target, 8)
        broken = copy.deepcopy(target)
        broken['target_weights'][0, 0] = .1
        with self.assertRaises(ValueError):
            validate_target_cache(broken, 8)
        # Identical seeds must not be replicated to fill R slots.
        duplicate = select_targets(torch.zeros(15, 64, 9), torch.ones(15, 64, 3),
                                   torch.zeros(15, 64, 9), torch.ones(15, 64, dtype=torch.bool),
                                   torch.zeros(15, 64, dtype=torch.long), cfg['flow_target'])
        self.assertTrue((duplicate['num_valid_targets'] == 1).all())

    def test_seed_composition_and_anchor(self):
        transform = StateTransform()
        seeds, sources = generate_seeds(torch.zeros(15, 9), transform.lattice_primitive, cfg['flow_target'], 3)
        self.assertEqual(seeds.shape, (15, 64, 9))
        self.assertEqual(torch.bincount(sources[0]).tolist(), [16, 16, 32])
        self.assertTrue((seeds.abs() <= 1).all())
        self.assertGreater(seeds[:, 32:].std().item(), .5)
        settings = copy.deepcopy(dict(cfg['flow_target']))
        settings['anchor_noise_scale'] = dict(angle=0., radius=0., velocity=0., acceleration=0.)
        seeds, _ = generate_seeds(torch.ones(15, 9), transform.lattice_primitive, settings, 3)
        physical = transform.pred_to_endstate_flow(seeds[None])[0, :, 16, :3]
        torch.testing.assert_close(physical, transform.lattice_primitive.getStateLattice().cpu().flip(0))

    def test_weighted_sampling_and_invalid_mask(self):
        params = torch.zeros(4000, 15, 2, 9)
        params[:, :, 1] = 1
        weights = torch.tensor([.2, .8]).expand(4000, 15, 2).clone()
        valid = torch.ones(4000, 15, 2, dtype=torch.bool)
        valid[:, 0] = False
        weights[:, 0] = 0
        x1 = sample_flow_targets(params, weights, valid, valid.any(-1), torch.Generator().manual_seed(1))
        self.assertEqual(x1.shape, (4000, 15, 1, 9))
        self.assertTrue((x1[:, 0] == 0).all())
        self.assertAlmostEqual(x1[:, 1:, 0, 0].mean().item(), .8, delta=.01)

    def test_low_cost_pool_diversity_and_nonfinite_filter(self):
        settings = copy.deepcopy(dict(cfg['flow_target']))
        settings.update(target_num_max=2, preselect_num=3)
        params = torch.zeros(15, 5, 9)
        params[:, :, 0] = torch.arange(5) / 5
        costs = torch.arange(5).float().expand(15, 3, 5).transpose(1, 2).clone()
        descriptor = torch.zeros(15, 5, 9)
        descriptor[:, :, 0] = torch.tensor([0., .01, 10., 100., 1000.])
        costs[:, 4] = float('nan')
        selected = select_targets(params, costs, descriptor, torch.ones(15, 5, dtype=torch.bool),
                                  torch.zeros(15, 5, dtype=torch.long), settings)
        # Best first, then diverse third; fourth is excluded by the Top-P pool.
        np.testing.assert_allclose(selected['target_params'][:, :, 0],
                                   np.tile([0., .4], (15, 1)), atol=1e-7)

    def test_evaluator_uses_original_cost_and_poly5_descriptor(self):
        from data_process.build_flow_targets import AeroCandidateEvaluator
        from loss.loss_function import YOPOLoss
        from policy.poly_solver import Poly5Solver
        from policy.state_transform import state_body2world
        with tempfile.TemporaryDirectory(dir=ROOT) as tmp:
            previous = cfg['dataset_path']
            cfg['dataset_path'] = tmp
            try:
                with contextlib.redirect_stdout(io.StringIO()):
                    objective = YOPOLoss(map_keys=set())
            finally:
                cfg['dataset_path'] = previous
        device = objective.device
        params = torch.rand(15, 3, 9, device=device) * 2 - 1
        sample = (np.zeros((1, 96, 160), np.float32), np.array([1, 2, 3], np.float32),
                  np.eye(3, dtype=np.float32), np.array([1, 0, 0, 0, 0, 0, 10, 0, 0], np.float32),
                  np.zeros(3, np.int32))
        # Only ESDF query is mocked; the original coefficient, sampling, and cost functions execute.
        with patch.object(objective.safety_loss, 'get_distance_cost',
                          side_effect=lambda points, ids: torch.ones(points.shape[:-1], device=device)):
            costs, descriptors, valid, ends = AeroCandidateEvaluator(objective, 2)(params, sample)
            self.assertTrue(valid.all())
            self.assertEqual(costs.shape, (15, 3, 3))
            for k in range(3):
                pos, rot, obs, mid = [torch.as_tensor(x, device=device) for x in sample[1:]]
                goal, v0, a0 = state_body2world(pos, rot, obs[6:9], obs[:3], obs[3:6])
                p, v, a = state_body2world(pos, rot, ends[:, k, :3], ends[:, k, 3:6], ends[:, k, 6:9])
                start = torch.stack((pos, v0, a0)).expand(15, -1, -1)
                final = torch.stack((p, v, a), dim=1)
                smooth, safe, guide = objective(start, final, goal.expand(15, -1), mid[None])
                torch.testing.assert_close(costs[:, k], torch.stack((safe, smooth, guide), dim=-1))
                for axis in range(3):
                    solver = Poly5Solver(*start[0, :, axis].cpu().numpy(), *final[0, :, axis].cpu().numpy(), cfg['sgm_time'])
                    self.assertAlmostEqual(descriptors[0, k, axis].item(),
                                           float(solver.get_position(cfg['sgm_time']/2) - pos[axis]), places=4)

    def test_loss_backward_freeze_and_skip(self):
        model = YopoNetworkMoEV2(use_flow_matching=True)
        with contextlib.redirect_stdout(io.StringIO()):
            freeze_for_flow_training(model)
        optimizer = torch.optim.Adam(model.flow_head.parameters(), lr=.001)
        self.assertEqual({id(p) for group in optimizer.param_groups for p in group['params']},
                         {id(p) for p in model.parameters() if p.requires_grad})
        batch = training_batch()
        condition = model.extract_condition(batch['depth'], batch['state'])
        loss, info = flow_matching_loss(model.flow_head, condition, batch, torch.Generator().manual_seed(0))
        self.assertEqual(loss.shape, ())
        self.assertEqual(info['per_primitive_loss'].shape, (2, 15))
        torch.testing.assert_close(loss, info['per_primitive_loss'][batch['flow_primitive_valid']].mean())
        before = {n: p.clone() for n, p in model.state_dict().items() if not n.startswith('flow_head.')}
        loss.backward()
        self.assertTrue(any(p.grad is not None and p.grad.abs().sum() > 0 for p in model.flow_head.parameters()))
        self.assertTrue(all(p.grad is None for n, p in model.named_parameters() if not n.startswith('flow_head.')))
        optimizer.step()
        for n, value in before.items():
            torch.testing.assert_close(value, model.state_dict()[n], rtol=0, atol=0)
        with torch.no_grad():
            samples = model.flow_head.sample(condition, 8, 4)
            self.assertEqual(samples.shape, (2, 15, 8, 9))
            self.assertTrue(torch.isfinite(samples).all())
        batch['flow_target_valid_mask'].zero_()
        batch['flow_target_weights'].zero_()
        batch['flow_primitive_valid'].zero_()
        trainer = FlowMatchingTrainer.__new__(FlowMatchingTrainer)
        trainer.optimizer, trainer.model = optimizer, model
        trainer.shapes_written = True
        with patch.object(optimizer, 'step') as step, self.assertWarns(RuntimeWarning):
            self.assertIsNone(trainer.train_batch(batch))
            step.assert_not_called()

    def test_real_dataset_cache_contract_and_baseline(self):
        with tempfile.TemporaryDirectory(dir=ROOT) as tmp:
            root = Path(tmp)
            scene = root / 'dataset' / 'scene' / '0'
            scene.mkdir(parents=True)
            for i in range(10):
                cv2.imwrite(str(scene / f'img_{i}.png'), np.full((96, 160), 2000+i, dtype=np.uint16))
            states = np.tile(np.array([0, 0, 2, 1, 0, 0, 0], np.float32), (10, 1))
            np.savetxt(scene.parent / 'pose-0.csv', states, delimiter=',', header='x,y,z,w,qx,qy,qz', comments='')
            previous = cfg['dataset_path']
            cfg['dataset_path'] = str(root / 'dataset')
            try:
                with contextlib.redirect_stdout(io.StringIO()):
                    dataset = YOPODataset(use_flow_matching=False, deterministic_observations=True)
                    baseline = YOPODataset(use_flow_matching=False)
                # Original Dataset sampling remains byte-for-byte equivalent for fixed RNG.
                source = subprocess.check_output(['git', 'show', '6d1fef5ed8f19e91250881b3212b33ac63c5c229'], cwd=ROOT, text=True)
                namespace = {'__file__': str(ROOT / 'policy/yopo_dataset.py')}
                exec(compile(source, namespace['__file__'], 'exec'), namespace)
                with contextlib.redirect_stdout(io.StringIO()):
                    original = namespace['YOPODataset']()
                np.random.seed(17)
                a = original[0]
                np.random.seed(17)
                b = baseline[0]
                for old, new in zip(a, b):
                    np.testing.assert_array_equal(old, new)
                sample = dataset[0]
                np.random.seed(99)
                for a, b in zip(sample, dataset[0]):
                    np.testing.assert_array_equal(a, b)
                cache = root / 'cache'
                (cache / 'train').mkdir(parents=True)
                ids = [dataset.sample_id(i) for i in range(len(dataset))]
                metadata = dict(parameterization=PARAMETERIZATION, configuration=configuration_snapshot(),
                                flow_target=dict(cfg['flow_target']), splits={'train': ids})
                with (cache / 'metadata.yaml').open('w') as stream:
                    YAML().dump(json.loads(json.dumps(metadata)), stream)
                for i, sid in enumerate(ids):
                    targets = example_targets()
                    np.savez(cache / 'train' / f'{sid}.npz', **targets, sample_id=np.array(sid),
                             observation_fingerprint=np.array(observation_fingerprint(dataset[i])))
                with contextlib.redirect_stdout(io.StringIO()):
                    flow = YOPODataset(use_flow_matching=True, flow_cache_dir=cache)
                batch = next(iter(DataLoader(flow, batch_size=2)))
                self.assertEqual(batch['flow_target_params'].shape, (2, 15, 8, 9))
                self.assertEqual(batch['flow_target_weights'].shape, (2, 15, 8))
                self.assertFalse(batch['flow_primitive_valid'][:, 0].any())
                path = cache / 'train' / f'{ids[0]}.npz'
                with self.assertRaisesRegex(ValueError, 'fingerprint'):
                    load_target_cache(path, ids[0], 'wrong', 8)
                with self.assertRaisesRegex(ValueError, 'sample ID'):
                    load_target_cache(path, 'wrong', observation_fingerprint(sample), 8)
                path.unlink()
                with self.assertRaises(FileNotFoundError):
                    flow[0]
            finally:
                cfg['dataset_path'] = previous

    @unittest.skipUnless(torch.cuda.is_available(), 'CUDA unavailable; CPU development continues')
    def test_cuda_smoke(self):
        model = YopoNetworkMoEV2(use_flow_matching=True).cuda()
        output = model(torch.randn(2, 1, 96, 160, device='cuda'), torch.randn(2, 9, device='cuda'))
        self.assertEqual(output['condition'].shape, (2, 73, 3, 5))
        for key in ('flow_params', 'endstates'):
            self.assertEqual(output[key].shape, (2, 15, 4, 9))
            self.assertEqual(output[key].dtype, torch.float32)
            self.assertEqual(output[key].device.type, 'cuda')
            self.assertTrue(torch.isfinite(output[key]).all())
        output['endstates'].square().mean().backward()
        self.assertTrue(any(p.grad is not None and p.grad.abs().sum() > 0 for p in model.flow_head.parameters()))


if __name__ == '__main__':
    unittest.main()
