"""只读连接原始观测与 Target V2 缓存，供 MeanFlow/旧 Flow 训练共用。

每次 __getitem__ 同时核对观测指纹：同一图像若速度/目标变了，缓存终端便不能直接复用。
缓存由离线流程生成；本模块只读取，不在训练循环中优化或重新筛选目标。
"""

import hashlib
from pathlib import Path

import numpy as np
from ruamel.yaml import YAML
from torch.utils.data import Dataset

from policy.flow_targets import observation_fingerprint
from policy.flow_targets_v2 import load_target_cache_v2
from policy.yopo_dataset import YOPODataset


def file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def read_full_v2_metadata(cache_dir):
    cache_dir = Path(cache_dir)
    with (cache_dir / 'metadata.yaml').open() as stream:
        metadata = YAML(typ='safe').load(stream)
    required = ('checkpoint_sha256', 'generation_fingerprint_sha256', 'manifest_sha256',
                'split_sizes', 'selection', 'quality_gate')
    missing = [key for key in required if key not in metadata]
    if missing:
        raise ValueError(f'Incomplete full Target V2 metadata: {missing}')
    if metadata.get('version') != 'v2' or metadata['selection'].get('R_max') != 8:
        raise ValueError('Expected the frozen full Target V2 cache with R_max=8')
    manifest = cache_dir / metadata.get('manifest_file', 'manifest.json')
    if file_sha256(manifest) != metadata['manifest_sha256']:
        raise ValueError('Full Target V2 manifest hash mismatch')
    return metadata


class FullTargetV2Dataset(Dataset):
    """使用完整 train/val 划分；每个目标为原 primitive 参数空间中的归一化九维终端。"""

    def __init__(self, split, cache_dir, selected_indices=None, verify_manifest=True):
        if split not in ('train', 'val'):
            raise ValueError("split must be 'train' or 'val'")
        self.split = split
        self.cache_dir = Path(cache_dir)
        self.metadata = read_full_v2_metadata(cache_dir) if verify_manifest else self._read_metadata()
        mode = 'train' if split == 'train' else 'valid'
        # use_flow_matching=False 避免旧数据集分支二次加载 Flow 标签；这里自行拼接 V2。
        self.base = YOPODataset(mode, use_flow_matching=False, deterministic_observations=True)
        expected = int(self.metadata['split_sizes'][split])
        if len(self.base) != expected:
            raise ValueError(f'{split} dataset size {len(self.base)} != frozen cache size {expected}')
        if selected_indices is None:
            self.indices = None
        else:
            self.indices = [int(index) for index in selected_indices]
            if len(set(self.indices)) != len(self.indices):
                raise ValueError('Selected diagnostic indices must be unique')
            if any(index < 0 or index >= expected for index in self.indices):
                raise IndexError('Selected diagnostic index outside full split')

    def _read_metadata(self):
        with (self.cache_dir / 'metadata.yaml').open() as stream:
            return YAML(typ='safe').load(stream)

    def __len__(self):
        return len(self.base) if self.indices is None else len(self.indices)

    def full_index(self, item):
        return item if self.indices is None else self.indices[item]

    def identity(self, item):
        index = self.full_index(item)
        environment, scene, local = self.base.index[index]
        return {
            'index': index,
            'sample_id': self.base.sample_id(index),
            'environment_id': int(environment),
            'environment_name': self.base.id_to_env.get(environment, str(environment)),
            'scene_id': int(scene),
            'local_split_index': int(local),
            'relative_image': self.base.sample_names[(environment, scene, local)],
        }

    def __getitem__(self, item):
        """读取观测及 [15,8,9] 目标，DataLoader 再堆叠出 batch 维；状态仍为物理量。"""
        identity = self.identity(item)
        observation = self.base.get_observation(identity['index'])
        path = self.cache_dir / self.split / f"{identity['sample_id']}.npz"
        target = load_target_cache_v2(path, target_num=8, numerical_tolerance=1e-6)
        if str(target['sample_id'].item()) != identity['sample_id']:
            raise ValueError(f"{identity['sample_id']}: cached sample ID mismatch")
        if str(target['observation_fingerprint'].item()) != observation_fingerprint(observation):
            raise ValueError(f"{identity['sample_id']}: observation fingerprint mismatch")
        for key in ('environment_id', 'scene_id'):
            if int(target[key].item()) != identity[key]:
                raise ValueError(f"{identity['sample_id']}: cached {key} mismatch")
        image, position, rotation, state, map_id = observation
        return {
            'depth': image,
            'position': position,
            'rotation': rotation,
            'state': state,
            'map_id': map_id,
            'sample_id': identity['sample_id'],
            'environment_id': np.int64(identity['environment_id']),
            'scene_id': np.int64(identity['scene_id']),
            # params 是目标，weights 是抽样概率，mask 排除填充项；不是碰撞分类标签。
            'flow_target_params': target['target_params'],
            'flow_target_weights': target['target_weights'],
            'flow_target_valid_mask': target['valid_mask'],
            'flow_primitive_valid': target['primitive_valid'],
            'num_valid_targets': target['num_valid_targets'],
            'flow_target_descriptor': target['target_descriptor'],
        }


def stratified_indices(dataset, per_environment_scene, seed):
    """Select an equal fixed count from each real environment/scene stratum."""
    if per_environment_scene < 1:
        raise ValueError('per_environment_scene must be positive')
    buckets = {}
    for index, (environment, scene, _) in enumerate(dataset.base.index):
        buckets.setdefault((int(environment), int(scene)), []).append(index)
    rng = np.random.RandomState(seed)
    selected = []
    for key in sorted(buckets):
        choices = buckets[key]
        if len(choices) < per_environment_scene:
            raise ValueError(f'Stratum {key} has only {len(choices)} observations')
        selected.extend(int(value) for value in rng.choice(
            choices, per_environment_scene, replace=False))
    return selected
