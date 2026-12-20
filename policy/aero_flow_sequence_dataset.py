"""Route A 序列数据集适配层：读取 YOPO_Sequence_Dataset 多帧序列 + 轻量 Target V2 分片缓存。

与 AeroFlowData 保持完全一致的外部接口（train_dataset / val_dataset / fixed_datasets /
noises / identity / train_loader / loader），使 AeroFlowTrainer 无需分叉两套训练主循环。
每个样本按需从 sequence_dataset_dir 惰性读取 episode NPZ（每 worker 轻量 LRU 缓存），
零复制 184 GB 深度图，同时返回精确对齐的 [T, 1, 96, 160] 多帧深度与 [T, 10] 相对位姿编码。
"""
from __future__ import annotations

from collections import OrderedDict
import json
from pathlib import Path

import numpy as np
from ruamel.yaml import YAML
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset, Subset

from config.config import cfg
from policy.aero_flow_dataset import epoch_indices
from policy.flow_v2_dataset import file_sha256
from policy.models.temporal_memory import compute_relative_pose_encoding


def read_sequence_cache_metadata(cache_dir: str | Path) -> dict:
    path = Path(cache_dir) / "metadata.yaml"
    if not path.is_file():
        raise FileNotFoundError(f"Missing sequence Target V2 metadata: {path}")
    with path.open(encoding="utf-8") as stream:
        meta = YAML(typ="safe").load(stream)
    if meta.get("format") != "aero-sequence-target-v2-v1":
        raise ValueError(f"Unexpected sequence Target V2 metadata format: {meta.get('format')}")
    return meta


def validate_sequence_target_identity(cache_dir: str | Path, aero_checkpoint: str | Path) -> dict:
    metadata = read_sequence_cache_metadata(cache_dir)
    if file_sha256(aero_checkpoint) != metadata["checkpoint_sha256"]:
        raise ValueError("AERO checkpoint differs from sequence Target V2 cache")
    for key, value in metadata["cost_configuration"]["configuration"].items():
        if cfg[key] != value:
            raise ValueError(f"Sequence Target V2 configuration mismatch: {key}")
    return {
        "aero_checkpoint_sha256": metadata["checkpoint_sha256"],
        "sequence_dataset_id": metadata["dataset_id"],
        "train_index_sha256": metadata["train_index_sha256"],
        "val_index_sha256": metadata["val_index_sha256"],
    }


def extract_episode_physical_state(z) -> np.ndarray:
    """提取物理系 9D 状态 [v_body, a_ref_body, rel_goal_body]，兼容缺失 aero_recorded_state_physical 的 v1 片段。"""
    if "aero_recorded_state_physical" in z.files:
        return np.array(z["aero_recorded_state_physical"], dtype=np.float32)
    pos = np.asarray(z["position_world"], dtype=np.float32)
    rot = np.asarray(z["rotation_world_body"], dtype=np.float32)
    vel = np.asarray(z["velocity_world"], dtype=np.float32)
    acc = np.asarray(
        z["reference_acceleration_world"] if "reference_acceleration_world" in z.files else z["acceleration_world"],
        dtype=np.float32,
    )
    goal = np.asarray(z["goal_world"], dtype=np.float32)
    vecs = np.stack((vel, acc, goal - pos), axis=1)  # [T, 3, 3]
    return np.einsum("tij,tjk->tik", vecs, rot).reshape(-1, 9).astype(np.float32)


def _resize_depth_stack(depth_thw: np.ndarray) -> torch.Tensor:
    """将 [T, H, W] float32 深度调整为 [T, 1, 96, 160] float32 Tensor。"""
    tensor = torch.from_numpy(np.ascontiguousarray(depth_thw, dtype=np.float32)).unsqueeze(1)
    if tensor.shape[-2:] != (96, 160):
        tensor = F.interpolate(tensor, size=(96, 160), mode="bilinear", align_corners=False)
    return tensor


def sequence_epoch_indices(
    rows: list[dict],
    seed: int,
    epoch: int,
    offset: int = 0,
    batch_size: int = 64,
    num_workers: int = 4,
    bucket_episodes: int = 64,
) -> list[int]:
    """生成确定性、每轮遍历全部样本且对多 worker LRU 缓存高度友好的索引排列。

    将所有 episode 每轮随机打乱并分成每桶 bucket_episodes 个 episode 的随机桶（跨全环境混合），
    桶内窗口随机打乱后按 batch 交错分配给各个 DataLoader worker，使每个 episode 每轮仅解压 1 次，
    同时每个 batch 仍均匀混合来自 ~50-64 个不同 episode、覆盖全部 4 类环境的样本。
    """
    by_ep: dict[str, list[int]] = {}
    for idx, row in enumerate(rows):
        by_ep.setdefault(row["data_path"], []).append(idx)
    if len(by_ep) <= 1 or batch_size <= 0:
        return epoch_indices(len(rows), seed, epoch, offset)

    rng = np.random.default_rng(int(seed) + 100003 * int(epoch))
    ep_groups = list(by_ep.values())
    order = rng.permutation(len(ep_groups))

    # 1. 每桶包含 bucket_episodes 个随机 episode，桶内窗口完全随机打乱并切成 batch 列表
    bucket_batches: list[list[list[int]]] = []
    tail_indices: list[int] = []
    for start in range(0, len(order), bucket_episodes):
        ep_ids = order[start:start + bucket_episodes]
        bucket_idx = [i for eid in ep_ids for i in ep_groups[int(eid)]]
        rng.shuffle(bucket_idx)
        n_full = (len(bucket_idx) // batch_size) * batch_size
        batches = [bucket_idx[j:j + batch_size] for j in range(0, n_full, batch_size)]
        if batches:
            bucket_batches.append(batches)
        if n_full < len(bucket_idx):
            tail_indices.extend(bucket_idx[n_full:])

    # 2. 按 DataLoader worker 数 W 轮询交错 W 个桶的 batch，使每个 worker 固定命中同一批 64 个 episode
    workers = max(int(num_workers), 1)
    ordered: list[int] = []
    for g0 in range(0, len(bucket_batches), workers):
        group = bucket_batches[g0:g0 + workers]
        max_len = max(len(b) for b in group)
        for step in range(max_len):
            for b in group:
                if step < len(b):
                    ordered.extend(b[step])

    if tail_indices:
        rng.shuffle(tail_indices)
        ordered.extend(tail_indices)

    return ordered[offset:]


class SequenceTargetV2Dataset(Dataset):
    """按索引读取 YOPO_Sequence_Dataset 连续多帧 + 轻量 Target V2 缓存。"""

    def __init__(
        self,
        split: str,
        cache_dir: str | Path,
        sequence_dataset_dir: str | Path,
        temporal_frames: int = 4,
        pos_scale: float = 10.0,
        episode_cache_size: int = 96,
    ):
        if split not in ("train", "val"):
            raise ValueError("split must be train or val")
        if temporal_frames < 1:
            raise ValueError("temporal_frames must be >= 1")
        self.split = split
        self.cache_dir = Path(cache_dir)
        self.seq_root = Path(sequence_dataset_dir)
        self.temporal_frames = int(temporal_frames)
        self.pos_scale = float(pos_scale)
        self.episode_cache_size = int(episode_cache_size)
        self._ep_cache: OrderedDict[str, dict[str, np.ndarray]] = OrderedDict()

        self.rows = json.loads((self.cache_dir / f"{split}_index.json").read_text(encoding="utf-8"))
        split_dir = self.cache_dir / split
        shard_files = sorted(split_dir.glob("shard_*.npz"))
        if not shard_files:
            raise FileNotFoundError(f"No Target V2 shard_*.npz found in {split_dir}")

        params_list, weights_list, mask_list, prim_list = [], [], [], []
        for sf in shard_files:
            with np.load(sf) as z:
                params_list.append(z["target_params"])
                weights_list.append(z["target_weights"])
                mask_list.append(z["valid_mask"])
                prim_list.append(z["primitive_valid"])
        self.target_params = np.concatenate(params_list, axis=0)
        self.target_weights = np.concatenate(weights_list, axis=0)
        self.target_valid_mask = np.concatenate(mask_list, axis=0)
        self.primitive_valid = np.concatenate(prim_list, axis=0)
        if len(self.target_params) != len(self.rows):
            raise ValueError(
                f"Shard target count ({len(self.target_params)}) != index count ({len(self.rows)})"
            )

    def __len__(self) -> int:
        return len(self.rows)

    def identity(self, index: int) -> dict:
        row = self.rows[index]
        return {
            "index": int(row["index"]),
            "sample_id": row["sample_id"],
            "environment_id": int(row["environment_id"]),
            "scene_id": int(row["scene_id"]),
            "map_id": int(row["map_id"]),
        }

    def _load_episode(self, rel_path: str) -> dict[str, np.ndarray]:
        cached = self._ep_cache.get(rel_path)
        if cached is not None:
            self._ep_cache.move_to_end(rel_path)
            return cached
        full = self.seq_root / rel_path
        with np.load(full) as z:
            ep = {
                "depth": np.array(z["depth"], dtype=np.float32),
                "position_world": np.array(z["position_world"], dtype=np.float32),
                "rotation_world_body": np.array(z["rotation_world_body"], dtype=np.float32),
                "aero_recorded_state_physical": extract_episode_physical_state(z),
            }
        self._ep_cache[rel_path] = ep
        if len(self._ep_cache) > self.episode_cache_size:
            self._ep_cache.popitem(last=False)
        return ep

    def __getitem__(self, index: int) -> dict:
        row = self.rows[index]
        ep = self._load_episode(row["data_path"])
        t = int(row["frame_index"])
        steps = self.temporal_frames

        pos = torch.from_numpy(ep["position_world"][t].copy())
        rot = torch.from_numpy(ep["rotation_world_body"][t].copy())
        state = torch.from_numpy(ep["aero_recorded_state_physical"][t].copy())
        map_id = torch.tensor([row["environment_id"], row["scene_id"], 0], dtype=torch.long)

        item = {
            "state": state,
            "position": pos,
            "rotation": rot,
            "map_id": map_id,
            "environment_id": int(row["environment_id"]),
            "flow_target_params": torch.from_numpy(self.target_params[index].copy()),
            "flow_target_weights": torch.from_numpy(self.target_weights[index].copy()),
            "flow_target_valid_mask": torch.from_numpy(self.target_valid_mask[index].copy()),
            "flow_primitive_valid": torch.from_numpy(self.primitive_valid[index].copy()),
        }
        if steps == 1:
            item["depth"] = _resize_depth_stack(ep["depth"][t:t + 1])[0]  # [1, 96, 160]
            return item

        # 组装索引 [t, t-1, ..., t-(T-1)]；越界历史帧用 t=0 占位并设 valid_mask=False。
        raw_indices = [t - tau for tau in range(steps)]
        valid_mask = torch.tensor([idx >= 0 for idx in raw_indices], dtype=torch.bool)
        clamped = [max(0, idx) for idx in raw_indices]
        depth_seq = _resize_depth_stack(ep["depth"][clamped])  # [T, 1, 96, 160]
        pos_seq = torch.from_numpy(ep["position_world"][clamped].copy()).unsqueeze(0)        # [1, T, 3]
        rot_seq = torch.from_numpy(ep["rotation_world_body"][clamped].copy()).unsqueeze(0)   # [1, T, 3, 3]
        rel_pose = compute_relative_pose_encoding(pos_seq, rot_seq, pos_scale=self.pos_scale)[0]  # [T, 10]
        item["depth"] = depth_seq
        item["rel_pose"] = rel_pose
        item["temporal_valid_mask"] = valid_mask
        return item


class _FilteredSequenceSubset(Dataset):
    """按高速过滤索引包装 SequenceTargetV2Dataset，保持 .rows 与 len() 严格同步。"""

    def __init__(self, base: SequenceTargetV2Dataset, kept_indices: list[int]):
        self.base = base
        self.kept_indices = kept_indices
        self.rows = [base.rows[i] for i in kept_indices]

    def __len__(self) -> int:
        return len(self.kept_indices)

    def __getitem__(self, index: int) -> dict:
        return self.base[self.kept_indices[index]]


def _filter_indices_by_min_speed(
    dataset: SequenceTargetV2Dataset,
    min_speed_mps: float,
) -> list[int]:
    """按 episode 分组单次扫描每个样本的速度模长，返回 |v| >= min_speed_mps 的索引列表。"""
    by_ep: dict[str, list[tuple[int, int]]] = {}
    for idx, row in enumerate(dataset.rows):
        by_ep.setdefault(row["data_path"], []).append((idx, int(row["frame_index"])))
    kept: list[int] = []
    for rel_path, pairs in by_ep.items():
        full = dataset.seq_root / rel_path
        with np.load(full) as z:
            state = extract_episode_physical_state(z)
        v_norm = np.linalg.norm(state[:, :3], axis=-1)
        for idx, frame_idx in pairs:
            if float(v_norm[frame_idx]) >= min_speed_mps:
                kept.append(idx)
    kept.sort()
    if not kept:
        raise ValueError(f"No sequence training windows satisfy |v| >= {min_speed_mps} m/s")
    return kept


class AeroFlowSequenceData:
    """与 AeroFlowData 接口完全一致的多帧序列数据管理器。"""

    def __init__(self, configuration):
        self.configuration = configuration
        cache_dir = configuration.path("cache_dir")
        seq_dir = Path(configuration.sequence_dataset_dir).expanduser().resolve()
        self.identity = validate_sequence_target_identity(cache_dir, configuration.path("aero_checkpoint"))
        pos_scale = float(cfg["radio_range"])
        self.base_train_dataset = SequenceTargetV2Dataset(
            "train", cache_dir, seq_dir,
            temporal_frames=configuration.temporal_frames, pos_scale=pos_scale)
        min_speed = float(getattr(configuration, "sequence_min_speed_mps", 0.0))
        if min_speed > 0.0:
            kept = _filter_indices_by_min_speed(self.base_train_dataset, min_speed)
            print(
                f"[AeroFlowSequenceData] Filtered train windows by |v| >= {min_speed:.2f} m/s: "
                f"{len(kept)}/{len(self.base_train_dataset)} ({100.0 * len(kept) / len(self.base_train_dataset):.1f}%)",
                flush=True,
            )
            self.train_dataset = _FilteredSequenceSubset(self.base_train_dataset, kept)
        else:
            self.train_dataset = self.base_train_dataset
        self.val_dataset = SequenceTargetV2Dataset(
            "val", cache_dir, seq_dir,
            temporal_frames=configuration.temporal_frames, pos_scale=pos_scale)

        diag_dir = cache_dir / "diagnostics"
        manifest_path, noise_path = diag_dir / "diagnostic_manifest.json", diag_dir / "diagnostic_noise.pt"
        self.manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        source_k = int(self.manifest["K_eval"])
        if file_sha256(noise_path) != self.manifest.get("diagnostic_noise_sha256"):
            raise ValueError("Sequence diagnostic noise SHA mismatch")
        self.noises = torch.load(noise_path, map_location="cpu", weights_only=True)
        self.identity.update(
            diagnostic_manifest_sha256=file_sha256(manifest_path),
            diagnostic_noise_sha256=file_sha256(noise_path),
        )
        self.fixed_datasets = {}
        for split, base in (("train", self.base_train_dataset), ("val", self.val_dataset)):
            rows = self.manifest[split]["samples"]
            self.fixed_datasets[split] = Subset(base, [int(row["index"]) for row in rows])
            source = self.noises[split]
            if configuration.k_eval <= source_k:
                self.noises[split] = source[:, :, :configuration.k_eval].contiguous()
            else:
                slots = [source]
                for slot in range(source_k, configuration.k_eval):
                    gen = torch.Generator().manual_seed(10712 + 2 * slot + (split == "val"))
                    slots.append(torch.randn(len(rows), 15, 1, 9, generator=gen, dtype=source.dtype))
                self.noises[split] = torch.cat(slots, dim=2)

    def train_loader(self, epoch, offset=0):
        c = self.configuration
        indices = sequence_epoch_indices(
            self.train_dataset.rows, c.seed, epoch, offset=offset,
            batch_size=c.batch_size, num_workers=c.num_workers, bucket_episodes=64,
        )
        return self.loader(Subset(self.train_dataset, indices), seed=c.seed + epoch)

    def loader(self, dataset, seed=0):
        c = self.configuration
        return DataLoader(
            dataset, batch_size=c.batch_size, shuffle=False,
            num_workers=c.num_workers, pin_memory=c.device.startswith("cuda"),
            drop_last=False, generator=torch.Generator().manual_seed(seed),
        )
