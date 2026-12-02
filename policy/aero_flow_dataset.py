"""对应原 yopo_dataset 的训练适配层：保持冻结 Target V2 的 observation 身份。

MeanFlow 与旧蒸馏共享这一数据层；flow_target_* 字段名不意味着必须训练 FM Teacher。
不另存、不重新生成 target。底层 FullTargetV2Dataset 已负责确定性 state/goal、
有效目标 mask/权重及每次读取的 observation fingerprint 校验。
"""

import json

import torch
from torch.utils.data import DataLoader, Subset

from config.config import cfg
from policy.flow_v2_dataset import FullTargetV2Dataset, file_sha256, read_full_v2_metadata


def validate_target_identity(cache_dir, aero_checkpoint):
    """核对缓存与冻结表征/成本定义是否匹配，不重新生成目标，也不加载旧 Flow。"""
    # 元数据记录缓存生成时的权重哈希、代价配置与样本身份，用于发现拿错数据的情况。
    metadata = read_full_v2_metadata(cache_dir)
    if file_sha256(aero_checkpoint) != metadata["checkpoint_sha256"]:
        raise ValueError("AERO checkpoint differs from frozen Target V2 representation")
    # 不能只验证 checkpoint：代价权重/坐标尺度的改变也会让旧 target 失去含义。
    for key, value in metadata["cost_configuration"]["configuration"].items():
        if cfg[key] != value:
            raise ValueError(f"Target V2 configuration mismatch: {key}")
    return {"aero_checkpoint_sha256": metadata["checkpoint_sha256"],
            "target_v2_generation_fingerprint_sha256": metadata["generation_fingerprint_sha256"],
            "target_v2_manifest_sha256": metadata["manifest_sha256"]}


def epoch_indices(size, seed, epoch, offset=0):
    """由 epoch 独立确定排列；resume 只需保存已消费 offset，不受 worker 预取影响。"""
    if not 0 <= offset <= size:
        raise ValueError("Invalid epoch sample offset")
    # 每个 epoch 用 seed+epoch 生成自己的排列；offset 截掉已经训练过的样本。
    # 因此续训不依赖 DataLoader 内部队列此时预取到了哪里。
    return torch.randperm(size, generator=torch.Generator().manual_seed(seed + epoch))[offset:].tolist()


class AeroFlowData:
    """完整训练数据 + 固定诊断子集；训练 shuffle 由 epoch_indices 统一负责。

    单条样本经 DataLoader 后：depth [B,1,96,160]，state [B,9]（机体系 v/a/goal），
    position [B,3]、rotation [B,3,3]（机体到世界）、map_id [B,3]（环境/场景/局部索引），
    flow_target_params [B,15,8,9]，weights/mask [B,15,8]，primitive_valid [B,15]。
    mask 标记缓存填充项，不是无碰撞标签；真实候选安全成本在训练中另算。
    """
    def __init__(self, configuration):
        self.configuration = configuration
        self.identity = validate_target_identity(
            configuration.path("cache_dir"), configuration.path("aero_checkpoint"))
        # train_loader 遍历完整 train split；fixed_datasets 只用于固定子集诊断。
        self.train_dataset = FullTargetV2Dataset("train", configuration.path("cache_dir"))
        self.val_dataset = FullTargetV2Dataset("val", configuration.path("cache_dir"))
        # FullTargetV2Dataset 每次读取验证 observation fingerprint；同一图像若速度/目标
        # 重新随机生成，就不再对应原缓存，所以这里固定原 observation_seed。
        # k_eval 控制实际评估候选数，不重新生成这份清单或覆盖已有噪声文件。
        directory = configuration.path("diagnostic_dir")
        manifest_path, noise_path = directory / "diagnostic_manifest.json", directory / "diagnostic_noise.pt"
        # manifest 负责“评估哪些观测、按什么顺序”，noise.pt 负责“对这些观测用哪些噪声”。
        # 两者缺一不可；删除 outputs 下这个诊断目录会导致训练初始化失败。
        self.manifest = json.loads(manifest_path.read_text())
        source_k = self.manifest.get("K_eval")
        if isinstance(source_k, bool) or not isinstance(source_k, int) or source_k < 1:
            raise ValueError("Invalid source diagnostic K")
        if file_sha256(noise_path) != self.manifest.get("diagnostic_noise_sha256"):
            raise ValueError("Fixed diagnostic noise SHA mismatch")
        # 先留在 CPU，验证到对应 batch 时才搬到 GPU；weights_only 只接受受限数据类型。
        self.noises = torch.load(noise_path, map_location="cpu", weights_only=True)
        self.identity.update(diagnostic_manifest_sha256=file_sha256(manifest_path),
                             diagnostic_noise_sha256=file_sha256(noise_path))
        self.fixed_datasets = {}
        for split, base, count in (("train", self.train_dataset, 400), ("val", self.val_dataset, 200)):
            # 固定样本顺序和固定 noise 按行配对，不可对诊断 DataLoader 再 shuffle。
            rows = self.manifest[split]["samples"]
            if len(rows) != count or len({row["sample_id"] for row in rows}) != count:
                raise ValueError(f"Invalid fixed {split} diagnostic observations")
            if self.noises[split].shape != (count, 15, source_k, 9):
                raise ValueError(f"Invalid fixed {split} diagnostic noise shape")
            # index 是底层完整数据集中的索引；sample_id/指纹用于核实该索引仍对应同一观测。
            for row in rows:
                identity = base.identity(int(row["index"]))
                if any(identity[key] != row[key] for key in identity):
                    raise ValueError(f"Diagnostic observation mismatch: {row['sample_id']}")
            self.fixed_datasets[split] = Subset(base, [int(row["index"]) for row in rows])
            # 只改变内存中的评估候选数；仍验证原文件 SHA，不写回噪声文件。
            source = self.noises[split]
            if configuration.k_eval <= source_k:
                # K 较小时保留原噪声前缀，例如 K=4 与 K=8 的前四条噪声完全一致。
                # contiguous 将切片整理为连续内存，不重新抽噪声。
                self.noises[split] = source[:, :, :configuration.k_eval].contiguous()
            else:
                slots = [source]
                for slot in range(source_k, configuration.k_eval):
                    # 每个新 slot 单独固定种子，因此请求 K=16 不会改变 K=9 时已有的第九条噪声。
                    generator = torch.Generator().manual_seed(10712 + 2 * slot + (split == "val"))
                    slots.append(torch.randn(count, 15, 1, 9, generator=generator, dtype=source.dtype))
                self.noises[split] = torch.cat(slots, dim=2)
        if configuration.k_eval != source_k:
            self.identity["diagnostic_sampling"] = {
                "version": "prefix-slot-seed-v1", "k_eval": configuration.k_eval,
            }

    def train_loader(self, epoch, offset=0):
        """恢复同一轮的完整排列，再跳过已消费样本，worker 预取不改变恢复位置。"""
        c = self.configuration
        indices = epoch_indices(len(self.train_dataset), c.seed, epoch, offset)
        return self.loader(Subset(self.train_dataset, indices), seed=c.seed + epoch)

    def loader(self, dataset, seed=0):
        """只搬运 CPU 样本，CUDA 传输在 trainer；num_workers=0 适合逐样本断点调试。"""
        c = self.configuration
        # shuffle=False 不代表训练不打乱：训练排列已由 train_loader 的 Subset 指定。
        # drop_last=False 保留最后一个不足 batch_size 的 batch，避免漏样本。
        return DataLoader(dataset, batch_size=c.batch_size, shuffle=False,
                          num_workers=c.num_workers, pin_memory=c.device.startswith("cuda"),
                          drop_last=False, generator=torch.Generator().manual_seed(seed))
