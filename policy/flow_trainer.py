"""旧 Phase 7 纯 FM 工具；MeanFlow 仅复用 sample_flow_targets 和 batch_to_device。

文件中 flow_matching_loss 的时间方向为噪声到数据，不能替代 MeanFlow 的 identity 公式。
名字含 flow 的目标抽样函数只是按缓存权重取样，不运行任何 Teacher 网络。
"""

import hashlib
import json
import warnings
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from config.config import cfg
from policy.flow_checkpoint import load_aero_checkpoint
from policy.flow_targets import masked_diversity, read_metadata
from policy.yopo_dataset import YOPODataset


def sample_flow_targets(params, weights, valid_mask, primitive_valid, generator=None):
    """AERO-Flow 复用：从每个有效 primitive 的 R 个缓存目标中按权重抽一个 x1。

    输入 params [B,15,R,9]、weights/mask [B,15,R]；输出 [B,15,1,9]。
    无效 primitive 填零只是形状占位，后续 loss 必须按 primitive_valid 排除。
    MeanFlow 把返回值当作数据端 a；之后另取 epsilon 构造 (1-t)*a+t*epsilon。
    """
    if params.ndim != 4 or params.shape[1] != 15 or params.shape[-1] != 9:
        raise ValueError('target_params must be [B,15,R,9]')
    if weights.shape != params.shape[:-1] or valid_mask.shape != weights.shape:
        raise ValueError('Target weights/mask shape mismatch')
    if primitive_valid.shape != params.shape[:2] or not torch.equal(primitive_valid, valid_mask.any(-1)):
        raise ValueError('Primitive validity mismatch')
    if (not torch.isfinite(weights).all() or (weights < 0).any()
            or (weights[~valid_mask] != 0).any()
            or not torch.allclose(weights.sum(-1), primitive_valid.to(weights.dtype), atol=1e-6)):
        raise ValueError('Invalid target sampling weights')
    # 先把 [B,15] 展成一维，便于只对有目标的 primitive 做多项分布抽样。
    flat_valid = primitive_valid.flatten()
    sampled = params.new_zeros(params.shape[0] * 15, 9)
    if flat_valid.any():
        eligible = weights.reshape(-1, weights.shape[-1])[flat_valid]
        # 每行权重是一个离散概率分布：有 R 个缓存目标，但 FM 本次只抽其中一个 x1。
        # 这里的 1 与 Student 的 k_train 无关；R 也不是部署噪声数量。
        indices = torch.multinomial(eligible, 1, generator=generator)
        targets = params.reshape(-1, params.shape[2], 9)[flat_valid]
        # gather 按刚抽出的目标下标取九维参数；expand 让同一个下标应用于九个分量。
        sampled[flat_valid] = targets.gather(1, indices[..., None].expand(-1, -1, 9))[:, 0]
    return sampled.reshape(params.shape[0], 15, 1, 9)


def flow_matching_loss(head, condition, batch, generator=None):
    """Return None for all-invalid batches; no artificial zero loss/optimizer step.

    新 Teacher 也直接复用此纯 FM 函数：x0~N(0,I)，t~U(0,1)，
    xt=(1-t)*x0+t*x1，监督 dx/dt=x1-x0；先平均 9D，再平均有效 primitive。
    generator 由 trainer 独立管理；此函数不调用 backward/optimizer.step。
    """
    valid = batch['flow_primitive_valid']
    x1 = sample_flow_targets(batch['flow_target_params'], batch['flow_target_weights'],
                             batch['flow_target_valid_mask'], valid, generator)
    if not valid.any():
        warnings.warn('No valid Flow primitives in batch; skipping optimizer step', RuntimeWarning)
        return None, {'x1': x1}
    # x0 是九维标准高斯起点；噪声存在于终端参数空间，不是给输入深度图加噪。
    x0 = torch.randn(x1.shape, dtype=x1.dtype, device=x1.device, generator=generator)
    # t 的最后一维为 1，广播到九个参数分量；每个有效 primitive 可取不同的流时间。
    t = torch.rand((*x1.shape[:-1], 1), dtype=x1.dtype, device=x1.device, generator=generator)
    # 连接噪声和目标的直线路径：t=0 时为 x0，t=1 时为 x1。
    xt = (1 - t) * x0 + t * x1
    # 网络学习这条路径在参数空间的速度 x1-x0，不是直接回归终端 x1。
    prediction = head(xt, t, condition)
    # 先平均 K=1 和 D=9，再通过 valid 掩码平均有效 primitive，填充目标不参与损失。
    per_primitive = (prediction - (x1 - x0)).square().mean(dim=(-1, -2))
    loss = per_primitive[valid].mean()
    if not torch.isfinite(loss):
        raise FloatingPointError('Non-finite Flow Matching loss')
    return loss, dict(x1=x1, x0=x0, t=t, xt=xt, v_pred=prediction,
                      per_primitive_loss=per_primitive)


def freeze_for_flow_training(model):
    if not cfg['flow']['freeze_backbone']:
        raise ValueError('Phase 7 requires flow.freeze_backbone=true')
    model.requires_grad_(False)
    model.flow_head.requires_grad_(True)
    # eval also freezes BatchNorm running statistics; only the head is trained.
    model.eval()
    model.flow_head.train()
    frozen = [n for n, p in model.named_parameters() if not p.requires_grad]
    trainable = [n for n, p in model.named_parameters() if p.requires_grad]
    report = dict(frozen_parameters=frozen, trainable_parameters=trainable,
                  total_parameter_count=sum(p.numel() for p in model.parameters()),
                  trainable_parameter_count=sum(p.numel() for p in model.parameters() if p.requires_grad))
    print('Frozen modules/parameters: image_backbone, state_backbone, fusion_moe, yopo_head, candidate_cost_head')
    print('Trainable modules: flow_head (PrimitiveFlowGenerator)')
    print('Trainable parameters:', trainable)
    print('Total parameter count:', report['total_parameter_count'])
    print('Trainable parameter count:', report['trainable_parameter_count'])
    return report


def batch_to_device(batch, device):
    return {k: v.to(device) if isinstance(v, torch.Tensor) else v for k, v in batch.items()}


class FlowMatchingTrainer:
    def __init__(self, checkpoint, cache_dir, run_dir, batch_size=2, learning_rate=None):
        torch.set_num_threads(2)
        torch.manual_seed(0)
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.run_dir = Path(run_dir)
        self.run_dir.mkdir(parents=True, exist_ok=False)
        metadata = read_metadata(cache_dir)
        if hashlib.sha256(Path(checkpoint).read_bytes()).hexdigest() != metadata['checkpoint_sha256']:
            raise ValueError('Training AERO checkpoint differs from target-builder checkpoint')
        self.model = load_aero_checkpoint(checkpoint, self.device, True)
        report = freeze_for_flow_training(self.model)
        with (self.run_dir / 'parameters.json').open('w') as stream:
            json.dump(report, stream, indent=2)
        self.optimizer = torch.optim.Adam(self.model.flow_head.parameters(),
                                          lr=cfg['flow']['learning_rate'] if learning_rate is None else learning_rate)
        datasets = []
        for split, mode in (('train', 'train'), ('val', 'valid')):
            count = len(metadata.get('splits', {}).get(split, []))
            if not count:
                raise FileNotFoundError(f'Flow cache has no {split} manifest')
            dataset = YOPODataset(mode, max_samples_train=count, max_samples_valid=count,
                                  sample_seed=cfg['flow_target']['observation_seed'],
                                  use_flow_matching=True, flow_cache_dir=cache_dir)
            if [dataset.sample_id(i) for i in range(len(dataset))] != metadata['splits'][split]:
                raise ValueError(f'Flow {split} manifest does not match dataset subset')
            datasets.append(dataset)
        self.train_loader = DataLoader(datasets[0], batch_size=batch_size, shuffle=True,
                                       generator=torch.Generator().manual_seed(0))
        self.val_loader = DataLoader(datasets[1], batch_size=batch_size, shuffle=False)
        self.fixed_batch = batch_to_device(next(iter(self.val_loader)), self.device)
        self.noise = torch.randn(len(self.fixed_batch['depth']), 15, 8, 9,
                                 generator=torch.Generator().manual_seed(123)).to(self.device)
        torch.save(self.noise.cpu(), self.run_dir / 'validation_noise.pt')
        with (self.run_dir / 'validation_samples.json').open('w') as stream:
            json.dump(self.fixed_batch['sample_id'], stream)
        self.shapes_written = False

    def condition(self, batch):
        with torch.no_grad():
            return self.model.extract_condition(batch['depth'], batch['state'])

    def train_batch(self, batch):
        self.optimizer.zero_grad(set_to_none=True)
        condition = self.condition(batch)
        loss, intermediates = flow_matching_loss(self.model.flow_head, condition, batch)
        if loss is None:
            return None
        if not self.shapes_written:
            shapes = {key: list(batch[key].shape) for key in ('depth', 'state', 'flow_target_params',
                       'flow_target_weights', 'flow_target_valid_mask', 'flow_primitive_valid')}
            shapes.update({key: list(value.shape) for key, value in intermediates.items()})
            shapes.update(condition=list(condition.shape), L_FM=list(loss.shape))
            with (self.run_dir / 'batch_shapes.json').open('w') as stream:
                json.dump(shapes, stream, indent=2)
            print('Flow training batch shapes:', shapes)
            self.shapes_written = True
        loss.backward()
        gradients = [p.grad for p in self.model.flow_head.parameters() if p.grad is not None]
        if not gradients or not all(torch.isfinite(g).all() for g in gradients):
            raise FloatingPointError('Missing or non-finite Flow gradients')
        self.optimizer.step()
        return loss.item()

    @torch.no_grad()
    def validate(self):
        generator = torch.Generator(device=self.device).manual_seed(1234)
        weighted_loss, count = 0., 0
        for batch in self.val_loader:
            batch = batch_to_device(batch, self.device)
            loss, _ = flow_matching_loss(self.model.flow_head, self.condition(batch), batch, generator)
            n = int(batch['flow_primitive_valid'].sum())
            if loss is not None:
                weighted_loss += loss.item() * n
                count += n
        return weighted_loss / count if count else None

    @torch.no_grad()
    def diagnostics(self):
        batch = self.fixed_batch
        raw = self.model.flow_head.sample(self.condition(batch), 8, cfg['flow']['num_steps'], self.noise)
        samples = raw.clamp(-1, 1)
        physical = self.model.state_transform.pred_to_endstate_flow(samples)
        mask = torch.ones(samples.shape[:-1], dtype=torch.bool, device=self.device)
        target_mask = batch['flow_target_valid_mask']
        nearest = torch.cdist(samples, batch['flow_target_params']).masked_fill(~target_mask[..., None, :], float('inf')).amin(-1)
        valid = batch['flow_primitive_valid']
        return {'target/valid_primitive_ratio': valid.float().mean().item(),
                'target/mean_valid_target_count': target_mask.sum(-1).float().mean().item(),
                'target/diversity': masked_diversity(batch['flow_target_descriptor'], target_mask),
                'flow/sample_diversity': masked_diversity(physical[..., :3], mask),
                'flow/sample_std': samples.std(dim=2, unbiased=False).mean().item(),
                'flow/clamp_ratio': (samples.abs() >= .999).float().mean().item(),
                'flow/nearest_target_distance': nearest[valid].mean().item() if valid.any() else None}

    def train(self, epochs=3, max_steps=10):
        if epochs < 1 or max_steps < 1:
            raise ValueError('Smoke epochs/max_steps must be positive')
        with (self.run_dir / 'metrics.jsonl').open('w') as stream:
            initial = dict(epoch=0, **{'val/fm_loss': self.validate()}, **self.diagnostics())
            stream.write(json.dumps(initial, allow_nan=False) + '\n')
            print(initial)
            for epoch in range(1, epochs + 1):
                total, count, skipped = 0., 0, 0
                for step, batch in enumerate(self.train_loader):
                    if step >= max_steps:
                        break
                    batch = batch_to_device(batch, self.device)
                    loss = self.train_batch(batch)
                    if loss is None:
                        skipped += 1
                        continue
                    n = int(batch['flow_primitive_valid'].sum())
                    total += loss * n
                    count += n
                record = dict(epoch=epoch, skipped_batches=skipped,
                              **{'train/fm_loss': total / count if count else None,
                                 'val/fm_loss': self.validate()}, **self.diagnostics())
                stream.write(json.dumps(record, allow_nan=False) + '\n')
                stream.flush()
                print(record, flush=True)
        torch.save({'flow_head': self.model.flow_head.state_dict(), 'optimizer': self.optimizer.state_dict(),
                    'epochs': epochs}, self.run_dir / 'flow_smoke.pt')


def run_flow_training(args):
    if not args.aero_checkpoint:
        raise ValueError('--aero_checkpoint is required for Phase 7 Flow training')
    trainer = FlowMatchingTrainer(args.aero_checkpoint, args.flow_cache_dir, args.flow_run_dir,
                                   args.flow_batch_size)
    trainer.train(args.flow_epochs, args.flow_max_steps)
