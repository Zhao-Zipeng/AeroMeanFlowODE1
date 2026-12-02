"""Alternating joint fine-tuning of the frozen-AERO Flow and CostHead.

This is deliberately not a single summed objective.  The two modules share
candidate data, but their optimization graphs are isolated:

* Flow update: ``L_FM + lambda_plan * true planning cost``.
* CostHead update: safety-aware candidate regression/ranking on detached Flow
  candidates.

AERO, Target V2 and the ESDF implementation remain read-only.  This phase is
intended to test whether Flow candidate generation and candidate ranking can
co-adapt without allowing CostHead prediction errors to backpropagate through
the multi-step Flow integration.
"""

# 阅读约定：
# B 表示 batch size，15 表示固定的 primitive 数量，K 表示每个 primitive 的候选数，
# 9 表示归一化终端状态参数（位置 3 维、速度 3 维、加速度 3 维）。
# 本文件中的“联合训练”是同一 batch 上依次执行两次独立更新，不是把两个 loss 相加。

import argparse
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import torch

from eval.safety_cost_metrics import summarize_safety_predictions
from loss.loss_function import YOPOLoss
from policy.candidate_cost_training import (
    safety_aware_candidate_cost_objective,
)
from policy.flow_checkpoint import load_aero_checkpoint
from policy.flow_planning import (
    canonical_true_planning_cost,
    detached_softmin_planning_loss,
    sample_flow_candidates_differentiable,
)
from policy.flow_trainer import batch_to_device, flow_matching_loss
from policy.flow_v2_dataset import FullTargetV2Dataset, file_sha256
from train_candidate_cost import (
    cache_diagnostic_observations,
    load_phase8_best,
    prepare_fixed_diagnostic,
)
from train_candidate_cost_safety import evaluate_fixed_split
from train_flow_v2 import atomic_json, module_state, tensor_state_sha256
from train_flow_v2_full import (
    cache_inventory,
    cuda_hardware,
    epoch_loader,
    progress_after_batch,
    read_phase7_10b_diagnostics,
    verify_diagnostic_rows,
)
from train_flow_v2_plan import safe_torch_load


# 写入 checkpoint 的阶段标识，用于恢复时阻止加载错误阶段的权重。
PHASE = '12-alternating-flow-cost'
# Flow 初始化权重必须来自 Phase 8。
PHASE8 = '8-weak-planning-refinement'
# CostHead 可以从普通候选代价训练或安全感知训练的 checkpoint 初始化。
SUPPORTED_COST_PHASES = {
    '9-candidate-cost-learning',
    '11-safety-aware-candidate-cost',
}


def require_cuda():
    # 该阶段依赖真实 ESDF 代价计算和大批量候选采样，不允许静默退回 CPU。
    if not torch.cuda.is_available() or torch.cuda.device_count() < 1:
        raise RuntimeError('Phase 12 requires a real CUDA GPU; CPU fallback is forbidden')


def freeze_aero_train_flow_cost(model):
    """Freeze AERO while allowing the two downstream modules to alternate."""
    # 先冻结整个组合模型，再只打开两个需要交替训练的 head，避免漏冻参数。
    model.requires_grad_(False)
    model.flow_head.requires_grad_(True)
    model.candidate_cost_head.requires_grad_(True)
    # AERO 主干保持 eval，确保 BatchNorm 等运行时状态也不会随训练漂移。
    model.eval()
    # 两个可训练 head 单独切回 train mode。
    model.flow_head.train()
    model.candidate_cost_head.train()
    # 显式核对 requires_grad 边界，若存在意外解冻或漏解冻则立即报错。
    trainable = [name for name, p in model.named_parameters() if p.requires_grad]
    expected = [name for name, p in model.named_parameters()
                if name.startswith(('flow_head.', 'candidate_cost_head.'))]
    if set(trainable) != set(expected):
        raise RuntimeError('Phase 12 trainable parameter boundary is invalid')
    return {
        'total_parameter_count': sum(p.numel() for p in model.parameters()),
        'trainable_parameter_count': sum(p.numel() for p in model.parameters() if p.requires_grad),
        'trainable_parameters': trainable,
        'frozen_modules': ['image_backbone', 'state_backbone', 'fusion_moe', 'yopo_head'],
        'trainable_modules': ['flow_head', 'candidate_cost_head'],
    }


def save_checkpoint(path, model, flow_optimizer, cost_optimizer, identity,
                    configuration, progress, fm_generator, plan_generator,
                    candidate_generator):
    # path 是输出路径；identity/configuration 用于恢复一致性检查；progress 保存数据游标。
    # 三个 generator 分别控制 FM、规划候选和 CostHead 候选的随机序列。
    torch.save({
        'phase': PHASE,
        'flow_head': model.flow_head.state_dict(),
        'candidate_cost_head': model.candidate_cost_head.state_dict(),
        'flow_optimizer': flow_optimizer.state_dict(),
        'cost_optimizer': cost_optimizer.state_dict(),
        'identity': identity,
        'configuration': configuration,
        'progress': progress,
        'fm_generator_state': fm_generator.get_state(),
        'plan_generator_state': plan_generator.get_state(),
        'candidate_generator_state': candidate_generator.get_state(),
    }, path)
    return file_sha256(path)


def load_checkpoint(path, model, flow_optimizer, cost_optimizer, fm_generator,
                    plan_generator, candidate_generator, identity, configuration):
    # 恢复前验证阶段、数据身份和超参数，防止不同实验之间错误续训。
    state = safe_torch_load(path)
    if state.get('phase') != PHASE:
        raise ValueError('Joint checkpoint phase mismatch')
    if state.get('identity') != identity:
        raise ValueError('Joint checkpoint identity mismatch')
    if state.get('configuration') != configuration:
        raise ValueError('Joint checkpoint configuration mismatch')
    # strict=True 要求参数名和形状完全匹配。
    model.flow_head.load_state_dict(state['flow_head'], strict=True)
    model.candidate_cost_head.load_state_dict(state['candidate_cost_head'], strict=True)
    flow_optimizer.load_state_dict(state['flow_optimizer'])
    cost_optimizer.load_state_dict(state['cost_optimizer'])
    fm_generator.set_state(state['fm_generator_state'])
    plan_generator.set_state(state['plan_generator_state'])
    candidate_generator.set_state(state['candidate_generator_state'])
    return state


def optimizer_to(optimizer, device):
    # torch.load 后 Adam 的动量 tensor 可能仍在 CPU，需要显式迁移到训练设备。
    for values in optimizer.state.values():
        for key, value in values.items():
            if torch.is_tensor(value):
                values[key] = value.to(device)


def immutable_aero_state(model):
    """Return only AERO tensors, excluding both alternating trainable heads."""
    # 该状态仅用于训练前后哈希审计，不参与 forward。
    return {
        name: value for name, value in model.state_dict().items()
        if not name.startswith(('flow_head.', 'candidate_cost_head.'))
    }


def load_cost_source(path, model, expected_flow_sha):
    # CostHead 必须对应同一份 Phase 8 Flow，否则候选分布的语义可能不匹配。
    state = safe_torch_load(path)
    if state.get('phase') not in SUPPORTED_COST_PHASES:
        raise ValueError(f'Cost checkpoint must be one of {sorted(SUPPORTED_COST_PHASES)}')
    expected = state.get('identity', {}).get('source_flow_state_sha256')
    if expected is not None and expected != expected_flow_sha:
        raise ValueError('CostHead source Flow state does not match Phase 8 Flow')
    model.candidate_cost_head.load_state_dict(state['candidate_cost_head'], strict=True)
    return state


def planning_batch(batch):
    # 真实规划代价只需要位姿、动力学状态和地图编号。
    return {key: batch[key] for key in ('position', 'rotation', 'state', 'map_id')}


def flow_update(model, batch, flow_optimizer, fm_generator, plan_generator,
                objective, lambda_plan, tau_plan, k_plan, num_steps):
    """Update Flow only; CostHead is absent from this graph."""
    # 参数：fm_generator 控制 FM 抽样；plan_generator 控制规划候选噪声；
    # objective 是 YOPOLoss；lambda_plan 是规划损失权重；tau_plan 是 SoftMin 温度；
    # k_plan 是每个 primitive 的规划候选数；num_steps 是 Flow Euler 积分步数。
    # 本函数只清空和更新 Flow，CostHead 不在这张计算图中。
    flow_optimizer.zero_grad(set_to_none=True)
    with torch.no_grad():
        # 冻结 AERO 提取条件特征，condition 形状为 [B, 73, 3, 5]。
        condition = model.extract_condition(batch['depth'], batch['state'])
    # Target V2 只用于 Flow Matching，不作为 CostHead 的代价标签。
    target_batch = {
        key: batch[key] for key in (
            'flow_target_params', 'flow_target_weights',
            'flow_target_valid_mask', 'flow_primitive_valid')
    }
    # 按 teacher weight 为每个有效 primitive 抽取一个 x1，监督 Flow 速度场。
    fm, fm_details = flow_matching_loss(
        model.flow_head, condition, target_batch, fm_generator)
    # 若整批没有有效 primitive，则不执行本批的两次 optimizer step。
    if fm is None:
        return None
    # 可微生成 [B, 15, k_plan, 9] 候选，四步积分链保留在计算图中。
    raw = sample_flow_candidates_differentiable(
        model.flow_head, condition, k_plan, num_steps, generator=plan_generator)
    # 将 9 维参数变成物理轨迹终端状态，计算 safe、smooth、goal 真实代价。
    true_cost = canonical_true_planning_cost(
        model, objective, raw, planning_batch(batch))
    # SoftMin 权重 detach，但真实 cost 不 detach，所以 L_plan 仍能回传到 Flow。
    plan, plan_details = detached_softmin_planning_loss(
        true_cost['total'], true_cost['valid_candidates'],
        batch['flow_primitive_valid'], tau_plan)
    # Flow 的总目标。这里没有 CostHead loss。
    loss = fm + lambda_plan * plan
    if not torch.isfinite(loss):
        raise FloatingPointError('Non-finite Flow alternating loss')
    # AERO condition 已断图，backward 只会产生 Flow Head 梯度。
    loss.backward()
    # inf 表示不实际裁剪，只检查梯度是否出现 NaN/Inf。
    grad_norm = torch.nn.utils.clip_grad_norm_(
        model.flow_head.parameters(), float('inf'), error_if_nonfinite=True).item()
    flow_optimizer.step()
    return {
        'L_FLOW': float(loss.item()),
        'L_FM': float(fm.item()),
        'L_plan': float(plan.item()),
        'flow_grad_norm': float(grad_norm),
        'valid_candidate_ratio': float(plan_details['valid_candidate_ratio']),
        'valid_primitive_ratio': float(plan_details['valid_primitive_ratio']),
    }


def cost_update(model, batch, cost_optimizer, candidate_generator, k_train, num_steps,
                objective, lambda_rank, tau_rank, lambda_components,
                lambda_safety_rank, tau_safety_rank):
    """Update CostHead only on detached candidates and detached true labels."""
    # 参数：candidate_generator 控制候选噪声；k_train 是每个 primitive 的候选数；
    # lambda_rank/tau_rank 控制总成本排序；lambda_components 控制成本分量回归；
    # lambda_safety_rank/tau_safety_rank 控制安全成本排序。
    # 本函数只清空和更新 CostHead。
    cost_optimizer.zero_grad(set_to_none=True)
    with torch.no_grad():
        # 这里发生在 flow_optimizer.step() 之后，因此使用的是刚更新过的 Flow。
        condition = model.extract_condition(batch['depth'], batch['state'])
        # noise 和 raw 的形状均为 [B, 15, k_train, 9]。
        noise = torch.randn(
            condition.shape[0], 15, k_train, 9, device=condition.device,
            dtype=condition.dtype, generator=candidate_generator)
        raw = model.flow_head.sample(condition, k_train, num_steps, noise=noise)
        # 在线计算当前 Flow 候选的真实规划代价，作为 CostHead 监督标签。
        labels = canonical_true_planning_cost(
            model, objective, raw, planning_batch(batch))
        # condition、候选和真实标签全部 detach，CostHead 误差不能回传到 Flow/AERO/ESDF。
        supervision = {
            # [B, 73, 3, 5] 转成与 primitive 对齐的 [B, 15, 73]。
            'condition_tokens': condition.flatten(2).transpose(1, 2).detach(),
            # candidates: [B, 15, k_train, 9]。
            'candidates': labels['projected_candidates'].detach(),
            # true_total 和每个 component: [B, 15, k_train]。
            'true_total': labels['total'].detach(),
            'true_components': {
                name: value.detach() for name, value in labels['components'].items()
            },
            # 屏蔽无效候选，避免其进入回归和排序损失。
            'valid_candidates': labels['valid_candidates'].detach(),
        }
    # 总成本回归 + 总排序 + 三分量回归 + 安全排序。
    loss, details = safety_aware_candidate_cost_objective(
        model.candidate_cost_head, supervision,
        lambda_rank, tau_rank, lambda_components,
        lambda_safety_rank, tau_safety_rank)
    if not torch.isfinite(loss):
        raise FloatingPointError('Non-finite CostHead alternating loss')
    # supervision 已完全断图，因此 backward 只产生 CostHead 梯度。
    loss.backward()
    # 同样只做非有限梯度检查，不实际裁剪。
    grad_norm = torch.nn.utils.clip_grad_norm_(
        model.candidate_cost_head.parameters(), float('inf'),
        error_if_nonfinite=True).item()
    cost_optimizer.step()
    return {
        'L_COST': float(loss.item()),
        'L_cost_reg': float(details['L_cost'].item()),
        'L_rank': float(details['L_rank'].item()),
        'L_components': float(details['L_components'].item()),
        'L_safety_rank': float(details['L_safety_rank'].item()),
        'cost_grad_norm': float(grad_norm),
        'valid_candidate_ratio': float(details['valid_candidate_ratio']),
    }


@torch.no_grad()
def fixed_joint_diagnostics(model, cached_splits, device, batch_size):
    # 固定 observation 和固定噪声评估当前 Flow/CostHead，全程不更新参数。
    model.eval()
    result = {split: evaluate_fixed_split(model, cached, device, batch_size)
              for split, cached in cached_splits.items()}
    model.flow_head.train()
    model.candidate_cost_head.train()
    return result


def selection_values(metrics):
    # checkpoint 只根据 val split 选择，train split 只用于观察拟合情况。
    total = metrics['val']['total']['global']
    safety = metrics['val']['safety']['global']
    return {
        # regret = CostHead 选中候选的真实成本 - 候选集合 oracle 最低真实成本。
        'mean_regret': total['selection']['selection_regret']['mean'],
        'p90_regret': total['selection']['selection_regret']['p90'],
        'mean_safety_gap': total['components']['safe']['selected_minus_oracle']['mean'],
        'p90_safety_gap': total['components']['safe']['selected_minus_oracle']['p90'],
        'pure_safety_regret': safety['deployed_selection']['safety_regret']['mean'],
        # CostHead 选中候选优于 deterministic AERO 的 observation 比例。
        'better_than_aero': total['selection']['fraction_selected_better_than_AERO'],
    }


def selection_key(values, baseline, tolerance):
    # 先满足 mean regret gate，再依次比较安全 gap、总 regret 和 better-than-AERO。
    violation = max(0.0, values['mean_regret'] - baseline['mean_regret'] - tolerance)
    return (violation > 1e-6, violation, values['mean_safety_gap'],
            values['mean_regret'], values['p90_safety_gap'], values['p90_regret'],
            -values['better_than_aero'])


def better_key(candidate, best):
    # 带 1e-6 容差的字典序比较，返回 candidate 是否优于当前 best。
    if best is None:
        return True
    for left, right in zip(candidate, best):
        if isinstance(left, bool):
            if left != right:
                return not left
        elif left < right - 1e-6:
            return True
        elif left > right + 1e-6:
            return False
    return False


def write_logs(output_dir, identity, configuration, training, diagnostics, audit=None):
    # 原子写入日志，避免训练中断时留下不完整 JSON。
    atomic_json(output_dir / 'training_log.json', {
        'phase': PHASE, 'identity': identity, 'configuration': configuration,
        'audit': audit, 'training_records': training, 'diagnostic_records': diagnostics,
    })


def train(args):
    # 1. 检查设备、固定超参数和启动模式。
    require_cuda()
    if args.device.startswith('cpu'):
        raise ValueError('Phase 12 forbids CPU execution')
    if args.k_plan != 4 or args.k_train != 4 or args.k_eval != 8 or args.num_steps != 4:
        raise ValueError('Phase 12 locks K_plan=4, K_train=4, K_eval=8, num_steps=4')
    if args.batch_size not in (32, 64) or args.epochs < 1:
        raise ValueError('Use batch size 32/64 and at least one epoch')
    if args.resume and args.fresh:
        raise ValueError('--resume and --fresh are mutually exclusive')
    # 固定全局随机种子和 CUDA 设备。
    device = torch.device(args.device)
    torch.cuda.set_device(device)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)

    # fresh 禁止覆盖已有目录；resume 要求原输出目录存在。
    output_dir = Path(args.output_dir)
    if args.resume:
        if not output_dir.is_dir():
            raise FileNotFoundError(output_dir)
    elif output_dir.exists():
        raise FileExistsError(f'Output directory exists: {output_dir}')

    # 2. 加载只读 Target V2，并保存训练前 cache 清单用于结束审计。
    cache_before = cache_inventory(args.cache_dir)
    train_dataset = FullTargetV2Dataset('train', args.cache_dir, verify_manifest=True)
    val_dataset = FullTargetV2Dataset('val', args.cache_dir, verify_manifest=False)
    metadata = train_dataset.metadata
    # 当前 AERO 必须与生成 Target V2 时使用的 checkpoint 完全一致。
    if file_sha256(args.aero_checkpoint) != metadata['checkpoint_sha256']:
        raise ValueError('AERO checkpoint differs from frozen Target V2 builder')

    # 3. 依次加载冻结 AERO、Phase 8 Flow 和 Phase 9/11 CostHead。
    model = load_aero_checkpoint(args.aero_checkpoint, device, use_flow_matching=True)
    phase8_state, phase8_summary, flow_source_sha = load_phase8_best(
        args.flow_checkpoint, args.phase8_summary, model)
    cost_source = load_cost_source(args.cost_checkpoint, model, flow_source_sha)
    # 设置 requires_grad 边界，并保存三个部分训练前的参数哈希。
    parameter_audit = freeze_aero_train_flow_cost(model)
    frozen_before = tensor_state_sha256(immutable_aero_state(model))
    flow_before = tensor_state_sha256(module_state(model, 'flow_head.', True))
    cost_before = tensor_state_sha256(model.candidate_cost_head.state_dict())

    # 4. 收集训练集涉及的地图，构建真实轨迹代价 YOPOLoss。
    map_keys = {(int(environment), int(scene))
                for environment, scene, _ in train_dataset.base.index}
    objective = YOPOLoss(map_keys=map_keys)

    # 5. 读取固定诊断 observation manifest 和噪声，保证不同 update 可直接比较。
    manifest, fixed_noise, diagnostic_source = read_phase7_10b_diagnostics(
        args.phase7_10b_output)
    # 将 manifest 样本身份严格映射回当前 train/val dataset 下标。
    diagnostic_indices = {
        'train': verify_diagnostic_rows(train_dataset, manifest['train']['samples']),
        'val': verify_diagnostic_rows(val_dataset, manifest['val']['samples']),
    }
    # 把少量诊断 observation 缓存在内存中，减少反复读取磁盘。
    fixed_observations = {
        split: cache_diagnostic_observations(
            model, train_dataset if split == 'train' else val_dataset,
            diagnostic_indices[split], args.diagnostic_batch_size, device)
        for split in ('train', 'val')
    }
    # identity 绑定 AERO、Target V2、Flow、CostHead 和诊断来源。
    identity = {
        'aero_checkpoint_sha256': metadata['checkpoint_sha256'],
        'target_v2_manifest_sha256': metadata['manifest_sha256'],
        'target_v2_generation_fingerprint_sha256': metadata['generation_fingerprint_sha256'],
        'source_phase8_checkpoint': str(Path(args.flow_checkpoint).resolve()),
        'source_phase8_checkpoint_sha256': file_sha256(args.flow_checkpoint),
        'source_flow_state_sha256': flow_source_sha,
        'source_phase8_identity': phase8_summary['identity'],
        'source_cost_checkpoint': str(Path(args.cost_checkpoint).resolve()),
        'source_cost_checkpoint_sha256': file_sha256(args.cost_checkpoint),
        'source_cost_phase': cost_source['phase'],
        'diagnostic_source': diagnostic_source,
    }
    # configuration 保存本次训练所有关键超参数，resume 时必须完全相同。
    configuration = {
        'device': str(device), 'epochs': args.epochs, 'batch_size': args.batch_size,
        'steps_per_epoch': len(train_dataset) // args.batch_size,
        'full_total_updates': (len(train_dataset) // args.batch_size) * args.epochs,
        'total_updates': min(
            (len(train_dataset) // args.batch_size) * args.epochs,
            args.max_updates if args.max_updates > 0 else
            (len(train_dataset) // args.batch_size) * args.epochs),
        'objective': 'alternating: Flow=(L_FM+lambda_plan*L_plan), CostHead=safety-aware loss',
        'flow_learning_rate': args.flow_learning_rate,
        'cost_learning_rate': args.cost_learning_rate,
        'lambda_plan': args.lambda_plan, 'tau_plan': args.tau_plan,
        'lambda_rank': args.lambda_rank, 'tau_rank': args.tau_rank,
        'lambda_components': args.lambda_components,
        'lambda_safety_rank': args.lambda_safety_rank,
        'tau_safety_rank': args.tau_safety_rank,
        'k_plan': args.k_plan, 'k_train': args.k_train, 'k_eval': args.k_eval,
        'euler_steps': args.num_steps, 'gradient_isolation': True,
        'aero_trained': False, 'target_v2_modified': False,
        'checkpoint_selection': 'minimize safety gap subject to mean regret gate',
        'max_total_regret_increase': args.max_total_regret_increase,
    }
    # 6. 两个 Adam 管理互不重叠的参数集合。
    flow_optimizer = torch.optim.Adam(model.flow_head.parameters(), lr=args.flow_learning_rate)
    cost_optimizer = torch.optim.Adam(model.candidate_cost_head.parameters(), lr=args.cost_learning_rate)
    # 三条随机流彼此独立，分别服务 FM、Flow 规划和 CostHead 候选。
    fm_generator = torch.Generator(device=device).manual_seed(args.fm_seed)
    plan_generator = torch.Generator(device=device).manual_seed(args.plan_seed)
    candidate_generator = torch.Generator(device=device).manual_seed(args.candidate_seed)

    # 7. update 表示一对 Flow/Cost step；progress 还保存精确的数据恢复位置。
    progress = {'update': 0, 'samples_consumed': 0, 'next_epoch': 1, 'next_sample_offset': 0}
    training, diagnostics = [], []
    if args.resume:
        # 同时恢复两个 head、两个 optimizer、三条随机流和数据游标。
        state = load_checkpoint(
            args.resume, model, flow_optimizer, cost_optimizer, fm_generator,
            plan_generator, candidate_generator, identity, configuration)
        optimizer_to(flow_optimizer, device)
        optimizer_to(cost_optimizer, device)
        progress = state['progress']
        # 丢弃日志中晚于恢复 checkpoint 的记录。
        previous = json.loads((output_dir / 'training_log.json').read_text())
        training = [row for row in previous.get('training_records', [])
                    if row['update'] <= progress['update']]
        diagnostics = [row for row in previous.get('diagnostic_records', [])
                       if row['update'] <= progress['update']]
    else:
        output_dir.mkdir(parents=True, exist_ok=False)

    # 8. observation 和噪声保持固定，但每次都用当前 Flow 重新生成诊断候选。
    def refresh_fixed_diagnostics():
        """Regenerate fixed-noise candidates so metrics track the current Flow."""
        return {
            split: prepare_fixed_diagnostic(
                model, objective, fixed_observations[split], fixed_noise[split],
                device, args.planning_diagnostic_batch_size, args.num_steps)
            for split in ('train', 'val')
        }

    # update 0 指标是 checkpoint regret gate 的基线。
    baseline_metrics = fixed_joint_diagnostics(
        model, refresh_fixed_diagnostics(), device, args.diagnostic_batch_size)
    baseline = selection_values(baseline_metrics)
    best_key = None
    best_update = 0
    start_time = time.time()

    def diagnose(update, epoch):
        # 评估当前联合模型，并按 selection key 决定是否覆盖 joint_best.pt。
        nonlocal best_key, best_update
        metrics = fixed_joint_diagnostics(
            model, refresh_fixed_diagnostics(), device, args.diagnostic_batch_size)
        values = selection_values(metrics)
        key = selection_key(values, baseline, args.max_total_regret_increase)
        is_best = better_key(key, best_key)
        if is_best:
            # 保存两套 head、optimizer、随机状态和精确训练进度。
            best_key = key
            best_update = update
            save_checkpoint(
                output_dir / 'joint_best.pt', model, flow_optimizer, cost_optimizer,
                identity, configuration, progress, fm_generator, plan_generator,
                candidate_generator)
        diagnostics.append({
            'update': update, 'epoch': epoch,
            'samples_consumed': progress['samples_consumed'],
            'elapsed_seconds': time.time() - start_time,
            'train': metrics['train'], 'val': metrics['val'],
            'selection_values': values, 'selection_key': list(key),
            'is_best': is_best,
        })
        return values

    # fresh run 首先记录 update 0 基准；resume 已有记录时不重复写入。
    if not diagnostics:
        diagnose(0, 0)

    # 9. 主循环：同一个 batch 先执行 Flow step，再执行 CostHead step。
    update = int(progress['update'])
    samples_consumed = int(progress['samples_consumed'])
    first_epoch = int(progress['next_epoch'])
    stop_training = False
    for epoch in range(first_epoch, args.epochs + 1):
        if stop_training:
            break
        # resume 的首个 epoch 从 checkpoint 保存的 offset 继续。
        offset = int(progress['next_sample_offset']) if epoch == first_epoch else 0
        # epoch_loader 使用确定性排列，seed、epoch 和 offset 共同保证精确续训。
        loader = epoch_loader(train_dataset, epoch, offset, args.batch_size,
                              args.num_workers, args.seed)
        for batch in loader:
            # 将该批所有 tensor 搬到当前 CUDA device。
            batch = batch_to_device(batch, device)
            # 第一步：Target V2 FM + 弱真实规划代价，只更新 Flow。
            flow_details = flow_update(
                model, batch, flow_optimizer, fm_generator, plan_generator,
                objective, args.lambda_plan, args.tau_plan, args.k_plan, args.num_steps)
            # 全批没有有效 primitive 时跳过，不增加 update。
            if flow_details is None:
                continue
            # 第二步：使用刚更新的 Flow 重新生成候选，只更新 CostHead。
            cost_details = cost_update(
                model, batch, cost_optimizer, candidate_generator, args.k_train,
                args.num_steps, objective, args.lambda_rank, args.tau_rank,
                args.lambda_components, args.lambda_safety_rank,
                args.tau_safety_rank)
            # 一次 Flow optimizer.step 加一次 Cost optimizer.step 记为一个 update。
            update += 1
            samples_consumed += len(batch['depth'])
            # 保存下一批的 epoch/offset，供周期 checkpoint 恢复。
            progress = progress_after_batch(
                epoch, offset, len(batch['depth']), len(train_dataset),
                update, samples_consumed)
            offset += len(batch['depth'])
            # 每个 update 记录两路 loss、梯度范数、有效候选率和耗时。
            record = {
                'epoch': epoch, 'update': update,
                'samples_consumed': samples_consumed,
                'flow': flow_details, 'cost': cost_details,
                'finite': all(math.isfinite(value) for value in
                              (flow_details['L_FLOW'], cost_details['L_COST'])),
                'elapsed_seconds': time.time() - start_time,
            }
            if not record['finite']:
                raise FloatingPointError('Non-finite alternating training record')
            training.append(record)
            # 达到完整 epoch 预算或 max_updates 调试上限时结束。
            final_update = update == configuration['total_updates']
            # 默认每 2500 updates 做固定诊断，最终 update 必做一次。
            if update % args.diagnostic_interval == 0 or final_update:
                values = diagnose(update, epoch)
                print(json.dumps({
                    'epoch': epoch, 'update': update,
                    'L_FLOW': flow_details['L_FLOW'], 'L_COST': cost_details['L_COST'],
                    'val_mean_regret': values['mean_regret'],
                    'val_mean_safety_gap': values['mean_safety_gap'],
                    'best_update': best_update,
                }, allow_nan=False), flush=True)
            # 周期 checkpoint 用于恢复，不代表验证指标最优。
            if update % args.checkpoint_interval == 0:
                save_checkpoint(
                    output_dir / f'joint_{update:06d}.pt', model, flow_optimizer,
                    cost_optimizer, identity, configuration, progress,
                    fm_generator, plan_generator, candidate_generator)
            # 定期把内存记录写入 training_log.json。
            if update % args.log_interval == 0 or final_update:
                write_logs(output_dir, identity, configuration, training, diagnostics)
            if final_update:
                stop_training = True
                break

    # 10. 训练后审计：两个 head 必须变化，冻结 AERO 和 Target V2 必须不变。
    flow_after = tensor_state_sha256(module_state(model, 'flow_head.', True))
    cost_after = tensor_state_sha256(model.candidate_cost_head.state_dict())
    frozen_after = tensor_state_sha256(immutable_aero_state(model))
    cache_after = cache_inventory(args.cache_dir)
    audit = {
        'actual_updates': update, 'samples_consumed': samples_consumed,
        'flow_state_changed': flow_after != flow_source_sha,
        'cost_state_changed': cost_after != cost_before,
        'aero_flow_frozen_state_unchanged': frozen_before == frozen_after,
        'target_v2_read_only': cache_before == cache_after,
        'nan_inf_updates': sum(not row['finite'] for row in training),
    }
    # 训练必须精确消费预定预算，禁止静默提前结束。
    expected_updates = configuration['total_updates']
    expected_samples = (len(train_dataset) * args.epochs
                        if args.max_updates <= 0 else samples_consumed)
    if update != expected_updates or samples_consumed != expected_samples:
        raise RuntimeError('Phase 12 did not consume the exact training budget')
    if not all(audit[key] for key in (
            'flow_state_changed', 'cost_state_changed',
            'aero_flow_frozen_state_unchanged', 'target_v2_read_only')):
        raise RuntimeError(f'Phase 12 audit failed: {audit}')
    if audit['nan_inf_updates'] != 0:
        raise RuntimeError(f'Phase 12 encountered non-finite updates: {audit}')
    # joint_final 是最后一步权重；它不一定优于诊断规则选出的 joint_best。
    final_path = output_dir / 'joint_final.pt'
    save_checkpoint(final_path, model, flow_optimizer, cost_optimizer, identity,
                    configuration, progress, fm_generator, plan_generator,
                    candidate_generator)
    # 保存本次运行的来源、配置、最佳 update、参数哈希和审计结果。
    summary = {
        'phase': PHASE, 'identity': identity, 'configuration': configuration,
        'hardware': cuda_hardware(device), 'parameter_audit': parameter_audit,
        'baseline_val': baseline, 'best_update': best_update,
        'best_selection_key': list(best_key), 'training_audit': audit,
        'source_flow_state_sha256': flow_source_sha,
        'final_flow_state_sha256': flow_after,
        'source_cost_state_sha256': cost_before,
        'final_cost_state_sha256': cost_after,
        'elapsed_seconds': time.time() - start_time,
    }
    write_logs(output_dir, identity, configuration, training, diagnostics, audit)
    atomic_json(output_dir / 'run_summary.json', summary)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)

    # ---------- 权重与数据来源 ----------
    # 冻结 AERO 权重，必须与构建 Target V2 时记录的 checkpoint 一致。
    parser.add_argument('--aero-checkpoint', default='saved/YopoDROMoE_27/epoch150.pth')
    # Phase 8 的 Flow Head 初始化权重。
    parser.add_argument('--flow-checkpoint', default='outputs/flow_phase8_plan/flow_plan_best.pt')
    # Phase 8 运行摘要，用来核验 Flow 来源身份。
    parser.add_argument('--phase8-summary', default='outputs/flow_phase8_plan/run_summary.json')
    # Phase 9/11 的 CostHead 初始化权重，默认是安全感知版本。
    parser.add_argument('--cost-checkpoint', default='outputs/flow_phase11_safety_cost/safety_cost_best.pt')
    # 固定诊断 observation 和固定噪声所在目录。
    parser.add_argument('--phase7-10b-output', default='outputs/flow_phase7_10B')
    # 完整 Target V2 train/val cache，本训练只读。
    parser.add_argument('--cache-dir', default='flow_targets_v2_full')
    # checkpoint、训练日志和运行摘要的输出目录。
    parser.add_argument('--output-dir', default='outputs/flow_phase12_joint')

    # ---------- 设备与训练预算 ----------
    # 训练 GPU，程序禁止使用 CPU。
    parser.add_argument('--device', default='cuda:0')
    # observation batch size，只允许 32 或 64。
    parser.add_argument('--batch-size', type=int, default=64, choices=(32, 64))
    # 完整遍历训练集的轮数。
    parser.add_argument('--epochs', type=int, default=3)
    # 调试 update 上限；0 表示消费完整 epochs 预算。
    parser.add_argument('--max-updates', type=int, default=0,
                        help='debug cap; 0 consumes the full epoch budget')

    # ---------- 两个独立 optimizer ----------
    # Flow Head Adam 学习率。
    parser.add_argument('--flow-learning-rate', type=float, default=3e-4)
    # Candidate CostHead Adam 学习率。
    parser.add_argument('--cost-learning-rate', type=float, default=1e-4)

    # ---------- Flow loss ----------
    # L_FLOW = L_FM + lambda_plan * L_plan 中的规划项权重。
    parser.add_argument('--lambda-plan', type=float, default=.01)
    # 规划候选 detached SoftMin 温度，越小越集中于低成本候选。
    parser.add_argument('--tau-plan', type=float, default=.2)

    # ---------- CostHead loss ----------
    # 总成本 listwise 排序损失权重与温度。
    parser.add_argument('--lambda-rank', type=float, default=.1)
    parser.add_argument('--tau-rank', type=float, default=.2)
    # safe、smooth、goal 三个分量回归损失权重。
    parser.add_argument('--lambda-components', type=float, default=.5)
    # 安全成本 listwise 排序损失权重与温度。
    parser.add_argument('--lambda-safety-rank', type=float, default=.2)
    parser.add_argument('--tau-safety-rank', type=float, default=.2)
    # checkpoint 的 mean-regret gate 容差，0 表示不允许比 update 0 更差。
    parser.add_argument('--max-total-regret-increase', type=float, default=0.)

    # ---------- 候选数和积分步数 ----------
    # Flow 规划正则、CostHead 训练、诊断各自每个 primitive 的候选数量。
    parser.add_argument('--k-plan', type=int, default=4)
    parser.add_argument('--k-train', type=int, default=4)
    parser.add_argument('--k-eval', type=int, default=8)
    # Flow 从 t=0 到 t=1 的 Euler 积分步数。
    parser.add_argument('--num-steps', type=int, default=4)

    # ---------- 数据加载和输出频率 ----------
    # 训练 DataLoader 的后台 worker 数。
    parser.add_argument('--num-workers', type=int, default=4)
    # CostHead 评估和 Flow 真实规划诊断各自使用的 batch size。
    parser.add_argument('--diagnostic-batch-size', type=int, default=64)
    parser.add_argument('--planning-diagnostic-batch-size', type=int, default=16)
    # 完整诊断、周期 checkpoint 和 JSON 日志的 update 间隔。
    parser.add_argument('--diagnostic-interval', type=int, default=2500)
    parser.add_argument('--checkpoint-interval', type=int, default=5000)
    parser.add_argument('--log-interval', type=int, default=500)

    # ---------- 可复现随机种子 ----------
    # 全局/数据排列、FM 抽样、Flow 规划候选、CostHead 候选四条随机序列。
    parser.add_argument('--seed', type=int, default=1210)
    parser.add_argument('--fm-seed', type=int, default=1211)
    parser.add_argument('--plan-seed', type=int, default=1212)
    parser.add_argument('--candidate-seed', type=int, default=1213)

    # ---------- 启动模式 ----------
    # resume 从 Phase 12 checkpoint 精确恢复；fresh 启动新训练且禁止覆盖目录。
    parser.add_argument('--resume', default=None)
    parser.add_argument('--fresh', action='store_true')
    return parser.parse_args()

    


if __name__ == '__main__':
    # 脚本入口：解析 CLI 参数后执行训练。
    train(parse_args())
