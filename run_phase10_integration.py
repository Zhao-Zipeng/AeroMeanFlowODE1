"""Phase 10 GPU-only offline generate-then-select integration evaluation."""

import argparse
import json
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Subset

from eval.flow_integration_metrics import summarize_integration_policies
from eval.online_latency import benchmark_online_pipeline
from loss.loss_function import YOPOLoss
from policy.flow_checkpoint import load_aero_checkpoint
from policy.flow_planning import canonical_true_planning_cost
from policy.flow_trainer import batch_to_device
from policy.flow_v2_dataset import FullTargetV2Dataset, file_sha256
from policy.generate_then_select import (POLICY_A, POLICY_B, POLICY_C, POLICY_NAMES,
                                         freeze_for_generate_then_select,
                                         sample_and_score_candidates)
from train_candidate_cost import cache_diagnostic_observations, load_phase8_best
from train_flow_v2 import atomic_json, tensor_state_sha256
from train_flow_v2_full import (cache_inventory, cuda_hardware,
                                read_phase7_10b_diagnostics,
                                verify_diagnostic_rows)
from train_flow_v2_plan import safe_torch_load


PHASE = '10-offline-generate-then-select'
SOURCE_COST_PHASE = '9-candidate-cost-learning'
ENVIRONMENT_NAMES = {'0': 'cave', '1': 'forest', '2': 'pillar', '3': 'wall'}


def require_phase10_cuda():
    if not torch.cuda.is_available() or torch.cuda.device_count() < 1:
        raise RuntimeError(
            'Phase 10 formal integration requires a real CUDA GPU; CPU formal '
            'evaluation and latency fallback are forbidden. Run on the RTX 5090.')


def load_phase9_best(checkpoint, run_summary, training_log, model,
                     expected_flow_sha, expected_flow_checkpoint_sha):
    """Load and prove the Phase 9 selection-regret best CostHead."""
    checkpoint = Path(checkpoint)
    summary = json.loads(Path(run_summary).read_text())
    log = json.loads(Path(training_log).read_text())
    state = safe_torch_load(checkpoint)
    if summary.get('phase') != SOURCE_COST_PHASE or state.get('phase') != SOURCE_COST_PHASE:
        raise ValueError('Phase 10 requires a formal Phase 9 CandidateCostHead checkpoint')
    if state.get('identity') != summary.get('identity'):
        raise ValueError('Phase 9 checkpoint identity differs from run_summary.json')
    if state.get('configuration') != summary.get('configuration'):
        raise ValueError('Phase 9 checkpoint configuration differs from run_summary.json')
    identity = state['identity']
    configuration = state['configuration']
    audit = summary.get('training_audit', {})
    if (identity.get('source_flow_state_sha256') != expected_flow_sha
            or identity.get('source_flow_checkpoint_sha256') != expected_flow_checkpoint_sha):
        raise ValueError('Phase 9 CostHead was not trained against the selected Phase 8 Flow')
    if (configuration.get('K_eval') != 8 or configuration.get('euler_steps') != 4
            or configuration.get('flow_trained') is not False
            or configuration.get('AERO_trained') is not False):
        raise ValueError('Unexpected Phase 9 source configuration')
    if not all(audit.get(key) for key in (
            'flow_state_unchanged', 'non_cost_head_state_unchanged',
            'cost_head_state_changed', 'full_target_v2_read_only',
            'checkpoint_roundtrip_exact')):
        raise ValueError('Phase 9 source failed its immutability or round-trip audit')
    best_records = [row for row in log.get('validation_records', []) if row.get('is_best')]
    if not best_records:
        raise ValueError('Phase 9 training log has no best validation record')
    best = best_records[-1]
    if state.get('progress', {}).get('update') != best.get('update') or best.get('update') != 27000:
        raise ValueError('Phase 10 requires the Phase 9 best checkpoint at update 27000')
    if best.get('best_checkpoint_selection_key') != summary.get('best_val_selection_key'):
        raise ValueError('Phase 9 best selection key differs from run summary')
    model.candidate_cost_head.load_state_dict(state['candidate_cost_head'], strict=True)
    loaded_sha = tensor_state_sha256(model.candidate_cost_head.state_dict())
    if loaded_sha != tensor_state_sha256(state['candidate_cost_head']):
        raise RuntimeError('CandidateCostHead state changed while loading')
    return state, summary, loaded_sha, best


def _concatenate_decisions(blocks):
    return {
        policy: {key: torch.cat(values) for key, values in fields.items()}
        for policy, fields in blocks.items()
    }


@torch.no_grad()
def prepare_online_decisions(model, cached, noise, device, batch_size,
                             num_steps=4):
    """Generate, score, and select before any privileged evaluator exists."""
    tensors = {'raw_candidates': [], 'projected_candidates': [], 'predicted_cost': []}
    decisions = {
        policy: {key: [] for key in (
            'flow_index', 'aero_index', 'uses_flow', 'uses_aero_fallback',
            'selection_available', 'eligible_candidates')}
        for policy in POLICY_NAMES
    }
    model.eval()
    for start in range(0, len(cached['condition']), batch_size):
        end = min(start + batch_size, len(cached['condition']))
        result = sample_and_score_candidates(
            model, cached['condition'][start:end].to(device),
            cached['aero_scores'][start:end].to(device),
            noise[start:end].to(device), 8, num_steps)
        tensors['raw_candidates'].append(result['raw_candidates'].cpu())
        tensors['projected_candidates'].append(result['projected_candidates'].cpu())
        tensors['predicted_cost'].append(result['prediction']['total_pred_cost'].cpu())
        for policy, decision in result['decisions'].items():
            for key, value in decision.items():
                decisions[policy][key].append(value.cpu())
    online = {key: torch.cat(values) for key, values in tensors.items()}
    online['decisions'] = _concatenate_decisions(decisions)
    if any(value.requires_grad for value in tensors['raw_candidates']
           + tensors['projected_candidates'] + tensors['predicted_cost']):
        raise RuntimeError('Phase 10 online inference retained an autograd graph')
    return online


def _planning_batch(cached, start, end, device):
    return {key: cached[key][start:end].to(device)
            for key in ('position', 'rotation', 'state', 'map_id')}


@torch.no_grad()
def evaluate_privileged_true_cost(model, objective, cached, online, device,
                                  batch_size):
    """Evaluate already-selected policies; this function cannot change decisions."""
    blocks = {
        'flow_total': [], 'aero_total': [], 'valid_candidates': [],
        'flow_components': {'safe': [], 'smooth': [], 'goal': []},
        'aero_components': {'safe': [], 'smooth': [], 'goal': []},
    }
    nonfinite_count = 0
    for start in range(0, len(cached['condition']), batch_size):
        end = min(start + batch_size, len(cached['condition']))
        planning_batch = _planning_batch(cached, start, end, device)
        flow = canonical_true_planning_cost(
            model, objective, online['raw_candidates'][start:end].to(device),
            planning_batch)
        aero = canonical_true_planning_cost(
            model, objective, cached['aero_params'][start:end].to(device),
            planning_batch)
        blocks['flow_total'].append(flow['total'].cpu())
        blocks['aero_total'].append(aero['total'].cpu())
        blocks['valid_candidates'].append(flow['valid_candidates'].cpu())
        for name in blocks['flow_components']:
            blocks['flow_components'][name].append(flow['components'][name].cpu())
            blocks['aero_components'][name].append(aero['components'][name].cpu())
        nonfinite_count += flow['nonfinite_count'] + aero['nonfinite_count']
    return {
        'true_costs': {
            'total': torch.cat(blocks['flow_total']),
            'components': {name: torch.cat(values)
                           for name, values in blocks['flow_components'].items()},
        },
        'aero_costs': {
            'total': torch.cat(blocks['aero_total']),
            'components': {name: torch.cat(values)
                           for name, values in blocks['aero_components'].items()},
        },
        'valid_candidates': torch.cat(blocks['valid_candidates']),
        'nan_inf_count': nonfinite_count,
    }


def _global_policy_comparison(metrics):
    global_metrics = metrics['global']
    comparison = {'policies': global_metrics, 'deltas_vs_policy_a': {}}
    baseline = global_metrics[POLICY_A]
    for name in (POLICY_B, POLICY_C):
        current = global_metrics[name]
        comparison['deltas_vs_policy_a'][name] = {
            'mean_selected_true_cost': current['selection']['J_selected_true']['mean']
            - baseline['selection']['J_selected_true']['mean'],
            'mean_selection_regret': current['selection']['selection_regret']['mean']
            - baseline['selection']['selection_regret']['mean'],
            'mean_safety_gap': current['components']['safe']['selected_minus_oracle']['mean']
            - baseline['components']['safe']['selected_minus_oracle']['mean'],
            'mean_gain_vs_AERO': current['selection']['gain_vs_AERO']['mean']
            - baseline['selection']['gain_vs_AERO']['mean'],
            'selected_candidate_any_OOR': current['boundary'][
                'selected_raw_candidate_any_out_of_range_ratio']
            - baseline['boundary']['selected_raw_candidate_any_out_of_range_ratio'],
        }
    return comparison


def _phase9_policy_a_audit(metrics, phase9_selection_metrics,
                           expected_identity, expected_configuration):
    payload = json.loads(Path(phase9_selection_metrics).read_text())
    if (payload.get('phase') != SOURCE_COST_PHASE
            or payload.get('identity') != expected_identity
            or payload.get('configuration') != expected_configuration):
        raise ValueError('Phase 9 selection metrics do not match the loaded CostHead run')
    records = payload['records']
    source = next(row for row in records if row['update'] == 27000)
    checks = {}
    fields = {
        'selected_true_cost': ('selection', 'J_selected_true', 'mean'),
        'oracle_true_cost': ('selection', 'J_oracle', 'mean'),
        'mean_regret': ('selection', 'selection_regret', 'mean'),
        'median_regret': ('selection', 'selection_regret', 'median'),
        'p90_regret': ('selection', 'selection_regret', 'p90'),
        'mean_gain': ('selection', 'gain_vs_AERO', 'mean'),
        'selected_safety': ('components', 'safe', 'selected_true', 'mean'),
        'selected_candidate_any_oor': (
            'boundary', 'selected_raw_candidate_any_out_of_range_ratio'),
    }
    for split in ('train', 'val'):
        actual = metrics[split]['global'][POLICY_A]
        expected = source[split]['global']
        split_checks = {}
        for name, path in fields.items():
            left, right = actual, expected
            for key in path:
                left, right = left[key], right[key]
            split_checks[name] = {'phase10': left, 'phase9': right,
                                  'absolute_difference': abs(left - right)}
            if abs(left - right) > 1e-6:
                raise RuntimeError(f'Phase 10 Policy A no longer reproduces Phase 9 {split}/{name}')
        checks[split] = split_checks
    return {'tolerance': 1e-6, 'exact_semantics_verified': True, 'checks': checks}


def _fmt(value):
    return 'n/a' if value is None else f'{value:.6f}'


def write_formal_report(path, summary, metrics, latency):
    val = metrics['val']
    a, b, c = (val['global'][name] for name in POLICY_NAMES)
    a_regret = a['selection']['selection_regret']['mean']
    b_regret = b['selection']['selection_regret']['mean']
    c_regret = c['selection']['selection_regret']['mean']
    a_safety = a['components']['safe']['selected_minus_oracle']['mean']
    b_safety = b['components']['safe']['selected_minus_oracle']['mean']
    c_safety = c['components']['safe']['selected_minus_oracle']['mean']
    safety_drop = (a_safety - c_safety) / max(abs(a_safety), 1e-6)
    safety_share = abs(c_safety) / max(abs(c_regret), 1e-6)
    fallback = c['fallback']['fraction_using_aero_fallback']
    p95 = latency['stages']['total_generate_then_select']['p95_ms']
    safety_dominant = c_safety > .05 and safety_share > .5
    latency_20hz = p95 < 50
    latency_50hz = p95 < 20
    environment_regret = {
        ENVIRONMENT_NAMES[environment]: policies[POLICY_C]['selection']
        ['selection_regret']['mean']
        for environment, policies in val['by_environment'].items()
    }
    weakest_environments = sorted(
        environment_regret, key=environment_regret.get, reverse=True)[:2]
    cave_forest_weak = set(weakest_environments) == {'cave', 'forest'}
    recommend_sim = (c_regret < a_regret and safety_drop >= .25
                     and c['selection']['gain_vs_AERO']['mean'] > 0
                     and latency_20hz and not safety_dominant)

    policy_rows = []
    for label, policy in (('A: CostHead', a), ('B: + OOR reject', b),
                          ('C: + fallback', c)):
        s = policy['selection']
        policy_rows.append(
            f"| {label} | {_fmt(s['J_selected_true']['mean'])} | {_fmt(s['J_selected_true']['median'])} | "
            f"{_fmt(s['J_oracle']['mean'])} | {_fmt(s['J_AERO_selected_true']['mean'])} | "
            f"{_fmt(s['selection_regret']['mean'])} | {_fmt(s['selection_regret']['median'])} | "
            f"{_fmt(s['selection_regret']['p90'])} | {_fmt(s['gain_vs_AERO']['mean'])} | "
            f"{_fmt(s['gain_vs_AERO']['median'])} | "
            f"{100*s['fraction_selected_better_than_AERO']:.2f}% | "
            f"{_fmt(s['oracle_gap_recovery']['median'])} |")
    environment_rows = []
    for environment, policies in val['by_environment'].items():
        for label, name in (('A', POLICY_A), ('B', POLICY_B), ('C', POLICY_C)):
            policy = policies[name]
            environment_rows.append(
                f"| {ENVIRONMENT_NAMES[environment]} | {label} | "
                f"{_fmt(policy['selection']['J_selected_true']['mean'])} | "
                f"{_fmt(policy['selection']['selection_regret']['mean'])} | "
                f"{_fmt(policy['selection']['gain_vs_AERO']['mean'])} | "
                f"{100*policy['selection']['fraction_selected_better_than_AERO']:.2f}% | "
                f"{_fmt(policy['components']['safe']['selected_true']['mean'])} | "
                f"{100*policy['fallback']['fraction_using_aero_fallback']:.2f}% | "
                f"{100*policy['boundary']['candidate_rejection_ratio']:.2f}% |")
    latency_rows = [
        f"| {name} | {values['mean_ms']:.3f} | {values['p50_ms']:.3f} | {values['p95_ms']:.3f} |"
        for name, values in latency['stages'].items()
    ]
    lines = [
        '# Flow Phase 10: Offline Generate-then-Select Integration', '',
        '## 结论', '',
        f"Policy A mean selection regret 为 `{a_regret:.6f}`；Policy B 为 `{b_regret:.6f}`；"
        f"默认 Policy C 为 `{c_regret:.6f}`。OOR reject 对 regret 的变化为 "
        f"`{b_regret-a_regret:+.6f}`，对 safety gap 的变化为 `{b_safety-a_safety:+.6f}`。",
        '',
        f"Policy C 的 AERO fallback ratio 为 `{100*fallback:.4f}%`，mean gain vs AERO 为 "
        f"`{c['selection']['gain_vs_AERO']['mean']:.6f}`。Total online latency P95 为 "
        f"`{p95:.3f} ms`。",
        '',
        ('建议进入闭环 simulation 验证。' if recommend_sim else
         '暂不建议直接进入闭环 simulation/ROS；先处理报告中识别的 safety 或性能 gate。'),
        '', '## A. Integrity', '',
        f"- Flow checkpoint：`{summary['identity']['flow_checkpoint']}`。",
        f"- CostHead checkpoint：`{summary['identity']['cost_checkpoint']}`。",
        f"- 全部 `{summary['parameter_audit']['total_parameter_count']}` 个参数冻结，trainable count 为 `0`。",
        '- Selection 在 ESDF/YOPOLoss 构造前完成；privileged true cost 仅在决策保存后计算。',
        f"- Model SHA before/after 一致：`{summary['audit']['model_state_unchanged']}`。",
        f"- Target V2 read-only：`{summary['audit']['target_v2_read_only']}`；NaN/Inf：`{summary['audit']['nan_inf_count']}`。",
        f"- Policy A 复现 Phase 9 best metrics：`{summary['audit']['phase9_policy_a_reproduced']}`。",
        '', '## B. Policy Comparison', '',
        '| Policy | Selected mean | Selected median | Oracle mean | AERO mean | Mean regret | Median regret | P90 regret | Mean gain | Median gain | Better than AERO | Median recovery |',
        '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|', *policy_rows, '',
        f"Flow oracle mean true cost 为 `{_fmt(c['selection']['J_oracle']['mean'])}`，"
        f"deterministic AERO mean true cost 为 `{_fmt(c['selection']['J_AERO_selected_true']['mean'])}`。",
        '', '## C. Safety Gate', '',
        '| Policy | Selected J_safe | Oracle J_safe | Safety gap | Selected J_smooth | Selected J_goal |',
        '|---|---:|---:|---:|---:|---:|',
    ]
    for label, policy in (('A', a), ('B', b), ('C', c)):
        comp = policy['components']
        lines.append(
            f"| {label} | {_fmt(comp['safe']['selected_true']['mean'])} | "
            f"{_fmt(comp['safe']['oracle_true']['mean'])} | "
            f"{_fmt(comp['safe']['selected_minus_oracle']['mean'])} | "
            f"{_fmt(comp['smooth']['selected_true']['mean'])} | "
            f"{_fmt(comp['goal']['selected_true']['mean'])} |")
    lines.extend([
        '',
        f"Policy C safety gap 相对 Policy A 变化 `{100*safety_drop:+.2f}%`；其 safety gap 占 "
        f"total regret 绝对值的 `{100*safety_share:.2f}%`。"
        + (' Safety 仍明显主导剩余 selection error。' if safety_dominant else
           ' Safety 不再明显主导剩余 selection error。'),
        '', '## D. OOR and Fallback', '',
        f"- Pool candidate-any raw OOR：`{100*a['boundary']['pool_raw_candidate_any_out_of_range_ratio']:.3f}%`。",
        f"- Policy A selected candidate-any OOR：`{100*a['boundary']['selected_raw_candidate_any_out_of_range_ratio']:.3f}%`。",
        f"- Policy B selected candidate-any OOR：`{100*b['boundary']['selected_raw_candidate_any_out_of_range_ratio']:.3f}%`。",
        f"- Policy C selected candidate-any OOR：`{100*c['boundary']['selected_raw_candidate_any_out_of_range_ratio']:.3f}%`。",
        f"- Policy C uses Flow / AERO fallback：`{100*c['fallback']['fraction_using_flow']:.3f}% / {100*fallback:.3f}%`。",
        f"- Fallback observations 的 AERO true cost：`{_fmt(c['fallback']['fallback_AERO_true_cost']['mean'])}`；"
        f"Flow oracle potential：`{_fmt(c['fallback']['fallback_flow_oracle_potential']['mean'])}`。",
        '',
        '| Dimension | Policy A selected OOR | Policy B selected OOR | Policy C selected OOR |',
        '|---|---:|---:|---:|',
    ])
    dimensions = ('delta_yaw', 'delta_pitch', 'radius', 'vx', 'vy', 'vz',
                  'ax', 'ay', 'az')
    for index, dimension in enumerate(dimensions):
        lines.append(
            f"| {dimension} | {100*a['boundary']['selected_per_dimension_out_of_range_ratio'][index]:.3f}% | "
            f"{100*b['boundary']['selected_per_dimension_out_of_range_ratio'][index]:.3f}% | "
            f"{100*c['boundary']['selected_per_dimension_out_of_range_ratio'][index]:.3f}% |")
    lines.extend([
        '', '## E. Environment-Wise', '',
        '| Environment | Policy | Selected | Mean regret | Mean gain | Better than AERO | Selected J_safe | Fallback | OOR rejected |',
        '|---|---|---:|---:|---:|---:|---:|---:|---:|', *environment_rows, '',
        f"Policy C regret 最高的两个环境为 `{weakest_environments[0]}` 和 "
        f"`{weakest_environments[1]}`。因此 cave/forest "
        f"{'仍是主要弱点' if cave_forest_weak else '不再同时构成两个主要弱点'}。"
        '本轮不做 environment-specific tuning。',
        '', '## F. Online Latency', '',
        '| Stage | Mean ms | P50 ms | P95 ms |',
        '|---|---:|---:|---:|', *latency_rows, '',
        f"Total P95 对 20 Hz 的 50 ms budget：`{'PASS' if latency_20hz else 'FAIL'}`；"
        f"对 50 Hz 的 20 ms budget：`{'PASS' if latency_50hz else 'FAIL'}`。"
        ' ESDF true-cost evaluation 不包含在 latency 内。',
        '', '## G. Required Questions', '',
        f"1. **CostHead-only 性能？** Mean/median/P90 regret 为 `{a_regret:.6f} / "
        f"{a['selection']['selection_regret']['median']:.6f} / {a['selection']['selection_regret']['p90']:.6f}`。",
        f"2. **OOR reject 是否降低 regret？** {'是' if b_regret < a_regret else '否'}，变化 `{b_regret-a_regret:+.6f}`。",
        f"3. **OOR reject 是否降低 safety gap？** {'是' if b_safety < a_safety else '否'}，变化 `{b_safety-a_safety:+.6f}`。",
        f"4. **是否损失 Flow 对 AERO 的 gain？** Policy B gain 相对 A 变化 "
        f"`{b['selection']['gain_vs_AERO']['mean']-a['selection']['gain_vs_AERO']['mean']:+.6f}`。",
        f"5. **Fallback 频率？** `{100*fallback:.4f}%`。",
        f"6. **Policy C 是否优于 Policy A？** {'是' if c_regret < a_regret else '否'}，"
        f"mean regret 变化 `{c_regret-a_regret:+.6f}`。",
        f"7. **Cave/forest 是否仍是主要弱点？** {'是' if cave_forest_weak else '否'}；"
        f"Policy C regret 最高的是 `{weakest_environments[0]}`、`{weakest_environments[1]}`。",
        f"8. **Latency 是否可接受？** 20 Hz budget {'通过' if latency_20hz else '未通过'}，"
        f"50 Hz budget {'通过' if latency_50hz else '未通过'}；total P95 `{p95:.3f} ms`。",
        f"9. **是否仍有明显 safety error？** {'是' if safety_dominant else '否'}；"
        f"Policy C safety gap `{c_safety:.6f}`，占 regret `{100*safety_share:.2f}%`。",
        f"10. **是否需要 Safety-aware CandidateCostHead？** {'需要' if safety_dominant else '当前无明确需要'}。",
        f"11. **是否建议进入闭环 simulation / ROS？** "
        f"{'建议先进入闭环 simulation，仍不直接进入 ROS' if recommend_sim else '暂不建议；先满足 safety/performance gate'}。",
        '',
        '本阶段没有训练或修改任何网络，没有修改 Target V2、SafetyCost、Flow architecture 或 normalized 9D，没有使用 ESDF 参与 selection，也没有执行 git commit/push。',
    ])
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text('\n'.join(lines) + '\n')
    temporary.replace(path)


def run(args):
    require_phase10_cuda()
    if args.k_eval != 8 or args.num_steps != 4:
        raise ValueError('Phase 10 locks K_eval=8 and Euler steps=4')
    device = torch.device(args.device)
    if device.type != 'cuda':
        raise ValueError('Formal Phase 10 forbids CPU execution')
    torch.cuda.set_device(device)
    output_dir = Path(args.output_dir)
    report_path = Path(args.report)
    if output_dir.exists():
        raise FileExistsError(f'Phase 10 output directory already exists: {output_dir}')
    if report_path.exists():
        raise FileExistsError(f'Phase 10 formal report already exists: {report_path}')
    start_time = time.time()
    cache_before = cache_inventory(args.cache_dir)
    train_dataset = FullTargetV2Dataset('train', args.cache_dir, verify_manifest=True)
    val_dataset = FullTargetV2Dataset('val', args.cache_dir, verify_manifest=False)
    metadata = train_dataset.metadata
    if file_sha256(args.aero_checkpoint) != metadata['checkpoint_sha256']:
        raise ValueError('AERO checkpoint differs from frozen Target V2')

    model = load_aero_checkpoint(args.aero_checkpoint, device, use_flow_matching=True)
    flow_state, flow_summary, flow_sha = load_phase8_best(
        args.flow_checkpoint, args.phase8_summary, model)
    flow_checkpoint_sha = file_sha256(args.flow_checkpoint)
    cost_state, cost_summary, cost_sha, cost_best_record = load_phase9_best(
        args.cost_checkpoint, args.phase9_summary, args.phase9_training_log,
        model, flow_sha, flow_checkpoint_sha)
    parameter_audit = freeze_for_generate_then_select(model)
    model_before = tensor_state_sha256(model.state_dict())

    manifest, noises, diagnostic_source = read_phase7_10b_diagnostics(
        args.phase7_10b_output)
    indices = {
        'train': verify_diagnostic_rows(train_dataset, manifest['train']['samples']),
        'val': verify_diagnostic_rows(val_dataset, manifest['val']['samples']),
    }
    cached = {
        'train': cache_diagnostic_observations(
            model, train_dataset, indices['train'], args.diagnostic_batch_size, device),
        'val': cache_diagnostic_observations(
            model, val_dataset, indices['val'], args.diagnostic_batch_size, device),
    }
    for split in ('train', 'val'):
        expected = [row['sample_id'] for row in manifest[split]['samples']]
        if cached[split]['sample_id'] != expected:
            raise RuntimeError(f'{split} observations differ from fixed diagnostic order')

    # All online decisions are finalized before YOPOLoss constructs any ESDF map.
    online = {
        split: prepare_online_decisions(
            model, cached[split], noises[split], device,
            args.diagnostic_batch_size, args.num_steps)
        for split in ('train', 'val')
    }
    latency_loader = DataLoader(
        Subset(val_dataset, [indices['val'][0]]), batch_size=1, shuffle=False,
        num_workers=0)
    latency_batch = batch_to_device(next(iter(latency_loader)), device)
    latency = benchmark_online_pipeline(
        model, latency_batch['depth'], latency_batch['state'],
        noises['val'][:1].to(device), args.latency_warmup, args.latency_iterations)

    map_keys = {(int(environment), int(scene))
                for environment, scene, _ in train_dataset.base.index}
    objective = YOPOLoss(map_keys=map_keys)
    privileged = {
        split: evaluate_privileged_true_cost(
            model, objective, cached[split], online[split], device,
            args.planning_batch_size)
        for split in ('train', 'val')
    }
    metrics = {}
    for split in ('train', 'val'):
        values = privileged[split]
        metrics[split] = summarize_integration_policies(
            online[split]['decisions'], values['true_costs'], values['aero_costs'],
            cached[split]['aero_scores'], values['valid_candidates'],
            cached[split]['environment_id'], online[split]['raw_candidates'])
        metrics[split]['nan_inf_count'] += values['nan_inf_count']
    phase9_reproduction = _phase9_policy_a_audit(
        metrics, args.phase9_selection_metrics,
        cost_summary['identity'], cost_summary['configuration'])

    model_after = tensor_state_sha256(model.state_dict())
    cache_after = cache_inventory(args.cache_dir)
    audit = {
        'selection_completed_before_esdf_construction': True,
        'optimizer_created': False,
        'model_before_sha256': model_before,
        'model_after_sha256': model_after,
        'model_state_unchanged': model_before == model_after,
        'target_cache_before': cache_before,
        'target_cache_after': cache_after,
        'target_v2_read_only': cache_before == cache_after,
        'nan_inf_count': sum(metrics[split]['nan_inf_count'] for split in metrics),
        'phase9_policy_a_reproduced': phase9_reproduction['exact_semantics_verified'],
        'phase9_policy_a_reproduction': phase9_reproduction,
    }
    if not audit['model_state_unchanged'] or not audit['target_v2_read_only'] \
            or audit['nan_inf_count']:
        raise RuntimeError(f'Phase 10 integrity audit failed: {audit}')

    identity = {
        'aero_checkpoint': str(Path(args.aero_checkpoint).resolve()),
        'aero_checkpoint_sha256': file_sha256(args.aero_checkpoint),
        'flow_checkpoint': str(Path(args.flow_checkpoint).resolve()),
        'flow_checkpoint_sha256': flow_checkpoint_sha,
        'flow_state_sha256': flow_sha,
        'flow_phase': flow_state['phase'],
        'flow_update': flow_state['progress']['update'],
        'cost_checkpoint': str(Path(args.cost_checkpoint).resolve()),
        'cost_checkpoint_sha256': file_sha256(args.cost_checkpoint),
        'cost_head_state_sha256': cost_sha,
        'cost_phase': cost_state['phase'],
        'cost_update': cost_state['progress']['update'],
        'diagnostic_source': diagnostic_source,
        'target_v2_manifest_sha256': metadata['manifest_sha256'],
        'flow_run_identity': flow_summary['identity'],
        'cost_run_identity': cost_summary['identity'],
    }
    configuration = {
        'device': str(device), 'K_eval': args.k_eval,
        'candidates_per_observation': 15 * args.k_eval,
        'euler_steps': args.num_steps,
        'policies': list(POLICY_NAMES),
        'selection_scope': 'global 15x8',
        'raw_oor_rule': 'reject if any raw normalized dimension is outside [-1,1]',
        'fallback_rule': 'deterministic AERO only when no online-valid in-range Flow candidate exists',
        'selection_uses_esdf': False,
        'networks_trained': False,
    }
    summary = {
        'phase': PHASE, 'identity': identity, 'configuration': configuration,
        'hardware': cuda_hardware(device), 'parameter_audit': parameter_audit,
        'audit': audit,
        'source_best_selection_key': cost_best_record['best_checkpoint_selection_key'],
        'val_policy_comparison': _global_policy_comparison(metrics['val']),
        'elapsed_seconds': time.time() - start_time,
    }
    output_dir.mkdir(parents=True, exist_ok=False)
    atomic_json(output_dir / 'integration_metrics.json', {
        'phase': PHASE, 'identity': identity, 'configuration': configuration,
        'splits': metrics,
    })
    atomic_json(output_dir / 'policy_comparison.json', {
        'phase': PHASE,
        'splits': {split: _global_policy_comparison(values)
                   for split, values in metrics.items()},
    })
    atomic_json(output_dir / 'environment_metrics.json', {
        'phase': PHASE,
        'environment_names': ENVIRONMENT_NAMES,
        'splits': {split: values['by_environment']
                   for split, values in metrics.items()},
    })
    atomic_json(output_dir / 'latency_metrics.json', latency)
    atomic_json(output_dir / 'run_summary.json', summary)
    write_formal_report(report_path, summary, metrics, latency)
    print(json.dumps({
        'phase': PHASE,
        'val_policy_a_mean_regret': metrics['val']['global'][POLICY_A]
        ['selection']['selection_regret']['mean'],
        'val_policy_b_mean_regret': metrics['val']['global'][POLICY_B]
        ['selection']['selection_regret']['mean'],
        'val_policy_c_mean_regret': metrics['val']['global'][POLICY_C]
        ['selection']['selection_regret']['mean'],
        'policy_c_fallback_ratio': metrics['val']['global'][POLICY_C]
        ['fallback']['fraction_using_aero_fallback'],
        'total_latency_p95_ms': latency['stages']['total_generate_then_select']['p95_ms'],
        'report': str(report_path),
    }, allow_nan=False), flush=True)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--aero-checkpoint', default='saved/YopoDROMoE_27/epoch150.pth')
    parser.add_argument('--flow-checkpoint', default='outputs/flow_phase8_plan/flow_plan_best.pt')
    parser.add_argument('--phase8-summary', default='outputs/flow_phase8_plan/run_summary.json')
    parser.add_argument('--cost-checkpoint', default='outputs/flow_phase9_cost/cost_head_best.pt')
    parser.add_argument('--phase9-summary', default='outputs/flow_phase9_cost/run_summary.json')
    parser.add_argument('--phase9-training-log', default='outputs/flow_phase9_cost/training_log.json')
    parser.add_argument('--phase9-selection-metrics', default='outputs/flow_phase9_cost/selection_metrics.json')
    parser.add_argument('--phase7-10b-output', default='outputs/flow_phase7_10B')
    parser.add_argument('--cache-dir', default='flow_targets_v2_full')
    parser.add_argument('--output-dir', default='outputs/flow_phase10_integration')
    parser.add_argument('--report', default='docs/Flow_Phase10.md')
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--k-eval', type=int, default=8)
    parser.add_argument('--num-steps', type=int, default=4)
    parser.add_argument('--diagnostic-batch-size', type=int, default=64)
    parser.add_argument('--planning-batch-size', type=int, default=16)
    parser.add_argument('--latency-warmup', type=int, default=20)
    parser.add_argument('--latency-iterations', type=int, default=100)
    return parser.parse_args()


if __name__ == '__main__':
    run(parse_args())
