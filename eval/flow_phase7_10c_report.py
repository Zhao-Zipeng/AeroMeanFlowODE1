"""Generate the required Phase 7.10C A-P report from completed formal artifacts."""

import json
from pathlib import Path


ENVIRONMENTS = {'0': 'cave', '1': 'forest', '2': 'pillar', '3': 'wall'}


def _relative_change(old, new):
    return (new - old) / max(abs(old), 1e-12)


def _summary(record, split='val'):
    return record[split]['global']['summary']


def convergence_assessment(validation, diagnostics):
    if len(validation) < 3 or len(diagnostics) < 3:
        raise ValueError('Full convergence assessment needs at least three validation/diagnostic records')
    validation_tail = validation[-3:]
    diagnostic_tail = diagnostics[-3:]
    fm_change = _relative_change(validation_tail[0]['val_fm'], validation_tail[-1]['val_fm'])
    first = _summary(diagnostic_tail[0])
    final = _summary(diagnostic_tail[-1])
    dft_change = _relative_change(first['D_FT_norm'], final['D_FT_norm'])
    weighted_dtf_change = _relative_change(
        first['D_TF_weighted_norm'], final['D_TF_weighted_norm'])
    boundary_change = final['raw_out_of_range_ratio'] - first['raw_out_of_range_ratio']
    diversity_ratio = final['flow_to_weighted_teacher_ratio_R_ge_2']
    mode_contraction = (
        dft_change < 0
        and weighted_dtf_change > .03
        and all(_summary(row)['flow_to_weighted_teacher_ratio_R_ge_2'] < .9
                for row in diagnostic_tail[-2:])
    )
    environment_stable = True
    environment_changes = {}
    for environment in ENVIRONMENTS:
        old = diagnostic_tail[0]['val']['by_environment'][environment]['summary']
        new = diagnostic_tail[-1]['val']['by_environment'][environment]['summary']
        change = _relative_change(old['D_TF_weighted_norm'], new['D_TF_weighted_norm'])
        environment_changes[environment] = change
        environment_stable &= abs(change) <= .05
    plateau = {
        'val_fm': abs(fm_change) <= .03,
        'D_FT': abs(dft_change) <= .03,
        'weighted_D_TF': abs(weighted_dtf_change) <= .03,
        'diversity': .85 <= diversity_ratio <= 1.15,
        'boundary': boundary_change <= .01,
        'environments': environment_stable,
    }
    converged = all(plateau.values()) and not mode_contraction
    return {
        'tail_start_update': diagnostic_tail[0]['update'],
        'tail_final_update': diagnostic_tail[-1]['update'],
        'relative_changes': {
            'val_fm': fm_change,
            'D_FT': dft_change,
            'weighted_D_TF': weighted_dtf_change,
            'boundary_absolute': boundary_change,
            'weighted_D_TF_by_environment': environment_changes,
        },
        'final_diversity_ratio_R_ge_2': diversity_ratio,
        'plateau_checks': plateau,
        'possible_mode_contraction': mode_contraction,
        'pure_fm_converged': converged,
        'recommend_phase8': converged,
        'policy': ('Conservative automated gate: last three records change <=3% for val FM, '
                   'D_FT and weighted D_TF; diversity ratio in [0.85,1.15]; boundary does '
                   'not rise >1 percentage point; every environment weighted D_TF changes '
                   '<=5%; no mode contraction.'),
    }


def _diagnostic_table(records):
    rows = []
    for record in records:
        summary = _summary(record)
        rows.append(
            f"| {record['update']} | {record['val']['fm_loss']:.6f} | "
            f"{summary['D_FT_norm']:.6f} | {summary['D_TF_norm']:.6f} | "
            f"{summary['D_TF_weighted_norm']:.6f} | "
            f"{summary['flow_to_weighted_teacher_ratio_R_ge_2']:.4f} | "
            f"{100*summary['raw_out_of_range_ratio']:.2f}% |")
    return '\n'.join(rows)


def _environment_table(initial, final):
    rows = []
    for environment, name in ENVIRONMENTS.items():
        old = initial['val']['by_environment'][environment]['summary']
        new = final['val']['by_environment'][environment]['summary']
        rows.append(
            f"| {name} | {old['D_FT_norm']:.4f} -> {new['D_FT_norm']:.4f} | "
            f"{old['D_TF_weighted_norm']:.4f} -> {new['D_TF_weighted_norm']:.4f} | "
            f"{old['flow_to_weighted_teacher_ratio_R_ge_2']:.4f} -> "
            f"{new['flow_to_weighted_teacher_ratio_R_ge_2']:.4f} | "
            f"{100*old['raw_out_of_range_ratio']:.2f}% -> "
            f"{100*new['raw_out_of_range_ratio']:.2f}% |")
    return '\n'.join(rows)


def write_phase7_10c_report(output_dir, report_path):
    output_dir = Path(output_dir)
    summary = json.loads((output_dir / 'run_summary.json').read_text())
    training = json.loads((output_dir / 'training_log.json').read_text())
    distribution = json.loads((output_dir / 'distribution_metrics.json').read_text())
    validation = training['validation_records']
    diagnostics = distribution['records']
    assessment = convergence_assessment(validation, diagnostics)
    summary['convergence_assessment'] = assessment
    temporary = output_dir / 'run_summary.json.tmp'
    temporary.write_text(json.dumps(summary, indent=2, allow_nan=False) + '\n')
    temporary.replace(output_dir / 'run_summary.json')

    configuration = summary['configuration']
    hardware = configuration['hardware']
    identity = summary['identity']
    audit = summary['training_audit']
    params = summary['parameter_audit']
    first_diag, final_diag = diagnostics[0], diagnostics[-1]
    first_metrics, final_metrics = _summary(first_diag), _summary(final_diag)
    final_raw = final_diag['val']['global']['raw']['overall']
    best = min(validation, key=lambda row: row['val_fm'])
    train_final_fm = final_diag['train']['fm_loss']
    val_final_fm = final_diag['val']['fm_loss']
    overfit_ratio = val_final_fm / max(train_final_fm, 1e-12)
    decision = '建议进入 Phase 8' if assessment['recommend_phase8'] else '不建议进入 Phase 8'
    convergence = '已收敛' if assessment['pure_fm_converged'] else '尚未满足保守收敛门槛'
    mode = '检测到 possible mode contraction' if assessment['possible_mode_contraction'] else '未检测到 mode contraction'

    report = f"""# Flow Phase 7.10C: GPU Pure-FM Full Training

## 结论

正式 GPU pure-FM full training 已完成：{convergence}，{mode}。按预先记录的联合门槛，**{decision}**。

## A. GPU / Hardware / Actual Batch Size

- GPU：`{hardware['device_name']}`，compute capability `{hardware['compute_capability']}`。
- CUDA runtime：`{hardware['cuda_runtime']}`；PyTorch：`{hardware['torch_version']}`。
- GPU memory：`{hardware['total_memory_bytes'] / 2**30:.2f} GiB`。
- Actual batch size：`{configuration['batch_size']}`；gradient accumulation：`false`。

## B. Fresh Initialization Proof

- Official AERO SHA256：`{identity['aero_checkpoint_sha256']}`。
- Fresh seed：`{identity['fresh_random_seed']}`。
- Fresh Flow SHA256：`{identity['fresh_initial_flow_sha256']}`。
- 与 Phase 7.10B update 0 初始化一致：`{identity['fresh_initial_flow_sha256'] == identity['phase7_10b_initial_flow_sha256']}`。
- CPU smoke loaded：`{identity['loaded_phase7_10b_cpu_smoke']}`；V1 loaded：`{identity['loaded_v1_flow_checkpoint']}`。

## C. Trainable Parameter Audit

- Total parameters：`{params['total_parameter_count']}`。
- Trainable parameters：`{params['trainable_parameter_count']}`。
- Trainable names 全部属于 `flow_head.*`。
- Non-Flow SHA256 前后相同：`{audit['non_flow_state_unchanged']}`。

## D. Training Configuration

- 10 epochs，`{configuration['steps_per_epoch']}` updates/epoch，实际 `{audit['actual_updates']}` updates。
- Samples consumed：`{audit['samples_consumed']}`。
- Adam，learning rate `0.001`，pure `L_FM`。
- Full Target V2 read-only audit：`{audit['full_target_v2_read_only']}`。
- Validation interval：1000；diagnostic interval：2500；checkpoint interval：5000。

## E. FM Convergence

- Full val FM：`{validation[0]['val_fm']:.6f} -> {validation[-1]['val_fm']:.6f}`。
- Best full val FM：`{best['val_fm']:.6f}` at update `{best['update']}`。
- Fixed diagnostic train/val FM final：`{train_final_fm:.6f} / {val_final_fm:.6f}`。
- Tail relative val-FM change：`{100*assessment['relative_changes']['val_fm']:.2f}%`。

## F. D_FT Convergence

- Val normalized `D_FT`：`{first_metrics['D_FT_norm']:.6f} -> {final_metrics['D_FT_norm']:.6f}`。
- Val physical `D_FT`：`{first_metrics['D_FT_position']:.6f} -> {final_metrics['D_FT_position']:.6f} m`。
- Tail relative change：`{100*assessment['relative_changes']['D_FT']:.2f}%`。

## G. Weighted D_TF Convergence

- Val unweighted `D_TF`：`{first_metrics['D_TF_norm']:.6f} -> {final_metrics['D_TF_norm']:.6f}`。
- Val weighted `D_TF`：`{first_metrics['D_TF_weighted_norm']:.6f} -> {final_metrics['D_TF_weighted_norm']:.6f}`。
- Val physical weighted `D_TF`：`{first_metrics['D_TF_weighted_position']:.6f} -> {final_metrics['D_TF_weighted_position']:.6f} m`。
- Tail relative weighted-coverage change：`{100*assessment['relative_changes']['weighted_D_TF']:.2f}%`。

## H. Diversity Convergence

- R>=2 teacher weighted diversity：`{final_metrics['teacher_weighted_diversity_R_ge_2']:.6f}`。
- R>=2 teacher unweighted diversity：`{final_metrics['teacher_unweighted_diversity_R_ge_2']:.6f}`。
- Flow diversity：`{first_metrics['flow_diversity_R_ge_2']:.6f} -> {final_metrics['flow_diversity_R_ge_2']:.6f}`。
- Flow / weighted-teacher ratio：`{first_metrics['flow_to_weighted_teacher_ratio_R_ge_2']:.4f} -> {final_metrics['flow_to_weighted_teacher_ratio_R_ge_2']:.4f}`。

## I. Boundary Convergence

- Raw out-of-range：`{100*first_metrics['raw_out_of_range_ratio']:.2f}% -> {100*final_metrics['raw_out_of_range_ratio']:.2f}%`。
- Final raw mean/std/min/max：`{final_raw['mean']:.5f} / {final_raw['std']:.5f} / {final_raw['min']:.5f} / {final_raw['max']:.5f}`。
- Final per-dimension out-of-range：`{final_metrics['per_dim_out_of_range_ratio']}`。

## J. Environment-Wise Diagnostics

| Environment | D_FT | weighted D_TF | R>=2 diversity ratio | raw out-of-range |
|---|---:|---:|---:|---:|
{_environment_table(first_diag, final_diag)}

## K. Overfit Analysis

Final fixed diagnostic val/train FM ratio 为 `{overfit_ratio:.4f}`。结合 full-val 曲线和 train rolling FM 判断是否存在 divergence；联合平台检查结果见 O。

## L. Mode-Contraction Analysis

结论：{mode}。判据要求 `D_FT` 改善但 weighted `D_TF` 恶化，并且最近两个记录的 R>=2 diversity ratio 持续低于 `0.9`。

## M. Best Checkpoint

- `outputs/flow_phase7_10C/flow_fresh_best.pt`
- Best full val FM：`{best['val_fm']:.6f}`，update `{best['update']}`。

## N. Final Checkpoint

- `outputs/flow_phase7_10C/flow_fresh_final.pt`
- Update：`{audit['actual_updates']}`；checkpoint round trip exact：`{audit['checkpoint_roundtrip_exact']}`。

## O. Pure-FM 是否收敛

结论：**{convergence}**。

联合检查：`{assessment['plateau_checks']}`。

判断规则：{assessment['policy']}

## P. 是否建议进入 Phase 8

结论：**{decision}**。如果联合指标仍明显改善，则延长 pure-FM，而不是加入 `L_plan`。

## Diagnostic Timeline

| Update | Fixed val FM | D_FT | D_TF | weighted D_TF | R>=2 diversity ratio | out-of-range |
|---:|---:|---:|---:|---:|---:|---:|
{_diagnostic_table(diagnostics)}

本阶段未训练 CandidateCostHead，未进入 DRO/ROS，未修改 Teacher、Flow architecture、loss 或 normalized 9D parameterization。
"""
    report_path = Path(report_path)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = report_path.with_suffix(report_path.suffix + '.tmp')
    temporary.write_text(report)
    temporary.replace(report_path)
    return assessment
