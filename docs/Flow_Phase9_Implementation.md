# Flow Phase 9: Candidate Cost Learning Implementation

## Status

Phase 9 implementation、CPU tests 和 static audit 已完成。当前 Codex 会话中 `torch.cuda.is_available() == False`，因此没有用 CPU 代替正式训练，也没有生成 `docs/Flow_Phase9.md` 或虚假的收敛结论。

## A. Modified Files

- `policy/models/candidate_cost_head.py`
  - 保留原有 component/feasibility/total 输出。
  - 为每个 row-major primitive 加入固定 lattice geometry。
- `policy/candidate_cost_training.py`
  - Frozen candidate generation、detached true-cost supervision、SmoothL1 和 listwise ranking objective。
- `eval/candidate_cost_metrics.py`
  - Regression、ranking、selection regret、AERO comparison、component、environment 和 OOR metrics。
- `train_candidate_cost.py`
  - Phase 9 正式 GPU-only train/resume/checkpoint/diagnostic 入口。
- `tests/test_flow_phase9.py`
  - Phase 9 CPU contracts 与 optional CUDA smoke。
- `docs/Flow_Phase9_Implementation.md`
  - 本实现报告。

Phase 7.10C、Phase 8、Target V2、SafetyLoss、StateTransform、Poly5 和 normalized 9D 实现均未修改。

## B. CandidateCostHead Input and Output

Input：

```text
condition token [B,15,73]
+ projected normalized candidate [B,15,K,9]
+ fixed primitive geometry [15,4]
-> CandidateCostHead
```

Primitive geometry 使用与 Flow 一致的 reversed row-major lattice 顺序，内容为：

```text
[sin(yaw), cos(yaw), sin(pitch), cos(pitch)]
```

这是对既有 MLP 的最小改动：第一层输入由 `73+9` 增至 `73+9+4`，hidden layers、输出层和 total-cost 定义不变。Phase 8 checkpoint 没有保存或训练 CostHead，因此 Phase 9 CostHead 按 seed `910` fresh initialize。

Output 保持：

- `cost_components [B,15,K,3]`：safe、smooth、goal。
- `feasible_logits [B,15,K]`。
- `total_pred_cost [B,15,K]`：online argmin 使用的 scalar cost。

正式 AERO checkpoint 配置下：

- Total parameters：`12665320`。
- Trainable CandidateCostHead parameters：`89092`。
- Trainable names 仅为 `candidate_cost_head.model.*`。

## C. Frozen Flow and Representation Proof

正式 source 固定为：

`outputs/flow_phase8_plan/flow_plan_best.pt`

启动时验证：

- source phase 为 `8-weak-planning-refinement`。
- source progress update 为 `15000`。
- checkpoint identity/configuration 与 Phase 8 `run_summary.json` 完全相同。
- Phase 8 配置为 `lambda_plan=0.01`、`tau_plan=0.2`、`K_plan=4`、Euler steps `4`。
- Phase 8 non-Flow before/after SHA 相同，Target V2 read-only audit 为 true。
- `flow_plan_best.pt` 与 `flow_plan_015000.pt` 的 phase、identity、configuration、progress 和 Flow tensor SHA 完全相同。

加载后的 prefixed Flow state SHA256：

`193dfeb99e681f3ec4d33efc2a37427ba0037787d22bd9ddffe96c0f1efb2bd1`

Phase 9 训练前后记录并强制验证：

- `flow_before_sha256 == flow_after_sha256`
- `non_cost_head_before_sha256 == non_cost_head_after_sha256`
- `cost_head_before_sha256 != cost_head_after_sha256`

整个 model 先 `requires_grad_(False)`，然后只对 `candidate_cost_head` 开启梯度。Frozen modules 始终处于 eval mode，避免 BatchNorm state 改变。

## D. True Cost Label Pipeline

每个训练 observation 使用 frozen Phase 8 Flow 生成：

```text
[B,15,4,9] raw normalized candidates
-> canonical clamp boundary
-> StateTransform
-> physical terminal [pT,vT,aT]
-> existing Poly5/YOPOLoss
-> weighted J_safe + J_smooth + J_goal = J_total
```

该路径直接复用 `canonical_true_planning_cost`，因此 SafetyLoss 保持 candidate-independent ESDF query semantics，所有 cost weights 不变。

Candidate generation 和 true label construction 整体位于 `torch.no_grad()` 下。Condition、raw/projected candidate、true total 和 component labels 均显式 detached。ESDF/map 只用于构造 privileged label，不输入 CandidateCostHead。

## E. Regression Loss

主回归目标严格为 valid candidates 上的：

```text
L_cost = SmoothL1(total_pred_cost, detached J_total)
```

没有使用 MSE 作为默认 loss，也没有修改 true weighted total cost 定义。现有 component outputs 被保留，但第一版不增加 component loss，避免偏离指定的简单 objective；component true cost 仍用于 selection audit。

## F. Ranking Loss

对每个 observation 将所有 primitive/candidate flatten 为一个 list：

- Training scope：`15*4 = 60`。
- Validation scope：`15*8 = 120`。

定义：

```text
q = softmax(-J_true / 0.2).detach()
q_hat = softmax(-J_pred / 0.2)
L_rank = cross_entropy(q, q_hat)
L_total = L_cost + 0.1 * L_rank
```

Cross-entropy 与 `KL(q || q_hat)` 只差一个不依赖模型的 target entropy 常数，梯度等价。Ranking 不在 primitive 内部分组，而是在同一 observation 的完整 `15K` 集合内计算。

没有至少两个 valid candidates 的 observation 不进入 ranking term。Non-finite true cost 或 model output 会立即抛出异常。

## G. Selection Regret

固定诊断中：

```text
oracle_index   = argmin(true cost over 15K)
selected_index = argmin(predicted cost over 15K)
J_selected     = true_cost[selected_index]
regret         = J_selected - J_oracle
```

特别保证 `J_selected` 是 CostHead 所选 candidate 的真实 trajectory cost，而不是 predicted value。

Normalized regret 定义为：

```text
regret / max(abs(J_oracle), 1e-6)
```

Oracle-gap recovery 只在 `J_AERO - J_oracle > 1e-6` 时计算，避免不稳定分母。

## H. Metrics

固定 diagnostics 复用：

- `outputs/flow_phase7_10B/diagnostic_manifest.json`
- `outputs/flow_phase7_10B/diagnostic_noise.pt`
- 相同 observation 顺序和 K=8 noise。

Frozen Flow candidates 和 true-cost labels 在启动时只计算并缓存一次。每个 diagnostic update 仅重新评估 CostHead，确保 checkpoint 间候选集合完全相同。

输出包括：

- Regression：MAE、RMSE、SmoothL1、error summary。
- Ranking：pairwise accuracy、Spearman、exact top-1、predicted top-1 in true top-5%。
- Selection：oracle true cost、selected true cost、mean/median/P90 regret、normalized regret。
- AERO：selected-minus-AERO、gain、win ratio、oracle-gap recovery。
- Components：selected/oracle 的真实 safe、smooth、goal 及差值。
- Environment：cave、forest、pillar、wall 的全部上述 metrics。
- Boundary：全 Flow 与 selected candidate 的 raw OOR、selected per-dimension OOR。

Deterministic AERO baseline 使用其原有 `yopo_head` score 在 15 条 deterministic trajectories 中 argmin，再报告该轨迹的真实 cost。这对应 AERO 实际选择规则，而不是给 baseline 使用事后 true-cost oracle。

## I. Checkpoint Strategy

独立输出目录：

`outputs/flow_phase9_cost/`

保存：

- `cost_head_000000.pt`
- 每 5000 updates 的 periodic checkpoint
- `cost_head_best.pt`
- `cost_head_final.pt`
- `parameters.json`
- `training_log.json`
- `cost_metrics.json`
- `ranking_metrics.json`
- `selection_metrics.json`
- `run_summary.json`

Best checkpoint 主指标为 fixed validation mean selection regret。Mean regret 在 `1e-6` 内接近时，依次使用更低 P90 regret、更高 selected-better-than-AERO ratio、更低 selected true safety cost。

Checkpoint 只保存 CandidateCostHead、optimizer、progress、source identity/configuration 和 candidate RNG state。Resume 会严格校验 identity/configuration，并恢复 deterministic epoch offset 与 candidate generator state。

## J. Tests

执行：

```bash
python -m unittest tests.test_flow_phase9 -v
python -m unittest tests.test_flow_phase1_4 tests.test_flow_phase8 -v
```

结果：

- Phase 9：12 tests passed，1 CUDA smoke skipped。
- Phase 1–4 + Phase 8 regression：19 tests passed，1 CUDA smoke skipped。
- Python static compilation passed。

测试覆盖 Phase 8 best source、frozen state、no-grad supervision、input/output shape、SmoothL1、global listwise ranking、gradient isolation、selection regret、true selected cost、AERO score selection、environment/component/OOR metrics、checkpoint roundtrip/resume 和 Target V2 read-only contract。

## K. GPU Status

当前环境：

```text
PyTorch 2.7.0+cu128
torch.cuda.is_available() == False
```

因此未执行正式 5-epoch training，未创建 `outputs/flow_phase9_cost/`，也未生成 `docs/Flow_Phase9.md`。

## L. Formal RTX 5090 Command

在项目根目录和 `aero` 环境执行：

```bash
python train_candidate_cost.py --fresh
```

默认正式配置为 batch `64`、5 epochs、`28125` updates、K_train `4`、K_eval `8`、Euler steps `4`、Adam `1e-3`、`lambda_rank=0.1`、`tau_rank=0.2`。

如果真实 CUDA OOM，只允许重新 fresh 使用实际 batch 32：

```bash
python train_candidate_cost.py \
    --batch-size 32 \
    --output-dir outputs/flow_phase9_cost_b32 \
    --fresh
```

从 periodic checkpoint 恢复示例：

```bash
python train_candidate_cost.py \
    --resume outputs/flow_phase9_cost/cost_head_005000.pt
```

本阶段未训练 Flow/AERO，未修改 Target V2、SafetyCost、StateTransform、Poly5 或 normalized 9D，未加入 DRO，未进入 ROS，未执行 git commit/push。
