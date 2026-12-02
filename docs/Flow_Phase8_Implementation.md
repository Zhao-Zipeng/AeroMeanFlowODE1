# Flow Phase 8: Weak Planning Refinement Implementation

## 当前状态

Phase 8 代码、CPU 单元测试和静态审计已完成。当前 Codex 环境没有可用 CUDA，因此没有用 CPU 代替正式训练，也没有生成 `docs/Flow_Phase8.md` 或任何虚假的 Phase 8 收敛结论。正式实验需要在 RTX 5090 终端执行。

## A. 修改文件

- `policy/flow_planning.py`
  - 可微 Euler Flow candidate sampling。
  - canonical `StateTransform -> Poly5/YOPOLoss` true-cost 路径。
  - detached per-primitive SoftMin planning loss。
  - `L_FM + lambda_plan * L_plan` 组合目标。
- `eval/flow_planning_metrics.py`
  - AERO baseline、Flow mean/best-of-K、gain、cost components 和 environment-wise 汇总。
- `train_flow_v2_plan.py`
  - 独立的 GPU-only Phase 8 训练、验证、诊断、checkpoint 和 resume 入口。
- `tests/test_flow_phase8.py`
  - Phase 8 CPU 合同测试和可选 CUDA smoke。

没有修改 Phase 7.10C 的训练语义、Flow architecture、Target V2、SafetyCost、normalized 9D parameterization 或既有 Flow Matching loss。

## B. Phase 8 Objective

训练目标严格为：

`L_total = L_FM + 0.01 * L_plan`

其中 `L_FM` 直接复用 `policy.flow_trainer.flow_matching_loss`，保持 Phase 7.10C 的 target sampling、`x0`、`t` 和 velocity target 语义。默认配置：

| 参数 | 默认值 |
|---|---:|
| `lambda_plan` | 0.01 |
| `tau_plan` | 0.2 |
| `K_plan` | 4 |
| Euler steps | 4 |
| Learning rate | 3e-4 |
| Epochs | 3 |
| Batch size | 64，OOM 时允许 32 |
| Optimizer | Adam |
| Scheduler | None |
| Gradient accumulation | False |

第一版正式 run 锁定 `lambda_plan=0.01`、`tau_plan=0.2`、`K_plan=4`，不自动 sweep。

## C. Differentiable Candidate Generation

`sample_flow_candidates_differentiable` 显式执行四步 Euler integration：

```text
x_0 ~ N(0,I)
x_{s+1} = x_s + v_theta(x_s, s/S, condition) / S
```

该路径没有 `torch.no_grad()` 或 `.detach()`。输出保持 `[B,15,4,9]`，trajectory cost 可一直回传至 `flow_head.*`。

Normalized candidate 仅在既有正式 inference 边界执行 `clamp(-1,1)`；没有加入 tanh、atanh 或新 normalization。

## D. Detached SoftMin

对每个 observation 和 primitive 的 K 个 true costs：

```python
plan_weights = torch.softmax(-plan_cost / tau_plan, dim=-1).detach()
primitive_plan_loss = (plan_weights * plan_cost).sum(dim=-1)
L_plan = primitive_plan_loss[valid_primitive].mean()
```

只有 SoftMin weights detach。`plan_cost.requires_grad=True`，CPU 测试确认 `L_plan.backward()` 后 Flow gradient 非零。任何 non-finite cost 都立即抛出 `FloatingPointError`，不使用 NaN 替代，也不静默丢弃 batch。

## E. True Planning Cost Reuse

Candidate 路径为：

```text
primitive-local normalized 9D
-> existing clamp boundary
-> StateTransform.pred_to_endstate_flow
-> body-to-world transform
-> existing YOPOLoss
-> weighted J_safe + J_smooth + J_goal
```

正式入口实例化现有 `YOPOLoss`，并加载全部真实 `environment x scene` ESDF。Safety query 沿用 Phase 7.7 后的固定-domain、candidate-independent 语义。Flatten 顺序显式为 `[observation, candidate, 15 primitives]`，因此每个 SafetyLoss map group 对应同一 observation/candidate 的完整 15 primitives。

ESDF 只参与训练期 privileged supervision；本实现没有进入 online inference 或 ROS。

## F. Trainable / Frozen Modules

继续调用 `freeze_for_flow_training`：

- 只允许 `flow_head.*` requires-grad。
- Image backbone、state backbone、MoE、deterministic AERO head 和 CandidateCostHead 全部冻结。
- CandidateCostHead 不参与 forward、optimizer 或 loss。
- 启动时保存 total/trainable counts、trainable names 和 non-Flow SHA256。
- 结束时重算 non-Flow SHA256，必须与启动值完全一致。

## G. Checkpoint Initialization

默认 source：

`outputs/flow_phase7_10C/flow_fresh_best.pt`

入口同时验证：

- Checkpoint 和 `outputs/flow_phase7_10C/run_summary.json` 的 phase 都是 `7.10C-gpu-pure-fm-full`。
- Identity 和 configuration 完全一致。
- Source 是 fresh pure-FM formal run。
- `loaded_phase7_10b_cpu_smoke=false`。
- `loaded_v1_flow_checkpoint=false`。
- Source Flow state 确实覆盖随机模型，Phase 8 不 fresh initialize。

Phase 8 resume 只接受 phase 为 `8-weak-planning-refinement`、identity/configuration 完全一致的自身 checkpoint。它恢复 Flow、Adam、FM/plan RNG state、update、epoch 和样本偏移；7.10C source checkpoint 不能被误当成 Phase 8 resume checkpoint。

## H. Diagnostics

严格复用：

- `outputs/flow_phase7_10B/diagnostic_manifest.json`
- `outputs/flow_phase7_10B/diagnostic_noise.pt`
- Train 400、val 200、4 environments x 10 scenes、K_eval=8。

记录 update 0、每 2500 updates 和 final：

- FM、`D_FT`、unweighted/weighted `D_TF`、symmetric 和 physical distances。
- R>=2 weighted/unweighted teacher diversity、Flow diversity 和 ratio。
- Raw out-of-range、per-dimension ratios、mean/std/min/max。
- Deterministic AERO `J_AERO`。
- Flow K=4 mean cost、best-of-K cost、mean/median gain、严格/非严格优于 AERO 比例。
- Best candidate 的 safe/smooth/goal/total components。
- Cave/forest/pillar/wall 的 gain、weighted coverage、diversity ratio 和 boundary。
- Valid primitive/candidate ratios 和 NaN/Inf count。

`flow_plan_best.pt` 根据 fixed validation `mean Best-of-K true planning cost` 选择，不根据 FM。

输出目录为 `outputs/flow_phase8_plan/`，不会覆盖 Phase 7.10C。正式完成后包含 numbered checkpoints、best/final checkpoint、training/distribution/planning logs 和 run summary。

## I. Tests

Phase 8 专项 CPU tests 覆盖：

- 正式 Phase 7.10C best checkpoint identity 和非 fresh load。
- Flow-only trainability、CandidateCostHead 无梯度、non-Flow state 不变。
- K=4 可微 Euler sampler shape 和 gradient。
- StateTransform + real Poly5 math + differentiable safety fixture。
- Finite planning loss、detached weights、cost/Flow nonzero gradient。
- `lambda_plan=0` 与 pure FM 数值完全一致。
- Planning metrics、environment grouping 和 update-0 联合 diagnostics。
- Phase 8 checkpoint round trip/resume 和错误 source rejection。
- Target cache inventory 不变。
- CUDA gradient smoke 在无 GPU 环境按条件 skip。

## J. GPU Execution Status

当前环境：

- PyTorch `2.7.0+cu128`。
- `torch.cuda.is_available() == false`。
- CUDA device count 为 0。
- `nvidia-smi` 无法连接 NVIDIA driver。

因此本轮没有执行 Phase 8 正式训练。`outputs/flow_phase8_plan/` 不应由本轮创建，`docs/Flow_Phase8.md` 要等 GPU run 完成并基于真实 artifacts 生成。

## K. RTX 5090 Terminal Command

默认正式命令：

```bash
cd /home/zp/AERO/AERO_FLOW/AERO_1
python train_flow_v2_plan.py --fresh
```

如果 update-0 validation 曾在旧代码的空 rolling-window 边界处中断，保留已有目录并从该零更新 checkpoint 恢复；入口会重新完成 update-0 diagnostics：

```bash
python train_flow_v2_plan.py \
  --resume outputs/flow_phase8_plan/flow_plan_000000.pt
```

如果真实 planning trajectory cost 在 batch 64 下 CUDA OOM，先保留/归档该次未完成输出，再用允许的真实 batch 32 fresh run：

```bash
cd /home/zp/AERO/AERO_FLOW/AERO_1
python train_flow_v2_plan.py --fresh --batch-size 32
```

不要使用 gradient accumulation。中断后只能从相同配置的 Phase 8 numbered checkpoint 恢复，例如：

```bash
python train_flow_v2_plan.py \
  --resume outputs/flow_phase8_plan/flow_plan_005000.pt
```

正式 GPU run 完成后，再依据 `planning_metrics.json` 与 `distribution_metrics.json` 生成 `docs/Flow_Phase8.md`，回答 planning improvement、distribution preservation 和 planning-induced contraction。
