# Flow Phase 7.10B: Fresh Flow V2 Smoke Training

## 结论

Phase 7.10B 的 1000-update smoke 已完成。Fresh `PrimitiveFlowGenerator` 能从冻结的 full Target V2 cache 学到条件分布：train/val FM loss、`D_FT`、unweighted `D_TF`、weighted `D_TF` 和物理空间距离均持续下降，所有环境趋势一致；Flow 多样性从随机高斯初始的过度分散收敛到 weighted teacher 附近，没有出现 mode contraction 判据。

当前结论是“Flow 已经开始正确学习 `q_V2`，但尚未证明收敛”。本轮只有 CPU、batch size 8、1000 updates，weighted `D_TF` 到最终 checkpoint 仍在改善。因此不建议现在进入 Phase 8。下一步应在 GPU 上继续独立的 pure `L_FM` full training，仍然不加入 `L_plan`、Cost Head 或 DRO。

## A. Fresh Initialization Proof

- 正式 AERO checkpoint：`saved/YopoDROMoE_27/epoch150.pth`
- AERO SHA256：`dfd2a7add382637557b9ee37ae42c2de7303aca9b029ae3de2627714c01097e8`
- Target V2 metadata 中的 checkpoint SHA256 与上述值完全一致。
- Flow 初始化随机种子：`710`
- update 0 Flow state SHA256：`c9b8efbe3d1f155be1761e2067ae0b0c6709d7ec52587cb1b4c7a7774114fd2c`
- update 1000 Flow state SHA256：`665281b2ea075a26393a2572ce9954bfaf80cdfd6891d90f6d87901d01e363c2`
- `source_flow_checkpoint = null`
- `loaded_v1_flow_checkpoint = false`

初始化通过 `load_aero_checkpoint(..., use_flow_matching=True)` 只加载 baseline AERO keys。`flow_head.*` 和 `candidate_cost_head.*` 明确列为 missing random initialization keys。训练入口保留一个禁止使用的 `--flow-checkpoint` 参数，任何非空值都会立即报错，因此不能静默 warm-start V1。

最终 `fresh_flow_smoke.pt` 已加载到另一个 fresh model 做 round trip。载入后的 Flow state SHA256 与 update 1000 完全一致。

## B. Trainable Parameter Audit

| 项目 | 数值 |
|---|---:|
| Total parameters | 12,664,296 |
| Trainable parameters | 189,257 |
| Trainable ratio | 1.494% |

16 个 trainable parameter tensors 全部以 `flow_head.` 开头，来自 primitive embedding、time embedding 和 vector field。Image backbone、state backbone、MoE、deterministic AERO head、CandidateCostHead 及全部其他参数均冻结。

Non-Flow 完整 state SHA256 在训练前后均为：

`0968075c386ee6ae977230104013c1e873225e4b74f6eff1bde29af8c2c5a651`

这同时覆盖冻结参数和 BatchNorm buffers，证明训练中没有 non-Flow 参数更新或 running-stat 漂移。

## C. Dataset And Cache Configuration

- Cache：`flow_targets_v2_full/`，只读使用，没有重新生成或修改 teacher。
- Train：360,000 observations。
- Val：40,000 observations。
- Target V2 generation fingerprint：`879777bbe216ba7986fde9bd62118afdccf34b4b6fe0caaa6fe4f9435bd1db53`。
- Manifest SHA256：`bee742d48159e9314a5b0bc62c9bde710276b7363582168dde7593b737cbc63b`。
- `R_max=8`，variable R，按缓存 `target_weights` 抽取一个 `x1`。
- Padding 权重必须为 0，无法被采样；fallback 是 singleton AERO target，权重为 1。
- Full train dataloader 使用完整 360k split 做 seeded shuffle，本轮消费其中 8000 个 observations，不是 tiny-set overfit。

固定 diagnostic manifest 对 4 environments x 10 scenes 共 40 个真实 strata 等量抽样：train 每层 10 个，共 400；val 每层 5 个，共 200。固定 sample IDs、cache IDs、selection seed `711`、noise/sampling seed `712` 和 `K_eval=8`。固定噪声另存为 `diagnostic_noise.pt` 并记录 SHA256。

## D. Training Configuration

| 配置 | 数值 |
|---|---|
| Device | CPU，当前环境 `torch.cuda.is_available() == false` |
| Updates | 1000 |
| Batch size | 8 |
| Optimizer | Adam |
| Learning rate | 0.001，constant |
| Objective | pure `L_FM` |
| Weighted target sample | 每个有效 observation x primitive 抽一个 `x1` |
| `x0`, `t` | `N(0,I)`，`Uniform(0,1)` |
| K_train config | 4，保持项目配置；pure FM 路径本身每组抽一个 `x1` |
| K_eval | 8 |
| Euler steps | 4 |
| Checkpoints | 0, 100, 500, 1000 |

未计算或反传 `L_plan`、CandidateCostHead loss、DRO、SafetyCost，也未 end-to-end fine-tune backbone。

## E. FM Loss Curves And Statistics

固定 diagnostic FM loss：

| Update | Train FM | Val FM |
|---:|---:|---:|
| 0 | 1.342066 | 1.345045 |
| 100 | 0.640935 | 0.611780 |
| 500 | 0.521487 | 0.495608 |
| 1000 | 0.469456 | 0.443403 |

Val FM 相对 update 0 下降 67.0%，最终 val 低于 train，没有观察到 smoke-level overfit。Online train FM 的均值从 updates 1-100 的 `0.89647` 降到 501-1000 的 `0.49231`，最后 100 updates 为 `0.47419`。

1000 个 updates 的 NaN/Inf 数为 0。Gradient norm 均值约 `0.475`，观察到的最大值 `1.251`；没有爆炸。Flow parameter norm 从 update 10 的 `18.449` 平稳增长至 update 1000 的 `25.506`。

## F. D_FT

Normalized `D_FT`：

| Update | Train | Val |
|---:|---:|---:|
| 0 | 2.535287 | 2.537503 |
| 100 | 1.127727 | 1.118879 |
| 500 | 0.902464 | 0.886893 |
| 1000 | 0.816015 | 0.800675 |

Val `D_FT` 下降 68.4%。Physical terminal-position `D_FT` 从 `3.9867 m` 降至 `1.1782 m`。

## G. Unweighted D_TF

Normalized unweighted val `D_TF`：`1.974002 -> 0.900793 -> 0.745763 -> 0.700438`。

最终 train/val 分别为 `0.716405 / 0.700438`。Physical unweighted val `D_TF` 从 `1.8210 m` 降至 `0.7768 m`。Teacher 到 Flow 的覆盖没有随着 `D_FT` 改善而恶化。

## H. Weighted D_TF

主指标 weighted `D_TF = sum_j w_j min_k ||target_j-flow_k||`：

| Update | Train normalized | Val normalized | Val physical position |
|---:|---:|---:|---:|
| 0 | 1.967198 | 1.974384 | 1.826368 m |
| 100 | 0.913648 | 0.899382 | 0.950270 m |
| 500 | 0.762586 | 0.743772 | 0.830981 m |
| 1000 | 0.716547 | 0.698719 | 0.778677 m |

Val weighted `D_TF` 下降 64.6%，且每一个记录点都改善。最终 weighted symmetric normalized distance 为 `0.749697`，update 0 为 `2.255944`。

## I. Diversity

Teacher 多样性在固定 diagnostic set 上不随 checkpoint 变化。主判断使用 `R>=2` groups，避免 singleton teacher 的 0 diversity 扭曲比较。

| Split | Teacher weighted, R>=2 | Teacher unweighted, R>=2 | Flow update 0 | Flow update 100 | Flow update 500 | Flow update 1000 | Final Flow / weighted teacher |
|---|---:|---:|---:|---:|---:|---:|---:|
| Train | 1.327248 | 1.696886 | 4.713407 | 1.977354 | 1.612466 | 1.531024 | 1.1535 |
| Val | 1.321558 | 1.690136 | 4.689073 | 2.022929 | 1.605585 | 1.538674 | 1.1643 |

这里 weighted teacher diversity 使用冻结定义 `sum_{i != j} w_i w_j ||p_i-p_j||`。All-groups val teacher weighted diversity 为 `0.749323`，Flow diversity 为 `4.698900 -> 1.412015`，最终比值 `1.8844`。该 all-groups 比值较高主要因为 singleton teacher 的 diversity 为 0，而 Flow 仍从连续分布生成多个样本。因此 `R>=2` 的 `1.1643` 是更有效的 mode-coverage 参考。

Flow diversity 的下降不是 mode collapse，而是随机高斯初始分布从严重过度分散向 teacher 支撑集收敛。最终 Flow 仍比 weighted teacher 多样约 16%，同时 weighted `D_TF` 持续下降。

## J. Boundary Statistics

| Update | Train raw out-of-range | Val raw out-of-range | Val raw mean | Val raw std | Val raw min | Val raw max |
|---:|---:|---:|---:|---:|---:|---:|
| 0 | 31.64% | 31.88% | 0.0035 | 1.0015 | -4.0161 | 4.6725 |
| 100 | 9.11% | 9.26% | 0.1018 | 0.5745 | -2.8352 | 2.8073 |
| 500 | 7.96% | 8.04% | 0.1025 | 0.5535 | -2.6859 | 3.6633 |
| 1000 | 6.33% | 6.48% | 0.1288 | 0.5267 | -2.6236 | 3.0404 |

Clamp ratio 按实际 `raw < -1 or raw > 1` 定义，与 raw out-of-range ratio 相同。最终 val per-dimension out-of-range ratios，按 `[delta_yaw, delta_pitch, radius, vx, vy, vz, ax, ay, az]` 排列：

`[13.16%, 11.15%, 6.20%, 13.44%, 2.48%, 1.05%, 0.49%, 6.20%, 4.18%]`

整体边界问题显著改善但未消失，主要剩在 `delta_yaw`、`delta_pitch` 和 `vx`。本轮证据不支持修改 tanh/atanh 或 normalized 9D parameterization。

## K. Per-Environment Diagnostics

固定 val subset 每个 environment 50 observations、每个 scene 5 observations。

| Env | `D_FT` 0 -> 1000 | weighted `D_TF` 0 -> 1000 | Diversity ratio R>=2 0 -> 1000 | Out-of-range 0 -> 1000 |
|---:|---:|---:|---:|---:|
| 0 cave | 2.5419 -> 0.7828 | 1.9855 -> 0.6941 | 3.5120 -> 1.1100 | 31.79% -> 6.75% |
| 1 forest | 2.6132 -> 0.7921 | 2.0136 -> 0.6716 | 3.8119 -> 1.2888 | 31.89% -> 8.85% |
| 2 pillar | 2.4688 -> 0.8374 | 1.9650 -> 0.7776 | 3.2961 -> 1.0909 | 32.00% -> 4.92% |
| 3 wall | 2.5261 -> 0.7904 | 1.9333 -> 0.6517 | 3.7710 -> 1.2360 | 31.84% -> 5.41% |

四个环境均同时改善 `D_FT`、weighted `D_TF` 和 boundary ratio，没有发现由单一环境掩盖的退化。Pillar 的最终 weighted coverage 最弱，forest 的 out-of-range 和 diversity ratio 最高，正式训练应继续按环境监控这些差异。

## L. Possible Mode Contraction Analysis

预先规定的危险组合是：`D_FT` 改善，同时 weighted `D_TF` 恶化，而且 Flow diversity 持续收缩到 teacher 以下。

本次不满足该组合：

- Val `D_FT`：`2.5375 -> 0.8007`，改善。
- Val weighted `D_TF`：`1.9744 -> 0.6987`，同步改善。
- Val Flow/weighted-teacher diversity，`R>=2`：`3.5481 -> 1.5307 -> 1.2149 -> 1.1643`，从随机初始的过度分散靠近 1，未低于 teacher。
- 四个环境的 weighted `D_TF` 全部改善，最终 diversity ratio 均高于 1。

结论：没有 observed mode contraction。多样性下降是分布拟合所需的尺度收敛，而不是真 mode collapse。

## M. Flow 是否已经学会 q_V2

分两层回答：

1. **已证明能学。** FM loss、双向 set distance、weighted coverage、physical distance 和边界统计都产生方向一致且 train/val 一致的显著改善。
2. **尚未证明完整拟合或收敛。** Final weighted `D_TF` 仍为 `0.6987 normalized / 0.7787 m`，最后一个区间仍在改善；1000 updates 只约等于 full train 的 `2.22%` 单 epoch observations，且本轮是 CPU batch 8。

因此可宣布 fresh Flow V2 training 路径成立，但不能宣布 `p_theta = q_V2` 已经收敛。

## N. 是否建议进入 Phase 8 L_plan

**现在不建议进入 Phase 8。** 先完成 GPU pure-FM full training，并复用本轮完全固定的 diagnostic manifest 和 seeds。推荐首版正式配置：

| 项目 | 推荐值 |
|---|---|
| Device | GPU |
| Batch size | 64，显存不足时 32，不使用梯度累积改变抽样语义 |
| Optimizer | Adam |
| Learning rate | 0.001，先保持 smoke 已验证配置 |
| Budget | 10 epochs，batch 64 时约 56,250 updates |
| Validation interval | 每 1,000 updates |
| Fixed diagnostics interval | 每 2,500 updates |
| Checkpoint interval | 每 5,000 updates，另存 best val FM |
| Acceptance | FM、`D_FT`、weighted `D_TF` 共同进入平台，R>=2 diversity ratio 无持续低于 1 的趋势，boundary 保持可控 |

正式训练仍只允许 pure `L_FM`。只有 full training 的固定 train/val diagnostics 均确认稳定拟合 V2 teacher 后，才重新评估 Phase 8。

## Artifacts And Verification

- `outputs/flow_phase7_10B/fresh_flow_smoke.pt`
- `outputs/flow_phase7_10B/fresh_flow_best.pt`
- `outputs/flow_phase7_10B/fresh_flow_000000.pt`
- `outputs/flow_phase7_10B/fresh_flow_000100.pt`
- `outputs/flow_phase7_10B/fresh_flow_000500.pt`
- `outputs/flow_phase7_10B/fresh_flow_001000.pt`
- `outputs/flow_phase7_10B/training_log.json`
- `outputs/flow_phase7_10B/diagnostic_manifest.json`
- `outputs/flow_phase7_10B/diagnostic_noise.pt`
- `outputs/flow_phase7_10B/distribution_metrics.json`
- `outputs/flow_phase7_10B/run_summary.json`

相关 Phase 测试结果：45 passed，1 skipped。Skipped 项是 CUDA smoke，因为当前运行环境没有可用 CUDA；CPU full-dataloader smoke、全部解析型指标测试和 checkpoint round trip 均已通过。

本轮没有修改 Target V2、Quality Gate、SafetyCost、Flow 核心结构、Flow Matching loss 或 target generation strategy，也没有进入 Phase 8。
