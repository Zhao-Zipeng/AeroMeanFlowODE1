# Flow Phase 9: Candidate Cost Learning

## 结论

Phase 9 正式 RTX 5090 GPU training 已完成。固定 Phase 8 best Flow、AERO representation 和 deterministic head，只训练 CandidateCostHead 共 `28125` updates。按固定 validation mean selection regret 选择的最佳 checkpoint 是 update `27000`：

- Mean / median / P90 selection regret：`0.198277 / 0.080299 / 0.454828`。
- CostHead selected true cost：`1.761533`；Flow oracle true cost：`1.563256`。
- Deterministic AERO true cost：`1.922578`；CostHead 平均 gain 为 `0.161045`，`64.0%` observations 优于 AERO。
- AERO 到 Flow oracle 的平均 gap 为 `0.359322`，CostHead 按 aggregate mean gap 恢复 `44.82%`。

因此 CandidateCostHead 已经从随机选择器变成有效的全局 `15x8` candidate ranker，建议进入最终 generate-then-select 的离线 inference integration。这个结论不是无条件上线结论：剩余 regret 主要来自 safety selection error，且 CostHead 明显偏向 raw boundary/OOR candidates，集成验证必须继续报告这两项。

## A. Run Configuration

- Source：`outputs/flow_phase8_plan/flow_plan_best.pt`，Phase 8 update `15000`。
- Source checkpoint SHA256：`9fa7bce971c007a5c8078d77817de61a028a7ff94c13f366c6262aa4b8904b28`。
- Source Flow state SHA256：`193dfeb99e681f3ec4d33efc2a37427ba0037787d22bd9ddffe96c0f1efb2bd1`。
- CostHead fresh initialization seed：`910`。
- Training：5 epochs，`5625` updates/epoch，实际 `28125` updates，`1800000` samples。
- Batch size：`64`；optimizer：Adam；learning rate：`1e-3`；无 scheduler 和 gradient accumulation。
- Objective：`SmoothL1(J_pred, J_true) + 0.1 * listwise_cross_entropy`，`tau_rank=0.2`。
- Training candidates：`15x4=60`；validation candidates：`15x8=120`；Flow Euler steps：`4`。
- Fixed diagnostics：train `400`、validation `200` observations，四个环境在 validation 中各 `50`。
- Hardware：NVIDIA GeForce RTX 5090，PyTorch `2.7.0+cu128`，CUDA `12.8`。
- Runtime：`648.93 s`。

## B. Integrity Audit

- Total parameters：`12665320`；trainable parameters：`89092`。
- Trainable names 全部属于 `candidate_cost_head.model.*`。
- Flow SHA256 before/after 均为 `193dfeb99e681f3ec4d33efc2a37427ba0037787d22bd9ddffe96c0f1efb2bd1`。
- Non-CostHead SHA256 before/after 均为 `cfef8ea9eeb2c3121fba89c46515e2b42aa3fdd1f6ce02f0b3f91fe599ba5a4a`。
- CostHead SHA256 从 `0bb37171f4f053270ef4cd87cc2d59809304309dfefec27d8e8759049bbd3bfa` 变为 `35923cc1947140a9566ecf5d84e6c440141e6d73b9f3b1a890614e5227baa203`。
- 所有 training updates 的 valid candidate / observation ratio 均为 `1.0 / 1.0`。
- Training 与 diagnostics 的 NaN/Inf count 均为 `0`。
- Target V2 cache inventory 前后完全一致，read-only audit 为 `True`。
- Final checkpoint round-trip exact 为 `True`。

这些结果证明本轮只更新了 CandidateCostHead，没有修改或训练 Flow、AERO representation、deterministic head 或 Target V2。

## C. Regression Convergence

固定 validation 集回归指标：

| Checkpoint | MAE | RMSE | SmoothL1 |
|---|---:|---:|---:|
| update 0 | 4.767482 | 4.973383 | 4.271651 |
| update 1000 | 0.572779 | 0.942661 | 0.286392 |
| update 15000 | 0.485732 | 0.808167 | 0.223774 |
| best, update 27000 | 0.487572 | **0.809734** | 0.226390 |
| final, update 28125 | **0.481494** | 0.811633 | **0.222312** |

Cost regression 已收敛。相对 update 0，best 的 MAE 下降 `89.77%`，SmoothL1 下降 `94.70%`；1000 updates 后进入缓慢改善和正常波动区间。Final 的回归略优于 best，但 checkpoint 选择依据是 selection regret，不是 regression loss，因此正式使用 update 27000。

## D. Ranking Convergence

| Checkpoint | Pairwise accuracy | Spearman | Exact top-1 | Predicted top-1 in true top-5% |
|---|---:|---:|---:|---:|
| update 0 | 0.395092 | -0.302153 | 0.0% | 1.5% |
| update 1000 | 0.729949 | 0.617731 | 8.5% | 22.0% |
| update 15000 | 0.757104 | 0.676850 | 8.5% | 23.0% |
| best, update 27000 | 0.765010 | 0.692252 | 8.0% | 26.0% |
| final, update 28125 | **0.769052** | **0.702413** | 7.5% | **27.5%** |

Ranking 已收敛且没有在训练末期退化。Exact top-1 仍低，但不能单独否定排序质量：120 个候选中可能有多个近似等价解，pairwise、Spearman、top-5% 命中率和真实 selection regret 都显著改善。

## E. Selection Quality

| Metric | Update 0 | Best 27000 | Final 28125 |
|---|---:|---:|---:|
| Mean selected true cost | 2.732870 | **1.761533** | 1.775826 |
| Mean oracle true cost | 1.563256 | 1.563256 | 1.563256 |
| Mean regret | 1.169614 | **0.198277** | 0.212570 |
| Median regret | 0.838763 | **0.080299** | 0.083380 |
| P90 regret | 2.448170 | 0.454828 | **0.452733** |
| Mean normalized regret | 1.052504 | 0.137711 | **0.132698** |
| Median normalized regret | 0.625543 | **0.069353** | 0.079033 |
| P90 normalized regret | 2.517320 | 0.269988 | **0.247835** |

Best mean regret 相对随机初始化下降 `83.05%`。Best selected true cost 比 oracle 高 `0.198277`，即相对 oracle mean 高 `12.68%`。Final mean regret 比 best 高 `0.014293`（`7.21%`），所以不使用 final 覆盖 best。

## F. Selected Candidate vs AERO

最佳 checkpoint 上：

- `J_AERO = 1.922578`。
- `J_selected = 1.761533`。
- Mean / median gain vs AERO：`0.161045 / 0.022586`。
- Fraction selected better than AERO：`64.0%`。
- CostHead 的 mean selected cost 比 AERO 低 `8.38%`。

结论是整体统计上仍优于 deterministic AERO，但优势不是逐 observation 稳定成立。尤其 cave 的 win ratio 只有 `48%`；因此应表述为“平均收益明确、样本级一致性中等”，不能表述为 CostHead 已可靠恢复 oracle selection。

## G. Oracle Potential Recovery

按全局均值计算：

```text
AERO-to-oracle gap = 1.922578 - 1.563256 = 0.359322
recovered gain     = 1.922578 - 1.761533 = 0.161045
aggregate recovery = 0.161045 / 0.359322 = 44.82%
```

逐 observation recovery 的 median 为 `22.21%`，有效 denominator ratio 为 `99.5%`。逐 observation mean 为 `-32.33%`，它被少数 `J_AERO-J_oracle` 极小而 selected cost 更差的样本放大，不适合作为主汇总值。当前 CostHead 恢复了有意义但不到一半的 Flow oracle potential，仍留下 `55.18%` 的 aggregate gap。

## H. Safety and Cost Components

| True component, best checkpoint | Selected | Oracle | Selected - oracle |
|---|---:|---:|---:|
| `J_safe` | 1.257815 | 1.073453 | **0.184362** |
| `J_smooth` | 0.234258 | 0.235095 | -0.000837 |
| `J_goal` | 0.269460 | 0.254708 | 0.014752 |
| `J_total` | 1.761533 | 1.563256 | 0.198277 |

存在明确的 residual safety selection error：`J_safe` gap 占 total regret 的约 `92.98%`，smooth 基本无误差，goal 只贡献小部分。训练已经把随机 CostHead 的 selected `J_safe=1.740808` 降到 `1.257815`，所以不是完全忽略 safety；但它对剩余错选具有系统性主导作用。仅凭当前 component audit 不能进一步断言是网络显式“低估”了 safety，因为第一版只用 total-cost regression 作为主监督；可以确定的是，实际 argmin 选出的候选相对 oracle 主要损失在真实 safety cost。

## I. Environment-Wise Stability

| Environment | Oracle | Selected | Mean / median / P90 regret | AERO | Mean gain | Better than AERO |
|---|---:|---:|---:|---:|---:|---:|
| cave | 1.976213 | 2.226662 | 0.250449 / 0.097875 / 0.379532 | 2.403528 | 0.176865 | 48.0% |
| forest | 2.173776 | 2.426459 | 0.252683 / 0.120831 / 0.551526 | 2.491892 | 0.065433 | 56.0% |
| pillar | 0.868888 | 1.020235 | 0.151347 / 0.063873 / 0.362811 | 1.250340 | 0.230105 | 82.0% |
| wall | 1.234147 | 1.372776 | 0.138629 / 0.052285 / 0.319501 | 1.544552 | 0.171776 | 70.0% |

| Environment | Pairwise accuracy | Spearman | Selected `J_safe` | Selected `J_smooth` | Selected `J_goal` |
|---|---:|---:|---:|---:|---:|
| cave | 0.754028 | 0.679274 | 1.714890 | 0.233754 | 0.278018 |
| forest | 0.781064 | 0.727643 | 1.897774 | 0.293121 | 0.235564 |
| pillar | 0.792000 | 0.754192 | 0.645340 | 0.187838 | 0.187057 |
| wall | 0.732950 | 0.607899 | 0.773254 | 0.222320 | 0.377202 |

四个环境均为有限结果，pairwise accuracy 均超过 `0.73`，Spearman 均超过 `0.60`，mean gain vs AERO 全部为正，因此没有单一环境失效。不过稳定性并不均匀：cave/forest regret 最高，cave 的 win ratio 低于 `50%`；pillar/wall 的选择效果明显更好。本轮没有进行 environment-specific tuning。

## J. Boundary/OOR Audit

最佳 checkpoint 的固定 validation 结果：

- Flow candidate pool raw element OOR：`2.479%`。
- Selected raw element OOR：`3.556%`。
- Flow candidate-any OOR：`19.533%`。
- Selected candidate-any OOR：`29.500%`。
- Candidate-any selection bias：`+9.967` percentage points，约为 pool prevalence 的 `1.51x`。
- Train split 同方向：pool `19.167%`，selected `31.750%`。
- Final validation 仍为 pool `19.533%`、selected `26.500%`。

| Raw dimension | Selected OOR ratio |
|---|---:|
| delta_yaw | 2.5% |
| delta_pitch | 1.0% |
| radius | 12.0% |
| vx | 16.0% |
| vy | 0.0% |
| vz | 0.5% |
| ax | 0.0% |
| ay | 0.0% |
| az | 0.0% |

结论：CandidateCostHead 明显更容易选择位于 clamp boundary 的候选，主要集中在 `vx` 和 radius。由于 CostHead 输入与 true-cost evaluation 使用 canonical projected candidate，这不是未受控的 physical OOR 执行，但它说明 argmin 对边界值有偏好。本阶段按要求不修改 Flow、clamp 或 normalized 9D；该指标必须在 inference integration 中保留。

## K. Required Questions

1. **Cost regression 是否收敛？** 是。Validation MAE 从 `4.767482` 降至 best `0.487572`，final 为 `0.481494`；SmoothL1 下降约 `94.7%`。
2. **Ranking 是否收敛？** 是。Pairwise accuracy `0.395 -> 0.765`，Spearman `-0.302 -> 0.692`；final 分别为 `0.769 / 0.702`。
3. **Mean / median / P90 selection regret？** Best update 27000 为 `0.198277 / 0.080299 / 0.454828`。
4. **Selected true cost 与 oracle 差多少？** `1.761533` vs `1.563256`，mean gap `0.198277`，相对 oracle 高 `12.68%`。
5. **是否仍明显优于 deterministic AERO？** 平均意义上是：mean gain `0.161045`，cost 低 `8.38%`，win ratio `64%`；但 cave 只有 `48%` win，不能声称逐样本稳定优势。
6. **恢复多少 Flow oracle potential？** Aggregate mean-gap recovery 为 `44.82%`；逐样本 median recovery 为 `22.21%`。
7. **Safety 是否存在系统性选择错误？** 是。真实 safety gap `0.184362`，占 total regret 约 `92.98%`，是剩余错误的主要来源。
8. **四个 environment 是否稳定？** 没有环境失效，四者 mean gain 均为正且 ranking 有效；但 cave/forest 明显弱于 pillar/wall。
9. **是否更偏向 boundary/OOR？** 是。Selected candidate-any OOR 为 `29.5%`，候选池为 `19.53%`，主要来自 `vx` 和 radius。
10. **是否建议进入 generate-then-select inference integration？** 建议进入离线/系统集成验证，正式使用 `cost_head_best.pt`。同时继续把 true selection regret、safety component、AERO fallback 对比和 raw OOR 作为 gate；当前结果不足以直接宣告在线安全闭环完成。

## L. Checkpoints and Artifacts

- Best：`outputs/flow_phase9_cost/cost_head_best.pt`，update `27000`。
- Final：`outputs/flow_phase9_cost/cost_head_final.pt`，update `28125`。
- Periodic：update `0/5000/10000/15000/20000/25000`。
- Metrics：`cost_metrics.json`、`ranking_metrics.json`、`selection_metrics.json`。
- Audit：`training_log.json`、`parameters.json`、`run_summary.json`。
- Best selection key：mean regret `0.198277`，P90 regret `0.454828`，AERO win ratio `64.0%`，selected true safety cost `1.257815`。

本阶段未修改或训练 Flow，未修改 Target V2、SafetyCost、StateTransform、Poly5 或 normalized 9D，未加入 DRO，未进入 ROS，也未执行 git commit/push。
