# Phase 7.7: Candidate-Independent Cost Verification + Proposal Coverage Audit

本轮完成 candidate-independent SafetyCost 修复和 proposal coverage audit。
没有训练 Flow，没有修改 Flow Head、Flow Matching loss、target weights 或正式 target cache，
没有执行 L_plan、CandidateCostHead training、DRO、ROS、git commit 或 git push。

## 1. SafetyCost 根因与最小修复

原 `SafetyLoss.get_batch_sdf()` 的 crop 范围来自当前 candidate group：

1. 每个 group 根据当前 15 条 trajectory 的 `min_pos/max_pos` 计算 span；
2. crop 尺寸再取当前 candidate batch 内所有 group 的 `max_spans`；
3. crop 尺寸改变后，ESDF 归一化坐标和 `0.99` query mask 也会改变。

因此，改变 chunk size、candidate ordering 或同 batch 的其他 candidate，会改变完全相同
trajectory 的 `J_safe`。

修复位于 `loss/safety_loss.py`：正式 `get_distance_cost()` 不再用 trajectory/candidate
决定 ESDF crop，而是按固定 `(environment, scene)` 查询完整 ESDF domain。相同 scene 的
queries 仍合并执行，map tensor 使用 `expand`，不复制 ESDF 内容。

保持不变：

- ESDF 数据、voxel size 和三线性插值；
- 原 `grid_point in (-0.99, 0.99)` query mask；
- `exp(-(d-d0)/r)` safety penalty；
- 30 个轨迹采样点及时间积分；
- safety/smooth/goal 的定义和权重；
- 所有安全阈值。

修复后的 deterministic AERO cost 与 Phase 7.5 旧 `chunk_size=1` 参考相比，逐 primitive
最大绝对差为 train `6.68e-6`、val `5.25e-6`，属于 CPU 浮点计算误差。

## 2. Cost Invariance Test

固定 train 10 + val 2 observations。每个 observation 使用同一组 15 × 64 candidates，
分别测试：

- `chunk_size = 1, 4, 15, 64`；
- 原始 candidate 顺序；
- 每个 primitive 独立随机重排 candidate，再恢复原索引比较。

所有组合相对 `chunk_size=1 + original ordering` 的全局最大误差：

| Metric | Max absolute delta |
| --- | ---: |
| Delta J_safe | **0.0** |
| Delta J_smooth | **0.0** |
| Delta J_goal | **0.0** |
| Delta J_total | **0.0** |

这证明当前 cost 只取决于 trajectory 和对应 environment/scene，不再依赖 candidate batch、
chunk size、ordering 或其他 candidates。

Regression test `tests/test_flow_phase7_7.py` 还覆盖：

- 相同 ESDF query 在单独、带 companions、随机 batch ordering 下逐位一致；
- 新查询路径保留对 trajectory position 的有限梯度；
- 非整除 M 的 proposal source 最大余数分配。

## 3. Proposal Sweep 方法

- 固定 observation manifest：train 10 / val 2，与现有 target cache 完全一致。
- 对每个 observation 只生成一次最大 M=256 proposal pool，再按每种 source 的前缀截取
  M=64/128，保证三档 proposal 嵌套，M 增大不会丢失较小 M 的候选。
- M=64/128/256 均严格使用 25% AERO-centered、25% anchor-centered、50% Sobol：
  `16/16/32`、`32/32/64`、`64/64/128`。
- 使用修复后的 candidate-independent cost；不执行 target selection，不写 target cache。
- 每个 observation × primitive 单独比较 deterministic `J_AERO` 与 `J_best_M`。

完整逐 group cost、gain、source、quantile 和 histogram 位于
`outputs/flow_phase7_7/phase7_7_audit.json`。
复现命令：`python eval/flow_phase7_7.py`。

## 4. Coverage 汇总

### Train（150 observation × primitive groups）

| M | Mean J_AERO | Mean J_best | Mean gain | Median gain | J_best < AERO | J_best <= AERO |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 64 | 2.267369 | 2.173057 | 0.094312 | -0.001971 | 49.333% | 49.333% |
| 128 | 2.267369 | 2.083568 | 0.183801 | 0.077508 | 62.000% | 62.000% |
| 256 | 2.267369 | 2.025280 | 0.242090 | 0.111608 | 70.000% | 70.000% |

### Val（30 observation × primitive groups）

| M | Mean J_AERO | Mean J_best | Mean gain | Median gain | J_best < AERO | J_best <= AERO |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 64 | 3.052170 | 2.945516 | 0.106654 | -0.001688 | 46.667% | 46.667% |
| 128 | 3.052170 | 2.870590 | 0.181580 | 0.056813 | 60.000% | 60.000% |
| 256 | 3.052170 | 2.819592 | 0.232578 | 0.076826 | 73.333% | 73.333% |

没有 candidate 与 AERO 完全等价，因此本次 `<` 和 `<=` 比例相同。

M=64 -> 128 -> 256 的收益是单调且明显的：

- Train best-beats-AERO：`49.3% -> 62.0% -> 70.0%`；
- Val best-beats-AERO：`46.7% -> 60.0% -> 73.3%`；
- Train mean gain：`0.094 -> 0.184 -> 0.242`；
- Val mean gain：`0.107 -> 0.182 -> 0.233`。

128 -> 256 仍有可见增益，但 mean gain 的边际提升已从 train `+0.0895` 降至 `+0.0583`，
val 从 `+0.0749` 降至 `+0.0510`，表现出开始递减但尚未饱和。

## 5. Gain Distribution

### Train quantiles

| M | Min | P05 | P25 | Median | P75 | P95 | Max |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 64 | -0.6322 | -0.2632 | -0.1012 | -0.0020 | 0.1308 | 0.7965 | 2.2069 |
| 128 | -0.2840 | -0.1277 | -0.0390 | 0.0775 | 0.1897 | 1.2484 | 2.2069 |
| 256 | -0.2496 | -0.0906 | -0.0094 | 0.1116 | 0.2482 | 1.3298 | 2.2069 |

### Val quantiles

| M | Min | P05 | P25 | Median | P75 | P95 | Max |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 64 | -0.3469 | -0.2231 | -0.0801 | -0.0017 | 0.1294 | 0.8940 | 1.0589 |
| 128 | -0.2300 | -0.1448 | -0.0604 | 0.0568 | 0.2209 | 1.0160 | 1.8725 |
| 256 | -0.1339 | -0.1210 | -0.0008 | 0.0768 | 0.2209 | 1.2925 | 1.8725 |

随着 M 增大，median 从略负转正，负向尾部明显收缩，正向上尾增强。完整 gain histogram
按 `<-0.5`、`[-0.5,-0.1)`、`[-0.1,-0.01)`、`[-0.01,0)`、`[0,0.01)`、
`[0.01,0.1)`、`[0.1,0.5)`、`>=0.5` 保存于 JSON。

## 6. Best Candidate Source

| Split | M | AERO-centered | Anchor-centered | Sobol |
| --- | ---: | ---: | ---: | ---: |
| Train | 64 | 83.333% | 6.000% | 10.667% |
| Train | 128 | 82.667% | 6.000% | 11.333% |
| Train | 256 | 78.667% | 8.000% | 13.333% |
| Val | 64 | 83.333% | 10.000% | 6.667% |
| Val | 128 | 83.333% | 10.000% | 6.667% |
| Val | 256 | 83.333% | 3.333% | 13.333% |

AERO-centered 只占 proposal pool 的 25%，却贡献约 79%-83% best candidates，是当前最高效
来源。Sobol 占 50% pool，但只贡献约 7%-13%；M=256 时贡献有所增加，说明其广域覆盖并非
无效，但命中率较低。Anchor-centered 的 best 命中率最低且没有随 M 稳定增长。

## 7. 判断

本轮证据支持以下判断：

1. **M=64 的 proposal 数量不足。** M 增至 128/256 后，train 和 val 的 gain、median gain、
   best-beats-AERO 均持续改善，不能得出“单纯扩大 M 没意义”的结论。
2. **后续 Target V2 应优先评估 M=256。** 这是本轮建议，不代表已修改配置或生成 cache。
3. **Proposal source 效率同时存在问题。** AERO-centered 显著优于其 25% 配额，
   anchor-centered 和 Sobol 的单位 proposal 命中效率较低。后续除了扩大 M，也应评估
   source allocation、AERO 局部 refinement 或更有效的 parameter-space coverage。
4. **不能只扩大 M 后沿用旧 weighting。** Phase 7.6 已证明旧 q_target expected cost 较差；
   Phase 7.7 只证明 proposal pool 中更好的候选更容易被找到，没有修改 selection/weighting。
5. Val 只有 30 groups，趋势与 train 一致但置信度有限；正式 Target V2 前需扩大审计样本。

## 8. 文件与停止点

- `loss/safety_loss.py`：固定 environment/scene ESDF query domain。
- `eval/flow_phase7_7.py`：cost invariance 与 nested proposal coverage CLI。
- `tests/test_flow_phase7_7.py`：candidate independence、梯度和 source allocation regression。
- `outputs/flow_phase7_7/phase7_7_audit.json`：完整结果；正式 target cache SHA256 前后相同。

Phase 7.7 已完成，停止于此。未进入 Target V2 或 Phase 8。
