# Phase 7.8: Quality-Constrained Target Distribution V2

本轮完成 fixed SafetyCost benchmark、Target V2 debug cache 生成和 V1/V2 teacher audit。
没有训练 Flow，没有修改 Flow Head、Flow Matching loss、Gaussian base distribution 或 Euler
solver，没有执行 L_plan、CandidateCostHead training、DRO、ROS、git commit 或 git push。

## A. 修改文件

| File | Purpose |
| --- | --- |
| `policy/flow_targets_v2.py` | AERO-relative quality gate、fallback、variable-R diversity selection、weighting 和 cache validator |
| `data_process/build_flow_targets_v2.py` | benchmark、V2 debug cache 构建、稳定 cost 下的 V1/V2 audit |
| `tests/test_flow_phase7_8.py` | quality gate、fallback、variable R、padding、weights、expected cost 和 V1 不变测试 |
| `flow_targets_v2/` | 独立 V2 train/val debug cache 和 metadata；未覆盖 `flow_targets/` |
| `outputs/flow_phase7_8/` | benchmark 与完整逐 group audit JSON |
| `docs/Flow_Phase7_8.md` | 本报告 |

Phase 7.7 的 candidate-independent `loss/safety_loss.py` 保持使用固定 environment/scene
完整 ESDF query domain。

## B. SafetyCost Performance Benchmark

口径：固定 10 train + 2 val observations，`chunk_size=64`，候选数按
`observations × 15 primitives × M` 计；ESDF map build time 不计入。当前环境 CUDA 不可用，
因此 GPU peak memory 记为 `null`。

| Path | M | Candidates | Wall time (s) | Candidates/s | CPU peak RSS after (MB) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Fixed full scene | 64 | 11,520 | 0.0313 | 367,627 | 2,304.8 |
| Fixed full scene | 128 | 23,040 | 0.0571 | 403,207 | 2,304.8 |
| Fixed full scene | 256 | 46,080 | 0.1096 | 420,552 | 2,304.8 |
| Legacy candidate crop | 64 | 11,520 | 0.1843 | 62,511 | 2,304.8 |
| Legacy candidate crop | 128 | 23,040 | 0.3229 | 71,354 | 2,304.8 |
| Legacy candidate crop | 256 | 46,080 | 0.5624 | 81,932 | 2,304.8 |

Fixed path 在本 CPU benchmark 中约为 legacy wall time 的 `17.0%/17.7%/19.5%`，即快约
5.9x/5.7x/5.1x。ESDF 构建后的 CPU peak RSS 在三档 M 下没有观测到额外增长。
因此当前没有不可接受的 CPU 性能或内存开销，且无需重新引入 candidate-dependent crop。

Legacy path 只读调用用于对照。新旧 component cost 的 mean absolute difference 约
`0.0056-0.0062`，最大可达 `1.92`，再次说明旧 query mask/crop 对部分 proposal 的代价
影响并非单纯浮点误差。GPU 吞吐和 peak CUDA memory 仍需在可用 GPU 上补测。

完整 benchmark：`outputs/flow_phase7_8/safety_cost_benchmark.json`。

## C. Target V2 Algorithm

每个 observation × primitive：

1. 计算 deterministic AERO normalized terminal `x_AERO` 及稳定的
   `J_AERO = J_safe + J_smooth + J_goal`。
2. 生成 M=256 proposals：64 AERO-centered、64 Anchor-centered、128 Sobol。
3. 使用完全相同的 StateTransform、Poly5 和 cost objective 计算 `J_proposal`。
4. Quality Gate：仅保留 `J_j <= J_AERO + 1e-6`。
5. 若 pool 为空，使用唯一的 deterministic AERO fallback，`R_i=1, w=1`。
6. 否则只在 qualified pool 内复用 `[p(T/2),p(T),v(T)]` diversity selection：
   第一条最低 cost，后续 `normalized_min_distance - 0.2 * normalized_cost`，最多 R=8。
7. 对 selected support 使用 `temperature=0.5, uniform_mix=0.2`。uniform mass 现在只会
   分配给不劣于 AERO 的 target。

Cache 保存 prompt 要求的全部字段，并额外保存 `J_AERO`、`target_gain`、
`fallback_mask`、`quality_qualified_count`、`best_proposal_cost/source`。

## D. V2 Target-Count Distribution

| Split | R=1 | R=2 | R=3-4 | R=5-8 | Mean R | Median R | R>=2 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Train (150) | 54 (36.0%) | 12 (8.0%) | 23 (15.3%) | 61 (40.7%) | 3.960 | 4 | **64.0%** |
| Val (30) | 13 (43.3%) | 4 (13.3%) | 4 (13.3%) | 9 (30.0%) | 3.333 | 2 | **56.7%** |

R=1 不全是 fallback：train 45 fallback + 9 singleton qualified，val 8 fallback + 5
singleton qualified。没有复制 target 填充 R=8；所有 padding 均 `valid_mask=false, weight=0`。

Quality-qualified proposal 数量：

| Split | Q=0 | Q=1 | Q=2 | Q=3-4 | Q=5-8 | Q>=9 | Mean Q | Median Q |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Train | 45 | 9 | 12 | 23 | 33 | 28 | 6.647 | 4 |
| Val | 8 | 5 | 4 | 4 | 4 | 5 | 5.233 | 2 |

## E-J. V2 Cost、Weights 与 Diversity

| Metric | Train V2 | Val V2 |
| --- | ---: | ---: |
| Mean J_AERO | 2.267369 | 3.052170 |
| Mean J_best | 2.008699 | 2.799438 |
| Mean J_expected | **2.093911** | **2.869756** |
| Mean expected gain | **+0.173459** | **+0.182413** |
| Median expected gain | +0.068771 | +0.053633 |
| J_expected <= J_AERO | **100.0%** | **100.0%** |
| Mean / max P_worse | **0 / 0** | **0 / 0** |
| Mean P_better | 0.700000 | 0.733333 |
| Max P beyond tolerance | **0** | **0** |
| Mean / median N_eff | 3.717 / 3.871 | 3.059 / 1.997 |
| Mean entropy (nats) | 1.022895 | 0.816534 |
| Mean max weight | 0.535744 | 0.613281 |
| Weighted diversity, all groups (m) | 0.828567 | 0.607300 |
| Unweighted diversity, all groups (m) | 1.073783 | 0.922951 |
| Weighted diversity, R>=2 only (m) | **1.294636** | **1.071706** |
| Unweighted diversity, R>=2 only (m) | **1.677785** | **1.628738** |

Expected gain distribution 不再有负值。Train P25/median/P75/P95 为
`0/0.0688/0.1369/0.8705`；val 为 `0.0056/0.0536/0.1200/0.9452`。
Fallback groups 的 gain 为 0，这是逻辑正确的保底，不是虚构 improvement。

N_eff 没有系统性接近 1：train median 3.87，val median 2.00。全组 diversity 因
fallback/singleton 和 quality gate 明显低于 V1，但在真正 multimodal 的 R>=2 groups 中仍
保留约 1.1-1.3m weighted terminal-position diversity。

## K. Source Distribution

### Best M=256 proposal source

| Split | AERO-centered | Anchor-centered | Sobol |
| --- | ---: | ---: | ---: |
| Train | 78.667% | 8.000% | 13.333% |
| Val | 83.333% | 3.333% | 13.333% |

### Selected target count ratio

| Split | AERO-centered | Anchor-centered | Sobol | AERO fallback |
| --- | ---: | ---: | ---: | ---: |
| Train | 62.795% | 11.616% | 18.013% | 7.576% |
| Val | 70.000% | 8.000% | 14.000% | 8.000% |

### Weighted probability mass

| Split | AERO-centered | Anchor-centered | Sobol | AERO fallback |
| --- | ---: | ---: | ---: | ---: |
| Train | 51.784% | 6.247% | 11.969% | 30.000% |
| Val | 60.323% | 3.716% | 9.295% | 26.667% |

Count ratio 的 fallback 较低是因为每个 fallback group 只有 1 条，而其他 groups 最多 8 条；
weighted mass 更直接反映 teacher 抽样概率。AERO-centered 仍是主要有效 proposal 来源。

## L. Fallback Rate

- Train：45/150，**30.000%**。
- Val：8/30，**26.667%**。

Fallback 与 `quality_qualified_count=0` 逐组完全一致。约 27%-30% primitive 在当前 M=256
proposal 下仍找不到不差于 deterministic AERO 的 proposal，这些 group 被正确保留为
singleton AERO teacher，没有加入更差 target。

## M. V1 vs V2

V1 target 参数使用修复后的 candidate-independent cost 重新只读评估，V1 weights 不变，
因此对比使用同一 objective 和同一 10/2 observations。

| Metric | Train V1 | Train V2 | Val V1 | Val V2 |
| --- | ---: | ---: | ---: | ---: |
| J_expected | 2.609751 | **2.093911** | 3.471495 | **2.869756** |
| Expected gain | -0.342382 | **+0.173459** | -0.419326 | **+0.182413** |
| P_worse | 0.711244 | **0** | 0.722298 | **0** |
| N_eff | 4.497147 | 3.717143 | 3.739020 | 3.058794 |
| Weighted diversity, all groups (m) | 2.093264 | 0.828567 | 2.073453 | 0.607300 |
| Mean target count | 8.000 | 3.960 | 8.000 | 3.333 |
| Mean best-target gain | 0.130290 | **0.258670** | 0.080508 | **0.252732** |

V2 真正解决了 V1 的核心问题，不只是提高 best-of-M：概率加权后的 `J_expected` 已从明显
差于 AERO 翻转为优于 AERO，且每个正常 group 都满足 quality reference。

V2 diversity 下降是 quality gate 与 variable support 的直接结果。它不应与 V1 的“强制
保留 8 个、其中大量更差”的 diversity 等价看待。对 R>=2 groups 单独检查后，V2 仍保留
非零且有实际尺度的多模态支持。

## N. Multimodal Acceptance

Acceptance criteria 全部满足：

- `P_worse=0`，`P_beyond_tolerance=0`；
- 100% groups 的 `J_expected <= J_AERO + 1e-6`；
- N_eff 没有系统性接近 1；
- train 64.0%、val 56.7% groups 有 R>=2 distinct selected targets；
- multimodal groups 的 weighted/unweighted diversity 均显著大于 0。

因此 debug V2 没有退化为“大多数 primitive 都是 R=1”。Val 仅 30 groups，比例估计仍需
在完整 V2 cache 上复核。

## O. 是否建议重新训练 Flow

**建议，但不是在本轮。** 下一次 Flow 实验应使用：

`pretrained AERO encoder + randomly initialized new Flow Head + Target V2`

不建议 warm-start V1 Flow checkpoint，因为需要把 V2 teacher 的收益与旧 teacher 训练状态
解耦。在训练前应先将同一 V2 pipeline 扩展到计划使用的完整 dataset，并复核 acceptance
criteria；随后重新记录 `D_FT`、`D_TF`、N_eff、diversity 和 clamp。

## P. Source-Allocation Ablation

值得进行。保持 25/25/50 使本轮能将 V1->V2 收益归因于 M=256 + stable cost + quality gate，
但 source statistics 显示：

- AERO-centered 仅占 25% proposals，却贡献 79%-83% best proposal 和 52%-60% teacher mass；
- Anchor-centered 贡献仅 4%-6% teacher mass；
- Sobol 占 50% proposals，贡献约 9%-12% teacher mass。

后续应单独做 source allocation/local refinement ablation，但不能与第一轮 V2 Flow 重训同时
改变，否则无法判断性能变化来自 teacher quality 还是 proposal composition。

## 停止点

Phase 7.8 debug teacher 已通过逻辑验收，V1 cache SHA256 前后完全一致。停止于此，未训练
Flow，未进入 Phase 8。
