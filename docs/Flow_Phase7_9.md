# Phase 7.9: Target V2 Scale-Up Validation

本轮仅完成 Target V2 的 1000/200 分层规模验证。没有训练 Flow，没有修改 Target V2
algorithm、Quality Gate、proposal ratio、temperature、uniform mix、SafetyCost、loss 或 target
generation strategy，也没有进入 Phase 8。

## A. 实际 Sample Manifest

真实 dataset split 为 train 360,000 observations、validation 40,000 observations，包含 4 个
environment，每个 environment 有 10 个 scene：

| Environment ID | Name | Train selected | Val selected | Scenes |
| ---: | --- | ---: | ---: | ---: |
| 0 | cave | 250 | 50 | 10 |
| 1 | forest | 250 | 50 | 10 |
| 2 | pillar | 250 | 50 | 10 |
| 3 | wall | 250 | 50 | 10 |

采样固定 seed 为 `79`；validation 使用派生 seed `80`。按真实 `environment ID × scene ID`
共 40 层无放回采样，train 每层恰好 25 条、val 每层恰好 5 条，因此没有假设或重写
dataset split。逐 observation 的 sample ID、environment、scene、split-local index 和图像路径保存在：

- `outputs/flow_phase7_9/sample_manifest.json`
- `flow_targets_v2_scaleup/metadata.yaml`

独立 cache 位于 `flow_targets_v2_scaleup/`，实际生成 1000 train + 200 val `.npz`。脚本对
`flow_targets/` 和 `flow_targets_v2/` 做生成前后逐文件 SHA256 比较，两者均未改变。

## B. Overall V2 Audit

统计单位为 observation × primitive，train 15,000 groups，val 3,000 groups。

| Metric | Train | Val |
| --- | ---: | ---: |
| Mean J_AERO | 2.257261 | 2.356217 |
| Mean J_best | 1.972027 | 2.047115 |
| Mean J_expected | **2.056267** | **2.135754** |
| Mean expected gain | **+0.200994** | **+0.220464** |
| Median expected gain | +0.051962 | +0.048813 |
| J_expected <= J_AERO + 1e-6 | **100.0%** | **100.0%** |
| Mean / max P_worse | **0 / 0** | **0 / 0** |
| Mean P_better | 0.710867 | 0.676333 |
| Mean / median N_eff | 3.365 / 2.000 | 3.290 / 1.998 |
| Mean entropy (nats) | 0.888559 | 0.859310 |
| Mean max target weight | 0.599275 | 0.617098 |
| Weighted diversity, all groups (m) | 0.735975 | 0.735744 |
| Unweighted diversity, all groups (m) | 0.947056 | 0.953969 |
| Weighted diversity, R>=2 only (m) | **1.308012** | **1.361648** |
| Unweighted diversity, R>=2 only (m) | **1.683157** | **1.765520** |

硬逻辑条件全部通过：`P_worse=0`、`P_beyond_tolerance=0`，且 18,000/18,000 groups
满足 `J_expected <= J_AERO + 1e-6`。Mean N_eff 约 3.3；median 约 2 是 variable-R 和
singleton/fallback 的结果，不是所有 teacher weight 向单一 target 集中。R>=2 groups 的
weighted diversity 仍为 1.31-1.36m。

## C. Environment-Wise Audit

| Split | Env | Observations | Gain | P_worse | R>=2 | Fallback | Mean N_eff | Weighted div. (m) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Train | 0 cave | 250 | +0.231383 | 0 | 54.11% | 31.01% | 3.179 | 0.711 |
| Train | 1 forest | 250 | +0.183385 | 0 | 42.85% | 41.73% | 2.713 | 0.577 |
| Train | 2 pillar | 250 | +0.224683 | 0 | 71.33% | 15.44% | 4.202 | 1.008 |
| Train | 3 wall | 250 | +0.164524 | 0 | 56.77% | 27.47% | 3.364 | 0.647 |
| Val | 0 cave | 50 | +0.277577 | 0 | 49.47% | 35.60% | 2.973 | 0.699 |
| Val | 1 forest | 50 | +0.283471 | 0 | 47.07% | 43.07% | 2.966 | 0.697 |
| Val | 2 pillar | 50 | +0.182201 | 0 | 70.67% | 18.13% | 4.286 | 0.993 |
| Val | 3 wall | 50 | +0.138605 | 0 | 48.93% | 32.67% | 2.936 | 0.554 |

所有 environment 的 train/val mean expected gain 均为正，没有 environment 质量失败。
覆盖能力有明确环境依赖：forest fallback 最高且 R>=2 最低；pillar fallback 最低且多模态
support 最强。forest 仍保持正 gain、零 worse mass 和约 43%-47% 的 R>=2，因此当前表现是
proposal coverage 较弱，不是 Quality Gate 失效或 teacher 全局塌缩。正式 cache 阶段应继续
单独监控 forest，不能只看总体平均。

## D. Scene-Wise 异常

Train 每 scene 有 25 observations（375 groups），可用于较稳定的相对比较：

| Scene | Gain | Fallback | R>=2 | Mean N_eff | Weighted div. (m) |
| --- | ---: | ---: | ---: | ---: | ---: |
| forest/3 | +0.124195 | **52.27%** | 34.67% | 2.349 | 0.443 |
| forest/0 | +0.165049 | 47.47% | 38.13% | 2.542 | 0.503 |
| forest/7 | +0.163947 | 45.87% | 37.33% | 2.387 | 0.511 |
| wall/4 | **+0.058257** | 34.67% | 49.07% | 2.846 | 0.448 |

Val 每 scene 只有 5 observations（75 groups），以下只作为需要继续监控的线索：

| Scene | Gain | Fallback | R>=2 | Mean N_eff | Weighted div. (m) |
| --- | ---: | ---: | ---: | ---: | ---: |
| forest/5 | +0.032125 | 70.67% | 24.00% | 1.835 | 0.219 |
| forest/9 | +0.035628 | 70.67% | 16.00% | 1.553 | 0.150 |
| wall/4 | +0.035330 | 60.00% | 21.33% | 1.770 | 0.221 |
| cave/8 | +0.087368 | 53.33% | 33.33% | 2.454 | 0.290 |

没有 scene 出现负 mean gain 或非零 `P_worse`。forest/3 的 train 结果支持 forest
proposal coverage 偏弱这一总体判断；val 极值因单 scene 样本较少，不能单独判定失败。

## E. Target-Count Distribution

| Split | R=1 | R=2 | R=3-4 | R=5-8 | Mean R | R>=2 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Train | 6,560 (43.73%) | 1,350 (9.00%) | 1,794 (11.96%) | 5,296 (35.31%) | 3.631 | **56.27%** |
| Val | 1,379 (45.97%) | 259 (8.63%) | 327 (10.90%) | 1,035 (34.50%) | 3.582 | **54.03%** |

R>=2 在两个 split 都超过一半，未发生大规模 support collapse。R=1 包含合法 singleton
qualified group 和 fallback group，并非全部 fallback。

## F. Fallback 与 Qualified Proposal Distribution

| Split | Q=0 / fallback | Q=1 | Q=2 | Q=3-4 | Q=5-8 | Q>=9 | Median Q |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Train | 4,337 (28.91%) | 2,223 | 1,350 | 1,794 | 1,874 | 3,422 | 2 |
| Val | 971 (32.37%) | 408 | 259 | 327 | 339 | 696 | 2 |

Fallback 与 `quality_qualified_count=0` 完全一致，fallback target 是 deterministic AERO，
因此 gain 为 0 且不会引入差于 AERO 的概率质量。Train fallback 比 debug 低 1.09
percentage points；val 高 5.70 points。Phase 7.8 val 只有 30 groups，而本轮有 3,000 groups，
所以本轮 32.37% 是更可信的基线。该增幅没有伴随 gain、N_eff 或 weighted diversity 恶化。

## G. Source Distribution

### Selected target count ratio

| Split | AERO-centered | Anchor-centered | Sobol | AERO fallback |
| --- | ---: | ---: | ---: | ---: | ---: |
| Train | 63.82% | 11.11% | 17.11% | 7.96% |
| Val | 61.72% | 10.57% | 18.68% | 9.04% |

### Weighted probability mass

| Split | AERO-centered | Anchor-centered | Sobol | AERO fallback |
| --- | ---: | ---: | ---: | ---: |
| Train | 55.69% | 5.89% | 9.51% | 28.91% |
| Val | 51.62% | 5.59% | 10.42% | 32.37% |

### Best proposal source

| Split | AERO-centered | Anchor-centered | Sobol |
| --- | ---: | ---: | ---: |
| Train | 83.43% | 6.52% | 10.05% |
| Val | 83.10% | 5.70% | 11.20% |

Scale-up 与 debug 的 source 结论一致：AERO-centered 是主要高质量 proposal 来源；Anchor
和 Sobol 仍提供非零 selected support，但相对其 proposal 配额效率较低。本轮按约束不改变
25/25/50 allocation。

## H. Performance / Cache Throughput

当前运行设备为 CPU，M=256；候选数按 `observations × 15 × 256` 计。

| Split | Observations | Proposals | Wall time | Obs/s | Total proposals/s | Cost-only proposals/s | Cache bytes |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Train | 1,000 | 3,840,000 | 19.84s | 50.41 | 193,592 | 363,230 | 9,327,712 |
| Val | 200 | 768,000 | 3.96s | 50.56 | 194,140 | 363,976 | 1,850,461 |

以上 wall time 不含一次性的 dataset 和 40 个 ESDF map 加载。按当前吞吐线性外推完整
360k/40k split，需评估约 15.36 亿 proposals、约 2.2 小时计算，并生成约 3.7 GB 压缩
cache；正式生成时仍应记录实际时间和磁盘占用。

## I. 与 Phase 7.8 Debug Audit 对比

| Metric | Train debug | Train scale-up | Val debug | Val scale-up |
| --- | ---: | ---: | ---: | ---: |
| Mean gain | +0.1735 | **+0.2010** | +0.1824 | **+0.2205** |
| Median gain | +0.0688 | +0.0520 | +0.0536 | +0.0488 |
| Mean P_worse | 0 | **0** | 0 | **0** |
| Mean N_eff | 3.717 | 3.365 | 3.059 | 3.290 |
| R>=2 | 64.00% | 56.27% | 56.67% | 54.03% |
| Fallback | 30.00% | 28.91% | 26.67% | 32.37% |
| Weighted diversity, all (m) | 0.829 | 0.736 | 0.607 | 0.736 |

Debug 的 150/30 groups 只能做方向验证。扩大到 15,000/3,000 groups 后，硬质量约束保持
完全成立，平均 gain 反而提高。Train R>=2 下降 7.73 points，但仍有 56.27%；val 下降仅
2.63 points。结合 R>=2 group 的 diversity 不降，可判断没有 scale-up mode collapse。

## J. 是否建议生成正式 V2 Training Cache

**建议生成，但不在本轮执行。** 理由：

- 所有 hard logical acceptance 均通过；
- train/val 以及全部 4 个 environment 的 mean expected gain 均为正；
- N_eff、R>=2 和 multimodal diversity 没有系统性塌缩；
- fallback 的环境差异可解释为 proposal coverage 差异，未破坏 teacher quality。

正式生成应继续使用完全相同的 V2 配置和固定完整 manifest，并保留 environment/scene audit。
forest 应设为重点监控项；若正式全集出现负 environment gain 或 `P_worse>0`，应停止并先查
teacher/proposal coverage，而不是训练 Flow。

## K. 是否建议 Fresh Flow V2 Training

**在正式 V2 training cache 生成并通过同样 audit 后，建议开始 fresh Flow V2 training。**
实验应为：

`pretrained AERO representation + randomly initialized Flow Head + q_V2`

不应续训 V1 Flow checkpoint。这样才能把后续 Flow 的拟合、多模态保持能力和 V2 teacher
质量分开归因。Phase 7.9 本轮没有启动该训练，也没有进入 Phase 8。

## 验证与产物

- `python -m unittest tests.test_flow_phase7_9 tests.test_flow_phase7_8 tests.test_flow_phase7_7`：7/7 passed。
- 完整逐 group、environment、environment×scene 结果：`outputs/flow_phase7_9/phase7_9_audit.json`。
- 独立 train/val audit：`outputs/flow_phase7_9/train_audit.json`、`val_audit.json`。
- Scale-up cache：`flow_targets_v2_scaleup/`，1000 train + 200 val files。
- V1 和 debug V2 cache 生成前后哈希完全一致。

停止于 Phase 7.9。未训练 Flow，未执行 git commit 或 git push。
