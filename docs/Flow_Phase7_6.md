# Phase 7.6: Target Weight Audit

本轮只审计现有 train/val target cache 与 GPU 1000-update tiny-overfit 产物。
没有继续训练，没有修改 Flow、target cache、target generation、loss 或 SafetyLoss，
没有进入 Phase 8，也没有执行 git commit/push。

## 1. 输入与统计口径

- Target cache：`flow_targets/`，train 10 observations / 150 primitive groups，
  val 2 observations / 30 primitive groups；所有 group 均有 8 个 valid targets。
- Flow：`outputs/flow_phase7_5_gpu1000/tiny_001000.pt`，固定 K=32、Euler=4 的
  update=1000 diagnostic。
- `J_j` 和 `w_j` 直接读取未修改 cache。cached weights 按
  `T=0.5, uniform_mix=0.2` 重建的最大误差为 train `1.09e-7`、val `6.74e-8`。
- `J_AERO` 读取同一 GPU Phase 7.5 run 中按 observation × primitive 保存的
  deterministic AERO 代价。它是 `chunk_size=1` 重算值；target cost 是 cache 生成时的值。
  这是对“现有 cache”的审计，但仍继承 Phase 7.5 已记录的 SafetyLoss batching-context
  敏感性，不能把非常接近零的 gain 解释成高精度排序结论。
- 每个 group 等权汇总。`P_worse/P_better` 严格使用 `>` / `<`。
- entropy 使用自然对数，8 个均匀 target 的最大值为 `ln(8)=2.07944`。
- 物理终端位置取 cached `target_descriptor[..., 3:6]`。加权 diversity 严格按
  `sum_{i != j} w_i w_j ||p_i-p_j||` 计算；对角线距离为零。

完整逐 group 数据、反事实和敏感性结果：
`outputs/flow_phase7_6/target_weight_audit.json`。
可复现入口：`python eval/target_weight_audit.py`。

## 2. Train / Val 汇总

定义 expected gain 为 `J_AERO - J_expected`，正值表示 target teacher 优于 AERO。

| Metric | Train | Val |
| --- | ---: | ---: |
| Mean J_AERO | 2.267333 | 3.052005 |
| Mean J_expected | 2.617798 | 3.474059 |
| Mean expected gain | **-0.350465** | **-0.422055** |
| Median expected gain | **-0.443101** | **-0.477315** |
| J_expected < J_AERO | **10.667%** | **13.333%** |
| Mean best target cost | 2.141855 | 2.971662 |
| Best target < J_AERO | 55.333% | 50.000% |
| Mean P_worse | **0.713675** | **0.724931** |
| Median P_worse | 0.697919 | 0.843611 |
| Mean P_better | 0.286325 | 0.275069 |
| Mean N_eff | 4.497147 | 3.739020 |
| Median N_eff | 4.599647 | 3.585265 |
| Mean max target weight | 0.397813 | 0.453278 |
| Mean weight entropy (nats) | 1.724477 | 1.593969 |
| Weighted target terminal-position diversity (m) | 2.093264 | 2.073453 |

关键现象：虽然 mean best target cost 略优于 AERO，但概率质量没有主要落在这些 best
targets 上。约 71%-72% 的 teacher probability 位于比 deterministic AERO 更差的 targets，
所以当前 `q_target` 的期望代价明显差于 AERO。

## 3. N_eff Histogram

| N_eff interval | Train count (%) | Val count (%) |
| --- | ---: | ---: |
| [1,2) | 2 (1.333%) | 0 (0.000%) |
| [2,3) | 23 (15.333%) | 8 (26.667%) |
| [3,4) | 23 (15.333%) | 13 (43.333%) |
| [4,5) | 45 (30.000%) | 5 (16.667%) |
| [5,6) | 40 (26.667%) | 2 (6.667%) |
| [6,7) | 15 (10.000%) | 2 (6.667%) |
| [7,8] | 2 (1.333%) | 0 (0.000%) |

Teacher 不是接近 one-hot：train 通常约 4-6 个有效概率目标，val 多数约 2-4 个。
但 val 比 train 更集中，和更高的 mean max weight、更低的 entropy 一致。

## 4. GPU 1000-update Flow Diversity

| Metric | Train | Val |
| --- | ---: | ---: |
| Unweighted target diversity (Phase 7.5, m) | 3.062443 | 3.371549 |
| Uniform discrete teacher diversity (m) | 2.679637 | 2.950106 |
| Weighted target diversity (requested formula, m) | **2.093264** | **2.073453** |
| Conditional diversity given different discrete targets (m) | 2.781036 | 2.975458 |
| GPU update-1000 Flow diversity (m) | **1.628856** | **1.615353** |
| Flow / weighted teacher | **0.778142** | **0.779064** |
| Unweighted target -> Flow total drop (m) | 1.433586 | 1.756196 |
| Drop from discrete self-repeat (m) | 0.382805 | 0.421444 |
| Drop from nonuniform weight concentration (m) | 0.586373 | 0.876653 |
| Total drop from teacher probability law (m) | 0.969179 | 1.298097 |
| Residual Flow below weighted teacher (m) | **0.464408** | **0.458100** |
| Nonuniform-weight share of total drop | 40.902% | 49.918% |
| Full teacher-probability share of total drop | 67.605% | 73.915% |

`conditional diversity` 将 weighted diversity 除以 `1-sum(w^2)`，只用于说明离散 teacher
重复抽到同一 target 所带来的零距离概率。主结论仍使用用户指定的未条件化公式。

结论不是二选一：若把离散 self-repeat 和非均匀权重一起视为 teacher probability law，
teacher 解释了大多数下降；其中单独由非均匀权重集中解释的是 train 40.9%、val 49.9%。
Flow 只保留约 78% 的 weighted teacher diversity，train/val 都还存在约
0.46m 的额外收缩。因此没有证据支持“完全/灾难性 mode collapse”，但存在稳定的
under-dispersion，不能把当前下降全部视为正确学习 teacher。

## 5. uniform_mix=0.2 归因

从 cached weights 精确反解 pure softmax 权重，构造 `uniform_mix=0` 反事实；只做计算，
没有写回 cache。

| Metric | Train actual | Train no-mix | Val actual | Val no-mix |
| --- | ---: | ---: | ---: | ---: |
| Mean J_expected | 2.617798 | 2.498165 | 3.474059 | 3.294184 |
| Mean expected gain | -0.350465 | -0.230832 | -0.422055 | -0.242179 |
| Mean P_worse | 0.713675 | 0.670844 | 0.724931 | 0.678038 |
| Mean P_better | 0.286325 | 0.329156 | 0.275069 | 0.321962 |
| Mean N_eff | 4.497147 | 3.695724 | 3.739020 | 2.943432 |
| Weighted diversity (m) | 2.093264 | 1.822243 | 2.073453 | 1.645624 |

`uniform_mix=0.2` 的直接效果：

| Change caused by uniform mix | Train | Val |
| --- | ---: | ---: |
| J_expected increase | **+0.119633** | **+0.179875** |
| P_worse increase | **+0.042831** | **+0.046892** |
| N_eff increase | +0.801422 | +0.795588 |
| Weighted diversity increase (m) | +0.271021 | +0.427829 |
| Absolute uniform-branch mass assigned to worse targets | **0.177000** | **0.182500** |
| Absolute uniform-branch mass assigned to better targets | 0.023000 | 0.017500 |

原因是 selected set 中按数量计约 88.5% train / 91.25% val targets 比 AERO 更差。
uniform branch 因而几乎全部用于提高高 cost target 的概率。它确实增加 diversity 和 N_eff，
但在当前 cache 上，`0.2` 对质量目标过强。

同时，去掉 uniform mix 后 `J_expected` 仍比 AERO 差 0.231 train / 0.242 val，
所以 uniform mix 是放大器，不是根因。当前 `T=0.5` 的 pure cost softmax 本身仍太平，
而 selected target set 中差于 AERO 的候选占比也很高。

## 6. Weight Sensitivity（仅反事实）

| T / mix | Train gain | Train N_eff | Train div (m) | Val gain | Val N_eff | Val div (m) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.50 / 0.20 (current) | -0.350465 | 4.497 | 2.093 | -0.422055 | 3.739 | 2.073 |
| 0.50 / 0.00 | -0.230832 | 3.696 | 1.822 | -0.242179 | 2.943 | 1.646 |
| 0.25 / 0.00 | +0.003368 | 1.982 | 1.050 | -0.011902 | 1.749 | 0.703 |
| 0.10 / 0.00 | +0.110685 | 1.230 | 0.344 | +0.067027 | 1.191 | 0.188 |

简单降低 temperature 能改善 expected cost，但会把 `N_eff` 压到接近 1 并严重破坏
teacher diversity。因此不应把 `T` 降低到 0.1 当作直接修复；这会用 teacher collapse
换取期望代价。

## 7. 对四个问题的回答

1. **是真 mode collapse，还是 teacher weight 集中？**
   Teacher probability law（离散 self-repeat + 非均匀权重）解释 train 67.6%、val 73.9%
   的 unweighted-target-to-Flow drop；其中非均匀权重集中单独解释 40.9%/49.9%。
   但 Flow 仍比 weighted teacher 低约 22%、绝对低约 0.46m。
   因此是“teacher 集中为主 + Flow 额外收缩”，仅凭 diversity 尚不能断言完全 mode collapse。

2. **当前 q_target 的期望 cost 是否优于 deterministic AERO？**
   否。train/val mean expected gain 分别为 `-0.350/-0.422`，仅 10.7%/13.3% groups
   的 `J_expected < J_AERO`。

3. **uniform_mix=0.2 是否给高 cost target 分配过多概率？**
   对当前 cache 是。uniform branch 有 17.7%/18.25% 的绝对概率直接落到 worse targets，
   使 `J_expected` 增加 0.120/0.180、`P_worse` 增加 4.28/4.69 个百分点。
   它换来了约 0.8 N_eff 和 0.27/0.43m diversity，但当前质量代价过高。

4. **当前 target weighting 是否需要修改？**
   **需要在进入后续阶段前重新设计/标定，但本轮不修改。** 当前 weighting 不满足
   “期望上优于 AERO”，而单纯降低 T 又会把 teacher 压成近 one-hot。下一轮应把
   `expected gain`、`P_worse` 与最低 `N_eff/diversity` 作为联合约束，优先审计较低或
   quality-gated uniform mass，而不是只调低 temperature。由于 val 只有 30 groups，
   最终超参数结论还必须在更大 cache 上复核。

## 8. 停止点

Phase 7.6 诊断完成。没有继续训练，没有修改任何训练逻辑或已有 cache，停止于此。
