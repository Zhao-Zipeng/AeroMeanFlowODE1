# Flow Phase 8: Weak Planning Refinement

## 结论

Phase 8 正式 GPU run 已完成。以 Phase 7.10C `flow_fresh_best.pt` 为 update 0，在保持 Target V2 和 non-Flow 参数不变的前提下，弱 planning refinement 将固定验证集的 **Best-of-4 true planning cost 从 `2.067619` 降至最佳 `2.055459`（`-0.588%`）**。

同时 weighted `D_TF` 没有恶化，最佳 checkpoint 从 `0.524985` 改善至 `0.518202`；R>=2 diversity ratio 从 `0.7995` 提升至 `0.8522`。因此本轮没有出现 planning-induced mode contraction。

改进幅度较小，且 raw out-of-range 从 `2.067%` 上升至 `2.479%`。Phase 8 可以判定为通过，但不应把 Flow 相对 deterministic AERO 的全部优势归因于 `L_plan`：绝大部分优势在 update 0 已经存在。

## A. Run Configuration

- 初始化：`outputs/flow_phase7_10C/flow_fresh_best.pt`，不是 fresh Flow。
- 训练：3 epochs，`5625` updates/epoch，实际 `16875` updates。
- Samples consumed：`1080000`；batch size：`64`；device：`cuda:0`。
- Optimizer：Adam；learning rate：`3e-4`；无 scheduler；无 gradient accumulation。
- Objective：`L_total = L_FM + 0.01 * L_plan`。
- Planning：`K_plan=4`，detached per-primitive SoftMin，`tau_plan=0.2`，Euler steps `4`。
- Planning metrics 使用 Best-of-4；distribution diagnostics 保持固定 `K_eval=8`。
- 用时：`614.84 s`。

## B. Integrity Audit

- Total parameters：`12664296`；trainable parameters：`189257`。
- Trainable parameter names 全部属于 `flow_head.*`。
- CandidateCostHead、AERO backbone、MoE 和 deterministic head 均冻结。
- Non-Flow SHA256：`a3ededc4711d5ae99fed7fa8d8ea360b9fce2c1b7c8b74755edab10072ac6964`，训练前后完全一致。
- Source Flow state SHA256：`78fc058820169e72efcf76d855573ac4759b23bfa8ac88072ffdb95daaec8f01`。
- Final Flow state SHA256：`be85cdec282aab54fe0640da1cb61b7395c1b9977886d23783da504dc05eab5e`。
- Target V2 cache inventory 前后一致，read-only audit：`True`。
- NaN/Inf updates：`0`；valid primitive/candidate ratio：`1.0 / 1.0`。
- Final checkpoint round-trip exact：`True`。

## C. Optimization Behavior

| Metric | First 1000 updates | Last 1000 updates | Change |
|---|---:|---:|---:|
| rolling `L_total` | 0.343036 | 0.339585 | -1.01% |
| rolling `L_FM` | 0.321878 | 0.318500 | -1.05% |
| rolling `L_plan` | 2.115769 | 2.108484 | -0.34% |

Epoch mean `L_plan` 为 `2.110809 -> 2.109754 -> 2.109297`。它只缓慢下降且 batch noise 明显，不能单独作为成功证据；固定诊断集上的 true planning cost 才是主要判断依据。

Full validation FM 从 update 0 的 `0.325883` 降至 final 的 `0.319961`（`-1.82%`），最低值为 update 14000 的 `0.319541`。因此 `L_FM` 保持稳定，并略有改善，没有被弱 planning objective 破坏。

## D. Planning Quality

固定验证集包含 `3000` 个 observation x primitive groups，AERO deterministic baseline 在所有 checkpoint 上固定为 `J_AERO=4.610204`。

| Checkpoint | Best-of-4 cost | Mean generated cost | Mean gain vs AERO | Median gain | Strict beat AERO |
|---|---:|---:|---:|---:|---:|
| update 0 | 2.067619 | 2.268455 | 2.542585 | 2.353956 | 98.433% |
| best, update 15000 | **2.055459** | 2.250573 | **2.554745** | 2.363660 | **98.533%** |
| final, update 16875 | 2.055468 | **2.245577** | 2.554736 | 2.360752 | 98.500% |

相对 update 0：

- Best-of-4 cost 最佳改善 `0.012160`（`0.588%`）。
- Final Best-of-4 cost 改善 `0.012151`（`0.588%`）。
- Final mean generated cost 改善 `0.022878`（`1.009%`）。
- Strict beat-AERO 比例增加 `0.067` percentage point；最佳时增加 `0.100` percentage point。

Flow 对 AERO 的 mean gain 最终为 `2.554736`，但 update 0 已有 `2.542585`。所以 Phase 8 新增的 gain 只有 `0.012151`，不能把总 gain 解释为 planning refinement 的贡献。

### Best Candidate Cost Components

| Checkpoint | `J_safe` | `J_smooth` | `J_goal` | `J_total` |
|---|---:|---:|---:|---:|
| update 0 | 1.319342 | 0.313448 | 0.434829 | 2.067619 |
| best, update 15000 | 1.319974 | 0.311880 | 0.423605 | 2.055459 |
| final, update 16875 | 1.319406 | 0.311633 | 0.424429 | 2.055468 |

改善主要来自 goal cost，其次是 smooth cost；safety cost 基本不变。这说明本轮没有通过牺牲 safety component 获得主要收益。

## E. Distribution and Diversity

| Checkpoint | Fixed val FM | `D_FT` | weighted `D_TF` | physical weighted `D_TF` | R>=2 diversity ratio | Raw OOR |
|---|---:|---:|---:|---:|---:|---:|
| update 0 | 0.314943 | 0.547862 | 0.524985 | 0.618985 m | 0.7995 | 2.067% |
| best, update 15000 | **0.305760** | 0.550021 | **0.518202** | **0.599474 m** | **0.8522** | 2.479% |
| final, update 16875 | 0.306931 | **0.542088** | 0.519132 | 0.606408 m | 0.8070 | 2.490% |

最佳 checkpoint 的 weighted `D_TF` 相对 update 0 改善 `1.292%`，final 改善 `1.115%`。Final `D_FT` 也改善 `1.054%`；best 的 `D_FT` 仅波动恶化 `0.394%`。R>=2 diversity ratio 没有持续下降，更没有接近 `0.6`；最佳时反而提高 `0.0527`。

结论：没有 planning-induced mode contraction。`L_plan` 带来的 planning concentration 在当前尺度上可接受，且覆盖指标总体略有改善。

## F. Boundary Audit

Global raw out-of-range 从 `2.067%` 上升至 best 的 `2.479%`、final 的 `2.490%`，增加约 `0.42` percentage point。它仍处于低个位数，但属于轻微且可识别的恶化。

| Dimension | Update 0 | Best 15000 | Final 16875 |
|---|---:|---:|---:|
| delta_yaw | 6.242% | 1.675% | 3.996% |
| delta_pitch | 4.192% | 5.421% | 5.275% |
| radius | 2.071% | 5.421% | 4.250% |
| vx | 3.900% | 8.163% | 7.488% |
| vy | 0.279% | 0.329% | 0.275% |
| vz | 0.313% | 0.204% | 0.188% |
| ax | 0.054% | 0.038% | 0.054% |
| ay | 1.158% | 0.833% | 0.717% |
| az | 0.396% | 0.225% | 0.167% |

主要风险是 `vx` 接近翻倍，radius 和 pitch 也上升；yaw 和多个 acceleration 维度改善。Raw extrema 从 `[-1.242, 1.373]` 收窄至 final `[-1.106, 1.186]`，说明越界频率增加但极端越界幅度没有扩大。

## G. Environment-Wise Result

| Environment | Best-of-4 cost: update 0 -> final | Relative improvement | weighted `D_TF`: update 0 -> final | Diversity ratio: update 0 -> final | OOR: update 0 -> final |
|---|---:|---:|---:|---:|---:|
| cave | 2.585919 -> 2.581672 | 0.164% | 0.539828 -> 0.537208 | 0.7298 -> 0.7254 | 2.230% -> 2.298% |
| forest | 2.732872 -> 2.720477 | 0.454% | 0.481926 -> 0.476539 | 0.7877 -> 0.7637 | 3.091% -> 3.152% |
| pillar | 1.350934 -> 1.331477 | **1.440%** | 0.620737 -> 0.609638 | 0.8260 -> 0.8597 | 1.267% -> 2.461% |
| wall | 1.600752 -> 1.588247 | 0.781% | 0.457451 -> 0.453141 | 0.8589 -> 0.8693 | 1.681% -> 2.048% |

四个 environment 的 Best-of-4 cost 和 weighted `D_TF` 均改善，因此 planning 改善方向一致。幅度不均匀：pillar 改善最大，同时也是 boundary 增幅最大的环境；cave 改善最小。

## H. Diagnostic Timeline

| Update | Best-of-4 cost | Mean generated cost | Fixed val FM | `D_FT` | weighted `D_TF` | R>=2 ratio | Raw OOR |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 2.067619 | 2.268455 | 0.314943 | 0.547862 | 0.524985 | 0.7995 | 2.067% |
| 2500 | 2.057761 | 2.259659 | 0.307580 | 0.550563 | 0.519142 | 0.8512 | 2.273% |
| 5000 | 2.055799 | 2.244845 | 0.306630 | 0.542909 | 0.518641 | 0.7947 | 2.733% |
| 7500 | 2.057968 | 2.253145 | 0.305784 | 0.547557 | 0.518413 | 0.8160 | 2.371% |
| 10000 | 2.059825 | 2.258522 | 0.306718 | 0.551029 | 0.519513 | 0.8326 | 1.874% |
| 12500 | 2.055995 | 2.248111 | 0.306681 | 0.540978 | 0.518569 | 0.8044 | 2.108% |
| 15000 | **2.055459** | 2.250573 | **0.305760** | 0.550021 | **0.518202** | **0.8522** | 2.479% |
| 16875 | 2.055468 | **2.245577** | 0.306931 | **0.542088** | 0.519132 | 0.8070 | 2.490% |

Best-of-4 在 update 5000 后基本进入 `2.055-2.060` 平台。继续延长同一 Phase 8 配置的预期收益有限。

## I. Required Questions

1. **`L_FM` 是否保持稳定？** 是。Full val FM 改善 `1.82%`，fixed diagnostic FM 改善 `2.54%`，没有退化。
2. **`L_plan` 是否下降？** 仅轻微下降。首尾 1000-update rolling mean 改善 `0.34%`，epoch mean 单调但幅度只有约 `0.07%`；信号较弱。
3. **Best-of-K true cost 是否改善？** 是。Best-of-4 从 `2.067619` 降至 `2.055459`，改善 `0.588%`。
4. **相对 deterministic AERO 的 gain？** 最佳 mean gain 为 `2.554745`，median gain 为 `2.363660`，`98.533%` groups 严格优于 AERO。Phase 8 自身只新增约 `0.012160` mean gain。
5. **weighted `D_TF` 是否恶化？** 否。最佳改善 `1.292%`，final 改善 `1.115%`。
6. **Diversity ratio 是否明显下降？** 否。`0.7995 -> 0.8522` at best，final 为 `0.8070`。
7. **Boundary 是否恶化？** 轻微恶化。Global 增加约 `0.42` percentage point，重点是 `vx`、radius、pitch；仍在低个位数。
8. **四个 environment 是否一致改善？** 是。四个环境 Best-of-4 cost 和 weighted `D_TF` 都改善，但 pillar 的 boundary 代价更明显。
9. **是否出现 planning-induced mode contraction？** 否。Coverage 和 weighted coverage 没有同步恶化，diversity ratio 也未持续下降。
10. **是否建议进入 CandidateCostHead 阶段？** 建议。Phase 8 已证明弱 true-cost refinement 可带来小幅、一致的 planning 改善且未破坏多模态覆盖；同一配置已平台化，不建议继续延长。后续应从 `flow_plan_best.pt` 开始，并继续单独监控 boundary，尤其是 `vx`。

## J. Checkpoints and Selection

- Best checkpoint：`outputs/flow_phase8_plan/flow_plan_best.pt`，对应 update `15000`。
- Best selection metric：fixed validation mean Best-of-4 true planning cost。
- Final checkpoint：`outputs/flow_phase8_plan/flow_plan_final.pt`，update `16875`。
- Best 与 final 的 planning cost 仅差 `0.000009`；best 同时有更好的 weighted `D_TF` 和 diversity ratio，因此后续优先使用 best。

本阶段未修改 Target V2、SafetyCost、Flow architecture 或 normalized 9D，未训练 CandidateCostHead，未加入 DRO，未进入 ROS，也未执行 git commit/push。
