# Phase 7.5: Flow Distribution Diagnostics

本轮完成分布诊断和 20 次额外 CPU 更新的 tiny-set 功能检查，停止于 Phase 7.5。
未修改 Flow Head、FM 公式、Gaussian noise、normalized 9D、15 primitives、projection、
target generation strategy 或默认 Euler steps。未进入 Phase 8，未执行 git commit/push。

## A-B. 文件与接口

本轮只新增以下代码和报告，Phase 1-7 文件保留原样：

| 文件 | 功能与新增接口 |
| --- | --- |
| `eval/flow_distribution_metrics.py` | `dimension_statistics`、`nearest_set_distances`、`per_group_diversity`、`distribution_metrics`、`compare_aero_target_costs`、`euler_diagnostic_sweep` |
| `eval/flow_distribution_diagnostics.py` | 独立 CLI；`load_flow_artifact`、`load_fixed_sets`、`fixed_diagnostic_noise`、`reproduce_phase7`、`aero_cost_diagnostics`、`tiny_overfit`、`fixed_fm_loss`、绘图和输入/冻结状态 hash 校验 |
| `tests/test_flow_phase7_5.py` | 7 项新增测试，涵盖解析数值、padding、primitive 隔离、Euler sweep、checkpoint 兼容和 tiny training |
| `docs/Flow_Phase7_5.md` | 本报告 |

实际产物目录：`outputs/flow_phase7_5_diagnostics/`。
包含 `experiment.json`、`phase7_reproduction.json`、`diagnostic_noise.pt`、
`euler_sweep_before.json`、`euler_sweep_after.json`、`aero_target_costs.json`、
`tiny_metrics.jsonl`、`tiny_training.json`、逐次 diagnostic JSON/checkpoint、
`unchanged_inputs.json`、train/val before/after PNG 和 `diagnostic_summary.png`。
这些 outputs 被原 `.gitignore` 忽略，但文件已保存，可直接查看。

旧 checkpoint 的 optimizer LR 保存为 `ruamel.yaml.scalarfloat.ScalarFloat`。
诊断 loader 只在局部 `safe_globals([ScalarFloat])` 上下文读取该类型，继续使用
`weights_only=True`，新 diagnostic checkpoint 的 LR 转成等值普通 float。
原 checkpoint 没有被修改。

## 运行条件、复现与统计口径

- CPU；PyTorch 2.7.0+cu128，CUDA 不可用。
- 原 AERO：`saved/YopoDROMoE_27/epoch150.pth`；Flow：`outputs/flow_phase5_7_smoke/flow_smoke.pt`。
- 保留原 10 train + 2 val observations 和对应 target cache，没有重新生成 cache。
- 原 Phase 7 的 K=8 validation noise、observation 和 diagnostic 已逐项复现，最大绝对误差 **0**。
  复现 val FM loss=1.0202462673、sample diversity=4.1063184738m、clamp=26.57407522%。
- 本轮主诊断 K=32，seed=75，noise 根据稳定 sample ID 生成并保存，同一 observation 在
  不同 checkpoint / Euler steps 下使用完全相同的标准 Gaussian noise。K_train/K_test 未变。
- nearest-set distance 仅比较同一 observation / primitive，不跨 primitive 寻找 nearest target。
  先计算每个有效 group 的均值，再对 group 等权平均；train 有 150 groups，val 有 30 groups。
- target 统计采用所有有效 selected targets 的无权 set 统计，padding 排除；std 为 population std。
  这评估 selected set 的几何位置与覆盖，不等价于验证 target_weights 所定义概率质量已拟合。
- `D_FT` 和 `D_TF` 使用最终 projection 后的 samples；raw 输出单独做越界统计。
- diversity 使用 physical terminal XYZ 的组内 pairwise distance，不再混用含 velocity 的 9D descriptor。
  target 少于两条的 group 不参与 pair diversity；没有 valid target 的 group 不参与 nearest metrics。
  整个输入没有有效 target 时明确报错，不制造“距离为零”的成功结果。
- 全文的 valid target 指 numerically valid / trajectory-evaluable selected target，
  不自动表示 collision-free、safe 或 binary feasible。

## C-D. Target 九维统计

以下均为原 selected target cache，boundary 定义为 `abs(x)>=0.999`。

### Train: 10 observations, 1200 selected targets

| Dimension | Min | Max | Mean | Std | Boundary % |
| --- | ---: | ---: | ---: | ---: | ---: |
| delta_yaw | -1.00000 | 1.00000 | -0.01435 | 0.60806 | 8.833 |
| delta_pitch | -1.00000 | 1.00000 | 0.07519 | 0.59707 | 8.667 |
| radius | -1.00000 | 1.00000 | -0.00219 | 0.54009 | 4.750 |
| vx | -0.95500 | 1.00000 | 0.35530 | 0.48062 | 11.417 |
| vy | -1.00000 | 1.00000 | 0.16154 | 0.46016 | 2.667 |
| vz | -1.00000 | 1.00000 | 0.00672 | 0.45503 | 1.083 |
| ax | -1.00000 | 1.00000 | -0.04099 | 0.47535 | 1.000 |
| ay | -1.00000 | 1.00000 | 0.10391 | 0.55179 | 6.000 |
| az | -1.00000 | 1.00000 | -0.00359 | 0.51948 | 3.417 |
| Overall | -1.00000 | 1.00000 | 0.07128 | 0.53676 | **5.315** |

### Val: 2 observations, 240 selected targets

| Dimension | Min | Max | Mean | Std | Boundary % |
| --- | ---: | ---: | ---: | ---: | ---: |
| delta_yaw | -1.00000 | 1.00000 | -0.12571 | 0.64652 | 17.083 |
| delta_pitch | -1.00000 | 1.00000 | -0.16393 | 0.64295 | 14.583 |
| radius | -1.00000 | 1.00000 | -0.07110 | 0.60579 | 7.917 |
| vx | -0.92071 | 1.00000 | 0.35361 | 0.44039 | 6.667 |
| vy | -0.99476 | 1.00000 | 0.14641 | 0.45276 | 1.250 |
| vz | -0.95153 | 1.00000 | 0.27499 | 0.48927 | 5.417 |
| ax | -0.99907 | 1.00000 | 0.02774 | 0.50005 | 2.083 |
| ay | -0.98571 | 1.00000 | 0.16590 | 0.51920 | 5.417 |
| az | -1.00000 | 1.00000 | 0.19391 | 0.59030 | 12.917 |
| Overall | -1.00000 | 1.00000 | 0.08909 | 0.57436 | **8.148** |

## E-F. Raw Flow 与 post projection 九维统计

下面使用 Phase 7 checkpoint、K=32、Euler 4，在本轮额外更新之前计算。
Raw out-of-range 为 `x<-1 or x>1`；post boundary 为 `abs(clamp(x))>=0.999`。

### Train

| Dimension | Raw min | Raw max | Raw mean | Raw std | Raw out % | Post boundary % |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| delta_yaw | -3.34420 | 3.16452 | 0.07231 | 0.92036 | 28.375 | 28.417 |
| delta_pitch | -3.27397 | 3.50787 | 0.19570 | 0.91072 | 28.250 | 28.313 |
| radius | -3.00478 | 3.08198 | 0.16414 | 0.90785 | 28.188 | 28.271 |
| vx | -2.39538 | 3.45029 | 0.54992 | 0.84504 | 32.604 | 32.646 |
| vy | -2.62680 | 2.91423 | 0.14828 | 0.84194 | 24.104 | 24.125 |
| vz | -2.86343 | 2.89052 | -0.01265 | 0.86025 | 24.500 | 24.542 |
| ax | -3.19024 | 3.14214 | -0.10404 | 0.88447 | 25.562 | 25.583 |
| ay | -3.03909 | 3.76274 | 0.19820 | 0.83258 | 24.146 | 24.167 |
| az | -2.95175 | 3.16528 | 0.03010 | 0.79046 | 20.562 | 20.562 |
| Overall | -3.34420 | 3.76274 | 0.13800 | 0.88435 | **26.255** | **26.292** |

### Val

| Dimension | Raw min | Raw max | Raw mean | Raw std | Raw out % | Post boundary % |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| delta_yaw | -2.19937 | 2.85312 | 0.13193 | 0.88055 | 25.625 | 25.625 |
| delta_pitch | -3.82801 | 2.99220 | -0.27098 | 1.05614 | 35.625 | 35.833 |
| radius | -2.76818 | 3.34552 | 0.08219 | 0.89203 | 27.813 | 27.813 |
| vx | -1.98098 | 3.31736 | 0.48317 | 0.81752 | 31.042 | 31.250 |
| vy | -3.18559 | 2.48652 | 0.13147 | 0.80970 | 22.396 | 22.396 |
| vz | -2.26732 | 2.82513 | 0.20079 | 0.90681 | 29.688 | 29.688 |
| ax | -3.17729 | 2.31589 | -0.20467 | 0.87510 | 27.396 | 27.500 |
| ay | -2.37075 | 2.96787 | 0.31862 | 0.80819 | 24.375 | 24.375 |
| az | -2.31749 | 3.27212 | 0.30084 | 0.86139 | 26.562 | 26.667 |
| Overall | -3.82801 | 3.34552 | 0.13037 | 0.91064 | **27.836** | **27.905** |

### 原 26.57% 的精确拆分（旧 K=8 noise）

| Dimension | Val target boundary % | K=8 raw out % | K=8 post boundary % |
| --- | ---: | ---: | ---: |
| delta_yaw | 17.083 | 22.917 | 22.917 |
| delta_pitch | 14.583 | 32.917 | 32.917 |
| radius | 7.917 | 31.250 | 31.250 |
| vx | 6.667 | 27.500 | 27.500 |
| vy | 1.250 | 16.667 | 16.667 |
| vz | 5.417 | 25.833 | 25.833 |
| ax | 2.083 | 30.000 | 30.000 |
| ay | 5.417 | 25.417 | 25.417 |
| az | 12.917 | 26.667 | 26.667 |
| Overall | **8.148** | **26.574** | **26.574** |

旧 clamp 不是只由 radius 引起；delta_pitch、radius、ax 较突出，其他维度也普遍越界。
target 自身存在边界点，尤其 val 的角度和 az，但不足以解释 Flow 所有维度的大量越界。
例如 ax 的 target boundary 仅 2.08%，旧 Flow raw out 却为 30%。
K=8 与 K=32 的比例不同是不同 finite noise set 的统计差异，不是本轮修改了模型。

## G-N. Diversity 与双向 nearest-set distance

Phase 7 checkpoint、Euler 4、K=32、本轮更新前：

| 指标 | Train | Val |
| --- | ---: | ---: |
| Target terminal-position diversity (m) | 3.062443 | 3.371549 |
| Flow terminal-position diversity (m) | 4.117805 | 4.031612 |
| Flow / target diversity ratio | 1.344615 | 1.195774 |
| D_FT normalized 9D | 1.752137 | 1.775079 |
| D_TF normalized 9D | 1.375489 | 1.353408 |
| D_sym normalized 9D | 1.563813 | 1.564244 |
| D_FT physical position (m) | 1.607797 | 1.528951 |
| D_TF physical position (m) | 0.783056 | 0.724364 |

Flow diversity 与 target 在同一量级，但偏大；同时 normalized nearest distance 仍不小。
这不能解释为“多样性越大越好”。D_TF 是无人工覆盖半径的 coverage diagnostic，
不是已经覆盖全部 modes 的证明。本轮没有引入 coverage@radius 或新的训练 loss。

## O-R. Deterministic AERO 与 target quality

复用 Phase 5 的 `AeroCandidateEvaluator`、原 StateTransform、Poly5 和 YOPOLoss。
权重未改变：safe=0.6、smooth=10/6^5、goal=0.1。
下表的每一项先在 primitive 内取 best/median/worst，再在所有 primitive 间求均值。
主对照重算全部 selected targets，与 deterministic AERO 都使用 `chunk_size=1`，
即每个 candidate slot 为一组原始 15 primitives。原 cache 成本另行保留在 JSON 中作对照。

| 指标 | Train (150 groups) | Val (30 groups) |
| --- | ---: | ---: |
| J_AERO mean | 2.267369 | 3.052169 |
| Best selected target mean | 2.143236 | 2.971663 |
| Selected target mean | 3.097891 | 4.193767 |
| Median selected target mean | 3.188711 | 4.338624 |
| Worst selected target mean | 3.743427 | 5.091162 |
| Mean best-target gain | 0.124133 | 0.080506 |
| Median best-target gain | 0.025137 | 0.002022 |
| Best target beats AERO | **54.667%** | **50.000%** |
| Worst selected target worse than AERO | **100%** | **100%** |
| Maximum worst-selected cost | 6.237371 | 7.524085 |

原 cache 值对应的 mean gain 为 train 0.125515 / val 0.080507，best-beats-AERO
比例为 train 55.333% / val 50%。选择不同批处理上下文会影响非常接近的比较。
所有 raw per-group 成本、gain 汇总和 sample ID 都保存在 `aero_target_costs.json`。

发现的代价诊断问题：cache 成本重算差异最大为 train **0.214707**、val **0.049282**。
差异全部出现在 J_safe；J_smooth 和 J_goal 在这些对照中一致。
原 SafetyLoss 根据整个分组的轨迹范围裁剪 ESDF，并通过局部 normalized query 的
`(-0.99,0.99)` mask 排除边界点，因此 cost 对分组上下文有敏感性。
从原 64-seed pool 换成 selected target pool 后，不能假定每条 cached safety cost 逐位不变。
这不是重新定义安全阈值或改代价的理由；本轮只记录该诊断现象，loss/cache 均未修改。

质量结论：best targets 只在约一半 groups 优于 deterministic AERO，median gain 较小。
多样性选择保留了成本明显高于 AERO 的 target，特别是每组 worst selected target。
因此“cache 有 8 条 valid targets”不等于“8 条更优或无碰撞 targets”。
训练用的是原 target_weights，表中无权均值也不等于实际加权采样的期望代价。

## S. Euler 4 / 8 / 16 对照

同一 checkpoint、condition、标准 Gaussian noise，未更改 config 默认值。

| Split | Steps | Raw out % | Post boundary % | D_FT norm | D_TF norm | D_sym norm | Flow diversity (m) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Train | 4 | 26.255 | 26.292 | 1.752137 | 1.375489 | 1.563813 | 4.117805 |
| Train | 8 | 26.322 | 26.352 | 1.755986 | 1.377509 | 1.566747 | 4.132915 |
| Train | 16 | 26.324 | 26.356 | 1.757853 | 1.378501 | 1.568177 | 4.140121 |
| Val | 4 | 27.836 | 27.905 | 1.775079 | 1.353408 | 1.564244 | 4.031612 |
| Val | 8 | 27.812 | 27.836 | 1.778832 | 1.355025 | 1.566929 | 4.046087 |
| Val | 16 | 27.928 | 27.975 | 1.780647 | 1.355836 | 1.568241 | 4.053012 |

增加步数没有显著降低越界；nearest distance 反而略增。
本 checkpoint 下没有证据支持“Euler 步数太少是当前 clamp 的主要原因”。
更新后的同样 sweep 保存在 `euler_sweep_after.json`，本轮没有据此调整默认 steps。

## T. Tiny-set overfit smoke

CPU 按要求只做短功能检查：从 Phase 7 的 50-update checkpoint 和 Adam state 继续，
额外 **20 updates**，batch_size=2，eval_interval=10。不是 1000/2000-update 的充分 overfit 实验。
每次标准 Gaussian x0、Uniform t 和 weighted x1 sampling 都复用原 `flow_matching_loss()`。
只更新 189,257 个 Flow Head 参数，backbone/state/MoE/Cost Head 冻结，BN 也保持 eval。
冻结部分参数及 buffers 的前后 SHA256 一致，target cache 和受保护源码的 SHA256 也一致。
condition 可缓存，因为 observation 固定且 representation 完全冻结。

| Train 指标 | Additional update 0 | 10 | 20 |
| --- | ---: | ---: | ---: |
| Fixed-input FM loss | 1.071797 | 0.997212 | 0.890984 |
| 最近 10 batch FM 均值 | 未训练 | 1.001555 | 0.979020 |
| D_FT norm | 1.752137 | 1.657427 | 1.482315 |
| D_TF norm | 1.375489 | 1.298995 | 1.211412 |
| D_sym norm | 1.563813 | 1.478211 | 1.346864 |
| D_FT position (m) | 1.607797 | 1.432678 | 1.396935 |
| D_TF position (m) | 0.783056 | 0.761088 | 0.734202 |
| Flow diversity (m) | 4.117805 | 3.903746 | 3.578356 |
| Diversity ratio | 1.344615 | 1.274716 | 1.168465 |
| Raw out % | 26.255 | 21.697 | 17.116 |
| Post boundary % | 26.292 | 21.731 | 17.157 |

| Val 指标 | Additional update 0 | 10 | 20 |
| --- | ---: | ---: | ---: |
| Fixed-input FM loss | 1.292655 | 1.195161 | 1.230014 |
| D_FT norm | 1.775079 | 1.689933 | 1.573024 |
| D_TF norm | 1.353408 | 1.299652 | 1.281149 |
| D_sym norm | 1.564244 | 1.494792 | 1.427086 |
| D_FT position (m) | 1.528951 | 1.401567 | 1.553960 |
| D_TF position (m) | 0.724364 | 0.737955 | 0.780516 |
| Flow diversity (m) | 4.031612 | 3.843017 | 3.609725 |
| Diversity ratio | 1.195774 | 1.139837 | 1.070643 |
| Raw out % | 27.836 | 23.738 | 20.208 |
| Post boundary % | 27.905 | 23.808 | 20.208 |

本表固定 FM 随机输入采用 seed=78，原 Phase 7 val FM 使用 seed=1234，
所以本表的初始 1.292655 与旧 1.020246 不能直接比较；旧结果已单独精确复现。
训练更新用独立 RNG；固定 diagnostic noise 不受训练随机采样影响。

末轮九维 raw out %（完整每次记录见 `tiny_metrics.jsonl`）：

| Dimension | Train | Val |
| --- | ---: | ---: |
| delta_yaw | 23.667 | 23.125 |
| delta_pitch | 22.083 | 32.083 |
| radius | 20.396 | 17.917 |
| vx | 21.854 | 22.500 |
| vy | 12.792 | 7.917 |
| vz | 11.500 | 25.417 |
| ax | 14.438 | 17.812 |
| ay | 12.792 | 8.229 |
| az | 14.521 | 26.875 |

## U-V. Coverage、collapse 与 clamp 来源

没有看到整体 sample collapse：Flow diversity 非零且向 target 的量级靠近，
训练集 D_FT、D_TF 同时下降。不是只用 stochastic FM loss 得出的结论。
但 normalized D_TF 仍约 1.21/1.28，且 val physical D_TF 上升，
因此仍有 coverage/泛化疑问，不能声称已覆盖所有 target modes。
K=32 对 R=8 的最近邻机会也比 K=8 更多，不能仅凭本轮 D_TF 数值判断概率分布完全正确。

26.57% clamp 的最可能来源是尚不充分的分布拟合：

1. target boundary 本身较低，不能解释 Flow 在几乎所有维度 20-30% 的越界。
2. raw std 明显大于 target std；raw 尚未充分从 Gaussian 收缩/运输到目标集合。
3. 4->16 Euler steps 没有消除越界。
4. 仅额外 20 次更新，train raw out 已从 26.25% 降至 17.12%，有继续学习的迹象。

由于 CPU 只做了短 smoke，这些证据不足以证明模型一定能充分 overfit 10 条数据，
也不足以把问题归因为 bounded representation 的结构性缺陷。

## W. 下一步建议与停止边界

1. **优先在 GPU 完成更充分的 10-observation tiny-overfit 检查**，用固定 D_FT/D_TF、
   physical 距离和 per-dim raw out 判断趋势，再决定扩大 Phase 7 数据训练。
   当前证据支持继续 Flow-only 诊断训练，但还不足以直接投入大规模训练。
2. **暂不增加默认 Euler steps**，本次 sweep 没有改善证据。
3. **暂不修改 bounded parameterization**。只有充分 tiny-overfit 后仍持续显著越界，
   才讨论 latent-space bounded transform；本轮没有实现 atanh/tanh 或改变 noise/clamp。
4. **不建议进入 Phase 8**。还需核对 target 质量取舍、SafetyLoss 分组敏感性和 val position coverage。

## 图像与测试

`train_before.png` / `train_after.png` 和对应 val 图使用同一 observation、同一 noise、
同一坐标范围，展示 grid primitive 0、7、14 的 anchors、selected targets 和 Flow K=32。
`diagnostic_summary.png` 展示九维边界、Euler 比较和 fixed-train set-distance 趋势。
图像已实际生成并检查。未额外绘制 trajectories，因为 terminal XYZ 已覆盖本轮必需检查。

原 Phase 1-7 tests：12 通过、1 CUDA skip。
包含新增诊断 tests 后：**19 通过、1 CUDA skip，共 20 项**。
所有已输出 JSON 使用 `allow_nan=False`，metric shape/finite、padding 排除、
双向与对称距离解析例子、physical 半径例子、cost median/gain、固定 noise Euler sweep、
tiny update 上限和冻结状态均通过检查。

## 完整命令

项目根目录下执行；每次使用新的 output directory，脚本不覆盖已有实验。

本轮实际 CPU 命令：

```bash
MPLCONFIGDIR="$PWD/outputs/matplotlib_cache" python eval/flow_distribution_diagnostics.py \
  --aero_checkpoint saved/YopoDROMoE_27/epoch150.pth \
  --flow_checkpoint outputs/flow_phase5_7_smoke/flow_smoke.pt \
  --phase7_run_dir outputs/flow_phase5_7_smoke \
  --cache_dir flow_targets --output_dir outputs/flow_phase7_5_diagnostics \
  --tiny_overfit --max_updates 20 --eval_interval 10 --batch_size 2 --seed 75 --device cpu
```

GPU 手动 tiny-set 命令（本轮没有执行）：

```bash
MPLCONFIGDIR="$PWD/outputs/matplotlib_cache" python eval/flow_distribution_diagnostics.py \
  --aero_checkpoint saved/YopoDROMoE_27/epoch150.pth \
  --flow_checkpoint outputs/flow_phase5_7_smoke/flow_smoke.pt \
  --cache_dir flow_targets --output_dir outputs/flow_phase7_5_gpu1000 \
  --tiny_overfit --max_updates 1000 --eval_interval 100 --batch_size 2 --seed 75 --device cuda
```

`--max_updates` 可改为 100/500/2000，均是从指定 source checkpoint 起算的额外 updates。
默认仅 20 updates；不传 `--tiny_overfit` 时只运行诊断，没有任何训练。
GPU 使用相同的 CPU 生成 diagnostic noise，但不同硬件/软件栈不承诺训练逐位一致。
每次实验记录 checkpoint hash、sample IDs、seed、设备、config/cache hash。

```bash
python -m unittest discover -s tests -v
```

## 续轮补充：SafetyLoss 分组敏感性的直接验证

用户要求继续完成未完成内容后，本次补齐了此前仅能推断的 safety cost 差异归因。
新增 `eval/flow_safety_context_diagnostics.py`，并为解析分解、精确 seed 匹配和
原 SafetyLoss 观察器增加两项测试。没有改变 target builder、loss 或 cache。

实际执行了以下只读诊断：

1. 使用相同 AERO checkpoint、observation、sample ID 和 generation seed，调用原
   `generate_seeds()` 重建 64-seed pool。
2. 调用原 evaluator 按 cache 生成时的 chunk=4 执行，并调用原 `select_targets()` 重放选择。
   这仅在内存中进行，没有写回或重新生成 target cache。
3. 将缓存 target 精确匹配回原 seed index，不采用近邻近似匹配。
4. 用只读观察器记录原 `get_batch_sdf()` 的 origin/shape、原 `cost_function()` 的
   unmasked penalty 和原 `get_distance_cost()` 的最终 penalty。
5. 对相同 selected target 在 chunk=1 上重复查询，按 mask 变化与插值变化分解成本差。
   观察器调用原方法并原样返回结果；正常和异常退出都会恢复方法。

原始上下文重放结果，覆盖全部 10 train + 2 val：

| 检查 | 结果 |
| --- | ---: |
| Selected target parameters 与 cache | 全部精确一致 |
| Selected source IDs 与 cache | 全部精确一致 |
| Target weights 最大绝对误差 | 0 |
| Target costs 最大绝对误差 | 0 |
| 更换上下文后相同轨迹采样点最大坐标误差 | 0 |
| ESDF query mask 改变的点数 | 12 / 43200 |
| Mask 改变的 observation 数量 | train 4、val 1 |
| 最大 safety cost 变化 | 0.2147071362 |
| 最大 mask 变化贡献 | 0.2147066593 |
| 最大插值变化贡献 | 0.0000183582 |
| 逐项成本分解最大残差 | 1.89e-8 |
| 对原 YOPOLoss safety cost 的最大重构残差 | 7.95e-7 |

发生 mask 改变的 observation（sample ID 前缀）：

| Split / sample | Mask 改变点数 | 最大 safety cost 变化 |
| --- | ---: | ---: |
| train / 8e2c698f | 4 | 0.214707 |
| train / 9b4faab3 | 4 | 0.211270 |
| train / abd728b0 | 2 | 0.198365 |
| train / 6f58f781 | 1 | 0.209776 |
| val / e7d5b7f1 | 1 | 0.049283 |

结论从推断变为直接验证：cache 没有因 observation 或 target 错配而损坏。
相同轨迹的 J_safe 会因候选集合导致的局部 ESDF 裁剪范围变化而变化；
主差异来自原 query valid mask，小差异来自原插值的浮点数值。
这不是 binary collision label，不能将该 mask 称为轨迹安全判据。
本轮禁止修改核心 loss，因此只提供证据，不修补此原始行为。

产物为 `outputs/flow_phase7_5_safety_audit/safety_context_audit.json`，包含每条
observation 的精确重放检查、最差 candidate 的 primitive/slot/seed、两种 crop shape、
两套 30-point mask 和分解误差。源码/config/cache SHA256 保持一致的检查另存为
同目录下 `unchanged_inputs.json`。

复现命令（已有输出目录时使用新的 `--output_dir`）：

```bash
python eval/flow_safety_context_diagnostics.py \
  --aero_checkpoint saved/YopoDROMoE_27/epoch150.pth \
  --cache_dir flow_targets \
  --output_dir outputs/flow_phase7_5_safety_audit_repeat
```

续轮完整测试结果：**21 通过、1 CUDA skip，共 22 项**。
仍未完成的实验是充分的 GPU tiny-set overfit，而不是相关代码未实现。
当前再次检测 `torch.cuda.is_available()=False`、device_count=0；按原 prompt
“CPU 环境只验证功能”的限制，未自动执行 CPU 长训练，未将上轮 20 updates
包装为完成 overfit 的证据。GPU 手动命令已在上一节给出。

当前建议仍是先完成 GPU tiny-set 检查并关注分组敏感性；没有进入 Phase 8，
没有执行 git commit/push。
