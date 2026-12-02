# Flow Phase 7.10C: GPU Pure-FM Full Training

## 结论

正式 GPU pure-FM full training 已完成：尚未满足保守收敛门槛，未检测到 mode contraction。按预先记录的联合门槛，**不建议进入 Phase 8**。

## A. GPU / Hardware / Actual Batch Size

- GPU：`NVIDIA GeForce RTX 5090`，compute capability `12.0`。
- CUDA runtime：`12.8`；PyTorch：`2.7.0+cu128`。
- GPU memory：`31.32 GiB`。
- Actual batch size：`64`；gradient accumulation：`false`。

## B. Fresh Initialization Proof

- Official AERO SHA256：`dfd2a7add382637557b9ee37ae42c2de7303aca9b029ae3de2627714c01097e8`。
- Fresh seed：`710`。
- Fresh Flow SHA256：`c9b8efbe3d1f155be1761e2067ae0b0c6709d7ec52587cb1b4c7a7774114fd2c`。
- 与 Phase 7.10B update 0 初始化一致：`True`。
- CPU smoke loaded：`False`；V1 loaded：`False`。

## C. Trainable Parameter Audit

- Total parameters：`12664296`。
- Trainable parameters：`189257`。
- Trainable names 全部属于 `flow_head.*`。
- Non-Flow SHA256 前后相同：`True`。

## D. Training Configuration

- 10 epochs，`5625` updates/epoch，实际 `56250` updates。
- Samples consumed：`3600000`。
- Adam，learning rate `0.001`，pure `L_FM`。
- Full Target V2 read-only audit：`True`。
- Validation interval：1000；diagnostic interval：2500；checkpoint interval：5000。

## E. FM Convergence

- Full val FM：`1.342560 -> 0.328226`。
- Best full val FM：`0.325883` at update `56000`。
- Fixed diagnostic train/val FM final：`0.330489 / 0.314954`。
- Tail relative val-FM change：`0.31%`。

## F. D_FT Convergence

- Val normalized `D_FT`：`2.537503 -> 0.575244`。
- Val physical `D_FT`：`3.986733 -> 0.727081 m`。
- Tail relative change：`3.87%`。

## G. Weighted D_TF Convergence

- Val unweighted `D_TF`：`1.974002 -> 0.531775`。
- Val weighted `D_TF`：`1.974384 -> 0.528377`。
- Val physical weighted `D_TF`：`1.826369 -> 0.623088 m`。
- Tail relative weighted-coverage change：`0.29%`。

## H. Diversity Convergence

- R>=2 teacher weighted diversity：`1.321558`。
- R>=2 teacher unweighted diversity：`1.690136`。
- Flow diversity：`4.689073 -> 1.118217`。
- Flow / weighted-teacher ratio：`3.5481 -> 0.8461`。

## I. Boundary Convergence

- Raw out-of-range：`31.88% -> 3.40%`。
- Final raw mean/std/min/max：`0.12559 / 0.54909 / -1.22190 / 1.22611`。
- Final per-dimension out-of-range：`[0.048375, 0.03970833333333333, 0.04733333333333333, 0.149375, 0.001958333333333333, 0.0025, 0.0005416666666666666, 0.008125, 0.007958333333333333]`。

## J. Environment-Wise Diagnostics

| Environment | D_FT | weighted D_TF | R>=2 diversity ratio | raw out-of-range |
|---|---:|---:|---:|---:|
| cave | 2.5419 -> 0.5762 | 1.9855 -> 0.5487 | 3.5120 -> 0.7750 | 31.79% -> 3.11% |
| forest | 2.6132 -> 0.5261 | 2.0136 -> 0.4845 | 3.8119 -> 0.8033 | 31.89% -> 4.55% |
| pillar | 2.4688 -> 0.6469 | 1.9650 -> 0.6189 | 3.2961 -> 0.8807 | 32.00% -> 3.10% |
| wall | 2.5261 -> 0.5518 | 1.9333 -> 0.4614 | 3.7710 -> 0.9270 | 31.84% -> 2.84% |

## K. Overfit Analysis

Final fixed diagnostic val/train FM ratio 为 `0.9530`。结合 full-val 曲线和 train rolling FM 判断是否存在 divergence；联合平台检查结果见 O。

## L. Mode-Contraction Analysis

结论：未检测到 mode contraction。判据要求 `D_FT` 改善但 weighted `D_TF` 恶化，并且最近两个记录的 R>=2 diversity ratio 持续低于 `0.9`。

## M. Best Checkpoint

- `outputs/flow_phase7_10C/flow_fresh_best.pt`
- Best full val FM：`0.325883`，update `56000`。

## N. Final Checkpoint

- `outputs/flow_phase7_10C/flow_fresh_final.pt`
- Update：`56250`；checkpoint round trip exact：`True`。

## O. Pure-FM 是否收敛

结论：**尚未满足保守收敛门槛**。

联合检查：`{'val_fm': True, 'D_FT': False, 'weighted_D_TF': True, 'diversity': False, 'boundary': False, 'environments': True}`。

判断规则：Conservative automated gate: last three records change <=3% for val FM, D_FT and weighted D_TF; diversity ratio in [0.85,1.15]; boundary does not rise >1 percentage point; every environment weighted D_TF changes <=5%; no mode contraction.

## P. 是否建议进入 Phase 8

结论：**不建议进入 Phase 8**。如果联合指标仍明显改善，则延长 pure-FM，而不是加入 `L_plan`。

## Diagnostic Timeline

| Update | Fixed val FM | D_FT | D_TF | weighted D_TF | R>=2 diversity ratio | out-of-range |
|---:|---:|---:|---:|---:|---:|---:|
| 0 | 1.341373 | 2.537503 | 1.974002 | 1.974384 | 3.5481 | 31.88% |
| 2500 | 0.358388 | 0.625272 | 0.570047 | 0.567509 | 0.9297 | 4.22% |
| 5000 | 0.344155 | 0.596991 | 0.550353 | 0.547777 | 0.9201 | 3.80% |
| 7500 | 0.339283 | 0.598355 | 0.544775 | 0.541792 | 0.8923 | 3.17% |
| 10000 | 0.336304 | 0.577491 | 0.540920 | 0.538063 | 0.8326 | 3.05% |
| 12500 | 0.331729 | 0.582212 | 0.538054 | 0.535027 | 0.8952 | 4.89% |
| 15000 | 0.330188 | 0.556911 | 0.537051 | 0.534497 | 0.8170 | 4.83% |
| 17500 | 0.325241 | 0.570585 | 0.535352 | 0.532383 | 0.8580 | 2.78% |
| 20000 | 0.325204 | 0.576194 | 0.534051 | 0.531012 | 0.8589 | 2.64% |
| 22500 | 0.322666 | 0.560080 | 0.535201 | 0.532093 | 0.8313 | 4.36% |
| 25000 | 0.322770 | 0.564155 | 0.533340 | 0.530469 | 0.8352 | 1.67% |
| 27500 | 0.321518 | 0.558226 | 0.530861 | 0.528072 | 0.8446 | 3.12% |
| 30000 | 0.318762 | 0.548677 | 0.530348 | 0.527522 | 0.8130 | 1.61% |
| 32500 | 0.318332 | 0.569823 | 0.531389 | 0.528901 | 0.8955 | 3.47% |
| 35000 | 0.314775 | 0.551249 | 0.531322 | 0.528439 | 0.8148 | 1.83% |
| 37500 | 0.318278 | 0.564601 | 0.532221 | 0.528939 | 0.8173 | 2.45% |
| 40000 | 0.317884 | 0.550987 | 0.530608 | 0.527584 | 0.8218 | 3.92% |
| 42500 | 0.317389 | 0.553570 | 0.530553 | 0.527496 | 0.7974 | 3.00% |
| 45000 | 0.316090 | 0.572913 | 0.530658 | 0.527340 | 0.8558 | 2.82% |
| 47500 | 0.316221 | 0.566985 | 0.529320 | 0.526280 | 0.8908 | 3.68% |
| 50000 | 0.313510 | 0.565381 | 0.529870 | 0.526835 | 0.8461 | 1.87% |
| 52500 | 0.315307 | 0.553810 | 0.529599 | 0.526866 | 0.8172 | 1.19% |
| 55000 | 0.314664 | 0.552637 | 0.527794 | 0.524911 | 0.8232 | 2.07% |
| 56250 | 0.314954 | 0.575244 | 0.531775 | 0.528377 | 0.8461 | 3.40% |

本阶段未训练 CandidateCostHead，未进入 DRO/ROS，未修改 Teacher、Flow architecture、loss 或 normalized 9D parameterization。
