# AERO Flow Phase 5-7 实现与验证报告

本轮完成 offline target cache、Dataset 接入和仅 L_FM 的 smoke training。
没有实现 Phase 8-12，没有执行 git commit / git push。
Phase 1-4 的网络、Flow Head、Cost Head 和 StateTransform 未重新实现或修改。

## A. 文件改动

| 文件 | 改动 |
| --- | --- |
| `config/traj_opt.yaml` | Flow 冻结开关、FM learning rate、cache 路径；完整 `flow_target` 配置 |
| `data_process/build_flow_targets.py` | 小样本 target builder、原代价适配、统计与可视化 CLI |
| `policy/flow_targets.py` | seed 生成、diversity-aware selection、weight/padding、cache 校验 |
| `policy/flow_checkpoint.py` | 明确校验并加载 pretrained AERO MoEV2 |
| `policy/yopo_dataset.py` | 稳定 sample ID、Flow 专用固定 observation、严格读取 cache；Flow 图像按需读取 |
| `policy/flow_trainer.py` | 冻结 representation、weighted sampling、straight-line FM、独立 Flow optimizer、验证日志 |
| `train_yopo.py` | 根据 config / CLI 分派到 FM trainer；原 baseline trainer 调用保留 |
| `loss/loss_function.py` | 增加可选 `map_keys` 并传给原 SafetyLoss，无 cost 公式或权重改动 |
| `loss/safety_loss.py` | 小样本生成只加载所需地图，保留 scene index；默认行为不变 |
| `tests/test_flow_phase5_7.py` | 新增 cache、Dataset、sampling、代价/Poly5 对照、冻结梯度和 GPU smoke 测试 |
| `docs/Flow_Phase5_7.md` | 本报告 |

生成的实际文件：`flow_targets/metadata.yaml`、`train/*.npz` 10 个、
`val/*.npz` 2 个、两个 split 的 statistics JSON 和一张 debug PNG。
训练结果在 `outputs/flow_phase5_7_smoke/`，包含 `metrics.jsonl`、
`parameters.json`、`batch_shapes.json`、`validation_samples.json`、
`validation_noise.pt` 和 `flow_smoke.pt`。
`outputs/` 和 `.pt` 被原 `.gitignore` 忽略，文件仍保存在本地。

## B. 新增接口

- `AeroCandidateEvaluator`、`target_statistics()`、`visualize_targets()`。
- `generate_seeds()`、`select_targets()`、`masked_diversity()`。
- `configuration_snapshot()`、`observation_fingerprint()`、`read_metadata()`、
  `validate_metadata()`、`validate_target_cache()`、`load_target_cache()`。
- `load_aero_checkpoint()`。
- `YOPODataset.sample_id()`、`YOPODataset.get_observation()`。
- `sample_flow_targets()`、`flow_matching_loss()`、`freeze_for_flow_training()`、
  `batch_to_device()`、`FlowMatchingTrainer`、`run_flow_training()`。

## C. 实际复用的 AERO 功能

| 功能 | 真实实现和用法 |
| --- | --- |
| Training observations | `policy/yopo_dataset.py::YOPODataset`，读取原图像/pose，复用原 state/goal 采样 |
| Primitive anchors | `policy/primitive.py::LatticePrimitive` |
| Normalized -> physical | `StateTransform.pred_to_endstate_flow()` -> 原 `pred_to_endstate()` |
| Body -> world | `policy/state_transform.py::state_body2world()`，与原 trainer 一致 |
| Deterministic inference | `YopoNetworkMoEV2.forward_baseline()`；先调用原 normalize/prepare_input，保留 normalized head 输出 |
| Polynomial coefficients | `YOPOLoss.qp_generation()/stack_opt_dep()` 的 `_L`，`SafetyLoss.get_coefficient_from_derivative()` |
| Trajectory sampling | `SafetyLoss.get_position_from_coeff()`；原 safety 沿轨迹采 30 个时刻 |
| ESDF query | 原 `SafetyLoss.get_distance_cost()/get_batch_sdf()`，保留原地图/插值/边界行为 |
| Safety | 原 `SafetyLoss.forward()/cost_function()` |
| Smoothness | 原 `SmoothnessLoss.forward()` |
| Goal | 原 `GuidanceLoss.forward()/terminal_aware_similarity_loss()` |
| Total cost | 原 `YOPOLoss.forward()` 返回的三项 weighted cost 之和 |
| 独立 Poly5 核对 | 测试用原 `Poly5Solver.get_position(T/2)` 核对 descriptor 中点 |

没有新写另一套 Poly5、safe/smooth/goal loss 或 collision evaluator。
批处理使用 seed-major `[chunk,15,9]`，每 15 条对应一个原 AERO observation 分组，
map ID 按 chunk 扩展。这样无需改动 SafetyLoss 内部固定 15 条轨迹的约定。
descriptor 实际使用 `[p(T/2)-p0, p(T)-p0, v(T)]`，来自原五次多项式；
对同一个 observation 减去公共 p0 不改变 Euclidean distance。

## D-E. Normalized 9D 与半径

原 head 的九维都经过 `tanh`，因此合法范围均为 `[-1,1]`。

| 维度 | Normalized 含义 | Physical 映射（当前配置） |
| --- | --- | --- |
| 0:2 | delta yaw / pitch | primitive anchor 角度加 normalized offset，offset 最大正负 15 度 |
| 2 | radius | `(radius_norm + 1) * radio_range` |
| 3:6 | primitive-local velocity | 每维乘 `vel_max=6m/s` 后通过原 primitive rotation 转到 body frame |
| 6:9 | primitive-local acceleration | 每维乘 `acc_max=6m/s^2` 后通过原 rotation 转到 body frame |

`radio_range=5m`，所以 `radius_norm=-1,0,1` 对应 physical radius `0,5,10m`。
这里 0 确实对应位置 anchor 的半径，但这是读取原实现后确认的结果。
builder 根据 `getStateLattice().norm()/radio_range-1` 计算每个 anchor 的 normalized radius。
Lattice 仅存储位置/角度 anchor，没有 terminal velocity/acceleration anchor；
primitive-centered seeds 的 v/a 中心明确选为 primitive frame 的静止状态。

Grid 行优先顺序与 lattice ID 倒序一致，offset、rotation 和半径定义沿用 Phase 1-4。
seed 比例为 16 AERO + 16 anchor + 32 Sobol，Sobol 使用整个 `[-1,1]^9`。
先选 Top-20 有效低成本池，再逐步选最多 8 条；去除完全相同的 parameter vectors，
不复制 target 凑数。实际不足 8 条时剩余为 padding、mask=false、weight=0、source=-1。

## F. Feasibility 的实际含义

当前项目没有独立的离线 candidate binary feasibility API，因此 Phase 5 使用
continuous safety objective，而没有发明新的 collision threshold。

审查发现 `eval/aero_moe_controller_benchmark.py` 的 ROS rollout monitor 有
`distance <= collision_radius` 检查，但它依赖实际 odometry、镜像点云和 ROS runtime，
不是当前 training candidate 的离线 feasibility 接口，本轮没有移植或改变它。

target validity 只表示 normalized parameters、polynomial coefficients、descriptor、
三项 cost/total 均为 finite。非有限的计算结果会排除，数据/地图加载等工程错误则明确报错。
`candidate_valid_ratio=1` 不表示所有候选无碰撞或满足动态限制。
原 SafetyLoss 对超出查询有效范围的点将 cost 置零；此行为原样保留，仍需后续关注
地图边界外的 trajectory，不能据此 cache 声称安全率。

## G. 10 条真实训练样本统计

使用原 dataset `/home/zp/AERO/AERO_FLOW/DATASET`，从原 train split 固定抽取 10 条：
cave 3、forest 2、pillar 4、wall 1；额外固定 val split 2 条用于 smoke validation。
只读取这些样本的图像、加载这些样本需要的 ESDF，没有生成完整数据集 cache。

checkpoint：`saved/YopoDROMoE_27/epoch150.pth`，原 MoEV2，8 experts，top-k=2。
该 checkpoint 有已有的 forest rollout 记录，本轮未重新做飞行性能评估。
checkpoint SHA256 和当前 git commit hash 已写入 metadata。

| 指标 | 实际结果 |
| --- | --- |
| mean valid primitives / observation | 15.0 |
| mean valid targets / primitive | 8.0 |
| candidate valid ratio（数值有效） | 100% |
| valid count histogram | 0-7 各为 0；8 条为 150 个 primitive |
| 0 / 1 / 2-4 / 5-8 target primitive 数量 | 0 / 0 / 0 / 150 |
| AERO / anchor / Sobol 入选比例 | 42.0833% / 22.9167% / 35.0000% |
| target descriptor diversity | 6.9216，原始 position/velocity descriptor 欧氏距离 |

| 已加权 target cost | Mean | Min |
| --- | --- | --- |
| J_safe | 1.440004 | 0.032701 |
| J_smooth | 1.096444 | 0.071128 |
| J_goal | 0.559882 | 0.004813 |
| J_total | 3.096329 | 0.657718 |

复用的有效权重为 safe=0.6、smooth=10/6^5=0.00128600823、goal=0.1。
训练配置 `wc=0.1, ws=10, wg=0.1` 的速度 scaling 由原 `YOPOLoss.denormalize_weight()` 完成。
各项最小值可来自不同 candidate，因此其和不必等于 total 最小值。

## H-I. Cache 与 Dataset batch

每个 NPZ 使用原图像相对路径生成的稳定 SHA256 前 24 位 sample ID，包含：

| 字段 | 单样本 shape | dtype |
| --- | --- | --- |
| target_params | `[15,8,9]` | float32 |
| target_costs | `[15,8,3]`，safe/smooth/goal | float32 |
| target_total_cost / target_weights | `[15,8]` | float32 |
| target_descriptor | `[15,8,9]` | float32 |
| valid_mask | `[15,8]` | bool |
| primitive_valid | `[15]` | bool |
| num_valid_targets | `[15]` | int64 |
| target_source | `[15,8]` | int64 |
| sample_id / observation_fingerprint | scalar string | Unicode |

Flow Dataset 返回 dict，batch 后为 `flow_target_params [B,15,8,9]`、
`flow_target_weights/flow_target_valid_mask [B,15,8]`、`flow_primitive_valid [B,15]`。
`use_flow_matching=false` 时继续返回原五元组并保持每次读取时的随机 state/goal 行为。

Flow 模式使用 sample ID + observation_seed 驱动局部 NumPy RNG，复用原采样函数，
不改变全局 RNG。cache 不复制 depth/state/ESDF；Dataset 每次从原数据重建 observation，
并校验完整 observation 指纹。sample ID、config、mask/weights、manifest 或 fingerprint
不符均报错，缺失 cache 不跳样本、不换其他 cache、不填假 target。

Metadata 包括完整 flow_target、原 cost/observation 配置、checkpoint 路径/哈希、
git hash、parameterization version、normalized range、dataset root 和 train/val manifests。
`flow_target` 是本轮 builder 的权威配置；Phase 1-4 保留的 `flow.target_*` 未参与 builder。

## J-K. 实际训练 batch 与 optimizer

```text
depth               [2,1,96,160]
state               [2,9]          physical body state
condition           [2,73,3,5]     frozen AERO
target_params       [2,15,8,9]
target_weights      [2,15,8]
sampled x1          [2,15,1,9]      weighted sampling, one valid target / primitive
x0                  [2,15,1,9]      Gaussian
t                   [2,15,1,1]      Uniform(0,1)
xt                  [2,15,1,9]      (1-t)*x0+t*x1
v_pred              [2,15,1,9]
per_primitive_loss  [2,15]          mean squared error over 9 dimensions
L_FM                []              scalar mean over valid primitives only
```

Adam optimizer 只含 `model.flow_head.parameters()`，learning rate=0.001。
总参数 12,664,296；可训练 189,257；冻结 12,475,039。
冻结 image_backbone、state_backbone、fusion_moe、yopo_head、candidate_cost_head。
backbone/MoE 始终 eval，BatchNorm running state 也不更新；只有 Flow Head 处于 train。
完整参数名清单在 `outputs/flow_phase5_7_smoke/parameters.json`。
checkpoint loader 校验 baseline 全部 keys 和 shape，输出 loaded/missing modules，
不静默接受不匹配权重。Cost Head 存在但没有被调用训练，也不在 optimizer 内。
无有效 primitive 的 batch 明确 warning 并跳过 step，没有构造假 loss。

## L. Smoke training 与检查

CPU，PyTorch 2.7.0+cu128；`torch.cuda.is_available()` 为 false。
先运行原 Phase 1-4 测试，再进行真实 10 train / 2 val observation 的训练。
总共 10 个小 epoch，每 epoch 5 batch、batch_size=2，共 50 optimizer steps。

| 指标 | 开始 | 末轮 |
| --- | --- | --- |
| train/fm_loss | epoch 1: 1.332466 | epoch 10: 1.126988 |
| val/fm_loss | epoch 0: 1.301933 | epoch 10: 1.020246 |
| flow/sample_diversity | 4.727027m | 4.106318m |
| flow/sample_std | 0.660590 | 0.566125 |
| flow/clamp_ratio | 30.9722% | 26.5741% |
| normalized nearest-target distance | 2.055186 | 1.757558 |

train loss 为随机 FM batch 的 epoch 均值，并非单调下降；val 使用每次重置的 RNG，
固定 x1 sampling/noise/time 进行可比检查。sample diagnostics 使用固定的 2 条 val observation
和保存的 `[2,15,8,9] validation_noise.pt`，每个 epoch 重复使用。
target diagnostics 也针对该固定 val 子集：valid primitive ratio=1，mean target count=8，
descriptor diversity=7.096372。它与上面 10 条 train targets 的统计不是同一个子集。

13 项 unittest 中 12 项通过，1 项 CUDA smoke 因无 CUDA 跳过。
覆盖：原 Phase 1-4 回归、Dataset baseline 数值一致、实际 mock 文件到 DataLoader/cache、
0/1/3/8 target padding、权重抽样频率、Top-P/diversity selection、NaN 排除、
原 cost 和 Poly5 中点对照、FM backward、冻结参数及 buffers 不变、全 invalid 跳 step、
K_eval=8 finite sampling。`git diff --check` 通过。
Debug PNG 已实际生成并检查，能区分 anchors、三类 seed 和 selected targets。

## M-N. 成功标准、限制与建议

1. train FM loss 能下降：是，1.3325 -> 1.1270，存在随机波动。
2. val FM loss 能下降：是，1.3019 -> 1.0202，使用固定 validation 随机输入。
3. 不同 Gaussian noise 产生不同 terminal candidates：是，std 和 position diversity 均非零。
4. Flow sample diversity > 0：是，末轮 4.1063m。
5. 是否接近 target distribution：nearest-target distance 有改善，但不能证明分布已拟合。
6. 是否明显 sample collapse：本次固定小验证组未见整体 collapse；尚无充分统计证明多模态覆盖。
7. primitive coarse spatial semantics：保留原 anchor 和角度 offset 约束，未混淆 primitive ID；
   radius=0 时方向退化属于原参数化边界。
8. clamp ratio 是否高：末轮仍有 26.57% 元素触及边界，比例较高，必须继续观察。

建议暂不进入 Phase 8。先检查 targets/debug 图和本次 FM 曲线，在后续授权的 Phase 7
实验中扩大验证样本、继续确认拟合与边界饱和，再决定是否引入 planning refinement。
本轮已按要求停止；没有 L_plan、Cost Head optimizer、Flow-DRO、cost guidance、ROS Flow inference
或 explicit diversity loss。

## 复现命令

以下命令都从项目根目录运行。重新训练使用一个新的 run directory，避免覆盖已有结果。

```bash
python -m unittest discover -s tests -v

python data_process/build_flow_targets.py --split train --max_samples 10 \
  --output_dir flow_targets --aero_checkpoint saved/YopoDROMoE_27/epoch150.pth \
  --visualize_sample 0

python data_process/build_flow_targets.py --split val --max_samples 2 \
  --output_dir flow_targets --aero_checkpoint saved/YopoDROMoE_27/epoch150.pth

python train_yopo.py --use_flow_matching \
  --aero_checkpoint saved/YopoDROMoE_27/epoch150.pth --flow_cache_dir flow_targets \
  --flow_run_dir outputs/flow_phase5_7_smoke_repeat --flow_epochs 10 --flow_max_steps 5
```

默认 config 仍为 `use_flow_matching: false`。启用时只分派到 Phase 7 trainer；
本轮 CLI 默认 smoke 上限为 3 epochs，每 epoch 最多 10 steps。
cache 内容、checkpoint 或配置不同须使用独立 output directory，不能混用。
