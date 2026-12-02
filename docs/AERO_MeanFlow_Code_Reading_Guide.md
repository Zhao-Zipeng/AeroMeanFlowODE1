# AERO-MeanFlow 代码阅读与命令行参数

## 先从哪里读

先看 `config/aero_meanflow.yaml` 的中文参数注释，再依次读下表。通用文件同时服务旧
`distill` 方法；读 MeanFlow 时跟随 `method == "meanflow"` 的分支。
当前 YAML 使用 `backbone_mode: full`、`k_train: 8`，类默认值仍为 `frozen`、4。
以 `--check-config` 输出和每次实验的 `configuration.json` 为准。

| 顺序 | 文件/函数 | 需要理解的内容 |
|---|---|---|
| 1 | [训练入口](../train_aero_flow.py)：`main` | YAML/CLI 合并、随机种子、CUDA 检查、创建 trainer |
| 2 | [配置类](../config/aero_flow_config.py)：`AeroFlowConfig` | 全部可覆盖参数、默认值、参数范围与初始化约束 |
| 3 | [数据组织](../policy/aero_flow_dataset.py)：`AeroFlowData` | 完整训练集、固定诊断集、噪声及数据身份 |
| 4 | [缓存读取](../policy/flow_v2_dataset.py)：`FullTargetV2Dataset.__getitem__` | 图像/状态如何与加权目标匹配 |
| 5 | [策略容器](../policy/aero_flow_network.py)：`AeroFlowNetwork` | 只创建一个 MeanFlow head、主干冻结/解冻、推理选择 |
| 6 | [原表征](../policy/yopo_network_moe.py)：`extract_condition` | 深度与物理状态变成 `[B,C,3,5]` 条件特征 |
| 7 | [生成 head](../policy/models/meanflow_head.py)：`AeroMeanFlowHead` | 时间/几何编码、共享 MLP、终端和评分分支 |
| 8 | [联合损失](../loss/meanflow_loss.py)：`forward_meanflow_loss` | 随机 t 分布学习与 t=1 轨迹学习如何合并 |
| 9 | [目标采样](../policy/flow_trainer.py)：`sample_flow_targets` | 每个 primitive 按缓存权重抽一个目标，MeanFlow 不调用旧 FM loss |
| 10 | [真实成本](../policy/flow_planning.py)：`canonical_true_planning_cost` | 限幅、坐标变换、候选布局和地图查询 |
| 11 | [物理损失](../loss/loss_function.py)：`YOPOLoss.forward` | Poly5 轨迹的 smooth/safe/goal 及物理权重 |
| 12 | [轨迹/评分合成](../loss/aero_flow_loss.py)：`student_objective` | harmonic / SoftMin、标签 detach、评分内部权重；MeanFlow 传入 Teacher=None |
| 13 | [排序损失](../policy/candidate_cost_training.py)：`listwise_ranking_cross_entropy` | 全部 15*K 候选上的成本排序 |
| 14 | [训练协调](../policy/aero_flow_train.py)：`train_batch`、`student_step` | 一次提取 h、一次联合 backward、一次 Adam 更新 |
| 15 | [验证指标](../eval/aero_flow_metrics.py)：`evaluate_collected` | 生成质量、评分选择、oracle 与 selected 的区别 |
| 16 | [权重管理](../policy/aero_flow_checkpoint.py) | 保存/恢复优化器与 RNG、init/resume 区别、推理导出 |
| 17 | [W&B 日志](../policy/aero_flow_logging.py) | 核心曲线白名单、按样本数汇总窗口、完整本地日志 |
| 18 | [进度条](../policy/aero_flow_progress.py) | 显示层，不参与模型更新或数据 offset 恢复 |

## 训练时可以沿这条调用链打断点

```text
train_aero_flow.main
  -> AeroFlowTrainer.__init__          构建策略、主干参数组和单个 Adam
  -> train / _train_run               加载数据、分配目录、初始验证
  -> train_one_epoch                  按固定 seed+epoch 排列读取样本
  -> train_batch                      搬到 GPU，提取一次 h
  -> student_step                     历史名称；MeanFlow 模式下是唯一联合更新
  -> forward_and_compute_loss
  -> forward_meanflow_loss
       -> sample_flow_targets         [B,15,8,9] -> [B,15,1,9]
       -> meanflow_identity_loss      随机 t，terminal + JVP，目标整段 detach
       -> head.forward(t=1)           独立 K 条噪声，生成 e/c/c_safe
       -> canonical_true_planning_cost
       -> student_objective(None)     只合成轨迹/评分，不计算蒸馏
       -> lambda_mf*MFI + 轨迹项 + 评分项
  -> backward / optimizer.step        同一参数点计算三项梯度，再统一更新
```

`student_head`、`student_lr`、`optimizer_student` 和 `student_step` 是兼容旧接口保留的名称。
MeanFlow 中没有隐藏的 Teacher；`flow_head` 不构建，`optimizer_flow` 为 None。
`fm_generator` 在新分支只用于抽样缓存目标、分布噪声及 t。

关注四处梯度边界：MFI 的整个回归目标 detach；轨迹的 harmonic / SoftMin 权重 detach，但 J 保留梯度；
评分标签 J detach，但预测 c 到共享层的梯度保留；物理解码 clamp 外侧对应坐标梯度为零。
MFI 采用 `g=z_t-u`，目标为 `clip(stopgrad(z_t+(t-1)*v-t*D_t g),-5,5)`；
其中 `a=z_t-t*v`，不要把目标中的 `z_t+(t-1)*v` 简化为 a。
完整数学公式见 [实现说明](AERO_MeanFlow_Implementation.md)。

## 命令行可以设置哪些参数

`AeroFlowConfig` 的全部字段都支持命令行覆盖，规则是把 `_` 替换成 `-`。
不需要修改 Python 代码，也不需要把所有参数都写在每次运行命令中。

```text
生效优先级：显式命令行参数 > 所选 YAML > AeroFlowConfig 类默认值
```

| 调整目的 | YAML 字段 | 命令行例子 |
|---|---|---|
| 训练轮数、batch | `epochs`、`batch_size` | `--epochs 20 --batch-size 32` |
| 设备与加载进程 | `device`、`num_workers` | `--device cuda:0 --num-workers 4` |
| 随机种子 | `seed` | `--seed 43` |
| 解冻主干 | `backbone_mode` | `--backbone-mode partial` 或 `full` |
| 主干/head 学习率 | `backbone_lr`、`student_lr` | `--backbone-lr 1e-5 --student-lr 2e-4` |
| 候选数量 | `k_train`、`k_eval` | `--k-train 8 --k-eval 8` |
| 轨迹加权模式 | `trajectory_weighting` | `--trajectory-weighting harmonic`（当前 YAML 默认）或 `softmin` |
| head 宽度 | `student_hidden_dim` | `--student-hidden-dim 256` |
| MeanFlow 时间编码/网格 | `meanflow_time_embed_dim`、`meanflow_time_steps` | `--meanflow-time-embed-dim 64 --meanflow-time-steps 0` |
| MeanFlow 自适应误差权重 | `meanflow_adaptive_power`、`meanflow_epsilon` | `--meanflow-adaptive-power 0.2 --meanflow-epsilon 1e-4` |
| 三项外层权重 | `lambda_mf`、`trajectory_weight`、`score_weight` | `--lambda-mf 1 --trajectory-weight 1 --score-weight 1` |
| 评分子项权重 | `lambda_rank`、`lambda_safe`、`lambda_safe_rank` | `--lambda-rank 0.1 --lambda-safe 0.5 --lambda-safe-rank 0.1` |
| 规划/排序温度 | `tau_plan`、`tau_rank`、`tau_safe` | `--tau-plan 0.2` 仅影响 SoftMin；`--tau-rank 0.2 --tau-safe 0.2` 控制评分排序 |
| 日志、验证、诊断间隔 | `log_interval`、`eval_interval`、`gradient_interval` | `--log-interval 100 --eval-interval 1000 --gradient-interval 1000` |
| 保存位置 | `save_dir`、`run_dir` | `--save-dir saved`；或 `--run-dir saved/my_new_run` |
| W&B | `wandb_mode`、`wandb_group`、`wandb_run_name` | `--wandb-mode offline --wandb-group ablation --wandb-run-name mf_seed43` |
| 短流程上限 | `max_updates` | `--max-updates 10` |

输入权重、缓存和诊断目录也支持 `--aero-checkpoint`、`--cache-dir`、`--diagnostic-dir`。
但缓存的模型哈希、观测和物理成本定义必须匹配；能通过 CLI 改路径不等于任意数据可以混用。
训练中的 `k_eval` 不会自动修改 ROS 入口的在线候选数，部署参数在对应推理入口指定。
`harmonic` 对每个方向按真实成本排名使用归一化 1/rank 权重，平局对称处理；
旧 checkpoint 缺少 `trajectory_weighting` 时按 SoftMin 解释，续训须显式选择 `softmin`。
若切换训练目标，用 `--init-checkpoint` 开始新实验，不能用 `--resume` 静默改变损失。

布尔参数用开关而非字符串：`--progress-bar` 开启，`--no-progress-bar` 关闭；
`--no-progress` 也是兼容别名。不要写 `--progress-bar False`。
可空路径/名称用 `null` 清除，例如 `--init-checkpoint null`、`--wandb-run-name null`。

## 可直接使用的命令

查看所有命令行选项，或只核对合并配置（均不启动训练）：

```bash
conda activate aero
python train_aero_flow.py --help
python train_aero_flow.py --config config/aero_meanflow.yaml --check-config
```

全主干微调，并显式设置常用参数；加上 `--check-config` 可先检查相同命令的生效值：

```bash
python train_aero_flow.py --config config/aero_meanflow.yaml \
  --backbone-mode full --backbone-lr 1e-5 --student-lr 2e-4 \
  --epochs 20 --batch-size 32 --k-train 8 --k-eval 8 \
  --lambda-mf 1.0 --trajectory-weight 1.0 --score-weight 1.0 \
  --wandb-run-name meanflow_full_k8
```

只运行 10 次全局更新，验证数据/地图及训练链路（正式入口仍需要 CUDA）：

```bash
python train_aero_flow.py --config config/aero_meanflow.yaml \
  --max-updates 10 --batch-size 2 --num-workers 0 --wandb-mode disabled
```

`max_updates` 不减少固定验证集大小；初始化和结束时仍会验证 train400/val200。
较大的 K、batch_size、全主干解冻会增加显存和计算量。

## 续训和改变超参数的区别

以下 N 需替换为实际实验编号，配置要匹配原实验。

恢复原实验的模型、Adam、RNG 和样本位置：

```bash
python train_aero_flow.py --config config/aero_meanflow.yaml \
  --resume saved/AeroMeanFlowTIO_N/final.pt --epochs 20
```

`--resume` 允许修改总轮数、输出目录、日志间隔等；不允许改变学习率、冻结模式、K、
loss 权重等训练语义。若原实验有额外 CLI 覆盖，续训时也需提供相同值；
也可将原 run 的 `configuration.json` 作为 `--config` 输入（JSON 可由当前 YAML 解析器读取）。

保留同架构权重，改变超参数开始一次新微调实验：

```bash
python train_aero_flow.py --config config/aero_meanflow.yaml \
  --init-checkpoint saved/AeroMeanFlow_N/best.pt \
  --backbone-mode partial --backbone-lr 5e-6 --student-lr 1e-4
```

这里 Adam 和 global_step 重新开始；`--init-checkpoint` 与 `--resume` 不能同时使用。
改变 `student_hidden_dim` 或 `meanflow_time_embed_dim` 会改变权重形状，不能直接严格加载旧 head。

## 不是 CLI 训练超参数的设置

- `ws/wc/wg`、轨迹时长和物理尺度在 `config/traj_opt.yaml`，与 Target V2 缓存绑定，
  不是 `--ws` 等 CLI 参数。`trajectory_weight` 调节的是整个轨迹项的外层权重。
- W&B 精简曲线白名单和 `LOG_DETAILED_METRICS` 在 `policy/aero_flow_logging.py`，
  不属于配置类，因此没有 `--log-detailed-metrics` 开关。
- `save_interval` 当前控制 JSON 日志落盘；模型在 best 改善、每完整 20 轮和结束时保存。
- `lambda_distill`、`flow_lr`、`euler_steps` 只服务旧 distill 方法，MeanFlow 不使用它们。
