# AERO-Flow 代码检查与调试路线

检查日期：2026-09-08。范围为 `train_aero_flow.py` 开始的 Teacher/Student 新流程，
以及实际复用的 FM、坐标解码、轨迹成本和评分排序函数。不是整个历史 Phase/ROS 仓库重构。
本次没有修改预训练权重、Target V2、原物理成本定义、默认学习率或 loss 系数。

## 检查结论

核心设计及已测试契约未发现明显的 Teacher/Student 混更新、标签误反传、primitive/K
展开错位或断点恢复丢失优化器状态问题。Teacher 仅 FM 更新；Student 联合 loss 更新；
冻结 AERO 的参数和 BatchNorm buffers 保持不变。CPU 合约测试不能证明真实 GPU 训练收敛。

本次修复/加固：

1. **配置合并顺序**：原来 YAML 在 CLI 覆盖前校验，例如 `initialization: warm_start`
   配合命令行 `--flow-checkpoint` 会在 CLI 补齐前报错。现在先合并，再统一校验。
2. **配置输入校验**：原来的 `load(...) or {}` 会把 `[]`、`false`、`0` 等非字典值
   误当空配置。现在只把空文档/null 当空配置；其余非字典明确报错。新增 NumPy seed 上界检查。
3. **梯度诊断归约溢出**：有限的 float32 大梯度，其平方和/点积也可能溢出，导致范数为
   Inf、cosine 为 NaN，并污染 JSON/W&B。仅诊断归约改用 float64；训练精度、权重及梯度不变。
4. **安全指标索引设备**：成对比较索引明确创建在输入设备上；正式评估仍在 CPU 汇总。
5. **配置文件句柄**：独立运行配置测试发现旧 `config/config.py` 的未关闭文件警告，
   改用 with 读取 traj_opt.yaml 后及时关闭，读取值与派生公式保持不变。

## 必须知道但没有静默更改的风险

- **ESDF 域外零成本**：`loss/safety_loss.py` 的 `_query_sdf` 对超出有效网格域的采样点
  `masked_fill(..., 0)`。这不表示这些点已确认安全。新增合成网格测试复现此行为。
  若要修改此规则，需同步评估/重建 Target V2、更新成本身份，并重新比较基线，不能只改训练端。
- **raw e 的 clamp**：规划梯度在越界维度可能被截断；蒸馏在 raw 空间仍有梯度。
  应关注原始 OOR，而不能只看 clamp 后终端在范围内。
- **没有 Teacher 预热阶段**：两个新网络从随机初始化同时训练；早期蒸馏目标质量需要实验确认。
- **安全辅助头不是硬约束**：c_safe 不加到 c 上，也不作为推理过滤门槛；best 只按 selected
  真实总成本选择。安全子成本和失败案例应单独分析。
- **固定验证范围**：定期使用 train 400 / val 200；不代表全量 val 40000 或未见场景闭环测试。
- **恢复确定性范围**：保存两个 Adam、专用 RNG、epoch/offset；受控 CPU 测试下一步一致。
  CUDA grid_sample 反传等不保证逐位确定，设置 cudnn.deterministic 也不是所有算子的确定性保证。
- **配置来源容易混淆**：新训练超参数看 aero_flow.yaml；物理成本/尺度和 Teacher 架构仍看
  traj_opt.yaml。Python 类的 W&B 默认名与 YAML 名称不同，以 `--check-config` 输出为准。

## 按顺序阅读

| 顺序 | 文件/函数 | 阅读重点 |
|---|---|---|
| 1 | `train_aero_flow.py::main` | CLI/YAML 合并、只检查配置、CUDA、随机种子 |
| 2 | `config/aero_flow_config.py` 与 YAML | 默认值、loss 内外两层系数、interval 单位 |
| 3 | `policy/aero_flow_network.py` | 冻结 AERO、两个独立 head、推理只调用 Student |
| 4 | `policy/models/flow_head.py` | Teacher 的时间/方向编码、速度场、Euler |
| 5 | `policy/models/aero_flow_head.py` | Student shared_trunk 与 e/c/c_safe 分支 |
| 6 | `policy/aero_flow_dataset.py` | 全量数据、缓存身份、固定诊断顺序 |
| 7 | `policy/aero_flow_train.py::train_batch` | 一次 condition，先 FM 再 Student |
| 8 | `loss/aero_flow_loss.py` | raw 蒸馏、规划 SoftMin、评分 detach、日志分解 |
| 9 | `policy/flow_planning.py::canonical_true_planning_cost` | B/K/15 分组、body/world、YOPOLoss |
| 10 | `eval/aero_flow_metrics.py` | selected/oracle/regret 与分布/安全诊断 |
| 11 | `policy/aero_flow_checkpoint.py` | 自动编号、完整状态、不可变 best 引用、续训 |
| 12 | `policy/aero_flow_logging.py`、`aero_flow_progress.py` | W&B 横轴、窗口均值、进度/ETA |

核心新模块均补充中文模块/函数注释与关键行说明；复用的 FM/Flow/规划函数补了新流程调用说明。
历史 Phase trainer、ROS 节点和原 SafetyLoss 等不做无关重写。

## 推荐断点及预期内容

| 断点 | 应查看的变量 | 默认预期 |
|---|---|---|
| `main` 合并配置后 | `configuration.to_dict()` | aero_only、flow_checkpoint=None |
| `train_batch` 条件提取后 | batch、condition | depth `[B,1,96,160]`；condition `[B,73,3,5]` |
| `flow_matching_loss` 构造插值后 | x0、x1、t、xt | x1 `[B,15,1,9]`，xt=(1-t)x0+t*x1 |
| `forward_student_loss` Teacher 返回后 | teacher_e、noise | `[B,15,K,9]`；teacher_e.requires_grad=False |
| Student `forward` 共享层后 | hidden、e、c、c_safe | e `[B,15,K,9]`，c/c_safe `[B,15,K]` |
| `canonical_true_planning_cost` 解码后 | local、terminal、map_groups | 原始候选先换成 `[B,K,15,9]`，地图按 B*K 组 |
| `student_objective` 组合前 | costs、details、terms | cost 保留规划梯度，评分标签/SoftMin 权重 detach |
| `student_step` backward 后 | 各模块 `.grad` | 只有 Student 可有梯度 |
| `evaluate_and_save` | selected、best_selected_cost | 最小化 c 所选轨迹的真实成本均值 |
| `inference` | selected_index、primitive_index、sample_index | flat_index=primitive_index*K+sample_index |

`state` 是机体系物理 `[v,a,相对目标]`，由原 AERO 内部归一化，不要在入口重复归一化。
`e` 前三维是角度偏移/半径参数，不是 `[px,py,pz]`；物理解码之后才是 `[pT,vT,aT]`。
`valid_candidates` 仅代表数值有限；不能当碰撞检测结果。
`terms` 同时含原始项、加权项与子项，不能将其中所有值再相加作为总 loss。
`self.loss_weight` 只是原 AERO 风格的配置镜像；真正调参请改配置，不要只修改该列表。

## 本次验证及边界

执行以下测试组合：

```bash
python -m unittest tests.test_aero_flow_config tests.test_aero_flow_logging \
  tests.test_aero_flow_unified tests.test_flow_phase1_4 tests.test_flow_phase5_7 \
  tests.test_flow_phase8 tests.test_flow_phase9 -q
```

新增测试覆盖配置覆盖顺序/类型、seed 上界、大梯度范数/夹角、全无效 FM 跳过、
真实终端与 winner 索引对应、验证/梯度诊断不消费训练 RNG，以及 ESDF 域外成本契约。
原有测试继续覆盖两优化器隔离、标签 detach、真实 Poly5 规划梯度、评分共享层、
完整循环/编号保存/断点下一步一致和独立 checkpoint 推理。

最终结果：**91 项测试，87 项通过，4 项因 CUDA 不可用跳过**。
对三个已有共享模块（flow_head、flow_trainer、flow_planning）进行了去除注释/docstring 后的
AST 对比，确认本次仅补充说明、未改动其中数学实现。

另实际构造正式 AeroFlowData：全量 train=360000、val=40000；读取全部固定 train400/val200，
600 条 observation fingerprint、缓存目标形状与诊断身份均通过检查。
这不是对所有 40 万条缓存逐条扫描，也没有执行真实地图上的完整训练。

本次环境 torch=2.7.0+cu128，CUDA 不可用；W&B 使用 mock 测试，未发起在线上传。

## 怎样调试、怎样正式运行

```bash
cd /home/zp/AERO/AERO_FLOW/AERO_1
conda activate aero
python train_aero_flow.py --check-config
python -c "import torch; print('CUDA:', torch.cuda.is_available())"
```

CUDA 为 True 后，先小批量、单进程读取，关闭 W&B 网络依赖：

```bash
python train_aero_flow.py --batch-size 2 --num-workers 0 \
  --max-updates 10 --gradient-interval 5 --wandb-mode disabled
```

这个短流程仍加载地图、读取正式数据并进行初始/结束验证，不等同于只运行 10 次轻量 forward。
每次启动都会分配新的 saved/AeroFlow_N，不覆盖旧实验。若用 IDE 调试，可使用上述相同参数。

确认短流程正常后，正式训练：

```bash
wandb login
python train_aero_flow.py
```

默认 batch64、5 epochs、在线 W&B；没有网络可 `--wandb-mode offline`。
若从已有权重续训，选择实际 `saved/AeroFlow_N/epochN.pth` 或 `final.pt`，用 `--resume`，
并保持原 batch/lr/K/loss 配置。不要将 batch2 的调试 checkpoint 当成 batch64 的无缝续训。

训练曲线优先查看 `val/selection/global/selection/J_selected_true/mean`，结合 oracle、regret、
所选安全成本和 raw OOR 判断；仅看 student_total 下降不能说明最终轨迹质量变好。
