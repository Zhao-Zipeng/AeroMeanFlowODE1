# AeroMeanFlow 一步生成策略 toy

测试两个问题：**一步生成能否表达多个有效解？后续任务优化是否会丢失这些解？**

这是当前项目生成机制的二维缩减实验；没有修改主算法或飞行实验。
MFI 与项目原公式逐值、逐梯度核对，不引入熵正则项或 Q-learning。

## 查看结果

- **[先读：全部实验的核心发现](RESULTS_OVERVIEW.md)**
- **[补充对照结果：单高斯与冷启动训练](supplement_results/REPORT.md)**
- **[真实 AeroMeanFlow 候选轨迹与统计](candidate_results/REPORT.md)**
- [完整结果与解释](results/REPORT.md)
- [多峰分布学习](results/figures/01_distribution_learning.png)
- [等价任务：训练过程对比](results/figures/02_equal_evolution_seed0.png)
- [三个独立训练种子的指标](results/figures/03_metrics_all_seeds.png)
- [三维分布展示](results/figures/04_reference_density_3d.png)
- [训练过程 GIF](results/figures/05_training_evolution.gif)
- [逐种子结果](results/final_per_seed.csv)、[汇总](results/summary.csv)
- [运行前确定的实验协议](PROTOCOL.md)
- [补充实验协议](SUPPLEMENT_PROTOCOL.md)

新增对照：单高斯闭式最大似然拟合；三个种子、两种任务、三个损失分支的
10,000 步冷启动训练；现有真实模型在 40 个缓存观测上的 K=8 候选解码。
冷启动结果与原热启动结果需一起阅读，不能只用热启动图推断联合目标始终保持多模态。

补充实验复现（已有输出不会覆盖）：

```bash
python toy/supplement.py --output supplement_reproduce
python toy/summarize_supplement.py --results supplement_reproduce
python toy/visualize_candidates.py --output candidates_reproduce
```

最后一个脚本依赖本项目现有权重、配置与 `probe_batch.pt`，使用 CPU 即可运行。
真实模型图展示候选几何差异，没有进行地图碰撞评估。

## 复现

使用项目已有的 `aero` Python 环境，不需要 ROS 或 CUDA。在项目根目录运行：

```bash
python toy/run.py --output results_reproduce
python toy/summarize.py --results results_reproduce
python toy/plot.py --results results_reproduce
```

默认种子为 0、1、2；先进行 6,000 步 MFI 预训练，再从同一权重分别进行
4,000 步分布学习、仅任务优化、联合学习。在等价低代价解和轻微不同代价两种
预先定义的任务上运行。训练与评价均为 K=8。

已有结果目录不会被静默覆盖。`--resume` 只能跳过已完整完成、配置和源代码
哈希一致的种子；不支持从单个种子中途恢复优化器状态。中途失败请保留目录，
另选输出目录重跑。训练脚本生成的文件仅允许位于 `toy/` 的子目录中。

重新绘制已有结果（不重新训练）：

```bash
python toy/summarize.py
python toy/plot.py
```

核对实现：

```bash
cd toy
python -m unittest test_toy -v
```

依赖：Python ≥3.10、PyTorch ≥2.0（`torch.func.jvp`）、NumPy、Matplotlib、Pillow。
实际版本、配置、种子和源码哈希保存在 `results/experiment.json`。

## 文件

| 文件 | 用途 |
|---|---|
| `model.py` | 二维策略、MFI、解析任务代价、K 候选聚合、几何有效性指标 |
| `run.py` | 可复现训练、共同初始化分支、保存样本和权重 |
| `plot.py` | 从真实样本生成 PNG / SVG / PDF / GIF |
| `summarize.py` | 重放最终模型、核对指标并生成中文报告 |
| `test_toy.py` | 与主项目 MFI 一致性及指标语义检查 |
| `supplement.py` | 冷启动训练、单高斯 MLE 对照 |
| `summarize_supplement.py` | 补充模型重放核验、可视化与报告 |
| `visualize_candidates.py` | 真实权重推理、物理轨迹解码、候选差异统计 |

参考图形组织来自 [Generative-Policy-Toy](https://github.com/HiccupRL/Generative-Policy-Toy)
与 [QVPO Figure 2](https://papers.nips.cc/paper_files/paper/2024/file/6111371a868af8dcfba0f96ad9e25ae3-Paper-Conference.pdf)。
本目录为新实现，没有复制或执行外部仓库代码。

**解释边界：** 有效样本比例不是无人机安全成功率；解析 oracle 不是学习评分器。
仅任务优化集中到一个最优解可以符合它自身的目标。本实验检验额外的多解保持要求，
不把“任务代价最低”和“模式最多”混作一个指标。
