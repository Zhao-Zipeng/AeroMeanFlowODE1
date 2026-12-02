# MeanFlow 敏感性分析方案

依据 2026-09-19 的本地代码/权重审计制定。参数范围是待验证的实验假设，不是已确认的最优配置。先筛训练稳定性，再用独立闭环验证判断收益。

## 可直接调的参数

当前值按 `config/aero_meanflow.yaml` 与配置类合并计算；下面 YAML 字段在 CLI 中将下划线换成连字符。

| 优先级 | 参数 | 当前值 | 建议候选 | 主要检验问题 |
|---|---|---|---|---|
| 1 | meanflow_time_steps | 0 | 0、10、20；后续可加 5 | 连续采样与显式端点采样的影响 |
| 1 | student_lr | 2e-4 | 2e-4、1e-4、5e-5 | head 更新速度与端点稳定性 |
| 2 | backbone_mode | full | full、partial、frozen | 联合梯度是否破坏表征 |
| 2 | backbone_lr | 1e-5 | 1e-5、3e-6、1e-6 | 解冻主干的更新强度；frozen 时无该参数组 |
| 2 | trajectory_weight | 1 | 1、0.5、0.2 | 端点轨迹优化是否过强 |
| 3 | lambda_mf | 1 | 0.3、1、3 | 在采样/学习率确定后复查分布约束强度 |
| 3 | score_weight | 1 | 0.5、1、2 | 评分拟合与共享表示之间的平衡 |
| 3 | tau_plan | 0.2 | 0.1、0.2、0.5 | 每个 primitive 内规划梯度分配的集中程度 |
| 3 | meanflow_adaptive_power | 0.2 | 0、0.2、0.5 | 对大误差样本的自适应降权 |
| 4 | lambda_rank | 0.1 | 0.05、0.1、0.3 | 总成本排序监督强度 |
| 4 | tau_rank | 0.2 | 0.1、0.2、0.5 | 排序标签/预测分布的温度 |
| 4 | lambda_safe | 0.5 | 0.25、0.5、1 | 辅助安全评分回归 |
| 4 | lambda_safe_rank | 0.1 | 0.05、0.1、0.3 | 辅助安全评分排序 |
| 4 | tau_safe | 0.2 | 0.1、0.2、0.5 | 辅助安全排序温度 |
| 4 | k_train | 8 | 4、8、16 | 每方向端点候选数；不改变 MFI 的单目标抽样数 |
| 5 | student_hidden_dim | 256 | 128、256、512 | head 容量及计算量 |
| 5 | meanflow_time_embed_dim | 64 | 16、32、64 | 时间编码容量，须为偶数 |
| 5 | meanflow_epsilon | 1e-4 | 1e-5、1e-4、1e-3 | 自适应权重在小误差区域的稳定性 |

时间参数：0 对应连续 U[0,1)；N>0 对应 {1/N,...,1}。N=10、20、5 时，t=1 抽样概率分别为 10%、5%、20%。这同时改变时间离散网格，不是纯粹只改变端点概率；要单独分析端点概率，需要增加“连续采样+端点混合”的实现。N 不是推理积分次数，不应将 N=1 作为正常分布训练配置。

自适应参数 p 越大，对大误差的相对降权越强；p=0 是普通 MSE，可能放大异常样本影响。tau_plan 越大，更多候选分到规划梯度，但不能据此保证多样性一定提高。

lambda_safe 是辅助评分权重，不是物理避障权重 wc。选轨仍按 c，不会额外加 c_safe。

## 第一轮：9 组时间采样 × head 学习率

固定 seed=42、batch=64、K_train=K_eval=8、full 主干、backbone_lr=1e-5、三个外层损失系数=1。组合如下：

| 时间采样 | lr=2e-4 | lr=1e-4 | lr=5e-5 |
|---|---|---|---|
| 连续：0 | t0_lr2e-4（基线） | t0_lr1e-4 | t0_lr5e-5 |
| 离散：10 | t10_lr2e-4 | t10_lr1e-4 | t10_lr5e-5 |
| 离散：20 | t20_lr2e-4 | t20_lr1e-4 | t20_lr5e-5 |

优先观察 t10_lr1e-4，但它只是针对端点异常的候选，不预判它最好。脚本按行顺序逐个训练，避免多个实验抢同一 GPU。

在仓库根目录运行：

```bash
conda activate aero

# 只验证 9 组配置、打印命令，不启动训练。
python experiments/meanflow_sensitivity_20260919/run_sweep.py --tag round1

# 全部顺序训练，每组先 5 轮；默认 W&B offline。
python experiments/meanflow_sensitivity_20260919/run_sweep.py --tag round1 --run

# 或者只跑基线与一个候选。
python experiments/meanflow_sensitivity_20260919/run_sweep.py \
  --tag pilot --only t0_lr2e-4 t10_lr1e-4 --epochs 5 --run
```

输出分别位于 `saved/meanflow_sensitivity_<tag>/<实验名>/`。改变学习率也会影响收敛速度，前 5 轮只用于检查异常与趋势，不能直接断言低学习率配置性能差。保留基线及若干候选，在相同总轮数下比较。

脚本支持 `--seed`、`--device`、`--wandb-mode`、`--epochs` 和 `--only`。已有输出目录会拒绝覆盖；中断后可用相同 tag 和 --only 选择尚未开始的组，已有部分训练的组通过训练入口恢复。其余未显式固定的参数沿用当次基础 YAML，并写入每组 configuration.json；同一轮实验期间不要修改基础 YAML。

## 第二轮与长期复核

先保留基线和 2–3 个候选延长到相同的 20–40 轮，再做小规模闭环验证。端点异常可能在后期形成，所以不能以 5 轮正常作为最终结论。

延长同一个实验时，从其保存的 configuration.json 加载配置，确保没有无意恢复成默认学习率/时间采样：

```bash
python train_aero_flow.py \
  --config saved/meanflow_sensitivity_round1/t10_lr1e-4/configuration.json \
  --resume saved/meanflow_sensitivity_round1/t10_lr1e-4/final.pt \
  --run-dir saved/meanflow_sensitivity_round1/t10_lr1e-4_extended20 \
  --epochs 20
```

共用配置加载器接受 JSON 格式映射。epochs=20 表示总共训练到第 20 轮。若原训练快照引用某个 best_step 文件，保留同目录的这些文件。

确定时间采样和学习率后：

1. 单独测试 backbone_mode=full/partial/frozen。
2. 对可训练主干单独测试 backbone_lr。
3. 固定前面的选择，再测 trajectory_weight=0.2/0.5/1。
4. 再测试 score_weight、tau_plan，必要时重新扫描 lambda_mf。
5. 对最终 1–2 组与基线使用相同的 50 或 100 轮预算、seed=42/43/44 复核。

改变方法超参数应新建实验，不从已训练模型 resume 作为从头敏感性实验；只延长轮数时才恢复原配置。init_checkpoint 是微调实验，不应与从原 AERO 初始化的实验混为一组。

## 怎样判定值得继续

已有 JSON 指标：selected true cost、oracle、selection regret、候选位置多样性、逐维角度 OOR，以及训练梯度/验证损失。不同 lambda_mf 的总 loss 不能直接横向排名。

闭环统一 K、noise_mode、场景、种子、控制参数及实际权重类型；关注成功率、最小间距分布、碰撞和到达，不只关注离线平均成本。先用独立的小规模闭环验证挑参数，最后再在保留的测试配置上评估。best 与 final/epoch100 分别记录，不能按目录中的 best 字样推断实际权重。

原审计中的端点 JVP、target clip rate 是专门探测的指标，当前训练日志并未按时间分桶自动保存。需要补充相同口径的端点探测；仅打开详细 W&B 日志不会自动生成这些新指标。

## 当前不值得扫，或需要改代码的项

- `flow_lr`、`euler_steps`、`lambda_distill` 不作用于 MeanFlow 分支。
- `num_workers`、日志间隔主要影响吞吐/记录，不作为第一轮算法参数。
- `k_eval` 与部署 num_samples 可做推理敏感性，但应固定它们完成训练参数比较后再测。
- `ws/wc/wg`、速度尺度、轨迹时长、ESDF 定义与缓存身份绑定，不能当作普通 loss 外层权重任意修改后沿用旧缓存。
- 梯度裁剪、学习率 scheduler、端点采样混合比例、边界惩罚系数目前没有对应的训练 CLI 参数，需要先实现才能做规范消融。

本次只生成并检查实验方案，没有启动训练。
