# 闭环轨迹可视化

在 AERO_1 根目录执行。脚本只需要 NumPy、Matplotlib，不加载模型、不启动 ROS。

## 绘制一个实验的全部轨迹

```bash
python eval/plot_closed_loop_trajectories.py \
  --run AERO-Flow-13 outputs/AeroFlow_13/best_forest_50_1 \
  --output-dir outputs/AeroFlow_13/best_forest_50_1/trajectory_plots
```

## 与 YOPO 对比

```bash
python eval/plot_closed_loop_trajectories.py \
  --run YOPO /home/zp/AERO/AERO_FLOW/YOPO/outputs/yopo_eval/forest \
  --run AERO-Flow-13 outputs/AeroFlow_13/best_forest_50_1 \
  --output-dir outputs/AeroFlow_13/best_forest_50_1/trajectory_comparison
```

`--run 标签 评测目录` 可以重复指定，每个标签必须唯一。默认按传入顺序分配蓝、橙等颜色。
评测目录应包含 `trials.csv` 和各轮 `trajectory.csv`；复制整个评测目录后优先读取目录内轨迹。

## 绘图口径与输出

- 左图 X–Y 俯视图，右图 X–Z 高度曲线；使用记录顺序，不进行平滑或按 X 排序。
- 默认包含有有效飞行记录的成功和失败轮次，图例 `n` 是实际绘制的轨迹数。
- 默认从速度首次超过阈值到首次进入目标半径；未到达目标的轨迹保留到 CSV 末尾。
- 阈值和到达半径读取各实验的 `effective_config.json`，缺失时分别使用 0.005 m/s、5 m。
- 静止、缺失、无效数据会跳过并打印原因；这是轨迹展示，不能代替全轮次成功率统计。
- 不同场景、地图或起终点分别出图，避免混叠不同任务。
- 每组保存 PNG、矢量 PDF；`report.json` 记录输入目录、包含/跳过的轮次和裁剪范围。
- 同一输出目录再次执行会更新同名文件；比较不同筛选方式时建议使用不同输出目录。

可选参数：

| 参数 | 作用 |
| --- | --- |
| `--scene forest --map-index 8` | 只绘制指定场景与地图 |
| `--mark-failures` | 将失败轮次绘制为虚线 |
| `--only-success` | 仅绘制成功轮次 |
| `--window full` | 绘制完整 CSV，包括起飞前和到达后的记录 |
| `--arrival-radius 5 --motion-threshold 0.005` | 显式统一各实验的裁剪阈值 |
| `--dpi 240` | 设置 PNG 分辨率 |
