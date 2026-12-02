"""MeanFlow/旧 Flow 共用 Rich 进度显示；不参与训练状态或 checkpoint。

由 configuration.progress_bar（CLI --progress-bar/--no-progress-bar）控制。
显示名称沿用 AERO-Flow，不决定实际训练 method；以 configuration.json 为准。
"""

from rich.console import Console
from rich.progress import (BarColumn, Progress, SpinnerColumn, TaskProgressColumn,
                           TextColumn, TimeElapsedColumn, TimeRemainingColumn)


class AeroFlowProgress:
    """只负责显示；不修改训练 epoch/offset，不影响 RNG 和 checkpoint。

    总进度/epoch 进度单位是 iteration；验证条单位是观测数。
    ETA 是最近速度的估计，包含运行中的验证/保存停顿，不是预先测定的准确时间。
    """
    def __init__(self, enabled=True, console=None):
        console = console or Console()
        # 重定向日志或 CI 无 TTY 时关闭动态刷新；trainer 的普通 print 仍然输出。
        self.view = Progress(
            SpinnerColumn(), TextColumn("{task.description}"), BarColumn(),
            TaskProgressColumn(), TextColumn("{task.completed:.0f}/{task.total:.0f}"),
            TextColumn("已用"), TimeElapsedColumn(), TextColumn("剩余"), TimeRemainingColumn(),
            console=console, disable=not enabled or not console.is_terminal,
            refresh_per_second=4, speed_estimate_period=60,
        )
        # task 是 Rich 的显示条编号，与训练 global_step 无关，不会写入 checkpoint。
        self.total_task = None
        self.epoch_task = None

    def __enter__(self):
        """上下文启动 Rich，确保异常退出时也能收回终端显示。"""
        self.view.start()
        return self

    def __exit__(self, *exc):
        self.view.stop()

    def prepare_training(self, total_steps, completed_steps):
        # 恢复训练的旧 completed 仅作进度基数，不当作本次处理速度的样本。
        self.total_task = self.view.add_task("AERO-Flow 总训练", total=total_steps,
                                             completed=completed_steps, start=False)

    def start_training(self):
        """初始验证/update_0 保存完再开始计时，避免初始化拖慢训练 ETA。"""
        # 从正式训练开始估算速度，之前的加载数据/初始验证不会当成第一批训练耗时。
        self.view.start_task(self.total_task)

    def start_epoch(self, epoch, epochs, total_steps, completed_steps):
        """epoch 为人类可读的 1-based 编号；续训 completed_steps 从旧 offset 换算。"""
        if self.epoch_task is not None:
            self.view.remove_task(self.epoch_task)
        self.epoch_task = self.view.add_task(f"训练 Epoch {epoch}/{epochs}",
                                             total=total_steps, completed=completed_steps)

    def update_training(self, global_step, epoch_step):
        """使用绝对进度而非 advance，恢复旧 step 后不会重复累加。"""
        self.view.update(self.total_task, completed=global_step)
        self.view.update(self.epoch_task, completed=epoch_step)

    def finish_epoch(self):
        """完整 epoch 或 max_updates 中途停止均结束当前显示任务。"""
        self.view.stop_task(self.epoch_task)

    def start_validation(self, split, samples):
        """验证临时条：固定 train 400 或 val 200，完成后移除，避免多次验证堆满终端。"""
        label = "固定训练集验证" if split == "train" else "固定验证集验证"
        return self.view.add_task(label, total=samples)

    def update_validation(self, task, samples):
        self.view.update(task, completed=samples)

    def finish_validation(self, task):
        self.view.remove_task(task)
