"""W&B 记录适配：只接收标量，不 watch 模型、不上传地图或 checkpoint。

默认仅上传核心训练/验证 loss；完整诊断仍由 trainer 写入本地 JSON。
训练曲线按窗口内样本数加权，避免只抽取最后一个 batch。
"""

from collections import defaultdict
import math
from numbers import Real
from pathlib import Path

from policy.aero_flow_checkpoint import atomic_json
from config.config import cfg


# 除轨迹三分量外，暂停其他细分 loss、九维误差、分布/安全/排序指标、梯度等曲线。
# 需要恢复原来的完整 W&B 日志时，将此开关改为 True；不影响本地 JSON 或训练。
LOG_DETAILED_METRICS = False
# 使用与 trajectory 相同的 SoftMin 权重，三项之和等于 trajectory（浮点误差除外）。
# 已含 YOPOLoss 物理权重；尚未乘外层 trajectory_weight。
TRAJECTORY_LOSSES = frozenset(("trajectory_component/smooth", "trajectory_component/safe",
                              "trajectory_component/goal"))
# MeanFlow 为 7 项 train + 7 项 val；这里只控制上传范围，不控制损失计算或本地记录。
CORE_LOSSES = {
    "meanflow": frozenset(("meanflow_total", "meanflow", "trajectory", "score_system")) | TRAJECTORY_LOSSES,
    "sde_meanflow": frozenset(("meanflow_total", "meanflow", "trajectory", "score_system",
                               "sde_drift", "sde_diff", "sde_follow", "sde_sigma_mean")) | TRAJECTORY_LOSSES,
    "distill": frozenset(("student_total", "fm", "distill", "trajectory", "score_system")) | TRAJECTORY_LOSSES,
}


def flatten_scalars(value, prefix=""):
    """展开嵌套指标；跳过 None/非有限值，OOR 等短向量按维度保留。"""
    # 递归把多层字典展开为 a/b/c 指标名，W&B 才能对每个标量单独画曲线。
    if isinstance(value, dict):
        result = {}
        for key, child in value.items():
            result.update(flatten_scalars(child, f"{prefix}/{key}" if prefix else str(key)))
        return result
    if isinstance(value, (list, tuple)):
        # 例如九维 OOR 向量成为 .../0 到 .../8；None 表示指标未定义，不伪造为 0。
        return {key: scalar for i, child in enumerate(value)
                for key, scalar in flatten_scalars(child, f"{prefix}/{i}").items()}
    if isinstance(value, Real) and math.isfinite(value):
        return {prefix: value}
    return {}


class AeroFlowWandbLogger:
    """不持有训练计算图，只汇总 Python 标量；online/offline/disabled 不改变目标函数。"""
    def __init__(self, configuration, run_dir, identity, resume_source=None, start_step=0):
        self.run = None
        self.interval = configuration.wandb_log_interval
        self.core_losses = CORE_LOSSES[configuration.method]
        # 只累计窗口内标量和计数，不持有网络 Tensor/计算图，避免日志导致显存持续增长。
        self.pending_sum = defaultdict(float)
        self.pending_count = defaultdict(int)
        self.pending_batches = 0
        self.last_step = start_step
        self.last_gauges = {}
        if configuration.wandb_mode == "disabled":
            return  # disabled 不导入 SDK，也不访问网络或启动后台服务。
        import wandb
        # 新目录对应新 run；断点训练保留 global_step 横轴，而不是接着写原 W&B 内部 step。
        self.run = wandb.init(
            project=configuration.wandb_project, entity=configuration.wandb_entity,
            name=configuration.wandb_run_name or Path(run_dir).name,
            group=configuration.wandb_group, mode=configuration.wandb_mode,
            dir=str(run_dir), job_type="train", save_code=False,
            config={**configuration.to_dict(), "data_identity": identity,
                    "resolved_run_dir": str(Path(run_dir).resolve()),
                    "trajectory_cost_weights": {
                        "ws": float(cfg["ws"]), "wc": float(cfg["wc"]), "wg": float(cfg["wg"]),
                        "effective_smooth": float(cfg["ws"] / cfg["vel_max_train"] ** 5),
                        "effective_safe": float(cfg["wc"] * cfg["vel_max_train"]),
                        "effective_goal": float(cfg["wg"])},
                    "resume_source": str(resume_source) if resume_source else None,
                    "start_step": start_step, "wandb_training_reduction": "sample-weighted window mean"})
        try:
            self._configure_run(configuration, run_dir, resume_source, start_step)
        except BaseException:
            self.run.finish(exit_code=1)
            raise

    def _configure_run(self, configuration, run_dir, resume_source, start_step):
        """注册自定义横轴，记录可回溯的 run 信息；同一 iteration 可分别写训练/验证/梯度。"""
        self.run.define_metric("train/step")
        prefixes = ("train", "val", "diagnostic_train", "gradient") if LOG_DETAILED_METRICS else ("train", "val")
        for prefix in prefixes:
            self.run.define_metric(f"{prefix}/*", step_metric="train/step")
        if LOG_DETAILED_METRICS:
            self.run.define_metric("val/selection/global/selection/J_selected_true/mean", summary="min")
        self.run.summary.update({"status": "running", "resume_source": str(resume_source) if resume_source else ""})
        atomic_json(Path(run_dir) / "wandb_run.json", {
            "id": self.run.id, "project": configuration.wandb_project,
            "name": self.run.name, "mode": configuration.wandb_mode,
            "url": self.run.url if configuration.wandb_mode == "online" else None,
            "local_directory": self.run.dir, "start_step": start_step})

    def log_training(self, record, sample_count, gauges):
        """窗口累计原始/加权 loss；sample_count 用真实 batch 大小而非配置常量。

        fm=None 表示本步没有有效监督，跳过，不当成 0 拉低曲线。
        train FM 曲线是 batch FM 的样本加权均值；固定验证 FM 另按有效 primitive 数归约。
        """
        if self.run is None:
            return
        self.last_step, self.last_gauges = record["step"], gauges
        for key, value in record.items():
            if key == "step" or value is None:
                continue
            if not LOG_DETAILED_METRICS and key not in self.core_losses:
                continue
            metric = f"train/{key}" if key.endswith("gradient_norm") else f"train/loss/{key}"
            if isinstance(value, Real) and math.isfinite(value):
                # 按实际 batch 观测数加权，窗口末尾的小 batch 不会与完整 batch 等权。
                self.pending_sum[metric] += value * sample_count
                self.pending_count[metric] += sample_count
        self.pending_batches += 1
        if self.pending_batches >= self.interval:
            self.flush_training()

    def flush_training(self):
        """刷新未满窗口也可调用；只记录最后一步的 epoch/lr 等状态量，不把它们平均。"""
        if self.run is None or not self.pending_batches:
            return
        # 每个指标有独立分母；某些 batch 的 FM=None 会跳过，不混成零损失。
        metrics = {key: value / self.pending_count[key] for key, value in self.pending_sum.items()}
        extra = ({"train/window_batches": self.pending_batches,
                  **flatten_scalars(self.last_gauges, "train")} if LOG_DETAILED_METRICS else {})
        self.run.log({"train/step": self.last_step, **metrics, **extra})
        # 一次提交后清空窗口；完整逐步历史另由 trainer.history 和本地 JSON 保存。
        self.pending_sum.clear()
        self.pending_count.clear()
        self.pending_batches = 0

    def log_evaluation(self, record, best_selected_cost):
        """先补齐训练尾窗口，再上传固定 val 的核心 loss；当前默认不上传固定 train 诊断。"""
        if self.run is None:
            return
        self.flush_training()
        if LOG_DETAILED_METRICS:
            # diagnostic_train 是固定训练子集；避免与随机训练 batch 曲线混为一谈。
            metrics = {**flatten_scalars(record["train"], "diagnostic_train"),
                       **flatten_scalars(record["val"], "val")}
        else:
            metrics = flatten_scalars({key: value for key, value in record["val"].get("loss", {}).items()
                                       if key in self.core_losses}, "val/loss")
        self.run.log({"train/step": record["step"], **metrics})
        # best 真实选中成本保留在 run 摘要，精简模式下不额外画一条曲线。
        self.run.summary["best_selected_true_cost"] = best_selected_cost

    def log_gradients(self, record):
        """精简模式不上传梯度；trainer 仍计算并保存 JSON，开详细日志才绘制 gradient 曲线。"""
        if self.run is not None and LOG_DETAILED_METRICS:
            self.flush_training()
            self.run.log({"train/step": record["step"],
                          **flatten_scalars({k: v for k, v in record.items() if k != "step"}, "gradient")})

    def update_summary(self, values):
        """写最终状态/最佳成本/输入审计结果，disabled 模式下为空操作。"""
        if self.run is not None:
            self.run.summary.update(values)

    def finish(self, exit_code=0):
        """正常与异常退出都应调用；即使最后一次 log 失败，也关闭 W&B 后台服务。"""
        if self.run is not None:
            try:
                self.flush_training()  # 不丢弃不足 interval 的最后一个窗口。
                if exit_code:
                    self.run.summary["status"] = "failed"
            finally:
                self.run.finish(exit_code=exit_code)
