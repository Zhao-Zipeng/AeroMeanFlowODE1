"""AERO-Flow 正式 trainer，结构对应原 YopoTrainer。

阅读顺序：__init__ -> train_batch -> forward_and_compute_loss -> train/eval_one_epoch。
distill: 一个 iteration 有两个 optimizer.step：FM Teacher step、联合 Student e/c step。
meanflow: 一个 iteration 仅一次联合 MeanFlow/轨迹/评分 step，没有 Teacher 或蒸馏。
student_head/optimizer_student/student_generator 为兼容旧接口保留的内部名称；
meanflow 模式中对应唯一生成网络及其一步输出噪声。fm_generator 用于 MFI 目标采样。
没有多阶段脚本拼接，没有通过 Euler 反向传播的 Planning step。

关键张量：condition [B,C,3,5]；配对 noise/终端 [B,15,K,9]；候选成本 [B,15,K]。
progress.epoch 为已完成轮数（从 0 开始）；offset 为当前轮已消费的观测数；
global_step 为完成的 batch/iteration 数；MeanFlow 每步一次更新，旧蒸馏路径每步两次。
数据/ESDF 只在正式入口构建，CPU 测试用注入的解析场，不代表完整 GPU 验证。
"""

from collections import defaultdict
import copy
import math
from pathlib import Path
import time

import torch

from eval.aero_flow_metrics import evaluate_collected, summary
from loss.aero_flow_loss import (canonical_true_planning_cost, flow_matching_loss,
                                 fm_dimension_losses, forward_student_loss, gradient_pair_metrics)
from policy.aero_flow_checkpoint import (atomic_json, cache_inventory, copy_checkpoint, create_run_directory, load_checkpoint,
                                         export_inference_checkpoint, load_fm_teacher, load_initial_weights,
                                         save_checkpoint, save_inference_checkpoint, state_sha256)
from policy.aero_flow_dataset import AeroFlowData
from policy.aero_flow_logging import AeroFlowWandbLogger
from policy.aero_flow_network import AeroFlowNetwork
from policy.aero_flow_progress import AeroFlowProgress
from policy.flow_trainer import batch_to_device
from loss.meanflow_loss import forward_meanflow_loss


def require_training_cuda(device):
    """正式训练必须有 CUDA；设置当前设备，使旧 YOPOLoss 的 cuda 默认设备与策略一致。"""
    device = torch.device(device)
    if device.type != "cuda" or not torch.cuda.is_available():
        raise RuntimeError("正式 AERO-Flow 训练需要 CUDA；不会用 CPU 替代。CPU 仅运行 tests。")
    torch.cuda.set_device(device)
    return device


class AeroFlowTrainer:
    """生成训练协调器；MeanFlow 单优化器，旧蒸馏路径双优化器。"""
    def __init__(self, configuration, policy=None, objective=None):
        self.configuration = configuration.validate()
        # 后续所有分支只依据这个标志；共享类名不代表必须使用旧 Teacher/Student。
        self.is_meanflow = configuration.method == "meanflow"
        self.device = torch.device(configuration.device)
        # 注入 policy/objective 仅用于独立 CPU 合约测试，正式入口必须经过 CUDA 检查。
        if policy is None or objective is None:
            require_training_cuda(self.device)
        self.policy = policy if policy is not None else AeroFlowNetwork.from_aero_checkpoint(
            configuration.path("aero_checkpoint"), self.device, configuration.student_hidden_dim,
            configuration.method, configuration.meanflow_time_embed_dim)
        if self.policy.method != configuration.method:
            raise ValueError("Policy/configuration method mismatch")
        self.policy.configure_backbone(configuration.backbone_mode)
        # 外层 train() 会开启 Teacher/Student 训练模式，但 AeroFlowNetwork.train 已保证 AERO 保持 eval。
        self.policy = self.policy.to(self.device).train()
        # 参考副本不注册进部署 policy，不增加在线推理开销；它始终代表建缓存时的原 AERO。
        self.reference_aero_sha256 = state_sha256(self.policy.aero.state_dict())
        self.reference_aero = (copy.deepcopy(self.policy.aero).requires_grad_(False).eval()
                               if configuration.backbone_mode != "frozen" or configuration.init_checkpoint else None)
        self.initialization_source = None
        if configuration.init_checkpoint:
            self.initialization_source = load_initial_weights(
                self.policy, configuration.path("init_checkpoint"), self.reference_aero_sha256)
        if objective is None:
            from loss.loss_function import YOPOLoss
            objective = YOPOLoss()
        self.yopo_loss = objective
        # 与原 AERO 名称兼容；实际 loss 使用 configuration 中同一组系数，
        # 调参请修改配置，不要只在调试器里修改这个列表（列表不是 loss 的数据源）。
        self.loss_weight = [configuration.trajectory_weight, configuration.score_weight]
        # MeanFlow 只创建 optimizer_student，管理生成 head 与可选解冻主干两组参数。
        # 旧 distill 另建 optimizer_flow，两个 Adam 参数无重叠。
        self.optimizer_flow = (None if self.is_meanflow else
                               torch.optim.Adam(self.policy.flow_head.parameters(), lr=configuration.flow_lr))
        student_groups = [{"params": list(self.policy.student_head.parameters()), "lr": configuration.student_lr}]
        backbone_parameters = [p for p in self.policy.aero.parameters() if p.requires_grad]
        if backbone_parameters:
            student_groups.append({"params": backbone_parameters, "lr": configuration.backbone_lr})
        self.optimizer_student = torch.optim.Adam(student_groups, lr=configuration.student_lr)
        # 用 Python 对象 id 比较参数是否重叠，比比较参数名称更直接。
        flow_ids = ({id(p) for group in self.optimizer_flow.param_groups for p in group["params"]}
                    if self.optimizer_flow is not None else set())
        student_ids = {id(p) for group in self.optimizer_student.param_groups for p in group["params"]}
        if flow_ids & student_ids:
            raise ValueError("Teacher/Student optimizers must not overlap")
        trainable_ids = {id(p) for p in self.policy.parameters() if p.requires_grad}
        if trainable_ids != flow_ids | student_ids:
            raise ValueError("Unexpected trainable modules outside Teacher/Student")
        # 两条独立随机数流：fm_generator 在 MeanFlow 中抽缓存目标、epsilon 和随机 t；
        # student_generator 抽 t=1 的 K 条候选噪声。改变 K 不会改变分布目标抽样序列。
        self.fm_generator = torch.Generator(device=self.device).manual_seed(configuration.seed + 1)
        self.student_generator = torch.Generator(device=self.device).manual_seed(configuration.seed + 2)
        # SHA 同时覆盖 AERO 参数和 buffers；结束时检查冻结模块是否被意外修改。
        self.frozen_sha256 = state_sha256(self.policy.frozen_aero_state())
        self.identity = {}
        # epoch=0、offset=0 表示尚未开始第一轮；global_step=0 表示尚未完成任何训练 batch。
        self.progress = {"epoch": 0, "offset": 0, "global_step": 0, "fm_updates": 0, "student_updates": 0}
        # MeanFlow 不统计 Teacher 更新；student_updates 为旧接口保留，与 meanflow_updates 同增。
        if self.is_meanflow:
            self.progress.pop("fm_updates")
            self.progress["meanflow_updates"] = 0
        self.best_selected_cost = None
        self.best_checkpoint = None
        # history 只持久化到独立 JSON 日志，不再打包进训练或推理 checkpoint。
        self.history = {"training": [], "evaluation": [], "gradient_conflict": []}
        self.history_scope = "current_run"
        self.data = None
        self.wandb_logger = None
        self.progress_display = None

    def condition(self, batch):
        """batch.state 保持物理量；由原 AERO 内部进行输入归一化，且不修改原 batch。"""
        return self.policy.extract_condition(batch["depth"], batch["state"])

    def forward_and_compute_loss(self, batch, condition=None, noise=None, loss_generator=None):
        """按 method 路由损失；MeanFlow 返回三项联合目标，最后的 Teacher 位置为 None。"""
        # 一个 batch 只提取一次 h；随机 t 的分布监督和 t=1 的轨迹监督复用同一张特征图。
        # 主干解冻时保留图，两个分支的梯度最后汇合后只更新一次。
        condition = self.condition(batch) if condition is None else condition
        if noise is None:
            # B=batch 观测数；15=特征网格位置数；K=k_train；9=单条噪声向量维数。
            # 例如 B=64、K=4，总共 64×15×4 条候选，每条有九维噪声。
            noise = torch.randn(len(condition), 15, self.configuration.k_train, 9,
                                device=self.device, dtype=condition.dtype,
                                generator=self.student_generator)
        # 验证/诊断显式传入 loss_generator，避免消耗正式训练的目标/时间采样 RNG。
        if self.is_meanflow:
            return forward_meanflow_loss(self.policy, self.yopo_loss, batch, condition, noise,
                                        self.configuration, loss_generator if loss_generator is not None else self.fm_generator)
        return forward_student_loss(self.policy, self.yopo_loss, batch, condition,
                                    noise, self.configuration)

    @staticmethod
    def check_gradients(module):
        """拒绝缺失/NaN/Inf 梯度，返回裁剪前 L2 范数；此函数不执行梯度裁剪。"""
        gradients = [p.grad for p in module.parameters() if p.grad is not None]
        if not gradients or not all(torch.isfinite(g).all() for g in gradients):
            raise FloatingPointError("Missing or non-finite trainable gradients")
        # 梯度本身有限不保证 float32 的平方和有限；用 float64 归约避免日志溢出。
        return torch.stack([g.detach().double().square().sum() for g in gradients]).sum().sqrt().item()

    def fm_step(self, batch, condition):
        """A 步：缓存目标加权抽样 + 线性插值 FM，仅更新 flow_head。

        全部 primitive 都无有效目标时跳过 Adam（不伪造一个零 loss 更新动量）。
        返回 FM 标量/梯度范数/九维误差；前两项在跳过时为 None。
        """
        if self.is_meanflow:
            raise RuntimeError("MeanFlow has no FM Teacher step")
        # 清除另一个 optimizer 残留的 grad，审计 None 时不会误判上一步的旧梯度。
        self.optimizer_student.zero_grad(set_to_none=True)
        self.optimizer_flow.zero_grad(set_to_none=True)
        # 此 FM 调用使用缓存目标，与下面 Student 的 K 条噪声配对蒸馏是两件事。
        # FM 不消费表征计算图；原图留给本批 Student，主干仅由 Student 优化器更新一次。
        loss, details = flow_matching_loss(self.policy.flow_head, condition.detach(), batch, self.fm_generator)
        if loss is None:
            return None, None, {}
        dimensions = {key: value.item() for key, value in
                      fm_dimension_losses(details, batch["flow_primitive_valid"]).items()}
        loss.backward()
        norm = self.check_gradients(self.policy.flow_head)
        # backward 只计算梯度；真正修改 Teacher 参数的是这一行。
        self.optimizer_flow.step()
        self.progress["fm_updates"] += 1
        self.optimizer_flow.zero_grad(set_to_none=True)
        return loss.item(), norm, dimensions

    def student_step(self, batch, condition):
        """生成网络联合更新：MeanFlow 的唯一训练 step；旧路径中则是 Student B 步。

        MFI/轨迹更新终端分支和共享层，评分更新评分分支和共享层；主干按配置接收梯度。
        先 zero_grad，再一次 backward，检查有限性，最后一次 optimizer.step。
        """
        if self.optimizer_flow is not None:
            self.optimizer_flow.zero_grad(set_to_none=True)
        self.optimizer_student.zero_grad(set_to_none=True)
        # 下划线表示本步骤不使用的返回值；terms 用于日志，不需要再次对它们 backward。
        loss, terms, _, _, _, _ = self.forward_and_compute_loss(batch, condition)
        loss.backward()
        norm = self.check_gradients(self.policy.student_head)
        if not self.is_meanflow and any(p.grad is not None for p in self.policy.flow_head.parameters()):
            raise RuntimeError("Student loss leaked into Teacher")
        if any(p.grad is not None for p in self.policy.aero.parameters() if not p.requires_grad):
            raise RuntimeError("Student loss leaked into frozen AERO")
        backbone_norm = (self.check_gradients(self.policy.aero)
                         if self.configuration.backbone_mode != "frozen" else None)
        # 同时更新生成网络各分支和允许微调的主干；不是每个 loss 单独 step。
        self.optimizer_student.step()
        self.progress["student_updates"] += 1
        if self.is_meanflow:
            self.progress["meanflow_updates"] += 1
        record = {key: value.item() for key, value in terms.items()}
        record["student_gradient_norm"] = norm
        if backbone_norm is not None:
            record["backbone_gradient_norm"] = backbone_norm
        self.optimizer_student.zero_grad(set_to_none=True)
        return record

    def train_batch(self, batch):
        """每个 batch 的训练入口；MeanFlow 直接联合更新，旧分支才先执行 FM Teacher step。"""
        self.policy.train()
        # DataLoader 返回 CPU batch；搬到训练设备后只提取一次 condition。
        batch = batch_to_device(batch, self.device)
        condition = self.condition(batch)
        # MeanFlow 提前返回，后面的 fm_step/Teacher 采样完全不执行。
        if self.is_meanflow:
            record = self.student_step(batch, condition)
            self.progress["global_step"] += 1
            return {**record, "step": self.progress["global_step"]}
        fm, fm_norm, dimensions = self.fm_step(batch, condition)
        record = self.student_step(batch, condition)
        # 一次 global_step 包含 FM 尝试更新和 Student 更新；FM 全无效时其更新计数可以少一些。
        self.progress["global_step"] += 1
        return {**record, **dimensions, "fm": fm, "fm_gradient_norm": fm_norm,
                "step": self.progress["global_step"]}

    def gradient_diagnostics(self):
        """在固定训练子集上比较 MFI（旧路径为蒸馏）与轨迹梯度，不执行参数更新。"""
        # 只取固定 train 子集的第一个 batch，再裁成 gradient_batch_size；这不是额外训练数据。
        batch = next(iter(self.data.loader(self.data.fixed_datasets["train"])))
        n = min(self.configuration.gradient_batch_size, len(batch["depth"]))
        batch = {key: value[:n] for key, value in batch.items()}
        batch = batch_to_device(batch, self.device)
        noise = self.data.noises["train"][:n, :, :self.configuration.k_train].to(self.device)
        # 诊断噪声已经按 k_eval 调整；若不足 k_train，使用独立固定 RNG 重建整份 noise。
        # 不消费 student_generator，因此改诊断频率不会改变后续训练的噪声序列。
        if noise.shape[2] != self.configuration.k_train:
            generator = torch.Generator(device=self.device).manual_seed(self.configuration.seed + 10)
            noise = torch.randn(n, 15, self.configuration.k_train, 9,
                                generator=generator, device=self.device)
        loss_generator = torch.Generator(device=self.device).manual_seed(self.configuration.seed + 101)
        _, terms, _, _, _, _ = self.forward_and_compute_loss(batch, noise=noise, loss_generator=loss_generator)
        # 只对比两种损失在生成 head 参数上的梯度，不包含主干，也不包含评分任务的梯度。
        # autograd.grad 不写 parameter.grad，cosine<0 说明该次两个方向有冲突。
        distribution_name = "meanflow" if self.is_meanflow else "distill"
        metrics = gradient_pair_metrics(terms[distribution_name], terms["trajectory"], self.policy.student_head.parameters())
        if self.is_meanflow:
            metrics["meanflow_gradient_norm"] = metrics.pop("distill_gradient_norm")
        coefficient = self.configuration.lambda_mf if self.is_meanflow else self.configuration.lambda_distill
        metrics[f"weighted_{distribution_name}_gradient_norm"] = metrics[f"{distribution_name}_gradient_norm"] * coefficient
        metrics["weighted_trajectory_gradient_norm"] = metrics["trajectory_gradient_norm"] * self.configuration.trajectory_weight
        record = {"step": self.progress["global_step"], **metrics}
        self.history["gradient_conflict"].append(record)
        if self.wandb_logger is not None:
            self.wandb_logger.log_gradients(record)

    @torch.no_grad()
    def eval_one_epoch(self, split="val"):
        """固定 Phase 7.10B 集合，用固定的 k_eval 条噪声评价当前生成网络。

        此处是固定诊断集验证，并非全量 40000 条验证集或未见场景测试。
        """
        # eval 固定层行为，no_grad 关闭反向图；torch.func.jvp 的前向模式求导仍可运行，
        # 所以 MeanFlow 验证也能计算 identity loss，不需要对参数 backward。
        self.policy.eval()
        # 所有指标先收集到 CPU，再对完整诊断集计算分位数/比例，避免平均 batch 中位数。
        collected = defaultdict(list)
        loss_sum, fm_dimensions_sum = defaultdict(float), defaultdict(float)
        fm_sum, fm_count, offset = 0., 0, 0
        # 每次重置独立种子，让验证 MFI/FM 的目标/时间采样可比较，不影响训练序列。
        generator = torch.Generator(device=self.device).manual_seed(self.configuration.seed + 100)
        # t=1 的生成 noise 则来自磁盘固定样本；与随机时间的分布监督噪声区分。
        validation_task = None
        if self.progress_display is not None:
            validation_task = self.progress_display.start_validation(split, len(self.data.fixed_datasets[split]))
        for batch in self.data.loader(self.data.fixed_datasets[split]):
            batch = batch_to_device(batch, self.device)
            condition = self.condition(batch)
            n = len(condition)
            # offset 与诊断集顺序同步推进，让每条观测每次验证都拿到相同的 K_eval 条噪声。
            noise = self.data.noises[split][offset:offset+n].to(self.device)
            _, terms, _, prediction, costs, teacher_e = self.forward_and_compute_loss(batch, condition, noise, loss_generator=generator)
            for key, value in terms.items():
                # 按本 batch 观测数加权，避免最后一个小 batch 与完整 batch 占同样权重。
                # 这里统计 batch 损失的观测加权均值；FM 另按有效 primitive 数加权。
                loss_sum[key] += value.item() * n
            # MeanFlow 与原 AERO 使用同一套真实成本；只有旧方法还额外评估 Teacher。
            teacher_costs = (None if self.is_meanflow else
                             canonical_true_planning_cost(self.policy, self.yopo_loss, teacher_e, batch))
            # AERO 基线按原 head 的预测评分选择；不拿真实成本最优的 AERO 当部署基线。
            reference_condition = (self.reference_aero.extract_condition(batch["depth"], batch["state"])
                                   if self.reference_aero is not None else condition)
            aero_e, aero_scores = self.policy.baseline_from_condition(reference_condition)
            aero_costs = canonical_true_planning_cost(self.policy, self.yopo_loss, aero_e, batch)
            fm, fm_details = ((None, {}) if self.is_meanflow else
                              flow_matching_loss(self.policy.flow_head, condition, batch, generator))
            valid_count = int(batch["flow_primitive_valid"].sum())
            # FM reduction 是有效 primitive 均值，因此用有效 primitive 数汇总验证 FM。
            if fm is not None:
                fm_sum += fm.item() * valid_count
                fm_count += valid_count
                for key, value in fm_dimension_losses(fm_details, batch["flow_primitive_valid"]).items():
                    fm_dimensions_sum[key] += value.item() * valid_count
            row = {"c": prediction["c"], "c_safe": prediction["c_safe"],
                   "student_e": prediction["e"], "true_total": costs["total"],
                   "aero_total": aero_costs["total"], "aero_scores": aero_scores,
                   "environment_id": batch["environment_id"], "target": batch["flow_target_params"],
                   "target_mask": batch["flow_target_valid_mask"], "target_weights": batch["flow_target_weights"]}
            if teacher_e is not None:
                row.update(teacher_e=teacher_e, teacher_total=teacher_costs["total"])
            row.update({f"true_{name}": value for name, value in costs["components"].items()})
            for key, value in row.items():
                # 移到 CPU 累积完整诊断集，避免让所有评估结果长期占用 GPU 显存。
                collected[key].append(value.cpu())
            offset += n
            if validation_task is not None:
                self.progress_display.update_validation(validation_task, offset)
        result = evaluate_collected({key: torch.cat(values) for key, values in collected.items()}, self.policy.state_transform,
                                    generator_name="meanflow" if self.is_meanflow else "student")
        result["fm"] = fm_sum / fm_count if fm_count else None
        result["loss"] = {key: value / offset for key, value in loss_sum.items()}
        if self.is_meanflow:
            result.pop("fm")
            result["meanflow"] = result["loss"]["meanflow"]
        else:
            result["loss"]["fm"] = result["fm"]
        result["loss"].update({key: value / fm_count for key, value in fm_dimensions_sum.items()})
        result["observations"] = offset
        self.policy.train()
        if validation_task is not None:
            self.progress_display.finish_validation(validation_task)
        return result

    def evaluate_and_save(self):
        """比较实际选中轨迹的真实成本；best 不是最低 FM、最低总 loss 或最低 oracle。"""
        record = {"step": self.progress["global_step"], "train": self.eval_one_epoch("train"),
                  "val": self.eval_one_epoch("val")}
        self.history["evaluation"].append(record)
        # best 规则：先按生成网络的 c 选轨迹，再对选中轨迹的真实 J 在固定 val 集求平均。
        # 不是直接取所有候选中真实 J 最低的 oracle，也不是闭环飞行成功率。
        selected = record["val"]["selection"]["global"]["selection"]["J_selected_true"]["mean"]
        # Flow/Student 候选池都在变化；不能照搬 Phase 9 的 best-regret 选择规则。
        if self.best_selected_cost is None or selected < self.best_selected_cost:
            self.best_selected_cost = selected
            # 暂停逐次 best 历史快照，仅覆盖保存最新 best，避免大量占用磁盘。
            # best_path = self.run_dir / f"best_step_{record['step']:07d}.pt"
            # save_checkpoint(best_path, self)
            best_path = self.run_dir / "best.pt"
            self.best_checkpoint = str(best_path.resolve())
            save_checkpoint(best_path, self)
            save_inference_checkpoint(self.run_dir / "best_inference.pt", self)
        print(f"[validation step {record['step']}] selected true cost={selected:.6f}, "
              f"best={self.best_selected_cost:.6f}", flush=True)
        if self.wandb_logger is not None:
            self.wandb_logger.log_evaluation(record, self.best_selected_cost)
        self.write_metrics()

    def write_metrics(self):
        """把标量历史拆成 JSON；W&B 关闭时仍可离线查看，文件用临时文件原子替换。"""
        atomic_json(self.run_dir / "training_log.json", self.history["training"])
        atomic_json(self.run_dir / "validation_loss_metrics.json", [
            {"step": row["step"], **{split: row[split].get("loss", {}) for split in ("train", "val")}}
            for row in self.history["evaluation"]])
        # flow_metrics 文件名沿用旧接口；MeanFlow 中内容是 meanflow 分布指标，无 Teacher。
        mappings = {"flow_metrics.json": "distribution", "planning_metrics.json": "planning",
                    "selection_metrics.json": "selection", "safety_metrics.json": "safety"}
        for filename, field in mappings.items():
            rows = [{"step": row["step"], **{split: row[split][field] for split in ("train", "val")}}
                    for row in self.history["evaluation"]]
            if field == "distribution":
                for target, source in zip(rows, self.history["evaluation"]):
                    name = "meanflow" if self.is_meanflow else "fm"
                    target[name] = {split: source[split][name] for split in ("train", "val")}
            atomic_json(self.run_dir / filename, rows)
        atomic_json(self.run_dir / "cost_metrics.json", [
            {"step": row["step"], **{split: {
                key: row[split]["selection"]["global"][key] for key in ("regression", "ranking")}
                for split in ("train", "val")}} for row in self.history["evaluation"]])
        cosine = [row["cosine"] for row in self.history["gradient_conflict"] if row["cosine"] is not None]
        atomic_json(self.run_dir / "gradient_conflict_metrics.json", {
            "scope": ("MeanFlow identity vs trajectory" if self.is_meanflow else "Student distillation vs trajectory")
                     + "; statistics across diagnostic updates",
            "history": self.history["gradient_conflict"], "cosine": summary(cosine),
            "fraction_cosine_negative": sum(value < 0 for value in cosine) / len(cosine) if cosine else None})

    def train_one_epoch(self):
        """从当前 epoch/offset 继续读取；每完整训练 20 轮保存一次 epochN.pth。"""
        epoch = self.progress["epoch"]
        epoch_started = time.monotonic()
        # 显示进度以 batch 为单位，断点 offset 以观测为单位，因此这里要除 batch_size。
        epoch_step = math.ceil(self.progress["offset"] / self.configuration.batch_size)
        if self.progress_display is not None:
            self.progress_display.start_epoch(
                epoch + 1, self.configuration.epochs,
                math.ceil(len(self.data.train_dataset) / self.configuration.batch_size), epoch_step)
        for batch in self.data.train_loader(epoch, self.progress["offset"]):
            record = self.train_batch(batch)
            # 用真实已完成 batch 大小记账；只有 train_batch 成功返回才推进数据位置。
            self.progress["offset"] += len(batch["depth"])
            # 用实际 batch 大小推进，drop_last=False 的最后一个小 batch 也不能丢。
            if self.progress["offset"] == len(self.data.train_dataset):
                self.progress["epoch"] += 1
                self.progress["offset"] = 0
            # 逐步日志保留原始标量；不要把这份完整历史误认为只保存最新一次结果。
            self.history["training"].append(record)
            step = self.progress["global_step"]
            if self.wandb_logger is not None:
                self.wandb_logger.log_training(record, len(batch["depth"]), {
                    "epoch": epoch + 1,
                    **({"meanflow_updates": self.progress["meanflow_updates"]} if self.is_meanflow else
                       {"fm_updates": self.progress["fm_updates"]}),
                    "student_updates": self.progress["student_updates"],
                    **({"lr/flow": self.optimizer_flow.param_groups[0]["lr"]} if self.optimizer_flow is not None else {}),
                    "lr/student": self.optimizer_student.param_groups[0]["lr"],
                    **({"lr/backbone": self.optimizer_student.param_groups[1]["lr"]}
                       if len(self.optimizer_student.param_groups) > 1 else {})})
            if step % self.configuration.log_interval == 0:
                print((f"[step {step}] MeanFlow={record['meanflow']:.5f} " if self.is_meanflow else
                       f"[step {step}] FM={record['fm']} distill={record['distill']:.5f} ") +
                      f"trajectory={record['trajectory']:.5f} score={record['score']:.5f}", flush=True)
            if step % self.configuration.gradient_interval == 0:
                self.gradient_diagnostics()
            # 取模为 0 表示到达固定步数间隔；可能在一个 epoch 内验证多次。
            if step % self.configuration.eval_interval == 0:
                self.evaluate_and_save()
            # 当前此间隔仅触发日志落盘，下面 step_*.pt 保存语句已注释掉。
            if step % self.configuration.save_interval == 0:
                self.write_metrics()
                # 暂停周期 step 快照以节省磁盘；仍保留 epoch、best 和 final 快照。
                # save_checkpoint(self.run_dir / f"step_{step:07d}.pt", self)
            # 只有刚好读完当前 epoch 且轮数是 20 的倍数才保存；两个条件缺一不可。
            if self.progress["epoch"] == epoch + 1 and (epoch + 1) % 20 == 0:
                # 仅保存 epoch20/40/60...；中途截断不保存未完成轮次的快照。
                save_checkpoint(self.run_dir / f"epoch{epoch + 1}.pth", self)
                save_inference_checkpoint(self.run_dir / f"epoch{epoch + 1}_inference.pt", self)
            epoch_step += 1
            if self.progress_display is not None:
                self.progress_display.update_training(step, epoch_step)
            if self.configuration.max_updates and step >= self.configuration.max_updates:
                # max_updates 是全局总步数上限；resume 时不是“再训练这么多步”。
                break
        if self.progress_display is not None:
            self.progress_display.finish_epoch()
        completed = self.progress["epoch"] == epoch + 1
        print(f"Epoch {epoch + 1}/{self.configuration.epochs} "
              f"{'完成' if completed else '本次停止（未完成此轮）'} | "
              f"本次该轮用时 {time.monotonic() - epoch_started:.1f}s | "
              f"global step={self.progress['global_step']}", flush=True)

    def train(self, resume=None):
        """异常退出也关闭 W&B；训练本身与 JSON 审计逻辑由 _train_run 管理。"""
        self.wandb_logger = None
        exit_code = 1
        try:
            with AeroFlowProgress(enabled=self.configuration.progress_bar) as display:
                self.progress_display = display
                self._train_run(resume)
                exit_code = 0
        finally:
            self.progress_display = None
            if self.wandb_logger is not None:
                self.wandb_logger.finish(exit_code=exit_code)

    def _train_run(self, resume=None):
        """正式数据构建、身份校验、初始化、epoch 训练、评估与审计。"""
        # 训练报找不到 diagnostic_manifest.json 时会停在这里；还没进入 batch 更新循环。
        if resume and self.configuration.init_checkpoint:
            raise ValueError("resume and init_checkpoint cannot be used together")
        self.data = AeroFlowData(self.configuration)
        self.identity = self.data.identity
        if self.initialization_source:
            for key in ("aero_checkpoint_sha256", "target_v2_generation_fingerprint_sha256", "target_v2_manifest_sha256"):
                if self.initialization_source["identity"].get(key) != self.identity.get(key):
                    raise ValueError(f"Initialization dataset identity mismatch: {key}")
        # 先记录缓存清单，结束时对照检查输入目录是否被训练意外修改。
        inventory_before = cache_inventory(self.configuration.path("cache_dir"))
        self.run_dir = create_run_directory(self.configuration)
        print(f"{'AERO-MeanFlow' if self.is_meanflow else 'AERO-Flow'} checkpoints and logs: {self.run_dir}", flush=True)
        source = None
        if resume:
            # 恢复时网络、Adam、专用 RNG、样本 offset 都来自 checkpoint；
            # 新 run 使用新编号与新的 W&B run，但横轴延续旧 global_step。
            # 新快照恢复数值训练状态，诊断日志从本次运行重新记录；旧含 history 文件仍兼容。
            load_checkpoint(resume, self)
            if self.best_checkpoint:
                old_best = Path(self.best_checkpoint)
                if not old_best.is_file():
                    raise FileNotFoundError(f"Resume needs the previous best checkpoint: {old_best}")
                # 兼容旧 best_step 引用，但新目录不再生成这种历史文件。
                new_best = self.run_dir / "best.pt"
                copy_checkpoint(old_best, new_best)
                # 可能恢复的是 best 之后的普通快照，必须导出旧 best 而非当前恢复模型。
                export_inference_checkpoint(new_best, self.run_dir / "best_inference.pt")
                self.best_checkpoint = str(new_best.resolve())
        # warm_start 仅旧路径可用；MeanFlow 配置校验已禁止这一 Teacher 初始化方式。
        elif self.configuration.initialization == "warm_start":
            source = load_fm_teacher(self.policy, self.configuration.path("flow_checkpoint"), self.identity)
        atomic_json(self.run_dir / "configuration.json", self.configuration.to_dict())
        atomic_json(self.run_dir / "parameters.json", {
            "method": self.configuration.method, "has_teacher": not self.is_meanflow,
            "trainable": [name for name, p in self.policy.named_parameters() if p.requires_grad],
            "frozen_aero_sha256": self.frozen_sha256, "teacher_initialization": source,
            "frozen_scope": sorted(self.policy.frozen_aero_state()),
            "backbone_mode": self.configuration.backbone_mode,
            "reference_aero_sha256": self.reference_aero_sha256,
            "initialization_source": self.initialization_source,
            "history_scope": self.history_scope, "resume_source": str(resume) if resume else None,
            "student_initialization": "resume" if resume else "checkpoint" if self.initialization_source else "random",
            "cost_semantics": "c predicts weighted total; c_safe is auxiliary, never added to c"})
        started = time.monotonic()
        status = "failed"
        # 每次新目录/续训对应新的 W&B run，横轴继续使用 checkpoint 的 global_step。
        self.wandb_logger = AeroFlowWandbLogger(
            self.configuration, self.run_dir, self.identity, resume, self.progress["global_step"])
        steps_per_epoch = math.ceil(len(self.data.train_dataset) / self.configuration.batch_size)
        total_steps = steps_per_epoch * self.configuration.epochs
        if self.configuration.max_updates:
            total_steps = min(total_steps, self.configuration.max_updates)
        if self.progress_display is not None:
            self.progress_display.prepare_training(max(total_steps, self.progress["global_step"]),
                                                    self.progress["global_step"])
        try:
            # step=0 先建立随机模型基线并保存；这段数据/地图/验证耗时不算训练条的速度。
            # 训练循环前先做一次固定验证，所以刚启动时可能很久看不到 training step 增长。
            self.evaluate_and_save()
            save_checkpoint(self.run_dir / ("resume_start.pt" if resume else "update_0.pt"), self)
            if self.progress_display is not None:
                self.progress_display.start_training()
            while self.progress["epoch"] < self.configuration.epochs:
                if self.configuration.max_updates and self.progress["global_step"] >= self.configuration.max_updates:
                    break
                self.train_one_epoch()
            if self.history["evaluation"][-1]["step"] != self.progress["global_step"]:
                # 结束步不一定整除 eval_interval，最后再验证一次才可判断最终模型。
                self.evaluate_and_save()
            # final 表示本次运行结束时的状态，不保证优于 best；max_updates 截断也会写 final。
            save_checkpoint(self.run_dir / "final.pt", self)
            save_inference_checkpoint(self.run_dir / "final_inference.pt", self)
            status = "complete" if self.progress["epoch"] >= self.configuration.epochs else "bounded_run_complete"
        finally:
            # 无论训练是否成功都尽量落盘诊断并审计输入；失败不会保存为一个成功的 final。
            self.write_metrics()
            frozen_unchanged = state_sha256(self.policy.frozen_aero_state()) == self.frozen_sha256
            reference = self.reference_aero if self.reference_aero is not None else self.policy.aero
            reference_unchanged = state_sha256(reference.state_dict()) == self.reference_aero_sha256
            cache_unchanged = cache_inventory(self.configuration.path("cache_dir")) == inventory_before
            self.wandb_logger.update_summary({
                "status": status, "final_step": self.progress["global_step"],
                "best_selected_true_cost": self.best_selected_cost, "best_checkpoint": self.best_checkpoint,
                "frozen_aero_unchanged": frozen_unchanged, "target_v2_inventory_unchanged": cache_unchanged,
                "reference_aero_unchanged": reference_unchanged, "backbone_mode": self.configuration.backbone_mode,
                "elapsed_seconds": time.monotonic() - started})
            atomic_json(self.run_dir / "run_summary.json", {
                "status": status, "progress": self.progress, "elapsed_seconds": time.monotonic() - started,
                "run_dir": str(self.run_dir.resolve()),
                "device": str(self.device), "torch_version": str(torch.__version__),
                "cuda_device": torch.cuda.get_device_name(self.device) if self.device.type == "cuda" else None,
                "best_selected_true_cost": self.best_selected_cost, "best_checkpoint": self.best_checkpoint,
                "method": self.configuration.method,
                "best_rule": "minimum fixed-validation mean generated candidate selected true cost",
                "safety_distribution_gates": "reported, no uncalibrated hard thresholds applied",
                "validation_scope": "fixed Phase 7.10B: train 400 / val 200; not unseen-scene test",
                "frozen_aero_unchanged": frozen_unchanged, "target_v2_inventory_unchanged": cache_unchanged,
                "frozen_aero_scope": "untrained parameters and all buffers",
                "reference_aero_unchanged": reference_unchanged, "backbone_mode": self.configuration.backbone_mode,
                "initialization_source": self.initialization_source,
                "history_scope": self.history_scope,
                "identity": self.identity, "resume_source": str(resume) if resume else None})
            if not frozen_unchanged or not reference_unchanged or not cache_unchanged:
                raise RuntimeError("Frozen AERO / Target V2 integrity audit failed")
