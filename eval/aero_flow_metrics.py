"""生成候选与最终选择的离线评估；所有输入均来自固定 observation/noise。

MeanFlow 使用 generator_name='meanflow'，只报告自身分布和原 AERO 对照；
只有旧 distill 输入含 teacher_e/teacher_total 时才额外报告 Teacher 和配对误差。

评估无 optimizer 更新；trainer 收集完整固定集合后在 CPU 调用这里。
oracle 指在当前候选池用真实成本选最优，selected 指用预测 c 选再查真实成本。
模型选优看 selected 的真实成本，不能只看会随候选池一起改变的 oracle 或 regret。
"""

import torch

from eval.candidate_cost_metrics import summarize_candidate_cost_predictions
from eval.flow_distribution_metrics import distribution_metrics


def summary(values):
    """统一输出 mean/median/分位数；空集合使用 None，便于标准 JSON 和 W&B 处理。"""
    values = torch.as_tensor(values).detach().double().flatten()
    if not values.numel():
        return {"count": 0, "mean": None, "median": None, "p10": None, "p90": None}
    return {"count": values.numel(), "mean": values.mean().item(),
            "median": values.quantile(.5).item(), "p10": values.quantile(.1).item(),
            "p90": values.quantile(.9).item()}


def safety_metrics(c, c_safe, costs):
    """区分相对 total oracle 的 safety gap 和相对纯 safety oracle 的 regret。"""
    # 合并 primitive 和 noise 维，用同一 [N,15*K] 布局比较预测选择与真实成本 oracle。
    total = costs["total"].flatten(1)
    safe = costs["components"]["safe"].flatten(1)
    index = c.flatten(1).argmin(-1)
    oracle = total.argmin(-1)
    # 按每条观测自己的候选下标取值，返回 [N] 而不是所有观测共用一条候选。
    gather = lambda value, ids: value.gather(1, ids[:, None]).squeeze(1)
    selected_safe, oracle_safe = gather(safe, index), gather(safe, oracle)
    gap = selected_safe - oracle_safe
    regret = gather(total, index) - gather(total, oracle)
    # 排除自身比较、对称重复对和真实成本近似相同的对；所有观测的可比较对合并统计。
    # 只生成上三角 i<j 的候选对，避免同时统计 (i,j) 与 (j,i)。
    pairs = torch.triu_indices(safe.shape[1], safe.shape[1], offset=1, device=safe.device)
    true_delta = safe[:, pairs[0]] - safe[:, pairs[1]]
    predicted = c_safe.flatten(1)
    pred_delta = predicted[:, pairs[0]] - predicted[:, pairs[1]]
    # 真实成本近似相同的候选没有明确好坏，排除后再统计排序准确率。
    comparable = true_delta.abs() > 1e-8
    accuracy = (true_delta * pred_delta > 0)[comparable].double()
    return {"selected_J_safe": summary(selected_safe), "total_oracle_J_safe": summary(oracle_safe),
            # total oracle 不是 pure safety oracle，所以前一种 gap 可以小于 0。
            "safety_gap_vs_total_oracle": summary(gap),
            "pure_safety_regret": summary(selected_safe - safe.amin(-1)),
            "mean_safety_gap_over_mean_total_regret": (
                gap.mean().item() / regret.mean().item() if regret.mean() > 1e-8 else None),
            "safety_pairwise_accuracy": accuracy.mean().item() if accuracy.numel() else None,
            "safety_MAE": (predicted - safe).abs().mean().item()}


def evaluate_collected(values, transform, generator_name="student"):
    """在完整固定集合上汇总，避免对 batch median/ratio 再求平均造成偏差。"""
    # student_e 是 trainer 沿用的内部字段名，MeanFlow 模式下实际存的是 g(epsilon,1,h)。
    costs = {"total": values["true_total"], "components": {
        name: values[f"true_{name}"] for name in ("safe", "smooth", "goal")}}
    # 此处的指标基于固定观测下的候选成本，是离线诊断；不等于 ROS 闭环安全成功率。
    selection = summarize_candidate_cost_predictions(
        {"total_pred_cost": values["c"]}, costs, {"total": values["aero_total"]},
        values["aero_scores"], torch.ones_like(values["c"], dtype=torch.bool),
        values["environment_id"], values["student_e"])
    # 被比较的原 AERO 也是按其预测评分选一条，避免与“拥有真实标签的理想 AERO”比较。
    # 旧 metrics 中的 flow_raw_* 名称在这里专指 Student candidate pool，明确重命名。
    for result in [selection["global"], *selection["by_environment"].values()]:
        boundary = result["boundary"]
        for key in list(boundary):
            if key.startswith("flow_"):
                boundary[generator_name + "_" + key[len("flow_"):]] = boundary.pop(key)
        metrics = result["selection"]
        # 这里三个均值都是在观测维聚合后的值；下面比例是均值之比，不是逐观测比例再平均。
        baseline = metrics["J_AERO_selected_true"]["mean"]
        oracle = metrics["J_oracle"]["mean"]
        metrics["aggregate_oracle_potential_recovery"] = (
            metrics["gain_vs_AERO"]["mean"] / (baseline - oracle)
            if baseline - oracle > 1e-8 else None)
        metrics["fraction_AERO_strictly_better"] = 1 - metrics["fraction_selected_less_equal_AERO"]
    distributions = {}
    # 分布距离/多样性/OOR 是诊断项，不参与 Student backward 或硬性安全门槛。
    # MeanFlow 不伪造 Teacher 指标；distribution_metrics 仅作评估，不参与 backward。
    for name in ("teacher", "student"):
        if f"{name}_e" not in values:
            continue
        distributions[generator_name if name == "student" else name] = distribution_metrics(
            values[f"{name}_e"], values["target"], values["target_mask"], transform,
            values["target_weights"])["summary"]
    safety = {"global": safety_metrics(values["c"], values["c_safe"], costs), "by_environment": {}}
    # 按环境分组，帮助判断总体提升是否掩盖某个环境退化。
    for environment in values["environment_id"].unique().tolist():
        mask = values["environment_id"] == environment
        subset = {"total": costs["total"][mask], "components": {
            name: tensor[mask] for name, tensor in costs["components"].items()}}
        safety["by_environment"][str(environment)] = safety_metrics(
            values["c"][mask], values["c_safe"][mask], subset)
    planning = {f"{generator_name}_oracle": summary(values["true_total"].flatten(1).amin(-1)),
                f"{generator_name}_mean_candidate_cost": values["true_total"].mean().item()}
    if "teacher_total" in values:
        planning.update(teacher_oracle=summary(values["teacher_total"].flatten(1).amin(-1)),
                        teacher_mean_candidate_cost=values["teacher_total"].mean().item(),
                        paired_raw_terminal_mse=(values["student_e"] - values["teacher_e"]).square().mean().item())
    if "sde_u" in values and "achieved_u" in values and "target_u" in values:
        weights = values["target_weights"].float() * values["target_mask"].float()
        multi = (weights > 0).sum(-1) > 1
        if multi.any():
            prop_cov = (weights * torch.cdist(values["target_u"], values["sde_u"]).amin(-1)).sum(-1)[multi]
            ach_cov = (weights * torch.cdist(values["target_u"], values["achieved_u"]).amin(-1)).sum(-1)[multi]
            planning["sde_proposal_action_coverage_mps2"] = summary(prop_cov)
            planning["sde_achieved_action_coverage_mps2"] = summary(ach_cov)
        follow_err = (values["achieved_u"] - values["sde_u"]).norm(dim=-1)
        planning["sde_follow_error_mps2"] = summary(follow_err)
        if "sde_sigma" in values:
            planning["sde_sigma_mps2"] = summary(values["sde_sigma"])
    return {"selection": selection, "safety": safety, "distribution": distributions, "planning": planning}
