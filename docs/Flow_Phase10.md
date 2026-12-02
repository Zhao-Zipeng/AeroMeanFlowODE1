# Flow Phase 10: Offline Generate-then-Select Integration

## 结论

Policy A mean selection regret 为 `0.198277`；Policy B 为 `0.202798`；默认 Policy C 为 `0.202798`。OOR reject 对 regret 的变化为 `+0.004521`，对 safety gap 的变化为 `-0.001876`。

Policy C 的 AERO fallback ratio 为 `0.0000%`，mean gain vs AERO 为 `0.156524`。Total online latency P95 为 `2.892 ms`。

暂不建议直接进入闭环 simulation/ROS；先处理报告中识别的 safety 或性能 gate。

## A. Integrity

- Flow checkpoint：`/home/zp/AERO/AERO_FLOW/AERO_1/outputs/flow_phase8_plan/flow_plan_best.pt`。
- CostHead checkpoint：`/home/zp/AERO/AERO_FLOW/AERO_1/outputs/flow_phase9_cost/cost_head_best.pt`。
- 全部 `12665320` 个参数冻结，trainable count 为 `0`。
- Selection 在 ESDF/YOPOLoss 构造前完成；privileged true cost 仅在决策保存后计算。
- Model SHA before/after 一致：`True`。
- Target V2 read-only：`True`；NaN/Inf：`0`。
- Policy A 复现 Phase 9 best metrics：`True`。

## B. Policy Comparison

| Policy | Selected mean | Selected median | Oracle mean | AERO mean | Mean regret | Median regret | P90 regret | Mean gain | Median gain | Better than AERO | Median recovery |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| A: CostHead | 1.761533 | 1.609709 | 1.563256 | 1.922578 | 0.198277 | 0.080299 | 0.454828 | 0.161045 | 0.022586 | 64.00% | 0.222113 |
| B: + OOR reject | 1.766054 | 1.610017 | 1.563256 | 1.922578 | 0.202798 | 0.083380 | 0.454828 | 0.156524 | 0.022419 | 61.00% | 0.222113 |
| C: + fallback | 1.766054 | 1.610017 | 1.563256 | 1.922578 | 0.202798 | 0.083380 | 0.454828 | 0.156524 | 0.022419 | 61.00% | 0.222113 |

Flow oracle mean true cost 为 `1.563256`，deterministic AERO mean true cost 为 `1.922578`。

## C. Safety Gate

| Policy | Selected J_safe | Oracle J_safe | Safety gap | Selected J_smooth | Selected J_goal |
|---|---:|---:|---:|---:|---:|
| A | 1.257815 | 1.073453 | 0.184362 | 0.234258 | 0.269460 |
| B | 1.255939 | 1.073453 | 0.182486 | 0.235414 | 0.274701 |
| C | 1.255939 | 1.073453 | 0.182486 | 0.235414 | 0.274701 |

Policy C safety gap 相对 Policy A 变化 `+1.02%`；其 safety gap 占 total regret 绝对值的 `89.98%`。 Safety 仍明显主导剩余 selection error。

## D. OOR and Fallback

- Pool candidate-any raw OOR：`19.533%`。
- Policy A selected candidate-any OOR：`29.500%`。
- Policy B selected candidate-any OOR：`0.000%`。
- Policy C selected candidate-any OOR：`0.000%`。
- Policy C uses Flow / AERO fallback：`100.000% / 0.000%`。
- Fallback observations 的 AERO true cost：`n/a`；Flow oracle potential：`n/a`。

| Dimension | Policy A selected OOR | Policy B selected OOR | Policy C selected OOR |
|---|---:|---:|---:|
| delta_yaw | 2.500% | 0.000% | 0.000% |
| delta_pitch | 1.000% | 0.000% | 0.000% |
| radius | 12.000% | 0.000% | 0.000% |
| vx | 16.000% | 0.000% | 0.000% |
| vy | 0.000% | 0.000% | 0.000% |
| vz | 0.500% | 0.000% | 0.000% |
| ax | 0.000% | 0.000% | 0.000% |
| ay | 0.000% | 0.000% | 0.000% |
| az | 0.000% | 0.000% | 0.000% |

## E. Environment-Wise

| Environment | Policy | Selected | Mean regret | Mean gain | Better than AERO | Selected J_safe | Fallback | OOR rejected |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| cave | A | 2.226662 | 0.250449 | 0.176865 | 48.00% | 1.714890 | 0.00% | 0.00% |
| cave | B | 2.225987 | 0.249773 | 0.177541 | 46.00% | 1.710897 | 0.00% | 17.45% |
| cave | C | 2.225987 | 0.249773 | 0.177541 | 46.00% | 1.710897 | 0.00% | 17.45% |
| forest | A | 2.426459 | 0.252683 | 0.065433 | 56.00% | 1.897774 | 0.00% | 0.00% |
| forest | B | 2.431583 | 0.257807 | 0.060309 | 50.00% | 1.900687 | 0.00% | 23.77% |
| forest | C | 2.431583 | 0.257807 | 0.060309 | 50.00% | 1.900687 | 0.00% | 23.77% |
| pillar | A | 1.020235 | 0.151347 | 0.230105 | 82.00% | 0.645340 | 0.00% | 0.00% |
| pillar | B | 1.012481 | 0.143593 | 0.237859 | 80.00% | 0.622113 | 0.00% | 20.97% |
| pillar | C | 1.012481 | 0.143593 | 0.237859 | 80.00% | 0.622113 | 0.00% | 20.97% |
| wall | A | 1.372776 | 0.138629 | 0.171776 | 70.00% | 0.773254 | 0.00% | 0.00% |
| wall | B | 1.394164 | 0.160017 | 0.150389 | 68.00% | 0.790059 | 0.00% | 15.95% |
| wall | C | 1.394164 | 0.160017 | 0.150389 | 68.00% | 0.790059 | 0.00% | 15.95% |

Policy C regret 最高的两个环境为 `forest` 和 `cave`。因此 cave/forest 仍是主要弱点。本轮不做 environment-specific tuning。

## F. Online Latency

| Stage | Mean ms | P50 ms | P95 ms |
|---|---:|---:|---:|
| aero_representation | 1.026 | 1.016 | 1.088 |
| deterministic_aero_head | 0.048 | 0.046 | 0.054 |
| flow_sampling_15x8 | 0.626 | 0.619 | 0.686 |
| candidate_cost_scoring | 0.082 | 0.080 | 0.088 |
| global_policy_c_selection | 0.184 | 0.180 | 0.200 |
| terminal_state_transform | 0.378 | 0.371 | 0.421 |
| total_generate_then_select | 2.801 | 2.788 | 2.892 |

Total P95 对 20 Hz 的 50 ms budget：`PASS`；对 50 Hz 的 20 ms budget：`PASS`。 ESDF true-cost evaluation 不包含在 latency 内。

## G. Required Questions

1. **CostHead-only 性能？** Mean/median/P90 regret 为 `0.198277 / 0.080299 / 0.454828`。
2. **OOR reject 是否降低 regret？** 否，变化 `+0.004521`。
3. **OOR reject 是否降低 safety gap？** 是，变化 `-0.001876`。
4. **是否损失 Flow 对 AERO 的 gain？** Policy B gain 相对 A 变化 `-0.004521`。
5. **Fallback 频率？** `0.0000%`。
6. **Policy C 是否优于 Policy A？** 否，mean regret 变化 `+0.004521`。
7. **Cave/forest 是否仍是主要弱点？** 是；Policy C regret 最高的是 `forest`、`cave`。
8. **Latency 是否可接受？** 20 Hz budget 通过，50 Hz budget 通过；total P95 `2.892 ms`。
9. **是否仍有明显 safety error？** 是；Policy C safety gap `0.182486`，占 regret `89.98%`。
10. **是否需要 Safety-aware CandidateCostHead？** 需要。
11. **是否建议进入闭环 simulation / ROS？** 暂不建议；先满足 safety/performance gate。

本阶段没有训练或修改任何网络，没有修改 Target V2、SafetyCost、Flow architecture 或 normalized 9D，没有使用 ESDF 参与 selection，也没有执行 git commit/push。
