# AERO Flow: Phase 1-4

Scope: random-weight candidate forward and shape/coordinate checks only.
Phase 5-12 (target generation, dataset, training losses/optimizers, DRO
integration, ROS selection and expanded baseline) are not implemented.

## Existing code audit

| Responsibility | Location |
| --- | --- |
| Active AERO network | `policy/yopo_network_moe.py::YopoNetworkMoEV2` |
| Depth backbone | `policy/models/backbone.py::ResNet18`, local `resnet.py` |
| MoE fusion | `policy/models/moe_head.py::YopoMoEFusionBlock` |
| Deterministic terminal/score head | `policy/models/head.py::YopoHead` |
| Score supervision | `policy/yopo_trainer.py::forward_and_compute_loss`, SmoothL1 against detached weighted trajectory cost |
| Trajectory costs | `loss/loss_function.py::YOPOLoss`; `safety_loss.py`, `smoothness_loss.py`, `guidance_loss.py` |
| DRO | `loss/loss.py::LossComputer`; exponential update and BTL branches; current trainer defaults to BTL |
| Polynomial solver | `policy/poly_solver.py::Poly5Solver` |
| Dataset | `policy/yopo_dataset.py::YOPODataset`; no `data_process/` in this checkout |
| Training | `train_yopo.py` -> `policy/yopo_trainer.py` |
| Inference | `test.py` uses plain YopoNetwork; `test_yopo_ros.py`, `test_yopo_ros2_moe.py`, `test_yopo_ros_gazebo.py`, `test_yopo_ros_gazebo_px4.py`, `test_yopo_ros_real.py` use MoEV2 |

`tree` was unavailable; directory enumeration and source searches were used.

## Changed code

```text
config/traj_opt.yaml                 Flow switch and configuration
policy/models/flow_head.py           SinusoidalTimeEmbedding,
                                    PrimitiveFlowGenerator.forward/sample
policy/models/candidate_cost_head.py CandidateCostHead.forward
policy/state_transform.py            pred_to_endstate_flow
policy/yopo_network_moe.py           MoEV2 extract_condition,
                                    forward_baseline, forward_flow, dispatch
tests/test_flow_phase1_4.py           Shape, coordinates, gradients, regression
docs/Flow_Phase1_4.md                 This report
```

No baseline parameter names were changed. With Flow disabled, no new heads
are instantiated and the original state dict loads strictly. A baseline state
dict can initialize a Flow model with `load_state_dict(state_dict, strict=False)`;
the tests verify that only the two new heads have missing keys.

## Tensor contracts

```text
depth [B,1,96,160] -> backbone [B,64,3,5]
body state [B,9] -> normalize/prepare_input [B,9,3,5]
concat [B,73,3,5] -> existing MoE -> condition [B,73,3,5]
condition -> row-major tokens [B,15,73]
Gaussian noise [B,15,K,9] + time + primitive geometry
  -> vector field [B,15,K,9]
  -> Euler (4 steps by default) [B,15,K,9]
  -> final clamp [-1,1] -> flow_params [B,15,K,9]
  -> StateTransform -> endstates [B,15,K,9] in body frame
tokens + flow_params -> CandidateCostHead
  cost_components [B,15,K,3] in safe/smooth/goal order
  feasible_logits [B,15,K]
  total_pred_cost [B,15,K]
```

Flow parameters retain normalized yaw/pitch offsets, radius, primitive-local
velocity and acceleration. The geometry embedding uses reversed lattice
yaw/pitch angles, matching row-major grid order. StateTransform folds K into
the batch and calls the existing transform, which owns the lattice reversal.
The original transform equations are unchanged; lattice tensors now follow
the input device and dtype.

Euler sampling does not clamp intermediate steps and remains differentiable.
Explicit noise enables reproducibility. The final projection happens before
physical conversion. Invalid shapes, nonpositive K/steps and non-finite
samples/physical states are rejected.

The cost head predicts nonnegative, already-weighted costs (the convention of
YOPOLoss), so total cost sums the three components without applying weights
twice, then adds `unsafe_penalty * (1 - sigmoid(feasible_logits))`.
This phase uses direct cost predictions; target scaling and supervision await
the training phases. Detach is controlled by the caller, with a test verifying
that detached evaluator inputs isolate generator gradients.

## Run

```bash
python -m unittest discover -s tests -v
```

```python
import torch
from policy.yopo_network_moe import YopoNetworkMoEV2

model = YopoNetworkMoEV2(use_flow_matching=True).eval()
with torch.no_grad():
    result = model(torch.randn(2, 1, 96, 160), torch.randn(2, 9))
print(result['endstates'].shape)  # torch.Size([2, 15, 8, 9])
```

Alternatively set `use_flow_matching: true` in the YAML before constructing
MoEV2. Its default remains false so existing training/ROS entry points remain
usable. `forward_flow` accepts physical `[B,9]` state or prepared normalized
`[B,9,3,5]` state. Legacy `forward_baseline` preserves its original contract:
2D inputs are already state features and are spatially broadcast; `inference`
performs physical-state normalization for baseline.

K follows `model.train()` / `model.eval()` using the train/test configuration,
or explicit `forward_flow(..., num_samples=K, num_steps=S, noise=noise)`.
Legacy `inference()` reports an explicit error in Flow mode because candidate
selection and controller integration belong to Phase 11. Random outputs must
not be used as trained navigation predictions.

## Verification results

CPU, PyTorch 2.7.0+cu128; CUDA unavailable in this session. Five tests passed.

| Output | train mode, K=4 | eval mode, K=8 |
| --- | --- | --- |
| condition | `[2,73,3,5]` | `[2,73,3,5]` |
| flow_params / endstates | `[2,15,4,9]` | `[2,15,8,9]` |
| cost_components | `[2,15,4,3]` | `[2,15,8,3]` |
| feasible_logits / total_pred_cost | `[2,15,4]` | `[2,15,8]` |

- K=1/4/8 head and transform checks pass; all outputs finite.
- Fixed noise gives identical repeated samples; zero vector field preserves
  noise outside [-1,1], confirming no intermediate projection.
- Each candidate matches the original grid transform exactly; independent
  NumPy checks cover all reversed lattice IDs, positions, velocities and accelerations.
- Zero normalized positions match reversed lattice anchors.
- Physical-state gradients reach Flow, MoE and backbone and remain finite.
- Baseline terminal `[2,9,3,5]`, score `[2,3,5]`, gates and inference match the
  pre-change network source exactly; checkpoint and config-switch checks pass.
- No dataset, training, ROS, trajectory solver or DRO files were modified.

This validates interfaces and numerical plumbing, not training convergence,
cost accuracy, navigation quality or GPU performance. Stop at Phase 4.
