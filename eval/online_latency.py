"""CUDA timing for the Phase 10 online-only inference path."""

import time

import torch

from policy.generate_then_select import (POLICY_C, generate_then_select,
                                         select_candidate_policies)


def _latency_summary(milliseconds):
    values = torch.tensor(milliseconds, dtype=torch.double)
    return {
        'count': values.numel(),
        'mean_ms': values.mean().item(),
        'p50_ms': values.quantile(.5).item(),
        'p95_ms': values.quantile(.95).item(),
    }


def _measure_cuda(operation, iterations, device):
    values = []
    for _ in range(iterations):
        torch.cuda.synchronize(device)
        start = time.perf_counter()
        operation()
        torch.cuda.synchronize(device)
        values.append((time.perf_counter() - start) * 1000)
    return _latency_summary(values)


@torch.no_grad()
def benchmark_online_pipeline(model, depth, state, noise, warmup=20, iterations=100):
    """Measure online stages; this function has no map, ESDF, or true-cost input."""
    if depth.device.type != 'cuda' or state.device != depth.device or noise.device != depth.device:
        raise ValueError('Phase 10 latency requires all inputs on one CUDA device')
    if warmup < 1 or iterations < 1 or noise.shape != (depth.shape[0], 15, 8, 9):
        raise ValueError('Invalid Phase 10 latency configuration')
    device = depth.device
    for _ in range(warmup):
        generate_then_select(model, depth, state, noise)
    torch.cuda.synchronize(device)

    condition = model.extract_condition(depth, state)
    baseline = model.yopo_head(condition)
    aero_scores = torch.nn.functional.softplus(baseline[:, 9]).reshape(-1, 15)
    raw = model.flow_head.sample(condition, 8, 4, noise)
    projected = raw.clamp(-1, 1)
    predicted = model.candidate_cost_head(
        condition.flatten(2).transpose(1, 2), projected)['total_pred_cost']

    stages = {
        'aero_representation': lambda: model.extract_condition(depth, state),
        'deterministic_aero_head': lambda: model.yopo_head(condition),
        'flow_sampling_15x8': lambda: model.flow_head.sample(condition, 8, 4, noise),
        'candidate_cost_scoring': lambda: model.candidate_cost_head(
            condition.flatten(2).transpose(1, 2), projected),
        'global_policy_c_selection': lambda: select_candidate_policies(
            predicted, raw, aero_scores)[POLICY_C],
        'terminal_state_transform': lambda: (
            model.state_transform.pred_to_endstate_flow(projected),
            model.state_transform.pred_to_endstate_flow(
                torch.tanh(baseline[:, :9]).permute(0, 2, 3, 1).reshape(-1, 15, 1, 9))),
        'total_generate_then_select': lambda: generate_then_select(
            model, depth, state, noise),
    }
    return {
        'device': str(device),
        'batch_size': int(depth.shape[0]),
        'warmup_iterations': warmup,
        'timed_iterations': iterations,
        'esdf_true_cost_included': False,
        'stages': {name: _measure_cuda(operation, iterations, device)
                   for name, operation in stages.items()},
    }
