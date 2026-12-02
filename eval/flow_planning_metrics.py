"""Fixed-set true planning metrics for Phase 8."""

import torch


def _scalar_summary(values):
    values = values.double()
    return {
        'mean': values.mean().item(),
        'median': values.quantile(.5).item(),
        'min': values.min().item(),
        'max': values.max().item(),
    }


def summarize_true_planning(aero_costs, flow_costs, primitive_valid, environment_id):
    """Summarize deterministic AERO and per-primitive Flow best-of-K true costs."""
    if aero_costs['total'].shape[-1] != 1:
        raise ValueError('AERO baseline must contain exactly one candidate per primitive')
    if flow_costs['total'].shape[:2] != aero_costs['total'].shape[:2]:
        raise ValueError('AERO and Flow planning group mismatch')
    if primitive_valid.shape != flow_costs['total'].shape[:2]:
        raise ValueError('Primitive validity shape mismatch')
    if environment_id.shape != (flow_costs['total'].shape[0],):
        raise ValueError('Environment IDs must align with observations')
    for source in (aero_costs, flow_costs):
        if not torch.isfinite(source['total']).all():
            raise FloatingPointError('Non-finite fixed diagnostic planning cost')

    def summarize(select):
        valid = primitive_valid & select[:, None]
        if not valid.any():
            raise ValueError('No valid primitive groups for planning metrics')
        aero = aero_costs['total'][..., 0]
        best, best_index = flow_costs['total'].min(-1)
        mean_generated = flow_costs['total'].mean(-1)
        gain = aero - best
        gathered = {}
        for name, values in flow_costs['components'].items():
            gathered[name] = values.gather(-1, best_index[..., None]).squeeze(-1)
        return {
            'groups': int(valid.sum()),
            'J_AERO': _scalar_summary(aero[valid]),
            'J_Flow_best': _scalar_summary(best[valid]),
            'J_Flow_mean_generated': _scalar_summary(mean_generated[valid]),
            'best_of_K_gain': _scalar_summary(gain[valid]),
            'fraction_best_strictly_better_than_AERO': (best[valid] < aero[valid]).double().mean().item(),
            'fraction_best_less_equal_AERO': (best[valid] <= aero[valid]).double().mean().item(),
            'best_components': {
                name: _scalar_summary(values[valid]) for name, values in gathered.items()
            } | {'total': _scalar_summary(best[valid])},
        }

    global_result = summarize(torch.ones_like(environment_id, dtype=torch.bool))
    by_environment = {}
    for environment in sorted(environment_id.unique().tolist()):
        by_environment[str(environment)] = summarize(environment_id == environment)
    return {'global': global_result, 'by_environment': by_environment}
