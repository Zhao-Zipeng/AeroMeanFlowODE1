"""Candidate-conditioned predictions of weighted trajectory cost components."""

import torch
from torch import nn
from torch.nn import functional as F

from policy.primitive import LatticePrimitive


class CandidateCostHead(nn.Module):
    """Components are [safe, smooth, goal], already weighted as in YOPOLoss.

    Inputs are grid-ordered tokens and normalized candidate parameters.
    The caller controls detach when training this evaluator in a later phase.
    """

    def __init__(self, condition_dim, hidden_dim=256, unsafe_penalty=10.0):
        super().__init__()
        self.condition_dim = condition_dim
        self.unsafe_penalty = unsafe_penalty
        lattice = LatticePrimitive.get_instance()
        yaw, pitch = lattice.getAngleLattice()
        yaw, pitch = yaw.flip(0).cpu(), pitch.flip(0).cpu()
        self.register_buffer("primitive_geometry", torch.stack(
            (yaw.sin(), yaw.cos(), pitch.sin(), pitch.cos()), dim=-1), persistent=False)
        self.model = nn.Sequential(
            nn.Linear(condition_dim + 9 + 4, hidden_dim), nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim), nn.SiLU(), nn.Linear(hidden_dim, 4))

    def forward(self, condition, candidate):
        if condition.ndim != 3 or condition.shape[1:] != (15, self.condition_dim):
            raise ValueError("condition must have shape [B,15,C]")
        if (candidate.ndim != 4 or candidate.shape[:2] != condition.shape[:2]
                or candidate.shape[-1] != 9 or candidate.shape[2] < 1):
            raise ValueError("candidate must have shape [B,15,K,9], K >= 1")
        features = condition.unsqueeze(2).expand(-1, -1, candidate.shape[2], -1)
        geometry = self.primitive_geometry.to(candidate)
        geometry = geometry[None, :, None].expand(
            candidate.shape[0], -1, candidate.shape[2], -1)
        output = self.model(torch.cat((features, candidate, geometry), dim=-1))
        components = F.softplus(output[..., :3])
        logits = output[..., 3]
        total = components.sum(-1) + self.unsafe_penalty * (1 - logits.sigmoid())
        return {"cost_components": components, "feasible_logits": logits,
                "total_pred_cost": total}
