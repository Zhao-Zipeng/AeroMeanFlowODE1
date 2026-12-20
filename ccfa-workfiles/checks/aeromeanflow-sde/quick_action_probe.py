"""Offline 100 ms action-coverage probe. Reads a MeanFlow checkpoint and fixed Target V2 splits."""

import argparse
import contextlib
import json
import os
from pathlib import Path
import sys
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from policy.aero_flow_network import AeroFlowNetwork
from policy.flow_v2_dataset import FullTargetV2Dataset, file_sha256
from policy.poly_solver import Poly5Solver


def acceleration_increment(physical_ends, state, coeff):
    """Poly5 acceleration at the lookahead minus the current reference acceleration."""
    position, velocity, acceleration = physical_ends.split(3, dim=-1)
    initial = coeff[1] * state[:, :3] + (coeff[2] - 1) * state[:, 3:6]
    return (initial[:, None, None] + coeff[3] * position
            + coeff[4] * velocity + coeff[5] * acceleration)


def coverage(actions, targets, weights):
    distances = torch.cdist(targets, actions, compute_mode="donot_use_mm_for_euclid_dist")
    return (weights * distances.amin(dim=-1)).sum(dim=-1)


@torch.no_grad()
def collect(split, rows, policy, coeff, val_noise=None):
    with open(os.devnull, "w") as quiet, contextlib.redirect_stdout(quiet):
        dataset = FullTargetV2Dataset(split, ROOT / "flow_targets_v2_full",
                                      selected_indices=[r["index"] for r in rows])
    values = {key: [] for key in ("features", "targets", "weights")}
    if val_noise is not None:
        values.update(k8=[], k32=[])
    offset = 0
    for batch in DataLoader(dataset, batch_size=16, shuffle=False):
        state = batch["state"]
        stop = offset + len(state)
        if list(batch["sample_id"]) != [r["sample_id"] for r in rows[offset:stop]]:
            raise ValueError("Diagnostic sample IDs differ from the manifest")
        condition = policy.extract_condition(batch["depth"], state)
        tokens = condition.flatten(2).transpose(1, 2)
        geometry = policy.student_head.primitive_geometry.expand(len(state), -1, -1)
        anchor = state[:, None, 3:6].expand(-1, 15, -1)
        values["features"].append(torch.cat((tokens, geometry, anchor), dim=-1))
        decode = policy.state_transform.pred_to_endstate_flow
        targets = acceleration_increment(decode(batch["flow_target_params"]), state, coeff)
        weights = batch["flow_target_weights"].float() * batch["flow_target_valid_mask"]
        values["targets"].append(targets)
        values["weights"].append(weights)
        if val_noise is not None:
            ends = policy.student_head(condition, val_noise[offset:stop])["e"]
            actions = acceleration_increment(decode(ends), state, coeff)
            values["k8"].append(coverage(actions[:, :, :8], targets, weights))
            values["k32"].append(coverage(actions, targets, weights))
        offset = stop
    return {key: torch.cat(parts) for key, parts in values.items()}


def gaussian_parameters(head, features, units):
    shift, spread = head(features).chunk(2, dim=-1)
    return shift * units, F.softplus(spread) * units + 0.05


def train_probe(train, val, seed):
    valid = train["weights"].sum(-1) > 0
    x, y, w = (train[name][valid] for name in ("features", "targets", "weights"))
    center, scale = x.mean(0), x.std(0).clamp_min(0.05)
    x = (x - center) / scale
    val_x = (val["features"] - center) / scale
    units = (w[..., None] * y.square()).sum(1).mean(0).sqrt().clamp_min(0.25)
    multi = (w > 0).sum(-1) > 1
    torch.manual_seed(seed)
    head = nn.Sequential(nn.Linear(x.shape[-1], 64), nn.SiLU(), nn.Linear(64, 6))
    optimizer = torch.optim.AdamW(head.parameters(), lr=0.002)
    order = torch.Generator().manual_seed(seed + 2)
    for _ in range(24):
        for ids in torch.randperm(len(x), generator=order).split(256):
            mean, sigma = gaussian_parameters(head, x[ids], units)
            error = y[ids] - mean[:, None]
            nll = 0.5 * (error / sigma[:, None]).square() + sigma[:, None].log()
            single_mean_loss = 0.5 * (error / units).square()
            per_axis = torch.where(multi[ids, None, None], nll, single_mean_loss)
            loss = (w[ids] * per_axis.mean(-1)).sum(-1).mean()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
    with torch.no_grad():
        train_mean, _ = gaussian_parameters(head, x[multi], units)
        squared = (y[multi] - train_mean[:, None]).square()
        fixed_sigma = (w[multi, :, None] * squared).sum(1).mean(0).sqrt().clamp_min(0.05)
        mean, sigma = gaussian_parameters(head, val_x, units)
    return mean, sigma, fixed_sigma


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=ROOT / "outputs" / "AeroMeanFlow_1"
                        / "best_forest_50" / "checkpoint_snapshot.pt")
    parser.add_argument("--seed", type=int, default=27, help="Probe initialization and minibatch order")
    args = parser.parse_args()
    started = time.perf_counter()
    torch.manual_seed(27)
    torch.set_num_threads(4)
    with open(os.devnull, "w") as quiet, contextlib.redirect_stdout(quiet):
        policy = AeroFlowNetwork.from_checkpoint(args.checkpoint, device="cpu")
    if policy.method != "meanflow":
        raise ValueError("The probe expects a MeanFlow inference checkpoint")
    diag = ROOT / "outputs" / "flow_phase7_10B"
    manifest = json.loads((diag / "diagnostic_manifest.json").read_text())
    noise_file = diag / "diagnostic_noise.pt"
    if file_sha256(noise_file) != manifest["diagnostic_noise_sha256"]:
        raise ValueError("Diagnostic noise does not match the manifest")
    train_rows, val_rows = (manifest[split]["samples"] for split in ("train", "val"))
    old_noise = torch.load(noise_file, map_location="cpu", weights_only=True)["val"]
    assert old_noise.shape == (len(val_rows), 15, 8, 9)
    slots = [old_noise]
    for slot in range(8, 32):
        generator = torch.Generator().manual_seed(10712 + 2 * slot + 1)
        slots.append(torch.randn(len(val_rows), 15, 1, 9, generator=generator))
    # Unit boundary vectors give the six scalar Poly5 weights in p0,v0,a0,pT,vT,aT order.
    duration = policy.state_transform.lattice_primitive.segment_time
    coeff = torch.as_tensor(Poly5Solver(*np.eye(6), duration).get_acceleration(0.1)).float()
    train = collect("train", train_rows, policy, coeff)
    val = collect("val", val_rows, policy, coeff, torch.cat(slots, dim=2))
    mean, sigma, fixed_sigma = train_probe(train, val, args.seed)
    eligible = (val["weights"] > 0).sum(-1) > 1
    learned, fixed = [], []
    for seed in range(731, 739):
        noise = torch.randn(len(val_rows), 15, 8, 3, generator=torch.Generator().manual_seed(seed))
        for scale, runs in ((sigma[..., None, :], learned), (fixed_sigma, fixed)):
            actions = mean[..., None, :] + scale * noise
            runs.append(coverage(actions, val["targets"], val["weights"]))
    fixed_dist = torch.stack(fixed).mean(0)
    learned_dist = torch.stack(learned).mean(0)
    result = {"probe_seed": args.seed, "train_frames": len(train_rows), "val_frames": len(val_rows),
              "val_multitarget_groups": int(eligible.sum()), "lookahead_seconds": 0.10,
              "original_k8": val["k8"][eligible].mean().item(),
              "original_k32": val["k32"][eligible].mean().item(),
              "proposal_fixed_k8": fixed_dist[eligible].mean().item(),
              "proposal_learned_k8": learned_dist[eligible].mean().item(),
              "elapsed_seconds": round(time.perf_counter() - started, 2)}
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
